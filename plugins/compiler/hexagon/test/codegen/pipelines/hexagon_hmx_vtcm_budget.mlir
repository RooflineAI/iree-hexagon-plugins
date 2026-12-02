// A tiny batched matmul (4096 x (8x4 . 4x8), f16 -> f32) keeps the planner's
// VTCM tile within the budget once it counts what the HMX lowering allocates.
// Every batch of a VTCM tile needs one 2 KB packed tile per operand, 32x the
// 64-byte operand, so a tile of all 4096 batches declared 18,354,176 bytes
// (two 8 MiB packed grids) and the DSP runtime aborted it.
//
// The HMX budget is 4 MiB (--iree-hexagon-hmx-vtcm-tile-budget-bytes), for
// everything the planner counts. Per batch it counts 2 x (64 + 64 + 256)
// bytes of staged operands (non-invariant ones twice, for double buffering)
// and 2 x 2048 bytes of packed grids; the read-out tile and the config add
// 4 KB per tile. 512 batches take 2,494,464 bytes; 1024 would take
// 4,984,832. With a 2 MiB HMX budget, 256 batches (1,249,280 bytes). The
// declared VTCM is lower than the planner's count, because the batch loop is
// not double-buffered: 512 x (64 + 64 + 256) + 2 x 512 x 2048 + 2 x 2048
// bytes.

// RUN: iree-opt \
// RUN:   --iree-hexagon-enable-vtcm-tiling --iree-hexagon-enable-hmx-matmul \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline, iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-select-lowering-strategy,iree-hexagon-annotate-dispatch-resources \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s
// RUN: iree-opt \
// RUN:   --iree-hexagon-enable-vtcm-tiling --iree-hexagon-enable-hmx-matmul \
// RUN:   --iree-hexagon-hmx-vtcm-tile-budget-bytes=2097152 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-select-lowering-strategy \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET2

// A dispatch that declares more VTCM than the target holds is a compile
// error, not a runtime abort. The HMX tile search keeps what it counts within
// the capacity; with an 8 KB capacity no HMX tile fits, and the fallback
// search, which does not count the packed grids, picks 2048 batches.
// RUN: not iree-opt \
// RUN:   --iree-hexagon-enable-vtcm-tiling --iree-hexagon-enable-hmx-matmul \
// RUN:   --iree-hexagon-vtcm-capacity-bytes=8192 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline, iree-hexagon-translation-pipeline)))' \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CAPACITY

// CHECK-LABEL: IR Dump After HexagonSelectLoweringStrategyPass
// CHECK:       linalg.batch_matmul {{.*}}vtcm = [512, 8, 8, 4]
// CHECK-LABEL: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK:       hal.executable.export public @tiny_batches
// CHECK:       } attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<{{.*}}vtcm_bytes = 2297856>}
// CHECK-DAG:   hexagonmem.alloc() <alignment = 2048> : memref<512x1x1x16x32x2xf16, 1>
// CHECK-DAG:   hexagonmem.alloc() : memref<512x8x4xf16, 1>
// CHECK-NOT:   memref<4096x1x1x16x32x2xf16

// BUDGET2:     linalg.batch_matmul {{.*}}vtcm = [256, 8, 8, 4]

// CAPACITY: error: dispatch declares 9179136 bytes of VTCM, more than the target's 8192 (--iree-hexagon-vtcm-capacity-bytes); the DSP runtime would abort it

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
#executable_target_embedded_elf_hexagon = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

hal.executable private @tiny_batch_matmul {
  hal.executable.variant public @embedded_elf_hexagon target(#executable_target_embedded_elf_hexagon) {
    hal.executable.export public @tiny_batches ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @tiny_batches() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x8x4xf16>>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x4x8xf16>>
        %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x8x8xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [4096, 8, 4], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x8x4xf16>> -> tensor<4096x8x4xf16>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [4096, 4, 8], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x4x8xf16>> -> tensor<4096x4x8xf16>
        %5 = tensor.empty() : tensor<4096x8x8xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<4096x8x8xf32>) -> tensor<4096x8x8xf32>
        %7 = linalg.batch_matmul ins(%3, %4 : tensor<4096x8x4xf16>, tensor<4096x4x8xf16>) outs(%6 : tensor<4096x8x8xf32>) -> tensor<4096x8x8xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0, 0], sizes = [4096, 8, 8], strides = [1, 1, 1] : tensor<4096x8x8xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x8x8xf32>>
        return
      }
    }
  }
}
