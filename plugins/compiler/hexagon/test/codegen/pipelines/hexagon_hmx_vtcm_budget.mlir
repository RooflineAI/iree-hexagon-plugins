// Packing both inputs inside the HMX loop needs two 2 KiB packed buffers
// for all 4096 batches. Allocating both whole grids used 16 MiB.

// RUN: iree-opt \
// RUN:   --iree-hexagon-report-vtcm-plan \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline, iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-assume-verified --mlir-print-ir-after=iree-hexagon-select-lowering-strategy,iree-hexagon-annotate-dispatch-resources \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s
// RUN: iree-opt \
// RUN:   --iree-hexagon-vtcm-tile-budget-bytes=2097152 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline)))' \
// RUN:   --mlir-print-assume-verified --mlir-print-ir-after=iree-hexagon-select-lowering-strategy \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET2

// The tile search keeps what it counts within the capacity: with an 8 KB
// capacity no tile fits, and planning fails.
// RUN: not iree-opt \
// RUN:   --iree-hexagon-vtcm-capacity-bytes=8192 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline)))' \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CAPACITY

// A dispatch that declares more VTCM than the target holds is a compile
// error, not a runtime abort: here, one planned for the default capacity and
// translated for 8 KB.
// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline)))' %s \
// RUN: | not iree-opt --iree-hexagon-vtcm-capacity-bytes=8192 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-translation-pipeline)))' \
// RUN:   -o /dev/null 2>&1 | FileCheck %s --check-prefix=DECLARED

// CHECK: VTCM plan @tiny_batches tile=[4096, 8, 8, 4] budget=4194304 bytes
// CHECK: op#1 linalg.batch_matmul operand 0 (load): 1 x 262144 = 262144
// CHECK: op#1 linalg.batch_matmul operand 1 (load): 1 x 262144 = 262144
// CHECK: op#1 linalg.batch_matmul operand 2 (store): 1 x 1048576 = 1048576
// CHECK: packed A: 1 x 2048 = 2048
// CHECK: packed B: 1 x 2048 = 2048
// CHECK: read-out: 1 x 2048 = 2048
// CHECK: config: 1 x 2048 = 2048
// CHECK: estimated VTCM bytes: [[$ESTIMATE:1581056]]
// CHECK-LABEL: IR Dump After HexagonSelectLoweringStrategyPass
// CHECK:       linalg.batch_matmul {{.*}}pack_at_hmx = [0, 1]{{.*}}vtcm = [4096, 8, 8, 4]
// VTCM allocation             Calculation (bytes)       Bytes
// Staged A (f16)              4096 x 8 x 4 x 2        262,144
// Staged B (f16)              4096 x 4 x 8 x 2        262,144
// Output (f32)                4096 x 8 x 8 x 4      1,048,576
// Two packed input strips     2 x 2,048                 4,096
// Read-out tile               1 x 2,048                 2,048
// HMX config                  1 x 2,048                 2,048
// Total                                             1,581,056
// CHECK-LABEL: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK:       hal.executable.export public @tiny_batches
// CHECK:       } attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<{{.*}}vtcm_bytes = [[$ESTIMATE]]>}
// CHECK-DAG:   hexagonmem.alloc() <alignment = 2048> : memref<1x1x1x16x32x2xf16, 1>
// CHECK-DAG:   hexagonmem.alloc() : memref<4096x8x4xf16, 1>
// CHECK-NOT:   memref<4096x1x1x16x32x2xf16

// BUDGET2:     linalg.batch_matmul {{.*}}pack_at_hmx = [0, 1]{{.*}}vtcm = [4096, 8, 8, 4]

// CAPACITY: error: failed to derive required VTCM tile sizes: the root does not fit in VTCM with its reduction dimensions staged whole

// DECLARED: error: dispatch declares 1581056 bytes of VTCM, more than the target's 8192 (--iree-hexagon-vtcm-capacity-bytes); the DSP runtime would abort it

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
