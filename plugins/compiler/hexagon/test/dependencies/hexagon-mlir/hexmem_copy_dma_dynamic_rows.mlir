// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline, iree-hexagon-translation-pipeline)))' \
// RUN:   %s -o - 2>&1 | FileCheck %s
// RUN: iree-opt --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline, iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-promote-dma-tag-alloc-to-stack \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DMA \
// RUN:   --implicit-check-not='{{memref|hexagonmem|linalg}}.copy'

// Staging copies whose number of rows is only known at run time

// The HMX projection of a KV-cache prefill: M is the number of prompt tokens.
// Its LHS slab (?x2560) used to fall back to a scalar memrefCopy, and the
// planner warned that no HMX staging tile was all-DMA. Now every staging copy
// is a DMA, as with a static M.

// CHECK-NOT:   warning
// CHECK-LABEL: llvm.func @dynamic_rows_matmul
// CHECK-NOT:   @memrefCopy
// CHECK:       llvm.call @hexagon_runtime_dma{{(2d)?}}_start
// CHECK-NOT:   @memrefCopy
// CHECK:       llvm.return

// Right after the DMA lowering, the copies of the two operands with a dynamic
// number of rows are DMAs of exactly rows * columns elements. No copy is left
// that a later pass could turn into a scalar loop.

// The A input, contiguous: one 1-D DMA, skipped if there are no rows.
// DMA-LABEL: IR Dump After PromoteDMATagAllocToStackPass
// DMA:         %[[TILE_ROWS:.+]] = affine.min
// DMA:         %[[A:.+]] = memref.subview %{{.+}} [%[[TILE_ROWS]], 2560] [1, 1] : memref<?x2560xf16> to
// DMA:         %[[A_VTCM:.+]] = memref.subview %{{.+}} [%[[TILE_ROWS]], 2560] [1, 1] : memref<128x2560xf16, 1> to
// DMA:         %[[ROWS:.+]] = memref.dim %[[A]], %{{.+}} : memref<?x2560xf16
// DMA:         %[[NONEMPTY:.+]] = arith.cmpi ne, %[[ROWS]], %{{.+}} : index
// DMA:         scf.if %[[NONEMPTY]] {
// DMA:           %[[A_COUNT:.+]] = arith.muli %[[ROWS]], %c2560
// DMA:           memref.dma_start %[[A]][{{.+}}], %[[A_VTCM]][{{.+}}], %[[A_COUNT]], %[[A_TAG:.+]][%{{.+}}] : memref<?x2560xf16
// DMA:           memref.dma_wait %[[A_TAG]][%{{.+}}], %[[A_COUNT]]

// The C output, rows of 128 out of 4096: a 2-D DMA per tile, double-buffered.
// Each tile's store is waited for in the next iteration, the last one after
// the loop.
// DMA:         scf.for
// DMA:           %[[C:.+]] = memref.subview %{{.+}} [%[[TILE_ROWS]], 128] [1, 1] : memref<?x4096xf16> to
// DMA:           %[[C_COUNT:.+]] = arith.muli %[[TILE_ROWS]], %c128
// DMA:           memref.dma_start %{{.+}}[{{.+}}], %[[C]][{{.+}}], %[[C_COUNT]], %[[C_TAG:.+]][%{{.+}}], %c4096, %c128 : memref<?x128xf16, {{.+}}, 1>, memref<?x128xf16
// DMA:           scf.if
// DMA:             memref.dma_wait %[[C_TAG]]
// DMA:         memref.dma_wait %[[C_TAG]]
// DMA:         return

#pipeline_layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
#executable_target_embedded_elf_hexagon = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

hal.executable private @dynamic_rows {
  hal.executable.variant public @embedded_elf_hexagon target(#executable_target_embedded_elf_hexagon) {
    hal.executable.export public @dynamic_rows_matmul ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @dynamic_rows_matmul() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1<umin = 32, umax = 128, udiv = 32> : index
        %3 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2560x4096xf16>>
        %4 = iree_tensor_ext.dispatch.workload.ordinal %2, 0 : index
        %5 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x2560xf16>>{%4}
        %6 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x4096xf16>>{%4}
        %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [%4, 2560], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x2560xf16>>{%4} -> tensor<?x2560xf16>
        %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [2560, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2560x4096xf16>> -> tensor<2560x4096xf16>
        %9 = tensor.empty(%4) : tensor<?x4096xf16>
        %10 = tensor.empty(%4) : tensor<?x4096xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<?x4096xf32>) -> tensor<?x4096xf32>
        %12 = linalg.matmul ins(%7, %8 : tensor<?x2560xf16>, tensor<2560x4096xf16>) outs(%11 : tensor<?x4096xf32>) -> tensor<?x4096xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12 : tensor<?x4096xf32>) outs(%9 : tensor<?x4096xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<?x4096xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [%4, 4096], strides = [1, 1] : tensor<?x4096xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x4096xf16>>{%4}
        return
      }
    }
  }
}
