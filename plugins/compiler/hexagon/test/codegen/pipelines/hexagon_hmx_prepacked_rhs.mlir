// A matmul whose B the encoding resolver prepacked, as dispatch formation
// leaves it (Qwen3-0.6B, data tiling on): A [M, K/2, 2], B [N/32, K/2, 32, 2],
// C [M, N/32, 32]. B is not packed in the dispatch: each VTCM tile of B, a
// block of whole N tiles, is one contiguous 1-D DMA transfer of the N-major
// grid, and the HMX matmul reads it as the column-major grid.

// RUN: iree-opt \
// RUN:   --iree-hexagon-enable-vtcm-tiling --iree-hexagon-enable-hmx-matmul \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline, iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-assume-verified --mlir-print-ir-after=iree-hexagon-promote-dma-tag-alloc-to-stack \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s

// Here B (256 KB) fits one VTCM tile: one DMA transfer of the whole grid.
// CHECK-LABEL: IR Dump After PromoteDMATagAllocToStackPass
// CHECK:       memref.dma_start {{.*}} : memref<64x64x2xf16>, memref<64x64x2xf16, 1>, memref<1xi32>
// CHECK:       %[[B:.+]] = hexagonmem.alloc() <alignment = 2048> : memref<64x64x32x2xf16, 1>
// CHECK:       memref.dma_start %{{.+}}, %[[B]][%{{.+}}], %c262144, %{{.+}} : memref<64x64x32x2xf16>, memref<64x64x32x2xf16, 1>, memref<1xi32>
// CHECK:       iree_hexagon.hmx.pack ins(%{{.+}} : memref<64x128xf16, 1>)
// CHECK-NOT:   iree_hexagon.hmx.pack
// CHECK:       scf.for
// CHECK:         %[[B_TILE:.+]] = memref.subview %[[B]]
// CHECK:         %[[B_GRID:.+]] = memref.expand_shape %[[B_TILE]] {{\[}}[0], [1, 2], [3], [4]]
// CHECK:         iree_hexagon.hmx.matmul ins(%{{.+}}, %[[B_GRID]] : {{.*}}) {{.*}} <rhs_grid_order = column_major>
// CHECK:         iree_hexagon.hmx.unpack {{.*}} <mode = narrow>

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Constant">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
#executable_target_embedded_elf_hexagon = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

hal.executable private @prepacked {
  hal.executable.variant public @embedded_elf_hexagon target(#executable_target_embedded_elf_hexagon) {
    hal.executable.export public @projection ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @projection() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x2xf16>>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Constant") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x32x2xf16>>
        %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x32xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [64, 64, 2], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x2xf16>> -> tensor<64x64x2xf16>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0, 0], sizes = [64, 64, 32, 2], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x32x2xf16>> -> tensor<64x64x32x2xf16>
        %5 = tensor.empty() : tensor<64x64x32xf16>
        %6 = tensor.empty() : tensor<64x64x32xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x64x32xf32>) -> tensor<64x64x32xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d1, d3, d2, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]} ins(%3, %4 : tensor<64x64x2xf16>, tensor<64x64x32x2xf16>) outs(%7 : tensor<64x64x32xf32>) {
        ^bb0(%in: f16, %in_0: f16, %out: f32):
          %10 = arith.extf %in : f16 to f32
          %11 = arith.extf %in_0 : f16 to f32
          %12 = arith.mulf %10, %11 : f32
          %13 = arith.addf %out, %12 : f32
          linalg.yield %13 : f32
        } -> tensor<64x64x32xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%8 : tensor<64x64x32xf32>) outs(%5 : tensor<64x64x32xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.truncf %in : f32 to f16
          linalg.yield %10 : f16
        } -> tensor<64x64x32xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0, 0], sizes = [64, 64, 32], strides = [1, 1, 1] : tensor<64x64x32xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x32xf16>>
        return
      }
    }
  }
}
