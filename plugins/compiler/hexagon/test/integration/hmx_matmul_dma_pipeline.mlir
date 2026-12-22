// RUN: iree-opt --split-input-file --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline, iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after-all %s -o /dev/null 2>&1 | FileCheck %s

// Follows the staging copies of an HMX matmul through the lowering pipeline,
// from VTCM tiling to LLVM, once with a static and once with a dynamic number of
// rows. In both cases every copy has to end up as a DMA, and the tiles of B and
// C have to be double buffered. A is loaded once,
// before the loop over the column tiles, so it needs only one buffer.
//
// The test prints after all passes because the hexagon-mlir passes in the
// pipeline are not registered, so they can't be selected by name.

// A: 128x2560, B: 2560x4096, C: 128x4096, in tiles of 128 columns of B and C.

// VTCM tiling stages both inputs, and the output in an empty VTCM tile.
// CHECK-LABEL: IR Dump After HexagonVTCMTilingPass
// CHECK:       func.func @static_rows_matmul
// CHECK:       scf.forall
// CHECK:         iree_hexagon.stage_to_vtcm %{{.+}} : tensor<128x2560xf16>
// CHECK:         iree_hexagon.stage_to_vtcm %{{.+}} : tensor<2560x128xf16>
// CHECK:         iree_hexagon.vtcm_empty() : tensor<128x128xf16>

// Double buffering: B and C get two slots each. The B tile of the first
// iteration is loaded before the loop. Each iteration loads the next B tile
// before it waits for its own, and waits for the C tile of the previous one
// after it issued its own. A is the same for all tiles: one slot.
// CHECK-LABEL: IR Dump After HexagonPipelineVTCMTransfersPass
// CHECK-DAG:   %{{.+}} = memref.alloc() : memref<128x2560xf16, 1>
// CHECK:       memref.copy %{{.+}}, %{{.+}} : memref<128x2560xf16{{.*}} to memref<128x2560xf16{{.*}}, 1>
// CHECK-DAG:   %{{.+}} = memref.alloc() : memref<2x2560x128xf16, 1>
// CHECK-DAG:   %{{.+}} = memref.alloc() : memref<2x128x128xf16, 1>
// CHECK:       memref.dma_start {{.+}}, %[[B_TAG:[a-z0-9_]+]][%{{.+}}], %{{.+}}, %{{.+}} : memref<2560x128xf16, strided<[4096, 1], offset: ?>>, memref<2560x128xf16, strided<[128, 1], offset: ?>, 1>
// CHECK:       scf.for
// CHECK:         scf.if
// CHECK:           memref.dma_start {{.+}}, %[[B_TAG]][%{{.+}}], %{{.+}}, %{{.+}} : memref<2560x128xf16, strided<[4096, 1], offset: ?>>, memref<2560x128xf16, strided<[128, 1], offset: ?>, 1>
// CHECK:         memref.dma_wait %[[B_TAG]]
// CHECK:         iree_hexagon.hmx.matmul
// CHECK:         memref.dma_start {{.+}}, %[[C_TAG:[a-z0-9_]+]][%{{.+}}], %{{.+}}, %{{.+}} : memref<128x128xf16, strided<[128, 1], offset: ?>, 1>, memref<128x128xf16, strided<[4096, 1], offset: ?>>
// CHECK:         scf.if
// CHECK:           memref.dma_wait %[[C_TAG]]
// CHECK:       memref.dma_wait %[[C_TAG]]

// The VTCM buffers become hexagonmem allocations. The copy of A becomes a
// hexagonmem.copy.
// CHECK-LABEL: IR Dump After ConvertToHexagonmem
// CHECK-NOT:   memref.alloc()
// CHECK-DAG:   hexagonmem.alloc() : memref<128x2560xf16, 1>
// CHECK:       hexagonmem.copy %{{.+}}, %{{.+}} : memref<128x2560xf16
// CHECK-DAG:   hexagonmem.alloc() : memref<2x128x128xf16, 1>
// CHECK-DAG:   hexagonmem.alloc() : memref<2x2560x128xf16, 1>

// All is DMA now, no copy is left.
// CHECK-LABEL: IR Dump After HexmemCpyToDMA
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       memref.dma_start {{.+}}, %[[A_TAG:[a-z0-9_]+]][%{{.+}}] : memref<128x2560xf16{{.*}}, memref<128x2560xf16{{.*}}, 1>
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       memref.dma_wait %[[A_TAG]]
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       memref.dma_start {{.+}}, %[[B_TAG:[a-z0-9_]+]][%{{.+}}], %{{.+}}, %{{.+}} : memref<2560x128xf16, strided<[4096, 1], offset: ?>>, memref<2560x128xf16, strided<[128, 1], offset: ?>, 1>
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       scf.for
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:         scf.if
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:           memref.dma_start {{.+}}, %[[B_TAG]][%{{.+}}], %{{.+}}, %{{.+}} : memref<2560x128xf16, strided<[4096, 1], offset: ?>>, memref<2560x128xf16, strided<[128, 1], offset: ?>, 1>
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:         memref.dma_wait %[[B_TAG]]
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:         iree_hexagon.hmx.matmul
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:         memref.dma_start {{.+}}, %[[C_TAG:[a-z0-9_]+]][%{{.+}}], %{{.+}}, %{{.+}} : memref<128x128xf16, strided<[128, 1], offset: ?>, 1>, memref<128x128xf16, strided<[4096, 1], offset: ?>>
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:         scf.if
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:           memref.dma_wait %[[C_TAG]]
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       memref.dma_wait %[[C_TAG]]
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       return

// In LLVM, the same transfers are runtime calls, in the same order: A, the first
// B tile, then in the loop the next B tile and C. No call copies on the DSP.
// CHECK-LABEL: IR Dump After HexagonConvertToLLVMPass
// CHECK:       llvm.func @static_rows_matmul(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma_start(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma_wait(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma2d_start(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma2d_start(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma_wait(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma2d_start(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma_wait(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma_wait(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.return

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
#executable_target_embedded_elf_hexagon = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

hal.executable private @static_rows {
  hal.executable.variant public @embedded_elf_hexagon target(#executable_target_embedded_elf_hexagon) {
    hal.executable.export public @static_rows_matmul ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @static_rows_matmul() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %3 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2560x4096xf16>>
        %5 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x2560xf16>>
        %6 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [128, 2560], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x2560xf16>> -> tensor<128x2560xf16>
        %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [2560, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2560x4096xf16>> -> tensor<2560x4096xf16>
        %9 = tensor.empty() : tensor<128x4096xf16>
        %10 = tensor.empty() : tensor<128x4096xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<128x4096xf32>) -> tensor<128x4096xf32>
        %12 = linalg.matmul ins(%7, %8 : tensor<128x2560xf16>, tensor<2560x4096xf16>) outs(%11 : tensor<128x4096xf32>) -> tensor<128x4096xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12 : tensor<128x4096xf32>) outs(%9 : tensor<128x4096xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<128x4096xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [128, 4096], strides = [1, 1] : tensor<128x4096xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf16>>
        return
      }
    }
  }
}

// -----

// The same matmul with 32 to 128 rows in A and C, only known at run time.

// VTCM tiling stages both inputs, and the output in an empty VTCM tile.
// CHECK-LABEL: IR Dump After HexagonVTCMTilingPass
// CHECK:       func.func @dynamic_rows_matmul
// CHECK:       scf.forall
// CHECK:         iree_hexagon.stage_to_vtcm %{{.+}} : tensor<?x2560xf16>
// CHECK:         iree_hexagon.stage_to_vtcm %{{.+}} : tensor<2560x128xf16>
// CHECK:         iree_hexagon.vtcm_empty(%{{.+}}) : tensor<?x128xf16>

// Double buffering: B and C get two slots each. The B tile of the first
// iteration is loaded before the loop. Each iteration loads the next B tile
// before it waits for its own, and waits for the C tile of the previous one
// after it issued its own. A is the same for all tiles: one slot.
// CHECK-LABEL: IR Dump After HexagonPipelineVTCMTransfersPass
// CHECK-DAG:   %{{.+}} = memref.alloc() : memref<128x2560xf16, 1>
// CHECK-DAG:   %{{.+}} = memref.alloc() : memref<2x2560x128xf16, 1>
// CHECK-DAG:   %{{.+}} = memref.alloc() : memref<2x128x128xf16, 1>
// CHECK:       memref.copy %{{.+}}, %{{.+}} : memref<?x2560xf16{{.*}} to memref<?x2560xf16{{.*}}, 1>
// CHECK:       memref.dma_start {{.+}}, %[[B_TAG:[a-z0-9_]+]][%{{.+}}], %{{.+}}, %{{.+}} : memref<2560x128xf16, strided<[4096, 1], offset: ?>>, memref<2560x128xf16, strided<[128, 1], offset: ?>, 1>
// CHECK:       scf.for
// CHECK:         scf.if
// CHECK:           memref.dma_start {{.+}}, %[[B_TAG]][%{{.+}}], %{{.+}}, %{{.+}} : memref<2560x128xf16, strided<[4096, 1], offset: ?>>, memref<2560x128xf16, strided<[128, 1], offset: ?>, 1>
// CHECK:         memref.dma_wait %[[B_TAG]]
// CHECK:         iree_hexagon.hmx.matmul
// CHECK:         memref.dma_start {{.+}}, %[[C_TAG:[a-z0-9_]+]][%{{.+}}], %{{.+}}, %{{.+}} : memref<?x128xf16, strided<[128, 1], offset: ?>, 1>, memref<?x128xf16, strided<[4096, 1], offset: ?>>
// CHECK:         scf.if
// CHECK:           memref.dma_wait %[[C_TAG]]
// CHECK:       memref.dma_wait %[[C_TAG]]

// The VTCM buffers become hexagonmem allocations. The copy of A has a dynamic
// view on both sides and stays a memref.copy; the DMA lowering takes both.
// CHECK-LABEL: IR Dump After ConvertToHexagonmem
// CHECK-NOT:   memref.alloc()
// CHECK-DAG:   hexagonmem.alloc() : memref<128x2560xf16, 1>
// CHECK-DAG:   hexagonmem.alloc() : memref<2x128x128xf16, 1>
// CHECK-DAG:   hexagonmem.alloc() : memref<2x2560x128xf16, 1>
// CHECK:       memref.copy %{{.+}}, %{{.+}} : memref<?x2560xf16

// All is DMA now, no copy is left.
// CHECK-LABEL: IR Dump After HexmemCpyToDMA
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       memref.dma_start {{.+}}, %[[A_TAG:[a-z0-9_]+]][%{{.+}}] : memref<?x2560xf16{{.*}}, memref<?x2560xf16{{.*}}, 1>
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       memref.dma_wait %[[A_TAG]]
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       memref.dma_start {{.+}}, %[[B_TAG:[a-z0-9_]+]][%{{.+}}], %{{.+}}, %{{.+}} : memref<2560x128xf16, strided<[4096, 1], offset: ?>>, memref<2560x128xf16, strided<[128, 1], offset: ?>, 1>
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       scf.for
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:         scf.if
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:           memref.dma_start {{.+}}, %[[B_TAG]][%{{.+}}], %{{.+}}, %{{.+}} : memref<2560x128xf16, strided<[4096, 1], offset: ?>>, memref<2560x128xf16, strided<[128, 1], offset: ?>, 1>
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:         memref.dma_wait %[[B_TAG]]
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:         iree_hexagon.hmx.matmul
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:         memref.dma_start {{.+}}, %[[C_TAG:[a-z0-9_]+]][%{{.+}}], %{{.+}}, %{{.+}} : memref<?x128xf16, strided<[128, 1], offset: ?>, 1>, memref<?x128xf16, strided<[4096, 1], offset: ?>>
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:         scf.if
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:           memref.dma_wait %[[C_TAG]]
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       memref.dma_wait %[[C_TAG]]
// CHECK-NOT:   {{memref|hexagonmem|linalg}}.copy
// CHECK:       return

// In LLVM, the same transfers are runtime calls, in the same order: A, the first
// B tile, then in the loop the next B tile and C. No call copies on the DSP.
// CHECK-LABEL: IR Dump After HexagonConvertToLLVMPass
// CHECK:       llvm.func @dynamic_rows_matmul(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma_start(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma_wait(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma2d_start(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma2d_start(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma_wait(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma2d_start(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma_wait(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.call @hexagon_runtime_dma_wait(
// CHECK-NOT:   llvm.call @{{memrefCopy|hexagon_runtime_memref_copy|hexagon_runtime_copy}}
// CHECK:       llvm.return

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
