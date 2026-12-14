// Ragged batches sharing one VTCM tile in the f16 attention shape
// [16, 70, 128] x [16, 128, 70] of Qwen3-ASR. Before the batch kernels, every
// batch slice but the first was misaligned and the runtime ABI verifier
// rejected the dispatch. The RUN line goes through the whole translation,
// including that verifier.

// RUN: iree-opt --mlir-print-assume-verified --iree-hexagon-report-hmx-vtcm \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline, iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-expand-hmx-matmul,iree-hexagon-annotate-dispatch-resources \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s

// Each operand is packed once for all 16 batches of the VTCM tile, before the
// loops over batches and output tiles; the read-out is one 2 KB tile.
// CHECK: HMX VTCM plan @attention_scores
// CHECK: estimated VTCM bytes: [[$ESTIMATE:[0-9]+]]
// CHECK-LABEL: IR Dump After HexagonExpandHmxMatmulPass
// CHECK:       %[[A:.+]] = hexagonmem.alloc() <alignment = 2048> : memref<16x3x4x16x32x2xf16, 1>
// CHECK:       iree_hexagon.hmx.pack ins(%{{.+}} : memref<16x70x128xf16, 1>) outs(%[[A]] : {{.*}}) <dim = 0>
// CHECK:       %[[B:.+]] = hexagonmem.alloc() <alignment = 2048> : memref<16x4x3x16x32x2xf16, 1>
// CHECK:       iree_hexagon.hmx.pack ins(%{{.+}} : memref<16x70x128xf16, 1>) outs(%[[B]] : {{.*}}) <dim = 1>
// CHECK:       %[[TILE:.+]] = hexagonmem.alloc() <alignment = 2048> : memref<1x1x1x16x32x2xf16, 1>
// CHECK:       scf.for %[[BATCH:.+]] = %{{.+}} to %c16 step %c1
// CHECK-NOT:   iree_hexagon.hmx.pack
// CHECK:         scf.for
// CHECK:           scf.for
// CHECK:             iree_hexagon.hmx.mma
// CHECK:             iree_hexagon.hmx.acc.read %{{.+}}, %{{.+}} : !iree_hexagon.hmx.acc<32x32xf32>, memref<16x32x2xf16, {{.*}}>
// CHECK:             %[[DEST:.+]] = memref.subview %{{.+}}[%[[BATCH]], %{{.+}}, %{{.+}}] [1, %{{.+}}, %{{.+}}] [1, 1, 1] : memref<16x70x70xf32, 1> to memref<1x?x?xf32, {{.*}}>
// CHECK:             iree_hexagon.hmx.unpack ins(%[[TILE]] : memref<1x1x1x16x32x2xf16, 1>) outs(%[[DEST]] : {{.*}}) <mode = accumulate>

// CHECK-LABEL: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @attention_scores
// CHECK: vtcm_bytes = [[$ESTIMATE]]>

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
#executable_target_embedded_elf_hexagon = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

hal.executable private @ragged_batches {
  hal.executable.variant public @embedded_elf_hexagon target(#executable_target_embedded_elf_hexagon) {
    hal.executable.export public @attention_scores ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @attention_scores() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x70x128xf16>>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x70x128xf16>>
        %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x70x70xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [16, 70, 128], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x70x128xf16>> -> tensor<16x70x128xf16>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [16, 70, 128], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x70x128xf16>> -> tensor<16x70x128xf16>
        %5 = tensor.empty() : tensor<16x70x70xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<16x70x70xf32>) -> tensor<16x70x70xf32>
        %7 = linalg.batch_matmul
            indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>,
                             affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>]
            ins(%3, %4 : tensor<16x70x128xf16>, tensor<16x70x128xf16>)
            outs(%6 : tensor<16x70x70xf32>) -> tensor<16x70x70xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0, 0], sizes = [16, 70, 70], strides = [1, 1, 1] : tensor<16x70x70xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x70x70xf32>>
        return
      }
    }
  }
}
