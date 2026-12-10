// A matmul whose M (1537) is one row past two VTCM tiles of 768. In the last
// VTCM tile the read-out grid still has 24 row tiles but the destination has
// one row, so most output tiles lie past its end. They must be empty slices
// whose start stays a multiple of 32 (the runtime ABI verifier proves the
// unpack destination is aligned) and whose rows stay bounded by 32. The RUN
// line goes through the whole translation, including that verifier.

// RUN: iree-opt \
// RUN:   --iree-hexagon-enable-vtcm-tiling --iree-hexagon-enable-hmx-matmul \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline, iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-assume-verified --mlir-print-ir-after=iree-hexagon-expand-hmx-matmul \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s

// RUN: iree-opt --iree-hexagon-enable-hmx-matmul --iree-hexagon-defer-hmx-unpack \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline, iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-assume-verified --mlir-print-ir-after=iree-hexagon-expand-hmx-matmul \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DEFERRED
//
// The HMX grid candidates do not fit for these prime dimensions. The generic
// staging fallback retains the single-tile schedule it budgeted.
// DEFERRED-LABEL: IR Dump After HexagonExpandHmxMatmulPass
// DEFERRED: hexagonmem.alloc() <alignment = 2048> : memref<1x1x16x32x2xf16, 1>
// DEFERRED: iree_hexagon.hmx.acc.read
// DEFERRED: iree_hexagon.hmx.unpack ins(%{{.*}} : memref<16x32x2xf16,
// DEFERRED-NOT: iree_hexagon.hmx.unpack

// CHECK-LABEL: IR Dump After HexagonExpandHmxMatmulPass
// CHECK:       scf.for %[[M:[a-z0-9_]+]] = %{{.+}} to %{{.+}} step %c768
// CHECK:         %[[ROWS:.+]] = affine.min affine_map<(d0) -> (-d0 + 1537, 768)>(%[[M]])
// CHECK:         scf.for %[[R:[a-z0-9_]+]] = %{{.+}} to %c24 step %c1
// CHECK-DAG:       %[[REST:.+]] = affine.max affine_map<(d0, d1) -> (0, d0 - d1 * 32)>(%[[ROWS]], %[[R]])
// CHECK-DAG:       %[[START:.+]] = affine.min affine_map<(d0, d1) -> (d0 * 32, (d1 floordiv 32) * 32)>(%[[R]], %[[ROWS]])
// CHECK-DAG:       %[[SIZE:.+]] = affine.min affine_map<(d0) -> (32, d0)>(%[[REST]])
// CHECK:           scf.for
// CHECK:             %[[DEST:.+]] = memref.subview %{{.+}}[%[[START]], %{{.+}}] [%[[SIZE]], %{{.+}}] [1, 1]
// CHECK:             iree_hexagon.hmx.unpack ins(%{{.+}}) outs(%[[DEST]] : {{.+}}) <mode = overwrite>

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
#executable_target_embedded_elf_hexagon = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

hal.executable private @ragged {
  hal.executable.variant public @embedded_elf_hexagon target(#executable_target_embedded_elf_hexagon) {
    hal.executable.export public @ragged_matmul_1537x1539x257 ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @ragged_matmul_1537x1539x257() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1537x257xf16>>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<257x1539xf16>>
        %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1537x1539xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [1537, 257], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1537x257xf16>> -> tensor<1537x257xf16>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [257, 1539], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<257x1539xf16>> -> tensor<257x1539xf16>
        %5 = tensor.empty() : tensor<1537x1539xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<1537x1539xf32>) -> tensor<1537x1539xf32>
        %7 = linalg.matmul ins(%3, %4 : tensor<1537x257xf16>, tensor<257x1539xf16>) outs(%6 : tensor<1537x1539xf32>) -> tensor<1537x1539xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [1537, 1539], strides = [1, 1] : tensor<1537x1539xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1537x1539xf32>>
        return
      }
    }
  }
}
