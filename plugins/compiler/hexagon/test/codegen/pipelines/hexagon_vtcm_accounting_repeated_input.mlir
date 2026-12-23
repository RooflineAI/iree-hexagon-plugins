// One tensor read directly and transposed by the same op is two staged
// slices: the planner may share a load only between slices at the same
// offsets, not between slices of the same shape. Square tiles of this root
// once had their transposed slice counted as a duplicate, under-counting the
// VTCM the lowering allocates.

// RUN: iree-opt --mlir-disable-threading --iree-hexagon-report-vtcm-plan \
// RUN:   --iree-hexagon-vtcm-tile-budget-bytes=65536 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %s -o /dev/null 2>&1 | FileCheck %s

// CHECK-LABEL: VTCM plan @add_transpose_64x64x64
// CHECK: op#0 linalg.generic operand 0 (load)
// CHECK: op#0 linalg.generic operand 1 (load)
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: hal.executable.export public @add_transpose_64x64x64
// CHECK: vtcm_bytes = [[ESTIMATE]]>
hal.executable public @add_transpose_64x64x64 {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @add_transpose_64x64x64 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @add_transpose_64x64x64() {
        %c0 = arith.constant 0 : index
        %in = hal.interface.binding.subspan layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>>
        %out = hal.interface.binding.subspan layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf16>>
        %0 = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>> -> tensor<64x64x64xf16>
        %1 = tensor.empty() : tensor<64x64x64xf16>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%0, %0 : tensor<64x64x64xf16>, tensor<64x64x64xf16>) outs(%1 : tensor<64x64x64xf16>) {
        ^bb0(%a: f16, %b: f16, %c: f16):
          %s = arith.addf %a, %b : f16
          linalg.yield %s : f16
        } -> tensor<64x64x64xf16>
        iree_tensor_ext.dispatch.tensor.store %2, %out, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf16>>
        return
      }
    }
  }
}
