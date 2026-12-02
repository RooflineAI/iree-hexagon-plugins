// The ordinary f16 operand and result end in the physical tile shape.
// Neither is a tile operand of an HMX kernel. Both use the default alignment.
// RUN: iree-opt --iree-hexagon-enable-vtcm-tiling --iree-hexagon-enable-hmx-matmul \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-promote-dma-tag-alloc-to-stack --mlir-print-assume-verified \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s
// CHECK-LABEL: func.func @negate(
// CHECK-COUNT-2: hexagonmem.alloc() : memref<16x32x2xf16, 1>

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Constant">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
#executable_target_embedded_elf_hexagon = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

hal.executable private @ordinary_vtcm {
  hal.executable.variant public @embedded_elf_hexagon target(#executable_target_embedded_elf_hexagon) {
    hal.executable.export public @negate ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @negate() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x2xf16>>
        %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x2xf16>>
        %input = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [16, 32, 2], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x2xf16>> -> tensor<16x32x2xf16>
        %init = tensor.empty() : tensor<16x32x2xf16>
        %neg = linalg.generic {indexing_maps = [affine_map<(b,m,n)->(b,m,n)>, affine_map<(b,m,n)->(b,m,n)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%input : tensor<16x32x2xf16>) outs(%init : tensor<16x32x2xf16>) {
          ^bb0(%x: f16, %y: f16):
            %v = arith.negf %x : f16
            linalg.yield %v : f16
        } -> tensor<16x32x2xf16>
        iree_tensor_ext.dispatch.tensor.store %neg, %2, offsets = [0, 0, 0], sizes = [16, 32, 2], strides = [1, 1, 1] : tensor<16x32x2xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x2xf16>>
        return
      }
    }
  }
}
