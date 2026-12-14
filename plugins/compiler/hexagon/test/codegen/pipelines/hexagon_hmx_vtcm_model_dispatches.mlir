// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-hmx-vtcm \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %s -o /dev/null 2>&1 | FileCheck %s

// The planner estimates the root's footprint. Check it against the independently
// computed export attribute after lowering. For these transposed-RHS projections
// the two estimated f32 output slots become one f32 tile plus two f16 store slots.

// Extracted from Qwen3-0.6B, dispatch 22. Weight offset assumptions are reduced
// to one invocation. The indexing maps, bindings, fill and truncation are retained.
// CHECK-LABEL: HMX VTCM plan @qwen_projection
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @qwen_projection
// CHECK: vtcm_bytes = [[ESTIMATE]]>
// CHECK-DAG: hexagonmem.alloc() : memref<128x384xf32, 1>
// CHECK-DAG: hexagonmem.alloc() : memref<2x128x384xf16, 1>

#layout = #hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
hal.executable public @main$async_dispatch_22 {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @qwen_projection ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @qwen_projection() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(#layout) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(#layout) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int
            %2[<umin = 855638016, umax = 855638016, udiv = 855638016>],
            %3[<umin = 524416, umax = 524416, udiv = 524416>]
          : index, index
        %5 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x1024xf16>>
        %6 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(128) offset(%4#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072x1024xf16>>
        %7 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(128) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x3072xf16>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [128, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x1024xf16>> -> tensor<128x1024xf16>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [3072, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072x1024xf16>> -> tensor<3072x1024xf16>
        %10 = tensor.empty() : tensor<128x3072xf16>
        %11 = tensor.empty() : tensor<128x3072xf32>
        %12 = linalg.fill ins(%cst : f32) outs(%11 : tensor<128x3072xf32>) -> tensor<128x3072xf32>
        %13 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%8, %9 : tensor<128x1024xf16>, tensor<3072x1024xf16>) outs(%12 : tensor<128x3072xf32>) -> tensor<128x3072xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%13 : tensor<128x3072xf32>) outs(%10 : tensor<128x3072xf16>) {
        ^bb0(%in: f32, %out: f16):
          %15 = arith.truncf %in : f32 to f16
          linalg.yield %15 : f16
        } -> tensor<128x3072xf16>
        iree_tensor_ext.dispatch.tensor.store %14, %7, offsets = [0, 0], sizes = [128, 3072], strides = [1, 1] : tensor<128x3072xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x3072xf16>>
        return
      }
    }
  }
}

// -----

// Extracted from gemma-3-270m-it, dispatch 21. Weight offset assumptions are reduced
// to one invocation. The indexing maps, bindings, fill and truncation are retained.
// CHECK-LABEL: HMX VTCM plan @gemma_projection
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @gemma_projection
// CHECK: vtcm_bytes = [[ESTIMATE]]>
// CHECK-DAG: hexagonmem.alloc() : memref<128x512xf32, 1>
// CHECK-DAG: hexagonmem.alloc() : memref<2x128x512xf16, 1>

#layout = #hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
hal.executable public @main$async_dispatch_21 {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @gemma_projection ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @gemma_projection() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(#layout) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(#layout) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int
            %2[<umin = 192245248, umax = 192245248, udiv = 192245248>],
            %3[<umin = 1015936, umax = 1015936, udiv = 1015936>]
          : index, index
        %5 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x640xf16>>
        %6 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(128) offset(%4#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x640xf16>>
        %7 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(128) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x2048xf16>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [128, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x640xf16>> -> tensor<128x640xf16>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [2048, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x640xf16>> -> tensor<2048x640xf16>
        %10 = tensor.empty() : tensor<128x2048xf16>
        %11 = tensor.empty() : tensor<128x2048xf32>
        %12 = linalg.fill ins(%cst : f32) outs(%11 : tensor<128x2048xf32>) -> tensor<128x2048xf32>
        %13 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%8, %9 : tensor<128x640xf16>, tensor<2048x640xf16>) outs(%12 : tensor<128x2048xf32>) -> tensor<128x2048xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%13 : tensor<128x2048xf32>) outs(%10 : tensor<128x2048xf16>) {
        ^bb0(%in: f32, %out: f16):
          %15 = arith.truncf %in : f32 to f16
          linalg.yield %15 : f16
        } -> tensor<128x2048xf16>
        iree_tensor_ext.dispatch.tensor.store %14, %7, offsets = [0, 0], sizes = [128, 2048], strides = [1, 1] : tensor<128x2048xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x2048xf16>>
        return
      }
    }
  }
}
