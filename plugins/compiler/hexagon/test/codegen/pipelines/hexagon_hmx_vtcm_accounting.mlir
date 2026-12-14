// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-hmx-vtcm \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %s -o /dev/null 2>&1 | FileCheck %s

// Keep the planner's VTCM estimate and codegen's lowered allocation total in
// agreement. If an equality check fails, inspect the allocations and update
// the estimate or lowering to restore the contract.
//
// A 128x3072 projection with K=1024, a transposed RHS and f16 output.
// One f32 accumulator tile and two f16 store slots occupy the same space
// as two f32 output slots.
// CHECK-LABEL: HMX VTCM plan @projection_128x3072x1024
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @projection_128x3072x1024
// CHECK: vtcm_bytes = [[ESTIMATE]]>
// CHECK-DAG: hexagonmem.alloc() : memref<128x384xf32, 1>
// CHECK-DAG: hexagonmem.alloc() : memref<2x128x384xf16, 1>

#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
hal.executable public @projection_wide_n {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @projection_128x3072x1024 ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @projection_128x3072x1024() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %5 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x1024xf16>>
        %6 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(128) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072x1024xf16>>
        %7 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x3072xf16>>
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

// A 128x2048 projection with K=640 and the same narrowing epilogue.
// CHECK-LABEL: HMX VTCM plan @projection_128x2048x640
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @projection_128x2048x640
// CHECK: vtcm_bytes = [[ESTIMATE]]>
// CHECK-DAG: hexagonmem.alloc() : memref<128x512xf32, 1>
// CHECK-DAG: hexagonmem.alloc() : memref<2x128x512xf16, 1>

#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
hal.executable public @projection_short_k {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @projection_128x2048x640 ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @projection_128x2048x640() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %5 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x640xf16>>
        %6 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(128) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x640xf16>>
        %7 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x2048xf16>>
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

// -----

// A single aligned tile with no output conversion.
// CHECK-LABEL: HMX VTCM plan @single_tile
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @single_tile
// CHECK: vtcm_bytes = [[ESTIMATE]]>

#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
hal.executable private @single_tile_executable {
  hal.executable.variant public @hexagon target(#target) {
    hal.executable.export public @single_tile ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @single_tile() {
        %c0 = arith.constant 0 : index
        %zero = arith.constant 0.0 : f32
        %lhs = hal.interface.binding.subspan layout(#layout) binding(0) alignment(128) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32xf16>>
        %rhs = hal.interface.binding.subspan layout(#layout) binding(1) alignment(128) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32xf16>>
        %out = hal.interface.binding.subspan layout(#layout) binding(2) alignment(128) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x32xf32>>
        %a = iree_tensor_ext.dispatch.tensor.load %lhs, offsets = [0, 0], sizes = [32, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32xf16>> -> tensor<32x32xf16>
        %b = iree_tensor_ext.dispatch.tensor.load %rhs, offsets = [0, 0], sizes = [32, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32xf16>> -> tensor<32x32xf16>
        %empty = tensor.empty() : tensor<32x32xf32>
        %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
        %product = linalg.matmul ins(%a, %b : tensor<32x32xf16>, tensor<32x32xf16>) outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
        iree_tensor_ext.dispatch.tensor.store %product, %out, offsets = [0, 0], sizes = [32, 32], strides = [1, 1] : tensor<32x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x32xf32>>
        return
      }
    }
  }
}

// -----

// A partial N tile pads the packed RHS while the f32 output keeps 16 columns.
// CHECK-LABEL: HMX VTCM plan @partial_n
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @partial_n
// CHECK: vtcm_bytes = [[ESTIMATE]]>

#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
hal.executable private @partial_n_executable {
  hal.executable.variant public @hexagon target(#target) {
    hal.executable.export public @partial_n ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @partial_n() {
        %c0 = arith.constant 0 : index
        %zero = arith.constant 0.0 : f32
        %lhs = hal.interface.binding.subspan layout(#layout) binding(0) alignment(128) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %rhs = hal.interface.binding.subspan layout(#layout) binding(1) alignment(128) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf16>>
        %out = hal.interface.binding.subspan layout(#layout) binding(2) alignment(128) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16xf32>>
        %a = iree_tensor_ext.dispatch.tensor.load %lhs, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %b = iree_tensor_ext.dispatch.tensor.load %rhs, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf16>> -> tensor<64x16xf16>
        %empty = tensor.empty() : tensor<64x16xf32>
        %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<64x16xf32>) -> tensor<64x16xf32>
        %product = linalg.matmul ins(%a, %b : tensor<64x64xf16>, tensor<64x16xf16>) outs(%init : tensor<64x16xf32>) -> tensor<64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %product, %out, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : tensor<64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16xf32>>
        return
      }
    }
  }
}
