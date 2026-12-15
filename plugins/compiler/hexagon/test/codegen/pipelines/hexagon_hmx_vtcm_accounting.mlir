// RUN: split-file %s %t
// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-hmx-vtcm \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-select-lowering-strategy,iree-hexagon-annotate-dispatch-resources %t/accounting.mlir -o /dev/null 2>&1 | FileCheck %s
// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-hmx-vtcm --iree-hexagon-defer-hmx-unpack \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %t/accounting.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefix=DEFER
// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-hmx-vtcm --iree-hexagon-enable-hmx-in-place=false \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %t/accounting.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefix=DISJOINT
// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-hmx-vtcm --iree-hexagon-enable-double-buffering=false \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %t/accounting.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefix=SINGLE
// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-hmx-vtcm --iree-hexagon-hmx-vtcm-tile-budget-bytes=2633728 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-select-lowering-strategy,iree-hexagon-annotate-dispatch-resources %t/accounting.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefixes=EDGE,FITS
// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-hmx-vtcm --iree-hexagon-hmx-vtcm-tile-budget-bytes=2633727 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-select-lowering-strategy,iree-hexagon-annotate-dispatch-resources %t/accounting.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefixes=EDGE,BELOW
// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-hmx-vtcm --iree-hexagon-hmx-vtcm-tile-budget-bytes=471040 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %t/accounting.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefix=SLOTS
// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-hmx-vtcm --iree-hexagon-hmx-vtcm-tile-budget-bytes=1048576 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %t/accounting.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefix=TIGHT
// RUN: iree-compile %t/ragged.mlir --iree-hal-target-device=hexagon --iree-hexagon-report-hmx-vtcm --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-enable-hmx-in-place --iree-hexagon-vtcm-capacity-bytes=34500 --mlir-disable-threading --mlir-print-assume-verified --mlir-print-ir-before=iree-hexagon-vtcm-tiling --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources -o %t/ragged.vmfb 2>&1 | FileCheck %s --check-prefix=RAGGED
// RUN: iree-compile %t/ragged.mlir --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-enable-hmx-in-place --iree-hexagon-vtcm-capacity-bytes=4194304 --mlir-print-assume-verified --compile-to=executable-configurations -o - | FileCheck %s --check-prefix=ROOMY

//--- accounting.mlir
// Keep the planner's VTCM estimate and codegen's lowered allocation total in
// agreement. If an equality check fails, inspect the allocations and update
// the estimate or lowering to restore the contract.
//
// A 128x3072 projection with K=1024, a transposed RHS and f16 output.
// The unpack writes directly to the two f16 store slots.
// CHECK-LABEL: HMX VTCM plan @projection_128x3072x1024
// CHECK: staged operand 2: 0 x 262144 = 0
// CHECK: consumer output: 2 x 131072 = 262144
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @projection_128x3072x1024
// CHECK: vtcm_bytes = [[ESTIMATE]]>
// CHECK-DAG: hexagonmem.alloc() : memref<2x128x512xf16, 1>

// Disabling double buffering releases one RHS slot and one store slot. The
// search spends the freed space on a wider N tile (768 instead of 512).
// SINGLE-LABEL: HMX VTCM plan @projection_128x3072x1024 tile=[128, 768, 1024]
// SINGLE: staged operand 1: 1 x 1572864 = 1572864
// SINGLE: staged operand 2: 0 x 393216 = 0
// SINGLE: consumer output: 1 x 196608 = 196608
// SINGLE: estimated VTCM bytes: [[SINGLE_BYTES:[0-9]+]]
// SINGLE: IR Dump After HexagonAnnotateDispatchResourcesPass
// SINGLE: hal.executable.export public @projection_128x3072x1024
// SINGLE: vtcm_bytes = [[SINGLE_BYTES]]>

// The deferred grid can write the f16 store destination directly.
// DEFER-LABEL: HMX VTCM plan @projection_128x3072x1024
// DEFER: estimated VTCM bytes: [[BYTES:[0-9]+]]
// DEFER: hal.executable.export public @projection_128x3072x1024
// DEFER: vtcm_bytes = [[BYTES]]>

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

// A 128x2048 projection with K=640 accumulates into a nonzero f32 init.
// The f32 tile remains live alongside the f16 store slots.
// CHECK-LABEL: HMX VTCM plan @projection_128x2048x640
// CHECK: staged operand 2: 1 x 262144 = 262144
// CHECK: consumer output: 2 x 131072 = 262144
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @projection_128x2048x640
// CHECK: vtcm_bytes = [[ESTIMATE]]>
// CHECK-DAG: hexagonmem.alloc() : memref<128x512xf32, 1>
// CHECK-DAG: hexagonmem.alloc() : memref<2x128x512xf16, 1>

// The deferred unpack reads the hoisted f32 fill and updates a private copy.
// DEFER-LABEL: HMX VTCM plan @projection_128x2048x640
// DEFER: estimated VTCM bytes: [[BYTES:[0-9]+]]
// DEFER: hal.executable.export public @projection_128x2048x640
// DEFER: vtcm_bytes = [[BYTES]]>

#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
hal.executable public @projection_short_k {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @projection_128x2048x640 ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @projection_128x2048x640() {
        %cst = arith.constant 1.000000e+00 : f32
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

// A single aligned tile has two private f16 inputs. Sharing removes their
// compact staging allocations. Each input still needs its packed grid.
// CHECK-LABEL: HMX VTCM plan @single_tile
// CHECK: staged operand 0: 0 x 2048 = 0
// CHECK: staged operand 1: 0 x 2048 = 0
// CHECK: packed A: 2048
// CHECK: packed B: 2048
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: linalg.matmul {{.*}}pack_in_staging_buffer = [0, 1]
// CHECK: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @single_tile
// CHECK: vtcm_bytes = [[ESTIMATE]]>
// DISJOINT-LABEL: HMX VTCM plan @single_tile
// DISJOINT: staged operand 0: 1 x 2048 = 2048
// DISJOINT: staged operand 1: 1 x 2048 = 2048
// DISJOINT: estimated VTCM bytes: [[DISJOINT_BYTES:[0-9]+]]
// DISJOINT: hal.executable.export public @single_tile
// DISJOINT: vtcm_bytes = [[DISJOINT_BYTES]]>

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

// -----

// With B, M and N staged whole, unpack writes the transposed f16 tile directly.
// CHECK-LABEL: HMX VTCM plan @transpose_and_narrow
// CHECK: consumer output: 1 x 524288 = 524288
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: IR Dump After HexagonAnnotateDispatchResourcesPass
// CHECK: hal.executable.export public @transpose_and_narrow
// CHECK: vtcm_bytes = [[ESTIMATE]]>
// CHECK-DAG: hexagonmem.alloc() : memref<128x32x64xf16, 1>

// A batch tile and an N tile give two nested staging loops. The inner
// loop's rank-three copies stay synchronous, which also prevents outer
// prefetch. At this budget both the selected tile and pack placement are
// pinned: the total includes one slot each for A, B and the narrow output.
// SLOTS-LABEL: HMX VTCM plan @transpose_and_narrow tile=[8, 128, 32, 128]
// SLOTS: staged operand 0: 1 x 262144
// SLOTS: staged operand 1: 1 x 65536
// SLOTS: staged operand 2: 0 x 131072
// SLOTS: consumer output: 1 x 65536
// SLOTS: packed A: 8192
// SLOTS: packed B: 65536
// SLOTS: estimated VTCM bytes: 471040
// SLOTS: hal.executable.export public @transpose_and_narrow
// SLOTS: vtcm_bytes = 471040>

// At 1 MiB the search can spend the released slots on a different pack
// placement. Check the allocation total for whichever configuration wins.
// TIGHT-LABEL: HMX VTCM plan @transpose_and_narrow
// TIGHT: estimated VTCM bytes: [[TIGHT_BYTES:[0-9]+]]
// TIGHT: hal.executable.export public @transpose_and_narrow
// TIGHT: vtcm_bytes = [[TIGHT_BYTES]]>

// At exactly 2,633,728 bytes the whole packed B grid fits. One byte below,
// the same logical tile fits by packing B a strip at a time.
// EDGE-LABEL: HMX VTCM plan @transpose_and_narrow tile=[32, 128, 64, 128]
// FITS: packed B: 524288
// BELOW: packed B: 8192
// EDGE: estimated VTCM bytes: [[EDGE_BYTES:[0-9]+]]
// EDGE: IR Dump After HexagonSelectLoweringStrategyPass
// FITS: linalg.batch_matmul {{.*}}pack_at_hmx = [0]
// BELOW: linalg.batch_matmul {{.*}}pack_at_hmx = [0, 1]
// EDGE: IR Dump After HexagonAnnotateDispatchResourcesPass
// EDGE: hal.executable.export public @transpose_and_narrow
// EDGE: vtcm_bytes = [[EDGE_BYTES]]>

#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
hal.executable public @transpose_epilogue {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @transpose_and_narrow ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @transpose_and_narrow() {
        %cst = arith.constant 0.000000e+00 : f32
        %c524416 = arith.constant 524416 : index
        %c1966208 = arith.constant 1966208 : index
        %c2490496 = arith.constant 2490496 : index
        %0 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(128) offset(%c524416) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x128x128xf16>>
        %1 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(128) offset(%c1966208) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x128x64xf16>>
        %2 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(128) offset(%c2490496) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x32x64xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [32, 128, 128], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x128x128xf16>> -> tensor<32x128x128xf16>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [32, 128, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x128x64xf16>> -> tensor<32x128x64xf16>
        %5 = tensor.empty() : tensor<128x32x64xf16>
        %6 = tensor.empty() : tensor<32x128x64xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<32x128x64xf32>) -> tensor<32x128x64xf32>
        %8 = linalg.batch_matmul ins(%3, %4 : tensor<32x128x128xf16>, tensor<32x128x64xf16>) outs(%7 : tensor<32x128x64xf32>) -> tensor<32x128x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d0, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%8 : tensor<32x128x64xf32>) outs(%5 : tensor<128x32x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.truncf %in : f32 to f16
          linalg.yield %10 : f16
        } -> tensor<128x32x64xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0, 0], sizes = [128, 32, 64], strides = [1, 1, 1] : tensor<128x32x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x32x64xf16>>
        return
      }
    }
  }
}

// -----

// Each B tile is contiguous and varies with N. The f16 store in the same
// loop has a 65536-byte DDR row stride, one greater than the descriptor
// field permits. Both transfers must stay single buffered.
// CHECK-LABEL: HMX VTCM plan @strided_output
// CHECK: staged operand 1: 1 x
// CHECK: consumer output: 1 x
// CHECK: estimated VTCM bytes: [[STRIDED_BYTES:[0-9]+]]
// CHECK: hal.executable.export public @strided_output
// CHECK: vtcm_bytes = [[STRIDED_BYTES]]>

#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
hal.executable public @projection_wide_n {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @strided_output ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @strided_output() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %5 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x1024xf16>>
        %6 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(128) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072x1024xf16>>
        %7 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x32768xf16>>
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
        iree_tensor_ext.dispatch.tensor.store %14, %7, offsets = [0, 0], sizes = [128, 3072], strides = [1, 1] : tensor<128x3072xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x32768xf16>>
        return
      }
    }
  }
}

// -----

// Widening needs one f16 intermediate and a separate f32 store destination.
// The chosen tile must fit the hard capacity after both are allocated.
// CHECK-LABEL: HMX VTCM plan @widening_store
// CHECK: estimated VTCM bytes: [[WIDEN:[0-9]+]]
// CHECK: hal.executable.export public @widening_store
// CHECK: vtcm_bytes = [[WIDEN]]>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
hal.executable public @widening_dispatch {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @widening_store ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @widening_store() {
        %cst = arith.constant 0.000000e+00 : f16
        %c0 = arith.constant 0 : index
        %5 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x16xf16>>
        %6 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(128) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536x16xf16>>
        %7 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x1536xf32>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [1024, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x16xf16>> -> tensor<1024x16xf16>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [1536, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536x16xf16>> -> tensor<1536x16xf16>
        %10 = tensor.empty() : tensor<1024x1536xf32>
        %11 = tensor.empty() : tensor<1024x1536xf16>
        %12 = linalg.fill ins(%cst : f16) outs(%11 : tensor<1024x1536xf16>) -> tensor<1024x1536xf16>
        %13 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%8, %9 : tensor<1024x16xf16>, tensor<1536x16xf16>) outs(%12 : tensor<1024x1536xf16>) -> tensor<1024x1536xf16>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%13 : tensor<1024x1536xf16>) outs(%10 : tensor<1024x1536xf32>) {
        ^bb0(%in: f16, %out: f32):
          %15 = arith.extf %in : f16 to f32
          linalg.yield %15 : f32
        } -> tensor<1024x1536xf32>
        iree_tensor_ext.dispatch.tensor.store %14, %7, offsets = [0, 0], sizes = [1024, 1536], strides = [1, 1] : tensor<1024x1536xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x1536xf32>>
        return
      }
    }
  }
}

//--- ragged.mlir

// The compact buffers occupy 3968, 12288 and 6016 bytes after rounding
// their individual payloads. Omitting that rounding would select a schedule
// requiring 34560 bytes at a hard limit of 34500.
// RAGGED: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// RAGGED: linalg.matmul {{.*}}pack_at_hmx = [1], pack_in_staging_buffer = [0]
// RAGGED: vtcm_bytes = [[ESTIMATE]]>
// ROOMY: linalg.matmul
// ROOMY-NOT: pack_in_staging_buffer
// ROOMY-SAME: vtcm = [31, 97, 63]

func.func @ragged(%a: tensor<31x63xf16>, %b: tensor<63x97xf16>) -> tensor<31x97xf16> {
   %zero = arith.constant 0.0 : f16
   %e = tensor.empty() : tensor<31x97xf16>
   %i = linalg.fill ins(%zero : f16) outs(%e : tensor<31x97xf16>) -> tensor<31x97xf16>
   %v = linalg.matmul  ins(%a, %b : tensor<31x63xf16>, tensor<63x97xf16>) outs(%i : tensor<31x97xf16>) -> tensor<31x97xf16>
   return %v : tensor<31x97xf16>
}
