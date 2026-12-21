// Keep the VTCM tile search's estimate and codegen's lowered allocation total
// in agreement for roots other than HMX matmuls, as
// hexagon_hmx_vtcm_accounting.mlir does for HMX. If an equality check fails,
// inspect the allocations and update the estimate or the lowering to restore
// the contract. The one known gap is pinned where it occurs: the model counts
// a buffer for a row reduction's accumulator, which only a reduction split
// across threads needs. Otherwise the sums accumulate in the fill's buffer or
// in registers. NOCOPY checks that no staging copy of the chosen tiles falls
// back to the scalar memrefCopy.

// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-vtcm-plan \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %s -o /dev/null 2>&1 | FileCheck %s
// RUN: iree-opt --split-input-file --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --allow-empty --check-prefix=NOCOPY
// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-vtcm-plan --iree-hexagon-enable-double-buffering=false \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SINGLE
// RUN: iree-opt --split-input-file --mlir-disable-threading --iree-hexagon-report-vtcm-plan --iree-hexagon-vtcm-tile-budget-bytes=524288 \
// RUN:   --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-hexagon-configuration-pipeline,iree-hexagon-translation-pipeline)))' \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TIGHT

// NOCOPY-NOT: memrefCopy

// A softmax over rows of 4096: one batch per tile keeps every slice a single
// DMA, double-buffered. The fill-fed max and sum each take two buffers.
// CHECK-LABEL: VTCM plan @softmax_16x1024x4096 tile={{\[}}1, 64, 4096]
// CHECK: estimated VTCM bytes: [[CHECK_SOFTMAX_16X1024X4096:[0-9]+]]
// CHECK: hal.executable.export public @softmax_16x1024x4096
// CHECK: vtcm_bytes = [[CHECK_SOFTMAX_16X1024X4096]]>
// SINGLE-LABEL: VTCM plan @softmax_16x1024x4096 tile={{\[}}1, 128, 4096]
// SINGLE: estimated VTCM bytes: [[SINGLE_SOFTMAX_16X1024X4096:[0-9]+]]
// SINGLE: hal.executable.export public @softmax_16x1024x4096
// SINGLE: vtcm_bytes = [[SINGLE_SOFTMAX_16X1024X4096]]>
// TIGHT-LABEL: VTCM plan @softmax_16x1024x4096 tile={{\[}}1, 8, 4096]
// TIGHT: estimated VTCM bytes: [[TIGHT_SOFTMAX_16X1024X4096:[0-9]+]]
// TIGHT: hal.executable.export public @softmax_16x1024x4096
// TIGHT: vtcm_bytes = [[TIGHT_SOFTMAX_16X1024X4096]]>
hal.executable public @softmax_16x1024x4096 {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @softmax_16x1024x4096 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @softmax_16x1024x4096() {
        %c0 = arith.constant 0 : index
        %in = hal.interface.binding.subspan layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1024x4096xf16>>
        %out = hal.interface.binding.subspan layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x1024x4096xf16>>
        %0 = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, 0, 0], sizes = [16, 1024, 4096], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1024x4096xf16>> -> tensor<16x1024x4096xf16>
        %1 = tensor.empty() : tensor<16x1024x4096xf16>
        %2 = tensor.empty() : tensor<16x1024x4096xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%0 : tensor<16x1024x4096xf16>) outs(%2 : tensor<16x1024x4096xf32>) {
        ^bb0(%a: f16, %b: f32):
          %e = arith.extf %a : f16 to f32
          linalg.yield %e : f32
        } -> tensor<16x1024x4096xf32>
        %4 = linalg.softmax dimension(2) ins(%3 : tensor<16x1024x4096xf32>) outs(%2 : tensor<16x1024x4096xf32>) -> tensor<16x1024x4096xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%4 : tensor<16x1024x4096xf32>) outs(%1 : tensor<16x1024x4096xf16>) {
        ^bb0(%a: f32, %b: f16):
          %t = arith.truncf %a : f32 to f16
          linalg.yield %t : f16
        } -> tensor<16x1024x4096xf16>
        iree_tensor_ext.dispatch.tensor.store %5, %out, offsets = [0, 0, 0], sizes = [16, 1024, 4096], strides = [1, 1, 1] : tensor<16x1024x4096xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x1024x4096xf16>>
        return
      }
    }
  }
}

// -----

// A transpose of the outer dimensions. Double-buffered, the [1024, 4, 72]
// load slice is a single 2-D DMA of 1024 rows. Without double buffering,
// hexmem-cpy-to-dma copies a static strided slice as one 2-D DMA per slab of
// its two innermost dimensions: that load would take 1024 descriptors, so the
// search takes whole rows of 16 and a store split into 16 slabs instead.
// CHECK-LABEL: VTCM plan @transpose_1024x16x72 tile={{\[}}1024, 4, 72]
// CHECK: estimated VTCM bytes: [[CHECK_TRANSPOSE_1024X16X72:[0-9]+]]
// CHECK: hal.executable.export public @transpose_1024x16x72
// CHECK: vtcm_bytes = [[CHECK_TRANSPOSE_1024X16X72]]>
// SINGLE-LABEL: VTCM plan @transpose_1024x16x72 tile={{\[}}512, 16, 72]
// SINGLE: estimated VTCM bytes: [[SINGLE_TRANSPOSE_1024X16X72:[0-9]+]]
// SINGLE-NOT: warning: no all-DMA VTCM staging tile
// SINGLE: hal.executable.export public @transpose_1024x16x72
// SINGLE: vtcm_bytes = [[SINGLE_TRANSPOSE_1024X16X72]]>
// TIGHT-LABEL: VTCM plan @transpose_1024x16x72 tile={{\[}}512, 1, 72]
// TIGHT: estimated VTCM bytes: [[TIGHT_TRANSPOSE_1024X16X72:[0-9]+]]
// TIGHT: hal.executable.export public @transpose_1024x16x72
// TIGHT: vtcm_bytes = [[TIGHT_TRANSPOSE_1024X16X72]]>
hal.executable public @transpose_1024x16x72 {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @transpose_1024x16x72 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @transpose_1024x16x72() {
        %c0 = arith.constant 0 : index
        %cst = arith.constant 0.125 : f16
        %in = hal.interface.binding.subspan layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x16x72xf16>>
        %out = hal.interface.binding.subspan layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x1024x72xf16>>
        %0 = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, 0, 0], sizes = [1024, 16, 72], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x16x72xf16>> -> tensor<1024x16x72xf16>
        %1 = tensor.empty() : tensor<16x1024x72xf16>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d0, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%0 : tensor<1024x16x72xf16>) outs(%1 : tensor<16x1024x72xf16>) {
        ^bb0(%a: f16, %b: f16):
          %m = arith.mulf %a, %cst : f16
          linalg.yield %m : f16
        } -> tensor<16x1024x72xf16>
        iree_tensor_ext.dispatch.tensor.store %2, %out, offsets = [0, 0, 0], sizes = [16, 1024, 72], strides = [1, 1, 1] : tensor<16x1024x72xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x1024x72xf16>>
        return
      }
    }
  }
}

// -----

// A fill-fed row reduction and an elementwise consumer of both inputs.
// CHECK-LABEL: VTCM plan @center_rows_4096x1152 tile={{\[}}256, 1152]
// CHECK: estimated VTCM bytes: [[CHECK_CENTER_ROWS_4096X1152:[0-9]+]]
// CHECK: hal.executable.export public @center_rows_4096x1152
// CHECK: vtcm_bytes = [[CHECK_CENTER_ROWS_4096X1152]]>
// SINGLE-LABEL: VTCM plan @center_rows_4096x1152 tile={{\[}}512, 1152]
// SINGLE: estimated VTCM bytes: [[SINGLE_CENTER_ROWS_4096X1152:[0-9]+]]
// SINGLE: hal.executable.export public @center_rows_4096x1152
// SINGLE: vtcm_bytes = [[SINGLE_CENTER_ROWS_4096X1152]]>
// At 32 rows only the consumer is split across threads: the estimate counts
// the accumulator of 32 f32 sums, 128 bytes, that codegen does not allocate.
// TIGHT-LABEL: VTCM plan @center_rows_4096x1152 tile={{\[}}32, 1152]
// TIGHT: estimated VTCM bytes: [[#TIGHT_CENTER_ROWS_4096X1152:]]
// TIGHT: hal.executable.export public @center_rows_4096x1152
// TIGHT: vtcm_bytes = [[#TIGHT_CENTER_ROWS_4096X1152 - 128]]>
hal.executable public @center_rows_4096x1152 {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @center_rows_4096x1152 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @center_rows_4096x1152() {
        %c0 = arith.constant 0 : index
        %n = arith.constant 1.152000e+03 : f32
        %zero = arith.constant 0.000000e+00 : f32
        %in = hal.interface.binding.subspan layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x1152xf16>>
        %out = hal.interface.binding.subspan layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x1152xf32>>
        %0 = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, 0], sizes = [4096, 1152], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x1152xf16>> -> tensor<4096x1152xf16>
        %1 = tensor.empty() : tensor<4096x1152xf32>
        %2 = tensor.empty() : tensor<4096xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%0 : tensor<4096x1152xf16>) outs(%1 : tensor<4096x1152xf32>) {
        ^bb0(%a: f16, %b: f32):
          %e = arith.extf %a : f16 to f32
          linalg.yield %e : f32
        } -> tensor<4096x1152xf32>
        %4 = linalg.fill ins(%zero : f32) outs(%2 : tensor<4096xf32>) -> tensor<4096xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<4096x1152xf32>) outs(%4 : tensor<4096xf32>) {
        ^bb0(%a: f32, %b: f32):
          %s = arith.addf %a, %b : f32
          linalg.yield %s : f32
        } -> tensor<4096xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %5 : tensor<4096x1152xf32>, tensor<4096xf32>) outs(%1 : tensor<4096x1152xf32>) {
        ^bb0(%a: f32, %b: f32, %c: f32):
          %m = arith.divf %b, %n : f32
          %d = arith.subf %a, %m : f32
          linalg.yield %d : f32
        } -> tensor<4096x1152xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %out, offsets = [0, 0], sizes = [4096, 1152], strides = [1, 1] : tensor<4096x1152xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x1152xf32>>
        return
      }
    }
  }
}

// -----

// An RMS norm over a dynamic number of rows. HexagonPeelPass peels the tile
// loop: the full tiles stage static slices, and the remainder loop allocates
// a second set of buffers at the size of the remainder. The root's fill
// stays in the loop and is folded into the reduction. The reduction runs on
// one thread and its sums stay in registers: the estimate counts their
// accumulator, one f32 per row, for the full tiles and the remainder alike.
// CHECK-LABEL: VTCM plan @rms_norm_dynamic_rows tile={{\[}}64, 2560]
// CHECK: estimated VTCM bytes: [[#CHECK_RMS_NORM_DYNAMIC_ROWS:]]
// CHECK: hal.executable.export public @rms_norm_dynamic_rows
// CHECK: vtcm_bytes = [[#CHECK_RMS_NORM_DYNAMIC_ROWS - 512]]>
// SINGLE-LABEL: VTCM plan @rms_norm_dynamic_rows tile={{\[}}64, 2560]
// SINGLE: estimated VTCM bytes: [[#SINGLE_RMS_NORM_DYNAMIC_ROWS:]]
// SINGLE: hal.executable.export public @rms_norm_dynamic_rows
// SINGLE: vtcm_bytes = [[#SINGLE_RMS_NORM_DYNAMIC_ROWS - 512]]>
// TIGHT-LABEL: VTCM plan @rms_norm_dynamic_rows tile={{\[}}16, 2560]
// TIGHT: estimated VTCM bytes: [[#TIGHT_RMS_NORM_DYNAMIC_ROWS:]]
// TIGHT: hal.executable.export public @rms_norm_dynamic_rows
// TIGHT: vtcm_bytes = [[#TIGHT_RMS_NORM_DYNAMIC_ROWS - 256]]>
hal.executable public @rms_norm_dynamic_rows {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @rms_norm_dynamic_rows ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @rms_norm_dynamic_rows() {
        %c0 = arith.constant 0 : index
        %zero = arith.constant 0.000000e+00 : f32
        %n = arith.constant 2.560000e+03 : f32
        %eps = arith.constant 9.99999997E-7 : f32
        %rows_i32 = hal.interface.constant.load layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %rows_idx = arith.index_castui %rows_i32 : i32 to index
        %rows_bounded = util.assume.int %rows_idx<umin = 1, umax = 4096> : index
        %rows = iree_tensor_ext.dispatch.workload.ordinal %rows_bounded, 0 : index
        %in = hal.interface.binding.subspan layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x2560xf16>>{%rows}
        %w = hal.interface.binding.subspan layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2560xf32>>
        %out = hal.interface.binding.subspan layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x2560xf16>>{%rows}
        %0 = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, 0], sizes = [%rows, 2560], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x2560xf16>>{%rows} -> tensor<?x2560xf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %w, offsets = [0], sizes = [2560], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2560xf32>> -> tensor<2560xf32>
        %2 = tensor.empty(%rows) : tensor<?x2560xf16>
        %3 = tensor.empty(%rows) : tensor<?xf32>
        %4 = tensor.empty(%rows) : tensor<?x2560xf32>
        %5 = linalg.fill ins(%zero : f32) outs(%3 : tensor<?xf32>) -> tensor<?xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%0 : tensor<?x2560xf16>) outs(%4 : tensor<?x2560xf32>) {
        ^bb0(%a: f16, %b: f32):
          %e = arith.extf %a : f16 to f32
          linalg.yield %e : f32
        } -> tensor<?x2560xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%6 : tensor<?x2560xf32>) outs(%5 : tensor<?xf32>) {
        ^bb0(%a: f32, %b: f32):
          %sq = arith.mulf %a, %a : f32
          %s = arith.addf %sq, %b : f32
          linalg.yield %s : f32
        } -> tensor<?xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%6, %7, %1 : tensor<?x2560xf32>, tensor<?xf32>, tensor<2560xf32>) outs(%2 : tensor<?x2560xf16>) {
        ^bb0(%a: f32, %ss: f32, %g: f32, %b: f16):
          %m = arith.divf %ss, %n : f32
          %me = arith.addf %m, %eps : f32
          %r = math.rsqrt %me : f32
          %x = arith.mulf %a, %r : f32
          %y = arith.mulf %x, %g : f32
          %t = arith.truncf %y : f32 to f16
          linalg.yield %t : f16
        } -> tensor<?x2560xf16>
        iree_tensor_ext.dispatch.tensor.store %8, %out, offsets = [0, 0], sizes = [%rows, 2560], strides = [1, 1] : tensor<?x2560xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x2560xf16>>{%rows}
        return
      }
    }
  }
}

// -----

// CHECK-LABEL: VTCM plan @truncate_262208 tile={{\[}}262208]
// CHECK: estimated VTCM bytes: [[CHECK_TRUNCATE_262208:[0-9]+]]
// CHECK: hal.executable.export public @truncate_262208
// CHECK: vtcm_bytes = [[CHECK_TRUNCATE_262208]]>
// SINGLE-LABEL: VTCM plan @truncate_262208 tile={{\[}}262208]
// SINGLE: estimated VTCM bytes: [[SINGLE_TRUNCATE_262208:[0-9]+]]
// SINGLE: hal.executable.export public @truncate_262208
// SINGLE: vtcm_bytes = [[SINGLE_TRUNCATE_262208]]>
// TIGHT-LABEL: VTCM plan @truncate_262208 tile={{\[}}15424]
// TIGHT: estimated VTCM bytes: [[TIGHT_TRUNCATE_262208:[0-9]+]]
// TIGHT: hal.executable.export public @truncate_262208
// TIGHT: vtcm_bytes = [[TIGHT_TRUNCATE_262208]]>
hal.executable public @truncate_262208 {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @truncate_262208 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @truncate_262208() {
        %c0 = arith.constant 0 : index
        %in = hal.interface.binding.subspan layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262208xf32>>
        %out = hal.interface.binding.subspan layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262208xf16>>
        %0 = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0], sizes = [262208], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262208xf32>> -> tensor<262208xf32>
        %1 = tensor.empty() : tensor<262208xf16>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0 : tensor<262208xf32>) outs(%1 : tensor<262208xf16>) {
        ^bb0(%a: f32, %b: f16):
          %t = arith.truncf %a : f32 to f16
          linalg.yield %t : f16
        } -> tensor<262208xf16>
        iree_tensor_ext.dispatch.tensor.store %2, %out, offsets = [0], sizes = [262208], strides = [1] : tensor<262208xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262208xf16>>
        return
      }
    }
  }
}

// -----

// CHECK-LABEL: VTCM plan @truncate_dynamic tile={{\[}}16384]
// CHECK: estimated VTCM bytes: [[CHECK_TRUNCATE_DYNAMIC:[0-9]+]]
// CHECK: hal.executable.export public @truncate_dynamic
// CHECK: vtcm_bytes = [[CHECK_TRUNCATE_DYNAMIC]]>
// SINGLE-LABEL: VTCM plan @truncate_dynamic tile={{\[}}16384]
// SINGLE: estimated VTCM bytes: [[SINGLE_TRUNCATE_DYNAMIC:[0-9]+]]
// SINGLE: hal.executable.export public @truncate_dynamic
// SINGLE: vtcm_bytes = [[SINGLE_TRUNCATE_DYNAMIC]]>
// TIGHT-LABEL: VTCM plan @truncate_dynamic tile={{\[}}16384]
// TIGHT: estimated VTCM bytes: [[TIGHT_TRUNCATE_DYNAMIC:[0-9]+]]
// TIGHT: hal.executable.export public @truncate_dynamic
// TIGHT: vtcm_bytes = [[TIGHT_TRUNCATE_DYNAMIC]]>
hal.executable public @truncate_dynamic {
  hal.executable.variant public @embedded_elf_hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>) {
    hal.executable.export public @truncate_dynamic ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @truncate_dynamic() {
        %c0 = arith.constant 0 : index
        %n_i32 = hal.interface.constant.load layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %n_idx = arith.index_castui %n_i32 : i32 to index
        %n_bounded = util.assume.int %n_idx<umin = 1, umax = 65536> : index
        %n = iree_tensor_ext.dispatch.workload.ordinal %n_bounded, 0 : index
        %in = hal.interface.binding.subspan layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xf32>>{%n}
        %out = hal.interface.binding.subspan layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(128) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xf16>>{%n}
        %0 = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0], sizes = [%n], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xf32>>{%n} -> tensor<?xf32>
        %1 = tensor.empty(%n) : tensor<?xf16>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0 : tensor<?xf32>) outs(%1 : tensor<?xf16>) {
        ^bb0(%a: f32, %b: f16):
          %t = arith.truncf %a : f32 to f16
          linalg.yield %t : f16
        } -> tensor<?xf16>
        iree_tensor_ext.dispatch.tensor.store %2, %out, offsets = [0], sizes = [%n], strides = [1] : tensor<?xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xf16>>{%n}
        return
      }
    }
  }
}
