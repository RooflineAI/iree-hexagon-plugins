// Non-root compute tiles are selected from each operation's own shape. They do
// not inherit root tiles, cache tiles, or distribution tiles.
//
// The cases are sized for a 2 MiB HMX budget; the second RUN line checks a
// case at the default 4 MiB.
//
// RUN: iree-opt \
// RUN:   --iree-hexagon-enable-hmx-matmul \
// RUN:   --iree-hexagon-hmx-vtcm-tile-budget-bytes=2097152 \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' \
// RUN:   --split-input-file %s | FileCheck %s
// RUN: iree-opt \
// RUN:   --iree-hexagon-enable-hmx-matmul \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=DEFAULT

// RUN: iree-opt --iree-hexagon-enable-hmx-matmul --iree-hexagon-defer-hmx-unpack \
// RUN:   --iree-hexagon-hmx-vtcm-tile-budget-bytes=2097152 \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=DEFERRED
//
// RUN: iree-opt --iree-hexagon-enable-hmx-matmul --iree-hexagon-defer-hmx-unpack \
// RUN:   --iree-hexagon-vtcm-capacity-bytes=2800000 \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=CAPACITY

// RUN: iree-opt --iree-hexagon-enable-hmx-matmul --iree-hexagon-defer-hmx-unpack \
// RUN:   --iree-hexagon-vtcm-capacity-bytes=64000 \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=FALLBACK
//
// The experimental schedule applies to unbatched output grids only. The
// planner can keep its original 2 KiB slot when a VTCM tile has one readout.
// DEFERRED-NOT: unpack_after_hmx
// DEFERRED: func.func @hmx_batch_matmul_shares_vtcm_tile
// DEFERRED: #iree_hexagon.lowering_config<{{.*}}unpack_after_hmx{{.*}}vtcm = [52, 32, 7680]>
// DEFERRED: func.func @hmx_deep_k_keeps_reduction_whole
// DEFERRED-NOT: unpack_after_hmx
// DEFERRED: func.func @hmx_deep_k_overruns_budget


#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// A batch matmul keeps its batch through HMX conversion, so the root has no
// hmx level, and the VTCM tile search picks the batch tile with M, N and K:
// here all four batches share one VTCM tile.
func.func @hmx_batch_matmul_shares_vtcm_tile(%lhs: tensor<4x32x32xf16>, %rhs: tensor<4x32x32xf16>) -> tensor<4x32x32xf16> attributes {hal.executable.target = #target} {
  %cst = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<4x32x32xf16>
  %init = linalg.fill ins(%cst : f16) outs(%empty : tensor<4x32x32xf16>) -> tensor<4x32x32xf16>
  %result = linalg.batch_matmul ins(%lhs, %rhs : tensor<4x32x32xf16>, tensor<4x32x32xf16>) outs(%init : tensor<4x32x32xf16>) -> tensor<4x32x32xf16>
  return %result : tensor<4x32x32xf16>
}
// CHECK-DAG: #[[BATCH_FILL:.+]] = #iree_hexagon.lowering_config<vector_common_parallel = [1, 32, 32]>
// CHECK-DAG: #[[BATCH_ROOT:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0, 0, 0], vector_common_parallel = [1, 32, 32, 0], vtcm = [4, 32, 32, 32]>
// CHECK-DAG: #[[BATCH_TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_hexagon.pipeline<HmxMatmulExpert>>
// CHECK: func.func @hmx_batch_matmul_shares_vtcm_tile(
// CHECK-SAME: translation_info = #[[BATCH_TRANSLATION]]
// CHECK: linalg.fill {lowering_config = #[[BATCH_FILL]]}
// CHECK: linalg.batch_matmul
// CHECK-SAME: lowering_config = #[[BATCH_ROOT]]

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// VTCM tiling stages K whole. HMX planning keeps K = 7680 and picks the
// HMX-aligned M/N tile with the least DDR <-> VTCM traffic within the budget
// (Qwen3-ASR's audio projection): M = 52 stays whole, so the LHS is copied once.
func.func @hmx_deep_k_keeps_reduction_whole(%lhs: tensor<52x7680xf16>, %rhs: tensor<896x7680xf16>) -> tensor<52x896xf32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<52x896xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<52x896xf32>) -> tensor<52x896xf32>
  %result = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%lhs, %rhs : tensor<52x7680xf16>, tensor<896x7680xf16>) outs(%init : tensor<52x896xf32>) -> tensor<52x896xf32>
  return %result : tensor<52x896xf32>
}
// CHECK-DAG: #[[DEEP_K_ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}vtcm = [52, 32, 7680]>
// CHECK: func.func @hmx_deep_k_keeps_reduction_whole(
// CHECK: linalg.matmul
// CHECK-SAME: lowering_config = #[[DEEP_K_ROOT]]

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// With K = 9728 staged whole (Qwen3-4B's down projection), no HMX-aligned tile
// fits the VTCM budget, so planning overruns the budget for the HMX-aligned
// tile with the least DDR <-> VTCM traffic. Keeping M whole would make the LHS
// loop-invariant, but with its packed grid it takes about 4.75 MB, over the
// 2x overrun cap.
func.func @hmx_deep_k_overruns_budget(%lhs: tensor<128x9728xf16>, %rhs: tensor<2560x9728xf16>) -> tensor<128x2560xf16> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<128x2560xf16>
  %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<128x2560xf16>) -> tensor<128x2560xf16>
  %result = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%lhs, %rhs : tensor<128x9728xf16>, tensor<2560x9728xf16>) outs(%init : tensor<128x2560xf16>) -> tensor<128x2560xf16>
  return %result : tensor<128x2560xf16>
}
// CHECK-DAG: #[[OVERRUN_ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}vtcm = [32, 32, 9728]>
// CHECK: func.func @hmx_deep_k_overruns_budget(
// CHECK: linalg.matmul
// CHECK-SAME: lowering_config = #[[OVERRUN_ROOT]]

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// The budget may be overrun by at most 2x. With K = 32768 staged whole, every
// HMX-aligned tile needs more: [32, 32] takes 8 MiB double-buffered, and
// keeping M whole takes 4 MiB for the LHS alone. Planning falls back to
// hexagon-mlir's footprint search instead of overrunning further.
func.func @hmx_overrun_is_capped(%lhs: tensor<64x32768xf16>, %rhs: tensor<64x32768xf16>) -> tensor<64x64xf16> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<64x64xf16>
  %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<64x64xf16>) -> tensor<64x64xf16>
  %result = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%lhs, %rhs : tensor<64x32768xf16>, tensor<64x32768xf16>) outs(%init : tensor<64x64xf16>) -> tensor<64x64xf16>
  return %result : tensor<64x64xf16>
}
// CHECK-DAG: #[[CAPPED_ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}vtcm = [4, 8, 32768]>
// CHECK: func.func @hmx_overrun_is_capped(
// CHECK: linalg.matmul
// CHECK-SAME: lowering_config = #[[CAPPED_ROOT]]

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// A dynamic K is staged whole and sized by its upper bound.
func.func @hmx_dynamic_k_bounded_128(%lhs: tensor<32x4096xf16>, %rhs: tensor<4096x32xf16>, %k_arg: index) -> tensor<32x32xf32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f32
  %k = util.assume.int %k_arg<umin = 1, umax = 128> : index
  %lhs_k = tensor.extract_slice %lhs[0, 0] [32, %k] [1, 1] : tensor<32x4096xf16> to tensor<32x?xf16>
  %rhs_k = tensor.extract_slice %rhs[0, 0] [%k, 32] [1, 1] : tensor<4096x32xf16> to tensor<?x32xf16>
  %empty = tensor.empty() : tensor<32x32xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
  %result = linalg.matmul ins(%lhs_k, %rhs_k : tensor<32x?xf16>, tensor<?x32xf16>) outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}
// CHECK-DAG: #[[DYNAMIC_K_128_ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}vtcm = [32, 32, 128]>
// CHECK: func.func @hmx_dynamic_k_bounded_128(
// CHECK: linalg.matmul
// CHECK-SAME: lowering_config = #[[DYNAMIC_K_128_ROOT]]

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// A dynamic M is sized by its upper bound, so it still gets an HMX-aligned tile.
func.func @hmx_dynamic_m_bounded(%lhs: tensor<4096x2048xf16>, %rhs: tensor<2048x1024xf16>, %m_arg: index) -> tensor<?x1024xf32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f32
  %m = util.assume.int %m_arg<umin = 1, umax = 1024> : index
  %lhs_m = tensor.extract_slice %lhs[0, 0] [%m, 2048] [1, 1] : tensor<4096x2048xf16> to tensor<?x2048xf16>
  %empty = tensor.empty(%m) : tensor<?x1024xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<?x1024xf32>) -> tensor<?x1024xf32>
  %result = linalg.matmul ins(%lhs_m, %rhs : tensor<?x2048xf16>, tensor<2048x1024xf16>) outs(%init : tensor<?x1024xf32>) -> tensor<?x1024xf32>
  return %result : tensor<?x1024xf32>
}
// CHECK-DAG: #[[DYNAMIC_M_ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}pack_at_hmx = [1]{{.*}}vtcm = [64, 128, 2048]>
// DEFAULT-DAG: #[[DYNAMIC_M_DEFAULT_ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}vtcm = [128, 128, 2048]>
// DEFAULT: func.func @hmx_dynamic_m_bounded(
// DEFAULT: linalg.matmul
// DEFAULT-SAME: lowering_config = #[[DYNAMIC_M_DEFAULT_ROOT]]
// CHECK: func.func @hmx_dynamic_m_bounded(
// CHECK: linalg.matmul
// CHECK-SAME: lowering_config = #[[DYNAMIC_M_ROOT]]

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// IREE bounds a size it knows nothing about by 2^53 - 1. No dimension can be
// that large on Hexagon, so M counts as unbounded; the tile search must not
// enumerate HMX tiles up to the bound.
func.func @hmx_dynamic_m_unbounded(%lhs: tensor<?x2048xf16>, %rhs: tensor<2048x1024xf16>, %m_arg: index) -> tensor<?x1024xf32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f32
  %m = util.assume.int %m_arg<umin = 0, umax = 9007199254740991> : index
  %empty = tensor.empty(%m) : tensor<?x1024xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<?x1024xf32>) -> tensor<?x1024xf32>
  %result = linalg.matmul ins(%lhs, %rhs : tensor<?x2048xf16>, tensor<2048x1024xf16>) outs(%init : tensor<?x1024xf32>) -> tensor<?x1024xf32>
  return %result : tensor<?x1024xf32>
}
// CHECK-DAG: #[[DYNAMIC_M_UNBOUNDED_ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}vtcm = [32, 128, 2048]>
// CHECK: func.func @hmx_dynamic_m_unbounded(
// CHECK: linalg.matmul
// CHECK-SAME: lowering_config = #[[DYNAMIC_M_UNBOUNDED_ROOT]]

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// A dynamic N is sized by its upper bound, so it still gets an HMX-aligned tile.
func.func @hmx_dynamic_n_bounded(%lhs: tensor<1024x2048xf16>, %rhs: tensor<2048x4096xf16>, %n_arg: index) -> tensor<1024x?xf32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f32
  %n = util.assume.int %n_arg<umin = 1, umax = 1024> : index
  %rhs_n = tensor.extract_slice %rhs[0, 0] [2048, %n] [1, 1] : tensor<2048x4096xf16> to tensor<2048x?xf16>
  %empty = tensor.empty(%n) : tensor<1024x?xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1024x?xf32>) -> tensor<1024x?xf32>
  %result = linalg.matmul ins(%lhs, %rhs_n : tensor<1024x2048xf16>, tensor<2048x?xf16>) outs(%init : tensor<1024x?xf32>) -> tensor<1024x?xf32>
  return %result : tensor<1024x?xf32>
}
// CHECK-DAG: #[[DYNAMIC_N_ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}pack_at_hmx = [1]{{.*}}vtcm = [64, 128, 2048]>
// CHECK: func.func @hmx_dynamic_n_bounded(
// CHECK: linalg.matmul
// CHECK-SAME: lowering_config = #[[DYNAMIC_N_ROOT]]

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// Ragged batches (ROO-2548, the Qwen3-ASR attention shape 14x52x52x64) also
// share a VTCM tile: the batch kernels take each batch's slices at any element
// address, so no batch tile has to keep slices aligned.
func.func @hmx_ragged_batch_matmul_shares_vtcm_tile(%lhs: tensor<14x52x64xf16>, %rhs: tensor<14x64x52xf16>) -> tensor<14x52x52xf32> attributes {hal.executable.target = #target} {
  %cst = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<14x52x52xf32>
  %init = linalg.fill ins(%cst : f32) outs(%empty : tensor<14x52x52xf32>) -> tensor<14x52x52xf32>
  %result = linalg.batch_matmul ins(%lhs, %rhs : tensor<14x52x64xf16>, tensor<14x64x52xf16>) outs(%init : tensor<14x52x52xf32>) -> tensor<14x52x52xf32>
  return %result : tensor<14x52x52xf32>
}
// CHECK-DAG: #[[RAGGED_BATCH_ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}vtcm = [14, 52, 52, 64]>
// CHECK: func.func @hmx_ragged_batch_matmul_shares_vtcm_tile(
// CHECK: linalg.batch_matmul
// CHECK-SAME: lowering_config = #[[RAGGED_BATCH_ROOT]]

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// A dynamic batch extent (at most 4 here) is tiled to 1: a partial last batch
// tile cannot be padded, and the HMX conversion needs a static batch extent.
func.func @hmx_dynamic_batch(%lhs: tensor<?x64x64xf16>, %rhs: tensor<?x64x64xf16>, %n: index) -> tensor<?x64x64xf32> attributes {hal.executable.target = #target} {
  %cst = arith.constant 0.0 : f32
  %b = affine.min affine_map<(d0) -> (d0, 4)>(%n)
  %l = tensor.extract_slice %lhs[0, 0, 0] [%b, 64, 64] [1, 1, 1] : tensor<?x64x64xf16> to tensor<?x64x64xf16>
  %r = tensor.extract_slice %rhs[0, 0, 0] [%b, 64, 64] [1, 1, 1] : tensor<?x64x64xf16> to tensor<?x64x64xf16>
  %empty = tensor.empty(%b) : tensor<?x64x64xf32>
  %init = linalg.fill ins(%cst : f32) outs(%empty : tensor<?x64x64xf32>) -> tensor<?x64x64xf32>
  %result = linalg.batch_matmul ins(%l, %r : tensor<?x64x64xf16>, tensor<?x64x64xf16>) outs(%init : tensor<?x64x64xf32>) -> tensor<?x64x64xf32>
  return %result : tensor<?x64x64xf32>
}
// CHECK-DAG: #[[DYNAMIC_BATCH_ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}vtcm = [1, 64, 64, 64]>
// CHECK: func.func @hmx_dynamic_batch(
// CHECK: linalg.batch_matmul
// CHECK-SAME: lowering_config = #[[DYNAMIC_BATCH_ROOT]]

// -----

// A fused truncation and add can retain a full f16 destination until the
// epilogue. The 128-column tile exceeds capacity when that buffer is live.
// CAPACITY: #iree_hexagon.lowering_config<{{.*}}unpack_after_hmx{{.*}}vtcm = [128, 64, 2048]>
// CAPACITY: func.func @deferred_unpack_with_epilogue
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @deferred_unpack_with_epilogue(%9: tensor<128x2048xf16>, %10: tensor<1024x2048xf16>, %11: tensor<128x1024xf16>) -> tensor<128x1024xf16> attributes {hal.executable.target = #target} {
  %cst = arith.constant 0.000000e+00 : f32
  %12 = tensor.empty() : tensor<128x1024xf16>
  %13 = tensor.empty() : tensor<128x1024xf32>
  %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<128x1024xf32>) -> tensor<128x1024xf32>
  %15 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%9, %10 : tensor<128x2048xf16>, tensor<1024x2048xf16>) outs(%14 : tensor<128x1024xf32>) -> tensor<128x1024xf32>
  %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%11, %15 : tensor<128x1024xf16>, tensor<128x1024xf32>) outs(%12 : tensor<128x1024xf16>) {
  ^bb0(%in: f16, %in_0: f32, %out: f16):
  %17 = arith.truncf %in_0 : f32 to f16
  %18 = arith.addf %in, %17 : f16
  linalg.yield %18 : f16
  } -> tensor<128x1024xf16>
  return %16 : tensor<128x1024xf16>
}

// -----

// The only M/N candidate is a ragged grid. Both packs must move into
// the output loop to fit this capacity with a single readout slot.
// FALLBACK: #[[SINGLE:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0, 0], pack_at_hmx = [0, 1], vector_common_parallel = [32, 32, 0], vtcm = [65, 97, 63]>
// FALLBACK: func.func @ragged_schedule_fallback
// FALLBACK: linalg.matmul {{.*}}lowering_config = #[[SINGLE]]
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @ragged_schedule_fallback(%a: tensor<65x63xf16>, %b: tensor<63x97xf16>) -> tensor<65x97xf32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<65x97xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<65x97xf32>) -> tensor<65x97xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<65x63xf16>, tensor<63x97xf16>) outs(%init : tensor<65x97xf32>) -> tensor<65x97xf32>
  return %mm : tensor<65x97xf32>
}
