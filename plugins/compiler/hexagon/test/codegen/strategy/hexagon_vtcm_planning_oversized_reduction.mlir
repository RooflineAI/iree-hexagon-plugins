// HMX requires VTCM, and VTCM tiling stages every reduction dimension whole.
// When the whole K extent cannot be shown to fit, planning must fail rather
// than plan a K tile the VTCM tiling pass never realizes.
//
// RUN: not iree-opt \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' \
// RUN:   --split-input-file %s -o /dev/null 2>&1 | FileCheck %s
// RUN: not iree-opt \
// RUN:   --iree-hexagon-vtcm-tile-budget-bytes=2097152 \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' \
// RUN:   --split-input-file %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CAPPED

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// K = 1M f16: one LHS row plus one RHS column is 4 MiB, and a packed HMX strip
// of 32 rows is 64 MiB, more than VTCM holds.
func.func @hmx_oversized_k(%lhs: tensor<32x1048576xf16>, %rhs: tensor<1048576x32xf16>) -> tensor<32x32xf32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<32x32xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
  %result = linalg.matmul ins(%lhs, %rhs : tensor<32x1048576xf16>, tensor<1048576x32xf16>) outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}

// CHECK: error: failed to derive required VTCM tile sizes: the root does not fit in VTCM with its reduction dimensions staged whole

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// A dynamic K is staged whole at its runtime extent, which nothing bounds here.
func.func @hmx_dynamic_k(%lhs: tensor<32x?xf16>, %rhs: tensor<?x32xf16>) -> tensor<32x32xf32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<32x32xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
  %result = linalg.matmul ins(%lhs, %rhs : tensor<32x?xf16>, tensor<?x32xf16>) outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}

// CHECK: error: failed to derive required VTCM tile sizes: dynamic reduction dimension has no upper bound

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// A dynamic K is sized by its upper bound, here too large to stage whole.
func.func @hmx_dynamic_k_oversized_bound(%lhs: tensor<32x1048576xf16>, %rhs: tensor<1048576x32xf16>, %k_arg: index) -> tensor<32x32xf32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f32
  %k = util.assume.int %k_arg<umin = 1, umax = 1048576> : index
  %lhs_k = tensor.extract_slice %lhs[0, 0] [32, %k] [1, 1] : tensor<32x1048576xf16> to tensor<32x?xf16>
  %rhs_k = tensor.extract_slice %rhs[0, 0] [%k, 32] [1, 1] : tensor<1048576x32xf16> to tensor<?x32xf16>
  %empty = tensor.empty() : tensor<32x32xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
  %result = linalg.matmul ins(%lhs_k, %rhs_k : tensor<32x?xf16>, tensor<?x32xf16>) outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}

// CHECK: error: failed to derive required VTCM tile sizes: the root does not fit in VTCM with its reduction dimensions staged whole

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

// The budget may be overrun by at most 2x. With K = 32768, two packed HMX
// strips alone take 4 MiB, the whole overrun allowed for a 2 MiB budget, so no
// tile fits. The default 4 MiB budget fits [16, 8].
func.func @hmx_overrun_is_capped(%lhs: tensor<64x32768xf16>, %rhs: tensor<64x32768xf16>) -> tensor<64x64xf16> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<64x64xf16>
  %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<64x64xf16>) -> tensor<64x64xf16>
  %result = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%lhs, %rhs : tensor<64x32768xf16>, tensor<64x32768xf16>) outs(%init : tensor<64x64xf16>) -> tensor<64x64xf16>
  return %result : tensor<64x64xf16>
}

// CAPPED: hexagon_vtcm_planning_oversized_reduction.mlir:[[@LINE-4]]:{{[0-9]+}}: error: failed to derive required VTCM tile sizes: the root does not fit in VTCM with its reduction dimensions staged whole
