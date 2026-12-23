// Test written to reflect current Hexagon selector policy.
//
// This file exercises the non-HMX strategy policies. Dedicated tests cover the
// HMX path and the VTCM planning details.
//
// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' \
// RUN:   --split-input-file %s | FileCheck %s

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @generic_dispatch(%src: tensor<4x128x128xf32>) -> tensor<4x128xf32> attributes {hal.executable.target = #target} {
  %cst = arith.constant 0.0 : f32
  %red_empty = tensor.empty() : tensor<4x128xf32>
  %red_init = linalg.fill ins(%cst : f32) outs(%red_empty : tensor<4x128xf32>) -> tensor<4x128xf32>
  %reduced = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%src : tensor<4x128x128xf32>) outs(%red_init : tensor<4x128xf32>) {
  ^bb0(%in: f32, %out0: f32):
    %sum = arith.addf %in, %out0 : f32
    linalg.yield %sum : f32
  } -> tensor<4x128xf32>
  %ew_empty = tensor.empty() : tensor<4x128xf32>
  %ew_init = linalg.fill ins(%cst : f32) outs(%ew_empty : tensor<4x128xf32>) -> tensor<4x128xf32>
  %result = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%reduced : tensor<4x128xf32>) outs(%ew_init : tensor<4x128xf32>) {
  ^bb0(%in: f32, %out0: f32):
    %sum = arith.addf %in, %out0 : f32
    linalg.yield %sum : f32
  } -> tensor<4x128xf32>
  return %result : tensor<4x128xf32>
}
// The reduction root's Common tile is [1, 1], so everything fused into it is
// bounded to [1, 1] as well: correctness-first reconciliation cannot widen a
// consumer beyond the loop it lives in. Recovering a wide elementwise tail here
// needs a better root tile, not a wider consumer tile.
// CHECK-DAG: #[[FILL:.+]] = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1]>
// CHECK-DAG: #[[REDUCE:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0, 0], vector_common_parallel = [1, 1, 0], vector_reduction = [0, 0, 32], vtcm = [4, 128, 128]>
// CHECK-NOT: #iree_hexagon.lowering_config
// CHECK-DAG: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_hexagon.pipeline<MultiTilingExpert>, {enable_loop_peeling}>
// CHECK: func.func @generic_dispatch(
// CHECK-SAME: translation_info = #[[TRANSLATION]]
// CHECK: linalg.fill {lowering_config = #[[FILL]]}
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[REDUCE]]
// CHECK: linalg.fill {lowering_config = #[[FILL]]}
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[FILL]]

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @transpose_root_dispatch(%src: tensor<64x128xf32>) -> tensor<128x64xf32> attributes {hal.executable.target = #target} {
  %empty = tensor.empty() : tensor<128x64xf32>
  %transposed = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%src : tensor<64x128xf32>) outs(%empty : tensor<128x64xf32>) {
  ^bb0(%in: f32, %out0: f32):
    linalg.yield %in : f32
  } -> tensor<128x64xf32>
  return %transposed : tensor<128x64xf32>
}
// CHECK-DAG: #[[TRANSPOSE:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0], vector_common_parallel = [1, 32], vtcm = [128, 64]>
// CHECK-NOT: #iree_hexagon.lowering_config
// CHECK-DAG: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_hexagon.pipeline<MultiTilingExpert>, {enable_loop_peeling}>
// CHECK: func.func @transpose_root_dispatch(
// CHECK-SAME: translation_info = #[[TRANSLATION]]
// CHECK: linalg.generic
// CHECK-SAME: iterator_types = ["parallel", "parallel"]
// CHECK-SAME: lowering_config = #[[TRANSPOSE]]

// -----

// Softmax dispatch from the attention path.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @softmax_dispatch(%src: tensor<4x1024x1024xf32>, %mask: tensor<4x1024xi8>) -> tensor<4x1024x1024xf32> attributes {hal.executable.target = #target} {
  %cst = arith.constant 0xFFC00000 : f32
  %cst_0 = arith.constant 0.000000e+00 : f32
  %empty = tensor.empty() : tensor<4x1024x1024xf32>
  %red_empty = tensor.empty() : tensor<4x1024xf32>
  %max_init = linalg.fill ins(%cst : f32) outs(%red_empty : tensor<4x1024xf32>) -> tensor<4x1024xf32>
  %max = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%src : tensor<4x1024x1024xf32>) outs(%max_init : tensor<4x1024xf32>) {
  ^bb0(%in: f32, %out0: f32):
    %m = arith.maxnumf %in, %out0 : f32
    linalg.yield %m : f32
  } -> tensor<4x1024xf32>
  %sum_init = linalg.fill ins(%cst_0 : f32) outs(%red_empty : tensor<4x1024xf32>) -> tensor<4x1024xf32>
  %sum = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%src, %max : tensor<4x1024x1024xf32>, tensor<4x1024xf32>) outs(%sum_init : tensor<4x1024xf32>) {
  ^bb0(%in: f32, %max_in: f32, %out0: f32):
    %shifted = arith.subf %in, %max_in : f32
    %exp = math.exp %shifted : f32
    %s = arith.addf %exp, %out0 : f32
    linalg.yield %s : f32
  } -> tensor<4x1024xf32>
  %result = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%mask, %src, %max, %sum : tensor<4x1024xi8>, tensor<4x1024x1024xf32>, tensor<4x1024xf32>, tensor<4x1024xf32>) outs(%empty : tensor<4x1024x1024xf32>) {
  ^bb0(%mask_in: i8, %in: f32, %max_in: f32, %sum_in: f32, %out0: f32):
    %shifted = arith.subf %in, %max_in : f32
    %exp = math.exp %shifted : f32
    %normalized = arith.divf %exp, %sum_in : f32
    %is_masked = arith.trunci %mask_in : i8 to i1
    %selected = arith.select %is_masked, %cst_0, %normalized : f32
    linalg.yield %selected : f32
  } -> tensor<4x1024x1024xf32>
  return %result : tensor<4x1024x1024xf32>
}
// CHECK-DAG: #[[FILL:.+]] = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1]>
// CHECK-DAG: #[[MAX:.+]] = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1, 0], vector_reduction = [0, 0, 32]>
// CHECK-DAG: #[[SUM:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0, 0], vector_common_parallel = [1, 1, 0], vector_reduction = [0, 0, 32], vtcm = [4, 32, 1024]>
// CHECK-DAG: #[[NORM:.+]] = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1, 32]>
// CHECK-NOT: #iree_hexagon.lowering_config
// CHECK-DAG: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_hexagon.pipeline<MultiTilingExpert>, {enable_loop_peeling}>
// CHECK: func.func @softmax_dispatch(
// CHECK-SAME: translation_info = #[[TRANSLATION]]
// CHECK: linalg.fill {lowering_config = #[[FILL]]}
// CHECK: linalg.generic
// CHECK-SAME: iterator_types = ["parallel", "parallel", "reduction"]
// CHECK-SAME: lowering_config = #[[MAX]]
// CHECK: linalg.fill {lowering_config = #[[FILL]]}
// CHECK: linalg.generic
// CHECK-SAME: iterator_types = ["parallel", "parallel", "reduction"]
// CHECK-SAME: lowering_config = #[[SUM]]
// CHECK: linalg.generic
// CHECK-SAME: iterator_types = ["parallel", "parallel", "parallel"]
// CHECK-SAME: lowering_config = #[[NORM]]

// -----

// A gather is lowered lane by lane: cap its vector tile at 32 lanes.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @gather_dispatch(%src: tensor<64x32x32xi8>) -> tensor<2048xi8> attributes {hal.executable.target = #target} {
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %empty = tensor.empty() : tensor<2048xi8>
  %result = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%empty : tensor<2048xi8>) {
  ^bb0(%out: i8):
    %i = linalg.index 0 : index
    %r = arith.remsi %i, %c32 : index
    %q = arith.divsi %i, %c32 : index
    %v = tensor.extract %src[%q, %r, %c0] : tensor<64x32x32xi8>
    linalg.yield %v : i8
  } -> tensor<2048xi8>
  return %result : tensor<2048xi8>
}
// CHECK-DAG: #[[GATHER:.+]] = #iree_hexagon.lowering_config<distribution = [0], vector_common_parallel = [32], vtcm = [2048]>
// CHECK: func.func @gather_dispatch(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[GATHER]]

// -----

// Many gathers share a lane budget: 10 gathers get 16 lanes.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @many_gathers_dispatch(%src: tensor<4096xi8>) -> tensor<2048xi8> attributes {hal.executable.target = #target} {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %empty = tensor.empty() : tensor<2048xi8>
  %result = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%empty : tensor<2048xi8>) {
  ^bb0(%out: i8):
    %i = linalg.index 0 : index
    %j = arith.muli %i, %c2 : index
    %k = arith.addi %j, %c1 : index
    %a = tensor.extract %src[%j] : tensor<4096xi8>
    %b = tensor.extract %src[%k] : tensor<4096xi8>
    %s0 = arith.addi %a, %b : i8
    %a1 = tensor.extract %src[%j] : tensor<4096xi8>
    %b1 = tensor.extract %src[%k] : tensor<4096xi8>
    %s1 = arith.addi %a1, %b1 : i8
    %a2 = tensor.extract %src[%j] : tensor<4096xi8>
    %b2 = tensor.extract %src[%k] : tensor<4096xi8>
    %s2 = arith.addi %a2, %b2 : i8
    %a3 = tensor.extract %src[%j] : tensor<4096xi8>
    %b3 = tensor.extract %src[%k] : tensor<4096xi8>
    %s3 = arith.addi %a3, %b3 : i8
    %a4 = tensor.extract %src[%j] : tensor<4096xi8>
    %b4 = tensor.extract %src[%k] : tensor<4096xi8>
    %s4 = arith.addi %a4, %b4 : i8
    %t0 = arith.addi %s0, %s1 : i8
    %t1 = arith.addi %s2, %s3 : i8
    %t2 = arith.addi %t0, %t1 : i8
    %t3 = arith.addi %t2, %s4 : i8
    linalg.yield %t3 : i8
  } -> tensor<2048xi8>
  return %result : tensor<2048xi8>
}
// CHECK-DAG: #[[GATHERS:.+]] = #iree_hexagon.lowering_config<distribution = [0], vector_common_parallel = [16], vtcm = [2048]>
// CHECK: func.func @many_gathers_dispatch(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[GATHERS]]

// -----

// An extract along the vectorized loop is a contiguous load: no cap.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @contiguous_extract_dispatch(%src: tensor<4x2048xi8>) -> tensor<4x2048xi8> attributes {hal.executable.target = #target} {
  %c1 = arith.constant 1 : index
  %empty = tensor.empty() : tensor<4x2048xi8>
  %result = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} outs(%empty : tensor<4x2048xi8>) {
  ^bb0(%out: i8):
    %i = linalg.index 0 : index
    %j = linalg.index 1 : index
    %v = tensor.extract %src[%i, %j] : tensor<4x2048xi8>
    linalg.yield %v : i8
  } -> tensor<4x2048xi8>
  return %result : tensor<4x2048xi8>
}
// CHECK-DAG: #[[CONTIGUOUS:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0], vector_common_parallel = [1, 128], vtcm = [4, 2048]>
// CHECK: func.func @contiguous_extract_dispatch(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[CONTIGUOUS]]

// -----

// 64-bit lanes are split by LLVM: cap the vector tile at 64 lanes.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @wide_element_dispatch(%src: tensor<4096xi32>) -> tensor<4096xi8> attributes {hal.executable.target = #target} {
  %m = arith.constant 1293587712 : i64
  %c35 = arith.constant 35 : i64
  %empty = tensor.empty() : tensor<4096xi8>
  %result = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%src : tensor<4096xi32>) outs(%empty : tensor<4096xi8>) {
  ^bb0(%in: i32, %out: i8):
    %w = arith.extsi %in : i32 to i64
    %p = arith.muli %w, %m : i64
    %s = arith.shrsi %p, %c35 : i64
    %t = arith.trunci %s : i64 to i8
    linalg.yield %t : i8
  } -> tensor<4096xi8>
  return %result : tensor<4096xi8>
}
// CHECK-DAG: #[[WIDE:.+]] = #iree_hexagon.lowering_config<distribution = [0], vector_common_parallel = [64], vtcm = [4096]>
// CHECK: func.func @wide_element_dispatch(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[WIDE]]

// -----

// A softmax over the rows of a 2D tensor: one parallel and one reduction
// dimension. The reduction follows the contiguous axis, so it takes the vector.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @row_softmax_dispatch(%src: tensor<?x?xf32>) -> tensor<?x?xf32> attributes {hal.executable.target = #target} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0xFFC00000 : f32
  %cst_0 = arith.constant 0.000000e+00 : f32
  %rows = tensor.dim %src, %c0 : tensor<?x?xf32>
  %cols = tensor.dim %src, %c1 : tensor<?x?xf32>
  %empty = tensor.empty(%rows, %cols) : tensor<?x?xf32>
  %red_empty = tensor.empty(%rows) : tensor<?xf32>
  %max_init = linalg.fill ins(%cst : f32) outs(%red_empty : tensor<?xf32>) -> tensor<?xf32>
  %max = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%src : tensor<?x?xf32>) outs(%max_init : tensor<?xf32>) {
  ^bb0(%in: f32, %out0: f32):
    %m = arith.maxnumf %in, %out0 : f32
    linalg.yield %m : f32
  } -> tensor<?xf32>
  %sum_init = linalg.fill ins(%cst_0 : f32) outs(%red_empty : tensor<?xf32>) -> tensor<?xf32>
  %sum = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%src, %max : tensor<?x?xf32>, tensor<?xf32>) outs(%sum_init : tensor<?xf32>) {
  ^bb0(%in: f32, %max_in: f32, %out0: f32):
    %shifted = arith.subf %in, %max_in : f32
    %exp = math.exp %shifted : f32
    %s = arith.addf %exp, %out0 : f32
    linalg.yield %s : f32
  } -> tensor<?xf32>
  %result = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%src, %max, %sum : tensor<?x?xf32>, tensor<?xf32>, tensor<?xf32>) outs(%empty : tensor<?x?xf32>) {
  ^bb0(%in: f32, %max_in: f32, %sum_in: f32, %out0: f32):
    %shifted = arith.subf %in, %max_in : f32
    %exp = math.exp %shifted : f32
    %normalized = arith.divf %exp, %sum_in : f32
    linalg.yield %normalized : f32
  } -> tensor<?x?xf32>
  return %result : tensor<?x?xf32>
}
// CHECK-DAG: #[[FILL:.+]] = #iree_hexagon.lowering_config<vector_common_parallel = [1]>
// CHECK-DAG: #[[MAX:.+]] = #iree_hexagon.lowering_config<vector_common_parallel = [1, 0], vector_reduction = [0, 32]>
// CHECK-DAG: #[[SUM:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0], vector_common_parallel = [1, 0], vector_reduction = [0, 32]>
// CHECK-DAG: #[[NORM:.+]] = #iree_hexagon.lowering_config<vector_common_parallel = [1, 32]>
// CHECK: func.func @row_softmax_dispatch(
// CHECK: linalg.fill {lowering_config = #[[FILL]]}
// CHECK: linalg.generic
// CHECK-SAME: iterator_types = ["parallel", "reduction"]
// CHECK-SAME: lowering_config = #[[MAX]]
// CHECK: linalg.fill {lowering_config = #[[FILL]]}
// CHECK: linalg.generic
// CHECK-SAME: iterator_types = ["parallel", "reduction"]
// CHECK-SAME: lowering_config = #[[SUM]]
// CHECK: linalg.generic
// CHECK-SAME: iterator_types = ["parallel", "parallel"]
// CHECK-SAME: lowering_config = #[[NORM]]

// -----

// The sum of squares of an RMSNorm in decode: a full reduction, with no
// parallel dimension. The reduction takes the vector.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @full_reduction_dispatch(%src: tensor<2048xf16>) -> tensor<f32> attributes {hal.executable.target = #target} {
  %cst = arith.constant 0.000000e+00 : f32
  %empty = tensor.empty() : tensor<f32>
  %init = linalg.fill ins(%cst : f32) outs(%empty : tensor<f32>) -> tensor<f32>
  %sum = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%src : tensor<2048xf16>) outs(%init : tensor<f32>) {
  ^bb0(%in: f16, %out: f32):
    %ext = arith.extf %in : f16 to f32
    %sq = arith.mulf %ext, %ext : f32
    %s = arith.addf %sq, %out : f32
    linalg.yield %s : f32
  } -> tensor<f32>
  return %sum : tensor<f32>
}
// CHECK-DAG: #[[RED:.+]] = #iree_hexagon.lowering_config<distribution = [0], vector_reduction = [32], vtcm = [2048]>
// CHECK: func.func @full_reduction_dispatch(
// CHECK: linalg.generic
// CHECK-SAME: iterator_types = ["reduction"]
// CHECK-SAME: lowering_config = #[[RED]]

// -----

// A row of 52 f16 elements, computed in f32: no tile of whole registers divides
// it, so the reduction takes one register (32 f32 lanes) and the vectorizer
// masks the last tile, instead of taking 26 lanes.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @odd_row_reduction_dispatch(%src: tensor<728x52xf16>) -> tensor<728xf32> attributes {hal.executable.target = #target} {
  %cst = arith.constant 0.000000e+00 : f32
  %empty = tensor.empty() : tensor<728xf32>
  %init = linalg.fill ins(%cst : f32) outs(%empty : tensor<728xf32>) -> tensor<728xf32>
  %sum = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%src : tensor<728x52xf16>) outs(%init : tensor<728xf32>) {
  ^bb0(%in: f16, %out: f32):
    %ext = arith.extf %in : f16 to f32
    %exp = math.exp %ext : f32
    %s = arith.addf %exp, %out : f32
    linalg.yield %s : f32
  } -> tensor<728xf32>
  return %sum : tensor<728xf32>
}
// CHECK-DAG: #[[ODD:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0], vector_common_parallel = [1, 0], vector_reduction = [0, 32], vtcm = [728, 52]>
// CHECK: func.func @odd_row_reduction_dispatch(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[ODD]]

// -----

// A full reduction of 1000 elements: tiles of 32 lanes, the last one masked.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @odd_full_reduction_dispatch(%src: tensor<1000xf16>) -> tensor<f32> attributes {hal.executable.target = #target} {
  %cst = arith.constant 0.000000e+00 : f32
  %empty = tensor.empty() : tensor<f32>
  %init = linalg.fill ins(%cst : f32) outs(%empty : tensor<f32>) -> tensor<f32>
  %sum = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%src : tensor<1000xf16>) outs(%init : tensor<f32>) {
  ^bb0(%in: f16, %out: f32):
    %ext = arith.extf %in : f16 to f32
    %sq = arith.mulf %ext, %ext : f32
    %s = arith.addf %sq, %out : f32
    linalg.yield %s : f32
  } -> tensor<f32>
  return %sum : tensor<f32>
}
// CHECK-DAG: #[[ODDFULL:.+]] = #iree_hexagon.lowering_config<distribution = [0], vector_reduction = [32], vtcm = [1000]>
// CHECK: func.func @odd_full_reduction_dispatch(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[ODDFULL]]

// -----

// An all-equal check: the reduction is combined through i1 casts, which the
// vectorizer does not match, so it cannot be masked and the tile still divides
// the extent.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @unmaskable_odd_reduction_dispatch(%src: tensor<728x52xf16>) -> tensor<728xi8> attributes {hal.executable.target = #target} {
  %cst = arith.constant 0.000000e+00 : f32
  %one = arith.constant 1 : i8
  %empty = tensor.empty() : tensor<728xi8>
  %init = linalg.fill ins(%one : i8) outs(%empty : tensor<728xi8>) -> tensor<728xi8>
  %all = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%src : tensor<728x52xf16>) outs(%init : tensor<728xi8>) {
  ^bb0(%in: f16, %out: i8):
    %x = arith.extf %in : f16 to f32
    %b = arith.trunci %out : i8 to i1
    %c = arith.cmpf oeq, %x, %cst : f32
    %a = arith.andi %c, %b : i1
    %y = arith.extui %a : i1 to i8
    linalg.yield %y : i8
  } -> tensor<728xi8>
  return %all : tensor<728xi8>
}
// CHECK-DAG: #[[UNMASKABLE:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0], vector_common_parallel = [1, 0], vector_reduction = [0, 52], vtcm = [728, 52]>
// CHECK: func.func @unmaskable_odd_reduction_dispatch(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[UNMASKABLE]]

// -----

// A division in the body could divide by the padding of masked-off lanes, so
// the tile divides the extent, as LLVMCPU peels such ops instead of masking.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @division_odd_reduction_dispatch(%num: tensor<728x52xi32>, %den: tensor<728x52xi32>) -> tensor<728xi32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<728xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<728xi32>) -> tensor<728xi32>
  %sum = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%num, %den : tensor<728x52xi32>, tensor<728x52xi32>) outs(%init : tensor<728xi32>) {
  ^bb0(%n: i32, %d: i32, %out: i32):
    %q = arith.divsi %n, %d : i32
    %s = arith.addi %q, %out : i32
    linalg.yield %s : i32
  } -> tensor<728xi32>
  return %sum : tensor<728xi32>
}
// CHECK-DAG: #[[DIVISION:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0], vector_common_parallel = [1, 0], vector_reduction = [0, 26]
// CHECK: func.func @division_odd_reduction_dispatch(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[DIVISION]]
