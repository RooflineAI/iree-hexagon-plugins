// RUN: iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-convert-matmul-to-hmx,iree-hexagon-tile-and-fuse-producer-consumer{tiling-level=hmx},canonicalize,cse))' \
// RUN:   %s | FileCheck %s

// Attention P·V writes its [batch, M, N] product as [M, batch, N] (Qwen3-0.6B
// dispatch 21). The tiled unpack writes the transposed destination slice.

// CHECK-LABEL: func.func @readout_into_permuted_copy(
// CHECK:       scf.forall (%[[B:.+]], %[[M:.+]], %[[N:.+]]) in (4, 2, 2) shared_outs(%[[OUT:.+]] = %{{.+}}) -> (tensor<64x4x64xf16>)
// CHECK-DAG:     %[[PRODUCT:.+]] = iree_hexagon.hmx.tensor_matmul
// CHECK-DAG:     %[[SLICE:.+]] = tensor.extract_slice %[[OUT]][%{{.+}}, %[[B]], %{{.+}}] [32, 1, 32] [1, 1, 1] : tensor<64x4x64xf16> to tensor<32x1x32xf16>
// CHECK:         %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack ins(%[[PRODUCT]] : tensor<1x1x1x16x32x2xf16>) outs(%[[SLICE]] : tensor<32x1x32xf16>) <mode = overwrite, permutation = [1, 0, 2]>
// CHECK:         tensor.parallel_insert_slice %[[READ]] into %[[OUT]]
// CHECK-NOT:   linalg.generic
func.func @readout_into_permuted_copy(
    %lhs: tensor<4x64x64xf16>, %rhs: tensor<4x64x64xf16>)
    -> tensor<64x4x64xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<4x64x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<4x64x64xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<4x64x64xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<4x64x64xf32>)
      -> tensor<4x64x64xf32>
  %product = linalg.batch_matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<4x64x64xf16>, tensor<4x64x64xf16>)
      outs(%filled : tensor<4x64x64xf32>) -> tensor<4x64x64xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<64x4x64xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d1, d0, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%product : tensor<4x64x64xf32>) outs(%dest : tensor<64x4x64xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<64x4x64xf16>
  return %result : tensor<64x4x64xf16>
}

// -----

// An accumulate read-out reads its destination, so it cannot move to the
// consumer's: the copy stays.

// CHECK-LABEL: func.func @accumulate_keeps_copy(
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} <mode = accumulate>
// CHECK:       linalg.generic
func.func @accumulate_keeps_copy(
    %lhs: tensor<4x64x64xf16>, %rhs: tensor<4x64x64xf16>)
    -> tensor<64x4x64xf16> {
  %one = arith.constant 1.0 : f16
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<4x64x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<4x64x64xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<4x64x64xf16>
  %filled = linalg.fill ins(%one : f16) outs(%init : tensor<4x64x64xf16>)
      -> tensor<4x64x64xf16>
  %product = linalg.batch_matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<4x64x64xf16>, tensor<4x64x64xf16>)
      outs(%filled : tensor<4x64x64xf16>) -> tensor<4x64x64xf16>
  %dest = iree_hexagon.vtcm_empty() : tensor<64x4x64xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d1, d0, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%product : tensor<4x64x64xf16>) outs(%dest : tensor<64x4x64xf16>) {
  ^bb0(%in: f16, %out: f16):
    linalg.yield %in : f16
  } -> tensor<64x4x64xf16>
  return %result : tensor<64x4x64xf16>
}

// -----

// A permuted copy into a destination that takes every other column: the
// unpack kernel writes contiguous rows, so the read-out cannot move into it,
// and the copy stays.

// CHECK-LABEL: func.func @strided_destination_keeps_copy(
// CHECK:       %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%{{.+}} : tensor<1x32x32xf16>) <mode = overwrite>
// CHECK:       linalg.generic {{.*}} ins(%[[READ]] : tensor<1x32x32xf16>)
func.func @strided_destination_keeps_copy(
    %lhs: tensor<4x64x64xf16>, %rhs: tensor<4x64x64xf16>)
    -> tensor<64x4x128xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<4x64x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<4x64x64xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<4x64x64xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<4x64x64xf32>)
      -> tensor<4x64x64xf32>
  %product = linalg.batch_matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<4x64x64xf16>, tensor<4x64x64xf16>)
      outs(%filled : tensor<4x64x64xf32>) -> tensor<4x64x64xf32>
  %out = iree_hexagon.vtcm_empty() : tensor<64x4x128xf16>
  %even = tensor.extract_slice %out[0, 0, 0] [64, 4, 64] [1, 1, 2]
      : tensor<64x4x128xf16> to tensor<64x4x64xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d1, d0, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%product : tensor<4x64x64xf32>) outs(%even : tensor<64x4x64xf16>) {
  ^bb0(%in: f32, %o: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<64x4x64xf16>
  %inserted = tensor.insert_slice %result into %out[0, 0, 0] [64, 4, 64] [1, 1, 2]
      : tensor<64x4x64xf16> into tensor<64x4x128xf16>
  return %inserted : tensor<64x4x128xf16>
}

// -----

// CHECK-LABEL: func.func @column_permutation_keeps_copy(
// CHECK: iree_hexagon.hmx.tensor_unpack {{.*}} <mode = overwrite>
// CHECK: linalg.generic
// CHECK-NOT: arith.truncf
func.func @column_permutation_keeps_copy(
    %lhs: tensor<4x64x64xf16>, %rhs: tensor<4x64x64xf16>)
    -> tensor<4x64x64xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<4x64x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<4x64x64xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<4x64x64xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<4x64x64xf32>)
      -> tensor<4x64x64xf32>
  %product = linalg.batch_matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<4x64x64xf16>, tensor<4x64x64xf16>)
      outs(%filled : tensor<4x64x64xf32>) -> tensor<4x64x64xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<4x64x64xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d2, d1)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%product : tensor<4x64x64xf32>) outs(%dest : tensor<4x64x64xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<4x64x64xf16>
  return %result : tensor<4x64x64xf16>
}
