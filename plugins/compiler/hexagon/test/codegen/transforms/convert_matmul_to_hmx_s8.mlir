// RUN: iree-opt --mlir-print-assume-verified \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-convert-matmul-to-hmx))' \
// RUN:   --split-input-file %s | FileCheck %s

#maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (n, k)>,
         affine_map<(m, n, k) -> (m, n)>]

// A signed i8 matmul uses 64-row activation and read-out tiles, and a weight
// grid with one row of tiles more than K. The zero init is not read.

// CHECK-LABEL: func.func @convert_s8(
// CHECK-NOT:   linalg.fill
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} <dim = 0> -> tensor<2x33x16x32x4xi8>
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} <dim = 1> -> tensor<34x9x8x32x4xi8>
// CHECK:       iree_hexagon.hmx.tensor_matmul {{.*}} -> tensor<2x9x16x32x4xi32>
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} <mode = overwrite> {{.*}} -> tensor<65x257xi32>
func.func @convert_s8(%lhs: tensor<65x1025xi8>, %rhs: tensor<257x1025xi8>)
    -> tensor<65x257xi32> {
  %c0 = arith.constant 0 : i32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<65x1025xi8>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<257x1025xi8>
  %init = iree_hexagon.vtcm_empty() : tensor<65x257xi32>
  %filled = linalg.fill ins(%c0 : i32) outs(%init : tensor<65x257xi32>)
      -> tensor<65x257xi32>
  %result = linalg.matmul indexing_maps = #maps
      ins(%lhs_vtcm, %rhs_vtcm : tensor<65x1025xi8>, tensor<257x1025xi8>)
      outs(%filled : tensor<65x257xi32>) -> tensor<65x257xi32>
  return %result : tensor<65x257xi32>
}

// -----

// Another init is accumulated onto.

// CHECK-LABEL: func.func @convert_s8_accumulate(
// CHECK:       %[[INIT:.+]] = linalg.fill
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[INIT]] : tensor<64x32xi32>) <mode = accumulate>
func.func @convert_s8_accumulate(
    %lhs: tensor<64x32xi8>, %rhs: tensor<32x32xi8>) -> tensor<64x32xi32> {
  %c5 = arith.constant 5 : i32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<64x32xi8>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<32x32xi8>
  %init = iree_hexagon.vtcm_empty() : tensor<64x32xi32>
  %filled = linalg.fill ins(%c5 : i32) outs(%init : tensor<64x32xi32>)
      -> tensor<64x32xi32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<64x32xi8>, tensor<32x32xi8>)
      outs(%filled : tensor<64x32xi32>) -> tensor<64x32xi32>
  return %result : tensor<64x32xi32>
}
