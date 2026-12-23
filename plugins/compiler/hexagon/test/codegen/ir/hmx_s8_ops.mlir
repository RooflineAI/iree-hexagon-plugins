// RUN: iree-opt --split-input-file %s | FileCheck %s

// The i8 forms of the HMX ops: 64x32 activation and read-out tiles, 32x32
// weight tiles, and one more row of weight tiles than K needs.

// CHECK-LABEL: func.func @s8_accumulator_primitives(
// CHECK: iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<64x32xi32>
// CHECK: iree_hexagon.hmx.mma
// CHECK: iree_hexagon.hmx.acc.read %{{.+}}, %{{.+}} config(%{{.+}} : memref<8x32x4xi8, 1>)
func.func @s8_accumulator_primitives(
    %lhs: memref<16x32x4xi8, 1>, %rhs: memref<8x32x4xi8, 1>,
    %config: memref<8x32x4xi8, 1>, %dest: memref<16x32x4xi32, 1>) {
  %zero = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<64x32xi32>
  %next = iree_hexagon.hmx.mma %lhs, %rhs, %zero
      : memref<16x32x4xi8, 1>, memref<8x32x4xi8, 1>,
        !iree_hexagon.hmx.acc<64x32xi32> -> !iree_hexagon.hmx.acc<64x32xi32>
  iree_hexagon.hmx.acc.read %next, %dest config(%config : memref<8x32x4xi8, 1>)
      : !iree_hexagon.hmx.acc<64x32xi32>, memref<16x32x4xi32, 1>
  return
}

// -----

// CHECK-LABEL: func.func @s8_tensor_ops(
// CHECK: iree_hexagon.hmx.tensor_pack {{.*}} -> tensor<2x3x16x32x4xi8>
// CHECK: iree_hexagon.hmx.tensor_pack {{.*}} <dim = 1> -> tensor<4x2x8x32x4xi8>
// CHECK: iree_hexagon.hmx.tensor_matmul {{.*}} -> tensor<2x2x16x32x4xi32>
// CHECK: iree_hexagon.hmx.tensor_unpack {{.*}} <mode = accumulate> -> tensor<65x33xi32>
func.func @s8_tensor_ops(
    %a: tensor<65x65xi8>, %b: tensor<33x65xi8>,
    %a_grid: tensor<2x3x16x32x4xi8>, %b_grid: tensor<4x2x8x32x4xi8>,
    %readout: tensor<2x2x16x32x4xi32>, %dest: tensor<65x33xi32>)
    -> tensor<65x33xi32> {
  %pa = iree_hexagon.hmx.tensor_pack ins(%a : tensor<65x65xi8>)
      outs(%a_grid : tensor<2x3x16x32x4xi8>) <dim = 0> -> tensor<2x3x16x32x4xi8>
  %pb = iree_hexagon.hmx.tensor_pack ins(%b : tensor<33x65xi8>)
      outs(%b_grid : tensor<4x2x8x32x4xi8>) <dim = 1> -> tensor<4x2x8x32x4xi8>
  %p = iree_hexagon.hmx.tensor_matmul
      ins(%pa, %pb : tensor<2x3x16x32x4xi8>, tensor<4x2x8x32x4xi8>)
      outs(%readout : tensor<2x2x16x32x4xi32>) -> tensor<2x2x16x32x4xi32>
  %r = iree_hexagon.hmx.tensor_unpack ins(%p : tensor<2x2x16x32x4xi32>)
      outs(%dest : tensor<65x33xi32>) <mode = accumulate> -> tensor<65x33xi32>
  return %r : tensor<65x33xi32>
}

// -----

// CHECK-LABEL: func.func @s8_matmul_max_k(
// CHECK: iree_hexagon.hmx.tensor_matmul
func.func @s8_matmul_max_k(
    %lhs: tensor<1x1024x16x32x4xi8>, %rhs: tensor<1025x1x8x32x4xi8>,
    %acc: tensor<1x1x16x32x4xi32>) -> tensor<1x1x16x32x4xi32> {
  %0 = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<1x1024x16x32x4xi8>, tensor<1025x1x8x32x4xi8>)
      outs(%acc : tensor<1x1x16x32x4xi32>) -> tensor<1x1x16x32x4xi32>
  return %0 : tensor<1x1x16x32x4xi32>
}
