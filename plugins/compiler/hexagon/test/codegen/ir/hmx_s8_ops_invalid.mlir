// RUN: iree-opt --split-input-file --verify-diagnostics %s

// The last row of weight tiles is the read-out configuration, so K = 33 needs
// three rows.
func.func @reject_weight_grid_without_config(
    %b: tensor<33x32xi8>, %grid: tensor<2x1x8x32x4xi8>) {
  // expected-error @+1 {{destination grid's row tiles (1) do not cover ceil(33/32) = 2}}
  %0 = iree_hexagon.hmx.tensor_pack ins(%b : tensor<33x32xi8>)
      outs(%grid : tensor<2x1x8x32x4xi8>) <dim = 0> -> tensor<2x1x8x32x4xi8>
  return
}

// -----

func.func @reject_matmul_weight_grid_without_config(
    %lhs: tensor<1x2x16x32x4xi8>, %rhs: tensor<2x1x8x32x4xi8>,
    %acc: tensor<1x1x16x32x4xi32>) {
  // expected-error @+1 {{lhs and rhs K tile counts must match}}
  %0 = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<1x2x16x32x4xi8>, tensor<2x1x8x32x4xi8>)
      outs(%acc : tensor<1x1x16x32x4xi32>) -> tensor<1x1x16x32x4xi32>
  return
}

// -----

// The bias is folded into the f16 read-out only.
func.func @reject_s8_bias(
    %lhs: tensor<1x1x16x32x4xi8>, %rhs: tensor<2x1x8x32x4xi8>,
    %acc: tensor<1x1x16x32x4xi32>) {
  // expected-error @+1 {{an i8 matmul takes no bias}}
  %0 = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<1x1x16x32x4xi8>, tensor<2x1x8x32x4xi8>)
      outs(%acc : tensor<1x1x16x32x4xi32>) <bias = 1.0> -> tensor<1x1x16x32x4xi32>
  return
}

// -----

func.func @reject_s8_read_without_config(
    %acc: !iree_hexagon.hmx.acc<64x32xi32>, %dest: memref<16x32x4xi32, 1>) {
  // expected-error @+1 {{an i32 accumulator needs a config, the i8 [8, 32, 4] tile after the weights}}
  iree_hexagon.hmx.acc.read %acc, %dest
      : !iree_hexagon.hmx.acc<64x32xi32>, memref<16x32x4xi32, 1>
  return
}

// -----

// Both grids agree on 1025 K tiles, one more than the exact read-out supports.
func.func @reject_s8_matmul_too_deep(
    %lhs: tensor<1x1025x16x32x4xi8>, %rhs: tensor<1026x1x8x32x4xi8>,
    %acc: tensor<1x1x16x32x4xi32>) {
  // expected-error @+1 {{i8 matmul requires K <= 32768 for exact i32 read-out}}
  %0 = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<1x1025x16x32x4xi8>, tensor<1026x1x8x32x4xi8>)
      outs(%acc : tensor<1x1x16x32x4xi32>) -> tensor<1x1x16x32x4xi32>
  return
}

// -----

func.func @reject_s8_buffer_matmul_too_deep(
    %lhs: memref<1x1025x16x32x4xi8, 1>, %rhs: memref<1026x1x8x32x4xi8, 1>,
    %acc: memref<16x32x4xi32, 1>) {
  // expected-error @+1 {{i8 matmul requires K <= 32768 for exact i32 read-out}}
  iree_hexagon.hmx.matmul
      ins(%lhs, %rhs : memref<1x1025x16x32x4xi8, 1>, memref<1026x1x8x32x4xi8, 1>)
      outs(%acc : memref<16x32x4xi32, 1>)
  return
}
