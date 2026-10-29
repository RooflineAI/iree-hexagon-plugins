// RUN: iree-opt %s --split-input-file --transform-interpreter --canonicalize | FileCheck %s

// CHECK-LABEL: func.func @rows(
// CHECK: scf.for
// CHECK: tensor.extract_slice {{.*}} [128, 64] [1, 1]
// CHECK: iree_hexagon.hmx.tensor_pack
// CHECK: tensor<4x2x16x32x2xf16>
// CHECK: tensor.insert_slice
func.func @rows(%source: tensor<256x64xf16>, %dest: tensor<8x2x16x32x2xf16>) -> tensor<8x2x16x32x2xf16> {
  %r = iree_hexagon.hmx.tensor_pack ins(%source : tensor<256x64xf16>) outs(%dest : tensor<8x2x16x32x2xf16>) <dim = 0> -> tensor<8x2x16x32x2xf16>
  return %r : tensor<8x2x16x32x2xf16>
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %pack = transform.structured.match ops{["iree_hexagon.hmx.tensor_pack"]} in %root : (!transform.any_op) -> !transform.any_op
    %tile, %loop = transform.structured.tile_using_for %pack tile_sizes [4, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}

// -----

// CHECK-LABEL: func.func @columns(
// CHECK: scf.for
// CHECK: tensor.extract_slice {{.*}} [128, 64] [1, 1]
// CHECK: iree_hexagon.hmx.tensor_pack
// CHECK: tensor<2x4x16x32x2xf16>
// CHECK: tensor.insert_slice
func.func @columns(%source: tensor<256x64xf16>, %dest: tensor<2x8x16x32x2xf16>) -> tensor<2x8x16x32x2xf16> {
  %r = iree_hexagon.hmx.tensor_pack ins(%source : tensor<256x64xf16>) outs(%dest : tensor<2x8x16x32x2xf16>) <dim = 1> -> tensor<2x8x16x32x2xf16>
  return %r : tensor<2x8x16x32x2xf16>
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %pack = transform.structured.match ops{["iree_hexagon.hmx.tensor_pack"]} in %root : (!transform.any_op) -> !transform.any_op
    %tile, %loop = transform.structured.tile_using_for %pack tile_sizes [0, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}

// -----

// CHECK-LABEL: func.func @ragged(
// CHECK: scf.for
// CHECK: scf.for
// CHECK: affine.min
// CHECK: tensor.extract_slice {{.*}} : tensor<35x37xf16> to tensor<?x?xf16>
// CHECK: iree_hexagon.hmx.tensor_pack
// CHECK: tensor<1x1x16x32x2xf16>
func.func @ragged(%source: tensor<35x37xf16>, %dest: tensor<2x2x16x32x2xf16>) -> tensor<2x2x16x32x2xf16> {
  %r = iree_hexagon.hmx.tensor_pack ins(%source : tensor<35x37xf16>) outs(%dest : tensor<2x2x16x32x2xf16>) <dim = 0> -> tensor<2x2x16x32x2xf16>
  return %r : tensor<2x2x16x32x2xf16>
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %pack = transform.structured.match ops{["iree_hexagon.hmx.tensor_pack"]} in %root : (!transform.any_op) -> !transform.any_op
    %tile, %loops:2 = transform.structured.tile_using_for %pack tile_sizes [1, 1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
