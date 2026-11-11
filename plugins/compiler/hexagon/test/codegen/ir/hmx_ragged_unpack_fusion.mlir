// RUN: iree-opt %s --transform-interpreter --canonicalize | FileCheck %s

module attributes {transform.with_named_sequence} {
// CHECK-LABEL: func.func @fuse_ragged_unpack_panel(
// CHECK:       scf.for
// CHECK:         %[[SOURCE:.+]] = tensor.extract_slice %{{.+}}[0, %{{.+}}, 0, 0, 0] [2, 1, 16, 32, 2]
// CHECK:         %[[DEST:.+]] = tensor.extract_slice %{{.+}}[0, %{{.+}}] [33, 32] [1, 1]
// CHECK:         %[[UNPACKED:.+]] = iree_hexagon.hmx.tensor_unpack ins(%[[SOURCE]] : tensor<2x1x16x32x2xf16>) outs(%[[DEST]] : tensor<33x32xf32>)
// CHECK:         tensor.insert_slice %[[UNPACKED]]
func.func @fuse_ragged_unpack_panel(
    %source: tensor<2x2x16x32x2xf16>,
    %unpack_init: tensor<33x64xf32>,
    %consumer_init: tensor<33x64xf32>) -> tensor<33x64xf32> {
  %unpacked = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<2x2x16x32x2xf16>)
      outs(%unpack_init : tensor<33x64xf32>)
      <dim = 0> -> tensor<33x64xf32>
  %consumer = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%unpacked : tensor<33x64xf32>)
      outs(%consumer_init : tensor<33x64xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
  } -> tensor<33x64xf32>
  return %consumer : tensor<33x64xf32>
}


  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %unpack = transform.structured.match ops{["iree_hexagon.hmx.tensor_unpack"]} in %root : (!transform.any_op) -> !transform.any_op
    %consumer = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    %tile, %loop = transform.structured.tile_using_for %consumer tile_sizes [0, 32] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %fused, %new_loop = transform.structured.fuse_into_containing_op %unpack into %loop : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
