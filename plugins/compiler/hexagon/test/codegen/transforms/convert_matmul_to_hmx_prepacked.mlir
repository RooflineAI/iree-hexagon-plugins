// RUN: iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-convert-matmul-to-hmx))' \
// RUN:   %s | FileCheck %s

// A matmul whose B the Hexagon encoding resolver prepacked, as dispatch
// formation leaves it: A [M, K/2, 2], B [N/32, K/2, 32, 2] (the N-major grid
// with each K tile's 16 row pairs collapsed into K/2), C [M, N/32, 32]. B gets
// no pack op: it is the column-major grid once K/2 is split back into
// (K/32, 16). A is packed from its [M, K] matrix, and the read-out writes C as
// the [M, N] matrix. Read-out modes apply as for a named matmul: here the
// +0.0 fill and the truncf-only consumer make it narrow, into the consumer's
// destination.

// CHECK-LABEL: func.func @prepacked_rhs(
// CHECK:       %[[A:.+]] = iree_hexagon.stage_to_vtcm %{{.+}} : tensor<64x32x2xf16>
// CHECK:       %[[B:.+]] = iree_hexagon.stage_to_vtcm %{{.+}} : tensor<2x32x32x2xf16>
// CHECK:       %[[A2D:.+]] = tensor.collapse_shape %[[A]] {{\[}}[0], [1, 2]] : tensor<64x32x2xf16> into tensor<64x64xf16>
// CHECK:       %[[GRID:.+]] = tensor.expand_shape %[[B]] {{\[}}[0], [1, 2], [3], [4]] output_shape [2, 2, 16, 32, 2] : tensor<2x32x32x2xf16> into tensor<2x2x16x32x2xf16>
// CHECK:       %[[PACKED_A:.+]] = iree_hexagon.hmx.tensor_pack ins(%[[A2D]] : tensor<64x64xf16>) {{.*}} -> tensor<2x2x16x32x2xf16>
// CHECK-NOT:   iree_hexagon.hmx.tensor_pack
// CHECK:       %[[PRODUCT:.+]] = iree_hexagon.hmx.tensor_matmul ins(%[[PACKED_A]], %[[GRID]] : tensor<2x2x16x32x2xf16>, tensor<2x2x16x32x2xf16>) {{.*}} <rhs_grid_order = column_major>
// CHECK:       %[[DEST:.+]] = iree_hexagon.vtcm_empty() : tensor<64x2x32xf16>
// CHECK:       %[[C2D:.+]] = tensor.collapse_shape %[[DEST]] {{\[}}[0], [1, 2]] : tensor<64x2x32xf16> into tensor<64x64xf16>
// CHECK:       %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack ins(%[[PRODUCT]] : {{.*}}) outs(%[[C2D]] : tensor<64x64xf16>) <mode = narrow>
// CHECK:       %[[RESULT:.+]] = tensor.expand_shape %[[READ]] {{\[}}[0], [1, 2]] output_shape [64, 2, 32] : tensor<64x64xf16> into tensor<64x2x32xf16>
// CHECK-NOT:   linalg.generic
// CHECK:       return %[[RESULT]]
func.func @prepacked_rhs(%lhs: tensor<64x32x2xf16>, %rhs: tensor<2x32x32x2xf16>)
    -> tensor<64x2x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<64x32x2xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<2x32x32x2xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<64x2x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<64x2x32xf32>)
      -> tensor<64x2x32xf32>
  %product = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
                       affine_map<(d0, d1, d2, d3, d4) -> (d1, d3, d2, d4)>,
                       affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%lhs_vtcm, %rhs_vtcm : tensor<64x32x2xf16>, tensor<2x32x32x2xf16>)
      outs(%filled : tensor<64x2x32xf32>) {
  ^bb0(%a: f16, %b: f16, %acc: f32):
    %a32 = arith.extf %a : f16 to f32
    %b32 = arith.extf %b : f16 to f32
    %mul = arith.mulf %a32, %b32 : f32
    %sum = arith.addf %acc, %mul : f32
    linalg.yield %sum : f32
  } -> tensor<64x2x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<64x2x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%product : tensor<64x2x32xf32>) outs(%dest : tensor<64x2x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<64x2x32xf16>
  return %result : tensor<64x2x32xf16>
}

// -----

// The same with the K tiles and their row pairs separate, B
// [N/32, K/32, 16, 32, 2] as the encoding materializes it: no reshape of B.
// A nonzero init keeps accumulate.

// CHECK-LABEL: func.func @prepacked_rhs_uncollapsed(
// CHECK:       %[[B:.+]] = iree_hexagon.stage_to_vtcm %{{.+}} : tensor<2x2x16x32x2xf16>
// CHECK:       %[[INIT:.+]] = linalg.fill
// CHECK:       iree_hexagon.hmx.tensor_matmul ins(%{{.+}}, %[[B]] : {{.*}}) {{.*}} <rhs_grid_order = column_major>
// CHECK:       %[[C2D:.+]] = tensor.collapse_shape %[[INIT]]
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[C2D]] : tensor<64x64xf32>) <mode = accumulate>
func.func @prepacked_rhs_uncollapsed(%lhs: tensor<64x2x16x2xf16>, %rhs: tensor<2x2x16x32x2xf16>)
    -> tensor<64x2x32xf32> {
  %one = arith.constant 1.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<64x2x16x2xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<2x2x16x32x2xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<64x2x32xf32>
  %filled = linalg.fill ins(%one : f32) outs(%init : tensor<64x2x32xf32>)
      -> tensor<64x2x32xf32>
  %product = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d3, d4, d5)>,
                       affine_map<(d0, d1, d2, d3, d4, d5) -> (d1, d3, d4, d2, d5)>,
                       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%lhs_vtcm, %rhs_vtcm : tensor<64x2x16x2xf16>, tensor<2x2x16x32x2xf16>)
      outs(%filled : tensor<64x2x32xf32>) {
  ^bb0(%a: f16, %b: f16, %acc: f32):
    %a32 = arith.extf %a : f16 to f32
    %b32 = arith.extf %b : f16 to f32
    %mul = arith.mulf %a32, %b32 : f32
    %sum = arith.addf %acc, %mul : f32
    linalg.yield %sum : f32
  } -> tensor<64x2x32xf32>
  return %product : tensor<64x2x32xf32>
}

// -----

// An activation B is packed in the program, by a separate dispatch, and
// dispatch formation moves the grid's row-pair interleave into the
// contraction's indexing map: B arrives as [N/32, K, 32], each N tile a
// row-major [K, 32] block (the micro hmx/ tests). Each block is packed here as
// one batch of the HMX pack, which gives the column-major grid.

// CHECK-LABEL: func.func @prepacked_rhs_without_interleave(
// CHECK:       %[[A:.+]] = iree_hexagon.stage_to_vtcm %{{.+}} : tensor<64x64xf16>
// CHECK:       %[[B:.+]] = iree_hexagon.stage_to_vtcm %{{.+}} : tensor<2x64x32xf16>
// CHECK:       %[[BLOCKS:.+]] = iree_hexagon.hmx.tensor_pack ins(%[[B]] : tensor<2x64x32xf16>) outs(%{{.+}} : tensor<2x2x1x16x32x2xf16>) <grid_order = row_major, dim = 0>
// CHECK:       %[[GRID:.+]] = tensor.collapse_shape %[[BLOCKS]] {{\[}}[0], [1, 2], [3], [4], [5]] : tensor<2x2x1x16x32x2xf16> into tensor<2x2x16x32x2xf16>
// CHECK:       %[[PACKED_A:.+]] = iree_hexagon.hmx.tensor_pack ins(%[[A]] : tensor<64x64xf16>)
// CHECK:       iree_hexagon.hmx.tensor_matmul ins(%[[PACKED_A]], %[[GRID]] : {{.*}}) {{.*}} <rhs_grid_order = column_major>
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} <mode = overwrite>
func.func @prepacked_rhs_without_interleave(%lhs: tensor<64x64xf16>, %rhs: tensor<2x64x32xf16>)
    -> tensor<64x2x32xf32> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<64x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<2x64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<64x2x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<64x2x32xf32>)
      -> tensor<64x2x32xf32>
  %product = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%lhs_vtcm, %rhs_vtcm : tensor<64x64xf16>, tensor<2x64x32xf16>)
      outs(%filled : tensor<64x2x32xf32>) {
  ^bb0(%a: f16, %b: f16, %acc: f32):
    %a32 = arith.extf %a : f16 to f32
    %b32 = arith.extf %b : f16 to f32
    %mul = arith.mulf %a32, %b32 : f32
    %sum = arith.addf %acc, %mul : f32
    linalg.yield %sum : f32
  } -> tensor<64x2x32xf32>
  return %product : tensor<64x2x32xf32>
}
