// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-test-hmx-tile-and-fuse{tile-sizes=1,2}, canonicalize, cse))' \
// RUN:   --split-input-file --verify-diagnostics %s | FileCheck %s

// Tile sizes must divide the tile grid. Tiling a 2x3 grid in 1x2 blocks would
// give the edge block a 1x?x16x32x2 grid, which the verifier rejects, so the
// tiling fails cleanly instead of building that op (the first two errors are
// upstream SCF tiling's, the last the test pass's).
func.func @unpack_non_dividing_grid_tile(
    %grid: tensor<2x3x16x32x2xf16>, %c: tensor<64x96xf32>)
    -> tensor<64x96xf32> {
  // expected-error @+3 {{failed to tile operation}}
  // expected-error @+2 {{failed to generate tiling loops}}
  // expected-error @+1 {{failed to tile and fuse}}
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%grid : tensor<2x3x16x32x2xf16>) outs(%c : tensor<64x96xf32>)
      <mode = overwrite> -> tensor<64x96xf32>
  return %result : tensor<64x96xf32>
}

// -----

// The same for the whole pack, matmul and unpack chain.
func.func @chain_non_dividing_grid_tile(
    %a: tensor<64x96xf16>, %bt: tensor<96x96xf16>, %c: tensor<64x96xf32>)
    -> tensor<64x96xf32> {
  %a_grid = iree_hexagon.vtcm_empty() : tensor<2x3x16x32x2xf16>
  %a_packed = iree_hexagon.hmx.tensor_pack
      ins(%a : tensor<64x96xf16>) outs(%a_grid : tensor<2x3x16x32x2xf16>)
      <grid_order = row_major, dim = 0> -> tensor<2x3x16x32x2xf16>
  %b_grid = iree_hexagon.vtcm_empty() : tensor<3x3x16x32x2xf16>
  %b_packed = iree_hexagon.hmx.tensor_pack
      ins(%bt : tensor<96x96xf16>) outs(%b_grid : tensor<3x3x16x32x2xf16>)
      <grid_order = column_major, dim = 1> -> tensor<3x3x16x32x2xf16>
  %readout = iree_hexagon.vtcm_empty() : tensor<2x3x16x32x2xf16>
  %product = iree_hexagon.hmx.tensor_matmul
      ins(%a_packed, %b_packed : tensor<2x3x16x32x2xf16>,
                                 tensor<3x3x16x32x2xf16>)
      outs(%readout : tensor<2x3x16x32x2xf16>) <rhs_grid_order = column_major>
      -> tensor<2x3x16x32x2xf16>
  // expected-error @+3 {{failed to tile operation}}
  // expected-error @+2 {{failed to generate tiling loops}}
  // expected-error @+1 {{failed to tile and fuse}}
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%product : tensor<2x3x16x32x2xf16>) outs(%c : tensor<64x96xf32>)
      <mode = overwrite> -> tensor<64x96xf32>
  return %result : tensor<64x96xf32>
}

// -----

// A dividing size larger than one tile still tiles: a 2x4 grid in 1x2 blocks.
// CHECK-LABEL: func.func @unpack_dividing_grid_tile(
// CHECK:       scf.forall ({{.+}}) = (0, 0) to (2, 4) step (1, 2)
// CHECK:         tensor.extract_slice {{.+}} : tensor<2x4x16x32x2xf16> to tensor<1x2x16x32x2xf16>
// CHECK:         iree_hexagon.hmx.tensor_unpack ins({{.+}} : tensor<1x2x16x32x2xf16>) outs({{.+}} : tensor<32x64xf32>) <mode = overwrite>
func.func @unpack_dividing_grid_tile(
    %grid: tensor<2x4x16x32x2xf16>, %c: tensor<64x128xf32>)
    -> tensor<64x128xf32> {
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%grid : tensor<2x4x16x32x2xf16>) outs(%c : tensor<64x128xf32>)
      <mode = overwrite> -> tensor<64x128xf32>
  return %result : tensor<64x128xf32>
}
