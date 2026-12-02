// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-tile-and-fuse-producer-consumer{tiling-level=hmx}, canonicalize, cse))' \
// RUN:   --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @tile_and_fuse_chain(
// CHECK: iree_hexagon.hmx.tensor_pack
// CHECK-NOT: iree_hexagon.hmx.tensor_pack
// CHECK: scf.forall
// CHECK-DAG: iree_hexagon.hmx.tensor_pack
// CHECK-DAG: %[[INIT:.+]] = iree_hexagon.vtcm_empty() : tensor<1x1x16x32x2xf16>
// CHECK: iree_hexagon.hmx.tensor_matmul {{.*}} outs(%[[INIT]]
// CHECK: iree_hexagon.hmx.tensor_unpack
// CHECK: tensor.parallel_insert_slice
func.func @tile_and_fuse_chain(
    %a: tensor<64x96xf16>, %bt: tensor<64x96xf16>, %c: tensor<64x64xf32>)
    -> tensor<64x64xf32> {
  %a_grid = iree_hexagon.vtcm_empty() : tensor<2x3x16x32x2xf16>
  %a_packed = iree_hexagon.hmx.tensor_pack
      ins(%a : tensor<64x96xf16>) outs(%a_grid : tensor<2x3x16x32x2xf16>)
      <grid_order = row_major, dim = 0> -> tensor<2x3x16x32x2xf16>
  %b_grid = iree_hexagon.vtcm_empty() : tensor<3x2x16x32x2xf16>
  %b_packed = iree_hexagon.hmx.tensor_pack
      ins(%bt : tensor<64x96xf16>) outs(%b_grid : tensor<3x2x16x32x2xf16>)
      <grid_order = row_major, dim = 1> -> tensor<3x2x16x32x2xf16>
  %readout = iree_hexagon.vtcm_empty() : tensor<2x2x16x32x2xf16>
  %product = iree_hexagon.hmx.tensor_matmul
      ins(%a_packed, %b_packed : tensor<2x3x16x32x2xf16>,
                                 tensor<3x2x16x32x2xf16>)
      outs(%readout : tensor<2x2x16x32x2xf16>) <rhs_grid_order = row_major>
      -> tensor<2x2x16x32x2xf16>
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%product : tensor<2x2x16x32x2xf16>) outs(%c : tensor<64x64xf32>)
      <mode = overwrite> {lowering_config = #iree_hexagon.lowering_config<distribution = [0, 0], hmx = [1, 1], pack_at_hmx = [0]>} -> tensor<64x64xf32>
  return %result : tensor<64x64xf32>
}

// -----

// CHECK-LABEL: func.func @tile_and_fuse_batched_ragged(
// CHECK: iree_hexagon.hmx.tensor_pack
// CHECK: iree_hexagon.hmx.tensor_pack
// CHECK: scf.forall
// CHECK: %[[INIT:.+]] = iree_hexagon.vtcm_empty() : tensor<1x1x1x16x32x2xf16>
// CHECK: iree_hexagon.hmx.tensor_matmul {{.*}} outs(%[[INIT]]
// CHECK: iree_hexagon.hmx.tensor_unpack
// CHECK: tensor.parallel_insert_slice
func.func @tile_and_fuse_batched_ragged(
    %a: tensor<2x33x64xf16>, %b: tensor<2x64x33xf16>, %c: tensor<2x33x33xf32>)
    -> tensor<2x33x33xf32> {
  %a_grid = iree_hexagon.vtcm_empty() : tensor<2x2x2x16x32x2xf16>
  %a_packed = iree_hexagon.hmx.tensor_pack
      ins(%a : tensor<2x33x64xf16>) outs(%a_grid : tensor<2x2x2x16x32x2xf16>)
      <grid_order = row_major, dim = 0> -> tensor<2x2x2x16x32x2xf16>
  %b_grid = iree_hexagon.vtcm_empty() : tensor<2x2x2x16x32x2xf16>
  %b_packed = iree_hexagon.hmx.tensor_pack
      ins(%b : tensor<2x64x33xf16>) outs(%b_grid : tensor<2x2x2x16x32x2xf16>)
      <grid_order = row_major, dim = 0> -> tensor<2x2x2x16x32x2xf16>
  %readout = iree_hexagon.vtcm_empty() : tensor<2x2x2x16x32x2xf16>
  %product = iree_hexagon.hmx.tensor_matmul
      ins(%a_packed, %b_packed : tensor<2x2x2x16x32x2xf16>,
                                 tensor<2x2x2x16x32x2xf16>)
      outs(%readout : tensor<2x2x2x16x32x2xf16>) <rhs_grid_order = row_major>
      -> tensor<2x2x2x16x32x2xf16>
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%product : tensor<2x2x2x16x32x2xf16>) outs(%c : tensor<2x33x33xf32>)
      <mode = accumulate> {lowering_config = #iree_hexagon.lowering_config<distribution = [0, 0, 0], hmx = [1, 1, 1]>} -> tensor<2x33x33xf32>
  return %result : tensor<2x33x33xf32>
}
