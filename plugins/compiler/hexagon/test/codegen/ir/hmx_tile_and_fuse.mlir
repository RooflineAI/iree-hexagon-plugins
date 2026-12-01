// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-test-hmx-tile-and-fuse{tile-sizes=1,1}, canonicalize, cse))' \
// RUN:   --split-input-file %s | FileCheck %s
// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-test-hmx-tile-and-fuse{tile-sizes=1,1,1}, canonicalize, cse))' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=BATCH

// Upstream SCF tile-and-fuse through the HMX ops' TilingInterface: the unpack
// is tiled to one 32x32 output tile, the matmul and both packs are fused into
// the loop as producers, and the read-out temporary, a slice of an empty VTCM
// grid, folds to a one-tile (2 KB) vtcm_empty.

// A is 64x96 (M x K); B arrives transposed (N x K = 64 x 96) and is packed
// into the N-major (column-major) grid [N_tiles, K_tiles]; the result is
// written in overwrite mode.
// CHECK-LABEL: func.func @tile_and_fuse_chain(
// CHECK-SAME:    %[[A:[^:]+]]: tensor<64x96xf16>
// CHECK-SAME:    %[[BT:[^:]+]]: tensor<64x96xf16>
// CHECK-SAME:    %[[C:[^:]+]]: tensor<64x64xf32>
// CHECK-NOT:   iree_hexagon.hmx
// CHECK:       scf.forall (%[[M:[a-z0-9_]+]], %[[N:[a-z0-9_]+]]) in (2, 2) shared_outs(%[[OUT:[a-z0-9_]+]] = %[[C]])
// CHECK:         %[[ROW:.+]] = affine.apply #{{.+}}(%[[M]])
// CHECK:         %[[A_ROWS:.+]] = tensor.extract_slice %[[A]][%[[ROW]], 0] [32, 96] [1, 1]
// CHECK:         %[[GRID:.+]] = iree_hexagon.vtcm_empty() : tensor<1x3x16x32x2xf16>
// CHECK:         %[[A_PACK:.+]] = iree_hexagon.hmx.tensor_pack ins(%[[A_ROWS]] : tensor<32x96xf16>) outs(%[[GRID]] : tensor<1x3x16x32x2xf16>) <grid_order = row_major, dim = 0>
// CHECK:         %[[COL:.+]] = affine.apply #{{.+}}(%[[N]])
// CHECK:         %[[B_COLS:.+]] = tensor.extract_slice %[[BT]][%[[COL]], 0] [32, 96] [1, 1]
// CSE merges the two identical empty grids; neither pack reads its
// destination, so bufferization gives them separate buffers without a copy.
// CHECK:         %[[B_PACK:.+]] = iree_hexagon.hmx.tensor_pack ins(%[[B_COLS]] : tensor<32x96xf16>) outs(%[[GRID]] : tensor<1x3x16x32x2xf16>) <grid_order = column_major, dim = 1>
// CHECK:         %[[READOUT:.+]] = iree_hexagon.vtcm_empty() : tensor<1x1x16x32x2xf16>
// CHECK:         %[[PRODUCT:.+]] = iree_hexagon.hmx.tensor_matmul ins(%[[A_PACK]], %[[B_PACK]] : tensor<1x3x16x32x2xf16>, tensor<1x3x16x32x2xf16>) outs(%[[READOUT]] : tensor<1x1x16x32x2xf16>) <rhs_grid_order = column_major>
// CHECK:         %[[TILE:.+]] = tensor.extract_slice %[[PRODUCT]][0, 0, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1] : tensor<1x1x16x32x2xf16> to tensor<16x32x2xf16>
// CHECK:         %[[DEST:.+]] = tensor.extract_slice %[[OUT]][%[[ROW]], %[[COL]]] [32, 32] [1, 1]
// CHECK:         %[[UNPACKED:.+]] = iree_hexagon.hmx.tensor_unpack ins(%[[TILE]] : tensor<16x32x2xf16>) outs(%[[DEST]] : tensor<32x32xf32>) <mode = overwrite>
// CHECK:         tensor.parallel_insert_slice %[[UNPACKED]] into %[[OUT]][%[[ROW]], %[[COL]]] [32, 32] [1, 1]
// CHECK-NOT:   iree_hexagon.vtcm_empty() : tensor<2x2x16x32x2xf16>
func.func @tile_and_fuse_chain(
    %a: tensor<64x96xf16>, %bt: tensor<64x96xf16>, %c: tensor<64x64xf32>)
    -> tensor<64x64xf32> {
  %a_grid = iree_hexagon.vtcm_empty() : tensor<2x3x16x32x2xf16>
  %a_packed = iree_hexagon.hmx.tensor_pack
      ins(%a : tensor<64x96xf16>) outs(%a_grid : tensor<2x3x16x32x2xf16>)
      <grid_order = row_major, dim = 0> -> tensor<2x3x16x32x2xf16>
  %b_grid = iree_hexagon.vtcm_empty() : tensor<2x3x16x32x2xf16>
  %b_packed = iree_hexagon.hmx.tensor_pack
      ins(%bt : tensor<64x96xf16>) outs(%b_grid : tensor<2x3x16x32x2xf16>)
      <grid_order = column_major, dim = 1> -> tensor<2x3x16x32x2xf16>
  %readout = iree_hexagon.vtcm_empty() : tensor<2x2x16x32x2xf16>
  %product = iree_hexagon.hmx.tensor_matmul
      ins(%a_packed, %b_packed : tensor<2x3x16x32x2xf16>,
                                 tensor<2x3x16x32x2xf16>)
      outs(%readout : tensor<2x2x16x32x2xf16>) <rhs_grid_order = column_major>
      -> tensor<2x2x16x32x2xf16>
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%product : tensor<2x2x16x32x2xf16>) outs(%c : tensor<64x64xf32>)
      <mode = overwrite> -> tensor<64x64xf32>
  return %result : tensor<64x64xf32>
}

// -----

// Pack and matmul never read their init, so a slice of an empty VTCM value
// as init becomes an empty VTCM value of the slice's type. A slice with any
// other use stays a slice, so that a later insert back into its source keeps
// working in place.
// CHECK-LABEL: func.func @fold_empty_init_slices(
// CHECK:       %[[GRID:.+]] = iree_hexagon.vtcm_empty() : tensor<4x4x16x32x2xf16>
// CHECK:       %[[PACK_DEST:.+]] = iree_hexagon.vtcm_empty() : tensor<1x2x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} outs(%[[PACK_DEST]]
// CHECK:       %[[TILE:.+]] = iree_hexagon.vtcm_empty() : tensor<1x1x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_matmul {{.*}} outs(%[[TILE]]
// CHECK:       %[[KEPT:.+]] = tensor.extract_slice %[[GRID]]
// CHECK:       return {{.*}}, {{.*}}, %[[KEPT]]
func.func @fold_empty_init_slices(%row: index, %source: tensor<32x64xf16>,
    %lhs: tensor<1x2x16x32x2xf16>, %rhs: tensor<2x1x16x32x2xf16>)
    -> (tensor<1x2x16x32x2xf16>, tensor<1x1x16x32x2xf16>,
        tensor<1x1x16x32x2xf16>) {
  %grid = iree_hexagon.vtcm_empty() : tensor<4x4x16x32x2xf16>
  %pack_dest = tensor.extract_slice %grid[%row, 0, 0, 0, 0] [1, 2, 16, 32, 2]
      [1, 1, 1, 1, 1] : tensor<4x4x16x32x2xf16> to tensor<1x2x16x32x2xf16>
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<32x64xf16>) outs(%pack_dest : tensor<1x2x16x32x2xf16>)
      <grid_order = row_major, dim = 0> -> tensor<1x2x16x32x2xf16>
  %tile = tensor.extract_slice %grid[%row, 1, 0, 0, 0] [1, 1, 16, 32, 2]
      [1, 1, 1, 1, 1] : tensor<4x4x16x32x2xf16> to tensor<1x1x16x32x2xf16>
  %product = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<1x2x16x32x2xf16>, tensor<2x1x16x32x2xf16>)
      outs(%tile : tensor<1x1x16x32x2xf16>) <rhs_grid_order = row_major>
      -> tensor<1x1x16x32x2xf16>
  %kept = tensor.extract_slice %grid[%row, 2, 0, 0, 0] [1, 1, 16, 32, 2]
      [1, 1, 1, 1, 1] : tensor<4x4x16x32x2xf16> to tensor<1x1x16x32x2xf16>
  return %packed, %product, %kept
      : tensor<1x2x16x32x2xf16>, tensor<1x1x16x32x2xf16>,
        tensor<1x1x16x32x2xf16>
}

// -----

// Batched and ragged: two 33x64 x 64x33 matmuls (an attention-like batch),
// accumulated into a bias. The loop runs over (batch, M tile, N tile); every
// packed slice is clipped to the 33-row / 33-column matrices.
// BATCH-LABEL: func.func @tile_and_fuse_batched_ragged(
// BATCH-SAME:    %[[A:[^:]+]]: tensor<2x33x64xf16>
// BATCH-SAME:    %[[B:[^:]+]]: tensor<2x64x33xf16>
// BATCH-SAME:    %[[C:[^:]+]]: tensor<2x33x33xf32>
// BATCH:       scf.forall (%[[BI:[a-z0-9_]+]], %[[M:[a-z0-9_]+]], %[[N:[a-z0-9_]+]]) in (2, 2, 2) shared_outs(%[[OUT:[a-z0-9_]+]] = %[[C]])
// BATCH:         %[[ROW:.+]] = affine.apply #{{.+}}(%[[M]])
// BATCH:         %[[M_SIZE:.+]] = affine.min #{{.+}}(%[[M]])
// BATCH:         %[[A_ROWS:.+]] = tensor.extract_slice %[[A]][%[[BI]], %[[ROW]], 0] [1, %[[M_SIZE]], 64] [1, 1, 1] : tensor<2x33x64xf16> to tensor<1x?x64xf16>
// BATCH:         %[[A_PACK:.+]] = iree_hexagon.hmx.tensor_pack ins(%[[A_ROWS]] : tensor<1x?x64xf16>) outs(%{{.+}} : tensor<1x1x2x16x32x2xf16>) <grid_order = row_major, dim = 0>
// BATCH:         %[[COL:.+]] = affine.apply #{{.+}}(%[[N]])
// BATCH:         %[[N_SIZE:.+]] = affine.min #{{.+}}(%[[N]])
// BATCH:         %[[B_COLS:.+]] = tensor.extract_slice %[[B]][%[[BI]], 0, %[[COL]]] [1, 64, %[[N_SIZE]]] [1, 1, 1] : tensor<2x64x33xf16> to tensor<1x64x?xf16>
// BATCH:         %[[B_PACK:.+]] = iree_hexagon.hmx.tensor_pack ins(%[[B_COLS]] : tensor<1x64x?xf16>) outs(%{{.+}} : tensor<1x2x1x16x32x2xf16>) <grid_order = row_major, dim = 0>
// BATCH:         %[[READOUT:.+]] = iree_hexagon.vtcm_empty() : tensor<1x1x1x16x32x2xf16>
// BATCH:         %[[PRODUCT:.+]] = iree_hexagon.hmx.tensor_matmul ins(%[[A_PACK]], %[[B_PACK]] : tensor<1x1x2x16x32x2xf16>, tensor<1x2x1x16x32x2xf16>) outs(%[[READOUT]] : tensor<1x1x1x16x32x2xf16>) <rhs_grid_order = row_major>
// BATCH:         %[[DEST:.+]] = tensor.extract_slice %[[OUT]][%[[BI]], %[[ROW]], %[[COL]]] [1, %[[M_SIZE]], %[[N_SIZE]]] [1, 1, 1] : tensor<2x33x33xf32> to tensor<1x?x?xf32>
// BATCH:         %[[UNPACKED:.+]] = iree_hexagon.hmx.tensor_unpack ins(%[[PRODUCT]] : tensor<1x1x1x16x32x2xf16>) outs(%[[DEST]] : tensor<1x?x?xf32>) <mode = accumulate>
// BATCH:         tensor.parallel_insert_slice %[[UNPACKED]] into %[[OUT]][%[[BI]], %[[ROW]], %[[COL]]] [1, %[[M_SIZE]], %[[N_SIZE]]] [1, 1, 1]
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
      <mode = accumulate> -> tensor<2x33x33xf32>
  return %result : tensor<2x33x33xf32>
}
