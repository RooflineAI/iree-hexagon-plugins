// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-tile{tiling-level=vector_common_parallel}))' \
// RUN:   --split-input-file %s | FileCheck %s

// These tests exercise the regular tiling paths of the HMX tensor operations.

// Tiling coordinates count physical HMX tiles, so [1, 1] corresponds to a
// logical 32x32 output tile.
#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1]>

// CHECK-LABEL: func.func @tile_unpack_grid(
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG: %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG: %[[C3:.+]] = arith.constant 3 : index
// CHECK: scf.for %[[M:[a-z0-9_]+]] = %[[C0]] to %[[C2]] step %[[C1]]
// CHECK:   scf.for %[[N:[a-z0-9_]+]] = %[[C0]] to %[[C3]] step %[[C1]]
// CHECK:     %[[SOURCE_TILE:.+]] = tensor.extract_slice %{{.+}}[%[[M]], %[[N]], 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1]
// CHECK:     %[[DEST_TILE:.+]] = tensor.extract_slice %{{.+}}[{{.+}}, {{.+}}] [32, 32] [1, 1]
// CHECK:     %[[TILED:.+]] = iree_hexagon.hmx.tensor_unpack
// CHECK-SAME:  ins(%[[SOURCE_TILE]] : tensor<16x32x2xf16>)
// CHECK-SAME:  outs(%[[DEST_TILE]] : tensor<32x32xf32>)
// CHECK:     tensor.insert_slice %[[TILED]]
func.func @tile_unpack_grid(
    %source: tensor<2x3x16x32x2xf16>,
    %dest: tensor<64x96xf32>) -> tensor<64x96xf32> {
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<2x3x16x32x2xf16>)
      outs(%dest : tensor<64x96xf32>)
      <mode = accumulate> {lowering_config = #tile_config}
      -> tensor<64x96xf32>
  return %result : tensor<64x96xf32>
}

// -----

#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1]>

// The physical source grid remains 2x2, but logical destination tiles are
// clipped to the remaining rows and columns. This prevents the final tiles from
// constructing out-of-bounds 32x32 slices of a 35x37 destination.

// CHECK-LABEL: func.func @tile_ragged_unpack_grid(
// CHECK:       scf.for
// CHECK:         scf.for
// CHECK-DAG:       %[[M_SIZE:.+]] = affine.min
// CHECK-DAG:       %[[N_SIZE:.+]] = affine.min
// CHECK:           %[[DEST_TILE:.+]] = tensor.extract_slice %{{.+}}[{{.+}}, {{.+}}] [%[[M_SIZE]], %[[N_SIZE]]] [1, 1] : tensor<35x37xf32> to tensor<?x?xf32>
// CHECK:           %[[TILED:.+]] = iree_hexagon.hmx.tensor_unpack
// CHECK-SAME:        outs(%[[DEST_TILE]] : tensor<?x?xf32>)
// CHECK-DAG:       %[[INSERT_M_SIZE:.+]] = affine.min
// CHECK-DAG:       %[[INSERT_N_SIZE:.+]] = affine.min
// CHECK:           tensor.insert_slice %[[TILED]] into %{{.+}}[{{.+}}, {{.+}}] [%[[INSERT_M_SIZE]], %[[INSERT_N_SIZE]]] [1, 1]
func.func @tile_ragged_unpack_grid(
    %source: tensor<2x2x16x32x2xf16>,
    %dest: tensor<35x37xf32>) -> tensor<35x37xf32> {
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<2x2x16x32x2xf16>)
      outs(%dest : tensor<35x37xf32>)
      <mode = accumulate> {lowering_config = #tile_config}
      -> tensor<35x37xf32>
  return %result : tensor<35x37xf32>
}

// -----

#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1]>

// CHECK-LABEL: func.func @tile_matmul_grid(
// CHECK: scf.for
// CHECK:   scf.for
// CHECK:     %[[LHS_TILE:.+]] = tensor.extract_slice %{{.+}}[{{.+}}, 0, 0, 0, 0] [1, 4, 16, 32, 2] [1, 1, 1, 1, 1]
// CHECK:     %[[RHS_TILE:.+]] = tensor.extract_slice %{{.+}}[0, {{.+}}, 0, 0, 0] [4, 1, 16, 32, 2] [1, 1, 1, 1, 1]
// CHECK:     %[[ACC_TILE:.+]] = tensor.extract_slice %{{.+}}[{{.+}}, {{.+}}, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1]
// CHECK:     %[[TILED:.+]] = iree_hexagon.hmx.tensor_matmul
// CHECK-SAME:  ins(%[[LHS_TILE]], %[[RHS_TILE]]
// CHECK-SAME:  outs(%[[ACC_TILE]]
// CHECK:     tensor.insert_slice %[[TILED]]
func.func @tile_matmul_grid(
    %lhs: tensor<2x4x16x32x2xf16>,
    %rhs: tensor<4x3x16x32x2xf16>,
    %acc: tensor<2x3x16x32x2xf16>) -> tensor<2x3x16x32x2xf16> {
  %result = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<2x4x16x32x2xf16>,
                       tensor<4x3x16x32x2xf16>)
      outs(%acc : tensor<2x3x16x32x2xf16>) <rhs_grid_order = row_major>
      {lowering_config = #tile_config}
      -> tensor<2x3x16x32x2xf16>
  return %result : tensor<2x3x16x32x2xf16>
}

// -----

#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1]>

// After workgroup distribution the logical destination of a ragged matmul is
// dynamic along N (e.g. `tensor<1537x?xf32>`), so both boundary clips have to
// be computed at runtime from the destination operand.

// CHECK-LABEL: func.func @tile_dynamic_unpack_dest(
// CHECK-SAME:    %[[SOURCE:[^:]+]]: tensor<2x2x16x32x2xf16>
// CHECK-SAME:    %[[DEST:[^:]+]]: tensor<35x?xf32>
// CHECK:       scf.for
// CHECK:         scf.for
// CHECK-DAG:       %[[N_EXTENT:.+]] = tensor.dim %[[DEST]]
// CHECK-DAG:       %[[M_SIZE:.+]] = affine.min
// CHECK-DAG:       %[[N_SIZE:.+]] = affine.min
// CHECK:           %[[DEST_TILE:.+]] = tensor.extract_slice %{{.+}}[{{.+}}, {{.+}}] [%{{.+}}, %{{.+}}] [1, 1] : tensor<35x?xf32> to tensor<?x?xf32>
// CHECK:           iree_hexagon.hmx.tensor_unpack
// CHECK-SAME:        outs(%[[DEST_TILE]] : tensor<?x?xf32>)
func.func @tile_dynamic_unpack_dest(
    %source: tensor<2x2x16x32x2xf16>,
    %dest: tensor<35x?xf32>) -> tensor<35x?xf32> {
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<2x2x16x32x2xf16>)
      outs(%dest : tensor<35x?xf32>)
      <mode = accumulate> {lowering_config = #tile_config}
      -> tensor<35x?xf32>
  return %result : tensor<35x?xf32>
}

// -----

#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1]>

// A pack tiles over its grid: each tile packs the 32x32 block of the source it
// covers, clipped at the ragged edge (rows 35, columns 37).
// CHECK-LABEL: func.func @tile_ragged_pack_grid(
// CHECK:       scf.for %[[R:[a-z0-9_]+]] =
// CHECK:         scf.for %[[C:[a-z0-9_]+]] =
// CHECK-DAG:       %[[R_SIZE:.+]] = affine.min #{{.+}}(%[[R]])
// CHECK-DAG:       %[[C_SIZE:.+]] = affine.min #{{.+}}(%[[C]])
// CHECK:           %[[SOURCE_TILE:.+]] = tensor.extract_slice %{{.+}}[{{.+}}, {{.+}}] [%[[R_SIZE]], %[[C_SIZE]]] [1, 1] : tensor<35x37xf16> to tensor<?x?xf16>
// CHECK:           %[[DEST_TILE:.+]] = tensor.extract_slice %{{.+}}[%[[R]], %[[C]], 0, 0, 0] [1, 1, 16, 32, 2]
// CHECK:           iree_hexagon.hmx.tensor_pack ins(%[[SOURCE_TILE]] : tensor<?x?xf16>) outs(%[[DEST_TILE]] : tensor<1x1x16x32x2xf16>) <grid_order = row_major, dim = 0>
func.func @tile_ragged_pack_grid(
    %source: tensor<35x37xf16>,
    %dest: tensor<2x2x16x32x2xf16>) -> tensor<2x2x16x32x2xf16> {
  %result = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<35x37xf16>)
      outs(%dest : tensor<2x2x16x32x2xf16>)
      <grid_order = row_major, dim = 0> {lowering_config = #tile_config}
      -> tensor<2x2x16x32x2xf16>
  return %result : tensor<2x2x16x32x2xf16>
}

// -----

#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [1, 0]>

// An N-major grid of a transposed B (N x K = 64 x 96): grid dim 0 counts N
// tiles, which index the source rows, so one grid row of tiles reads 32 source
// rows and all of K.
// CHECK-LABEL: func.func @tile_column_major_pack_grid(
// CHECK:       scf.for %[[NT:[a-z0-9_]+]] =
// CHECK:         %[[ROW:.+]] = affine.apply #{{.+}}(%[[NT]])
// CHECK:         %[[SOURCE_TILE:.+]] = tensor.extract_slice %{{.+}}[%[[ROW]], 0] [32, 96] [1, 1] : tensor<64x96xf16> to tensor<32x96xf16>
// CHECK:         %[[DEST_TILE:.+]] = tensor.extract_slice %{{.+}}[%[[NT]], 0, 0, 0, 0] [1, 3, 16, 32, 2]
// CHECK:         iree_hexagon.hmx.tensor_pack ins(%[[SOURCE_TILE]] : tensor<32x96xf16>) outs(%[[DEST_TILE]] : tensor<1x3x16x32x2xf16>) <grid_order = column_major, dim = 1>
func.func @tile_column_major_pack_grid(
    %source: tensor<64x96xf16>,
    %dest: tensor<2x3x16x32x2xf16>) -> tensor<2x3x16x32x2xf16> {
  %result = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<64x96xf16>)
      outs(%dest : tensor<2x3x16x32x2xf16>)
      <grid_order = column_major, dim = 1> {lowering_config = #tile_config}
      -> tensor<2x3x16x32x2xf16>
  return %result : tensor<2x3x16x32x2xf16>
}

// -----

#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [2, 1]>

// The matmul's domain is [M_tiles, N_tiles]; K is not a loop of the op. A
// tile of 2 M tiles x 1 N tile reads all 4 K tiles of A and of B.
// CHECK-LABEL: func.func @tile_matmul_block(
// CHECK:       scf.for
// CHECK:         scf.for
// CHECK:           %[[LHS_TILE:.+]] = tensor.extract_slice %{{.+}}[{{.+}}, 0, 0, 0, 0] [2, 4, 16, 32, 2] [1, 1, 1, 1, 1]
// CHECK:           %[[RHS_TILE:.+]] = tensor.extract_slice %{{.+}}[0, {{.+}}, 0, 0, 0] [4, 1, 16, 32, 2] [1, 1, 1, 1, 1]
// CHECK:           %[[ACC_TILE:.+]] = tensor.extract_slice %{{.+}}[{{.+}}, {{.+}}, 0, 0, 0] [2, 1, 16, 32, 2] [1, 1, 1, 1, 1]
// CHECK:           iree_hexagon.hmx.tensor_matmul ins(%[[LHS_TILE]], %[[RHS_TILE]] : tensor<2x4x16x32x2xf16>, tensor<4x1x16x32x2xf16>) outs(%[[ACC_TILE]] : tensor<2x1x16x32x2xf16>)
func.func @tile_matmul_block(
    %lhs: tensor<4x4x16x32x2xf16>,
    %rhs: tensor<4x3x16x32x2xf16>,
    %acc: tensor<4x3x16x32x2xf16>) -> tensor<4x3x16x32x2xf16> {
  %result = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<4x4x16x32x2xf16>, tensor<4x3x16x32x2xf16>)
      outs(%acc : tensor<4x3x16x32x2xf16>) <rhs_grid_order = row_major>
      {lowering_config = #tile_config}
      -> tensor<4x3x16x32x2xf16>
  return %result : tensor<4x3x16x32x2xf16>
}

// -----

#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1, 1]>

// A batched unpack tiles over (batch, M tiles, N tiles) and keeps its mode.
// CHECK-LABEL: func.func @tile_batched_unpack(
// CHECK:       scf.for %[[B:[a-z0-9_]+]] =
// CHECK:         scf.for
// CHECK:           scf.for
// CHECK:             %[[SOURCE_TILE:.+]] = tensor.extract_slice %{{.+}}[%[[B]], {{.+}}, {{.+}}, 0, 0, 0] [1, 1, 1, 16, 32, 2]
// CHECK:             %[[DEST_TILE:.+]] = tensor.extract_slice %{{.+}}[%[[B]], {{.+}}, {{.+}}] [1, 32, 32] [1, 1, 1]
// CHECK:             iree_hexagon.hmx.tensor_unpack ins(%[[SOURCE_TILE]] : tensor<1x1x1x16x32x2xf16>) outs(%[[DEST_TILE]] : tensor<1x32x32xf16>) <mode = narrow>
func.func @tile_batched_unpack(
    %source: tensor<3x2x2x16x32x2xf16>,
    %dest: tensor<3x64x64xf16>) -> tensor<3x64x64xf16> {
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<3x2x2x16x32x2xf16>)
      outs(%dest : tensor<3x64x64xf16>)
      <mode = narrow> {lowering_config = #tile_config}
      -> tensor<3x64x64xf16>
  return %result : tensor<3x64x64xf16>
}

// -----

#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1]>

// The grid's 4 row tiles are an upper bound on a dynamic number of rows, so a
// tile past the end must not get a negative size. Its size is 0, and its start
// is clamped to the last multiple of 32 within the extent: the slice stays in
// bounds, its start stays a provable multiple of 32 (the kernels need aligned
// rows), and its size stays a min with 32 (the 32-row bound of the op).
// CHECK-DAG:   #[[$REMAINING:.+]] = affine_map<(d0)[s0] -> (d0 * -32 + s0, 0)>
// CHECK-DAG:   #[[$START:.+]] = affine_map<(d0)[s0] -> (d0 * 32, (s0 floordiv 32) * 32)>
// CHECK-DAG:   #[[$SIZE:.+]] = affine_map<(d0) -> (32, d0)>
// CHECK-LABEL: func.func @tile_unpack_grid_larger_than_dynamic_dest(
// CHECK-SAME:    %[[SOURCE:[^:]+]]: tensor<4x1x16x32x2xf16>
// CHECK-SAME:    %[[DEST:[^:]+]]: tensor<?x32xf32>
// CHECK:       scf.for %[[R:[a-z0-9_]+]] =
// CHECK:         %[[EXTENT:.+]] = tensor.dim %[[DEST]]
// CHECK:         %[[REST:.+]] = affine.max #[[$REMAINING]](%[[R]])[%[[EXTENT]]]
// CHECK:         %[[OFFSET:.+]] = affine.min #[[$START]](%[[R]])[%[[EXTENT]]]
// CHECK:         %[[SIZE_V:.+]] = affine.min #[[$SIZE]](%[[REST]])
// CHECK:         %[[DEST_TILE:.+]] = tensor.extract_slice %{{.+}}[%[[OFFSET]], 0] [%[[SIZE_V]], 32] [1, 1]
// CHECK:         iree_hexagon.hmx.tensor_unpack
// CHECK-SAME:      outs(%[[DEST_TILE]] : tensor<?x32xf32>)
func.func @tile_unpack_grid_larger_than_dynamic_dest(
    %source: tensor<4x1x16x32x2xf16>,
    %dest: tensor<?x32xf32>) -> tensor<?x32xf32> {
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<4x1x16x32x2xf16>)
      outs(%dest : tensor<?x32xf32>)
      <mode = accumulate> {lowering_config = #tile_config}
      -> tensor<?x32xf32>
  return %result : tensor<?x32xf32>
}
