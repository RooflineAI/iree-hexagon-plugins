// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-tile{tiling-level=vector_common_parallel}))' \
// RUN:   --split-input-file %s | FileCheck %s

#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1]>

// Every tile of the weight grid's slice includes the last row of tiles, which
// holds the read-out configuration of its columns.

// CHECK-LABEL: func.func @tile_s8_matmul_grid(
// CHECK:     tensor.extract_slice %{{.+}}[{{.+}}, 0, 0, 0, 0] [1, 4, 16, 32, 4] [1, 1, 1, 1, 1]
// CHECK:     tensor.extract_slice %{{.+}}[0, {{.+}}, 0, 0, 0] [5, 1, 8, 32, 4] [1, 1, 1, 1, 1]
// CHECK:     iree_hexagon.hmx.tensor_matmul {{.*}} -> tensor<1x1x16x32x4xi32>
func.func @tile_s8_matmul_grid(
    %lhs: tensor<2x4x16x32x4xi8>, %rhs: tensor<5x3x8x32x4xi8>,
    %acc: tensor<2x3x16x32x4xi32>) -> tensor<2x3x16x32x4xi32> {
  %result = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<2x4x16x32x4xi8>, tensor<5x3x8x32x4xi8>)
      outs(%acc : tensor<2x3x16x32x4xi32>) {lowering_config = #tile_config}
      -> tensor<2x3x16x32x4xi32>
  return %result : tensor<2x3x16x32x4xi32>
}

// -----

#tile_config = #iree_hexagon.lowering_config<vector_common_parallel = [1, 1]>

// A read-out tile has 64 rows and 32 columns, clipped at the boundary.

// CHECK-DAG: #[[$ROWS:.+]] = affine_map<(d0) -> (d0 * -64 + 65, 64)>
// CHECK-DAG: #[[$COLS:.+]] = affine_map<(d0) -> (d0 * -32 + 37, 32)>
// CHECK-LABEL: func.func @tile_s8_unpack_grid(
// CHECK-DAG:       affine.min #[[$ROWS]]
// CHECK-DAG:       affine.min #[[$COLS]]
// CHECK:           iree_hexagon.hmx.tensor_unpack ins(%{{.+}} : tensor<16x32x4xi32>) outs(%{{.+}} : tensor<?x?xi32>)
func.func @tile_s8_unpack_grid(
    %source: tensor<2x2x16x32x4xi32>, %dest: tensor<65x37xi32>)
    -> tensor<65x37xi32> {
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<2x2x16x32x4xi32>) outs(%dest : tensor<65x37xi32>)
      <mode = overwrite> {lowering_config = #tile_config} -> tensor<65x37xi32>
  return %result : tensor<65x37xi32>
}
