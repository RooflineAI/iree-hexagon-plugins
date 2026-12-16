// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-expand-hmx-matmul))' \
// RUN:   --split-input-file --verify-diagnostics %s

// A rank-5 output grid is structurally valid HMX buffer IR, but it violates the
// expansion boundary: the selected pipeline must tile/fuse it to one output
// tile first.
func.func @reject_untiled_output_grid(
    %lhs: memref<2x16x16x32x2xf16, 1>,
    %rhs: memref<16x3x16x32x2xf16, 1>,
    %acc: memref<2x3x16x32x2xf16, 1>) {
  // expected-error @+1 {{hmx.matmul expansion expects singleton batch, M and N tile grids}}
  iree_hexagon.hmx.matmul
      ins(%lhs, %rhs : memref<2x16x16x32x2xf16, 1>,
                       memref<16x3x16x32x2xf16, 1>)
      outs(%acc : memref<2x3x16x32x2xf16, 1>)
  return
}

// -----

func.func @reject_mixed_accumulator_levels(
    %config: memref<2048xi8, 1>,
    %tile: memref<1x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{cannot mix HMX accumulator primitives with hmx.matmul before expansion}}
  iree_hexagon.hmx.acc.setup_read %config <bias = 1.0> : memref<2048xi8, 1>
  iree_hexagon.hmx.matmul
      ins(%tile, %tile : memref<1x1x16x32x2xf16, 1>, memref<1x1x16x32x2xf16, 1>)
      outs(%tile : memref<1x1x16x32x2xf16, 1>) <bias = -1.0>
  return
}
