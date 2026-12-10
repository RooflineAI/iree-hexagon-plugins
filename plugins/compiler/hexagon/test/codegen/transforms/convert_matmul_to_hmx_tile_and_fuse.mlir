// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-convert-matmul-to-hmx,iree-hexagon-tile-and-fuse-producer-consumer{tiling-level=hmx},canonicalize,cse))' \
// RUN:   %s | FileCheck %s

// The unpack lowering config makes it the two-dimensional tiling root and
// fuses the HMX matmul producer into the generated loop nest.

// CHECK-LABEL: func.func @tile_and_fuse_converted_matmul(
// CHECK:       iree_hexagon.hmx.tensor_pack
// CHECK:       iree_hexagon.hmx.tensor_pack
// CHECK:       scf.forall
// CHECK:         iree_hexagon.hmx.tensor_matmul
// CHECK:         iree_hexagon.hmx.tensor_unpack
// CHECK:         tensor.parallel_insert_slice
func.func @tile_and_fuse_converted_matmul(
    %lhs: tensor<64x96xf16>, %rhs: tensor<96x64xf16>)
    -> tensor<64x64xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<64x96xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<96x64xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<64x64xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<64x64xf32>)
      -> tensor<64x64xf32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<64x96xf16>, tensor<96x64xf16>)
      outs(%filled : tensor<64x64xf32>) -> tensor<64x64xf32>
  return %result : tensor<64x64xf32>
}

// The packed grid is loop-carried. Each HMX matmul sees all three K tiles.
// Pack A is fused on request and the sole unpack consumes all four results.
// CHECK-LABEL: func.func @deferred_unpack(
// CHECK:         iree_hexagon.hmx.tensor_pack
// CHECK:         %[[GRID:.+]] = scf.forall
// CHECK:           iree_hexagon.hmx.tensor_pack
// CHECK:           %[[TILE:.+]] = iree_hexagon.hmx.tensor_matmul
// CHECK-SAME:        tensor<1x3x16x32x2xf16>, tensor<3x1x16x32x2xf16>
// CHECK-NOT:       iree_hexagon.hmx.tensor_unpack
// CHECK:           tensor.parallel_insert_slice %[[TILE]]
// CHECK:         iree_hexagon.hmx.tensor_unpack ins(%[[GRID]] : tensor<2x2x16x32x2xf16>)
func.func @deferred_unpack(
    %lhs: tensor<64x96xf16>, %rhs: tensor<96x64xf16>)
    -> tensor<64x64xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<64x96xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<96x64xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<64x64xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<64x64xf32>)
      -> tensor<64x64xf32>
  %result = linalg.matmul {lowering_config = #iree_hexagon.lowering_config<pack_at_hmx = [0], unpack_after_hmx>}
      ins(%lhs_vtcm, %rhs_vtcm : tensor<64x96xf16>, tensor<96x64xf16>)
      outs(%filled : tensor<64x64xf32>) -> tensor<64x64xf32>
  return %result : tensor<64x64xf32>
}
