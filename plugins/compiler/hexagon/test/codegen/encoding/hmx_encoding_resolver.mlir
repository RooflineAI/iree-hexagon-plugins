// RUN: iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-codegen-materialize-device-encoding))' \
// RUN:   %s | FileCheck %s

// The Hexagon encoding resolver, which the target configuration carries when
// HMX is enabled, gives B of an unbatched f16 matmul with static N and K that
// are multiples of 32 the N-major HMX tile grid [N/32, K/32, 16, 32, 2]:
// tile (k_t, n_t)[p, c, s] = B[32 k_t + 2p + s, 32 n_t + c].

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
#encoding_rhs = #iree_encoding.encoding<operand_index = 1, op_type = matmul, element_types = [f16, f16, f32], user_indexing_maps = [#map, #map1, #map2], iteration_sizes = [32, 128, 64]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {iree.encoding.resolver = #iree_hexagon.encoding_resolver<>}>
// CHECK-LABEL: func.func @pack_rhs(
// CHECK-SAME:    %[[B:.+]]: tensor<64x128xf16>
// CHECK:         %[[PACK:.+]] = linalg.pack %[[B]] outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [32, 32] into %{{.+}} : tensor<64x128xf16> -> tensor<4x2x32x32xf16>
// CHECK:         %[[EXPAND:.+]] = tensor.expand_shape %[[PACK]] {{\[}}[0], [1], [2, 3], [4]] output_shape [4, 2, 16, 2, 32] : tensor<4x2x32x32xf16> into tensor<4x2x16x2x32xf16>
// CHECK:         %[[GRID:.+]] = linalg.transpose ins(%[[EXPAND]] : tensor<4x2x16x2x32xf16>) outs(%{{.+}} : tensor<4x2x16x32x2xf16>) permutation = [0, 1, 2, 4, 3]
// CHECK:         return %[[GRID]] : tensor<4x2x16x32x2xf16>
func.func @pack_rhs(%b: tensor<64x128xf16>) -> tensor<64x128xf16, #encoding_rhs>
    attributes {hal.executable.target = #target} {
  %0 = iree_encoding.set_encoding %b : tensor<64x128xf16> -> tensor<64x128xf16, #encoding_rhs>
  return %0 : tensor<64x128xf16, #encoding_rhs>
}

// -----

// The contraction reads the grid through loop dimensions, not floordiv/mod:
// N splits into (n_t, c), K into (k_t, p, s); A and C are expanded to match,
// and the result collapses back to C's type.

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
#encoding_lhs = #iree_encoding.encoding<operand_index = 0, op_type = matmul, element_types = [f16, f16, f32], user_indexing_maps = [#map, #map1, #map2], iteration_sizes = [?, 128, 64]>
#encoding_rhs = #iree_encoding.encoding<operand_index = 1, op_type = matmul, element_types = [f16, f16, f32], user_indexing_maps = [#map, #map1, #map2], iteration_sizes = [?, 128, 64]>
#encoding_result = #iree_encoding.encoding<operand_index = 2, op_type = matmul, element_types = [f16, f16, f32], user_indexing_maps = [#map, #map1, #map2], iteration_sizes = [?, 128, 64]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {iree.encoding.resolver = #iree_hexagon.encoding_resolver<>}>
// CHECK-DAG:   #[[$A:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d3, d4, d5)>
// CHECK-DAG:   #[[$B:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d1, d3, d4, d2, d5)>
// CHECK-DAG:   #[[$C:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>
// CHECK-LABEL: func.func @lower_matmul(
// CHECK-SAME:    %[[A:[^:]+]]: tensor<?x64xf16>, %[[B:[^:]+]]: tensor<4x2x16x32x2xf16>, %[[C:[^:]+]]: tensor<?x128xf32>
// CHECK:         %[[A_EXP:.+]] = tensor.expand_shape %[[A]] {{\[}}[0], [1, 2, 3]] output_shape [%{{.+}}, 2, 16, 2] : tensor<?x64xf16> into tensor<?x2x16x2xf16>
// CHECK:         %[[C_EXP:.+]] = tensor.expand_shape %[[C]] {{\[}}[0], [1, 2]] output_shape [%{{.+}}, 4, 32] : tensor<?x128xf32> into tensor<?x4x32xf32>
// CHECK:         %[[PRODUCT:.+]] = linalg.generic {indexing_maps = [#[[$A]], #[[$B]], #[[$C]]], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
// CHECK-SAME:      ins(%[[A_EXP]], %[[B]] : tensor<?x2x16x2xf16>, tensor<4x2x16x32x2xf16>) outs(%[[C_EXP]] : tensor<?x4x32xf32>)
// CHECK:         %[[RESULT:.+]] = tensor.collapse_shape %[[PRODUCT]] {{\[}}[0], [1, 2]] : tensor<?x4x32xf32> into tensor<?x128xf32>
// CHECK:         return %[[RESULT]]
func.func @lower_matmul(
    %a: tensor<?x64xf16, #encoding_lhs>, %b: tensor<64x128xf16, #encoding_rhs>,
    %c: tensor<?x128xf32, #encoding_result>) -> tensor<?x128xf32, #encoding_result>
    attributes {hal.executable.target = #target} {
  %0 = linalg.matmul ins(%a, %b : tensor<?x64xf16, #encoding_lhs>, tensor<64x128xf16, #encoding_rhs>)
      outs(%c : tensor<?x128xf32, #encoding_result>) -> tensor<?x128xf32, #encoding_result>
  return %0 : tensor<?x128xf32, #encoding_result>
}

// -----

// N not a multiple of 32: identity layout.

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
#encoding_rhs = #iree_encoding.encoding<operand_index = 1, op_type = matmul, element_types = [f16, f16, f32], user_indexing_maps = [#map, #map1, #map2], iteration_sizes = [32, 100, 64]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {iree.encoding.resolver = #iree_hexagon.encoding_resolver<>}>
// CHECK-LABEL: func.func @identity_ragged_n(
// CHECK-SAME:    %[[B:.+]]: tensor<64x100xf16>
// CHECK-NOT:     linalg.pack
// CHECK:         return %[[B]] : tensor<64x100xf16>
func.func @identity_ragged_n(%b: tensor<64x100xf16>) -> tensor<64x100xf16, #encoding_rhs>
    attributes {hal.executable.target = #target} {
  %0 = iree_encoding.set_encoding %b : tensor<64x100xf16> -> tensor<64x100xf16, #encoding_rhs>
  return %0 : tensor<64x100xf16, #encoding_rhs>
}

// -----

// A batch matmul's B: identity layout (prepacking batched weights is a
// follow-up).

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#encoding_rhs = #iree_encoding.encoding<operand_index = 1, op_type = matmul, element_types = [f16, f16, f32], user_indexing_maps = [#map, #map1, #map2], iteration_sizes = [4, 32, 128, 64]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {iree.encoding.resolver = #iree_hexagon.encoding_resolver<>}>
// CHECK-LABEL: func.func @identity_batched(
// CHECK-NOT:     linalg.pack
func.func @identity_batched(%b: tensor<4x64x128xf16>) -> tensor<4x64x128xf16, #encoding_rhs>
    attributes {hal.executable.target = #target} {
  %0 = iree_encoding.set_encoding %b : tensor<4x64x128xf16> -> tensor<4x64x128xf16, #encoding_rhs>
  return %0 : tensor<4x64x128xf16, #encoding_rhs>
}

// -----

// A and C keep their layout.

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
#encoding_lhs = #iree_encoding.encoding<operand_index = 0, op_type = matmul, element_types = [f16, f16, f32], user_indexing_maps = [#map, #map1, #map2], iteration_sizes = [32, 128, 64]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {iree.encoding.resolver = #iree_hexagon.encoding_resolver<>}>
// CHECK-LABEL: func.func @identity_lhs(
// CHECK-NOT:     linalg.pack
func.func @identity_lhs(%a: tensor<32x64xf16>) -> tensor<32x64xf16, #encoding_lhs>
    attributes {hal.executable.target = #target} {
  %0 = iree_encoding.set_encoding %a : tensor<32x64xf16> -> tensor<32x64xf16, #encoding_lhs>
  return %0 : tensor<32x64xf16, #encoding_lhs>
}

// -----

// Without the resolver (the plain `hexagon` compile case, where HMX is off),
// every encoding resolves to the identity layout.

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
#encoding_lhs = #iree_encoding.encoding<operand_index = 0, op_type = matmul, element_types = [f16, f16, f32], user_indexing_maps = [#map, #map1, #map2], iteration_sizes = [?, 128, 64]>
#encoding_rhs = #iree_encoding.encoding<operand_index = 1, op_type = matmul, element_types = [f16, f16, f32], user_indexing_maps = [#map, #map1, #map2], iteration_sizes = [?, 128, 64]>
#encoding_result = #iree_encoding.encoding<operand_index = 2, op_type = matmul, element_types = [f16, f16, f32], user_indexing_maps = [#map, #map1, #map2], iteration_sizes = [?, 128, 64]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>
// CHECK-LABEL: func.func @identity_without_resolver(
// CHECK-SAME:    %[[A:[^:]+]]: tensor<?x64xf16>, %[[B:[^:]+]]: tensor<64x128xf16>, %[[C:[^:]+]]: tensor<?x128xf32>
// CHECK:         %[[RESULT:.+]] = linalg.matmul ins(%[[A]], %[[B]] : tensor<?x64xf16>, tensor<64x128xf16>) outs(%[[C]] : tensor<?x128xf32>)
// CHECK:         return %[[RESULT]]
func.func @identity_without_resolver(
    %a: tensor<?x64xf16, #encoding_lhs>, %b: tensor<64x128xf16, #encoding_rhs>,
    %c: tensor<?x128xf32, #encoding_result>) -> tensor<?x128xf32, #encoding_result>
    attributes {hal.executable.target = #target} {
  %0 = linalg.matmul ins(%a, %b : tensor<?x64xf16, #encoding_lhs>, tensor<64x128xf16, #encoding_rhs>)
      outs(%c : tensor<?x128xf32, #encoding_result>) -> tensor<?x128xf32, #encoding_result>
  return %0 : tensor<?x128xf32, #encoding_result>
}
