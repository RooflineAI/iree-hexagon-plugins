// RUN: iree-opt --iree-global-opt-early-data-tiling %s | FileCheck %s

// B of a matmul of 128 rows of f16 is packed into HMX's grid of 32x32 tiles,
// each [16, 32, 2] with pairs of K interleaved, a column of tiles at a time,
// and the matmul reads it through the grid's map. A and the result keep their
// layout.
// CHECK-DAG: #[[$A:.+]] = affine_map<(d0, d1, d2) -> (d0, d2)>
// CHECK-DAG: #[[$GRID:.+]] = affine_map<(d0, d1, d2) -> (d1 floordiv 32, d2 floordiv 32, (d2 mod 32) floordiv 2, d1 mod 32, d2 mod 2)>
// CHECK-DAG: #[[$C:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK: module attributes {iree.encoding.materialized_layout_target =
// CHECK-LABEL: util.func public @linear
// CHECK-SAME: %[[LHS:.+]]: tensor<128x576xf16>
// CHECK: %[[W:.+]] = util.global.load @w1
// CHECK: %[[PACK:.+]] = linalg.pack %[[W]] outer_dims_perm = [0, 1] inner_dims_pos = [1, 0] inner_tiles = [32, 32]
// CHECK-SAME: tensor<1536x576xf16> -> tensor<48x18x32x32xf16>
// CHECK: %[[EXPANDED:.+]] = tensor.expand_shape %[[PACK]] {{\[}}[0], [1], [2, 3], [4]]
// CHECK: %[[B:.+]] = linalg.transpose ins(%[[EXPANDED]] : tensor<48x18x16x2x32xf16>) outs(%{{.+}} : tensor<48x18x16x32x2xf16>) permutation = [0, 1, 2, 4, 3]
// CHECK: linalg.generic {indexing_maps = [#[[$A]], #[[$GRID]], #[[$C]]], iterator_types = ["parallel", "parallel", "reduction"]}
// CHECK-SAME: ins(%[[LHS]], %[[B]] : tensor<128x576xf16>, tensor<48x18x16x32x2xf16>) outs(%{{.+}} : tensor<128x1536xf32>)
// CHECK: arith.mulf
// CHECK: arith.addf

// Two rows are enough, and a B stored [K, N] is packed transposing its outer
// dimensions.
// CHECK-LABEL: util.func public @two_rows
// CHECK: linalg.pack %{{.+}} outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [32, 32]
// CHECK-SAME: tensor<576x1536xf16> -> tensor<48x18x32x32xf16>
// CHECK: linalg.generic
// CHECK-SAME: outs(%{{.+}} : tensor<2x1536xf16>)

// So is a runtime number of rows.
// CHECK-LABEL: util.func public @dynamic_rows
// CHECK: linalg.pack %{{.+}} outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [32, 32]
// CHECK-SAME: tensor<576x1536xf16> -> tensor<48x18x32x32xf16>
// CHECK: linalg.generic
// CHECK-SAME: outs(%{{.+}} : tensor<?x1536xf32>)

// One row is left to HVX, the HMX schedules take no batch matmul, and a B
// that isn't constant is packed by the dispatch that reads it.
// CHECK-LABEL: util.func public @one_row
// CHECK-NOT: linalg.pack
// CHECK: linalg.matmul ins(%{{.+}}, %{{.+}} : tensor<1x576xf16>, tensor<576x1536xf16>)
// CHECK-LABEL: util.func public @batch
// CHECK-NOT: linalg.pack
// CHECK: linalg.batch_matmul ins(%{{.+}}, %{{.+}} : tensor<4x128x64xf16>, tensor<4x64x128xf16>)
// CHECK-LABEL: util.func public @input_rhs
// CHECK-NOT: linalg.pack
// CHECK: linalg.matmul ins(%{{.+}}, %{{.+}} : tensor<128x576xf16>, tensor<576x1536xf16>)

// Nor do they take a transposed A, a ragged N or a K in part of a 16-byte row.
// CHECK-LABEL: util.func public @transposed_a
// CHECK-NOT: linalg.pack
// CHECK: linalg.matmul
// CHECK-LABEL: util.func public @ragged_n
// CHECK-NOT: linalg.pack
// CHECK: linalg.matmul
// CHECK-LABEL: util.func public @part_row_k
// CHECK-NOT: linalg.pack
// CHECK: linalg.matmul

// A K in whole 16-byte rows but not whole tiles is packed with its last tile
// padded with zeros, as the schedules pad A's.
// CHECK-LABEL: util.func public @ragged_k
// CHECK: linalg.pack %{{.+}} padding_value(%{{.+}} : f16) outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [32, 32]
// CHECK-SAME: tensor<584x64xf16> -> tensor<2x19x32x32xf16>
// CHECK: linalg.generic
// CHECK-SAME: ins(%{{.+}}, %{{.+}} : tensor<128x584xf16>, tensor<2x19x16x32x2xf16>)

// A deep B is packed all the same: the schedules take K in blocks.
// CHECK-LABEL: util.func public @deep
// CHECK: linalg.pack %{{.+}} outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [32, 32]
// CHECK-SAME: tensor<12288x64xf16> -> tensor<2x384x32x32xf16>
// CHECK: linalg.generic
// CHECK-SAME: outs(%{{.+}} : tensor<128x64xf32>)

// An op that isn't encoded keeps its form, which early codegen selects on:
// its two K dimensions aren't collapsed.
// CHECK-LABEL: util.func public @two_k
// CHECK-NOT: tensor.collapse_shape
// CHECK: iterator_types = ["parallel", "parallel", "reduction", "reduction"]

module attributes {stream.affinity.default = #hal.device.affinity<@device>} {
  util.global private @device = #hal.device.target<"hexagon", [#hal.executable.target<"hexagon", "embedded-elf-hexagon", {target_triple = "hexagon-unknown-unknown-elf", iree.encoding.resolver = #iree_hexagon.encoding_resolver<>}>]> : !hal.device

  util.global private @w1 = #util.byte_pattern<1> : tensor<1536x576xf16>
  util.global private @w2 = #util.byte_pattern<2> : tensor<576x1536xf16>
  util.global private @w3 = #util.byte_pattern<3> : tensor<4x64x128xf16>
  util.global private @w4 = #util.byte_pattern<4> : tensor<1024x3x512xf32>
  util.global private @w5 = #util.byte_pattern<5> : tensor<576x1000xf16>
  util.global private @w6 = #util.byte_pattern<6> : tensor<12288x64xf16>
  util.global private @w7 = #util.byte_pattern<7> : tensor<584x64xf16>
  util.global private @w8 = #util.byte_pattern<8> : tensor<580x64xf16>

  util.func public @linear(%a: tensor<128x576xf16>) -> tensor<128x1536xf32> {
    %w = util.global.load @w1 : tensor<1536x576xf16>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<128x1536xf32>
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<128x1536xf32>) -> tensor<128x1536xf32>
    %mm = linalg.matmul indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (n, k)>, affine_map<(m, n, k) -> (m, n)>]
      ins(%a, %w : tensor<128x576xf16>, tensor<1536x576xf16>) outs(%fill : tensor<128x1536xf32>) -> tensor<128x1536xf32>
    util.return %mm : tensor<128x1536xf32>
  }

  util.func public @two_rows(%a: tensor<2x576xf16>) -> tensor<2x1536xf16> {
    %w = util.global.load @w2 : tensor<576x1536xf16>
    %zero = arith.constant 0.0 : f16
    %empty = tensor.empty() : tensor<2x1536xf16>
    %fill = linalg.fill ins(%zero : f16) outs(%empty : tensor<2x1536xf16>) -> tensor<2x1536xf16>
    %mm = linalg.matmul ins(%a, %w : tensor<2x576xf16>, tensor<576x1536xf16>) outs(%fill : tensor<2x1536xf16>) -> tensor<2x1536xf16>
    util.return %mm : tensor<2x1536xf16>
  }

  util.func public @dynamic_rows(%a: tensor<?x576xf16>) -> tensor<?x1536xf32> {
    %w = util.global.load @w2 : tensor<576x1536xf16>
    %zero = arith.constant 0.0 : f32
    %c0 = arith.constant 0 : index
    %rows = tensor.dim %a, %c0 : tensor<?x576xf16>
    %empty = tensor.empty(%rows) : tensor<?x1536xf32>
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<?x1536xf32>) -> tensor<?x1536xf32>
    %mm = linalg.matmul ins(%a, %w : tensor<?x576xf16>, tensor<576x1536xf16>) outs(%fill : tensor<?x1536xf32>) -> tensor<?x1536xf32>
    util.return %mm : tensor<?x1536xf32>
  }

  util.func public @one_row(%a: tensor<1x576xf16>) -> tensor<1x1536xf16> {
    %w = util.global.load @w2 : tensor<576x1536xf16>
    %zero = arith.constant 0.0 : f16
    %empty = tensor.empty() : tensor<1x1536xf16>
    %fill = linalg.fill ins(%zero : f16) outs(%empty : tensor<1x1536xf16>) -> tensor<1x1536xf16>
    %mm = linalg.matmul ins(%a, %w : tensor<1x576xf16>, tensor<576x1536xf16>) outs(%fill : tensor<1x1536xf16>) -> tensor<1x1536xf16>
    util.return %mm : tensor<1x1536xf16>
  }

  util.func public @batch(%a: tensor<4x128x64xf16>) -> tensor<4x128x128xf32> {
    %b = util.global.load @w3 : tensor<4x64x128xf16>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<4x128x128xf32>
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x128x128xf32>) -> tensor<4x128x128xf32>
    %mm = linalg.batch_matmul ins(%a, %b : tensor<4x128x64xf16>, tensor<4x64x128xf16>) outs(%fill : tensor<4x128x128xf32>) -> tensor<4x128x128xf32>
    util.return %mm : tensor<4x128x128xf32>
  }

  util.func public @input_rhs(%a: tensor<128x576xf16>, %b: tensor<576x1536xf16>) -> tensor<128x1536xf32> {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<128x1536xf32>
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<128x1536xf32>) -> tensor<128x1536xf32>
    %mm = linalg.matmul ins(%a, %b : tensor<128x576xf16>, tensor<576x1536xf16>) outs(%fill : tensor<128x1536xf32>) -> tensor<128x1536xf32>
    util.return %mm : tensor<128x1536xf32>
  }

  util.func public @transposed_a(%a: tensor<576x128xf16>) -> tensor<128x1536xf32> {
    %w = util.global.load @w2 : tensor<576x1536xf16>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<128x1536xf32>
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<128x1536xf32>) -> tensor<128x1536xf32>
    %mm = linalg.matmul indexing_maps = [affine_map<(m, n, k) -> (k, m)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>]
      ins(%a, %w : tensor<576x128xf16>, tensor<576x1536xf16>) outs(%fill : tensor<128x1536xf32>) -> tensor<128x1536xf32>
    util.return %mm : tensor<128x1536xf32>
  }

  util.func public @ragged_n(%a: tensor<128x576xf16>) -> tensor<128x1000xf32> {
    %w = util.global.load @w5 : tensor<576x1000xf16>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<128x1000xf32>
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<128x1000xf32>) -> tensor<128x1000xf32>
    %mm = linalg.matmul ins(%a, %w : tensor<128x576xf16>, tensor<576x1000xf16>) outs(%fill : tensor<128x1000xf32>) -> tensor<128x1000xf32>
    util.return %mm : tensor<128x1000xf32>
  }

  util.func public @part_row_k(%a: tensor<128x580xf16>) -> tensor<128x64xf32> {
    %w = util.global.load @w8 : tensor<580x64xf16>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<128x64xf32>
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<128x64xf32>) -> tensor<128x64xf32>
    %mm = linalg.matmul ins(%a, %w : tensor<128x580xf16>, tensor<580x64xf16>) outs(%fill : tensor<128x64xf32>) -> tensor<128x64xf32>
    util.return %mm : tensor<128x64xf32>
  }

  util.func public @ragged_k(%a: tensor<128x584xf16>) -> tensor<128x64xf32> {
    %w = util.global.load @w7 : tensor<584x64xf16>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<128x64xf32>
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<128x64xf32>) -> tensor<128x64xf32>
    %mm = linalg.matmul ins(%a, %w : tensor<128x584xf16>, tensor<584x64xf16>) outs(%fill : tensor<128x64xf32>) -> tensor<128x64xf32>
    util.return %mm : tensor<128x64xf32>
  }

  util.func public @deep(%a: tensor<128x12288xf16>) -> tensor<128x64xf32> {
    %w = util.global.load @w6 : tensor<12288x64xf16>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<128x64xf32>
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<128x64xf32>) -> tensor<128x64xf32>
    %mm = linalg.matmul ins(%a, %w : tensor<128x12288xf16>, tensor<12288x64xf16>) outs(%fill : tensor<128x64xf32>) -> tensor<128x64xf32>
    util.return %mm : tensor<128x64xf32>
  }

  util.func public @two_k(%a: tensor<64x3x512xf32>) -> tensor<64x1024xf32> {
    %w = util.global.load @w4 : tensor<1024x3x512xf32>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<64x1024xf32>
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<64x1024xf32>) -> tensor<64x1024xf32>
    %mm = linalg.generic {indexing_maps = [affine_map<(m, n, k1, k2) -> (m, k1, k2)>, affine_map<(m, n, k1, k2) -> (n, k1, k2)>, affine_map<(m, n, k1, k2) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction", "reduction"]}
      ins(%a, %w : tensor<64x3x512xf32>, tensor<1024x3x512xf32>) outs(%fill : tensor<64x1024xf32>) {
    ^bb0(%x: f32, %y: f32, %acc: f32):
      %p = arith.mulf %x, %y : f32
      %s = arith.addf %acc, %p : f32
      linalg.yield %s : f32
    } -> tensor<64x1024xf32>
    util.return %mm : tensor<64x1024xf32>
  }
}
