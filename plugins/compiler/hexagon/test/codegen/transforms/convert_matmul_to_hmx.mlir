// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-convert-matmul-to-hmx))' \
// RUN:   --split-input-file %s | FileCheck %s

// A canonical f16 x f16 -> f32 matmul is converted. Its +0.0 initializer is
// not read: the unpack overwrites the fill's destination, and the fill is gone
// (read-out modes are covered in convert_matmul_to_hmx_readout_modes.mlir).

// CHECK-LABEL: func.func @convert_f32_output(
// CHECK:       %[[LHS:.+]] = iree_hexagon.stage_to_vtcm
// CHECK:       %[[RHS:.+]] = iree_hexagon.stage_to_vtcm
// CHECK:       %[[INIT:.+]] = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
// CHECK-NOT:   linalg.fill
// CHECK:       %[[PACKED_LHS:.+]] = iree_hexagon.hmx.tensor_pack ins(%[[LHS]] : tensor<32x512xf16>) outs(%{{.+}} : tensor<1x16x16x32x2xf16>)
// CHECK:       %[[PACKED_RHS:.+]] = iree_hexagon.hmx.tensor_pack ins(%[[RHS]] : tensor<512x32xf16>) outs(%{{.+}} : tensor<16x1x16x32x2xf16>)
// CHECK:       %[[PRODUCT:.+]] = iree_hexagon.hmx.tensor_matmul ins(%[[PACKED_LHS]], %[[PACKED_RHS]]
// CHECK:       %[[RESULT:.+]] = iree_hexagon.hmx.tensor_unpack ins(%[[PRODUCT]] : tensor<1x1x16x32x2xf16>) outs(%[[INIT]] : tensor<32x32xf32>) <mode = overwrite> {lowering_config = #{{.+}}}
// CHECK-NOT:   linalg.matmul
// CHECK:       return %[[RESULT]]
func.func @convert_f32_output(
    %lhs: tensor<32x512xf16>, %rhs: tensor<512x32xf16>)
    -> tensor<32x32xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x512xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<512x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x512xf16>, tensor<512x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}

// -----

// f16 is the other supported output type. Keep a nonzero initializer to verify
// that destination-passing accumulation is preserved by the conversion.

// CHECK-LABEL: func.func @convert_f16_output(
// CHECK:       %[[INIT:.+]] = linalg.fill {{.*}} : tensor<32x32xf16>
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[INIT]] : tensor<32x32xf16>)
// CHECK-NOT:   linalg.matmul
// CHECK:       return
func.func @convert_f16_output(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>)
    -> tensor<32x32xf16> {
  %c5 = arith.constant 5.0 : f16
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %filled = linalg.fill ins(%c5 : f16) outs(%init : tensor<32x32xf16>)
      -> tensor<32x32xf16>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf16>) -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// A batch matmul keeps its batch: every HMX op takes it as its leading
// dimension. A user-defined transpose-b map gives the RHS pack `dim = 1`,
// counted after the batch.

// CHECK-LABEL: func.func @convert_unit_batch_transpose_b(
// CHECK-SAME:    %[[LHS:[^:]+]]: tensor<1x32x64xf16>, %[[RHS:[^:]+]]: tensor<1x32x64xf16>
// CHECK:       %[[LHS_VTCM:.+]] = iree_hexagon.stage_to_vtcm %[[LHS]]
// CHECK:       %[[RHS_VTCM:.+]] = iree_hexagon.stage_to_vtcm %[[RHS]]
// CHECK:       iree_hexagon.hmx.tensor_pack ins(%[[LHS_VTCM]] : tensor<1x32x64xf16>) {{.*}} <grid_order = row_major, dim = 0> -> tensor<1x1x2x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_pack ins(%[[RHS_VTCM]] : tensor<1x32x64xf16>) {{.*}} <grid_order = row_major, dim = 1> -> tensor<1x2x1x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_matmul {{.*}} -> tensor<1x1x1x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%{{.+}} : tensor<1x32x32xf32>)
// CHECK-NOT:   linalg.batch_matmul
// CHECK-NOT:   linalg.matmul
func.func @convert_unit_batch_transpose_b(
    %lhs: tensor<1x32x64xf16>, %rhs: tensor<1x32x64xf16>)
    -> tensor<1x32x32xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<1x32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<1x32x64xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<1x32x32xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<1x32x32xf32>)
      -> tensor<1x32x32xf32>
  %result = linalg.batch_matmul
      indexing_maps = [affine_map<(b, m, n, k) -> (b, m, k)>,
                       affine_map<(b, m, n, k) -> (b, n, k)>,
                       affine_map<(b, m, n, k) -> (b, m, n)>]
      ins(%lhs_vtcm, %rhs_vtcm : tensor<1x32x64xf16>, tensor<1x32x64xf16>)
      outs(%filled : tensor<1x32x32xf32>) -> tensor<1x32x32xf32>
  return %result : tensor<1x32x32xf32>
}

// -----

// Transpose-a and transpose-b may be combined. Each pack's dim attribute must
// describe where its interleaved logical row dimension appears in the source.

// CHECK-LABEL: func.func @convert_both_inputs_transposed(
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} <grid_order = row_major, dim = 1>
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} <grid_order = row_major, dim = 1>
// CHECK:       iree_hexagon.hmx.tensor_matmul {{.*}} tensor<2x3x16x32x2xf16>, tensor<3x4x16x32x2xf16>
// CHECK-NOT:   linalg.matmul
// CHECK:       return
func.func @convert_both_inputs_transposed(
    %lhs: tensor<96x64xf16>, %rhs: tensor<128x96xf16>)
    -> tensor<64x128xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<96x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<128x96xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<64x128xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<64x128xf32>)
      -> tensor<64x128xf32>
  %result = linalg.matmul
      indexing_maps = [affine_map<(m, n, k) -> (k, m)>,
                       affine_map<(m, n, k) -> (n, k)>,
                       affine_map<(m, n, k) -> (m, n)>]
      ins(%lhs_vtcm, %rhs_vtcm : tensor<96x64xf16>, tensor<128x96xf16>)
      outs(%filled : tensor<64x128xf32>) -> tensor<64x128xf32>
  return %result : tensor<64x128xf32>
}

// -----

// Ragged static dimensions round up independently to complete physical tiles.

// CHECK-LABEL: func.func @convert_ragged(
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} tensor<49x9x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} tensor<9x49x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_matmul {{.*}} tensor<49x49x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} tensor<1537x1539xf32>
func.func @convert_ragged(
    %lhs: tensor<1537x257xf16>, %rhs: tensor<257x1539xf16>)
    -> tensor<1537x1539xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<1537x257xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<257x1539xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<1537x1539xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<1537x1539xf32>)
      -> tensor<1537x1539xf32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<1537x257xf16>, tensor<257x1539xf16>)
      outs(%filled : tensor<1537x1539xf32>) -> tensor<1537x1539xf32>
  return %result : tensor<1537x1539xf32>
}

// -----

// A dynamic boundary tile is accepted when value-bounds analysis can prove its
// maximum extent. This mirrors the affine.min shape produced by VTCM tiling.

// CHECK-LABEL: func.func @convert_bounded_dynamic_boundary(
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} tensor<49x9x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} tensor<9x6x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_matmul {{.*}} tensor<49x6x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} tensor<1537x?xf32>
func.func @convert_bounded_dynamic_boundary(
    %lhs: tensor<1537x257xf16>, %rhs: tensor<257x1539xf16>, %offset: index)
    -> tensor<1537x?xf32> {
  %c0 = arith.constant 0.0 : f32
  %n = affine.min affine_map<(d0) -> (-d0 + 1539, 192)>(%offset)
  %rhs_slice = tensor.extract_slice %rhs[0, %offset] [257, %n] [1, 1]
      : tensor<257x1539xf16> to tensor<257x?xf16>
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<1537x257xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs_slice : tensor<257x?xf16>
  %init = iree_hexagon.vtcm_empty(%n) : tensor<1537x?xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<1537x?xf32>)
      -> tensor<1537x?xf32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<1537x257xf16>, tensor<257x?xf16>)
      outs(%filled : tensor<1537x?xf32>) -> tensor<1537x?xf32>
  return %result : tensor<1537x?xf32>
}

// -----

// The bound of a staged boundary tile is also found below the staging op:
// here the batch slice takes its sizes from `tensor.dim` of the staged value,
// as after VTCM tiling and batch tiling.

// CHECK-LABEL: func.func @convert_bounded_through_staged_dim(
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} tensor<8x2x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} tensor<2x8x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_matmul {{.*}} tensor<8x8x16x32x2xf16>
func.func @convert_bounded_through_staged_dim(
    %lhs: tensor<3x480x64xf16>, %rhs: tensor<3x64x480xf16>, %offset: index,
    %batch: index) -> tensor<?x?xf32> {
  %c0 = arith.constant 0.0 : f32
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  // The bound originates here: %m <= 256.
  %m = affine.min affine_map<(d0) -> (-d0 + 480, 256)>(%offset)
  %lhs_tile = tensor.extract_slice %lhs[0, %offset, 0] [3, %m, 64] [1, 1, 1]
      : tensor<3x480x64xf16> to tensor<3x?x64xf16>
  %rhs_tile = tensor.extract_slice %rhs[0, 0, %offset] [3, 64, %m] [1, 1, 1]
      : tensor<3x64x480xf16> to tensor<3x64x?xf16>
  // Staging keeps each dim equal to the source's, so dims of %*_vtcm <= 256.
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs_tile : tensor<3x?x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs_tile : tensor<3x64x?xf16>
  // Read back below the staging op: %lhs_rows, %rhs_columns <= 256.
  %lhs_rows = tensor.dim %lhs_vtcm, %c1 : tensor<3x?x64xf16>
  %rhs_columns = tensor.dim %rhs_vtcm, %c2 : tensor<3x64x?xf16>
  %lhs_batch = tensor.extract_slice %lhs_vtcm[%batch, 0, 0] [1, %lhs_rows, 64]
      [1, 1, 1] : tensor<3x?x64xf16> to tensor<?x64xf16>
  %rhs_batch = tensor.extract_slice %rhs_vtcm[%batch, 0, 0]
      [1, 64, %rhs_columns] [1, 1, 1] : tensor<3x64x?xf16> to tensor<64x?xf16>
  // vtcm_empty's dims are its operands, so the output is bounded too.
  %init = iree_hexagon.vtcm_empty(%lhs_rows, %rhs_columns) : tensor<?x?xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<?x?xf32>)
      -> tensor<?x?xf32>
  %result = linalg.matmul
      ins(%lhs_batch, %rhs_batch : tensor<?x64xf16>, tensor<64x?xf16>)
      outs(%filled : tensor<?x?xf32>) -> tensor<?x?xf32>
  return %result : tensor<?x?xf32>
}

// -----

// This is the minimized tensor-level carrier chain observed in
// batched_4x1024x128x1024: a VTCM destination is filled, carried through an
// scf.for iter_arg, rank-reduced with extract_slice, and updated through the
// yielded DPS recurrence.

// CHECK-LABEL: func.func @convert_scf_for_carried_batch(
// CHECK:       scf.for
// CHECK:         tensor.extract_slice
// CHECK:         iree_hexagon.hmx.tensor_pack
// CHECK:         iree_hexagon.hmx.tensor_pack
// CHECK:         iree_hexagon.hmx.tensor_matmul
// CHECK:         iree_hexagon.hmx.tensor_unpack
// CHECK-NOT:     linalg.matmul
func.func @convert_scf_for_carried_batch(
    %lhs: tensor<4x32x64xf16>, %rhs: tensor<4x64x32xf16>)
    -> tensor<4x32x32xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<4x32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<4x64x32xf16>
  %empty = iree_hexagon.vtcm_empty() : tensor<4x32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x32x32xf32>)
      -> tensor<4x32x32xf32>
  %result = scf.for %b = %c0 to %c4 step %c1
      iter_args(%iter = %filled) -> tensor<4x32x32xf32> {
    %lhs_tile = tensor.extract_slice %lhs_vtcm[%b, 0, 0] [1, 32, 64]
        [1, 1, 1] : tensor<4x32x64xf16> to tensor<32x64xf16>
    %rhs_tile = tensor.extract_slice %rhs_vtcm[%b, 0, 0] [1, 64, 32]
        [1, 1, 1] : tensor<4x64x32xf16> to tensor<64x32xf16>
    %out_tile = tensor.extract_slice %iter[%b, 0, 0] [1, 32, 32]
        [1, 1, 1] : tensor<4x32x32xf32> to tensor<32x32xf32>
    %product = linalg.matmul
        ins(%lhs_tile, %rhs_tile : tensor<32x64xf16>, tensor<64x32xf16>)
        outs(%out_tile : tensor<32x32xf32>) -> tensor<32x32xf32>
    %updated = tensor.insert_slice %product into %iter[%b, 0, 0]
        [1, 32, 32] [1, 1, 1]
        : tensor<32x32xf32> into tensor<4x32x32xf32>
    scf.yield %updated : tensor<4x32x32xf32>
  }
  return %result : tensor<4x32x32xf32>
}

// -----

// CHECK-LABEL: func.func @convert_scf_forall_shared_output(
// CHECK:       scf.forall
// CHECK:         iree_hexagon.hmx.tensor_matmul
// CHECK:         iree_hexagon.hmx.tensor_unpack
// CHECK-NOT:     linalg.matmul
func.func @convert_scf_forall_shared_output(
    %lhs: tensor<4x32x64xf16>, %rhs: tensor<4x64x32xf16>)
    -> tensor<4x32x32xf32> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<4x32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<4x64x32xf16>
  %empty = iree_hexagon.vtcm_empty() : tensor<4x32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x32x32xf32>)
      -> tensor<4x32x32xf32>
  %result = scf.forall (%b) in (4) shared_outs(%out = %filled)
      -> tensor<4x32x32xf32> {
    %lhs_tile = tensor.extract_slice %lhs_vtcm[%b, 0, 0] [1, 32, 64]
        [1, 1, 1] : tensor<4x32x64xf16> to tensor<32x64xf16>
    %rhs_tile = tensor.extract_slice %rhs_vtcm[%b, 0, 0] [1, 64, 32]
        [1, 1, 1] : tensor<4x64x32xf16> to tensor<64x32xf16>
    %out_tile = tensor.extract_slice %out[%b, 0, 0] [1, 32, 32]
        [1, 1, 1] : tensor<4x32x32xf32> to tensor<32x32xf32>
    %product = linalg.matmul
        ins(%lhs_tile, %rhs_tile : tensor<32x64xf16>, tensor<64x32xf16>)
        outs(%out_tile : tensor<32x32xf32>) -> tensor<32x32xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %product into %out[%b, 0, 0]
          [1, 32, 32] [1, 1, 1]
          : tensor<32x32xf32> into tensor<4x32x32xf32>
    }
  }
  return %result : tensor<4x32x32xf32>
}

// -----

// linalg.generic contraction support is deferred. Matching only
// maps and iterators would not establish that an arbitrary region is a matmul.

// CHECK-LABEL: func.func @do_not_convert_generic_contraction(
// CHECK:       linalg.generic
// CHECK-NOT:   iree_hexagon.hmx
// CHECK:       return
func.func @do_not_convert_generic_contraction(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>)
    -> tensor<32x32xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %result = linalg.generic
      {indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                        affine_map<(m, n, k) -> (k, n)>,
                        affine_map<(m, n, k) -> (m, n)>],
       iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) {
    ^bb0(%a: f16, %b: f16, %c: f32):
      %a32 = arith.extf %a : f16 to f32
      %b32 = arith.extf %b : f16 to f32
      %product = arith.mulf %a32, %b32 : f32
      %sum = arith.addf %c, %product : f32
      linalg.yield %sum : f32
  } -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}

// -----

// Unsupported input and output element types remain ordinary matmuls.

// CHECK-LABEL: func.func @do_not_convert_f32_inputs(
// CHECK:       linalg.matmul
// CHECK-NOT:   iree_hexagon.hmx
// CHECK:       return
func.func @do_not_convert_f32_inputs(
    %lhs: tensor<32x64xf32>, %rhs: tensor<64x32xf32>)
    -> tensor<32x32xf32> {
  %init = tensor.empty() : tensor<32x32xf32>
  %result = linalg.matmul
      ins(%lhs, %rhs : tensor<32x64xf32>, tensor<64x32xf32>)
      outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}

// -----

// CHECK-LABEL: func.func @do_not_convert_f64_output(
// CHECK:       linalg.matmul
// CHECK-NOT:   iree_hexagon.hmx
// CHECK:       return
func.func @do_not_convert_f64_output(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>)
    -> tensor<32x32xf64> {
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf64>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%init : tensor<32x32xf64>) -> tensor<32x32xf64>
  return %result : tensor<32x32xf64>
}

// -----

// A unit M dimension of a batch matmul survives conversion: it is padded to
// one tile like in a plain matmul (gemma-4-E2B-it-assistant,
// main$async_dispatch_136).

// CHECK-LABEL: func.func @convert_unit_batch_unit_m(
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} -> tensor<1x1x2x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} -> tensor<1x2x3x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_matmul
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} tensor<1x1x96xf32>
// CHECK-NOT:   linalg.vecmat
// CHECK-NOT:   linalg.batch_matmul
func.func @convert_unit_batch_unit_m(
    %lhs: tensor<1x1x64xf16>, %rhs: tensor<1x64x96xf16>)
    -> tensor<1x1x96xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<1x1x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<1x64x96xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<1x1x96xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<1x1x96xf32>)
      -> tensor<1x1x96xf32>
  %result = linalg.batch_matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<1x1x64xf16>, tensor<1x64x96xf16>)
      outs(%filled : tensor<1x1x96xf32>) -> tensor<1x1x96xf32>
  return %result : tensor<1x1x96xf32>
}

// -----

// A plain matmul with a unit M dimension stays a matmul and is converted, with
// M padded to one physical tile.

// CHECK-LABEL: func.func @convert_unit_m(
// CHECK:       iree_hexagon.hmx.tensor_matmul
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} tensor<1x96xf32>
// CHECK-NOT:   linalg.vecmat
func.func @convert_unit_m(
    %lhs: tensor<1x64xf16>, %rhs: tensor<64x96xf16>) -> tensor<1x96xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<1x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x96xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<1x96xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<1x96xf32>)
      -> tensor<1x96xf32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<1x64xf16>, tensor<64x96xf16>)
      outs(%filled : tensor<1x96xf32>) -> tensor<1x96xf32>
  return %result : tensor<1x96xf32>
}

// -----

// Likewise, a unit N dimension must not turn the matmul into a linalg.matvec.

// CHECK-LABEL: func.func @convert_unit_n(
// CHECK:       iree_hexagon.hmx.tensor_matmul
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} tensor<64x1xf32>
// CHECK-NOT:   linalg.matvec
func.func @convert_unit_n(
    %lhs: tensor<64x64xf16>, %rhs: tensor<64x1xf16>) -> tensor<64x1xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<64x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x1xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<64x1xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<64x1xf32>)
      -> tensor<64x1xf32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<64x64xf16>, tensor<64x1xf16>)
      outs(%filled : tensor<64x1xf32>) -> tensor<64x1xf32>
  return %result : tensor<64x1xf32>
}

// -----

// Several ragged batches share one VTCM tile (ROO-2548): one pack per operand
// covers all three batches, and the unpack is tiled over [batch, M tiles,
// N tiles].

// CHECK-DAG:   #[[$BATCHED_CONFIG:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0, 0], hmx = [1, 1, 1]>
// CHECK-LABEL: func.func @convert_ragged_batches(
// CHECK:       %[[A:.+]] = iree_hexagon.hmx.tensor_pack ins(%{{.+}} : tensor<3x33x40xf16>) outs(%{{.+}} : tensor<3x2x2x16x32x2xf16>) <grid_order = row_major, dim = 0>
// CHECK:       %[[B:.+]] = iree_hexagon.hmx.tensor_pack ins(%{{.+}} : tensor<3x40x35xf16>) outs(%{{.+}} : tensor<3x2x2x16x32x2xf16>) <grid_order = row_major, dim = 0>
// CHECK:       %[[C:.+]] = iree_hexagon.hmx.tensor_matmul ins(%[[A]], %[[B]] : {{.*}}) outs(%{{.+}} : tensor<3x2x2x16x32x2xf16>)
// CHECK:       iree_hexagon.hmx.tensor_unpack ins(%[[C]] : tensor<3x2x2x16x32x2xf16>) outs(%{{.+}} : tensor<3x33x35xf32>) <mode = overwrite> {lowering_config = #[[$BATCHED_CONFIG]]}
func.func @convert_ragged_batches(
    %lhs: tensor<3x33x40xf16>, %rhs: tensor<3x40x35xf16>)
    -> tensor<3x33x35xf32> {
  %c0 = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<3x33x40xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<3x40x35xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<3x33x35xf32>
  %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<3x33x35xf32>)
      -> tensor<3x33x35xf32>
  %result = linalg.batch_matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<3x33x40xf16>, tensor<3x40x35xf16>)
      outs(%filled : tensor<3x33x35xf32>) -> tensor<3x33x35xf32>
  return %result : tensor<3x33x35xf32>
}

// -----

// A KV-cache decode attention matmul (Qwen3-0.6B, decode dispatch 27): K is the
// dynamic cache length, which VTCM tiling sizes with a `tensor.dim` of the
// loaded cache. Its bound (128) is only visible once that `tensor.dim` is
// resolved to the binding's dynamic size.

#pipeline_layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>]>
// CHECK-LABEL: func.func @convert_batched_dynamic_k_through_load(
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} -> tensor<8x1x4x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_pack {{.*}} -> tensor<8x4x4x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_matmul {{.*}} -> tensor<8x1x4x16x32x2xf16>
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%{{.+}} : tensor<8x2x128xf32>)
func.func @convert_batched_dynamic_k_through_load() -> tensor<8x2x128xf32> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %raw = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
  %raw_k = arith.index_castui %raw : i32 to index
  %k = util.assume.int %raw_k<umin = 1, umax = 128> : index
  %lhs_buffer = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly)
      : memref<8x2x?xf16, #hal.descriptor_type<storage_buffer>>{%k}
  %rhs_buffer = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) flags(ReadOnly)
      : memref<8x?x128xf16, #hal.descriptor_type<storage_buffer>>{%k}
  %lhs = iree_codegen.load_from_buffer %lhs_buffer
      : memref<8x2x?xf16, #hal.descriptor_type<storage_buffer>> -> tensor<8x2x?xf16>
  %rhs = iree_codegen.load_from_buffer %rhs_buffer
      : memref<8x?x128xf16, #hal.descriptor_type<storage_buffer>> -> tensor<8x?x128xf16>
  %lhs_k = tensor.dim %lhs, %c2 : tensor<8x2x?xf16>
  %lhs_slice = tensor.extract_slice %lhs[0, 0, 0] [8, 2, %lhs_k] [1, 1, 1]
      : tensor<8x2x?xf16> to tensor<8x2x?xf16>
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs_slice : tensor<8x2x?xf16>
  %rhs_slice = tensor.extract_slice %rhs[0, 0, 0] [8, %lhs_k, 128] [1, 1, 1]
      : tensor<8x?x128xf16> to tensor<8x?x128xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs_slice : tensor<8x?x128xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<8x2x128xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<8x2x128xf32>)
      -> tensor<8x2x128xf32>
  %result = linalg.batch_matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<8x2x?xf16>, tensor<8x?x128xf16>)
      outs(%filled : tensor<8x2x128xf32>) -> tensor<8x2x128xf32>
  return %result : tensor<8x2x128xf32>
}
