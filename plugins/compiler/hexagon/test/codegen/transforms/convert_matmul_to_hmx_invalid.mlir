// RUN: iree-opt --mlir-print-assume-verified \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-convert-matmul-to-hmx))' \
// RUN:   --split-input-file --verify-diagnostics %s

// VTCM placement is not checked here: operands are slices of values that VTCM
// tiling staged, and the buffer forms of the HMX ops verify memory space 1
// after bufferization (see codegen/ir/hmx_ops_invalid.mlir).

// Dynamic shapes without a provable finite upper bound cannot size the static
// packed HMX tile grid.
func.func @reject_unbounded_dynamic_shape(
    %lhs: tensor<?x64xf16>, %rhs: tensor<64x?xf16>, %m: index, %n: index)
    -> tensor<?x?xf32> {
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<?x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x?xf16>
  %init = iree_hexagon.vtcm_empty(%m, %n) : tensor<?x?xf32>
  // expected-error @+1 {{could not bound HMX matmul shapes for packing}}
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<?x64xf16>, tensor<64x?xf16>)
      outs(%init : tensor<?x?xf32>) -> tensor<?x?xf32>
  return %result : tensor<?x?xf32>
}

// -----

func.func @reject_zero_logical_extent(
    %lhs: tensor<0x64xf16>, %rhs: tensor<64x32xf16>)
    -> tensor<0x32xf32> {
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<0x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<0x32xf32>
  // expected-error @+1 {{HMX matmul requires positive bounded M, N, and K}}
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<0x64xf16>, tensor<64x32xf16>)
      outs(%init : tensor<0x32xf32>) -> tensor<0x32xf32>
  return %result : tensor<0x32xf32>
}

// -----

// A transposed output is outside the runtime unpack contract.
func.func @reject_transposed_output(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>)
    -> tensor<32x32xf32> {
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  // expected-error @+1 {{unsupported HMX matmul operand layout}}
  %result = linalg.matmul
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                       affine_map<(m, n, k) -> (k, n)>,
                       affine_map<(m, n, k) -> (n, m)>]
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}

// -----

// The grids hold one batch per batch of the operands, so the batch extent of
// the VTCM tile must be static: VTCM planning only picks batch tiles that
// divide the batch.
func.func @reject_dynamic_batch(
    %lhs: tensor<?x32x64xf16>, %rhs: tensor<?x64x32xf16>, %b: index)
    -> tensor<?x32x32xf32> {
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<?x32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<?x64x32xf16>
  %init = iree_hexagon.vtcm_empty(%b) : tensor<?x32x32xf32>
  // expected-error @+1 {{HMX batch matmul needs a static batch extent in its VTCM tile}}
  %result = linalg.batch_matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<?x32x64xf16>, tensor<?x64x32xf16>)
      outs(%init : tensor<?x32x32xf32>) -> tensor<?x32x32xf32>
  return %result : tensor<?x32x32xf32>
}

// -----

func.func @do_not_convert_f32_inputs(
    %lhs: tensor<32x64xf32>, %rhs: tensor<64x32xf32>)
    -> tensor<32x32xf32> {
  %init = tensor.empty() : tensor<32x32xf32>
  // expected-error @+1 {{unconverted matmul in the HMX pipeline}}
  %result = linalg.matmul
      ins(%lhs, %rhs : tensor<32x64xf32>, tensor<64x32xf32>)
      outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}


// -----

func.func @do_not_convert_f64_output(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>)
    -> tensor<32x32xf64> {
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf64>
  // expected-error @+1 {{unconverted matmul in the HMX pipeline}}
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%init : tensor<32x32xf64>) -> tensor<32x32xf64>
  return %result : tensor<32x32xf64>
}

// -----

func.func @live_staging(%a: tensor<32x32xf16>, %b: tensor<32x32xf16>)
    -> (tensor<32x32xf16>, tensor<32x32xf16>) {
  %lhs = iree_hexagon.stage_to_vtcm %a : tensor<32x32xf16>
  %rhs = iree_hexagon.stage_to_vtcm %b : tensor<32x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  // expected-error @+1 {{pack_in_staging_buffer requires a private stage_to_vtcm for input 0}}
  %out = linalg.matmul {lowering_config = #iree_hexagon.lowering_config<pack_in_staging_buffer = [0]>}
    ins(%lhs, %rhs : tensor<32x32xf16>, tensor<32x32xf16>)
    outs(%init : tensor<32x32xf16>) -> tensor<32x32xf16>
  return %out, %lhs : tensor<32x32xf16>, tensor<32x32xf16>
}
