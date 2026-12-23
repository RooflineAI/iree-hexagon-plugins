// RUN: iree-opt --mlir-print-assume-verified \
// RUN:   --split-input-file --verify-diagnostics %s

// expected-error @+1 {{expected the fixed HMX accumulator type 32x32xf32}}
func.func @reject_non_hardware_accumulator(%acc: !iree_hexagon.hmx.acc<16x16xf32>) {
  return
}

// -----

func.func @reject_missing_vtcm_empty_dynamic_size(%m: index) {
  // expected-error @+1 {{expected 2 dynamic size operands for the result type, got 1}}
  %empty = iree_hexagon.vtcm_empty(%m) : tensor<?x?xf32>
  return
}

// -----

func.func @reject_pack_dim(
    %source: tensor<32x32xf16>,
    %dest: tensor<1x1x16x32x2xf16>) {
  // expected-error @+1 {{dim must be 0 or 1}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<32x32xf16>)
      outs(%dest : tensor<1x1x16x32x2xf16>) <dim = 2>
      -> tensor<1x1x16x32x2xf16>
  return
}

// -----

func.func @reject_dynamic_physical_suffix(
    %source: tensor<32x32xf16>,
    %dest: tensor<1x1x?x32x2xf16>) {
  // expected-error @+1 {{destination must have the static physical suffix [16, 32, 2]}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<32x32xf16>)
      outs(%dest : tensor<1x1x?x32x2xf16>) <dim = 0>
      -> tensor<1x1x?x32x2xf16>
  return
}

// -----

func.func @reject_dynamic_physical_grid(
    %source: tensor<32x32xf16>,
    %dest: tensor<?x1x16x32x2xf16>) {
  // expected-error @+1 {{destination must have positive static tile-grid dimensions}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<32x32xf16>)
      outs(%dest : tensor<?x1x16x32x2xf16>) <dim = 0>
      -> tensor<?x1x16x32x2xf16>
  return
}

// -----

func.func @reject_pack_source_rank(
    %source: tensor<1x1x32x32xf16>,
    %dest: tensor<1x1x16x32x2xf16>) {
  // expected-error @+1 {{source must be a rank-2 f16 or i8 matrix or a rank-3 batch of them}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<1x1x32x32xf16>)
      outs(%dest : tensor<1x1x16x32x2xf16>) <dim = 0>
      -> tensor<1x1x16x32x2xf16>
  return
}

// -----

func.func @reject_pack_source_type(
    %source: tensor<32x32xf32>,
    %dest: tensor<1x1x16x32x2xf16>) {
  // expected-error @+1 {{source must be a rank-2 f16 or i8 matrix or a rank-3 batch of them}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<32x32xf32>)
      outs(%dest : tensor<1x1x16x32x2xf16>) <dim = 0>
      -> tensor<1x1x16x32x2xf16>
  return
}

// -----

func.func @reject_pack_result_not_tied_to_init(
    %source: tensor<32x32xf16>,
    %dest: tensor<1x1x16x32x2xf16>) {
  // expected-error @+1 {{failed to verify that all of {dest, result} have same type}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<32x32xf16>)
      outs(%dest : tensor<1x1x16x32x2xf16>) <dim = 0>
      -> tensor<2x1x16x32x2xf16>
  return
}

// -----

func.func @reject_undersized_pack_grid(
    %source: memref<64x32xf16, 1>,
    %dest: memref<1x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{destination grid's row tiles (1) do not cover ceil(64/32) = 2}}
  iree_hexagon.hmx.pack ins(%source : memref<64x32xf16, 1>)
      outs(%dest : memref<1x1x16x32x2xf16, 1>) <dim = 0>
  return
}

// -----

func.func @reject_mismatched_matmul_k(
    %lhs: tensor<1x2x16x32x2xf16>,
    %rhs: tensor<3x1x16x32x2xf16>,
    %acc: tensor<1x1x16x32x2xf16>) {
  // expected-error @+1 {{lhs and rhs K tile counts must match}}
  %result = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<1x2x16x32x2xf16>,
                       tensor<3x1x16x32x2xf16>)
      outs(%acc : tensor<1x1x16x32x2xf16>)
      -> tensor<1x1x16x32x2xf16>
  return
}

// -----

func.func @reject_mismatched_matmul_output_grid(
    %lhs: tensor<2x3x16x32x2xf16>,
    %rhs: tensor<3x4x16x32x2xf16>,
    %acc: tensor<1x4x16x32x2xf16>) {
  // expected-error @+1 {{accumulator grid must match lhs M and rhs N tile counts}}
  %result = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<2x3x16x32x2xf16>,
                       tensor<3x4x16x32x2xf16>)
      outs(%acc : tensor<1x4x16x32x2xf16>)
      -> tensor<1x4x16x32x2xf16>
  return
}

// -----

func.func @reject_rank3_accumulator_for_non_singleton_grid(
    %lhs: memref<2x3x16x32x2xf16, 1>,
    %rhs: memref<3x1x16x32x2xf16, 1>,
    %acc: memref<16x32x2xf16, 1>) {
  // expected-error @+1 {{a rank-3 accumulator requires singleton lhs M and rhs N grids}}
  iree_hexagon.hmx.matmul
      ins(%lhs, %rhs : memref<2x3x16x32x2xf16, 1>,
                       memref<3x1x16x32x2xf16, 1>)
      outs(%acc : memref<16x32x2xf16, 1>)
  return
}

// -----

func.func @reject_dynamic_matmul_k(
    %lhs: tensor<1x?x16x32x2xf16>,
    %rhs: tensor<?x1x16x32x2xf16>,
    %acc: tensor<1x1x16x32x2xf16>) {
  // expected-error @+1 {{lhs must have positive static tile-grid dimensions}}
  %result = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<1x?x16x32x2xf16>,
                       tensor<?x1x16x32x2xf16>)
      outs(%acc : tensor<1x1x16x32x2xf16>)
      -> tensor<1x1x16x32x2xf16>
  return
}

// -----

func.func @reject_large_single_tile_unpack(
    %source: tensor<16x32x2xf16>, %dest: tensor<33x32xf32>) {
  // expected-error @+1 {{a rank-3 source can unpack at most one logical 32x32 tile}}
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<16x32x2xf16>)
      outs(%dest : tensor<33x32xf32>) <mode = accumulate>
      -> tensor<33x32xf32>
  return
}

// -----

func.func @reject_undersized_unpack_grid(
    %source: tensor<1x1x16x32x2xf16>, %dest: tensor<33x32xf32>) {
  // expected-error @+1 {{source grid's row tiles (1) do not cover ceil(33/32) = 2}}
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<1x1x16x32x2xf16>)
      outs(%dest : tensor<33x32xf32>) <mode = accumulate>
      -> tensor<33x32xf32>
  return
}

// -----

func.func @reject_unpack_destination_type(
    %source: tensor<1x1x16x32x2xf16>, %dest: tensor<32x32xi32>) {
  // expected-error @+1 {{destination must be a rank-2 f16 or f32 value}}
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<1x1x16x32x2xf16>)
      outs(%dest : tensor<32x32xi32>) <mode = accumulate>
      -> tensor<32x32xi32>
  return
}

// -----

func.func @reject_short_hmx_config(%config: memref<128xi8, 1>) {
  // expected-error @+1 {{config must be a static rank-1 i8 memref containing at least 256 bytes}}
  iree_hexagon.hmx.acc.setup_read %config : memref<128xi8, 1>
  return
}

// -----

func.func @reject_mma_operand_shape(
    %lhs: memref<8x32x2xf16, 1>,
    %rhs: memref<16x32x2xf16, 1>) {
  %acc = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<32x32xf32>
  // expected-error @+1 {{lhs must be one f16 [16, 32, 2] HMX tile}}
  %next = iree_hexagon.hmx.mma %lhs, %rhs, %acc
      : memref<8x32x2xf16, 1>, memref<16x32x2xf16, 1>,
        !iree_hexagon.hmx.acc<32x32xf32> -> !iree_hexagon.hmx.acc<32x32xf32>
  return
}

// -----

func.func @reject_acc_read_destination(
    %dest: memref<16x31x2xf16, 1>) {
  %acc = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<32x32xf32>
  // expected-error @+1 {{destination must be one f16 [16, 32, 2] HMX tile}}
  iree_hexagon.hmx.acc.read %acc, %dest
      : !iree_hexagon.hmx.acc<32x32xf32>, memref<16x31x2xf16, 1>
  return
}

// -----

// A batched source packs into a batched grid.
func.func @reject_pack_batch_without_batched_grid(
    %source: tensor<2x32x32xf16>,
    %dest: tensor<1x1x16x32x2xf16>) {
  // expected-error @+1 {{destination must be a rank-6 f16 HMX tile grid}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<2x32x32xf16>)
      outs(%dest : tensor<1x1x16x32x2xf16>) <dim = 0>
      -> tensor<1x1x16x32x2xf16>
  return
}

// -----

func.func @reject_pack_batch_mismatch(
    %source: tensor<2x32x32xf16>,
    %dest: tensor<3x1x1x16x32x2xf16>) {
  // expected-error @+1 {{source and destination batch dimensions must match}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<2x32x32xf16>)
      outs(%dest : tensor<3x1x1x16x32x2xf16>) <dim = 0>
      -> tensor<3x1x1x16x32x2xf16>
  return
}

// -----

func.func @reject_matmul_batch_mismatch(
    %lhs: tensor<2x1x1x16x32x2xf16>,
    %rhs: tensor<3x1x1x16x32x2xf16>,
    %acc: tensor<2x1x1x16x32x2xf16>) {
  // expected-error @+1 {{lhs and rhs batch dimensions must match}}
  %result = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<2x1x1x16x32x2xf16>,
                       tensor<3x1x1x16x32x2xf16>)
      outs(%acc : tensor<2x1x1x16x32x2xf16>)
      -> tensor<2x1x1x16x32x2xf16>
  return
}

// -----

func.func @reject_matmul_rank3_batched_accumulator(
    %lhs: memref<1x1x1x16x32x2xf16, 1>,
    %rhs: memref<1x1x1x16x32x2xf16, 1>,
    %acc: memref<16x32x2xf16, 1>) {
  // expected-error @+1 {{accumulator must be a rank-6 f16 HMX tile grid}}
  iree_hexagon.hmx.matmul
      ins(%lhs, %rhs : memref<1x1x1x16x32x2xf16, 1>,
                       memref<1x1x1x16x32x2xf16, 1>)
      outs(%acc : memref<16x32x2xf16, 1>)
  return
}

// -----

func.func @reject_unpack_batch_without_batched_destination(
    %source: tensor<2x1x1x16x32x2xf16>, %dest: tensor<32x32xf32>) {
  // expected-error @+1 {{destination must be a rank-3 f16 or f32 value}}
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<2x1x1x16x32x2xf16>)
      outs(%dest : tensor<32x32xf32>) <mode = accumulate>
      -> tensor<32x32xf32>
  return
}

// -----

// HMX and the kernels address VTCM directly.
func.func @reject_pack_outside_vtcm(
    %source: memref<32x32xf16>,
    %dest: memref<1x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{source must be in VTCM (memory space 1)}}
  iree_hexagon.hmx.pack ins(%source : memref<32x32xf16>)
      outs(%dest : memref<1x1x16x32x2xf16, 1>) <dim = 0>
  return
}

// -----

func.func @reject_matmul_outside_vtcm(
    %lhs: memref<1x1x16x32x2xf16, 1>,
    %rhs: memref<1x1x16x32x2xf16>,
    %acc: memref<1x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{rhs must be in VTCM (memory space 1)}}
  iree_hexagon.hmx.matmul
      ins(%lhs, %rhs : memref<1x1x16x32x2xf16, 1>, memref<1x1x16x32x2xf16>)
      outs(%acc : memref<1x1x16x32x2xf16, 1>)
  return
}

// -----

func.func @reject_unpack_outside_vtcm(
    %source: memref<1x1x16x32x2xf16, 1>, %dest: memref<32x32xf32, 2>) {
  // expected-error @+1 {{destination must be in VTCM (memory space 1)}}
  iree_hexagon.hmx.unpack ins(%source : memref<1x1x16x32x2xf16, 1>)
      outs(%dest : memref<32x32xf32, 2>) <mode = accumulate>
  return
}

// -----

// Kernel contract (checked by the verifier when the call is static): packed
// batches are whole tiles apart.
func.func @reject_pack_batch_stride_not_whole_tiles(
    %source: memref<2x32x32xf16, 1>,
    %dest: memref<2x1x1x16x32x2xf16, strided<[1536, 1024, 1024, 64, 2, 1]>, 1>) {
  // expected-error @+1 {{violates the HMX kernel contract: destination batch stride (1536) must be a multiple of one tile (1024 elements)}}
  iree_hexagon.hmx.pack ins(%source : memref<2x32x32xf16, 1>)
      outs(%dest : memref<2x1x1x16x32x2xf16, strided<[1536, 1024, 1024, 64, 2, 1]>, 1>)
      <dim = 0>
  return
}

// -----

// Kernel contract: rows are read contiguously.
func.func @reject_pack_strided_source_rows(
    %source: memref<32x32xf16, strided<[64, 2]>, 1>,
    %dest: memref<1x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{violates the HMX kernel contract: source rows must be contiguous (element stride 2)}}
  iree_hexagon.hmx.pack ins(%source : memref<32x32xf16, strided<[64, 2]>, 1>)
      outs(%dest : memref<1x1x16x32x2xf16, 1>) <dim = 0>
  return
}

// -----

// Kernel contract: the batches of a destination do not overlap.
func.func @reject_unpack_overlapping_batches(
    %source: memref<2x1x1x16x32x2xf16, 1>,
    %dest: memref<2x32x32xf32, strided<[512, 32, 1]>, 1>) {
  // expected-error @+1 {{violates the HMX kernel contract: destination batch stride (512) is smaller than one destination matrix (1024 elements); batches would overlap}}
  iree_hexagon.hmx.unpack ins(%source : memref<2x1x1x16x32x2xf16, 1>)
      outs(%dest : memref<2x32x32xf32, strided<[512, 32, 1]>, 1>)
      <mode = overwrite>
  return
}

// -----

// Kernel contract: the rows of a destination do not overlap.
func.func @reject_unpack_overlapping_rows(
    %source: memref<1x1x16x32x2xf16, 1>,
    %dest: memref<32x32xf16, strided<[16, 1]>, 1>) {
  // expected-error @+1 {{violates the HMX kernel contract: destination stride (16) is smaller than the columns (32); destination rows would overlap}}
  iree_hexagon.hmx.unpack ins(%source : memref<1x1x16x32x2xf16, 1>)
      outs(%dest : memref<32x32xf16, strided<[16, 1]>, 1>) <mode = overwrite>
  return
}

// -----

func.func @invalid_readout(%grid: tensor<4x2x2x16x32x2xf16>, %dest: tensor<4x64x64xf16>) {
  // expected-error @+1 {{permutation must preserve the innermost dimension}}
  %r = iree_hexagon.hmx.tensor_unpack ins(%grid : tensor<4x2x2x16x32x2xf16>) outs(%dest : tensor<4x64x64xf16>) <mode = overwrite, permutation = [0, 2, 1]> -> tensor<4x64x64xf16>
  return
}

// -----

func.func @invalid_readout(%grid: tensor<4x2x2x16x32x2xf16>, %dest: tensor<4x64x64xf16>) {
  // expected-error @+1 {{permutation must contain every destination axis once}}
  %r = iree_hexagon.hmx.tensor_unpack ins(%grid : tensor<4x2x2x16x32x2xf16>) outs(%dest : tensor<4x64x64xf16>) <mode = overwrite, permutation = [1, 1, 2]> -> tensor<4x64x64xf16>
  return
}

// -----

func.func @invalid_readout(%grid: tensor<4x2x2x16x32x2xf16>, %dest: tensor<4x64x64xf16>) {
  // expected-error @+1 {{permutation must match the destination rank}}
  %r = iree_hexagon.hmx.tensor_unpack ins(%grid : tensor<4x2x2x16x32x2xf16>) outs(%dest : tensor<4x64x64xf16>) <mode = overwrite, permutation = [1, 0]> -> tensor<4x64x64xf16>
  return
}

// -----

func.func @one_buffer_pack_needs_cols(%grid: memref<1x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{in-place packing requires logical rows and cols}}
  iree_hexagon.hmx.pack ins(%grid : memref<1x1x16x32x2xf16, 1>) <dim = 0, rows = 31>
  return
}

// -----

func.func @two_buffer_pack_infers_extents(%src: memref<31x31xf16, 1>, %grid: memref<1x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{packing into a separate destination derives rows and cols from the source}}
  iree_hexagon.hmx.pack ins(%src : memref<31x31xf16, 1>) outs(%grid : memref<1x1x16x32x2xf16, 1>) <dim = 0, rows = 31, cols = 31>
  return
}

// -----

func.func @in_place_requires_exact_grid(%grid: memref<2x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{requires a contiguous f16 HMX grid matching the logical extents within the in-place kernel limit}}
  iree_hexagon.hmx.pack ins(%grid : memref<2x1x16x32x2xf16, 1>) <dim = 0, rows = 31, cols = 31>
  return
}

// -----

func.func @in_place_requires_vtcm(%grid: memref<1x1x16x32x2xf16>) {
  // expected-error @+1 {{tile must be in VTCM}}
  iree_hexagon.hmx.unpack ins(%grid : memref<1x1x16x32x2xf16>) <mode = overwrite, cols = 32, rows = 32>
  return
}

// -----

func.func @in_place_over_kernel_capacity(%grid: memref<5x13x16x32x2xf16, 1>) {
  // expected-error @+1 {{requires a contiguous f16 HMX grid matching the logical extents within the in-place kernel limit}}
  iree_hexagon.hmx.unpack ins(%grid : memref<5x13x16x32x2xf16, 1>) <mode = overwrite, cols = 416, rows = 160>
  return
}

// -----

func.func @dynamic_stage_pack(%src: tensor<?x32x32xf16>) {
  %dest = iree_hexagon.vtcm_empty() : tensor<1x1x1x16x32x2xf16>
  // expected-error @+1 {{stage_in_place requires a static logical matrix and its exact padded in-place grid}}
  %grid = iree_hexagon.hmx.tensor_pack ins(%src : tensor<?x32x32xf16>) outs(%dest : tensor<1x1x1x16x32x2xf16>) <dim = 0, stage_in_place> -> tensor<1x1x1x16x32x2xf16>
  return
}

// -----

func.func @conflicting_pack_placement() attributes {
  // expected-error @+1 {{an input cannot be both staged and packed as one grid and packed at the HMX loop}}
  lowering_config = #iree_hexagon.lowering_config<pack_at_hmx = [0], pack_in_staging_buffer = [0]>} {
  return
}

// -----

func.func @in_place_unpack_accumulate(%grid: memref<16x32x2xf16, 1>) {
  // expected-error @+1 {{in-place unpacking requires overwrite mode}}
  iree_hexagon.hmx.unpack ins(%grid : memref<16x32x2xf16, 1>) <mode = accumulate, rows = 32, cols = 32>
  return
}

// -----

func.func @in_place_unpack_missing_extent(%grid: memref<16x32x2xf16, 1>) {
  // expected-error @+1 {{in-place unpacking requires logical rows and cols}}
  iree_hexagon.hmx.unpack ins(%grid : memref<16x32x2xf16, 1>) <mode = overwrite, rows = 31>
  return
}

// -----

func.func @disjoint_unpack_infers_extents(%grid: memref<16x32x2xf16, 1>, %dst: memref<31x31xf16, 1>) {
  // expected-error @+1 {{unpacking into a separate destination derives rows and cols from the destination}}
  iree_hexagon.hmx.unpack ins(%grid : memref<16x32x2xf16, 1>) outs(%dst : memref<31x31xf16, 1>) <mode = overwrite, rows = 31, cols = 31>
  return
}
