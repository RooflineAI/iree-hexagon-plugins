// RUN: iree-opt \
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
      outs(%dest : tensor<1x1x16x32x2xf16>) <grid_order = row_major, dim = 2>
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
      outs(%dest : tensor<1x1x?x32x2xf16>) <grid_order = row_major, dim = 0>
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
      outs(%dest : tensor<?x1x16x32x2xf16>) <grid_order = row_major, dim = 0>
      -> tensor<?x1x16x32x2xf16>
  return
}

// -----

func.func @reject_pack_source_rank(
    %source: tensor<1x1x32x32xf16>,
    %dest: tensor<1x1x16x32x2xf16>) {
  // expected-error @+1 {{source must be a rank-2 f16 matrix or a rank-3 batch of them}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<1x1x32x32xf16>)
      outs(%dest : tensor<1x1x16x32x2xf16>) <grid_order = row_major, dim = 0>
      -> tensor<1x1x16x32x2xf16>
  return
}

// -----

func.func @reject_pack_source_type(
    %source: tensor<32x32xf32>,
    %dest: tensor<1x1x16x32x2xf16>) {
  // expected-error @+1 {{source must be a rank-2 f16 matrix or a rank-3 batch of them}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<32x32xf32>)
      outs(%dest : tensor<1x1x16x32x2xf16>) <grid_order = row_major, dim = 0>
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
      outs(%dest : tensor<1x1x16x32x2xf16>) <grid_order = row_major, dim = 0>
      -> tensor<2x1x16x32x2xf16>
  return
}

// -----

func.func @reject_undersized_pack_grid(
    %source: memref<64x32xf16, 1>,
    %dest: memref<1x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{destination grid's row tiles (1) do not cover ceil(64/32) = 2}}
  iree_hexagon.hmx.pack ins(%source : memref<64x32xf16, 1>)
      outs(%dest : memref<1x1x16x32x2xf16, 1>) <grid_order = row_major, dim = 0>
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
      outs(%acc : tensor<1x1x16x32x2xf16>) <rhs_grid_order = row_major>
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
      outs(%acc : tensor<1x4x16x32x2xf16>) <rhs_grid_order = row_major>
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
      outs(%acc : memref<16x32x2xf16, 1>) <rhs_grid_order = row_major>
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
      outs(%acc : tensor<1x1x16x32x2xf16>) <rhs_grid_order = row_major>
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

// Overwrite widens the read-out: an f16 destination takes narrow mode.
func.func @reject_overwrite_f16_destination(
    %source: tensor<1x1x16x32x2xf16>, %dest: tensor<32x32xf16>) {
  // expected-error @+1 {{overwrite mode requires an f32 destination; an f16 destination takes narrow mode}}
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<1x1x16x32x2xf16>)
      outs(%dest : tensor<32x32xf16>) <mode = overwrite>
      -> tensor<32x32xf16>
  return
}

// -----

// Narrow stores the f16 read-out as is.
func.func @reject_narrow_f32_destination(
    %source: tensor<1x1x16x32x2xf16>, %dest: tensor<32x32xf32>) {
  // expected-error @+1 {{narrow mode requires an f16 destination}}
  %result = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<1x1x16x32x2xf16>)
      outs(%dest : tensor<32x32xf32>) <mode = narrow>
      -> tensor<32x32xf32>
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
      outs(%dest : tensor<1x1x16x32x2xf16>) <grid_order = row_major, dim = 0>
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
      outs(%dest : tensor<3x1x1x16x32x2xf16>) <grid_order = row_major, dim = 0>
      -> tensor<3x1x1x16x32x2xf16>
  return
}

// -----

// A column-major (N-major) grid of a 64x32 matrix (rows = 64) is [1, 2]: one
// column of tiles, two row tiles. [2, 1] is the row-major grid.
func.func @reject_column_major_pack_grid(
    %source: tensor<64x32xf16>,
    %dest: tensor<2x1x16x32x2xf16>) {
  // expected-error @+1 {{destination grid's row tiles (1) do not cover ceil(64/32) = 2}}
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<64x32xf16>)
      outs(%dest : tensor<2x1x16x32x2xf16>) <grid_order = column_major, dim = 0>
      -> tensor<2x1x16x32x2xf16>
  return
}

// -----

// With a column-major (N-major) B, the rhs grid is [N_tiles, K_tiles]: here
// K = 3 tiles against the lhs's 2.
func.func @reject_column_major_rhs_k(
    %lhs: tensor<1x2x16x32x2xf16>,
    %rhs: tensor<2x3x16x32x2xf16>,
    %acc: tensor<1x2x16x32x2xf16>) {
  // expected-error @+1 {{lhs and rhs K tile counts must match}}
  %result = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<1x2x16x32x2xf16>,
                       tensor<2x3x16x32x2xf16>)
      outs(%acc : tensor<1x2x16x32x2xf16>) <rhs_grid_order = column_major>
      -> tensor<1x2x16x32x2xf16>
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
      outs(%acc : tensor<2x1x1x16x32x2xf16>) <rhs_grid_order = row_major>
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
      outs(%acc : memref<16x32x2xf16, 1>) <rhs_grid_order = row_major>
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
      outs(%dest : memref<1x1x16x32x2xf16, 1>) <grid_order = row_major, dim = 0>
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
      outs(%acc : memref<1x1x16x32x2xf16, 1>) <rhs_grid_order = row_major>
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
      <grid_order = row_major, dim = 0>
  return
}

// -----

// Kernel contract: rows are read contiguously.
func.func @reject_pack_strided_source_rows(
    %source: memref<32x32xf16, strided<[64, 2]>, 1>,
    %dest: memref<1x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{violates the HMX kernel contract: source rows must be contiguous (element stride 2)}}
  iree_hexagon.hmx.pack ins(%source : memref<32x32xf16, strided<[64, 2]>, 1>)
      outs(%dest : memref<1x1x16x32x2xf16, 1>) <grid_order = row_major, dim = 0>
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
      outs(%dest : memref<32x32xf16, strided<[16, 1]>, 1>) <mode = narrow>
  return
}

// -----

func.func @invalid_readout(%grid: tensor<4x2x2x16x32x2xf16>, %dest: tensor<4x64x64xf16>) {
  // expected-error @+1 {{permutation must preserve the innermost dimension}}
  %r = iree_hexagon.hmx.tensor_unpack ins(%grid : tensor<4x2x2x16x32x2xf16>) outs(%dest : tensor<4x64x64xf16>) <mode = narrow, permutation = [0, 2, 1]> -> tensor<4x64x64xf16>
  return
}

// -----

func.func @invalid_readout(%grid: tensor<4x2x2x16x32x2xf16>, %dest: tensor<4x64x64xf16>) {
  // expected-error @+1 {{permutation must contain every destination axis once}}
  %r = iree_hexagon.hmx.tensor_unpack ins(%grid : tensor<4x2x2x16x32x2xf16>) outs(%dest : tensor<4x64x64xf16>) <mode = narrow, permutation = [1, 1, 2]> -> tensor<4x64x64xf16>
  return
}

// -----

func.func @invalid_readout(%grid: tensor<4x2x2x16x32x2xf16>, %dest: tensor<4x64x64xf16>) {
  // expected-error @+1 {{permutation must match the destination rank}}
  %r = iree_hexagon.hmx.tensor_unpack ins(%grid : tensor<4x2x2x16x32x2xf16>) outs(%dest : tensor<4x64x64xf16>) <mode = narrow, permutation = [1, 0]> -> tensor<4x64x64xf16>
  return
}
