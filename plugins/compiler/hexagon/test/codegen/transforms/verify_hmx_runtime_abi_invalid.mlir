// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-verify-hmx-runtime-abi)' \
// RUN:   --split-input-file --verify-diagnostics %s

// A row-major operand needs only its element's alignment, but even that has to
// be proven: a function argument has no allocation to prove it from.
func.func @reject_unknown_alignment(
    %src: memref<32x32xf16, 1>,
    %packed: memref<1x1x16x32x2xf16, 1>) {
  %packed_aligned = memref.assume_alignment %packed, 2048 : memref<1x1x16x32x2xf16, 1>
  // expected-error @+1 {{source must be known to be 2-byte aligned}}
  iree_hexagon.hmx.pack ins(%src : memref<32x32xf16, 1>)
      outs(%packed_aligned : memref<1x1x16x32x2xf16, 1>) <dim = 0>
  return
}

// -----

// The HMX buffer ops check VTCM placement in their verifiers; the primitives
// are checked here.
func.func @reject_non_vtcm(
    %lhs: memref<16x32x2xf16>,
    %rhs: memref<16x32x2xf16, 1>) {
  %lhs_aligned = memref.assume_alignment %lhs, 2048 : memref<16x32x2xf16>
  %rhs_aligned = memref.assume_alignment %rhs, 2048 : memref<16x32x2xf16, 1>
  %acc = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<32x32xf32>
  // expected-error @+1 {{lhs must be in VTCM memory space 1}}
  %next = iree_hexagon.hmx.mma %lhs_aligned, %rhs_aligned, %acc
      : memref<16x32x2xf16>, memref<16x32x2xf16, 1>,
        !iree_hexagon.hmx.acc<32x32xf32> -> !iree_hexagon.hmx.acc<32x32xf32>
  return
}

// -----

func.func @reject_misaligned_mma(
    %lhs: memref<16x32x2xf16, 1>, %rhs: memref<16x32x2xf16, 1>) {
  %lhs_aligned = memref.assume_alignment %lhs, 128 : memref<16x32x2xf16, 1>
  %rhs_aligned = memref.assume_alignment %rhs, 2048 : memref<16x32x2xf16, 1>
  %acc = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<32x32xf32>
  // expected-error @+1 {{lhs must be known to be 2048-byte aligned}}
  %next = iree_hexagon.hmx.mma %lhs_aligned, %rhs_aligned, %acc
      : memref<16x32x2xf16, 1>, memref<16x32x2xf16, 1>,
        !iree_hexagon.hmx.acc<32x32xf32> -> !iree_hexagon.hmx.acc<32x32xf32>
  return
}

// -----

// The batch kernels write destination rows at any element address, so an
// arbitrary dynamic column offset is accepted.
func.func @accept_arbitrary_dynamic_subview_offset(%col: index) {
  %source = memref.alloc() alignment = 2048 : memref<16x32x2xf16, 1>
  %dest = memref.alloc() alignment = 128 : memref<32x64xf32, 1>
  %dest_tile = memref.subview %dest[0, %col] [32, 32] [1, 1]
      : memref<32x64xf32, 1> to memref<32x32xf32, strided<[64, 1], offset: ?>, 1>
  iree_hexagon.hmx.unpack ins(%source : memref<16x32x2xf16, 1>)
      outs(%dest_tile : memref<32x32xf32, strided<[64, 1], offset: ?>, 1>)
      <mode = accumulate>
  return
}

// -----

// This has currently not been considered, so just reject such a case as unbounded
func.func @reject_unbounded_dynamic_pack_grid(
    %source_storage: memref<?x64xf16, 1>, %rows: index) {
  %source_aligned = memref.assume_alignment %source_storage, 128
      : memref<?x64xf16, 1>
  %source = memref.subview %source_aligned[0, 0] [%rows, 64] [1, 1]
      : memref<?x64xf16, 1>
      to memref<?x64xf16, strided<[64, 1]>, 1>
  %packed = hexagonmem.alloc() <alignment = 2048>
      : memref<2x2x16x32x2xf16, 1>
  // expected-error @+1 {{violates the HMX kernel contract: rows must be known at compile time}}
  iree_hexagon.hmx.pack ins(%source : memref<?x64xf16, strided<[64, 1]>, 1>)
      outs(%packed : memref<2x2x16x32x2xf16, 1>) <dim = 0>
  return
}

// -----

// Same observation as for the test reject_unbounded_dynamic_pack_grid
func.func @reject_unbounded_dynamic_rank3_unpack(
    %dest_storage: memref<32x?xf32, strided<[64, 1]>, 1>, %cols: index) {
  %source = hexagonmem.alloc() <alignment = 2048>
      : memref<16x32x2xf16, 1>
  %dest_aligned = memref.assume_alignment %dest_storage, 128
      : memref<32x?xf32, strided<[64, 1]>, 1>
  %dest = memref.subview %dest_aligned[0, 0] [32, %cols] [1, 1]
      : memref<32x?xf32, strided<[64, 1]>, 1>
      to memref<32x?xf32, strided<[64, 1]>, 1>
  // expected-error @+1 {{violates the HMX kernel contract: columns must be known at compile time}}
  iree_hexagon.hmx.unpack ins(%source : memref<16x32x2xf16, 1>)
      outs(%dest : memref<32x?xf32, strided<[64, 1]>, 1>) <mode = accumulate>
  return
}

// -----

// A dynamic size is bounded by the static allocation it views, also through a
// rank-reducing subview
func.func @accept_dynamic_pack_bounded_by_view(%batch: index, %rows: index) {
  %storage = hexagonmem.alloc() <alignment = 2048> : memref<3x64x64xf16, 1>
  %source = memref.subview %storage[%batch, 0, 0] [1, %rows, 64] [1, 1, 1]
      : memref<3x64x64xf16, 1>
      to memref<?x64xf16, strided<[64, 1], offset: ?>, 1>
  %packed = hexagonmem.alloc() <alignment = 2048>
      : memref<2x2x16x32x2xf16, 1>
  iree_hexagon.hmx.pack
      ins(%source : memref<?x64xf16, strided<[64, 1], offset: ?>, 1>)
      outs(%packed : memref<2x2x16x32x2xf16, 1>) <dim = 0>
  return
}

// -----

func.func @reject_strided_accumulator_config(
    %config: memref<256xi8, strided<[2]>, 1>) {
  %aligned = memref.assume_alignment %config, 2048
      : memref<256xi8, strided<[2]>, 1>
  // expected-error @+1 {{config must be contiguous}}
  iree_hexagon.hmx.acc.setup_read %aligned
      : memref<256xi8, strided<[2]>, 1>
  return
}

// -----

// The kernel contract is checked here with what the verifier cannot see: a
// dynamic batch count has no compile-time value to pass the kernel check.
func.func @reject_unknown_batch_count(
    %src: memref<?x32x32xf16, 1>,
    %packed: memref<?x1x1x16x32x2xf16, 1>) {
  %src_aligned = memref.assume_alignment %src, 128 : memref<?x32x32xf16, 1>
  %packed_aligned = memref.assume_alignment %packed, 2048
      : memref<?x1x1x16x32x2xf16, 1>
  // expected-error @+1 {{violates the HMX kernel contract: batch count must be known at compile time}}
  iree_hexagon.hmx.pack ins(%src_aligned : memref<?x32x32xf16, 1>)
      outs(%packed_aligned : memref<?x1x1x16x32x2xf16, 1>)
      <dim = 0>
  return
}

// -----

// A dynamic destination extent is replaced by its proven upper bound, which
// here exceeds what the grid covers.
func.func @reject_unpack_bound_beyond_grid(
    %source: memref<2x1x1x16x32x2xf16, 1>,
    %dest: memref<2x64x32xf32, 1>, %rows: index) {
  %source_aligned = memref.assume_alignment %source, 2048
      : memref<2x1x1x16x32x2xf16, 1>
  %dest_aligned = memref.assume_alignment %dest, 128 : memref<2x64x32xf32, 1>
  %view = memref.subview %dest_aligned[0, 0, 0] [2, %rows, 32] [1, 1, 1]
      : memref<2x64x32xf32, 1> to memref<2x?x32xf32, strided<[2048, 32, 1]>, 1>
  // expected-error @+1 {{violates the HMX kernel contract: row tiles (1) do not cover ceil(rows/32) for rows = 64}}
  iree_hexagon.hmx.unpack ins(%source_aligned : memref<2x1x1x16x32x2xf16, 1>)
      outs(%view : memref<2x?x32xf32, strided<[2048, 32, 1]>, 1>)
      <mode = overwrite>
  return
}

// -----

// The row extent of a ragged permuted read-out is bounded by the rows of its
// source view. ASR and vision attention preserve this bound across a transpose.
func.func @transposed_dynamic_rows(%rows: index) {
  %grid = memref.alloc() alignment = 2048 : memref<1x1x1x16x32x2xf16, 1>
  %storage = memref.alloc() alignment = 128 : memref<32x16x32xf16, 1>
  %tile = memref.subview %storage[0, 0, 0] [%rows, 1, 32] [1, 1, 1]
      : memref<32x16x32xf16, 1> to memref<?x1x32xf16, strided<[512, 32, 1]>, 1>
  %dest = memref.transpose %tile (d0, d1, d2) -> (d1, d0, d2)
      : memref<?x1x32xf16, strided<[512, 32, 1]>, 1> to memref<1x?x32xf16, strided<[32, 512, 1]>, 1>
  iree_hexagon.hmx.unpack ins(%grid : memref<1x1x1x16x32x2xf16, 1>)
      outs(%dest : memref<1x?x32xf16, strided<[32, 512, 1]>, 1>) <mode = overwrite>
  return
}

// -----

func.func @in_place_requires_tile_alignment(%grid: memref<1x1x16x32x2xf16, 1>) {
  // expected-error @+1 {{tile must be known to be 2048-byte aligned}}
  iree_hexagon.hmx.pack ins(%grid : memref<1x1x16x32x2xf16, 1>) <dim = 0, rows = 31, cols = 31>
  return
}

// -----

func.func @in_place_allocation_needs_explicit_alignment() {
  %grid = memref.alloc() : memref<16x32x2xf16, 1>
  // expected-error @+1 {{tile must be known to be 2048-byte aligned}}
  iree_hexagon.hmx.unpack ins(%grid : memref<16x32x2xf16, 1>) <mode = overwrite, rows = 32, cols = 32>
  return
}

// -----

func.func @ordinary_matrix_needs_only_natural_element_alignment() {
  %rows = memref.alloc() : memref<32x32xf16, 1>
  %grid = memref.alloc() alignment = 2048 : memref<1x1x16x32x2xf16, 1>
  iree_hexagon.hmx.pack ins(%rows : memref<32x32xf16, 1>) outs(%grid : memref<1x1x16x32x2xf16, 1>) <dim = 0>
  return
}
