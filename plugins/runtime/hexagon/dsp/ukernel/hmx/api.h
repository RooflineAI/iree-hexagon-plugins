// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_API_H_
#define IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_API_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Buffers must reside in VTCM. Row-major f16 buffers are 64-byte aligned,
// row-major f32 buffers are 128-byte aligned, and packed tiles, accumulator
// read-out tiles, and config are 2048-byte aligned. Strides are in elements.

// Initializes the 256-byte accumulator-read bias block. No intentionally large
// stack allocation is used; compiler-generated spills are not included.
void iree_hexagon_hmx_acc_setup_read_f16(uint8_t *config);

// Loads an initialized read configuration without using HVX on the caller.
void iree_hexagon_hmx_acc_load_read_f16(const uint8_t *config);

// Clears the hardware accumulator. No intentionally large stack allocation is
// used; compiler-generated spills are not included.
void iree_hexagon_hmx_acc_clear_f16(void);

// Packs row-major f16 data into 32x32 HMX tiles. Tiles of aligned rows use only
// small locals; others use approximately 2 KiB of aligned stack scratch.
void iree_hexagon_hmx_pack_f16(_Float16 *dest, const _Float16 *source,
                               uint32_t source_stride, uint32_t actual_rows,
                               uint32_t actual_cols, uint32_t row_tiles,
                               uint32_t col_tiles);

// Packs a transposed row-major f16 matrix into HMX tiles. A tile of aligned
// rows is transposed in vectors, which may require roughly 4 KiB for its vector
// arrays before compiler spills; others use approximately 2 KiB of aligned
// stack scratch.
void iree_hexagon_hmx_pack_transposed_f16(
    _Float16 *dest, const _Float16 *source, uint32_t source_stride,
    uint32_t actual_interleave, uint32_t actual_other,
    uint32_t interleave_tiles, uint32_t other_tiles);

// Converts HMX f16 read-out tiles to f32 and adds them to the destination. A
// tile into unaligned rows uses approximately 4 KiB of aligned stack scratch.
void iree_hexagon_hmx_unpack_acc_f16_to_f32(float *dest, const _Float16 *source,
                                            uint32_t dest_stride,
                                            uint32_t actual_rows,
                                            uint32_t actual_cols,
                                            uint32_t row_tiles,
                                            uint32_t col_tiles);

// As iree_hexagon_hmx_unpack_acc_f16_to_f32, but stores the read-out into the
// destination without reading it, for a product whose init is zero.
void iree_hexagon_hmx_unpack_store_f16_to_f32(
    float *dest, const _Float16 *source, uint32_t dest_stride,
    uint32_t actual_rows, uint32_t actual_cols, uint32_t row_tiles,
    uint32_t col_tiles);

// De-interleaves HMX f16 read-out tiles and adds them to an f16 destination. A
// boundary tile uses approximately 2 KiB of aligned stack scratch.
void iree_hexagon_hmx_unpack_acc_f16_to_f16(
    _Float16 *dest, const _Float16 *source, uint32_t dest_stride,
    uint32_t actual_rows, uint32_t actual_cols, uint32_t row_tiles,
    uint32_t col_tiles);

// Issues one 32x32x32 f16 HMX multiply-accumulate. No intentionally large stack
// allocation is used; compiler-generated spills are not included.
void iree_hexagon_hmx_mma_f16(const _Float16 *activation,
                              const _Float16 *weight);

// Reads the hardware accumulator into one packed f16 tile. No intentionally
// large stack allocation is used; compiler-generated spills are not included.
void iree_hexagon_hmx_acc_read_f16(_Float16 *output);

// The m_tiles x n_tiles grid of 32x32 output tiles of `lhs` (m_tiles x k_tiles
// packed activation tiles) times `rhs` (k_tiles x n_tiles packed weight
// tiles), each read out into `out` as iree_hexagon_hmx_acc_read_f16 does.
// Within a row of `lhs` or `out` tiles are adjacent; `rhs`'s lie
// rhs_column_stride apart, as in a grid stored a column of tiles at a time.
// Strides count f16 elements. The read-out must be set up first
// (iree_hexagon_hmx_acc_setup_read_f16).
void iree_hexagon_hmx_matmul_grid_f16(_Float16 *out, const _Float16 *lhs,
                                      const _Float16 *rhs, uint32_t m_tiles,
                                      uint32_t n_tiles, uint32_t k_tiles,
                                      uint32_t lhs_row_stride,
                                      uint32_t rhs_row_stride,
                                      uint32_t out_row_stride,
                                      uint32_t rhs_column_stride);

// As iree_hexagon_hmx_matmul_grid_f16, for the sum of `pairs` products
// lhs[p] times rhs[p], all of one shape and strides: HMX accumulates them all
// before an output tile's one read-out.
void iree_hexagon_hmx_matmul_pairs_grid_f16(
    _Float16 *out, const _Float16 *const *lhs, const _Float16 *const *rhs,
    uint32_t pairs, uint32_t m_tiles, uint32_t n_tiles, uint32_t k_tiles,
    uint32_t lhs_row_stride, uint32_t rhs_row_stride, uint32_t out_row_stride,
    uint32_t rhs_column_stride);

// The m_tiles x n_tiles grid of 32x32 output tiles in HMX's 16 x 8 or 16 x 4
// bit fixed point. `lhs` holds m_tiles x k_tiles tiles of 16-bit activations
// stored as u16 (x + 32768) in the f16 tile layout, which HMX loads as pairs
// of byte rows. `rhs` holds n_tiles columns of k_tiles weight tiles, a
// column's tiles rhs_depth_stride bytes apart and the columns
// rhs_column_stride bytes apart; a tile is s8 in 1 KB as [k / 4][n][k % 4]
// or, with `nibbles`, signed 4-bit in 512 B (byte b of a column's word holds
// k = b and b + 4 of 8). Where a column's tile of a depth lies right after
// the column before's (rhs_column_stride a tile's bytes, as depth-major
// weights lay them), two columns multiply as one: a deep weight load of both
// tiles against the activation tile, the second column into HMX's secondary
// accumulator (HMX manual 4.3), 1.65 times as fast as two tiles' loads.
// `states` holds each column's read-out state, 256 bytes apart:
// 32 scales, half bits read as 1.m * 2^(e - 24), and 32 accumulator biases,
// apart from the weights so that a block of columns of either is a slice of
// its own. Each tile reads out as u16, saturated,
// floor((acc_odd + (acc_even >> 8) + bias) * scale * 2^8) of its odd (high)
// and even (low) byte rows: the next product's activations. HMX's
// read-out state is saved to `saved` (256 bytes of VTCM) and restored, so the
// f16 kernels' identity scale survives. Strides count u16 elements.
void iree_hexagon_hmx_matmul_grid_a16(uint16_t *out, const uint16_t *lhs,
                                      const uint8_t *rhs, const uint8_t *states,
                                      uint32_t m_tiles, uint32_t n_tiles,
                                      uint32_t k_tiles, uint32_t lhs_row_stride,
                                      uint32_t out_row_stride,
                                      uint32_t rhs_column_stride,
                                      uint32_t rhs_depth_stride,
                                      uint32_t nibbles, uint8_t *saved);

// As iree_hexagon_hmx_pack_f16, for a source whose columns lie `col_stride`
// elements apart, as a weight's slice at one tap of a convolution's window.
// Full tiles are gathered by HVX, which needs the source in VTCM; a ragged
// tile, or one whose gather would cross a 4 MB boundary of VTCM, goes element
// by element.
void iree_hexagon_hmx_pack_strided_f16(_Float16 *dest, const _Float16 *source,
                                       uint32_t row_stride, uint32_t col_stride,
                                       uint32_t actual_rows,
                                       uint32_t actual_cols, uint32_t row_tiles,
                                       uint32_t col_tiles);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_API_H_
