// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_API_H_
#define IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_API_H_

#include "hexagon/dsp/ukernel/hmx/abi.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// All buffers reside in VTCM. Packed tiles and the accumulator configuration
// require 2048-byte alignment. Matrix buffers require element alignment.
// Strides are in elements. Batch b begins at base + b * batch_stride.
// Tile (r, k) in a row-major grid stores
//   tile[p, c, s] = matrix[32 * r + 2 * p + s, 32 * k + c].
//
// Initializes the 256-byte bias block for f16 accumulator read-out.
void iree_hexagon_hmx_acc_setup_read_f16(uint8_t *config);
// Adds a uniform binary16 bias to each accumulator lane before f16 conversion.
// The bit pattern occupies the low 16 bits of bias_bits.
void iree_hexagon_hmx_acc_setup_read_bias_f16(uint8_t *config,
                                              uint32_t bias_bits);

// Clears the hardware accumulator.
void iree_hexagon_hmx_acc_clear_f16(void);

// Destructively transform one compact row-major f16 matrix to its packed
// HMX layout, zero-filling padding. Rows and cols must both be in [1, 32].
// The buffer owns one 2048-byte aligned, 2048-byte VTCM slot.
void iree_hexagon_hmx_pack_tile_in_place_f16(_Float16 *buffer, uint32_t rows,
                                             uint32_t cols);

// Inverse operation. Overwrites the rows*cols leading f16 elements of the
// same slot with the compact matrix. The rest of the slot is preserved.
void iree_hexagon_hmx_unpack_tile_in_place_f16(_Float16 *buffer, uint32_t rows,
                                               uint32_t cols);

// Widen the packed f16 tile to a compact f32 matrix in the same slot.
// The allocation holds at least max(2048, rows * cols * sizeof(float)) bytes
// and is 2048-byte aligned. Bytes beyond the f32 matrix are preserved.
void iree_hexagon_hmx_unpack_tile_in_place_f32(void *slot, uint32_t rows,
                                               uint32_t cols);

// Pack from compact physical [cols][rows] into logical [rows][cols]
// tile order, with the same shape and storage limits as normal in-place pack.
void iree_hexagon_hmx_pack_tile_transposed_in_place_f16(_Float16 *slot,
                                                        uint32_t rows,
                                                        uint32_t cols);

// Destructively transform a compact f16 matrix and its minimal padded tile
// grid in one 2048-byte aligned VTCM allocation. Rows and cols must both
// be positive. The grid holds at most
// IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES tiles. Pack accepts the same orientation
// flags as disjoint pack. Unpack overwrites the compact row-major prefix;
// the remaining padding in the owned allocation is unspecified.
void iree_hexagon_hmx_pack_grid_in_place_f16(_Float16 *buffer, uint32_t rows,
                                             uint32_t cols, uint32_t flags);
void iree_hexagon_hmx_unpack_grid_in_place_f16(_Float16 *buffer, uint32_t rows,
                                               uint32_t cols);

// Aligned pack loads can fetch 64 extra bytes from the following row.
// Packs a batch of f16 matrices, zero-filling padding. SOURCE_TRANSPOSED
// selects a source stored as [cols][rows]. A single transposed tile can
// overlap its input. Multi-tile or multi-batch calls require disjoint grids:
// writing one output tile may overwrite input for another tile.
void iree_hexagon_hmx_pack_f16(_Float16 *dest, const _Float16 *source,
                               uint32_t batch_count, uint32_t dest_batch_stride,
                               uint32_t source_batch_stride,
                               uint32_t source_stride, uint32_t actual_rows,
                               uint32_t actual_cols, uint32_t row_tiles,
                               uint32_t col_tiles, uint32_t flags);

// Widens each f16 read-out to f32 and accumulates or overwrites the valid
// destination elements according to mode.
void iree_hexagon_hmx_unpack_f16_to_f32(
    float *dest, const _Float16 *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t dest_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t mode);

// Unpacks each f16 read-out into an f16 matrix, accumulating or overwriting
// the valid destination elements according to mode.
void iree_hexagon_hmx_unpack_f16_to_f16(
    _Float16 *dest, const _Float16 *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t dest_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t mode);

// Issues one 32x32x32 f16 HMX multiply-accumulate.
void iree_hexagon_hmx_mma_f16(const _Float16 *activation,
                              const _Float16 *weight);

// Reads the hardware accumulator into one packed f16 tile.
void iree_hexagon_hmx_acc_read_f16(_Float16 *output);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_API_H_
