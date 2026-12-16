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
// Threads: the pack and unpack kernels keep no state between calls, so threads
// can call them at the same time on separate work. With separate buffers, the
// caller can split one matrix at tile boundaries, or a batch by matrix. Pack
// writes only its own tiles, and unpack only its valid elements, even in a
// 128-byte block that another thread writes. No thread may write elements that
// another one uses. In-place calls have stricter rules, given below.
//
// Initializes the 256-byte read configuration. The low 16 bits of bias_bits
// hold a binary16 addend applied to every lane before conversion. Pass zero
// for an unbiased read.
void iree_hexagon_hmx_acc_setup_read_f16(uint8_t *config, uint32_t bias_bits);

// Clears the hardware accumulator.
void iree_hexagon_hmx_acc_clear_f16(void);

// Destructively transform a compact f16 matrix and its minimal padded tile
// grid in one 2048-byte aligned VTCM allocation. Rows and cols must both
// be positive. The grid holds one to IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES
// tiles. Pack zero-fills tile padding. SOURCE_TRANSPOSED selects a compact
// [cols][rows] input. Unpack overwrites the compact row-major prefix;
// the remaining padding in the owned allocation is unspecified.
//
// Threads can work on different grids, but must not split one grid in general.
// Padding changes where each row starts, and a transposed source also reorders
// whole tiles, so one part writes over input that another has yet to read. For
// example, the first 32 rows of a 128x40 matrix grow from 2560 to 4096 bytes.
// The kernels order their moves to avoid this, but only within one call.
// The exception is a matrix that is not transposed and has a multiple of 32
// cols: each group of 32 rows stays in the same bytes and is its own grid.
void iree_hexagon_hmx_pack_grid_in_place_f16(_Float16 *buffer, uint32_t rows,
                                             uint32_t cols, uint32_t flags);
void iree_hexagon_hmx_unpack_grid_in_place_f16(_Float16 *buffer, uint32_t rows,
                                               uint32_t cols);

// Pack can read, but not use, the rest of the aligned 128-byte blocks that hold
// the source rows.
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
