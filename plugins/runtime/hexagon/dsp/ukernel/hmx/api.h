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

// Clears the hardware accumulator.
void iree_hexagon_hmx_acc_clear_f16(void);

// Aligned pack loads can fetch 64 extra bytes from the following row.
// Packs a batch of f16 matrices, zero-filling padding. SOURCE_TRANSPOSED
// selects a source stored as [cols][rows].
void iree_hexagon_hmx_pack_f16_batch(
    _Float16 *dest, const _Float16 *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t source_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t flags);

// Widens each f16 read-out to f32 and accumulates or overwrites the valid
// destination elements according to mode.
void iree_hexagon_hmx_unpack_f16_to_f32_batch(
    float *dest, const _Float16 *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t dest_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t mode);

// Unpacks each f16 read-out into an f16 matrix, accumulating or overwriting
// the valid destination elements according to mode.
void iree_hexagon_hmx_unpack_f16_to_f16_batch(
    _Float16 *dest, const _Float16 *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t dest_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t mode);

// Packs one row-major matrix.
void iree_hexagon_hmx_pack_f16(_Float16 *dest, const _Float16 *source,
                               uint32_t source_stride, uint32_t actual_rows,
                               uint32_t actual_cols, uint32_t row_tiles,
                               uint32_t col_tiles);

// Packs one matrix stored in transposed order.
void iree_hexagon_hmx_pack_transposed_f16(
    _Float16 *dest, const _Float16 *source, uint32_t source_stride,
    uint32_t actual_interleave, uint32_t actual_other,
    uint32_t interleave_tiles, uint32_t other_tiles);

// Widens one f16 grid and adds it to an f32 destination.
void iree_hexagon_hmx_unpack_acc_f16_to_f32(float *dest, const _Float16 *source,
                                            uint32_t dest_stride,
                                            uint32_t actual_rows,
                                            uint32_t actual_cols,
                                            uint32_t row_tiles,
                                            uint32_t col_tiles);

// Adds one f16 grid to an f16 destination.
void iree_hexagon_hmx_unpack_acc_f16_to_f16(
    _Float16 *dest, const _Float16 *source, uint32_t dest_stride,
    uint32_t actual_rows, uint32_t actual_cols, uint32_t row_tiles,
    uint32_t col_tiles);

// Issues one 32x32x32 f16 HMX multiply-accumulate.
void iree_hexagon_hmx_mma_f16(const _Float16 *activation,
                              const _Float16 *weight);

// Reads the hardware accumulator into one packed f16 tile. No intentionally
// large stack allocation is used; compiler-generated spills are not included.
void iree_hexagon_hmx_acc_read_f16(_Float16 *output);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_API_H_
