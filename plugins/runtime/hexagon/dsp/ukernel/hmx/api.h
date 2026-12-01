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

// Buffers must reside in VTCM. Packed tile grids, accumulator read-out tiles
// and the config are 2048-byte aligned. Row-major buffers (pack sources,
// unpack destinations) only need the alignment of their element type: rows at
// any address are read and written with vector loads and masked vector stores
// that touch only the 128-byte blocks holding their elements. Strides are in
// elements. The compiler checks every call against the contracts in
// hexagon/CodeGen/IR/HmxContracts.h.

// Initializes the 256-byte accumulator-read bias block. No intentionally large
// stack allocation is used; compiler-generated spills are not included.
void iree_hexagon_hmx_acc_setup_read_f16(uint8_t *config);

// Clears the hardware accumulator. No intentionally large stack allocation is
// used; compiler-generated spills are not included.
void iree_hexagon_hmx_acc_clear_f16(void);

// Packs `batch_count` row-major f16 matrices of `actual_rows` x `actual_cols`
// into grids of `row_tiles` x `col_tiles` HMX tiles, zero-filling the parts of
// the grid outside the matrix. Rows are the interleaved axis:
//   tile[p, c, s] = matrix[32 * row_tile + 2p + s, 32 * col_tile + c].
// Batch b reads `source + b * source_batch_stride` (row stride
// `source_stride`) and writes `dest + b * dest_batch_stride`. `flags` are
// IREE_HEXAGON_HMX_PACK_* bits: a transposed source ([cols][rows], row stride
// between its cols) and the column-major tile grid. No stack scratch.
void iree_hexagon_hmx_pack_f16_batch(
    _Float16 *dest, const _Float16 *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t source_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t flags);

// Unpacks `batch_count` grids of `row_tiles` x `col_tiles` f16 read-out tiles
// into row-major destinations of `actual_rows` x `actual_cols`, writing only
// those elements. Batch b reads `source + b * source_batch_stride` and writes
// `dest + b * dest_batch_stride` (row stride `dest_stride`). `mode` is
// IREE_HEXAGON_HMX_UNPACK_ACCUMULATE (dest += read-out) or
// IREE_HEXAGON_HMX_UNPACK_OVERWRITE (dest = read-out, dest not read). The f32
// destination widens the read-out; the f16 one stores it as is. No stack
// scratch.
void iree_hexagon_hmx_unpack_f16_to_f32_batch(
    float *dest, const _Float16 *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t dest_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t mode);
void iree_hexagon_hmx_unpack_f16_to_f16_batch(
    _Float16 *dest, const _Float16 *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t dest_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t mode);

// Single-matrix entry points the compiler calls today. Each is the batch
// kernel above with one batch: pack_f16 without flags, pack_transposed_f16
// with IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED (rows = interleave, cols =
// other), and the unpacks in accumulate mode.
void iree_hexagon_hmx_pack_f16(_Float16 *dest, const _Float16 *source,
                               uint32_t source_stride, uint32_t actual_rows,
                               uint32_t actual_cols, uint32_t row_tiles,
                               uint32_t col_tiles);
void iree_hexagon_hmx_pack_transposed_f16(
    _Float16 *dest, const _Float16 *source, uint32_t source_stride,
    uint32_t actual_interleave, uint32_t actual_other,
    uint32_t interleave_tiles, uint32_t other_tiles);
void iree_hexagon_hmx_unpack_acc_f16_to_f32(float *dest, const _Float16 *source,
                                            uint32_t dest_stride,
                                            uint32_t actual_rows,
                                            uint32_t actual_cols,
                                            uint32_t row_tiles,
                                            uint32_t col_tiles);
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

#ifdef __cplusplus
} // extern "C"
#endif

#endif // IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_API_H_
