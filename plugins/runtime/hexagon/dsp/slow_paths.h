// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The tests that send a DSP kernel to its slow path, and the counters that
// count it there. The DSP evaluates them at run time; a compiler evaluates
// them where their operands are static, so they hold no Hexagon code.

#ifndef HEXAGON_DSP_SLOW_PATHS_H
#define HEXAGON_DSP_SLOW_PATHS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// The running dispatch's counters of slow paths, requested by these names as
// profile zones are.
// The tiles an HMX pack or unpack moved element by element.
#define IREE_HEXAGON_HMX_SCALAR_TILES "hmx_scalar_tiles"
// The 2-D DMA starts issued a row at a time.
#define IREE_HEXAGON_DMA_SPLIT_STARTS "dma_split_starts"
// The DSP timer ticks those starts waited for their rows.
#define IREE_HEXAGON_DMA_SPLIT_WAIT "dma_split_wait"

// The alignment of an HMX pack's f16 source rows (half a vector) and of an
// unpack's f32 destination rows (a vector).
#define IREE_HEXAGON_HMX_PACK_ALIGNMENT 64u
#define IREE_HEXAGON_HMX_UNPACK_F32_ALIGNMENT 128u

// Whether rows `stride` elements apart, the first at address `first`, all
// start at a multiple of `bytes`, as HVX's aligned loads and stores of them
// need: rows whole 32-element vectors apart, the first aligned. A
// convolution's tap view of its filter may start between such addresses.
static inline int iree_hexagon_hmx_rows_aligned(uintptr_t first,
                                                uint32_t stride,
                                                uint32_t bytes) {
  return (stride % 32u) == 0u && (first % bytes) == 0u;
}

// A 2-D DMA descriptor's fields of 16 bits: a start exceeding one is issued a
// row at a time, each row but the last waited for (UserDMA::copy2D's
// kDesc2DFieldMax, from the hexagon-mlir fork's "Fall back to row-wise DMA
// when 2D fields overflow").
#define IREE_HEXAGON_DMA2D_FIELD_MAX 0xFFFFu

// Whether a 2-D DMA start fits its descriptor's fields.
static inline int iree_hexagon_dma2d_fits(uint32_t width, uint32_t height,
                                          uint32_t src_stride,
                                          uint32_t dst_stride) {
  return width <= IREE_HEXAGON_DMA2D_FIELD_MAX &&
         height <= IREE_HEXAGON_DMA2D_FIELD_MAX &&
         src_stride <= IREE_HEXAGON_DMA2D_FIELD_MAX &&
         dst_stride <= IREE_HEXAGON_DMA2D_FIELD_MAX;
}

// Adds `value` to the running dispatch's counter `name`, when a profile
// requests it (rt/profiler.c). A module that links the kernels without the
// runtime defines its own.
void hexagon_runtime_counter_add(const char *name, uint64_t value);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // HEXAGON_DSP_SLOW_PATHS_H
