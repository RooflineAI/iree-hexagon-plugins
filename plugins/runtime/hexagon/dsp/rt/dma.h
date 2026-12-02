// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HEXAGON_DSP_RT_DMA_H
#define HEXAGON_DSP_RT_DMA_H

#include <stdbool.h>
#include <stdint.h>

// hexagon-mlir's 2-D DMA start (UserDMA/RuntimeDMA.cc, in C++, its address
// spaces and status enums: DDR 0, VTCM 1, and 0 for success).
uint32_t hexagon_runtime_dma2d_start(void *src, int src_space, void *dst,
                                     int dst_space, uint32_t width,
                                     uint32_t height, uint32_t src_stride,
                                     uint32_t dst_stride, bool bypass_src,
                                     bool bypass_dst, bool is_ordered,
                                     uint32_t cache_allocation_policy,
                                     int *status);

// hexagon-mlir's 1-D DMA start.
uint32_t hexagon_runtime_dma_start(void *src, int src_space, void *dst,
                                   int dst_space, uint32_t length,
                                   bool bypass_src, bool bypass_dst,
                                   int *status);

// hexagon_runtime_dma2d_start, for generated code where the compiler can't
// rule out a start beyond the descriptor's 16-bit fields, which
// UserDMA::copy2D issues a row at a time, waiting for each row but the last.
// Such a start goes as a 1-D transfer a row instead, linked, none waited for:
// its token is the last row's, which is done after the others. It adds 1 to
// the running dispatch's IREE_HEXAGON_DMA_SPLIT_STARTS
// (hexagon/dsp/slow_paths.h).
uint32_t hexagon_runtime_dma2d_start_counted(
    void *src, int src_space, void *dst, int dst_space, uint32_t width,
    uint32_t height, uint32_t src_stride, uint32_t dst_stride, bool bypass_src,
    bool bypass_dst, bool is_ordered, uint32_t cache_allocation_policy,
    int *status);

// The token of a transfer that is done: what hexagon_runtime_dma2d_start_now
// returns for a copy it made at once. UserDMA's tokens are a thread's
// wrapping count, and a wait reads only their index in its ring of a
// power-of-two capacity (hexagon-mlir's RingBuffer), so generated code masks
// real tokens with 0x7FFFFFFF, the same slot (hexagon_rt_dma_token), leaving
// HEXAGON_RT_DMA_DONE and HEXAGON_RT_DMA_ERROR disjoint from all real tokens.
#define HEXAGON_RT_DMA_DONE UINT32_MAX
#define HEXAGON_RT_DMA_ERROR (UINT32_MAX - 1u)

static inline uint32_t hexagon_rt_dma_token(uint32_t token) {
  return token & 0x7FFFFFFFu;
}

// hexagon_runtime_dma2d_start_counted for a copy its workgroup waits on at
// once, as a pack's staging of an activation a megakernel may keep in VTCM:
// where both ends lie in VTCM and the rows are whole aligned vectors, HVX
// makes the copy now, not queued behind the thread's earlier transfers, timed
// in the zone "dma_now", and the token is HEXAGON_RT_DMA_DONE; else the
// transfer is a DMA (one row a 1-D one), its token normalized
// (hexagon_rt_dma_token). No transfer still queued on the thread may read the
// destination or write the source: the copy goes ahead of them. Run on a
// thread with an HVX context.
uint32_t hexagon_runtime_dma2d_start_now(
    void *src, int src_space, void *dst, int dst_space, uint32_t width,
    uint32_t height, uint32_t src_stride, uint32_t dst_stride, bool bypass_src,
    bool bypass_dst, bool is_ordered, uint32_t cache_allocation_policy,
    int *status);

// hexagon_runtime_dma_wait for the tokens generated code holds: returns at
// once for HEXAGON_RT_DMA_DONE.
void hexagon_runtime_dma_finish(uint32_t token);

// Non-blocking completion check on the issuing thread: true for
// HEXAGON_RT_DMA_DONE or a completed transfer.
bool hexagon_runtime_dma_poll(uint32_t token);

#endif // HEXAGON_DSP_RT_DMA_H
