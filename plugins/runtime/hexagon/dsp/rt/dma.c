// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/dsp/rt/dma.h"

#include <stddef.h>

#include "hexagon/dsp/rt/profiler.h"
#include "hexagon/dsp/rt/vtcm_partition.h"
#include "hexagon/dsp/rt/worker_team.h"
#include "hexagon/dsp/slow_paths.h"

// hexagon-mlir's RuntimeDMA.h declares these in C++.
extern void hexagon_runtime_dma_wait(uint32_t token);
extern bool hexagon_runtime_dma_done(uint32_t token);

// 128 bytes, one HVX vector.
typedef uint8_t hexagon_rt_vector __attribute__((__vector_size__(128)));

uint32_t hexagon_runtime_dma2d_start_now(
    void *src, int src_space, void *dst, int dst_space, uint32_t width,
    uint32_t height, uint32_t src_stride, uint32_t dst_stride, bool bypass_src,
    bool bypass_dst, bool is_ordered, uint32_t cache_allocation_policy,
    int *status) {
  *status = 0;
  if (width == 0 || height == 0)
    return HEXAGON_RT_DMA_DONE;
  // A copy onto itself: a merged dispatch keeps the value where it goes.
  if (src == dst && (height == 1 || src_stride == dst_stride))
    return HEXAGON_RT_DMA_DONE;
  // Rows of whole aligned vectors, as a pack's blocks of K are, whose both
  // ends lie in VTCM: copied now.
  size_t src_span = (size_t)(height - 1) * src_stride + width;
  size_t dst_span = (size_t)(height - 1) * dst_stride + width;
  bool vectors = (((uintptr_t)src | (uintptr_t)dst | src_stride | dst_stride |
                   width) &
                  (sizeof(hexagon_rt_vector) - 1)) == 0;
  // Only use HVX copy on team worker threads, which hold an HVX context.
  // The master thread (e.g. ring_prepare) must never execute HVX instructions
  // while the team's workers hold all HVX contexts, or QuRT will context-switch
  // an active worker's HVX unit.
  if (vectors && hexagon_rt_is_worker_thread() &&
      hexagon_rt_vtcm_contains(src, src_span) &&
      hexagon_rt_vtcm_contains(dst, dst_span)) {
    uint64_t began = hexagon_runtime_zone_begin();
    for (uint32_t row = 0; row < height; ++row) {
      const hexagon_rt_vector *s =
          (const hexagon_rt_vector *)((uint8_t *)src + (size_t)row * src_stride);
      hexagon_rt_vector *d =
          (hexagon_rt_vector *)((uint8_t *)dst + (size_t)row * dst_stride);
      for (uint32_t i = 0; i < width / sizeof(hexagon_rt_vector); ++i)
        d[i] = s[i];
    }
    hexagon_runtime_zone_end("dma_now", began);
    return HEXAGON_RT_DMA_DONE;
  }
  // A row of any length is one 1-D transfer, not a split 2-D one.
  uint32_t token =
      height == 1
          ? hexagon_runtime_dma_start(src, src_space, dst, dst_space, width,
                                      bypass_src, bypass_dst, status)
          : hexagon_runtime_dma2d_start_counted(
                src, src_space, dst, dst_space, width, height, src_stride,
                dst_stride, bypass_src, bypass_dst, is_ordered,
                cache_allocation_policy, status);
  if (*status)
    return HEXAGON_RT_DMA_ERROR;
  return hexagon_rt_dma_token(token);
}

void hexagon_runtime_dma_finish(uint32_t token) {
  if (token != HEXAGON_RT_DMA_DONE && token != HEXAGON_RT_DMA_ERROR) {
    uint64_t began = hexagon_rt_timeline_now();
    hexagon_runtime_dma_wait(token);
    hexagon_rt_team_event(HEXAGON_RT_EVENT_DMA_SYNC, UINT32_MAX, began,
                          hexagon_rt_timeline_now());
  }
}

bool hexagon_runtime_dma_poll(uint32_t token) {
  return token == HEXAGON_RT_DMA_DONE || token == HEXAGON_RT_DMA_ERROR ||
         hexagon_runtime_dma_done(token);
}

uint32_t hexagon_runtime_dma2d_start_counted(
    void *src, int src_space, void *dst, int dst_space, uint32_t width,
    uint32_t height, uint32_t src_stride, uint32_t dst_stride, bool bypass_src,
    bool bypass_dst, bool is_ordered, uint32_t cache_allocation_policy,
    int *status) {
  if (iree_hexagon_dma2d_fits(width, height, src_stride, dst_stride)) {
    return hexagon_runtime_dma2d_start(
        src, src_space, dst, dst_space, width, height, src_stride, dst_stride,
        bypass_src, bypass_dst, is_ordered, cache_allocation_policy, status);
  }
  // A transfer a row, linked in order, so that the last one's token stands
  // for them all: UserDMA::copy2D waits for each row before it starts the
  // next, which a matmul's block of HMX's grid, a run of tiles a column tile
  // 1 MB apart, spent a third of its time in. A full descriptor ring blocks a
  // start until its oldest transfer is done.
  hexagon_runtime_counter_add(IREE_HEXAGON_DMA_SPLIT_STARTS, 1u);
  uint32_t token = 0;
  uint32_t prev_token = 0;
  *status = 0;
  for (uint32_t row = 0; row < height; ++row) {
    token = hexagon_runtime_dma_start(
        (uint8_t *)src + (size_t)row * src_stride, src_space,
        (uint8_t *)dst + (size_t)row * dst_stride, dst_space, width, bypass_src,
        bypass_dst, status);
    if (*status) {
      if (row > 0)
        hexagon_runtime_dma_wait(prev_token);
      return 0;
    }
    prev_token = token;
  }
  return token;
}
