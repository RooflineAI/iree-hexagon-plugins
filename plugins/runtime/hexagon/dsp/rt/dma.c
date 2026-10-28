// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/dsp/rt/dma.h"
#include "hexagon/dsp/rt/profiler.h"
#include "hexagon/dsp/slow_paths.h"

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
  hexagon_runtime_counter_add(IREE_HEXAGON_DMA_SPLIT_STARTS, 1u);
  const uint64_t start = hexagon_runtime_zone_begin();
  const uint32_t token = hexagon_runtime_dma2d_start(
      src, src_space, dst, dst_space, width, height, src_stride, dst_stride,
      bypass_src, bypass_dst, is_ordered, cache_allocation_policy, status);
  hexagon_runtime_zone_end(IREE_HEXAGON_DMA_SPLIT_WAIT, start);
  return token;
}
