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

#endif // HEXAGON_DSP_RT_DMA_H
