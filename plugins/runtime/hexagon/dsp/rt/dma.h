// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HEXAGON_DSP_RT_DMA_H
#define HEXAGON_DSP_RT_DMA_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// C declarations of hexagon-mlir's UserDMA entry points (RuntimeDMA.h there
// is C++ only). Each thread has its own DMA queue: a token is only valid on
// the thread that started the transfer. Transfers of a thread complete in the
// order they were started, but a transfer may start before an earlier one is
// done. Addresses must fit in 32 bits.

// The same enums as hexagon::userdma's AddrSpace and DMAStatus, so they have
// the same size: the Hexagon ABI makes an enum as small as its values allow,
// one byte for these.
typedef enum {
  HEXAGON_RT_DMA_DDR = 0,
  HEXAGON_RT_DMA_VTCM = 1,
} hexagon_rt_dma_addr_space_t;

typedef enum {
  HEXAGON_RT_DMA_FAILURE = -1,
  HEXAGON_RT_DMA_SUCCESS = 0,
} hexagon_rt_dma_status_t;

// The largest length of a transfer (24 bits).
#define HEXAGON_RT_DMA_MAX_LENGTH 0xFFFFFFu

/// Start copying length bytes from src to dst. Blocks while the thread's
/// queue is full. Returns the token to wait for, *status is
/// HEXAGON_RT_DMA_SUCCESS if the transfer was started.
uint32_t
hexagon_runtime_dma_start(void *src, hexagon_rt_dma_addr_space_t src_space,
                          void *dst, hexagon_rt_dma_addr_space_t dst_space,
                          uint32_t length, bool bypass_src, bool bypass_dst,
                          hexagon_rt_dma_status_t *status);

/// Wait until the transfer of token is done; it must have been started on
/// this thread. The transfers this thread started before it are done then
/// too, so waiting for the last token waits for all of them.
void hexagon_runtime_dma_wait(uint32_t token);

#ifdef __cplusplus
}
#endif // __cplusplus

#endif // HEXAGON_DSP_RT_DMA_H
