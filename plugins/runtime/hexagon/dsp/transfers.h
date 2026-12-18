// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HEXAGON_DSP_TRANSFERS_H
#define HEXAGON_DSP_TRANSFERS_H

#include <stdbool.h>
#include <stdint.h>

#include "hexagon/dsp/residency.h"
#include "hexagon/dsp/rt/profiler.h"

/**
 * Copies and fills of a command buffer, run by DMA without waiting.
 *
 * The master starts the DMA transfers of a copy or fill and goes on with the
 * next command. The commands up to the next barrier do not access the same
 * ranges, so the transfers are only waited for at the next barrier (or when
 * their buffers are needed to make room in the residency budget). Until then
 * the buffers they access stay acquired, so the residency cache neither unmaps
 * nor flushes them.
 *
 * - Copies of at least 1 KB go by DMA in chunks of up to the DMA's maximum
 *   length, smaller ones by memcpy.
 * - Fills of at least 4 KB store a seed of whole patterns and copy it to the
 *   rest of the range by DMA, smaller ones are stored directly. Fills that do
 *   not start at a multiple of the pattern length are stored byte by byte.
 *
 * The transfers go DDR to DDR through the cache, coherent with the cached
 * accesses of the commands around them (see cache_state.h). The thresholds
 * and their measurements are in transfers.c.
 */

/// DMA transfers started and not waited for yet, of one command buffer
/// execution. Used by the master only.
typedef struct hexagon_dsp_transfers_s {
  /// residency cache that holds the buffers of the transfers
  hexagon_dsp_residency_t *residency;
  /// profiler context if tracing is enabled, NULL otherwise
  hexagon_rt_prof_context_t *prof_context;
  /// Transfers complete in the order they were started, so waiting for the
  /// last one waits for all of them.
  bool pending;
  uint32_t last_token;
  /// file descriptors the pending transfers access, held until they are done
  /// so the residency cache neither unmaps nor flushes them meanwhile
  int *fds;
  uint32_t num_fds;
  uint32_t fds_capacity;
} hexagon_dsp_transfers_t;

/// Start without pending transfers.
void hexagon_dsp_transfers_init(hexagon_dsp_transfers_t *transfers,
                                hexagon_dsp_residency_t *residency,
                                hexagon_rt_prof_context_t *prof_context);

/// Wait for the pending transfers and free the bookkeeping.
void hexagon_dsp_transfers_deinit(hexagon_dsp_transfers_t *transfers);

/// Whether pending transfers hold buffers, which waiting would release.
static inline bool
hexagon_dsp_transfers_hold_buffers(const hexagon_dsp_transfers_t *transfers) {
  return transfers->num_fds > 0;
}

/**
 * @brief Wait until the DMA transfers of copies and fills are done and release
 *        the buffers they hold.
 * @param[in,out] transfers pending transfers
 *
 * The wait spins, taking issue slots from other threads, so a caller with
 * other work to wait for (dispatches in flight) waits for that first, when
 * the transfers are likely done.
 */
void hexagon_dsp_transfers_wait(hexagon_dsp_transfers_t *transfers);

/**
 * @brief Copy length bytes from src to dest, ranges that do not overlap.
 *        use DMA from HEXA_TRANSFERS_COPY_DMA_MIN_BYTES on,
 *        without waiting, otherwise with memcpy.
 * @param[in,out] transfers records the started transfers
 * @param[in] dest_fd, src_fd acquired buffers of dest and src: released, or
 *            held until hexagon_dsp_transfers_wait if transfers were
 *            started
 * @retval AEE_SUCCESS for success
 *
 * The transfers go DDR to DDR through the cache, coherent with the cached
 * accesses of the commands around them (see cache_state.h).
 * buffers held are put into fds for later release
 */
int hexagon_dsp_transfers_start_copy(hexagon_dsp_transfers_t *transfers,
                                     uint8_t *dest, int dest_fd,
                                     const uint8_t *src, int src_fd,
                                     uint64_t length);

/**
 * @brief Fill length bytes with a pattern of 1, 2 or 4 bytes: stores the first
 *        bytes (the seed) and copies them to the rest by DMA, without waiting.
 * @param[in,out] transfers records the started transfers
 * @param[in] fd acquired buffer of bytes: released, or held until
 *            hexagon_dsp_transfers_wait if transfers were started
 * @retval AEE_SUCCESS for success
 *
 * Any start address works: a fill that does not start at a multiple of
 * pattern_length stores the bytes up to the next multiple first, then fills
 * the rest as an aligned fill with the pattern rotated.
 * buffers held are put into fds for later release
 */
int hexagon_dsp_transfers_start_fill(hexagon_dsp_transfers_t *transfers,
                                     uint8_t *bytes, int fd, uint64_t length,
                                     const uint8_t *pattern,
                                     uint8_t pattern_length);

#endif // HEXAGON_DSP_TRANSFERS_H
