// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/dsp/transfers.h"

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "hexagon/arm_dsp/profiler.h"
#include "hexagon/dsp/rt/dma.h"

/// Copies of at least this many bytes go by DMA. Tuned on an SM8750 (cDSP v79,
/// LPDDR5X at up to 4761 MHz; measured on a OnePlus 13): starting a transfer
/// costs the master about 60 ns, memcpy takes 190 ns for 1 KB with the cache
/// warm (the master holds no HVX context, its memcpy reaches about 1.9 GB/s),
/// and from 1 KB the transfer is done sooner too.
#define HEXA_TRANSFERS_COPY_DMA_MIN_BYTES 1024u
/// The most bytes of one transfer: HEXAGON_RT_DMA_MAX_LENGTH rounded down to
/// whole cache lines, so each transfer of a range starts at the same offset in
/// a line as the range. Splitting a 16 MB copy into 256 KB to 8 MB transfers
/// made no difference on the SM8750.
#define HEXA_TRANSFERS_DMA_CHUNK_BYTES (HEXAGON_RT_DMA_MAX_LENGTH & ~63u)
/// Fills of at least this many bytes go by DMA. Tuned on the SM8750: 4 KB
/// take the master 560 ns by DMA and 710 ns by 8-byte stores, 2 KB 490 and
/// 470 ns.
#define HEXA_TRANSFERS_FILL_DMA_MIN_BYTES 4096u
/// The most transfers of a fill of up to (HEXA_TRANSFERS_FILL_MAX_ROWS + 1)
/// times HEXA_TRANSFERS_DMA_CHUNK_BYTES: half the DMA queue, more would block
/// the master when the queue is full. Tuned on the SM8750: a 16 MB fill took
/// the master 37 us with 64 rows, 63 us with 32.
#define HEXA_TRANSFERS_FILL_MAX_ROWS 64u

void hexagon_dsp_transfers_wait(hexagon_dsp_transfers_t *transfers) {
  if (transfers->pending) {
    hexagon_rt_prof_record_t *prof_record = profiler_measurement_start(
        transfers->prof_context, TRANSFER_WAIT, NULL);
    hexagon_runtime_dma_wait(transfers->last_token);
    profiler_measurement_finish_and_record(prof_record);
    transfers->pending = false;

    for (uint32_t idx = 0; idx < transfers->num_fds; ++idx) {
      hexagon_dsp_residency_release(transfers->residency, transfers->fds[idx]);
    }
    transfers->num_fds = 0;
  }
}

/**
 * @brief Make room for count more buffers held for transfers, before starting
 *        them.
 * @param[in,out] transfers pending transfers
 * @param[in] count buffers to hold, at most 16
 * @retval AEE_ENOMEMORY if there is no memory for them
 */
static int hexa_transfers_reserve_fds(hexagon_dsp_transfers_t *transfers,
                                      uint32_t count) {
  if (transfers->num_fds + count <= transfers->fds_capacity) {
    return AEE_SUCCESS;
  }
  // grow, 16 as default len on 1st use
  uint32_t capacity =
      transfers->fds_capacity ? 2 * transfers->fds_capacity : 16;
  int *fds = (int *)realloc(transfers->fds, capacity * sizeof(*fds));
  if (!fds) {
    FARF(ERROR,
         "HEXAGON-RUNTIME-ERROR: no memory to hold the buffers of %u "
         "transfers",
         (unsigned)(transfers->num_fds + count));
    return AEE_ENOMEMORY;
  }
  transfers->fds = fds;
  transfers->fds_capacity = capacity;
  return AEE_SUCCESS;
}

/**
 * @brief Keep the acquired buffer fd until the pending transfers are done,
 *        instead of releasing it.
 * @param[in,out] transfers with room for fd (see
 *                hexa_transfers_reserve_fds)
 * @param[in] fd acquired buffer the pending transfers access
 */
static void hexa_transfers_hold(hexagon_dsp_transfers_t *transfers, int fd) {
  assert(transfers->pending && transfers->num_fds < transfers->fds_capacity);
  transfers->fds[transfers->num_fds++] = fd;
}

/// Record a started transfer: the last one is done once all are.
static void hexa_transfers_add(hexagon_dsp_transfers_t *transfers,
                               uint32_t token) {
  transfers->last_token = token;
  transfers->pending = true;
}

int hexagon_dsp_transfers_start_copy(hexagon_dsp_transfers_t *transfers,
                                     uint8_t *dest, int dest_fd,
                                     const uint8_t *src, int src_fd,
                                     uint64_t length) {
  if (length < HEXA_TRANSFERS_COPY_DMA_MIN_BYTES) {
    memcpy(dest, src, length);
    hexagon_dsp_residency_release(transfers->residency, dest_fd);
    hexagon_dsp_residency_release(transfers->residency, src_fd);
    return AEE_SUCCESS;
  }
  int err = hexa_transfers_reserve_fds(transfers, 2);
  if (err != AEE_SUCCESS) {
    hexagon_dsp_residency_release(transfers->residency, dest_fd);
    hexagon_dsp_residency_release(transfers->residency, src_fd);
    return err;
  }
  while (length > 0) {
    uint32_t bytes = length < HEXA_TRANSFERS_DMA_CHUNK_BYTES
                         ? (uint32_t)length
                         : HEXA_TRANSFERS_DMA_CHUNK_BYTES;
    hexagon_rt_dma_status_t status = HEXAGON_RT_DMA_FAILURE;
    uint32_t token = hexagon_runtime_dma_start(
        (void *)src, HEXAGON_RT_DMA_DDR, dest, HEXAGON_RT_DMA_DDR, bytes,
        /*bypass_src=*/false, /*bypass_dst=*/false, &status);
    if (status != HEXAGON_RT_DMA_SUCCESS) {
      // full queue will block the start call instead of failing, so failing is
      // a real error
      // only for addresses or lengths it cannot take: wait for the transfers
      // started, then release the buffers
      FARF(ERROR, "HEXAGON-RUNTIME-ERROR: could not start the DMA of a copy");
      hexagon_dsp_transfers_wait(transfers);
      hexagon_dsp_residency_release(transfers->residency, dest_fd);
      hexagon_dsp_residency_release(transfers->residency, src_fd);
      return AEE_EFAILED;
    }
    hexa_transfers_add(transfers, token);
    dest += bytes;
    src += bytes;
    length -= bytes;
  }
  hexa_transfers_hold(transfers, src_fd);
  hexa_transfers_hold(transfers, dest_fd);
  return AEE_SUCCESS;
}

/**
 * @brief Store length bytes of a pattern of 1, 2 or 4 bytes repeated, starting
 *        with its first byte at an address that is a multiple of
 *        pattern_length.
 *
 * The pattern fits into a word of eight bytes a whole number of times, and at
 * every address that is a multiple of eight, the pattern starts over, as at
 * bytes. The aligned middle is stored a word at a time, the bytes before and
 * after it one at a time, all taken from that word.
 */
static void hexa_transfers_store_pattern(uint8_t *bytes, uint64_t length,
                                         const uint8_t *pattern,
                                         uint8_t pattern_length) {
  // pattern_length is a power of two: k & (pattern_length - 1) is
  // k % pattern_length without the division
  const uint64_t phase_mask = pattern_length - 1u;
  assert(((uintptr_t)bytes & phase_mask) == 0);
  // byte k is the one at offset k from bytes, and at offset k + 8 n
  uint64_t word = 0;
  for (uint32_t k = 0; k < 8; ++k) {
    word |= (uint64_t)pattern[k & phase_mask] << (8 * k);
  }
  uint64_t i = 0;
  // peel
  for (; i < length && ((uintptr_t)(bytes + i) & 7) != 0; ++i) {
    bytes[i] = (uint8_t)(word >> (8 * i));
  }
  // aligned: full word store
  for (; i + 8 <= length; i += 8) {
    *(uint64_t *)(bytes + i) = word;
  }
  // remainder
  for (; i < length; ++i) {
    bytes[i] = (uint8_t)(word >> (8 * (i & 7)));
  }
}

/**
 * @brief Store length bytes of a pattern of 1, 2 or 4 bytes repeated, one byte
 *        at a time, starting at any address.
 *
 * Slow, but works for fills with any alignment, which
 * hexa_transfers_store_pattern does not handle.
 *  Buffers allocated by the compiler are aligned, so
 * this is a rare path.
 */
static void hexa_transfers_store_pattern_unaligned(uint8_t *bytes,
                                                   uint64_t length,
                                                   const uint8_t *pattern,
                                                   uint8_t pattern_length) {
  uint8_t p = 0;
  for (uint64_t i = 0; i < length; ++i) {
    bytes[i] = pattern[p];
    ++p;
    if (p >= pattern_length) {
      p = 0;
    }
  }
}

/**
 * @brief Bytes of the seed of a DMA fill of length bytes: a whole number of
 *        patterns, of at least length / (HEXA_TRANSFERS_FILL_MAX_ROWS + 1)
 *        bytes, else about sqrt(1024 * length).
 *
 * The master stores the seed at about 0.12 ns a byte and starts a transfer per
 * row at 60 to 120 ns, so a seed of sqrt(1024 * length) bytes takes it the
 * least time. Tuned on the SM8750: the power of two below that came within
 * 6% of the best seed for fills of 4 KB to 16 MB.
 */
static uint64_t hexa_transfers_fill_get_seed_len(uint64_t length,
                                                 uint8_t pattern_length) {
  const uint32_t log2_length = 64u - (uint32_t)__builtin_clzll(length - 1);
  // a power of two of at least 2 KB, a whole number of patterns
  uint64_t seed = (uint64_t)1 << ((log2_length + 10) / 2);
  const uint64_t min_seed = (length + HEXA_TRANSFERS_FILL_MAX_ROWS) /
                            (HEXA_TRANSFERS_FILL_MAX_ROWS + 1);
  if (seed < min_seed) {
    // rounded up to whole patterns, pattern_length is a power of two
    seed = (min_seed + pattern_length - 1u) & ~(uint64_t)(pattern_length - 1u);
  }
  if (seed > HEXA_TRANSFERS_DMA_CHUNK_BYTES) {
    // more rows, a transfer holds at most HEXA_TRANSFERS_DMA_CHUNK_BYTES, whole
    // cache lines and thus patterns
    seed = HEXA_TRANSFERS_DMA_CHUNK_BYTES;
  }
  return seed;
}

int hexagon_dsp_transfers_start_fill(hexagon_dsp_transfers_t *transfers,
                                     uint8_t *bytes, int fd, uint64_t length,
                                     const uint8_t *pattern,
                                     uint8_t pattern_length) {
  // a fill that does not start at a multiple of the pattern length (a subspan
  // at an odd offset) is stored byte by byte, without DMA
  if (((uintptr_t)bytes & (pattern_length - 1u)) != 0) {
    hexa_transfers_store_pattern_unaligned(bytes, length, pattern,
                                           pattern_length);
    hexagon_dsp_residency_release(transfers->residency, fd);
    return AEE_SUCCESS;
  }
  if (length < HEXA_TRANSFERS_FILL_DMA_MIN_BYTES) {
    hexa_transfers_store_pattern(bytes, length, pattern, pattern_length);
    hexagon_dsp_residency_release(transfers->residency, fd);
    return AEE_SUCCESS;
  }
  int err = hexa_transfers_reserve_fds(transfers, 1);
  if (err != AEE_SUCCESS) {
    hexagon_dsp_residency_release(transfers->residency, fd);
    return err;
  }
  // store seed
  const uint64_t seed_len =
      hexa_transfers_fill_get_seed_len(length, pattern_length);
  hexa_transfers_store_pattern(bytes, seed_len, pattern, pattern_length);
  // fill the rest by copying the seed via dma
  uint64_t done = seed_len;
  while (done < length) {
    uint32_t row =
        (uint32_t)(length - done < seed_len ? length - done : seed_len);
    hexagon_rt_dma_status_t status = HEXAGON_RT_DMA_FAILURE;
    uint32_t token = hexagon_runtime_dma_start(
        bytes, HEXAGON_RT_DMA_DDR, bytes + done, HEXAGON_RT_DMA_DDR, row,
        /*bypass_src=*/false, /*bypass_dst=*/false, &status);
    if (status != HEXAGON_RT_DMA_SUCCESS) {
      // full queue will block the dma start call, so an error is a real error
      FARF(ERROR, "HEXAGON-RUNTIME-ERROR: could not start the DMA of a fill");
      hexagon_dsp_transfers_wait(transfers);
      hexagon_dsp_residency_release(transfers->residency, fd);
      return AEE_EFAILED;
    }
    hexa_transfers_add(transfers, token);
    done += row;
  }
  hexa_transfers_hold(transfers, fd);
  return AEE_SUCCESS;
}

void hexagon_dsp_transfers_init(hexagon_dsp_transfers_t *transfers,
                                hexagon_dsp_residency_t *residency,
                                hexagon_rt_prof_context_t *prof_context) {
  *transfers = (hexagon_dsp_transfers_t){
      .residency = residency,
      .prof_context = prof_context,
      .pending = false,
      .last_token = 0,
      .fds = NULL,
      .num_fds = 0,
      .fds_capacity = 0,
  };
}

void hexagon_dsp_transfers_deinit(hexagon_dsp_transfers_t *transfers) {
  hexagon_dsp_transfers_wait(transfers);
  free(transfers->fds);
  transfers->fds = NULL;
  transfers->fds_capacity = 0;
}
