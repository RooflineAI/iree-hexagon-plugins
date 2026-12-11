// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HEXAGON_DSP_RESIDENCY_H
#define HEXAGON_DSP_RESIDENCY_H

#include <stdbool.h>
#include <stdint.h>

/**
 * Residency cache: maps RPCmem allocations into the DSP address space when
 * commands use them and keeps them mapped until the space is needed.
 *
 * The host registers every allocation once (FASTRPC_MAP_FD_DELAYED), which
 * does not use any DSP address space. Only about 3.75 GiB can be mapped at
 * once, and a mapping always covers the whole allocation, so the cache maps
 * whole allocations (HAP_mmap2) on first use and unmaps unused ones, least
 * recently used first, to stay below a budget.
 * The eviction mechanism is not aware of fragmentation and will evict more,
 * until it fits
 *
 * Unmapping frees the DSP addresses for another allocation, so an allocation
 * is flushed and invalidated from the data cache before it is unmapped
 * Therefore, no cache invalidation on mapping is needed
 *
 * Each RPC session owns one cache. The address space belongs to the DSP
 * process, which all sessions of a host process share, so the budgets of all
 * sessions together have to stay below what the DSP can map.
 */

/// A residency cache, see above.
typedef struct hexagon_dsp_residency_s hexagon_dsp_residency_t;

/// Create an empty cache. Its budget is 0 until set.
/// @retval AEE_SUCCESS for success, AEE_ENOMEMORY if out of memory
int hexagon_dsp_residency_create(hexagon_dsp_residency_t **out_residency);

/// Unmap all allocations and free the cache, e.g. when an RPC session closes.
/// Allocations still in use stay mapped (and are reported as an error).
void hexagon_dsp_residency_destroy(hexagon_dsp_residency_t *residency);

/// Set the max. bytes kept mapped.
/// @retval AEE_SUCCESS for success, AEE_EBADPARM for a budget of 0
int hexagon_dsp_residency_set_budget(hexagon_dsp_residency_t *residency,
                                     uint64_t budget_bytes);
uint64_t hexagon_dsp_residency_get_budget(hexagon_dsp_residency_t *residency);

/// Return the max. bytes kept mapped.
uint64_t hexagon_dsp_residency_get_budget(hexagon_dsp_residency_t *residency);

/// The allocations the caller will acquire, in order and repeating, as an
/// execution's paged constants: what to unmap is the allocation acquired again
/// last, which for a loop over more than fits maps the fewest.
typedef struct hexagon_dsp_residency_future_s {
  const int *fds;
  uint32_t count;
  /// position in fds of the next acquire after this one
  uint32_t next;
} hexagon_dsp_residency_future_t;

/**
 * @brief Map an allocation if not mapped yet and hold it mapped until
 *        hexagon_dsp_residency_release.
 * @param[in] fd file descriptor of the registered allocation
 * @param[in] alloc_size size of the whole allocation
 * @param[in] future what the caller acquires next, which picks the allocations
 *            to unmap for room; NULL unmaps the least recently used
 * @param[out] out_vaddr DSP address of the start of the allocation
 * @retval AEE_SUCCESS for success
 * @retval AEE_EWOULDBLOCK if it does not fit, even after unmapping all unused
 *         allocations; releasing allocations in use may make it fit
 */
int hexagon_dsp_residency_acquire(hexagon_dsp_residency_t *residency, int fd,
                                  uint64_t alloc_size,
                                  const hexagon_dsp_residency_future_t *future,
                                  uint8_t **out_vaddr);

/// Stop holding an allocation acquired with hexagon_dsp_residency_acquire. It
/// stays mapped until its address space is needed.
void hexagon_dsp_residency_release(hexagon_dsp_residency_t *residency, int fd);

/**
 * @brief Invalidate [offset, offset + length) of an allocation in the data
 *        cache, if it is mapped. An allocation that is not mapped has no cache
 *        lines, as it was flushed and invalidated when it was unmapped.
 * @param[in] fd file descriptor of the allocation
 * @param[in] offset start of the range within the allocation
 * @param[in] length length of the range
 * @param[in] flush flush the range before invalidating it
 * @retval AEE_SUCCESS for success
 */
int hexagon_dsp_residency_invalidate_if_mapped(
    hexagon_dsp_residency_t *residency, int fd, uint64_t offset,
    uint64_t length, bool flush);

/**
 * @brief Unmap an allocation the host is about to free (and deregister).
 * @param[in] fd file descriptor of the allocation
 * @param[out] out_in_use set if the allocation is still in use and was not
 *             unmapped; the host must not deregister it then
 */
void hexagon_dsp_residency_forget(hexagon_dsp_residency_t *residency, int fd,
                                  bool *out_in_use);

/// Ranges from this size on are cleaned by cleaning the whole data cache,
/// whose cost doesn't grow with the range: a range costs about 17 us a MB
/// (SmolLM2-135M's weights, OnePlus 13). At 4 MiB the whole cache still lost
/// (an attention's 4 MiB of inputs and output: 8 us before its dispatch,
/// 11 us after, 14 us in it, which starts from an empty cache); at 10 MiB it
/// saved 0.4 ms a call.
#define HEXAGON_DSP_WHOLE_CACHE_BYTES (8ull << 20)

/**
 * @brief Flush and/or invalidate [addr, addr + size) in the data cache, or the
 *        whole data cache from HEXAGON_DSP_WHOLE_CACHE_BYTES on. The whole
 *        cache is invalidated by flushing it too, which only writes back dirty
 *        lines early.
 * @retval AEE_SUCCESS for success
 */
int hexagon_dsp_cache_clean(const void *addr, uint64_t size, bool flush,
                            bool invalidate);

#endif // #ifndef HEXAGON_DSP_RESIDENCY_H
