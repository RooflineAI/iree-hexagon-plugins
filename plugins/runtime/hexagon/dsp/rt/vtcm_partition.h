// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HEXAGON_DSP_RT_VTCM_PARTITION_H
#define HEXAGON_DSP_RT_VTCM_PARTITION_H

#include "hexagon/dsp/rt/executable_library.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

struct hexagon_rt_worker_s;
struct hexagon_rt_team_task_s;

/**
 * @brief Contiguous piece of VTCM the runtime carves out of the global VTCM
 *        pool for a single dispatch.
 *
 * A dispatch only allocates VTCM from its own partition, so dispatches never
 * share (and fragment) the global pool. Allocations are bumped from the two
 * ends of the partition and never freed individually: the runtime empties the
 * partition before each workgroup and returns it to the global pool once the
 * dispatch is done. Running out of space means a workgroup uses more VTCM than
 * the dispatch declared, which aborts.
 */
typedef struct hexagon_rt_vtcm_partition_s {
  /// start of the partition, NULL if size is 0
  char *base;
  /// size of the partition in bytes
  size_t size;
  /// bytes taken from the global pool from base on, at least size: a
  /// partition carved out of a spare block keeps the whole block
  size_t pool_bytes;
  /// bytes handed out from the front (2 KiB granularity), including padding
  size_t front;
  /// bytes handed out from the back (128 byte granularity), including padding
  size_t back;
  /// name of the owning dispatch, for diagnostics only
  const char *dispatch_name;
  // Dispatch-shared storage, retained when a worker takes its private slice.
  char *shared_base;
  size_t shared_size;
  char *persistent_base;
  size_t persistent_size;
  /// Master-ring weight slot for the current workgroup (NULL off the ring).
  char *input_base;
  size_t input_size;
  /// Owning team task when running on the worker team or master ring.
  struct hexagon_rt_team_task_s *task;
  /// the team worker running the workgroup, NULL off the team: the workgroup
  /// runtime calls find their worker here (worker_team.h), not in QuRT's TLS
  struct hexagon_rt_worker_s *worker;
} hexagon_rt_vtcm_partition_t;

/**
 * @brief A block of VTCM a released partition leaves for the next one.
 *
 * VtcmPool's allocate and free cost microseconds each, which dispatches that
 * run for microseconds feel. A scheduler keeps the largest released block as
 * its spare and carves the next partition that fits out of it; a partition
 * that does not fit first returns the spare to the pool. The scheduler frees
 * the spare once it is done, so VTCM outside its run stays as it was.
 */
typedef struct hexagon_rt_vtcm_spare_s {
  /// start of the block, NULL if there is none
  char *base;
  /// size of the block in bytes
  size_t size;
} hexagon_rt_vtcm_spare_t;

/// Requests all of the global VTCM pool in hexagon_rt_acquire_vtcm_partition.
#define HEXAGON_RT_VTCM_PARTITION_ALL SIZE_MAX

/**
 * @brief Carve a dispatch's partition out of the global VTCM pool.
 *
 * Must only be called by the thread that owns the global pool. Aborts if the
 * pool has no contiguous free block of the requested size.
 * @param[in] nbytes size of the partition in bytes, rounded up to 2 KiB;
 *                   HEXAGON_RT_VTCM_PARTITION_ALL for all of the pool. A size
 *                   of 0 leaves the pool untouched and yields an empty
 *                   partition.
 * @param[in] dispatch_name name of the owning dispatch for diagnostics, may be
 *                          NULL
 * @param[out] out_partition partition to initialize
 */
void hexagon_rt_acquire_vtcm_partition(
    size_t nbytes, const char *dispatch_name,
    hexagon_rt_vtcm_partition_t *out_partition);

/**
 * @brief Like hexagon_rt_acquire_vtcm_partition, but fails instead of aborting
 *        if the pool has no contiguous free block of the requested size.
 *
 * Must only be called by the thread that owns the global pool.
 * @param[in] nbytes see hexagon_rt_acquire_vtcm_partition
 * @param[in] dispatch_name see hexagon_rt_acquire_vtcm_partition
 * @param[in,out] spare block to carve the partition out of if it fits, which
 *                      empties it; else returned to the pool before trying it
 * @param[out] out_partition partition to initialize; on failure base is NULL
 *                           and size holds the (rounded) size that did not fit
 * @return true if the partition was acquired
 */
bool hexagon_rt_try_acquire_vtcm_partition(
    size_t nbytes, const char *dispatch_name, hexagon_rt_vtcm_spare_t *spare,
    hexagon_rt_vtcm_partition_t *out_partition);

/**
 * @brief Size of the global VTCM pool in bytes, i.e. the size of a
 *        HEXAGON_RT_VTCM_PARTITION_ALL partition.
 *
 * Must only be called by the thread that owns the global pool. The first call
 * makes the calling thread the owner of the pool (and of the HMX lock).
 */
size_t hexagon_rt_vtcm_pool_size(void);

/**
 * @brief Whether `bytes` from `ptr` on lie in the global VTCM pool.
 *
 * Any thread may call it once the pool's owner acquired the pool: it reads
 * only the pool's base and size.
 */
bool hexagon_rt_vtcm_contains(const void *ptr, size_t bytes);

/**
 * @brief Return a partition to the global VTCM pool, or keep its block as the
 *        spare if it is larger than the spare, which then goes to the pool.
 *
 * Must only be called by the thread that owns the global pool.
 * @param[in,out] spare the scheduler's spare, may be NULL to always return
 *                      the partition to the pool
 * @param[in,out] partition partition from hexagon_rt_acquire_vtcm_partition,
 *                empty afterwards
 */
void hexagon_rt_release_vtcm_partition(hexagon_rt_vtcm_spare_t *spare,
                                       hexagon_rt_vtcm_partition_t *partition);

/**
 * @brief Return a spare to the global VTCM pool.
 *
 * Must only be called by the thread that owns the global pool.
 * @param[in,out] spare spare to free, empty afterwards
 */
void hexagon_rt_free_vtcm_spare(hexagon_rt_vtcm_spare_t *spare);

/**
 * @brief Free all allocations of a partition at once.
 *
 * The partition keeps its VTCM, but has nothing allocated afterwards except
 * its persistent storage and the shared storage before it, which outlive a
 * workgroup.
 * @param[in,out] partition partition to empty
 */
void hexagon_rt_vtcm_partition_reset(hexagon_rt_vtcm_partition_t *partition);

/**
 * @brief Allocate VTCM from a partition.
 *
 * Requests aligned to at least 2 KiB are rounded up to 2 KiB and taken from
 * the front, all others are rounded up to 128 bytes and taken from the back.
 * Each allocation takes at most its rounded size plus its alignment minus the
 * granularity of its end, i.e. at most align_up(nbytes, 128) + alignment - 128
 * from the back and align_up(nbytes, 2048) + alignment - 2048 from the front.
 * Aborts if the partition cannot accommodate the new allocation anymore
 * @param[in,out] partition partition to allocate from
 * @param[in] nbytes size of the memory to allocate in bytes
 * @param[in] alignment required alignment in bytes, a power of two; values
 *                      below 128 (including 0) are raised to 128
 * @return pointer to allocated memory, NULL if nbytes == 0, aborts if out of
 * mem
 */
void *hexagon_rt_vtcm_partition_alloc(hexagon_rt_vtcm_partition_t *partition,
                                      size_t nbytes, uint64_t alignment);

/**
 * @brief Runtime entry point for VTCM allocations issued by generated code.
 * Overload of hexagon_rt_vtcm_partition_alloc, takes the workgroup state
 * instead of the hexagon_rt_vtcm_partition_t* directly. Results in easier
 * codegen
 */
void *hexagon_runtime_vtcm_alloc(
    const hexagon_executable_workgroup_state_t *workgroup_state, size_t nbytes,
    uint64_t alignment);

// A fixed view of dispatch-shared storage. The compiler reserves the largest
// offset + nbytes in dispatch resources. Repeated calls return the same bytes;
// synchronization and disjoint writes are the generated program's
// responsibility. Offsets must be aligned to 128 bytes; the region's base is 2
// KiB aligned.
void *hexagon_runtime_vtcm_shared(
    const hexagon_executable_workgroup_state_t *workgroup_state, size_t offset,
    size_t nbytes);

// Fixed per-worker storage, surviving allocation resets between entry calls.
void *hexagon_runtime_vtcm_persistent(
    const hexagon_executable_workgroup_state_t *workgroup_state, size_t offset,
    size_t nbytes);

// Immutable input storage (weights): from the master-owned weight ring when
// active on a merged dispatch, else at scratch_end + slot * align_up(nbytes)
// inside the worker's persistent storage.
void *hexagon_runtime_vtcm_input(
    const hexagon_executable_workgroup_state_t *workgroup_state,
    size_t scratch_end, size_t nbytes);

// A merged dispatch's view of its partition for one call: the partition, its
// dispatch-shared storage the call's nbytes from offset on, its persistent
// storage from persistent_offset on (2 KiB aligned). The merged dispatch
// passes the call the view in its workgroup state; view holds
// HEXAGON_RT_VTCM_VIEW_BYTES.
#define HEXAGON_RT_VTCM_VIEW_BYTES 64
void hexagon_runtime_vtcm_view(
    const hexagon_executable_workgroup_state_t *workgroup_state,
    hexagon_rt_vtcm_partition_t *view, size_t offset, size_t nbytes,
    size_t persistent_offset);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // #ifndef HEXAGON_DSP_RT_VTCM_PARTITION_H
