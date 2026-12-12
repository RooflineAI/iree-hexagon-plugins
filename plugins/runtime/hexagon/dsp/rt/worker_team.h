// Copyright 2026 RooflineAI GmbH
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HEXAGON_DSP_RT_WORKER_TEAM_H
#define HEXAGON_DSP_RT_WORKER_TEAM_H

#include <stdbool.h>
#include <stdint.h>

#include "hexagon/dsp/rt/team_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HEXAGON_RT_TEAM_CAPACITY 8
#define HEXAGON_RT_HMX_ARGUMENT_BYTES 64
#define HEXAGON_RT_COMPLETION_WINDOW 32
#define HEXAGON_RT_RING_CAPACITY 32
#define HEXAGON_RT_RING_MASK (HEXAGON_RT_RING_CAPACITY - 1)

// Gate and up weights arrive together. Other, usually small, operands
// retain the existing token path.
#define HEXAGON_RT_RING_STREAMS 2u
typedef struct hexagon_rt_stream_s {
  uint8_t *src;
  uint8_t *dst;
  uint32_t remaining;
  bool bypass_src;
} hexagon_rt_stream_t;

typedef struct hexagon_rt_ring_entry_s {
  uint32_t workgroup;
  uint32_t offset;
  uint32_t usable_bytes;
  uint32_t reserved_bytes;
  uint32_t tokens[HEXAGON_RT_CHANNEL_TRANSFERS];
  uint32_t token_count;
  hexagon_rt_stream_t streams[HEXAGON_RT_RING_STREAMS];
  uint32_t stream_count;
  uint32_t pending;
  uint32_t ready;
  uint32_t released;
} hexagon_rt_ring_entry_t;

#define HEXAGON_RT_CHUNKS 12u
typedef struct hexagon_rt_chunk_s {
  hexagon_rt_ring_entry_t *entry;
  uint32_t token;
} hexagon_rt_chunk_t;

typedef struct hexagon_rt_ring_s {
  // Set by caller before submit (base == NULL disables the ring).
  char *base;
  uint32_t cap;
  // Owned by master (except atomics head, tail, next_wg).
  uint32_t head_byte;
  uint32_t tail_byte;
  uint32_t used_bytes;
  uint32_t head;
  uint32_t poll_idx;
  uint32_t tail;
  uint32_t next_wg;
  // Minimum free bytes needed before retrying ring_prepare (0 = try now).
  uint32_t needed_bytes;
  // Master-only DMA queue, independent of workgroup retirement.
  uint32_t issued;
  uint32_t retired;
  // [issue_idx, batch_end) is a fixed group of independent streams.
  uint32_t issue_idx;
  uint32_t batch_end;
  uint32_t cursor;
  hexagon_rt_chunk_t chunks[HEXAGON_RT_CHUNKS];
  // Active ring_prepare() call state (master only).
  uint32_t active_idx;
  char *active_ptr;
  uint32_t active_reserved;
  uint32_t skip_to;
  bool alloc_failed;
  bool alloc_called;
  hexagon_rt_ring_entry_t entries[HEXAGON_RT_RING_CAPACITY];
} hexagon_rt_ring_t;

typedef struct hexagon_rt_team_s hexagon_rt_team_t;
struct hexagon_executable_workgroup_state_t;
struct hexagon_rt_worker_s;

// The caller owns a task until complete. Workers claim workgroups in order;
// a workgroup may wait for an earlier one, never for a later one. A worker
// index identifies its private VTCM slice in [0, workers). The team rotates
// the physical workers assigned to those slices between dispatches. `self` is
// the worker calling: a workgroup's VTCM partition carries it to the
// workgroup runtime calls below (vtcm_partition.h).
typedef struct hexagon_rt_team_task_s {
  int (*run)(void *context, uint32_t workgroup, uint32_t worker,
             struct hexagon_rt_worker_s *self);
  // Optional prepare/finish callbacks enable one-item lookahead. Preparation
  // may start input DMA, but must not wait for another workgroup or use HMX.
  // finish runs once per participating worker, after all of its executes.
  int (*prepare)(void *context, uint32_t workgroup, uint32_t worker,
                 struct hexagon_rt_worker_s *self);
  void (*finish)(void *context, uint32_t worker);
  // Optional master-side callback for the cross-op weight ring: called only on
  // the master thread (pure scalar address math + UserDMA starts, no HVX).
  int (*ring_prepare)(void *context, uint32_t workgroup);
  void *context;
  uint32_t workgroups;
  uint32_t workers;
  // Enable waits for earlier workgroups. Claims stay within a bounded
  // window of the published prefix, so no per-workgroup allocation is needed.
  bool ordered;
  // Keep the master thread spinning while this task is in flight (for
  // sub-microsecond serviced HMX / weight-ring latency). Requires workers <= 5
  // on 6-HVX Hexagon v79 so active HW threads stay <= 6.
  bool spin_master;
  // Written only by the team after submission.
  uint32_t next;
  uint32_t first_worker;
  uint32_t remaining;
  int error;
  uint32_t workgroups_retired;
  // A merged dispatch's workgroups that returned (hexagon_runtime_returned_*).
  uint32_t workgroups_returned;
  uint32_t completed[HEXAGON_RT_COMPLETION_WINDOW];
  // The master's timeline of the task's HMX products, timer ticks or 0: its
  // first workgroup's start, its first product's start, its last product's
  // end and its products' sum (zones hmx_before_first, hmx_span, hmx_busy,
  // hmx_after_last).
  uint64_t started_at;
  uint64_t first_product_at;
  uint64_t last_product_end;
  uint64_t product_ticks;
  hexagon_rt_ring_t ring;
} hexagon_rt_team_task_t;

// A team of min(HEXAGON_RT_TEAM_WORKERS, HVX contexts) workers.
int hexagon_rt_team_create(hexagon_rt_team_t **out_team);
void hexagon_rt_team_destroy(hexagon_rt_team_t *team);
uint32_t hexagon_rt_team_workers(const hexagon_rt_team_t *team);

// One master owns the team. Begin wakes it once per command buffer; end
// drains it and releases workers' HVX contexts before letting them sleep.
void hexagon_rt_team_begin(hexagon_rt_team_t *team);
void hexagon_rt_team_end(hexagon_rt_team_t *team);
void hexagon_rt_team_submit(hexagon_rt_team_t *team,
                            hexagon_rt_team_task_t *task);
bool hexagon_rt_team_complete(const hexagon_rt_team_task_t *task);
void hexagon_rt_team_drain(hexagon_rt_team_t *team);
// The master services pending HMX requests while awaiting task completion.
void hexagon_rt_team_poll(hexagon_rt_team_t *team);
// Logs each worker's task, workgroup, stage and HMX request, for a master
// that has waited too long.
void hexagon_rt_team_report(const hexagon_rt_team_t *team);
// Drains any outstanding master ring DMAs for a completed or aborted task
// before its VTCM partition is released.
void hexagon_rt_ring_drain(hexagon_rt_team_task_t *task);

// The workgroup runtime calls take the calling workgroup's state: its VTCM
// partition names the team worker running it, NULL off the team.
//
// Wait until every workgroup through predecessor has published its data,
// including its preceding vector stores. A workgroup publishes on return,
// or earlier with workgroup_publish. The task must opt into ordered execution
// and predecessor must be strictly smaller than the caller's linear workgroup
// ID (x fastest). On the serial dispatch path earlier workgroups have already
// completed.
void hexagon_runtime_workgroup_wait(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t predecessor);
// Publish this workgroup's shared writes before continuing independent work.
// At most once per workgroup; returning publishes implicitly if not done here.
// Later stores are not ordered by a consumer's workgroup_wait.
void hexagon_runtime_workgroup_publish(
    const struct hexagon_executable_workgroup_state_t *workgroup_state);
// For a merged dispatch's call: until this workgroup returns, its waits count
// workgroups from base, the call's first workgroup in the merged dispatch.
void hexagon_runtime_workgroup_rebase(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t base);
// A merged dispatch's count of returned workgroups: add publishes this
// workgroup's stores, vector stores included, then counts it, once its pending
// output DMA completed; wait spins until value workgroups returned.
void hexagon_runtime_returned_add(
    const struct hexagon_executable_workgroup_state_t *workgroup_state);
void hexagon_runtime_returned_wait(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t value);
// A merged dispatch's workgroup above its first level, in prepare: its level
// holds workgroups `first` to `end` and starts once `first` returned. While it
// hasn't, a worker whose workgroup prepared nothing ahead claims no other
// workgroup of the level until past the level's wait
// (hexagon_runtime_returned_wait): holding a second one while it waits would
// keep it from a worker that could run it alongside. A later level's it may
// claim, and prepare, during the wait.
void hexagon_runtime_workgroup_level(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t first, uint32_t end);
// A merged dispatch's pipelined call `key` (its index in the dispatch), in
// prepare: 1 if this workgroup prepares now, 0 if it prepares in its execute.
// Not before `value` workgroups returned (its level's start, 0 for a prepare
// that reads only constants), nor while the worker's other workgroup, which
// runs first, has yet to prepare. Preparing first awaits another call's pending
// output from the same slot; the merged dispatch keeps the two slots' storage
// apart (hexagon_runtime_vtcm_view).
uint32_t hexagon_runtime_workgroup_prepare_now(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t key, uint32_t value);
// In execute, past the level's wait: 1 if this workgroup was left to prepare
// here. Another call's pending output from the slot is then awaited and the
// stage reads prepare until workgroup_prepared, which empties the workgroup's
// VTCM partition again for its execute, as between a prepare and its execute.
// The worker's next workgroup, if put off, then asks to prepare again.
uint32_t hexagon_runtime_workgroup_prepare_late(
    const struct hexagon_executable_workgroup_state_t *workgroup_state);
void hexagon_runtime_workgroup_prepared(
    const struct hexagon_executable_workgroup_state_t *workgroup_state);

// For a task with prepare: bit 0 is 0 in prepare and 1 in execute; bit 1
// selects one of two persistent buffer slots. The same item has the same slot
// in both calls. Ordinary tasks execute with state 1.
uint32_t hexagon_runtime_workgroup_stage(
    const struct hexagon_executable_workgroup_state_t *workgroup_state);
// Start a contiguous DDR input into VTCM for immediate channel 0 handoff.
// The master may defer the transfer until other ring inputs are available.
uint32_t hexagon_runtime_ring_dma_start(
    const struct hexagon_executable_workgroup_state_t *state, void *src,
    void *dst, uint32_t length, uint32_t bypass_src);
// Transfer ownership of a DMA token to the current slot. Channel 0 is input
// (prepare -> execute), channel 1 is output (execute -> slot reuse/drain).
// A channel holds a workgroup's transfers, up to HEXAGON_RT_CHANNEL_TRANSFERS,
// and awaiting it waits for all of them. Awaiting an empty output channel is
// allowed. Input must exist. A pending output delays implicit workgroup
// publication until the transfer completes.
void hexagon_runtime_workgroup_dma_save(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t token, uint32_t channel);
void hexagon_runtime_workgroup_dma_await(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t channel);
// A finish callback must drain before releasing storage or ending profiling.
// The team also drains after finish, so omission cannot leave live transfers.
void hexagon_runtime_workgroup_dma_drain(void);

// Master-owned cross-op weight ring hooks for merged dispatches.
uint32_t hexagon_runtime_ring_is_master(
    const struct hexagon_executable_workgroup_state_t *workgroup_state);
void hexagon_runtime_ring_skip(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t end_workgroup);
uint32_t hexagon_runtime_ring_alloc(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t bytes, uint32_t fast_end_workgroup);
uint32_t hexagon_runtime_ring_acquire(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t workgroup, uint32_t release_hmx_count);
void hexagon_runtime_ring_release(
    const struct hexagon_executable_workgroup_state_t *workgroup_state);

// One outstanding request per worker. The argument must outlive await.
// The function runs on the master and must use no HVX instructions. Outside
// a team worker, post runs it inline and returns NULL (for legacy callers).
void *hexagon_runtime_hmx_post(void (*run)(void *), void *argument);
// Posts a setup/config request (e.g. HMX read-out scale) that does not
// consume a workgroup's weight-ring product count.
void *hexagon_runtime_hmx_post_config(void (*run)(void *), void *argument);
// Copies a small descriptor into the worker's request slot. Pointers in the
// descriptor still refer to caller-owned buffers, valid until await. The
// original descriptor may be changed or destroyed as soon as post returns.
void *hexagon_runtime_hmx_post_copy(void (*run)(void *), const void *argument,
                                    uint32_t bytes);
void hexagon_runtime_hmx_await(void *request);
// HMX keeps the read-out config that every kernel loads, its identity scale,
// while a command buffer executes: workgroups load it until one has. An
// execution forgets it at its start (rt/hmx_service.c).
void hexagon_runtime_hmx_forget_read_config(void);

// Returns true when called on a worker-team thread (which owns an HVX context).
// Returns false on the master thread or legacy callers, which must not execute
// HVX instructions while the team's workers hold all HVX contexts.
bool hexagon_rt_is_worker_thread(void);

#ifdef __cplusplus
}
#endif
#endif
