// Copyright 2026 RooflineAI GmbH
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/dsp/rt/worker_team.h"
#include "hexagon/dsp/rt/dma.h"
#include "hexagon/dsp/rt/profiler.h"
#include "hexagon/dsp/rt/vtcm_partition.h"

#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_perf.h"
#include "qurt.h"

#define STACK_BYTES (64 * 1024)
// An idle worker spins this long for the next task, then sleeps until the
// master publishes one: it holds a hardware thread and an HVX context while
// it spins (QTimer ticks, 19.2 MHz).
#define IDLE_SPIN_TICKS (100 * 192 / 10)

typedef struct hexagon_rt_hmx_request_s {
  void (*run)(void *);
  void *argument;
  uint32_t pending;
  bool leased; // Worker only; completion does not release an unawaited token.
  bool consumes_ring; // False for setup/config requests like load_read_config.
  // A profile's timeline: when the worker posted it, the master ran it.
  uint64_t posted, began, ended;
  uint64_t storage[HEXAGON_RT_HMX_ARGUMENT_BYTES / sizeof(uint64_t)];
} hexagon_rt_hmx_request_t;

typedef struct hexagon_rt_worker_s {
  hexagon_rt_team_t *team;
  uint32_t index;
  uint32_t retired;
  qurt_thread_t thread;
  void *stack;
  hexagon_rt_hmx_request_t hmx;
  hexagon_rt_team_task_t *task;
  uint32_t workgroup;
  uint32_t base; // workgroup_rebase's, until the workgroup returns
  bool published;
  uint32_t stage;
  int prepare_error[2];
  // A merged dispatch's: each slot's call (workgroup_prepare_now), NO_KEY
  // once executed, and whether its prepare waits for its execute.
  uint32_t key[2];
  bool late[2];
  uint32_t held[2]; // each slot's workgroup
  // Each slot's level: it starts once level[0] workgroups returned and ends
  // before level[1].
  uint32_t level[2][2];
  // The next workgroup, claimed past the current one's level's wait:
  // AHEAD_PENDING until then, NO_KEY if none.
  uint32_t ahead;
  uint32_t slice;
  // Index into task->ring.entries for the executing ring workgroup, or
  // UINT32_MAX when none is held. When ring_release_left > 0, the master
  // releases the ring entry immediately after that many HMX requests complete.
  uint32_t ring_entry_idx;
  uint32_t ring_release_left;
  struct {
    uint32_t tokens[HEXAGON_RT_CHANNEL_TRANSFERS];
    uint32_t count;
    uint32_t owner;
    uint32_t key; // the slot's call when saved
    bool busy;
    bool publish;
    bool returned; // count the owner returned once complete
  } dma[2][2]; // [buffer slot][input/output]
} hexagon_rt_worker_t;

#define NO_KEY UINT32_MAX
#define AHEAD_PENDING (UINT32_MAX - 1)

struct hexagon_rt_team_s {
  hexagon_rt_worker_t workers[HEXAGON_RT_TEAM_WORKERS];
  hexagon_rt_team_task_t *tasks[HEXAGON_RT_TEAM_CAPACITY];
  uint32_t published;
  uint32_t retired; // Master only.
  uint32_t active;
  uint32_t parked;
  uint32_t wake;
  uint32_t quit;
  uint32_t created;
  // Idle workers sleep on `idle_wake`, which submit and end bump before they
  // wake the `sleeping` ones: a worker reads it before its last look for
  // work, so it can't miss a wake.
  uint32_t idle_wake;
  uint32_t sleeping;
  // Idle master sleeps on `master_wake` instead of spinning alongside active
  // HVX workers.
  uint32_t master_wake;
  uint32_t master_sleeping;
  uint32_t ring_waiters;
  // True when all in-flight tasks use <= 5 workers and requested a hot
  // spinning master (serviced HMX / weight-ring dispatches).
  bool spin_master;
};

static inline void wake_master(hexagon_rt_team_t *team) {
  // When the master is spinning for a <= 5-worker task, master_sleeping is
  // never set and HMX/ring wakeups need no futex handshake.
  if (__builtin_expect(team->spin_master, 1))
    return;
  __atomic_fetch_add(&team->master_wake, 1, __ATOMIC_SEQ_CST);
  if (__atomic_load_n(&team->master_sleeping, __ATOMIC_SEQ_CST))
    qurt_futex_wake(&team->master_wake, 1);
}

// Initialized once when the DSP skeleton is loaded, before any RPC opens.
static int worker_key;
static int worker_key_error;
__attribute__((constructor)) static void create_worker_key(void) {
  worker_key_error = qurt_tls_create_key(&worker_key, NULL);
}
__attribute__((destructor)) static void delete_worker_key(void) {
  if (!worker_key_error)
    qurt_tls_delete_key(worker_key);
}

bool hexagon_rt_is_worker_thread(void) {
  return !worker_key_error && qurt_tls_get_specific(worker_key) != NULL;
}

// The team's contract checks stay in release builds, which compile asserts
// out: a broken contract otherwise spins forever or reads stale state, which
// the host sees only as a timeout.
#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      contract_failed(#condition, __LINE__);                                   \
  } while (0)

__attribute__((noinline, noreturn)) static void
contract_failed(const char *what, int line) {
  hexagon_rt_worker_t *worker =
      worker_key_error ? NULL : qurt_tls_get_specific(worker_key);
  if (worker)
    FARF(ERROR,
         "HEXAGON-RUNTIME-CONTRACT: %s (worker_team.c:%d) on worker %u in "
         "workgroup %u, stage %u",
         what, line, (unsigned)worker->index, (unsigned)worker->workgroup,
         (unsigned)worker->stage);
  else
    FARF(ERROR, "HEXAGON-RUNTIME-CONTRACT: %s (worker_team.c:%d) off the team",
         what, line);
  abort();
}

static inline void relax(void) { __asm__ __volatile__("pause(#16)"); }
static inline void publish(void) {
  // Includes vector stores, which C atomics alone do not order on Hexagon.
  __asm__ __volatile__("syncht" ::: "memory");
}

static void publish_workgroup(hexagon_rt_team_task_t *task, uint32_t index) {
  publish();
  __atomic_store_n(&task->completed[index % HEXAGON_RT_COMPLETION_WINDOW],
                   index + 1, __ATOMIC_RELEASE);
  uint32_t retired =
      __atomic_load_n(&task->workgroups_retired, __ATOMIC_ACQUIRE);
  while (retired < task->workgroups) {
    if (__atomic_load_n(
            &task->completed[retired % HEXAGON_RT_COMPLETION_WINDOW],
            __ATOMIC_ACQUIRE) != retired + 1)
      break;
    __atomic_compare_exchange_n(&task->workgroups_retired, &retired,
                                retired + 1, false, __ATOMIC_ACQ_REL,
                                __ATOMIC_ACQUIRE);
    retired = __atomic_load_n(&task->workgroups_retired, __ATOMIC_ACQUIRE);
  }
}

// Nonblocking: a caller with a current item must execute it when the
// completion window is full, rather than wait while withholding its result.
static bool claim_workgroup_from(hexagon_rt_team_task_t *task, uint32_t *index,
                                 uint32_t from) {
  *index = __atomic_load_n(&task->next, __ATOMIC_RELAXED);
  for (;;) {
    if (*index < from || *index >= task->workgroups ||
        (task->ordered && *index - __atomic_load_n(&task->workgroups_retired,
                                                   __ATOMIC_ACQUIRE) >=
                              HEXAGON_RT_COMPLETION_WINDOW))
      return false;
    if (__atomic_compare_exchange_n(&task->next, index, *index + 1, true,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      return true;
  }
}

static bool claim_workgroup(hexagon_rt_team_task_t *task, uint32_t *index) {
  return claim_workgroup_from(task, index, 0);
}

static void record_error(hexagon_rt_team_task_t *task, int error) {
  if (error) {
    int success = 0;
    __atomic_compare_exchange_n(&task->error, &success, error, false,
                                __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  }
}

static void prepare_workgroup(hexagon_rt_worker_t *worker, uint32_t index,
                              uint32_t slice, unsigned slot) {
  worker->stage = slot << 1;
  worker->workgroup = index;
  // The slot's last inputs were awaited by its last execute: none are saved.
  worker->dma[slot][0].owner = UINT32_MAX;
  worker->key[slot] = NO_KEY;
  worker->late[slot] = false;
  worker->held[slot] = index;
  worker->level[slot][0] = worker->level[slot][1] = 0;
  uint64_t started = hexagon_rt_timeline_now();
  worker->prepare_error[slot] =
      worker->task->prepare(worker->task->context, index, slice, worker);
  hexagon_rt_team_event(HEXAGON_RT_EVENT_PREPARE, index, started,
                        hexagon_rt_timeline_now());
  record_error(worker->task, worker->prepare_error[slot]);
  CHECK(!worker->hmx.leased);
}

static void await_dma(hexagon_rt_worker_t *worker, unsigned slot,
                      uint32_t channel);

static void execute_workgroup(hexagon_rt_worker_t *worker, uint32_t index,
                              uint32_t slice, unsigned slot) {
  hexagon_rt_team_task_t *task = worker->task;
  uint64_t unstarted = 0;
  __atomic_compare_exchange_n(&task->started_at, &unstarted,
                              hexagon_runtime_zone_begin(), false,
                              __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  worker->stage = (slot << 1) | 1;
  worker->workgroup = index;
  worker->base = 0;
  worker->published = false;
  worker->ring_entry_idx = UINT32_MAX;
  worker->ring_release_left = 0;
  if (task->prepare && worker->prepare_error[slot]) {
    await_dma(worker, slot, 0);
  } else {
    uint64_t started = hexagon_rt_timeline_now();
    record_error(task, task->run(task->context, index, slice, worker));
    hexagon_rt_team_event(HEXAGON_RT_EVENT_EXECUTE, index, started,
                          hexagon_rt_timeline_now());
  }
  if (worker->ring_entry_idx != UINT32_MAX) {
    hexagon_rt_ring_entry_t *e = &task->ring.entries[worker->ring_entry_idx];
    __atomic_store_n(&e->released, 1, __ATOMIC_RELEASE);
    worker->ring_entry_idx = UINT32_MAX;
  }
  worker->ring_release_left = 0;
  CHECK(!worker->hmx.leased);
  CHECK(!worker->dma[slot][0].busy);
  worker->key[slot] = NO_KEY;
  if (task->ordered && !worker->published) {
    if (worker->dma[slot][1].busy && worker->dma[slot][1].owner == index)
      worker->dma[slot][1].publish = true;
    else
      publish_workgroup(task, index);
  }
}

static void worker_main(void *argument) {
  hexagon_rt_worker_t *worker = argument;
  hexagon_rt_team_t *team = worker->team;
  qurt_tls_set_specific(worker_key, worker);
  uint32_t cursor = 0;
  for (;;) {
    if (!__atomic_load_n(&team->active, __ATOMIC_ACQUIRE)) {
      qurt_hvx_unlock();
      __atomic_fetch_add(&team->parked, 1, __ATOMIC_RELEASE);
      while (!__atomic_load_n(&team->active, __ATOMIC_ACQUIRE) &&
             !__atomic_load_n(&team->quit, __ATOMIC_ACQUIRE)) {
        uint32_t wake = __atomic_load_n(&team->wake, __ATOMIC_ACQUIRE);
        if (!__atomic_load_n(&team->active, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&team->quit, __ATOMIC_ACQUIRE))
          qurt_futex_wait(&team->wake, (int)wake);
      }
      __atomic_fetch_sub(&team->parked, 1, __ATOMIC_RELEASE);
    }
    if (__atomic_load_n(&team->quit, __ATOMIC_ACQUIRE))
      break;
    if (cursor == __atomic_load_n(&team->published, __ATOMIC_ACQUIRE)) {
      uint64_t idle = HAP_perf_get_qtimer_count();
      while (cursor == __atomic_load_n(&team->published, __ATOMIC_ACQUIRE) &&
             __atomic_load_n(&team->active, __ATOMIC_ACQUIRE) &&
             HAP_perf_get_qtimer_count() - idle < IDLE_SPIN_TICKS)
        relax();
      // Ordered against submit's and end's wake: either they see this worker
      // asleep, or it sees the new task or the end.
      uint32_t wake = __atomic_load_n(&team->idle_wake, __ATOMIC_SEQ_CST);
      __atomic_fetch_add(&team->sleeping, 1, __ATOMIC_SEQ_CST);
      if (cursor == __atomic_load_n(&team->published, __ATOMIC_SEQ_CST) &&
          __atomic_load_n(&team->active, __ATOMIC_SEQ_CST))
        qurt_futex_wait(&team->idle_wake, (int)wake);
      __atomic_fetch_sub(&team->sleeping, 1, __ATOMIC_SEQ_CST);
      continue;
    }
    hexagon_rt_team_task_t *task =
        team->tasks[cursor % HEXAGON_RT_TEAM_CAPACITY];
    uint32_t slice =
        (worker->index + team->created - task->first_worker) % team->created;
    if (slice < task->workers) {
      worker->task = task;
      if (task->prepare) {
        uint32_t index;
        unsigned slot = 0;
        worker->key[0] = worker->key[1] = NO_KEY;
        worker->ahead = NO_KEY;
        worker->slice = slice;
        while (!claim_workgroup(task, &index)) {
          if (index >= task->workgroups)
            break;
          relax();
        }
        if (index < task->workgroups) {
          prepare_workgroup(worker, index, slice, slot);
          for (;;) {
            uint32_t next = 0;
            // Waiting for its level with nothing prepared, this workgroup
            // claims only a later level's before the wait, else its next one
            // past it (returned_wait).
            bool prepared = worker->key[slot] != NO_KEY && !worker->late[slot];
            bool waits = !prepared && __atomic_load_n(&task->workgroups_returned,
                                                      __ATOMIC_ACQUIRE) <
                                          worker->level[slot][0];
            bool claimed = claim_workgroup_from(
                task, &next, waits ? worker->level[slot][1] : 0);
            if (claimed)
              prepare_workgroup(worker, next, slice, slot ^ 1);
            else if (waits)
              worker->ahead = AHEAD_PENDING;
            execute_workgroup(worker, index, slice, slot);
            if (worker->ahead < task->workgroups) {
              next = worker->ahead;
              claimed = true;
            }
            worker->ahead = NO_KEY;
            if (!claimed) {
              // Do not wait for claim-window space while holding an item
              // that can retire its prefix. Execute it first, then drain any
              // output completions that may be holding the window open.
              hexagon_runtime_workgroup_dma_drain();
              uint64_t claim_started = hexagon_runtime_zone_begin();
              while (!claim_workgroup(task, &next)) {
                if (next >= task->workgroups)
                  break;
                relax();
              }
              hexagon_runtime_zone_end("worker_claim_wait", claim_started);
              hexagon_rt_team_event(HEXAGON_RT_EVENT_CLAIM, next,
                                    claim_started, hexagon_rt_timeline_now());
              if (next >= task->workgroups)
                break;
              prepare_workgroup(worker, next, slice, slot ^ 1);
            }
            index = next;
            slot ^= 1;
          }
        }
        if (task->finish)
          task->finish(task->context, slice);
        hexagon_runtime_workgroup_dma_drain();
      } else {
        for (;;) {
          uint32_t index;
          if (!claim_workgroup(task, &index)) {
            if (index >= task->workgroups)
              break;
            relax();
            continue;
          }
          execute_workgroup(worker, index, slice, 0);
        }
      }
      worker->task = NULL;
    }
    ++cursor;
    publish();
    // Every worker acknowledges a task, including those without a slice.
    // Its slot can only be reused after all workers have left it. A faster
    // worker can claim the next dispatch while others finish this one.
    if (__atomic_fetch_sub(&task->remaining, 1, __ATOMIC_SEQ_CST) == 1)
      wake_master(team);
    __atomic_store_n(&worker->retired, cursor, __ATOMIC_RELEASE);
  }
  qurt_tls_set_specific(worker_key, NULL);
  qurt_thread_exit(0);
}

int hexagon_rt_team_create(hexagon_rt_team_t **out_team) {
  *out_team = NULL;
  if (worker_key_error)
    return AEE_EFAILED;
  hexagon_rt_team_t *team = calloc(1, sizeof(*team));
  if (!team)
    return AEE_ENOMEMORY;
  int error = AEE_SUCCESS;
  // A worker holds an HVX context from its first vector instruction until
  // the team parks: more workers than contexts would block one of them while
  // it holds a workgroup. Bits 15..8 count the 128-byte contexts.
  uint32_t workers = (qurt_hvx_get_units() >> 8) & 0xFF;
  if (workers > HEXAGON_RT_TEAM_WORKERS)
    workers = HEXAGON_RT_TEAM_WORKERS;
  if (!workers) {
    FARF(ERROR, "HEXAGON-RUNTIME-ERROR: no HVX contexts for the worker team");
    free(team);
    return AEE_EUNSUPPORTED;
  }
  for (uint32_t i = 0; i < workers; ++i) {
    hexagon_rt_worker_t *worker = &team->workers[i];
    worker->team = team;
    worker->index = i;
    worker->ring_entry_idx = UINT32_MAX;
    worker->ring_release_left = 0;
    worker->stack = memalign(128, STACK_BYTES);
    if (!worker->stack) {
      error = AEE_ENOMEMORY;
      break;
    }
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_name(&attr, "hexagon-worker");
    qurt_thread_attr_set_stack_addr(&attr, worker->stack);
    qurt_thread_attr_set_stack_size(&attr, STACK_BYTES);
    qurt_thread_attr_set_priority(
        &attr, qurt_thread_get_priority(qurt_thread_get_id()));
    error = qurt_thread_create(&worker->thread, &attr, worker_main, worker);
    if (error) {
      free(worker->stack);
      break;
    }
    ++team->created;
  }
  if (error) {
    hexagon_rt_team_destroy(team);
    return error;
  }
  while (__atomic_load_n(&team->parked, __ATOMIC_ACQUIRE) != team->created)
    relax();
  *out_team = team;
  return AEE_SUCCESS;
}

void hexagon_rt_team_destroy(hexagon_rt_team_t *team) {
  if (!team)
    return;
  __atomic_store_n(&team->quit, 1, __ATOMIC_RELEASE);
  __atomic_fetch_add(&team->wake, 1, __ATOMIC_RELEASE);
  qurt_futex_wake(&team->wake, HEXAGON_RT_TEAM_WORKERS);
  for (uint32_t i = 0; i < team->created; ++i) {
    int status;
    qurt_thread_join(team->workers[i].thread, &status);
    free(team->workers[i].stack);
  }
  free(team);
}

void hexagon_rt_team_begin(hexagon_rt_team_t *team) {
  CHECK(!__atomic_load_n(&team->active, __ATOMIC_RELAXED));
  // The master may have run legacy HVX code before entering the team.
  qurt_hvx_unlock();
  __atomic_store_n(&team->active, 1, __ATOMIC_RELEASE);
  __atomic_fetch_add(&team->wake, 1, __ATOMIC_RELEASE);
  qurt_futex_wake(&team->wake, HEXAGON_RT_TEAM_WORKERS);
  // End must not mistake workers that have not woken yet for parked ones.
  while (__atomic_load_n(&team->parked, __ATOMIC_ACQUIRE))
    relax();
}

uint32_t hexagon_rt_team_workers(const hexagon_rt_team_t *team) {
  return team->created;
}

bool hexagon_rt_team_complete(const hexagon_rt_team_task_t *task) {
  return __atomic_load_n(&task->remaining, __ATOMIC_ACQUIRE) == 0;
}

static void master_ring_reclaim(hexagon_rt_ring_t *r) {
  while (r->tail != r->poll_idx) {
    hexagon_rt_ring_entry_t *e = &r->entries[r->tail & HEXAGON_RT_RING_MASK];
    if (!__atomic_load_n(&e->released, __ATOMIC_ACQUIRE))
      break;
    r->used_bytes -= e->reserved_bytes;
    r->tail_byte = (r->tail_byte + e->reserved_bytes) % r->cap;
    __atomic_store_n(&e->workgroup, UINT32_MAX, __ATOMIC_RELEASE);
    __atomic_store_n(&r->tail, r->tail + 1, __ATOMIC_RELEASE);
  }
  if (r->tail == r->head) {
    r->head_byte = r->tail_byte = 0;
    CHECK(r->used_bytes == 0);
  }
}

// Service a small window of consecutive workgroups. Round-robin 64 KiB
// descriptors expose independent DDR streams without filling the DMA queue
// with an entire tile. Only the master touches the queue and stream cursors.
#define RING_CHUNK_BYTES (64u * 1024u)
#define RING_WINDOW 4u

static uint32_t start_input(void *src, void *dst, uint32_t length,
                            bool bypass_src) {
  int status = 0;
  uint32_t token = hexagon_runtime_dma_start(src, 0, dst, 1, length,
                                             bypass_src, true, &status);
  return status ? HEXAGON_RT_DMA_ERROR : hexagon_rt_dma_token(token);
}

uint32_t hexagon_runtime_ring_dma_start(
    const struct hexagon_executable_workgroup_state_t *state, void *src,
    void *dst, uint32_t length, uint32_t bypass_src) {
  if (!state->vtcm_partition->worker && length > RING_CHUNK_BYTES) {
    hexagon_rt_team_task_t *task = state->vtcm_partition->task;
    hexagon_rt_ring_t *r = &task->ring;
    CHECK(r->base && r->alloc_called && !r->alloc_failed);
    hexagon_rt_ring_entry_t *e = &r->entries[r->active_idx];
    if (e->stream_count < HEXAGON_RT_RING_STREAMS) {
      e->streams[e->stream_count++] = (hexagon_rt_stream_t){
          .src = src, .dst = dst, .remaining = length, .bypass_src = bypass_src};
      // The master gates ready on all the streams in addition to the direct
      // tokens. There is no separate token for the worker to wait on.
      return HEXAGON_RT_DMA_DONE;
    }
  }
  return start_input(src, dst, length, bypass_src);
}

static void issue_ring_chunk(hexagon_rt_team_task_t *task,
                             hexagon_rt_ring_entry_t *e) {
  hexagon_rt_ring_t *r = &task->ring;
  // Drain the newest stream in each lane first. Both inputs must be
  // complete before the worker can acquire this slot.
  hexagon_rt_stream_t *stream = &e->streams[e->stream_count - 1];
  uint32_t bytes = stream->remaining < RING_CHUNK_BYTES
                       ? stream->remaining
                       : RING_CHUNK_BYTES;
  uint32_t token =
      start_input(stream->src, stream->dst, bytes, stream->bypass_src);
  if (token == HEXAGON_RT_DMA_ERROR) {
    record_error(task, AEE_EFAILED);
    e->stream_count = 0;
    return;
  }
  stream->src += bytes;
  stream->dst += bytes;
  stream->remaining -= bytes;
  if (!stream->remaining)
    --e->stream_count;
  ++e->pending;
  r->chunks[r->issued++ % HEXAGON_RT_CHUNKS] =
      (hexagon_rt_chunk_t){.entry = e, .token = token};
}

static void master_ring_stream(hexagon_rt_team_task_t *task) {
  hexagon_rt_ring_t *r = &task->ring;
  while (r->retired != r->issued) {
    hexagon_rt_chunk_t *chunk = &r->chunks[r->retired % HEXAGON_RT_CHUNKS];
    if (!hexagon_runtime_dma_poll(chunk->token))
      break;
    --chunk->entry->pending;
    ++r->retired;
  }
  // An error stops preparation, but already published entries can have
  // workers waiting for ready. Finish servicing them even on failure.
  // Keep the issue order independent of the DMA completion cursor. Take
  // one piece from each stripe before revisiting it. A partially filled
  // ring (end of dispatch, throttling or VTCM pressure) must also drain.
  while (r->issue_idx != r->head &&
         r->issued - r->retired < HEXAGON_RT_CHUNKS) {
    if (r->issue_idx == r->batch_end) {
      uint32_t count = r->head - r->issue_idx;
      // A paired tile occupies the issue cursor twice as long. Give
      // preparation a chance to fill its group while at least one round
      // of transfers is outstanding. Always drain at low water, at the end
      // of the dispatch or when VTCM cannot hold another tile.
      hexagon_rt_ring_entry_t *first =
          &r->entries[r->issue_idx & HEXAGON_RT_RING_MASK];
      if (count < RING_WINDOW && first->stream_count > 1 &&
          r->issued - r->retired >= RING_WINDOW &&
          r->next_wg < task->workgroups && !r->needed_bytes)
        break;
      r->batch_end += count < RING_WINDOW ? count : RING_WINDOW;
      r->cursor = r->issue_idx;
    }
    if (r->cursor == r->batch_end)
      r->cursor = r->issue_idx;
    uint32_t lane = r->cursor++;
    hexagon_rt_ring_entry_t *e = &r->entries[lane & HEXAGON_RT_RING_MASK];
    if (e->stream_count)
      issue_ring_chunk(task, e);
    // Only retire a contiguous prefix. An earlier, longer stream can
    // still need another round after a short or direct transfer.
    if (!e->stream_count && lane == r->issue_idx)
      ++r->issue_idx;
  }
}

static void master_ring_poll_dma(hexagon_rt_team_task_t *task) {
  hexagon_rt_ring_t *r = &task->ring;
  master_ring_stream(task);
  while (r->poll_idx != r->issue_idx) {
    hexagon_rt_ring_entry_t *e =
        &r->entries[r->poll_idx & HEXAGON_RT_RING_MASK];
    if (e->pending)
      break;
    bool all_done = true;
    for (uint32_t i = 0; i < e->token_count; ++i) {
      if (!hexagon_runtime_dma_poll(e->tokens[i])) {
        all_done = false;
        break;
      }
    }
    if (!all_done)
      break;
    publish();
    __atomic_store_n(&e->ready, 1, __ATOMIC_RELEASE);
    ++r->poll_idx;
  }
}

static bool ring_try_alloc_bytes(hexagon_rt_ring_t *r, uint32_t aligned,
                                 uint32_t *out_offset, uint32_t *out_reserved,
                                 uint32_t *out_new_head_byte) {
  uint32_t offset = r->head_byte;
  uint32_t reserved = aligned;
  uint32_t new_head_byte = offset + aligned;
  if (new_head_byte > r->cap) {
    uint32_t end_pad = r->cap - r->head_byte;
    offset = 0;
    reserved = end_pad + aligned;
    new_head_byte = aligned;
  } else if (new_head_byte == r->cap) {
    new_head_byte = 0;
  }
  if (r->used_bytes + reserved > r->cap) {
    r->needed_bytes = reserved;
    return false;
  }
  *out_offset = offset;
  *out_reserved = reserved;
  *out_new_head_byte = new_head_byte;
  return true;
}

static bool master_ring_pump(hexagon_rt_team_task_t *task, uint32_t max_steps) {
  hexagon_rt_ring_t *r = &task->ring;
  if (!r->base)
    return false;
  master_ring_reclaim(r);
  if (r->needed_bytes && r->cap - r->used_bytes < r->needed_bytes) {
    master_ring_poll_dma(task);
    return false;
  }
  r->needed_bytes = 0;
  uint32_t steps = 0;
  while (r->next_wg < task->workgroups &&
         (r->head - r->tail) < HEXAGON_RT_RING_CAPACITY &&
         steps < max_steps) {
    if (__atomic_load_n(&task->error, __ATOMIC_ACQUIRE))
      break;
    // Throttle lookahead when workers are still executing an earlier non-ring
    // call (e.g. attention or rms_norm) so we don't contend on DDR/HMX with
    // that call, while still pre-buffering up to `workers` blocks just before
    // workers reach the next ring call.
    uint32_t cur_wg = __atomic_load_n(&task->next, __ATOMIC_RELAXED);
    if (r->next_wg > cur_wg) {
      uint32_t buffered = r->head - r->tail;
      if (buffered == 0) {
        if (r->next_wg - cur_wg > 12)
          break;
      } else {
        uint32_t tail_wg =
            r->entries[r->tail & HEXAGON_RT_RING_MASK].workgroup;
        if (tail_wg > cur_wg && buffered >= task->workers)
          break;
      }
    }
    uint32_t idx = r->head & HEXAGON_RT_RING_MASK;
    hexagon_rt_ring_entry_t *e = &r->entries[idx];
    __atomic_store_n(&e->workgroup, UINT32_MAX, __ATOMIC_RELAXED);
    e->offset = 0;
    e->usable_bytes = 0;
    e->reserved_bytes = 0;
    e->token_count = 0;
    e->stream_count = e->pending = 0;
    __atomic_store_n(&e->ready, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&e->released, 0, __ATOMIC_RELAXED);
    r->active_idx = idx;
    r->active_ptr = NULL;
    r->active_reserved = 0;
    r->skip_to = 0;
    r->alloc_failed = false;
    r->alloc_called = false;
    int err = task->ring_prepare(task->context, r->next_wg);
    if (err || __atomic_load_n(&task->error, __ATOMIC_ACQUIRE)) {
      // Wait for any DMA transfers already started before the failure so no
      // in-flight write can outlive this VTCM partition.
      for (uint32_t i = 0; i < e->token_count; ++i)
        hexagon_runtime_dma_finish(e->tokens[i]);
      e->token_count = 0;
      if (err)
        record_error(task, err);
      __atomic_store_n(&r->next_wg, task->workgroups, __ATOMIC_RELEASE);
      break;
    }
    if (r->alloc_failed) {
      break;
    }
    if (r->skip_to > r->next_wg) {
      uint32_t target =
          r->skip_to > task->workgroups ? task->workgroups : r->skip_to;
      __atomic_store_n(&r->next_wg, target, __ATOMIC_RELEASE);
      continue;
    }
    if (!r->alloc_called || e->token_count == 0) {
      __atomic_store_n(&r->next_wg, r->next_wg + 1, __ATOMIC_RELEASE);
      continue;
    }
    // Commit ring allocation and entry before publishing head and next_wg.
    __atomic_store_n(&e->workgroup, r->next_wg, __ATOMIC_RELEASE);
    r->head_byte = r->active_reserved;
    r->used_bytes += e->reserved_bytes;
    __atomic_store_n(&r->head, r->head + 1, __ATOMIC_RELEASE);
    __atomic_store_n(&r->next_wg, r->next_wg + 1, __ATOMIC_RELEASE);
    ++steps;
    // Fill the scheduling window only when preparing a streamed input.
    if (e->stream_count && r->head - r->batch_end < RING_WINDOW &&
        steps == max_steps)
      ++max_steps;
  }
  master_ring_poll_dma(task);
  return steps > 0;
}

void hexagon_rt_ring_drain(hexagon_rt_team_task_t *task) {
  hexagon_rt_ring_t *r = &task->ring;
  if (!r->base)
    return;
  // On error the consumers may have stopped before polling completed.
  // Never release VTCM with any submitted writes outstanding.
  while (r->retired != r->issued)
    hexagon_runtime_dma_finish(r->chunks[r->retired++ % HEXAGON_RT_CHUNKS].token);
  while (r->poll_idx != r->head) {
    hexagon_rt_ring_entry_t *e =
        &r->entries[r->poll_idx & HEXAGON_RT_RING_MASK];
    for (uint32_t i = 0; i < e->token_count; ++i)
      hexagon_runtime_dma_finish(e->tokens[i]);
    __atomic_store_n(&e->ready, 1, __ATOMIC_RELEASE);
    ++r->poll_idx;
  }
  r->base = NULL;
  r->cap = 0;
}

static void poll_active_rings_dma(hexagon_rt_team_t *team) {
  for (uint32_t t = team->retired; t != team->published; ++t) {
    hexagon_rt_team_task_t *task = team->tasks[t % HEXAGON_RT_TEAM_CAPACITY];
    if (task->ring.base) {
      master_ring_reclaim(&task->ring);
      master_ring_poll_dma(task);
    }
  }
}

static bool pump_active_rings(hexagon_rt_team_t *team, uint32_t max_steps,
                              uint32_t low_water) {
  bool pumped = false;
  for (uint32_t t = team->retired; t != team->published; ++t) {
    hexagon_rt_team_task_t *task = team->tasks[t % HEXAGON_RT_TEAM_CAPACITY];
    hexagon_rt_ring_t *r = &task->ring;
    if (!r->base)
      continue;
    uint32_t buffered = r->head - r->tail;
    if (low_water && buffered >= low_water)
      continue;
    if (master_ring_pump(task, max_steps))
      pumped = true;
  }
  return pumped;
}

void hexagon_rt_team_poll(hexagon_rt_team_t *team) {
  // Snapshot master_wake before polling so any wakeup triggered by a worker
  // racing with our poll is observed before we attempt to park.
  uint32_t wake_before = __atomic_load_n(&team->master_wake, __ATOMIC_SEQ_CST);
  // Mark completed DMAs ready (~5 cycles) so waiting workers can post HMX.
  poll_active_rings_dma(team);
  // Service all pending HMX requests first (smallest workgroup first so the
  // oldest ring tail entry releases first). Only pump during back-to-back HMX
  // if the ring dips below a low-water mark (keeps HMX-bound dispatches fed
  // without stalling attention or small-M linears behind ring_prepare bursts).
  bool ran_hmx = false;
  for (;;) {
    uint32_t best = UINT32_MAX;
    uint32_t best_wg = UINT32_MAX;
    for (uint32_t i = 0; i < team->created; ++i) {
      hexagon_rt_hmx_request_t *request = &team->workers[i].hmx;
      if (__atomic_load_n(&request->pending, __ATOMIC_ACQUIRE)) {
        uint32_t wg = team->workers[i].workgroup;
        if (best == UINT32_MAX || wg < best_wg) {
          best = i;
          best_wg = wg;
        }
      }
    }
    if (best == UINT32_MAX)
      break;
    ran_hmx = true;
    hexagon_rt_hmx_request_t *request = &team->workers[best].hmx;
    hexagon_rt_team_task_t *task = team->workers[best].task;
    uint64_t began = hexagon_runtime_zone_begin();
    request->run(request->argument);
    publish();
    uint64_t ended = hexagon_runtime_zone_begin();
    request->began = began;
    request->ended = ended;
    if (task) {
      if (!task->first_product_at)
        task->first_product_at = began;
      task->last_product_end = ended;
      task->product_ticks += ended - began;
    }
    bool freed_ring_slot = false;
    if (task && request->consumes_ring &&
        team->workers[best].ring_release_left > 0 &&
        --team->workers[best].ring_release_left == 0 &&
        team->workers[best].ring_entry_idx != UINT32_MAX) {
      hexagon_rt_ring_entry_t *e =
          &task->ring.entries[team->workers[best].ring_entry_idx];
      __atomic_store_n(&e->released, 1, __ATOMIC_RELEASE);
      team->workers[best].ring_entry_idx = UINT32_MAX;
      freed_ring_slot = true;
    }
    __atomic_store_n(&request->pending, 0, __ATOMIC_RELEASE);
    poll_active_rings_dma(team);
    if (freed_ring_slot)
      pump_active_rings(team, 1, /*low_water=*/8);
  }
  bool pumped_ring = false;
  if (!ran_hmx) {
    // Master is otherwise idle: pump 1 entry and return immediately so any
    // newly posted HMX request is serviced on the next poll without delay.
    pumped_ring = pump_active_rings(team, 1, /*low_water=*/0);
  }
  uint32_t count = team->published - team->retired;
  for (uint32_t i = 0; i < team->created; ++i) {
    uint32_t retired =
        __atomic_load_n(&team->workers[i].retired, __ATOMIC_ACQUIRE) -
        team->retired;
    if (retired < count)
      count = retired;
  }
  team->retired += count;
  // When > 5 HVX workers are active (pure-HVX tasks), park an idle master on
  // a futex so at most 6 hardware threads are active on V79; when <= 5 workers
  // are active for a serviced-HMX / weight-ring task, keep the master hot to
  // service sub-microsecond requests without futex wake/wait latency.
  if (!ran_hmx && !pumped_ring && team->published != team->retired) {
    if (team->spin_master) {
      relax();
      return;
    }
    __atomic_store_n(&team->master_sleeping, 1, __ATOMIC_SEQ_CST);
    bool busy =
        __atomic_load_n(&team->master_wake, __ATOMIC_SEQ_CST) != wake_before ||
        __atomic_load_n(&team->ring_waiters, __ATOMIC_SEQ_CST) != 0;
    for (uint32_t i = 0; i < team->created && !busy; ++i) {
      if (__atomic_load_n(&team->workers[i].hmx.pending, __ATOMIC_SEQ_CST)) {
        busy = true;
        break;
      }
    }
    for (uint32_t t = team->retired; t != team->published && !busy; ++t) {
      hexagon_rt_team_task_t *task = team->tasks[t % HEXAGON_RT_TEAM_CAPACITY];
      if (__atomic_load_n(&task->remaining, __ATOMIC_SEQ_CST) == 0) {
        busy = true;
      } else if (task->ring.base) {
        hexagon_rt_ring_t *r = &task->ring;
        if (r->poll_idx != r->head) {
          busy = true;
        } else if (r->tail != r->poll_idx &&
                   __atomic_load_n(
                       &r->entries[r->tail & HEXAGON_RT_RING_MASK].released,
                       __ATOMIC_SEQ_CST)) {
          busy = true;
        }
      }
    }
    if (!busy)
      qurt_futex_wait(&team->master_wake, (int)wake_before);
    __atomic_store_n(&team->master_sleeping, 0, __ATOMIC_SEQ_CST);
  }
}

static void wake_idle(hexagon_rt_team_t *team) {
  __atomic_fetch_add(&team->idle_wake, 1, __ATOMIC_SEQ_CST);
  if (__atomic_load_n(&team->sleeping, __ATOMIC_SEQ_CST))
    qurt_futex_wake(&team->idle_wake, HEXAGON_RT_TEAM_WORKERS);
}

void hexagon_rt_team_submit(hexagon_rt_team_t *team,
                            hexagon_rt_team_task_t *task) {
  CHECK(task->workers && task->workers <= team->created);
  CHECK(__atomic_load_n(&team->active, __ATOMIC_RELAXED));
  while (team->published - team->retired == HEXAGON_RT_TEAM_CAPACITY) {
    hexagon_rt_team_poll(team);
    relax();
  }
  task->next = 0;
  task->workgroups_returned = 0;
  __atomic_store_n(&task->started_at, 0, __ATOMIC_RELAXED);
  task->first_product_at = task->last_product_end = task->product_ticks = 0;
  if (task->ordered) {
    task->workgroups_retired = 0;
    // Atomic scalar stores prevent memset/vectorization from taking an HVX
    // context on the master while the six workers own them.
    for (uint32_t i = 0; i < HEXAGON_RT_COMPLETION_WINDOW; ++i)
      __atomic_store_n(&task->completed[i], 0, __ATOMIC_RELAXED);
  }
  if (task->ring.base) {
    CHECK(task->ring_prepare && task->ring.cap > 0);
    task->ring.head_byte = 0;
    task->ring.tail_byte = 0;
    task->ring.used_bytes = 0;
    __atomic_store_n(&task->ring.head, 0, __ATOMIC_RELAXED);
    task->ring.poll_idx = 0;
    __atomic_store_n(&task->ring.tail, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&task->ring.next_wg, 0, __ATOMIC_RELAXED);
    task->ring.needed_bytes = 0;
    task->ring.issued = task->ring.retired = task->ring.cursor = 0;
    task->ring.issue_idx = task->ring.batch_end = 0;
    for (uint32_t i = 0; i < HEXAGON_RT_RING_CAPACITY; ++i) {
      __atomic_store_n(&task->ring.entries[i].workgroup, UINT32_MAX,
                       __ATOMIC_RELAXED);
      __atomic_store_n(&task->ring.entries[i].ready, 0, __ATOMIC_RELAXED);
      __atomic_store_n(&task->ring.entries[i].released, 0, __ATOMIC_RELAXED);
    }
  }
  // A dispatch with one workgroup must not pin all such dispatches to the
  // same worker. Rotate the participating workers across the command buffer.
  bool allow_spin = task->spin_master && task->workers <= 5;
  if (team->published == team->retired) {
    team->spin_master = allow_spin;
  } else if (!allow_spin) {
    team->spin_master = false;
  }
  task->first_worker = team->published % team->created;
  task->remaining = team->created;
  task->error = 0;
  team->tasks[team->published % HEXAGON_RT_TEAM_CAPACITY] = task;
  publish();
  __atomic_fetch_add(&team->published, 1, __ATOMIC_SEQ_CST);
  wake_idle(team);
}

void hexagon_rt_team_report(const hexagon_rt_team_t *team) {
  for (uint32_t i = 0; i < team->created; ++i) {
    const hexagon_rt_worker_t *worker = &team->workers[i];
    FARF(ERROR,
         "HEXAGON-RUNTIME-HANG: worker %u: %s, workgroup %u, stage %u, HMX "
         "request %s",
         (unsigned)i, worker->task ? "in a task" : "idle",
         (unsigned)worker->workgroup, (unsigned)worker->stage,
         __atomic_load_n(&worker->hmx.pending, __ATOMIC_ACQUIRE) ? "pending"
                                                                 : "none");
  }
}

void hexagon_rt_team_drain(hexagon_rt_team_t *team) {
  while (team->retired != team->published) {
    hexagon_rt_team_poll(team);
    relax();
  }
}

void hexagon_rt_team_end(hexagon_rt_team_t *team) {
  hexagon_rt_team_drain(team);
  __atomic_store_n(&team->active, 0, __ATOMIC_SEQ_CST);
  wake_idle(team);
  while (__atomic_load_n(&team->parked, __ATOMIC_ACQUIRE) != team->created)
    relax();
}

static void await_dma(hexagon_rt_worker_t *worker, unsigned slot,
                      uint32_t channel);

void hexagon_runtime_workgroup_publish(
    const struct hexagon_executable_workgroup_state_t *workgroup_state) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  if (!worker) {
    publish();
    return;
  }
  CHECK(worker->task && worker->task->ordered && !worker->published &&
        (worker->stage & 1));
  publish_workgroup(worker->task, worker->workgroup);
  worker->published = true;
}

void hexagon_runtime_workgroup_wait(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t predecessor) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  if (!worker)
    return;
  CHECK(worker->task && worker->task->ordered);
  CHECK(worker->stage & 1);
  predecessor += worker->base;
  CHECK(predecessor < worker->workgroup);
  // A previous output of this worker may itself be in the waited prefix.
  // Retire it before waiting for another worker to advance the prefix.
  for (unsigned slot = 0; slot < 2; ++slot)
    if (worker->dma[slot][1].busy && worker->dma[slot][1].publish &&
        worker->dma[slot][1].owner <= predecessor)
      await_dma(worker, slot, 1);
  while (__atomic_load_n(&worker->task->workgroups_retired, __ATOMIC_ACQUIRE) <=
         predecessor)
    relax();
}

void hexagon_runtime_workgroup_rebase(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t base) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  if (worker)
    worker->base = base;
}

static void count_returned(hexagon_rt_team_task_t *task) {
  publish();
  __atomic_fetch_add(&task->workgroups_returned, 1, __ATOMIC_RELEASE);
}

void hexagon_runtime_returned_add(
    const struct hexagon_executable_workgroup_state_t *workgroup_state) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  if (!worker)
    return;
  // A pipelined workgroup's outputs may still be in flight: it returned once
  // they land (await_dma).
  unsigned slot = worker->stage >> 1;
  if (worker->task->prepare && worker->dma[slot][1].busy &&
      worker->dma[slot][1].owner == worker->workgroup) {
    worker->dma[slot][1].returned = true;
    return;
  }
  count_returned(worker->task);
}

void hexagon_runtime_returned_wait(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t value) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  if (!worker)
    return;
  // This worker's own uncounted workgroups may be among those awaited.
  for (unsigned slot = 0; slot < 2; ++slot)
    if (worker->dma[slot][1].busy && worker->dma[slot][1].returned)
      await_dma(worker, slot, 1);
  uint64_t waited = hexagon_rt_timeline_now();
  while (__atomic_load_n(&worker->task->workgroups_returned,
                         __ATOMIC_ACQUIRE) < value)
    relax();
  hexagon_rt_team_event(HEXAGON_RT_EVENT_LEVEL, worker->workgroup, waited,
                        hexagon_rt_timeline_now());
  // Past its level's wait: claim the next workgroup the worker put off
  // (workgroup_level) and prepare it in the other slot, as before an execute.
  if (worker->ahead == AHEAD_PENDING) {
    worker->ahead = NO_KEY;
    uint32_t next;
    if (claim_workgroup(worker->task, &next)) {
      uint32_t stage = worker->stage, index = worker->workgroup;
      prepare_workgroup(worker, next, worker->slice, (stage >> 1) ^ 1);
      worker->stage = stage;
      worker->workgroup = index;
      worker->ahead = next;
    }
  }
}

void hexagon_runtime_workgroup_level(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t first, uint32_t end) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  CHECK(worker && worker->task && worker->task->prepare &&
        !(worker->stage & 1) && first <= worker->workgroup &&
        worker->workgroup < end);
  worker->level[worker->stage >> 1][0] = first;
  worker->level[worker->stage >> 1][1] = end;
}

// Another call's output from the slot `key` takes, whose storage there may
// overlap `key`'s. The merged dispatch keeps the two slots apart.
static void await_other_output(hexagon_rt_worker_t *worker, unsigned slot,
                               uint32_t key) {
  if (worker->dma[slot][1].busy && worker->dma[slot][1].key != key)
    await_dma(worker, slot, 1);
}

uint32_t hexagon_runtime_workgroup_prepare_now(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t key, uint32_t value) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  CHECK(worker && worker->task && worker->task->prepare &&
        !(worker->stage & 1) && key != NO_KEY);
  unsigned slot = worker->stage >> 1;
  worker->key[slot] = key;
  // Preparing must not wait for a workgroup: put off until the execute. Nor
  // may it queue its DMA ahead of the loads of the workgroup this worker
  // runs first, put off to its execute: it then asks again past them
  // (workgroup_prepared).
  if (worker->late[slot ^ 1] ||
      __atomic_load_n(&worker->task->workgroups_returned, __ATOMIC_ACQUIRE) <
          value) {
    worker->late[slot] = true;
    return 0;
  }
  await_other_output(worker, slot, key);
  return 1;
}

uint32_t hexagon_runtime_workgroup_prepare_late(
    const struct hexagon_executable_workgroup_state_t *workgroup_state) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  CHECK(worker && worker->task && worker->task->prepare && (worker->stage & 1));
  unsigned slot = worker->stage >> 1;
  if (!worker->late[slot])
    return 0;
  worker->late[slot] = false;
  await_other_output(worker, slot, worker->key[slot]);
  worker->stage = slot << 1;
  return 1;
}

void hexagon_runtime_workgroup_prepared(
    const hexagon_executable_workgroup_state_t *workgroup_state) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  CHECK(worker && worker->task && !(worker->stage & 1));
  hexagon_rt_vtcm_partition_reset(workgroup_state->vtcm_partition);
  worker->stage |= 1;
  // The worker's next workgroup, put off because its level could not start
  // yet, asks again: during this one's execute, past this one's level.
  unsigned slot = worker->stage >> 1, other = slot ^ 1;
  if (worker->late[other]) {
    uint32_t stage = worker->stage, index = worker->workgroup;
    prepare_workgroup(worker, worker->held[other], worker->slice, other);
    worker->stage = stage;
    worker->workgroup = index;
  }
}

uint32_t hexagon_runtime_workgroup_stage(
    const struct hexagon_executable_workgroup_state_t *workgroup_state) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  if (!worker) {
    CHECK(workgroup_state->vtcm_partition->task &&
          workgroup_state->vtcm_partition->task->ring.base);
    return 0;
  }
  CHECK(worker->task);
  return worker->stage;
}

void *hexagon_runtime_vtcm_input(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    size_t scratch_end, size_t nbytes) {
  const hexagon_rt_vtcm_partition_t *partition =
      workgroup_state->vtcm_partition;
  if (partition->input_base) {
    CHECK(nbytes <= partition->input_size);
    return partition->input_base;
  }
  size_t slot = partition->worker ? (partition->worker->stage >> 1) : 0;
  size_t aligned = (nbytes + 2047u) & ~(size_t)2047u;
  CHECK(aligned <= partition->persistent_size);
  size_t offset = slot ? (partition->persistent_size - aligned) : scratch_end;
  return hexagon_runtime_vtcm_persistent(workgroup_state, offset, nbytes);
}

uint32_t hexagon_runtime_ring_is_master(
    const struct hexagon_executable_workgroup_state_t *workgroup_state) {
  return workgroup_state->vtcm_partition->worker == NULL ? 1u : 0u;
}

void hexagon_runtime_ring_skip(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t end_workgroup) {
  hexagon_rt_team_task_t *task = workgroup_state->vtcm_partition->task;
  CHECK(workgroup_state->vtcm_partition->worker == NULL && task &&
        task->ring.base);
  task->ring.skip_to = end_workgroup;
}

uint32_t hexagon_runtime_ring_alloc(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t bytes, uint32_t fast_end_workgroup) {
  (void)fast_end_workgroup;
  hexagon_rt_vtcm_partition_t *partition = workgroup_state->vtcm_partition;
  hexagon_rt_team_task_t *task = partition->task;
  CHECK(partition->worker == NULL && task && task->ring.base);
  hexagon_rt_ring_t *r = &task->ring;
  uint32_t aligned = (bytes + 2047u) & ~2047u;
  CHECK(aligned > 0 && aligned <= r->cap);
  uint32_t offset, reserved, new_head_byte;
  if (!ring_try_alloc_bytes(r, aligned, &offset, &reserved, &new_head_byte)) {
    r->alloc_failed = true;
    return 0u;
  }
  hexagon_rt_ring_entry_t *e = &r->entries[r->active_idx];
  e->offset = offset;
  e->usable_bytes = aligned;
  e->reserved_bytes = reserved;
  r->active_ptr = r->base + offset;
  r->active_reserved = new_head_byte;
  r->alloc_called = true;
  partition->input_base = r->active_ptr;
  partition->input_size = aligned;
  return 1u;
}

uint32_t hexagon_runtime_ring_acquire(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t workgroup, uint32_t release_hmx_count) {
  hexagon_rt_vtcm_partition_t *partition = workgroup_state->vtcm_partition;
  hexagon_rt_worker_t *worker = partition->worker;
  CHECK(worker && worker->task && worker->task->ring.base);
  hexagon_rt_ring_t *r = &worker->task->ring;
  if (__atomic_load_n(&r->next_wg, __ATOMIC_ACQUIRE) <= workgroup) {
    __atomic_fetch_add(&worker->team->ring_waiters, 1, __ATOMIC_SEQ_CST);
    wake_master(worker->team);
    while (__atomic_load_n(&r->next_wg, __ATOMIC_ACQUIRE) <= workgroup &&
           !__atomic_load_n(&worker->task->error, __ATOMIC_ACQUIRE))
      relax();
    __atomic_fetch_sub(&worker->team->ring_waiters, 1, __ATOMIC_SEQ_CST);
  }
  int err = __atomic_load_n(&worker->task->error, __ATOMIC_ACQUIRE);
  if (err) {
    worker->ring_entry_idx = UINT32_MAX;
    worker->ring_release_left = 0;
    partition->input_base = NULL;
    partition->input_size = 0;
    return (uint32_t)err;
  }
  for (;;) {
    uint32_t tail = __atomic_load_n(&r->tail, __ATOMIC_ACQUIRE);
    uint32_t head = __atomic_load_n(&r->head, __ATOMIC_ACQUIRE);
    if (head - tail > HEXAGON_RT_RING_CAPACITY)
      continue;
    for (uint32_t i = tail; i != head; ++i) {
      uint32_t idx = i & HEXAGON_RT_RING_MASK;
      hexagon_rt_ring_entry_t *e = &r->entries[idx];
      if (__atomic_load_n(&e->workgroup, __ATOMIC_ACQUIRE) == workgroup) {
        worker->ring_entry_idx = idx;
        worker->ring_release_left = release_hmx_count;
        partition->input_base = r->base + e->offset;
        partition->input_size = e->usable_bytes;
        return 0u;
      }
    }
    break;
  }
  // Master skipped this workgroup (e.g. an A-staging workgroup with 0 DMAs).
  // Provide a valid aligned VTCM pointer for dead entry-block vtcm_input calls;
  // this workgroup will not dereference it or call dma_await(0).
  worker->ring_entry_idx = UINT32_MAX;
  worker->ring_release_left = 0;
  partition->input_base = r->base;
  partition->input_size = SIZE_MAX;
  return 0u;
}

void hexagon_runtime_ring_release(
    const struct hexagon_executable_workgroup_state_t *workgroup_state) {
  hexagon_rt_vtcm_partition_t *partition = workgroup_state->vtcm_partition;
  hexagon_rt_worker_t *worker = partition->worker;
  CHECK(worker && worker->task);
  partition->input_base = NULL;
  partition->input_size = 0;
  worker->ring_release_left = 0;
  if (worker->ring_entry_idx != UINT32_MAX) {
    hexagon_rt_ring_entry_t *e =
        &worker->task->ring.entries[worker->ring_entry_idx];
    __atomic_store_n(&e->released, 1, __ATOMIC_SEQ_CST);
    worker->ring_entry_idx = UINT32_MAX;
    wake_master(worker->team);
  }
}

void hexagon_runtime_workgroup_dma_save(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t token, uint32_t channel) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  if (!worker) {
    hexagon_rt_team_task_t *task = workgroup_state->vtcm_partition->task;
    CHECK(task && task->ring.base && channel == 0);
    if (token == HEXAGON_RT_DMA_ERROR) {
      record_error(task, AEE_EFAILED);
      return;
    }
    hexagon_rt_ring_entry_t *e = &task->ring.entries[task->ring.active_idx];
    CHECK(e->token_count < HEXAGON_RT_CHANNEL_TRANSFERS);
    e->tokens[e->token_count++] = token;
    return;
  }
  if (token == HEXAGON_RT_DMA_ERROR) {
    record_error(worker->task, AEE_EFAILED);
  }
  CHECK(worker && worker->task && worker->task->prepare && channel < 2);
  CHECK((worker->stage & 1) == channel);
  unsigned slot = worker->stage >> 1;
  // A workgroup's inputs, each loaded into its own storage, share the slot.
  CHECK(!worker->dma[slot][channel].busy ||
        (worker->dma[slot][channel].owner == worker->workgroup &&
         worker->dma[slot][channel].count < HEXAGON_RT_CHANNEL_TRANSFERS));
  if (!worker->dma[slot][channel].busy)
    worker->dma[slot][channel].count = 0;
  worker->dma[slot][channel].tokens[worker->dma[slot][channel].count++] = token;
  worker->dma[slot][channel].owner = worker->workgroup;
  worker->dma[slot][channel].key = worker->key[slot];
  worker->dma[slot][channel].busy = true;
  worker->dma[slot][channel].publish = false;
  worker->dma[slot][channel].returned = false;
}

static void await_dma(hexagon_rt_worker_t *worker, unsigned slot,
                      uint32_t channel) {
  if (!worker->dma[slot][channel].busy)
    return;
  uint64_t began = hexagon_runtime_zone_begin();
  for (uint32_t i = 0; i < worker->dma[slot][channel].count; ++i)
    hexagon_runtime_dma_finish(worker->dma[slot][channel].tokens[i]);
  hexagon_runtime_zone_end("dma_wait", began);
  hexagon_rt_team_event(channel ? HEXAGON_RT_EVENT_DMA_OUT
                                : HEXAGON_RT_EVENT_DMA_IN,
                        worker->dma[slot][channel].owner, began,
                        hexagon_rt_timeline_now());
  worker->dma[slot][channel].busy = false;
  worker->dma[slot][channel].count = 0;
  if (worker->dma[slot][channel].publish)
    publish_workgroup(worker->task, worker->dma[slot][channel].owner);
  worker->dma[slot][channel].publish = false;
  if (worker->dma[slot][channel].returned)
    count_returned(worker->task);
  worker->dma[slot][channel].returned = false;
}

void hexagon_runtime_workgroup_dma_await(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t channel) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
  CHECK(worker && worker->task && worker->task->prepare && channel < 2);
  CHECK(worker->stage & 1);
  if (channel == 0 && worker->ring_entry_idx != UINT32_MAX) {
    hexagon_rt_ring_entry_t *e =
        &worker->task->ring.entries[worker->ring_entry_idx];
    if (!__atomic_load_n(&e->ready, __ATOMIC_ACQUIRE)) {
      uint64_t began = hexagon_runtime_zone_begin();
      while (!__atomic_load_n(&e->ready, __ATOMIC_ACQUIRE))
        relax();
      hexagon_runtime_zone_end("dma_wait", began);
    }
    return;
  }
  unsigned slot = worker->stage >> 1;
  // The first await of a workgroup's inputs waits for all of them.
  CHECK(channel || worker->dma[slot][0].owner == worker->workgroup);
  await_dma(worker, slot, channel);
}

void hexagon_runtime_workgroup_dma_drain(void) {
  hexagon_rt_worker_t *worker = qurt_tls_get_specific(worker_key);
  CHECK(worker && worker->task);
  for (unsigned slot = 0; slot < 2; ++slot)
    for (unsigned channel = 0; channel < 2; ++channel)
      await_dma(worker, slot, channel);
}

static void *post(hexagon_rt_worker_t *worker, void (*run)(void *),
                  void *argument, bool consumes_ring) {
  CHECK(worker->stage & 1);
  hexagon_rt_hmx_request_t *request = &worker->hmx;
  CHECK(!request->leased);
  request->leased = true;
  request->consumes_ring = consumes_ring;
  request->run = run;
  request->argument = argument;
  request->posted = hexagon_rt_timeline_now();
  publish();
  __atomic_store_n(&request->pending, 1, __ATOMIC_RELEASE);
  wake_master(worker->team);
  return request;
}

void *hexagon_runtime_hmx_post(void (*run)(void *), void *argument) {
  hexagon_rt_worker_t *worker = qurt_tls_get_specific(worker_key);
  if (!worker) {
    run(argument);
    return NULL;
  }
  return post(worker, run, argument, /*consumes_ring=*/true);
}

void *hexagon_runtime_hmx_post_config(void (*run)(void *), void *argument) {
  hexagon_rt_worker_t *worker = qurt_tls_get_specific(worker_key);
  if (!worker) {
    run(argument);
    return NULL;
  }
  return post(worker, run, argument, /*consumes_ring=*/false);
}

void *hexagon_runtime_hmx_post_copy(void (*run)(void *), const void *argument,
                                    uint32_t bytes) {
  CHECK(bytes <= HEXAGON_RT_HMX_ARGUMENT_BYTES);
  hexagon_rt_worker_t *worker = qurt_tls_get_specific(worker_key);
  if (!worker) {
    run((void *)argument);
    return NULL;
  }
  CHECK(worker->stage & 1);
  CHECK(!worker->hmx.leased);
  memcpy(worker->hmx.storage, argument, bytes);
  return post(worker, run, worker->hmx.storage, /*consumes_ring=*/true);
}

void hexagon_runtime_hmx_await(void *opaque) {
  hexagon_rt_hmx_request_t *request = opaque;
  if (!request)
    return;
  CHECK(request->leased);
  uint64_t awaited = hexagon_rt_timeline_now();
  while (__atomic_load_n(&request->pending, __ATOMIC_ACQUIRE))
    relax();
  request->leased = false;
  if (hexagon_rt_timeline) {
    hexagon_rt_worker_t *worker = qurt_tls_get_specific(worker_key);
    uint32_t workgroup = worker ? worker->workgroup : UINT32_MAX;
    hexagon_rt_team_event(HEXAGON_RT_EVENT_HMX_QUEUE, workgroup,
                          request->posted, request->began);
    hexagon_rt_team_event(HEXAGON_RT_EVENT_HMX_RUN, workgroup,
                          request->began, request->ended);
    hexagon_rt_team_event(HEXAGON_RT_EVENT_HMX_AWAIT, workgroup, awaited,
                          hexagon_rt_timeline_now());
  }
}

