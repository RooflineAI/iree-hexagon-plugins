// Copyright 2026 RooflineAI GmbH
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/dsp/rt/worker_team.h"
#include "hexagon/dsp/rt/profiler.h"
#include "hexagon/dsp/rt/vtcm_partition.h"

#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_perf.h"
#include "qurt.h"

// UserDMA runtime import.
// rt/dma.h: generated code's tokens, HEXAGON_RT_DMA_DONE among them.
extern void hexagon_runtime_dma_finish(uint32_t token);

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
};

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
  if (task->prepare && worker->prepare_error[slot]) {
    await_dma(worker, slot, 0);
  } else {
    uint64_t started = hexagon_rt_timeline_now();
    record_error(task, task->run(task->context, index, slice, worker));
    hexagon_rt_team_event(HEXAGON_RT_EVENT_EXECUTE, index, started,
                          hexagon_rt_timeline_now());
  }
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
            uint32_t next;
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
    __atomic_fetch_sub(&task->remaining, 1, __ATOMIC_RELEASE);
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

void hexagon_rt_team_poll(hexagon_rt_team_t *team) {
  for (uint32_t i = 0; i < team->created; ++i) {
    hexagon_rt_hmx_request_t *request = &team->workers[i].hmx;
    if (__atomic_load_n(&request->pending, __ATOMIC_ACQUIRE)) {
      hexagon_rt_team_task_t *task = team->workers[i].task;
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
      __atomic_store_n(&request->pending, 0, __ATOMIC_RELEASE);
    }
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
  // A dispatch with one workgroup must not pin all such dispatches to the
  // same worker. Rotate the participating workers across the command buffer.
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
  CHECK(worker && worker->task);
  return worker->stage;
}

void hexagon_runtime_workgroup_dma_save(
    const struct hexagon_executable_workgroup_state_t *workgroup_state,
    uint32_t token, uint32_t channel) {
  hexagon_rt_worker_t *worker = workgroup_state->vtcm_partition->worker;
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
                  void *argument) {
  CHECK(worker->stage & 1);
  hexagon_rt_hmx_request_t *request = &worker->hmx;
  CHECK(!request->leased);
  request->leased = true;
  request->run = run;
  request->argument = argument;
  request->posted = hexagon_rt_timeline_now();
  publish();
  __atomic_store_n(&request->pending, 1, __ATOMIC_RELEASE);
  return request;
}

void *hexagon_runtime_hmx_post(void (*run)(void *), void *argument) {
  hexagon_rt_worker_t *worker = qurt_tls_get_specific(worker_key);
  if (!worker) {
    run(argument);
    return NULL;
  }
  return post(worker, run, argument);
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
  return post(worker, run, worker->hmx.storage);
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
