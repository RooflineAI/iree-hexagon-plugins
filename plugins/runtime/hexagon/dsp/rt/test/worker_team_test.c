// Copyright 2026 RooflineAI GmbH
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HAP_farf.h"
#include "hexagon/dsp/rt/dma.h"
#include "hexagon/dsp/rt/vtcm_partition.h"
#include "hexagon/dsp/rt/worker_team.h"

#include "hexagon_types.h"
#include "hvx_hexagon_protos.h"
#include "qurt.h"

#define GROUPS 64
#define TASKS 18
#define WORDS 32
#define TASK_WORDS (2 * GROUPS * WORDS + HEXAGON_RT_TEAM_WORKERS * 4 * WORDS)

struct outputs {
  uint32_t visits[GROUPS];
  uint32_t values[GROUPS];
  uint32_t workers;
  qurt_thread_t master;
  bool fail;
  bool chain;
  bool pipeline;
  uint32_t *source;
  uint32_t *result;
  uint32_t *buffers;
  uint32_t prepared[GROUPS];
  uint32_t lookahead;
};

struct product {
  qurt_thread_t master;
  uint32_t value;
  bool wrong_thread;
};

static void product(void *argument) {
  struct product *p = argument;
  p->wrong_thread = qurt_thread_get_id() != p->master;
  p->value += 7;
}

struct copied_product {
  struct product *out;
  uint32_t *ready;
  uint32_t value;
};

static void copied_product(void *argument) {
  const struct copied_product *copy = argument;
  while (!__atomic_load_n(copy->ready, __ATOMIC_ACQUIRE))
    __asm__ __volatile__("pause(#16)");
  copy->out->wrong_thread = qurt_thread_get_id() != copy->out->master;
  copy->out->value = copy->value + 13;
}

static int prepare(void *argument, uint32_t index, uint32_t worker,
                   struct hexagon_rt_worker_s *self) {
  struct outputs *out = argument;
  // The state a dispatch's workgroup gets: its partition names the worker.
  hexagon_rt_vtcm_partition_t partition = {.worker = self};
  hexagon_executable_workgroup_state_t state = {.vtcm_partition = &partition};
  uint32_t stage = hexagon_runtime_workgroup_stage(&state);
  if ((stage & 1) || worker >= out->workers)
    return 21;
  unsigned slot = stage >> 1;
  uint32_t *buffer = out->buffers + (worker * 4 + slot) * WORDS;
  int status = 0;
  uint32_t token;
  if (index % 4 == 1) {
    // Both ends in the pool's VTCM, a row of whole vectors: copied at once,
    // the done token through the channel.
    token = hexagon_runtime_dma2d_start_now(out->source + index * WORDS, 1,
                                            buffer, 1, WORDS * 4, 1, WORDS * 4,
                                            WORDS * 4, true, true, false, 0,
                                            &status);
    if (token != HEXAGON_RT_DMA_DONE)
      return 25;
  } else if (index % 4 == 3) {
    // Rows of half a vector: a DMA, its token through the channel.
    token = hexagon_runtime_dma2d_start_now(out->source + index * WORDS, 1,
                                            buffer, 1, WORDS * 2, 2, WORDS * 2,
                                            WORDS * 2, true, true, false, 0,
                                            &status);
    if (token == HEXAGON_RT_DMA_DONE)
      return 26;
  } else {
    token = hexagon_rt_dma_token(
        hexagon_runtime_dma_start(out->source + index * WORDS, 1, buffer, 1,
                                  WORDS * 4, true, true, &status));
  }
  if (status)
    return 22;
  hexagon_runtime_workgroup_dma_save(&state, token, 0);
  __atomic_fetch_add(&out->prepared[index], 1, __ATOMIC_RELAXED);
  return 0;
}

static int run(void *argument, uint32_t index, uint32_t worker,
               struct hexagon_rt_worker_s *self) {
  struct outputs *out = argument;
  // The state a dispatch's workgroup gets: its partition names the worker.
  hexagon_rt_vtcm_partition_t partition = {.worker = self};
  hexagon_executable_workgroup_state_t state = {.vtcm_partition = &partition};
  if (worker >= out->workers)
    return 11;
  uint32_t *output = NULL;
  if (out->pipeline) {
    uint32_t stage = hexagon_runtime_workgroup_stage(&state);
    if (!(stage & 1) || out->prepared[index] != 1)
      return 23;
    unsigned slot = stage >> 1;
    hexagon_runtime_workgroup_dma_await(&state, 0);
    uint32_t *input = out->buffers + (worker * 4 + slot) * WORDS;
    for (unsigned k = 0; k < WORDS; ++k)
      if (input[k] != index + k)
        return 24;
    for (unsigned k = index + 1; k < GROUPS; ++k)
      if (__atomic_load_n(&out->prepared[k], __ATOMIC_RELAXED)) {
        __atomic_fetch_add(&out->lookahead, 1, __ATOMIC_RELAXED);
        break;
      }
    hexagon_runtime_workgroup_dma_await(&state, 1);
    output = out->buffers + (worker * 4 + 2 + slot) * WORDS;
    for (unsigned k = 0; k < WORDS; ++k)
      output[k] = input[k] + 7;
  }
  // A later workgroup waits on an earlier one: claiming in order must make
  // progress even when every worker is in such a wait.
  if (index && (out->chain || index == GROUPS - 1)) {
    hexagon_runtime_workgroup_wait(&state, index - 1);
    for (unsigned i = 0; i < index; ++i)
      if (out->visits[i] != 1 || out->values[i] != i + 7)
        return 14;
    if (out->pipeline && out->chain)
      for (unsigned i = 0; i < index; ++i)
        for (unsigned k = 0; k < WORDS; ++k)
          if (out->result[i * WORDS + k] != i + k + 7)
            return 25;
  }
  // Let later groups finish out of order and fill the bounded completion
  // window while its first group is still running.
  if (!out->chain && index == 0)
    for (unsigned i = 0; i < 2000; ++i)
      __asm__ __volatile__("pause(#16)");
  struct product p = {.master = out->master, .value = index};
  void *request = hexagon_runtime_hmx_post(product, &p);
  // Exercise HVX ownership while the master services the request. Each
  // begin/end cycle must release these contexts so the master can use HVX.
  volatile HVX_Vector vector = Q6_V_vsplat_R(index);
  (void)vector;
  hexagon_runtime_hmx_await(request);
  if (p.wrong_thread || p.value != index + 7)
    return 12;
  out->values[index] = p.value;
  uint32_t ready = 0;
  struct copied_product copy = {&p, &ready, index};
  request = hexagon_runtime_hmx_post_copy(copied_product, &copy, sizeof(copy));
  // Force the master to read the descriptor only after its source changed.
  copy.value = UINT32_MAX;
  __atomic_store_n(&ready, 1, __ATOMIC_RELEASE);
  hexagon_runtime_hmx_await(request);
  if (p.wrong_thread || p.value != index + 13)
    return 13;
  __atomic_fetch_add(&out->visits[index], 1, __ATOMIC_RELEASE);
  if (out->pipeline) {
    __asm__ __volatile__("syncht" ::: "memory");
    int status = 0;
    uint32_t token =
        hexagon_runtime_dma_start(output, 1, out->result + index * WORDS, 1,
                                  WORDS * 4, true, true, &status);
    if (status)
      return 26;
    hexagon_runtime_workgroup_dma_save(&state, hexagon_rt_dma_token(token), 1);
  }
  if (!out->chain) {
    hexagon_runtime_workgroup_publish(&state);
    if (index == 0)
      for (unsigned i = 0; i < 2000; ++i)
        __asm__ __volatile__("pause(#16)");
  }
  return out->fail && index == 3 ? 17 : 0;
}

// Wrap both queues and reuse VTCM. The final partial descriptor and the
// second transfer must both be visible on return from await. Vary the
// source so reusing a stale slot fails the comparison.
#define STREAM_BYTES (128 * 1024 + 128)
#define EXTRA_BYTES (64 * 1024 + 128)
#define ENTRY_BYTES (STREAM_BYTES + EXTRA_BYTES)
#define RING_BYTES (6 * (128 + 2) * 1024)
static uint8_t inputs[7][ENTRY_BYTES] __attribute__((aligned(128)));

// Alternate long and short inputs so completed lanes leave a batch at
// different times, including an entry that uses only direct transfers.
static uint32_t stream_bytes(uint32_t index) {
  switch (index % 4) {
    case 1: return 64 * 1024 + 128;
    case 2: return 64 * 1024;
    default: return STREAM_BYTES;
  }
}

// Alternate paired, single and direct transfers in the same ring.
static uint32_t extra_bytes(uint32_t index) {
  return index % 4 == 0 ? EXTRA_BYTES : 128;
}

static int ring_prepare(void *context, uint32_t index) {
  hexagon_rt_vtcm_partition_t partition = {.task = context};
  hexagon_executable_workgroup_state_t state = {.vtcm_partition = &partition};
  uint32_t length = stream_bytes(index);
  if (!hexagon_runtime_ring_alloc(&state, length + extra_bytes(index), GROUPS))
    return 0;
  uint8_t *src = inputs[index % 7];
  char *dst = partition.input_base;
  uint32_t token = hexagon_runtime_ring_dma_start(&state, src, dst,
                                                 length, false);
  hexagon_runtime_workgroup_dma_save(&state, token, 0);
  token = hexagon_runtime_ring_dma_start(
      &state, src + length, dst + length, extra_bytes(index), false);
  hexagon_runtime_workgroup_dma_save(&state, token, 0);
  return 0;
}

static int no_prepare(void *context, uint32_t index, uint32_t worker,
                      struct hexagon_rt_worker_s *self) {
  return 0;
}

static int ring_run(void *context, uint32_t index, uint32_t worker,
                    struct hexagon_rt_worker_s *self) {
  hexagon_rt_vtcm_partition_t partition = {.worker = self};
  hexagon_executable_workgroup_state_t state = {.vtcm_partition = &partition};
  int err = hexagon_runtime_ring_acquire(&state, index, 0);
  if (err)
    return err;
  hexagon_runtime_workgroup_dma_await(&state, 0);
  int result = memcmp(partition.input_base, inputs[index % 7],
                      stream_bytes(index) + extra_bytes(index));
  hexagon_runtime_ring_release(&state);
  return result ? 31 : 0;
}

static int test_ring(hexagon_rt_team_t *team, char *base, uint32_t groups,
                     uint32_t capacity) {
  for (unsigned i = 0; i < 7; ++i)
    for (unsigned j = 0; j < ENTRY_BYTES; ++j)
      inputs[i][j] = i + j + (j >> 16);
  hexagon_rt_team_task_t task = {.run = ring_run,
                                 .prepare = no_prepare,
                                 .ring_prepare = ring_prepare,
                                 .context = &task,
                                 .workgroups = groups,
                                 .workers = 4,
                                 .ring = {.base = base, .cap = capacity}};
  hexagon_rt_team_begin(team);
  hexagon_rt_team_submit(team, &task);
  hexagon_rt_team_end(team);
  hexagon_rt_ring_drain(&task);
  uint32_t expected = 0;
  for (uint32_t i = 0; i < groups; ++i) {
    uint32_t bytes = stream_bytes(i);
    if (bytes > 65536)
      expected += (bytes + 65535) / 65536;
    if (extra_bytes(i) > 65536)
      expected += (extra_bytes(i) + 65535) / 65536;
  }
  if (task.error || task.ring.issued != expected || task.ring.retired != expected)
    return 31;
  return 0;
}

static int run_test(int argc, char **argv) {
  (void)argc;
  (void)argv;
  // A real token equal to the done token waits on its ring slot.
  if (hexagon_rt_dma_token(HEXAGON_RT_DMA_DONE) != 0x7FFFFFFFu ||
      hexagon_rt_dma_token(5) != 5) {
    FARF(ALWAYS, "dma token mapping wrong");
    return 1;
  }
  hexagon_rt_team_t *team;
  int error = hexagon_rt_team_create(&team);
  if (error) {
    FARF(ALWAYS, "worker team create failed: %d", error);
    return 1;
  }
  hexagon_rt_vtcm_partition_t storage;
  _Static_assert(TASK_WORDS * TASKS * sizeof(uint32_t) <= RING_BYTES,
                 "VTCM must also fit the pipeline test");
  hexagon_rt_acquire_vtcm_partition(RING_BYTES,
                                    "worker pipeline test", &storage);
  static struct outputs outputs[TASKS];
  static hexagon_rt_team_task_t tasks[TASKS];
  int result = test_ring(team, (char *)storage.base, GROUPS, RING_BYTES);
  // A partial final batch and a ring too small for a full stripe group
  // must drain without waiting for another workgroup.
  if (!result)
    result = test_ring(team, (char *)storage.base, GROUPS - 1, RING_BYTES);
  if (!result)
    result = test_ring(team, (char *)storage.base, GROUPS - 3, RING_BYTES / 2);
  for (unsigned call = 0; call < 100 && !result; ++call) {
    memset(outputs, 0, sizeof(outputs));
    memset(tasks, 0, sizeof(tasks));
    uint32_t *data = (uint32_t *)storage.base;
    for (unsigned i = 0; i < TASKS; ++i) {
      outputs[i].source = data + i * TASK_WORDS;
      outputs[i].result = outputs[i].source + GROUPS * WORDS;
      outputs[i].buffers = outputs[i].result + GROUPS * WORDS;
      outputs[i].pipeline = i % 3 == 2;
      for (unsigned j = 0; j < GROUPS; ++j)
        for (unsigned k = 0; k < WORDS; ++k) {
          outputs[i].source[j * WORDS + k] = j + k;
          outputs[i].result[j * WORDS + k] = UINT32_MAX;
        }
    }
    __asm__ __volatile__("syncht" ::: "memory");
    hexagon_rt_team_begin(team);
    // More tasks than queue slots, with several workgroup counts and VTCM
    // slice counts. Includes an empty dispatch and a failed workgroup.
    for (unsigned i = 0; i < TASKS; ++i) {
      outputs[i].workers = i % HEXAGON_RT_TEAM_WORKERS + 1;
      outputs[i].master = qurt_thread_get_id();
      outputs[i].fail = i == 7;
      outputs[i].chain = (i + call) % 2;
      tasks[i] = (hexagon_rt_team_task_t){
          .run = run,
          .prepare = outputs[i].pipeline ? prepare : NULL,
          .context = &outputs[i],
          .workgroups = i == 0 ? 0 : GROUPS,
          .workers = outputs[i].workers,
          .ordered = true};
      hexagon_rt_team_submit(team, &tasks[i]);
    }
    hexagon_rt_team_end(team);
    for (unsigned i = 0; i < TASKS; ++i) {
      if (!hexagon_rt_team_complete(&tasks[i]) ||
          tasks[i].error != (outputs[i].fail ? 17 : 0))
        result = 2;
      for (unsigned j = 0; j < tasks[i].workgroups; ++j)
        if (outputs[i].visits[j] != 1 || outputs[i].values[j] != j + 7)
          result = 3;
      if (outputs[i].pipeline) {
        if (!outputs[i].lookahead)
          result = 4;
        for (unsigned j = 0; j < tasks[i].workgroups; ++j)
          for (unsigned k = 0; k < WORDS; ++k)
            if (outputs[i].prepared[j] != 1 ||
                outputs[i].result[j * WORDS + k] != j + k + 7)
              result = 5;
      }
    }
    if (result) {
      printf("failed call %u\n", call);
      for (unsigned i = 0; i < TASKS; ++i) {
        printf("task %u error %d pipeline %u chain %u ahead %u\n", i,
               tasks[i].error, outputs[i].pipeline, outputs[i].chain,
               (unsigned)outputs[i].lookahead);
        if (!outputs[i].pipeline)
          continue;
        for (unsigned j = 0; j < tasks[i].workgroups; ++j) {
          if (outputs[i].prepared[j] != 1 ||
              outputs[i].result[j * WORDS] != j + 7) {
            printf("first bad item %u prepared %u result %u visits %u\n", j,
                   (unsigned)outputs[i].prepared[j],
                   (unsigned)outputs[i].result[j * WORDS],
                   (unsigned)outputs[i].visits[j]);
            break;
          }
        }
      }
    }
    volatile HVX_Vector vector = Q6_V_vsplat_R(call);
    (void)vector;
  }
  hexagon_rt_team_destroy(team);
  hexagon_rt_release_vtcm_partition(NULL, &storage);
  printf("worker team: %s (%d)\n", result ? "FAIL" : "PASS", result);
  return result;
}

struct run_args {
  int argc;
  char **argv;
  int rc;
};

static void run_thread(void *arg) {
  struct run_args *args = arg;
  args->rc = run_test(args->argc, args->argv);
  qurt_thread_exit(0);
}

// The work runs on a thread that exits before run_main_on_hexagon unloads this
// library: the DMA keeps its queue in that thread's TLS (calibrate.c).
int main(int argc, char *argv[]) {
  struct run_args args = {argc, argv, 1};
  void *stack = memalign(128, (128 * 1024));
  qurt_thread_attr_t attr;
  qurt_thread_attr_init(&attr);
  qurt_thread_attr_set_stack_addr(&attr, stack);
  qurt_thread_attr_set_stack_size(&attr, (128 * 1024));
  qurt_thread_attr_set_priority(&attr,
                                qurt_thread_get_priority(qurt_thread_get_id()));
  qurt_thread_t thread;
  if (!stack || qurt_thread_create(&thread, &attr, run_thread, &args)) {
    free(stack);
    printf("cannot start a thread\n");
    return 1;
  }
  int status;
  qurt_thread_join(thread, &status);
  free(stack);
  return args.rc;
}
