// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/dsp/rt/profiler.h"
#include "HAP_farf.h"
#include "hexagon/arm_dsp/profiler.h"
#include "hexagon/dsp/pmu/hexagon_timer.h"
#include "hexagon/dsp/slow_paths.h"
#include "qurt_atomic_ops.h"
#include "qurt_error.h"
#include "qurt_thread.h"
#include "qurt_tls.h"
#include <stdbool.h>
#include <string.h>
#if defined(IREE_HAL_HEXAGON_ENABLE_PROFILER)
// The Tracy build also reads PMU counters around each record.
#include "hexagon/dsp/pmu/hexagon_pmu.h"
#endif

// Each thread's running dispatch's counters (its zones and slow paths), a
// hexagon_rt_prof_zones_t: dispatches may run concurrently.
static int zones_key;
static bool zones_key_created;

void profiler_context_init(hexagon_rt_prof_header_t *header,
                           hexagon_rt_prof_record_t *records,
                           hexagon_rt_prof_context_t *out_prof_context) {
  if (!header || !records || !out_prof_context) {
    FARF(RUNTIME_HIGH,
         "HEXAGON-RUNTIME-ERROR: NULL pointer in profiler_context_init");
    return;
  }

  // Keep the pointers to the main data structres.
  out_prof_context->header = header;
  out_prof_context->records = records;

  // Set up atomic counters that get modified in multithreaded environment.
  qurt_atomic_set(&out_prof_context->next_record_idx, 0);
  qurt_atomic_set(&out_prof_context->dropped_records, 0);

  out_prof_context->counter_rows =
      header->counter_count
          ? (uint64_t *)((uint8_t *)header + header->counter_rows_offset)
          : NULL;
  out_prof_context->timeline = false;
  for (uint32_t i = 0; i < header->counter_count; ++i) {
    if (!strncmp(header->counter_names[i], "timeline",
                 HEXAGON_PROFILER_COUNTER_NAME_SIZE)) {
      out_prof_context->timeline = hexagon_rt_timeline = true;
    }
  }
  if (out_prof_context->counter_rows) {
    memset(out_prof_context->counter_rows, 0,
           header->counter_row_count * header->counter_count *
               sizeof(uint64_t));
  }
  // The key of the thread's active zones and merged calls, created before
  // any worker runs.
  if (!zones_key_created) {
    zones_key_created = qurt_tls_create_key(&zones_key, NULL) == QURT_EOK;
  }
}

void profiler_context_deinit(hexagon_rt_prof_context_t *prof_context) {
  if (!prof_context) {
    FARF(RUNTIME_HIGH,
         "HEXAGON-RUNTIME-ERROR: NULL pointer in profiler_context_deinit");
    return;
  }

  // Copy the atomic counter into the header structure shared with ARM host.
  // There is no qurt_atomic_read(), so read directly.
  prof_context->header->started_records = prof_context->next_record_idx;
  prof_context->header->dropped_records = prof_context->dropped_records;
  hexagon_rt_timeline = false;

  // Invalidate the context
  prof_context->header = NULL;
  prof_context->records = NULL;
}

/**
 * @brief Obtain next unused profiler record from the context.
 *        Emit an error to the log if out of records.
 * @param prof_context The profiler context data structure to which to add the
 *                     profiler record.
 * @return pointer to profiler record or NULL if out of records
 */
static hexagon_rt_prof_record_t *
profiler_context_get_fresh_record(hexagon_rt_prof_context_t *prof_context) {
  // Do a fast pre-check if we are not already out of records.
  // There is no qurt_atomic_read(), so read directly.
  if (prof_context->next_record_idx < prof_context->header->num_records) {
    // Acquire a record by atomically incrementing the next index.
    unsigned new_next_idx =
        qurt_atomic_inc_return(&prof_context->next_record_idx);
    // The incremented index is returned. This means we allocated the index
    // before.
    unsigned idx = new_next_idx - 1;
    // Our index is still within the range of the records.
    // -> We acquired a record. Return it.
    if (idx < prof_context->header->num_records) {
      return &prof_context->records[idx];
    }
    // The index is beyond the end of the records. This means a race happened
    // and we lost. We did not get a record. There are no more records. Undo
    // the increment we just did. Note that this decrement will never make
    // the atomic next_idx go below num_records, so this is safe.
    qurt_atomic_dec(&prof_context->next_record_idx);
  }

  // We did not get a record. So we need to drop the measurement. Count this,
  // print and error and do not return a record pointer.
  qurt_atomic_inc(&prof_context->dropped_records);
  FARF(RUNTIME_HIGH,
       "HEXAGON-RUNTIME-ERROR: Not enough profiler records allocated for "
       "measurements");
  return NULL;
}

hexagon_rt_prof_record_t *
profiler_measurement_start(hexagon_rt_prof_context_t *prof_context,
                           uint32_t zone_type, const char *extra_info) {
  // Executions without profiling pass no context.
  if (!prof_context) {
    return NULL;
  }

  hexagon_rt_prof_record_t *record =
      profiler_context_get_fresh_record(prof_context);
  if (!record) {
    return NULL;
  }

  record->zone_type = zone_type;
  record->thread_id = (uint32_t)qurt_thread_get_id();
  record->start_timer_ticks_timestamp = read_timer();
#if defined(IREE_HAL_HEXAGON_ENABLE_PROFILER)
  hexagon_pmu_read(&record->start_pmu_registers_stamp);
#endif
  // The null terminators are not needed since everything is initialized to 0
  // already. Keeping them anyway, in case that changes in the future
  if (extra_info) {
    strncpy(record->extra_info, extra_info, sizeof(record->extra_info) - 1);
    record->extra_info[sizeof(record->extra_info) - 1] = '\0';
  } else {
    record->extra_info[0] = '\0';
  }

  return record;
}

void profiler_measurement_finish_and_record(hexagon_rt_prof_record_t *record) {
  if (!record) {
    return;
  }
  if (record->record_completed) {
    FARF(RUNTIME_HIGH, "HEXAGON-RUNTIME-ERROR: profiler_measurement_finish "
                       "called on a finished record");
    return;
  }
  record->stop_timer_ticks_timestamp = read_timer();
#if defined(IREE_HAL_HEXAGON_ENABLE_PROFILER)
  hexagon_pmu_read(&record->stop_pmu_registers_stamp);
#endif
  record->record_completed = 1;
}

hexagon_rt_prof_record_t *hexagon_runtime_profiler_zone_begin(
    const hexagon_executable_dispatch_state_t *dispatch_state,
    uint32_t zone_type, const char *extra_info) {
#if defined(IREE_HAL_HEXAGON_ENABLE_PROFILER)
  // Only the Tracy build reads markers: elsewhere none is recorded.
  if (dispatch_state && dispatch_state->prof_context) {
    return profiler_measurement_start(dispatch_state->prof_context, zone_type,
                                      extra_info);
  }
#endif
  return NULL;
}

void hexagon_runtime_profiler_zone_end(hexagon_rt_prof_record_t *record) {
  profiler_measurement_finish_and_record(record);
}

void profiler_zones_begin(hexagon_rt_prof_context_t *prof_context,
                          uint32_t command_index,
                          hexagon_rt_prof_zones_t *zones) {
  memset(zones, 0, sizeof(*zones));
  if (!zones_key_created) {
    return;
  }
  // Always set, so no thread keeps a finished dispatch's zones.
  qurt_tls_set_specific(zones_key, zones);
  if (!prof_context || !prof_context->counter_rows) {
    return;
  }
  const hexagon_rt_prof_header_t *header = prof_context->header;
  if (command_index >= header->counter_row_count) {
    FARF(RUNTIME_HIGH, "HEXAGON-RUNTIME-ERROR: more commands than zone rows");
    return;
  }
  zones->header = header;
  zones->row =
      prof_context->counter_rows + command_index * header->counter_count;
}

void profiler_zones_end(void) {
  if (zones_key_created) {
    qurt_tls_set_specific(zones_key, NULL);
  }
}

uint64_t hexagon_runtime_zone_begin(void) { return read_timer(); }

void hexagon_runtime_counter_add(const char *name, uint64_t value) {
  hexagon_rt_prof_zones_t *zones =
      zones_key_created
          ? (hexagon_rt_prof_zones_t *)qurt_tls_get_specific(zones_key)
          : NULL;
  if (!zones || !zones->row) {
    return;
  }
  const uint32_t count = zones->header->counter_count;
  for (uint32_t i = 0; i < count; ++i) {
    if (zones->names[i] == name) {
      __atomic_fetch_add(&zones->row[i], value, __ATOMIC_RELAXED);
      return;
    }
  }
  for (uint32_t i = 0; i < count; ++i) {
    if (strncmp(zones->header->counter_names[i], name,
                HEXAGON_PROFILER_COUNTER_NAME_SIZE) == 0) {
      zones->names[i] = name;
      __atomic_fetch_add(&zones->row[i], value, __ATOMIC_RELAXED);
      return;
    }
  }
}

void hexagon_runtime_zone_end(const char *name, uint64_t start) {
  hexagon_runtime_counter_add(name, read_timer() - start);
}

// Each worker's timeline events of its running dispatch, written out as
// records once the dispatch is done (profiler_call_flush_events).
#define TEAM_EVENT_WORKERS 8
#define TEAM_EVENT_CAPACITY 4096
typedef struct {
  uint64_t start, stop;
  uint32_t kind, workgroup, call;
} team_event_t;
static team_event_t team_events[TEAM_EVENT_WORKERS][TEAM_EVENT_CAPACITY];
static uint32_t team_event_count[TEAM_EVENT_WORKERS];

void profiler_call_begin(hexagon_rt_prof_call_t *call,
                         hexagon_rt_prof_context_t *prof_context,
                         uint32_t command_index) {
  if (!call) {
    return;
  }
  call->prof_context = prof_context;
  call->command_index = command_index;
  call->call = UINT32_MAX;
  call->worker = UINT32_MAX;
}

void profiler_call_set_worker(hexagon_rt_prof_call_t *call, uint32_t worker) {
  call->worker = worker;
  if (worker < TEAM_EVENT_WORKERS) {
    team_event_count[worker] = 0;
  }
}

void profiler_call_flush(hexagon_rt_prof_call_t *call) {
  if (!call || call->call == UINT32_MAX) {
    return;
  }
  hexagon_rt_prof_record_t *record =
      profiler_context_get_fresh_record(call->prof_context);
  if (record) {
    record->zone_type = MERGED_CALL;
    record->thread_id = (uint32_t)qurt_thread_get_id();
    record->start_timer_ticks_timestamp = call->first;
    record->stop_timer_ticks_timestamp = call->last;
    record->extra_info[0] = '\0';
    record->command_index = call->command_index;
    record->call_ordinal = call->call;
    record->call_workgroups = call->workgroups;
    record->call_busy_ticks = call->busy;
    record->record_completed = 1;
  }
  call->call = UINT32_MAX;
}


bool hexagon_rt_timeline;

void hexagon_rt_team_event(hexagon_rt_team_event_kind_t kind,
                           uint32_t workgroup, uint64_t start, uint64_t stop) {
  if (!hexagon_rt_timeline) {
    return;
  }
  hexagon_rt_prof_zones_t *zones =
      zones_key_created
          ? (hexagon_rt_prof_zones_t *)qurt_tls_get_specific(zones_key)
          : NULL;
  hexagon_rt_prof_call_t *call = zones ? zones->call : NULL;
  if (!call || !call->prof_context || !call->prof_context->timeline ||
      call->worker >= TEAM_EVENT_WORKERS) {
    return;
  }
  uint32_t n = team_event_count[call->worker];
  if (n < TEAM_EVENT_CAPACITY) {
    team_events[call->worker][n] =
        (team_event_t){start, stop, (uint32_t)kind, workgroup, call->call};
  }
  team_event_count[call->worker] = n + 1;
}

void profiler_call_flush_events(hexagon_rt_prof_call_t *call) {
  if (!call || !call->prof_context || !call->prof_context->timeline ||
      call->worker >= TEAM_EVENT_WORKERS) {
    return;
  }
  uint32_t n = team_event_count[call->worker];
  if (n > TEAM_EVENT_CAPACITY) {
    // Dropped: the host refuses a profile with dropped records.
    qurt_atomic_add(&call->prof_context->dropped_records,
                    n - TEAM_EVENT_CAPACITY);
    n = TEAM_EVENT_CAPACITY;
  }
  for (uint32_t i = 0; i < n; ++i) {
    const team_event_t *e = &team_events[call->worker][i];
    hexagon_rt_prof_record_t *record =
        profiler_context_get_fresh_record(call->prof_context);
    if (!record) {
      break;
    }
    record->zone_type = TEAM_EVENT;
    record->thread_id = call->worker;
    record->start_timer_ticks_timestamp = e->start;
    record->stop_timer_ticks_timestamp = e->stop;
    record->extra_info[0] = '\0';
    record->command_index = call->command_index;
    record->call_ordinal = e->kind;
    record->call_workgroups = e->workgroup;
    record->call_busy_ticks = e->call;
    record->record_completed = 1;
  }
  team_event_count[call->worker] = 0;
}

void hexagon_runtime_call_end(uint32_t call, uint64_t start) {
  hexagon_rt_prof_zones_t *zones =
      zones_key_created
          ? (hexagon_rt_prof_zones_t *)qurt_tls_get_specific(zones_key)
          : NULL;
  hexagon_rt_prof_call_t *timed = zones ? zones->call : NULL;
  if (!timed) {
    return;
  }
  uint64_t now = read_timer();
  if (timed->call != call) {
    profiler_call_flush(timed);
    timed->call = call;
    timed->workgroups = 0;
    timed->first = start;
    timed->busy = 0;
  }
  ++timed->workgroups;
  timed->last = now;
  timed->busy += now - start;
}
