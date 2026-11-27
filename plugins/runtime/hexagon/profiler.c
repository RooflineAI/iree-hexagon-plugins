// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/profiler.h"

#include "iree/base/status.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hexagon/arm_dsp/profiler.h"
#include "hexagon/command_buffer.h"
#include "hexagon/serialize/command_buffer_types.h"

#include "rpcmem.h"

iree_status_t iree_hal_hexagon_alloc_and_init_profiler_data(
    iree_hal_command_buffer_t *command_buffer,
    const iree_hal_hexagon_device_options_t *device_options,
    uint32_t counter_count,
    const char (*counter_names)[HEXAGON_PROFILER_COUNTER_NAME_SIZE],
    uint8_t **profiler_data, iree_host_size_t *profiler_data_size) {
  iree_hal_hexagon_command_buffer_t *hexagon_command_buffer =
      (iree_hal_hexagon_command_buffer_t *)command_buffer;

  // A zone row per command, indexed by command index.
  uint32_t row_count = 0;
  if (counter_count) {
    const iree_hal_profile_command_operation_record_t *operations = NULL;
    iree_host_size_t operation_count = 0;
    iree_hal_hexagon_command_buffer_profile_operations(
        command_buffer, &operations, &operation_count);
    row_count = (uint32_t)operation_count;
  }
  const iree_host_size_t rows_offset =
      iree_host_align(sizeof(hexagon_rt_prof_header_t) +
                          hexagon_command_buffer->profiler_record_capacity *
                              sizeof(hexagon_rt_prof_record_t),
                      sizeof(uint64_t));
  *profiler_data_size = rows_offset + (iree_host_size_t)row_count *
                                          counter_count * sizeof(uint64_t);
  if (*profiler_data_size >
      INT_MAX /* max size supported by rpcmem_alloc() */) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "profiler data structure too big");
  }

  *profiler_data = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                *profiler_data_size);
  if (!*profiler_data) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "out of RPC memory");
  }

  // Initialize shared buffer.
  memset(*profiler_data, 0, *profiler_data_size);
  hexagon_rt_prof_header_t *header = (hexagon_rt_prof_header_t *)*profiler_data;

  header->num_records = hexagon_command_buffer->profiler_record_capacity;
  header->counter_count = counter_count;
  header->counter_row_count = row_count;
  header->counter_rows_offset = (uint32_t)rows_offset;
  if (counter_count) {
    memcpy(header->counter_names, counter_names,
           counter_count * sizeof(*counter_names));
  }
#if defined(IREE_HAL_HEXAGON_ENABLE_PROFILER)
  uint32_t count = device_options ? device_options->pmu_event_ids_count : 0;
  for (uint32_t i = 0; i < HEXAGON_PMU_COUNTERS; ++i) {
    header->pmu_event_ids.ids[i] =
        i < count ? device_options->pmu_event_ids[i] : default_ids.ids[i];
  }
  header->start_cmd_buffer_exec_cpu_time = iree_tracing_time();
#endif

  return iree_ok_status();
}

// Writes two clock samples for one execution: the DSP's span (in timer ticks)
// placed in the middle of the host's call, |start_host_time_ns| to
// |end_host_time_ns|, as the Tracy export does. Their host CPU timestamps are
// IREE host times, so device times derived from them compare with host spans.
static iree_status_t iree_hal_hexagon_record_clock_samples(
    iree_hal_local_profile_recorder_t *recorder,
    iree_hal_local_profile_queue_scope_t scope, uint64_t submission_id,
    const hexagon_rt_prof_record_t *execution, iree_time_t start_host_time_ns,
    iree_time_t end_host_time_ns) {
  if (execution->zone_type != DSP_EXECUTION || !execution->record_completed) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "the DSP's first profiler record isn't its "
                            "execution");
  }
  const uint64_t ticks = execution->stop_timer_ticks_timestamp -
                         execution->start_timer_ticks_timestamp;
  // The timer runs a little faster than nominal (19.23 MHz by a clock fit),
  // so a long execution can come out longer than its call: fit it in.
  const iree_time_t dsp_ns =
      iree_min((iree_time_t)((double)ticks * 1000.0 / tick_timer_freq_MHz),
               end_host_time_ns - start_host_time_ns);
  const iree_time_t slack = end_host_time_ns - start_host_time_ns - dsp_ns;
  iree_hal_profile_clock_correlation_record_t samples[2];
  for (int i = 0; i < 2; ++i) {
    samples[i] = iree_hal_profile_clock_correlation_record_default();
    samples[i].flags =
        IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_DEVICE_TICK |
        IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_HOST_CPU_TIMESTAMP |
        IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_HOST_TIME_BRACKET;
    samples[i].physical_device_ordinal = scope.physical_device_ordinal;
    samples[i].sample_id = 2 * submission_id - 1 + i;
    samples[i].host_time_begin_ns = start_host_time_ns;
    samples[i].host_time_end_ns = end_host_time_ns;
  }
  samples[0].device_tick = execution->start_timer_ticks_timestamp;
  samples[0].host_cpu_timestamp_ns = start_host_time_ns + slack / 2;
  samples[1].device_tick = execution->stop_timer_ticks_timestamp;
  samples[1].host_cpu_timestamp_ns = start_host_time_ns + slack / 2 + dsp_ns;
  return iree_hal_local_profile_recorder_write_clock_correlations(
      recorder, IREE_ARRAYSIZE(samples), samples);
}

static int iree_hal_hexagon_compare_merged_calls(const void *lhs_ptr,
                                                 const void *rhs_ptr) {
  const hexagon_rt_prof_record_t *lhs =
      *(const hexagon_rt_prof_record_t *const *)lhs_ptr;
  const hexagon_rt_prof_record_t *rhs =
      *(const hexagon_rt_prof_record_t *const *)rhs_ptr;
  if (lhs->command_index != rhs->command_index)
    return lhs->command_index < rhs->command_index ? -1 : 1;
  if (lhs->call_ordinal != rhs->call_ordinal)
    return lhs->call_ordinal < rhs->call_ordinal ? -1 : 1;
  return 0;
}

// Appends a merged dispatch's calls, from |*next| of the MERGED_CALL records
// sorted by command and call, as MERGED_CALL dispatch events: per call, from
// its first workgroup's start to its last one's end on any worker, the
// workgroups and the busy ticks of all of them.
static iree_status_t iree_hal_hexagon_record_merged_calls(
    iree_hal_local_profile_recorder_t *recorder,
    const iree_hal_local_profile_dispatch_event_info_t *dispatch,
    const hexagon_rt_prof_record_t *const *calls, uint32_t call_count,
    uint32_t *next) {
  while (*next < call_count &&
         calls[*next]->command_index < dispatch->command_index) {
    ++*next;
  }
  while (*next < call_count &&
         calls[*next]->command_index == dispatch->command_index) {
    iree_hal_local_profile_dispatch_event_info_t event = *dispatch;
    event.flags |= IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_MERGED_CALL;
    event.call_ordinal = calls[*next]->call_ordinal;
    event.start_tick = UINT64_MAX;
    event.end_tick = 0;
    event.busy_ticks = 0;
    uint64_t workgroups = 0;
    for (; *next < call_count &&
           calls[*next]->command_index == dispatch->command_index &&
           calls[*next]->call_ordinal == event.call_ordinal;
         ++*next) {
      const hexagon_rt_prof_record_t *record = calls[*next];
      event.start_tick =
          iree_min(event.start_tick, record->start_timer_ticks_timestamp);
      event.end_tick =
          iree_max(event.end_tick, record->stop_timer_ticks_timestamp);
      event.busy_ticks += record->call_busy_ticks;
      workgroups += record->call_workgroups;
    }
    event.workgroup_count[0] = (uint32_t)workgroups;
    event.workgroup_count[1] = 1;
    event.workgroup_count[2] = 1;
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_append_dispatch_event(
        recorder, &event, /*out_event_id=*/NULL));
  }
  return iree_ok_status();
}

// A profile with a "timeline" counter: its kernel, merged-call and team-event
// records, a line each, appended to $ROOF_TIMELINE or
// /data/local/tmp/roof_timeline.txt: submission, command, zone, kind,
// workgroup, call, the worker (a team event's) or DSP thread, start and stop
// ticks. hexagon/tools/timeline.py in iree-v2 reads it.
static void iree_hal_hexagon_write_timeline(
    const hexagon_rt_prof_header_t *header,
    const hexagon_rt_prof_record_t *records, uint32_t count,
    uint64_t submission_id) {
  bool timeline = false;
  for (uint32_t i = 0; i < header->counter_count; ++i) {
    timeline |= !strncmp(header->counter_names[i], "timeline",
                         HEXAGON_PROFILER_COUNTER_NAME_SIZE);
  }
  if (!timeline)
    return;
  const char *path = getenv("ROOF_TIMELINE");
  FILE *file = fopen(path ? path : "/data/local/tmp/roof_timeline.txt", "a");
  if (!file)
    return;
  for (uint32_t i = 0; i < count; ++i) {
    const hexagon_rt_prof_record_t *r = &records[i];
    if (!r->record_completed ||
        (r->zone_type != KERNEL && r->zone_type != MERGED_CALL &&
         r->zone_type != TEAM_EVENT))
      continue;
    fprintf(file, "%llu %u %u %u %u %llu %u %llu %llu\n",
            (unsigned long long)submission_id, r->command_index,
            (unsigned)r->zone_type, r->call_ordinal, r->call_workgroups,
            (unsigned long long)r->call_busy_ticks, r->thread_id,
            (unsigned long long)r->start_timer_ticks_timestamp,
            (unsigned long long)r->stop_timer_ticks_timestamp);
  }
  fclose(file);
}

iree_status_t iree_hal_hexagon_record_profiler_data(
    iree_hal_local_profile_recorder_t *recorder,
    iree_hal_local_profile_queue_scope_t scope, uint64_t submission_id,
    iree_hal_command_buffer_t *command_buffer, const uint8_t *profiler_data,
    iree_time_t start_host_time_ns, iree_time_t end_host_time_ns) {
  const hexagon_rt_prof_header_t *header =
      (const hexagon_rt_prof_header_t *)profiler_data;
  if (header->dropped_records > 0) {
    // What filled the records, by zone type.
    const hexagon_rt_prof_record_t *kept =
        (const hexagon_rt_prof_record_t *)(profiler_data + sizeof(*header));
    uint32_t types[ZONES_COUNT] = {0};
    for (uint32_t i = 0; i < header->num_records; ++i) {
      if (kept[i].zone_type < ZONES_COUNT)
        ++types[kept[i].zone_type];
    }
    char by_type[256] = "";
    for (int t = 0, at = 0; t < ZONES_COUNT && at < (int)sizeof(by_type);
         ++t) {
      if (types[t])
        at += snprintf(by_type + at, sizeof(by_type) - at, "%s%s %u",
                       at ? ", " : "", zone_to_string(t), types[t]);
    }
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "the DSP dropped %u profiler records past its %u (%s); raise the "
        "device's profiler_extra_records_per_dispatch",
        (unsigned int)header->dropped_records,
        (unsigned int)header->num_records, by_type);
  }
  const hexagon_rt_prof_record_t *records =
      (const hexagon_rt_prof_record_t *)(profiler_data + sizeof(*header));
  const uint32_t count = header->started_records < header->num_records
                             ? header->started_records
                             : header->num_records;
  if (count == 0) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "the DSP filled no profiler records");
  }
  IREE_RETURN_IF_ERROR(iree_hal_hexagon_record_clock_samples(
      recorder, scope, submission_id, &records[0], start_host_time_ns,
      end_host_time_ns));
  iree_hal_hexagon_write_timeline(header, records, count, submission_id);
  const iree_hal_profile_command_operation_record_t *operations = NULL;
  iree_host_size_t operation_count = 0;
  iree_hal_hexagon_command_buffer_profile_operations(
      command_buffer, &operations, &operation_count);

  // Dispatches may run concurrently on the DSP, so its KERNEL records come in
  // the order the dispatches started, each naming its command. The events go
  // out in command order; the search starts after the last record found.
  const uint64_t *counter_rows =
      (const uint64_t *)(profiler_data + header->counter_rows_offset);
  uint32_t kernel_count = 0;
  uint32_t call_count = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (records[i].zone_type == KERNEL) {
      ++kernel_count;
    } else if (records[i].zone_type == MERGED_CALL) {
      ++call_count;
    }
  }
  // A merged dispatch's calls: each worker's records of them, by command and
  // call, the events following their dispatch's.
  const hexagon_rt_prof_record_t **calls = NULL;
  if (call_count) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        iree_allocator_system(), call_count, sizeof(*calls), (void **)&calls));
    uint32_t n = 0;
    for (uint32_t i = 0; i < count; ++i) {
      if (records[i].zone_type == MERGED_CALL && records[i].record_completed) {
        calls[n++] = &records[i];
      }
    }
    call_count = n;
    qsort(calls, call_count, sizeof(*calls),
          iree_hal_hexagon_compare_merged_calls);
  }
  uint32_t next_call = 0;
  iree_status_t status = iree_ok_status();
  uint32_t dispatch_count = 0;
  uint32_t hint = 0;
  for (iree_host_size_t op = 0; iree_status_is_ok(status) && op < operation_count;
       ++op) {
    const iree_hal_profile_command_operation_record_t *dispatch =
        &operations[op];
    if (dispatch->type != IREE_HAL_PROFILE_COMMAND_OPERATION_TYPE_DISPATCH) {
      continue;
    }
    ++dispatch_count;
    const hexagon_rt_prof_record_t *record = NULL;
    for (uint32_t n = 0; n < count && !record; ++n) {
      const hexagon_rt_prof_record_t *candidate = &records[(hint + n) % count];
      if (candidate->zone_type == KERNEL &&
          candidate->command_index == dispatch->command_index) {
        record = candidate;
        hint = (hint + n + 1) % count;
      }
    }
    if (!record || !record->record_completed) {
      status = iree_make_status(IREE_STATUS_DATA_LOSS,
                                "the DSP has no complete kernel record of "
                                "command %u",
                                dispatch->command_index);
      break;
    }
    iree_hal_local_profile_dispatch_event_info_t event =
        iree_hal_local_profile_dispatch_event_info_default();
    event.scope = scope;
    event.submission_id = submission_id;
    event.command_buffer_id = dispatch->command_buffer_id;
    event.executable_id = dispatch->executable_id;
    event.command_index = dispatch->command_index;
    event.function_ordinal = dispatch->function_ordinal;
    memcpy(event.workgroup_count, dispatch->workgroup_count,
           sizeof(event.workgroup_count));
    memcpy(event.workgroup_size, dispatch->workgroup_size,
           sizeof(event.workgroup_size));
    event.start_tick = record->start_timer_ticks_timestamp;
    event.end_tick = record->stop_timer_ticks_timestamp;
    uint64_t event_id = 0;
    status = iree_hal_local_profile_recorder_append_dispatch_event(
        recorder, &event, &event_id);
    if (iree_status_is_ok(status) && header->counter_count) {
      iree_hal_local_profile_counter_sample_info_t sample =
          iree_hal_local_profile_counter_sample_info_default();
      sample.scope = scope;
      sample.dispatch_event_id = event_id;
      sample.submission_id = submission_id;
      sample.command_buffer_id = dispatch->command_buffer_id;
      sample.executable_id = dispatch->executable_id;
      sample.command_index = dispatch->command_index;
      sample.function_ordinal = dispatch->function_ordinal;
      sample.values =
          counter_rows + dispatch->command_index * header->counter_count;
      status = iree_hal_local_profile_recorder_append_counter_sample(recorder,
                                                                     &sample);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_hexagon_record_merged_calls(recorder, &event, calls,
                                                    call_count, &next_call);
    }
  }
  iree_allocator_free(iree_allocator_system(), calls);
  if (iree_status_is_ok(status) && kernel_count != dispatch_count) {
    status = iree_make_status(IREE_STATUS_DATA_LOSS,
                              "the DSP timed %u kernels for %u dispatches",
                              kernel_count, dispatch_count);
  }
  return status;
}

#if !defined(IREE_HAL_HEXAGON_ENABLE_PROFILER)

iree_status_t iree_hal_hexagon_export_profiler_data(
    iree_allocator_t host_allocator, uint8_t *profiler_data,
    iree_hal_hexagon_tracy_lanes_t *tracy_lanes,
    iree_tracing_context_t **tracy_plot_context) {
  (void)profiler_data;
  (void)tracy_lanes;
  (void)tracy_plot_context;
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "profiler is not enabled in this build");
}

#else // IREE_HAL_HEXAGON_ENABLE_PROFILER

#include "iree/base/tracing.h"

// This is done to avoid weird dependencies between the files declaring these
_Static_assert(IREE_HAL_HEXAGON_PMU_COUNTERS == HEXAGON_PMU_COUNTERS,
               "PMU counter count mismatch");

typedef struct hexagon_rt_prof_record_view_t {
  uint32_t record_index;
  int64_t start_us;
  int64_t end_us;
  uint32_t zone_type;
  uint16_t query_begin;
  uint16_t query_end;
  // tracy GPU context of the DSP thread that recorded the zone
  uint8_t context_id;
  const char *extra_info;
} hexagon_rt_prof_record_view_t;

static int iree_hal_hexagon_compare_profiler_records_by_lane_start_and_end(
    const void *lhs_ptr, const void *rhs_ptr) {
  const hexagon_rt_prof_record_view_t *lhs =
      (const hexagon_rt_prof_record_view_t *)lhs_ptr;
  const hexagon_rt_prof_record_view_t *rhs =
      (const hexagon_rt_prof_record_view_t *)rhs_ptr;
  if (lhs->context_id < rhs->context_id)
    return -1;
  if (lhs->context_id > rhs->context_id)
    return 1;
  if (lhs->start_us < rhs->start_us)
    return -1;
  if (lhs->start_us > rhs->start_us)
    return 1;
  if (lhs->end_us < rhs->end_us)
    return -1;
  if (lhs->end_us > rhs->end_us)
    return 1;
  return 0;
}

// This helper is meant to be used to choose the colors in the tracy trace plot
// I chose them manually, but feel free to change them or do something a bit
// more sophisticated
static uint32_t iree_hal_hexagon_zone_color_xbgr(uint32_t zone_type) {
  switch (zone_type) {
  case DSP_EXECUTION:
    return 0xa46e5cu;
  case SCHEDULE:
    return 0xb68b7cu;
  case KERNEL:
    return 0x808cb1u;
  case BARRIER:
    return 0x93a9c8u;
  case COPY:
    return 0xdde2ddu;
  case FILL:
    return 0xdde2ddu;
  case MEMORY_MANAGEMENT:
    return 0xdde2ddu;
  case MARKER:
    return 0x9ac7b7u;
  case UNKNOWN:
  default:
    return 0xA97E90u;
  }
}

// Returns the tracy GPU context of a DSP thread, allocating it on first use.
// Returns IREE_HAL_HEXAGON_TRACY_CONTEXT_INVALID if there are more threads
// than lanes.
static uint8_t
iree_hal_hexagon_tracy_lane(iree_hal_hexagon_tracy_lanes_t *lanes,
                            uint32_t thread_id, uint64_t cpu_anchor) {
  // search for previous context
  for (uint32_t i = 0; i < lanes->count; ++i) {
    if (lanes->thread_ids[i] == thread_id)
      return lanes->context_ids[i];
  }
  if (lanes->count >= IREE_HAL_HEXAGON_TRACY_MAX_LANES)
    return IREE_HAL_HEXAGON_TRACY_CONTEXT_INVALID;
  // create new context
  char name[32];
  snprintf(name, sizeof(name), "hexagon-dsp thread %u",
           (unsigned int)lanes->count);
  // Timestamps passed to it are already rebased to cpu time
  // (see iree_hal_hexagon_rebase_prof_timestamps)
  // so it is calibrated with cpu and gpu timestamps both set to the anchor.
  uint8_t context_id = iree_tracing_gpu_context_allocate(
      IREE_TRACING_GPU_CONTEXT_TYPE_VULKAN, name, strlen(name),
      /*is_calibrated=*/true,
      /*cpu_timestamp=*/cpu_anchor,
      /*gpu_timestamp=*/cpu_anchor,
      /*timestamp_period=*/1);
  lanes->thread_ids[lanes->count] = thread_id;
  lanes->context_ids[lanes->count] = context_id;
  ++lanes->count;
  return context_id;
}

static iree_status_t iree_hal_hexagon_collect_and_sort_prof_views(
    iree_allocator_t host_allocator, const hexagon_rt_prof_record_t *records,
    uint32_t count, iree_hal_hexagon_tracy_lanes_t *lanes, uint64_t cpu_anchor,
    hexagon_rt_prof_record_view_t **out_views, uint32_t *out_view_count) {
  *out_views = NULL;
  *out_view_count = 0;

  uint32_t max_zones = count;
  if (max_zones > IREE_HAL_HEXAGON_TRACY_MAX_ZONES) {
    fprintf(stderr,
            "WARNING: Too many profiler records for tracy query ids (%u). "
            "Truncating to %u.\n",
            max_zones, (unsigned int)IREE_HAL_HEXAGON_TRACY_MAX_ZONES);
    max_zones = IREE_HAL_HEXAGON_TRACY_MAX_ZONES;
  }

  hexagon_rt_prof_record_view_t *views;
  iree_allocator_malloc(host_allocator, sizeof(*views) * max_zones,
                        (void **)&views);
  if (!views) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "out of host memory for profiler views");
  }

  uint32_t dropped = 0;
  uint32_t view_count = 0;
  for (uint32_t i = 0; i < count && view_count < max_zones; ++i) {
    const hexagon_rt_prof_record_t *record = &records[i];
    if (!record->record_completed)
      continue;
    const int64_t start_us = (int64_t)record->start_timer_ticks_timestamp;
    const int64_t end_us = (int64_t)record->stop_timer_ticks_timestamp;
    if (end_us <= start_us)
      continue;
    // count the number of records dropped due to having too many threads
    // to print a warning below
    const uint8_t context_id =
        iree_hal_hexagon_tracy_lane(lanes, record->thread_id, cpu_anchor);
    if (context_id == IREE_HAL_HEXAGON_TRACY_CONTEXT_INVALID) {
      ++dropped;
      continue;
    }
    views[view_count].context_id = context_id;
    views[view_count].record_index = i;
    views[view_count].start_us = start_us;
    views[view_count].end_us = end_us;
    views[view_count].zone_type = record->zone_type;
    views[view_count].extra_info = record->extra_info;
    ++view_count;
  }

  if (dropped > 0) {
    fprintf(stderr,
            "WARNING: More than %u DSP threads; dropped %u profiler "
            "records of the additional threads.\n",
            (unsigned int)IREE_HAL_HEXAGON_TRACY_MAX_LANES,
            (unsigned int)dropped);
  }

  if (view_count > 0) {
    qsort(views, view_count, sizeof(*views),
          iree_hal_hexagon_compare_profiler_records_by_lane_start_and_end);

    for (uint32_t i = 0; i < view_count; ++i) {
      views[i].query_begin = (uint16_t)(2 * i);
      views[i].query_end = (uint16_t)(2 * i + 1);
    }
  }

  *out_views = views;
  *out_view_count = view_count;
  return iree_ok_status();
}

// Emits tracy zones in the correct order to generate a nested trace. Views are
// sorted by lane (context) first, a lane at a time is nested on the stack.
static iree_status_t
iree_hal_hexagon_emit_tracy_zones(iree_allocator_t host_allocator,
                                  hexagon_rt_prof_record_view_t *views,
                                  uint32_t view_count) {
  uint32_t *stack;
  iree_allocator_malloc(host_allocator, sizeof(*stack) * view_count,
                        (void **)&stack);
  if (!stack) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "out of host memory for profiler stack");
  }

  uint32_t stack_size = 0;
  for (uint32_t i = 0; i < view_count; ++i) {
    hexagon_rt_prof_record_view_t *view = &views[i];
    // End all zones that are still on the stack and ended before the start of
    // the current zone, or belong to the previous lane
    while (stack_size > 0) {
      hexagon_rt_prof_record_view_t *top = &views[stack[stack_size - 1]];
      if (top->context_id == view->context_id && top->end_us > view->start_us)
        break;
      iree_tracing_gpu_zone_end(top->context_id, top->query_end);
      iree_tracing_gpu_zone_notify(top->context_id, top->query_end,
                                   top->end_us);
      --stack_size;
    }

    // Begin the current zone and put it on the stack, in order to keep track
    // that it is still "active" (i.e. not ended yet)

    // Note that in tracy, query ids are supposed to represent timestamps,
    // but this profiler currently combines two timestamps into a single
    // record describing a zone. Additionally, the zones are defined after
    // execution so note that we are passing the timestamps stored in the
    // records during notification. Do not get confused with the begin and
    // end as markers of the zone in cpu time, their order only affects the
    // construction of the trace plot.
    const char *zone_name = view->extra_info[0]
                                ? view->extra_info
                                : zone_to_string(view->zone_type);
    const uint32_t zone_color =
        iree_hal_hexagon_zone_color_xbgr(view->zone_type);
    iree_tracing_gpu_zone_begin_external_colored(
        view->context_id, view->query_begin, __FILE__, strlen(__FILE__),
        __LINE__, __func__, strlen(__func__), zone_name, strlen(zone_name),
        zone_color);
    iree_tracing_gpu_zone_notify(view->context_id, view->query_begin,
                                 view->start_us);
    stack[stack_size++] = i;
  }

  // All zones processed, now end all zones that are still on the stack
  while (stack_size > 0) {
    hexagon_rt_prof_record_view_t *top = &views[stack[stack_size - 1]];
    iree_tracing_gpu_zone_end(top->context_id, top->query_end);
    iree_tracing_gpu_zone_notify(top->context_id, top->query_end, top->end_us);
    --stack_size;
  }

  iree_allocator_free(host_allocator, stack);
  return iree_ok_status();
}

static iree_status_t
iree_hal_hexagon_rebase_prof_timestamps(hexagon_rt_prof_header_t *header,
                                        hexagon_rt_prof_record_t *records,
                                        uint32_t count) {
  // Vulkan periodically calls the iree_tracing_gpu_context_calibrate function
  // to rectify calibration. This is currently not supported for Hexagon.
  // Instead, we calibrate dsp and cpu times by using the start and end of the
  // command buffer execution exclusively.

  // We want to get the tracing time as quickly as possible
  const uint64_t cpu_duration_ns =
      iree_tracing_time() - header->start_cmd_buffer_exec_cpu_time;

  if (header->num_records < 1 || header->started_records < 1 ||
      !records[0].record_completed || records[0].zone_type != DSP_EXECUTION) {
    fprintf(stderr,
            "WARNING: Profiler records missing entry indicating total "
            "execution time of command buffer execution from dsp timer.\n "
            "Records expected: %d, Records started: %d, Record completed %d, "
            "Record type: %d\n",
            header->num_records, header->started_records,
            records[0].record_completed, records[0].zone_type);
  }

  const double dsp_ticks_to_ns = 1000. / tick_timer_freq_MHz;

  const int64_t dsp_duration_ticks = records[0].stop_timer_ticks_timestamp -
                                     records[0].start_timer_ticks_timestamp;
  if (dsp_duration_ticks == 0) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "DSP records during profiler were not correctly "
                            "updated");
  }

  // Center the DSP timeline in the expected zone cpu one, note that this is
  // an estimation and not necessarily realistic!
  const uint64_t dsp_duration_ns = (double)dsp_duration_ticks * dsp_ticks_to_ns;
  if (dsp_duration_ns >= cpu_duration_ns) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "Unexpected durations obtained during profiler");
  }

  uint64_t rpc_offset_estimation = (cpu_duration_ns - dsp_duration_ns) / 2;

  const uint64_t cpu_timestamp_anchor =
      header->start_cmd_buffer_exec_cpu_time + rpc_offset_estimation;

  // This value is updated because it will be used as anchor when creating the
  // gpu zone
  header->start_cmd_buffer_exec_cpu_time = cpu_timestamp_anchor;

  // Rebase all timestamps, also count incomplete records
  const int64_t base_ticks = (int64_t)records[0].start_timer_ticks_timestamp;
  uint32_t incomplete = 0;
  for (uint32_t i = 0; i < count; ++i) {
    hexagon_rt_prof_record_t *record = &records[i];
    if (!record->record_completed) {
      ++incomplete;
      continue;
    }
    const int64_t start_ticks = (int64_t)record->start_timer_ticks_timestamp;
    const int64_t end_ticks = (int64_t)record->stop_timer_ticks_timestamp;
    const int64_t start_offset_ns =
        (double)(start_ticks - base_ticks) * dsp_ticks_to_ns;
    const int64_t end_offset_ns =
        (double)(end_ticks - base_ticks) * dsp_ticks_to_ns;
    record->start_timer_ticks_timestamp =
        cpu_timestamp_anchor + start_offset_ns;
    record->stop_timer_ticks_timestamp = cpu_timestamp_anchor + end_offset_ns;
  }

  if (incomplete > 0) {
    fprintf(stderr, "WARNING: Ignoring %u incomplete profiler records.\n",
            (unsigned int)incomplete);
  }

  return iree_ok_status();
}

iree_status_t iree_hal_hexagon_export_profiler_data(
    iree_allocator_t host_allocator, uint8_t *profiler_data,
    iree_hal_hexagon_tracy_lanes_t *tracy_lanes,
    iree_tracing_context_t **tracy_plot_context) {
  hexagon_rt_prof_header_t *header = (hexagon_rt_prof_header_t *)profiler_data;
  if (header->dropped_records > 0) {
    fprintf(stderr,
            "WARNING: Profiler record capacity was exhausted; dropped %u "
            "markers. Increase profiler_extra_records_per_dispatch for more "
            "complete traces.\n",
            (unsigned int)header->dropped_records);
  }
  if (header->started_records == 0) {
    fprintf(stderr, "WARNING: No records were started during profiler, "
                    "skipping data export");
    return iree_ok_status();
  }

  uint32_t count = header->started_records < header->num_records
                       ? header->started_records
                       : header->num_records;

  uint8_t *records_base = (uint8_t *)header + sizeof(hexagon_rt_prof_header_t);
  hexagon_rt_prof_record_t *records = (hexagon_rt_prof_record_t *)records_base;

  iree_status_t rebase_status =
      iree_hal_hexagon_rebase_prof_timestamps(header, records, count);
  if (!iree_status_is_ok(rebase_status)) {
    return rebase_status;
  }

  // Using iree_tracing_gpu_context_calibrate would be handy, but the
  // calibration must be manually done anyway for the pmu counters, since there
  // is not a better way to display them than passing absolute cpu values.
  // Therefore, manually calibrating without using that function.
  const uint64_t cpu_anchor = header->start_cmd_buffer_exec_cpu_time;

  if (!*tracy_plot_context) {
    const char *plot_context_name = "hexagon-dsp-pmu";
    *tracy_plot_context = iree_tracing_context_allocate(
        plot_context_name, strlen(plot_context_name));
    if (!*tracy_plot_context) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "failed to allocate iree tracy context");
    }
  }

  // Add DSP PMU counter data as individual plots

  // IREE does not support any API to add plots such as these ones instead of
  // the normal traces with "custom" timestamps without the experimental
  // API (expects them to be added as execution unfolds instead)
  // Also note that an alternative would be to add zone values, but this is not
  // supported for the gpu external zone, not even in Tracy. This change would
  // require modifications in upstream iree and tracy unfortunately
  // Creating these extra plots is a good compromise and still allows for good
  // visualization of what if going on. Nevertheless, since we are measuring
  // differences, (motivated by overflows in Hexagon's 32 bit registers and for
  // clarity when reading the plots), we remove nesting by only plotting kernel
  // zones.
  // FIXME:
  // PMU counters are not per thread, so the deltas of kernels running in
  // parallel include each other's work.
  for (uint32_t i = 0; i < count; ++i) {
    const hexagon_rt_prof_record_t *record = &records[i];
    if (!record->record_completed)
      continue;
    if (record->zone_type != KERNEL)
      continue;

    for (int j = 0; j < HEXAGON_PMU_COUNTERS; ++j) {
      const char *pmu_name =
          hexagon_pmu_event_name(header->pmu_event_ids.ids[j]);
      if (!pmu_name) {
        pmu_name = "hexagon_pmu_unknown";
      }
      const int64_t pmu_delta =
          (uint32_t)record->stop_pmu_registers_stamp.cts[j] -
          (uint32_t)record->start_pmu_registers_stamp.cts[j];
      iree_tracing_context_plot_value_i64(*tracy_plot_context,
                                          record->start_timer_ticks_timestamp,
                                          pmu_name, pmu_delta);
      iree_tracing_context_plot_value_i64(*tracy_plot_context,
                                          record->stop_timer_ticks_timestamp,
                                          pmu_name, pmu_delta);
    }
  }

  // Add DSP activity to timeline
  if (count > 0) {
    hexagon_rt_prof_record_view_t *views = NULL;
    uint32_t view_count = 0;
    iree_status_t view_status = iree_hal_hexagon_collect_and_sort_prof_views(
        host_allocator, records, count, tracy_lanes, cpu_anchor, &views,
        &view_count);
    if (!iree_status_is_ok(view_status)) {
      return view_status;
    }

    if (view_count > 0) {
      iree_status_t emit_status =
          iree_hal_hexagon_emit_tracy_zones(host_allocator, views, view_count);
      iree_allocator_free(host_allocator, views);
      if (!iree_status_is_ok(emit_status)) {
        return emit_status;
      }
    } else {
      iree_allocator_free(host_allocator, views);
    }
  }

  return iree_ok_status();
}

#endif // IREE_HAL_HEXAGON_ENABLE_PROFILER
