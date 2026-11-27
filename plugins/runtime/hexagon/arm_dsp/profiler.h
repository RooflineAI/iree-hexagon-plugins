// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_HEXAGON_ARM_DSP_PROFILER_H_
#define IREE_HAL_DRIVERS_HEXAGON_ARM_DSP_PROFILER_H_

#include "hexagon/arm_dsp/pmu/hexagon_pmu_events_ids.h"
#include <stdint.h>

// Profiler buffer layout shared between ARM host and DSP.
// ARM allocates/initializes; DSP writes records and updates the header.

static const double tick_timer_freq_MHz = 19.2;

// Most zones one profile times, and the size of a zone's name with its NUL.
#define HEXAGON_PROFILER_MAX_COUNTERS 32
#define HEXAGON_PROFILER_COUNTER_NAME_SIZE 32

typedef struct hexagon_pmu_counters_s {
  uint32_t cts[HEXAGON_PMU_COUNTERS];
} __attribute__((packed)) hexagon_pmu_counters_t;

typedef struct hexagon_pmu_counters_ids_s {
  uint32_t ids[HEXAGON_PMU_COUNTERS];
} __attribute__((packed)) hexagon_pmu_counters_ids_t;

static const hexagon_pmu_counters_ids_t default_ids = {
    HEX_PMU_EVENT_COMMITTED_INSTS,
    HEX_PMU_EVENT_COMMITTED_PKT_ANY,
    HEX_PMU_EVENT_HVX_ACTIVE,
    HEX_PMU_EVENT_HVX_PKT,
    HEX_PMU_EVENT_L2_DU_READ_MISS,
    HEX_PMU_EVENT_L2_DU_STORE_MISS,
    HEX_PMU_EVENT_VTCM_FIFO_FULL_CYCLES,
    HEX_PMU_EVENT_ANY_DU_REPLAY};

#define HEXAGON_PROFILER_ZONES                                                 \
  HEXAGON_PROFILER_ZONE(DSP_EXECUTION, "DSP execution")                        \
  HEXAGON_PROFILER_ZONE(SCHEDULE, "Schedule")                                  \
  HEXAGON_PROFILER_ZONE(KERNEL, "Kernel")                                      \
  HEXAGON_PROFILER_ZONE(BARRIER, "Barrier")                                    \
  HEXAGON_PROFILER_ZONE(COPY, "Copy")                                          \
  HEXAGON_PROFILER_ZONE(FILL, "Fill")                                          \
  HEXAGON_PROFILER_ZONE(MEMORY_MANAGEMENT, "Mem Management")                   \
  HEXAGON_PROFILER_ZONE(MARKER, "Marker")                                      \
  HEXAGON_PROFILER_ZONE(MERGED_CALL, "Merged call")                            \
  HEXAGON_PROFILER_ZONE(TEAM_EVENT, "Team event")                              \
  HEXAGON_PROFILER_ZONE(UNKNOWN, "Unknown")

typedef enum iree_hal_hexagon_profiler_zone_types_s {
#define HEXAGON_PROFILER_ZONE(id, name) id,
  HEXAGON_PROFILER_ZONES
#undef HEXAGON_PROFILER_ZONE
      ZONES_COUNT
} iree_hal_hexagon_profiler_zone_types_t;

static const char *const zone_names[ZONES_COUNT] = {
#define HEXAGON_PROFILER_ZONE(id, name) name,
    HEXAGON_PROFILER_ZONES
#undef HEXAGON_PROFILER_ZONE
};

static inline const char *
zone_to_string(iree_hal_hexagon_profiler_zone_types_t type) {
  return (type >= 0 && type < ZONES_COUNT) ? zone_names[type]
                                           : "Invalid zone name";
}

typedef struct hexagon_rt_prof_header_s {
  hexagon_pmu_counters_ids_t pmu_event_ids;
  // Capacity of the records array following this header.
  uint32_t num_records;
  uint32_t started_records;
  uint32_t dropped_records;
  uint64_t start_cmd_buffer_exec_cpu_time;
  // DSP-side bookkeeping for overflowed begin/end pairs. Overflowed records are
  // not written to the records array, but matching ends still need to be
  // consumed before closing the next real record.
  uint32_t dropped_open_records;
  // Zones generated code times by name (hexagon_runtime_zone_end): the DSP
  // adds each zone's timer ticks to the running dispatch's row of
  // counter_count uint64_t. Rows start counter_rows_offset bytes from this
  // header, 8-aligned after the records, one per command by command index:
  // dispatches may run concurrently.
  uint32_t counter_count;
  uint32_t counter_row_count;
  uint32_t counter_rows_offset;
  char counter_names[HEXAGON_PROFILER_MAX_COUNTERS]
                    [HEXAGON_PROFILER_COUNTER_NAME_SIZE];
  // Followed by num_records hexagon_rt_prof_record_t
} __attribute__((packed)) hexagon_rt_prof_header_t;

// This struct is written to only by the dsp side
typedef struct hexagon_rt_prof_record_s {
  uint64_t start_timer_ticks_timestamp;
  uint64_t stop_timer_ticks_timestamp;

  // These must be 4 byte aligned, otherwise syscalls will fail
  hexagon_pmu_counters_t start_pmu_registers_stamp;
  hexagon_pmu_counters_t stop_pmu_registers_stamp;

  // This is extra information dependent on the zone_type.
  // For kernels, it is the name of the function
  char extra_info[64];

  uint16_t zone_type;
  uint8_t record_completed;
  // Needed for the structs above
  uint8_t _pad;

  // DSP thread that started the record. Must stay 4 byte aligned and keep the
  // record size a multiple of 4 (for the PMU stamps of the following records).
  uint32_t thread_id;
  // For KERNEL records, the index of the dispatch's command in its command
  // buffer: dispatches may run concurrently, so records are not in command
  // order.
  uint32_t command_index;

  // For MERGED_CALL records: which call of the merged dispatch at
  // command_index, the workgroups of it this thread ran from start to stop,
  // and the ticks they ran. TEAM_EVENT records (a profile's "timeline"
  // counter): the hexagon_rt_team_event_kind_t in call_ordinal, the
  // workgroup in call_workgroups, the worker's call in call_busy_ticks.
  uint32_t call_ordinal;
  uint32_t call_workgroups;
  uint64_t call_busy_ticks;
} __attribute__((packed)) hexagon_rt_prof_record_t;

_Static_assert(sizeof(hexagon_rt_prof_record_t) % 4 == 0,
               "profiler records must keep the PMU stamps 4 byte aligned");

#endif // IREE_HAL_DRIVERS_HEXAGON_ARM_DSP_PROFILER_H_
