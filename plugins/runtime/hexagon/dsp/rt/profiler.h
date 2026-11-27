// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HEXAGON_DSP_RT_PROFILER_H
#define HEXAGON_DSP_RT_PROFILER_H

#include "hexagon/arm_dsp/profiler.h"
#include "hexagon/dsp/rt/executable_library.h"
#include <stdbool.h>
#include <stdint.h>

/**
 * @brief Profiler context that can be used to profile things in multithreaded
 *        environments.
 * This structure serves multiple purposes:
 *   - Separation of run-time state of profiler and raw profiler memory
 *     blocked passed from ARM host (header, records).
 *   - Only have a single pointer to pass to the profiler start function.
 *     So only one pointer needs to be plumbed through to wherever profiler is
 *     needed.
 *   - Decouple data types of counters in the data structures shared with ARM
 *     host and used in QuRT atomic calls. (Technically, it is uint32 and
 *     unsigned int, which is the same underlying type by coincidence. It's
 *     still a cleaner design to not have QuRT atomic calls work on fields of a
 *     data structure shared with ARM host.)
 * How it works / is used:
 *   - The structure contains pointers to the not directly thread-safe
 *     profiler header and the memory for the profiler records. Reading
 *     information that does not change (like number of records in buffer)
 *     is thread-safe. As each profiler entry is accessed by only one thread,
 *     filling it directly in the records array (that is shared with ARM host)
 *     is fine, because ARM host will not access it until DSP side is done.
 *   - There is an atomic copy of the counters for thread-safe usage. It is
 *     initialized at the beginning and copied back to the header at the end.
 *     Both of this happens in non-threaded environment.
 */
typedef struct hexagon_rt_prof_context_s {
  hexagon_rt_prof_header_t *header;  /**< profiler headers passed by ARM host */
  hexagon_rt_prof_record_t *records; /**< records storage passed by ARM host */
  /** index of next record to use, out of records if equal to num_records,
   * QuRT atomic */
  unsigned int next_record_idx;
  /** number of dropped records due to insufficient number of records */
  unsigned int dropped_records;
  /** the dispatches' zone rows, NULL when no zone is timed */
  uint64_t *counter_rows;
  /** whether the profile asked for a "timeline" counter: merged dispatches'
   * workers then record each step as a TEAM_EVENT */
  bool timeline;
} hexagon_rt_prof_context_t;

/**
 * @brief Initialize a profiler context that can be used to profile things
 *        in multithreaded environment.
 * This function needs to be called in non-threaded environment.
 * @param header Profiler header shared between ARM host and DSP.
 * @param records Profiler records array following the header.
 * @param[out] out_prof_context The profiler context data structure to be
 *                              initialized.
 */
void profiler_context_init(hexagon_rt_prof_header_t *header,
                           hexagon_rt_prof_record_t *records,
                           hexagon_rt_prof_context_t *out_prof_context);

/**
 * @brief De-initialize a profiler context and copy back the counters to the
 *        original header.
 * This function needs to be called in non-threaded environment.
 * @param prof_context The profiler context data structure to be de-initialized
 */
void profiler_context_deinit(hexagon_rt_prof_context_t *prof_context);

/**
 * @brief Starts a profiler measurement for the given zone.
 *
 * Writes the zone type, start timestamp, and PMU counters into the next
 * available record. If no record slot is available, it counts the dropped
 * record, logs an error and returns NULL.
 *
 * @param prof_context The profiler context data structure to which to add the
 *                     profiler record.
 * @param zone_type Zone identifier to associate with this record.
 * @param extra_info Additional information (string) to be copied into the
 *                   record. Supports up to 63 characters and longer strings
 *                   will be truncated. May be NULL if no extra information
 *                   is present.
 * @return profiler record being filled, NULL if no record available
 */
hexagon_rt_prof_record_t *
profiler_measurement_start(hexagon_rt_prof_context_t *prof_context,
                           uint32_t zone_type, const char *extra_info);

/**
 * @brief Finishes the most recent in-flight profiler measurement.
 *
 * Writes the stop timestamp and PMU counters to the passed record and marks it
 * completed. Logs an error if the profiler record is already marked completed.
 * If NULL is passed, this becomes a no-op.
 *
 * @param record Profiler record being filled. May be NULL.
 */
void profiler_measurement_finish_and_record(hexagon_rt_prof_record_t *record);

/// A worker's call of a merged dispatch being timed: the workgroups of it the
/// worker ran in a row, one MERGED_CALL record once the worker moves to
/// another call or the dispatch ends (profiler_call_flush). A worker's own,
/// so timing a call takes no atomics.
typedef struct hexagon_rt_prof_call_s {
  hexagon_rt_prof_context_t *prof_context;
  uint32_t command_index;
  /// The call, UINT32_MAX while none is timed.
  uint32_t call;
  uint32_t workgroups;
  uint64_t first;
  uint64_t last;
  uint64_t busy;
  /// The worker's index: its timeline events' buffer.
  uint32_t worker;
} hexagon_rt_prof_call_t;

/// The zones of a running dispatch: its row, and the name pointers generated
/// code passed, cached per dispatch since another executable may reuse an
/// address; and the worker's call when it is a merged dispatch's worker.
typedef struct hexagon_rt_prof_zones_s {
  const hexagon_rt_prof_header_t *header;
  uint64_t *row;
  const char *names[HEXAGON_PROFILER_MAX_COUNTERS];
  hexagon_rt_prof_call_t *call;
} hexagon_rt_prof_zones_t;

/**
 * @brief Makes the zone row of the dispatch at |command_index| the
 *        one hexagon_runtime_zone_end adds to on this thread until
 *        profiler_zones_end.
 * Rows are zeroed once at context initialization. Workgroups on several
 * threads add to one dispatch's row atomically; each thread keeps its own
 * cache of zone names.
 * @param prof_context The profiler context, NULL when not profiling: then no
 *                     row is active.
 * @param command_index The dispatch's command index.
 * @param zones Storage for the dispatch's zones until profiler_zones_end.
 */
void profiler_zones_begin(hexagon_rt_prof_context_t *prof_context,
                          uint32_t command_index,
                          hexagon_rt_prof_zones_t *zones);

/**
 * @brief Ends the running dispatch's zones: no row is active on this thread
 *        after it.
 */
void profiler_zones_end(void);

/**
 * @brief Starts timing a merged dispatch's calls on one worker: none yet.
 * @param call The worker's call, NULL when not profiling.
 */
void profiler_call_begin(hexagon_rt_prof_call_t *call,
                         hexagon_rt_prof_context_t *prof_context,
                         uint32_t command_index);

/**
 * @brief Records the worker's timed call, if any, as a MERGED_CALL record.
 * @param call The worker's call, NULL when not profiling.
 */
void profiler_call_flush(hexagon_rt_prof_call_t *call);

/// Makes |call| team worker |worker|'s, whose timeline it buffers.
void profiler_call_set_worker(hexagon_rt_prof_call_t *call, uint32_t worker);

/// Writes the worker's buffered timeline events as TEAM_EVENT records, once
/// its dispatch is done: kept in the worker's memory until then, an event
/// costs no record.
void profiler_call_flush_events(hexagon_rt_prof_call_t *call);

/**
 * @brief API called from inside dispatches.
 * @{
 */

/**
 * @brief Starts a profiler zone using the active dispatch profiler context.
 *
 * This is intended for generated code. It is a no-op when no active profiler
 * context is set.
 *
 * @param dispatch_state The dispatch state from which to get the profiler
 *                       context data structure. May be NULL.
 * @param zone_type Zone identifier to associate with this record.
 * @param extra_info Additional information (string) to be copied into the
 *                   record. Supports up to 63 characters and longer strings
 *                   will be truncated. May be NULL if no extra information
 *                   is present.
 * @return profiler record being filled, NULL if no dispatch_state, no
 *         profiler context or no record
 *         storage space available
 */
hexagon_rt_prof_record_t *hexagon_runtime_profiler_zone_begin(
    const hexagon_executable_dispatch_state_t *dispatch_state,
    uint32_t zone_type, const char *extra_info);

/**
 * @brief Finishes the passed profiler zone in the active dispatch
 * profiler context.
 *
 * This is intended for generated code. It is a no-op when no active profiler
 * context is set.
 *
 * @param record Profiler record being filled. May be NULL.
 */
void hexagon_runtime_profiler_zone_end(hexagon_rt_prof_record_t *record);

/**
 * @brief Reads the DSP timer at the start of a zone.
 *
 * This is intended for generated code, which passes the value to
 * hexagon_runtime_zone_end.
 *
 * @return the DSP timer, in ticks
 */
uint64_t hexagon_runtime_zone_begin(void);

/**
 * @brief Adds the ticks since |start| to the running dispatch's zone |name|.
 *
 * This is intended for generated code. It is a no-op when no row is active or
 * the profile times no zone of that name.
 *
 * @param name The zone's name, NUL-terminated.
 * @param start What hexagon_runtime_zone_begin returned.
 */
void hexagon_runtime_zone_end(const char *name, uint64_t start);

/**
 * @brief Adds a workgroup of call |call| of the running merged dispatch, run
 *        from |start| until now, to the worker's timed call.
 *
 * This is intended for a merged dispatch's generated code. It is a no-op when
 * the dispatch is not profiled.
 *
 * @param call The call's position in the merged dispatch.
 * @param start What hexagon_runtime_zone_begin returned.
 */
void hexagon_runtime_call_end(uint32_t call, uint64_t start);

/// A merged dispatch's worker's steps, for a profile's timeline.
typedef enum hexagon_rt_team_event_kind_e {
  HEXAGON_RT_EVENT_PREPARE = 1,
  HEXAGON_RT_EVENT_EXECUTE = 2,
  HEXAGON_RT_EVENT_DMA_IN = 3,  // awaiting a slot's inputs
  HEXAGON_RT_EVENT_DMA_OUT = 4, // awaiting a slot's outputs
  HEXAGON_RT_EVENT_LEVEL = 5,   // returned_wait's spin
  HEXAGON_RT_EVENT_CLAIM = 6,   // waiting for claim-window space
  HEXAGON_RT_EVENT_HMX_QUEUE = 7,
  HEXAGON_RT_EVENT_HMX_RUN = 8,
  HEXAGON_RT_EVENT_HMX_AWAIT = 9,
  HEXAGON_RT_EVENT_DMA_SYNC = 10, // hexagon_runtime_dma_finish's wait
  HEXAGON_RT_EVENT_PROLOGUE = 11, // the runtime's, before generated code
  HEXAGON_RT_EVENT_ENTRY = 12,    // the generated code's entry
} hexagon_rt_team_event_kind_t;

/// Whether a running profile asked for a timeline ("timeline" counter): the
/// team then records its steps, and reads no timer for them otherwise.
extern bool hexagon_rt_timeline;

/// The timer, for a timeline event's ends; 0 with no timeline.
static inline uint64_t hexagon_rt_timeline_now(void) {
  uint64_t ticks = 0;
  if (hexagon_rt_timeline)
    __asm__ __volatile__(" %0 = UTIMER \n" : "=r"(ticks));
  return ticks;
}

/// Records the calling worker's step from |start| to |stop| (timer ticks) on
/// |workgroup| when its dispatch's profile has a timeline, else nothing.
void hexagon_rt_team_event(hexagon_rt_team_event_kind_t kind,
                           uint32_t workgroup, uint64_t start, uint64_t stop);

/**
 * @}
 */

#endif // HEXAGON_DSP_RT_PROFILER_H
