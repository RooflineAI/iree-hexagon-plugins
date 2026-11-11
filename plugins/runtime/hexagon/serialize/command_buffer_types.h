// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_HEXAGON_SERIALIZE_COMMAND_BUFFER_TYPES_H_
#define IREE_HAL_DRIVERS_HEXAGON_SERIALIZE_COMMAND_BUFFER_TYPES_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/utils/resource_set.h"
#include "rpc_types.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_command_buffer_t
//===----------------------------------------------------------------------===//

/// Function pointer type for obtaining the file descriptor for a mapped RPCmem
/// buffer.
/// It is used to pass the translation function to the serialization functions
/// in order to decouple unit tests from the actual HAL.
/// @param[in] buffer pointer to IREE buffer
/// @param[out] out_fd filled with file descriptor of RPCmem for use on DSP
/// @return IREE status
typedef iree_status_t (*iree_hal_hexagon_get_buffer_fd_t)(
    iree_hal_buffer_t *buffer, int *out_fd, uint64_t *out_alloc_size);

/// an entry in the command buffer
typedef struct iree_hal_hexagon_command_buffer_entry_s {
  /// next entry in linked list
  struct iree_hal_hexagon_command_buffer_entry_s *next;
  /// size of command data
  iree_host_size_t size;
  /// command data (beginning with hexagon_rt_arm_dsp_cmd_base_t) follows here,
  /// allocated within same memory block
} iree_hal_hexagon_command_buffer_entry_t;

typedef struct iree_hal_hexagon_command_buffer_t {
  iree_hal_command_buffer_t base;
  iree_allocator_t host_allocator;
  rpc_session_handle_t rpc_session_handle; // not owned, owner: device
  /// linked list of entries
  //@{
  iree_hal_hexagon_command_buffer_entry_t *first_entry;
  iree_hal_hexagon_command_buffer_entry_t *last_entry;
  //@}
  /// owned resources, that's buffers used in direct buffer references (actual
  /// buffers being referenced at recording time) in transfers and dispatches
  iree_hal_resource_set_t *resource_set;
  /// command buffer on DSP side (valid if finalized, otherwise 0)
  rpc_command_buffer_handle_t rpc_command_buffer_handle;
  // Profiler record capacity reserved for this command buffer execution.
  uint32_t profiler_record_capacity;
  // Extra profiler records reserved for generated dispatch-internal markers
  // for each recorded dispatch.
  uint32_t profiler_extra_records_per_dispatch;
  // What profiles say about the recorded commands, kept past end().
  struct {
    bool keep;
    // One record per command, in recording order.
    iree_hal_profile_command_operation_record_t *operations;
    iree_host_size_t operation_count;
    iree_host_size_t operation_capacity;
    // The executables the dispatches use, each once and retained.
    iree_hal_executable_t **executables;
    iree_host_size_t executable_count;
    iree_host_size_t executable_capacity;
  } profile;
} iree_hal_hexagon_command_buffer_t;

#endif // IREE_HAL_DRIVERS_HEXAGON_SERIALIZE_COMMAND_BUFFER_TYPES_H_
