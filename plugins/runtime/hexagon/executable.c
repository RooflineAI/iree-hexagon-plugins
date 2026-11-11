// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/executable.h"

#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "AEEStdErr.h"
#include "hexagon/serialize/rpc_types.h"
#include "hexagon/utils.h"
#include "hexagon_dsp.h"
#include "iree/base/api.h"
#include "iree/base/internal/atomics.h"
#include "iree/hal/api.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_executable_t
//===----------------------------------------------------------------------===//

// An exported function of a loaded executable.
typedef struct iree_hal_hexagon_function_t {
  char *name;
  rpc_function_handle_t handle;
} iree_hal_hexagon_function_t;

typedef struct iree_hal_hexagon_executable_t {
  iree_hal_resource_t resource;
  iree_allocator_t host_allocator;
  rpc_session_handle_t rpc_session_handle; // not owned, owner: device
  char *so_file_path;
  rpc_executable_handle_t rpc_executable_handle;
  // The functions the DSP exports, in export order: a function's token is its
  // index here.
  iree_hal_hexagon_function_t *functions;
  iree_host_size_t function_count;
  iree_host_size_t function_capacity;
  // Process-local nonzero id naming this executable in profiles.
  uint64_t profile_id;
} iree_hal_hexagon_executable_t;

static iree_atomic_int64_t iree_hal_hexagon_executable_next_profile_id =
    IREE_ATOMIC_VAR_INIT(1);

static const iree_hal_executable_vtable_t iree_hal_hexagon_executable_vtable;

static iree_hal_hexagon_executable_t *
iree_hal_hexagon_executable_cast(iree_hal_executable_t *base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_hexagon_executable_vtable);
  return (iree_hal_hexagon_executable_t *)base_value;
}

static iree_status_t iree_hal_hexagon_executable_set_up(
    const iree_hal_executable_params_t *executable_params,
    rpc_session_handle_t rpc_session_handle,
    iree_hal_hexagon_executable_t *executable) {
  // To load the instructions to DSP memory and have it executable, it needs
  // to be written to an .so file which needs to be dlopen-ed on the DSP.

  // The executable data is the linked Hexagon ELF shared object (built by the
  // compiler in HexagonExecutableSerialization.cpp).
  // check the ELF magic bytes.
  const void *elf_data = executable_params->executable_data.data;
  iree_host_size_t elf_length = executable_params->executable_data.data_length;
  static const uint8_t elf_magic[4] = {0x7F, 'E', 'L', 'F'};
  if (elf_length < sizeof(elf_magic) ||
      memcmp(elf_data, elf_magic, sizeof(elf_magic)) != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "hexagon executable data is not an ELF file");
  }

  // Create .so file in temporary directory.
  char *tmpdir = getenv("TMPDIR");
  if (!tmpdir) {
    tmpdir = "/tmp";
  }
  // Template for mkstemps() below. The XXXXXX part will be randomized, so we
  // need a writable buffer here. The suffix length (how many characters follow
  // the XXXXXX part) is needed by the function call, so keep this in sync.
  static const char *so_file_slash_name = "/iree-run-module-hexagon-XXXXXX.so";
  static const int so_file_suffix_length = 3;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(executable->host_allocator,
                            strlen(tmpdir) + strlen(so_file_slash_name) + 1,
                            (void **)&executable->so_file_path));
  strcpy(executable->so_file_path, tmpdir);
  strcat(executable->so_file_path, so_file_slash_name);
  int so_fd = mkstemps(executable->so_file_path, so_file_suffix_length);
  if (so_fd == -1) {
    return IREE_HAL_HEXAGON_MAKE_STATUS_FROM_ERRNO("could not open .so file");
  }
  ssize_t so_wr_ret = write(so_fd, elf_data, elf_length);
  close(so_fd);
  if (so_wr_ret != (ssize_t)elf_length) {
    return IREE_HAL_HEXAGON_MAKE_STATUS_FROM_ERRNO("could not write .so file");
  }

  // Load executable on DSP side.
  int dsp_err = hexagon_dsp_executable_load(executable->rpc_session_handle,
                                            executable->so_file_path,
                                            &executable->rpc_executable_handle);
  if (dsp_err != AEE_SUCCESS) {
    return IREE_HAL_HEXAGON_MAKE_STATUS_FROM_DSP_ERR(
        dsp_err, "could not load .so file on DSP");
  }

  // List the exported functions once, so lookups and reflection don't call
  // the DSP.
  char name[1024];
  for (int index = 0;; ++index) {
    rpc_function_handle_t handle = 0;
    dsp_err = hexagon_dsp_executable_get_function(
        executable->rpc_session_handle, executable->rpc_executable_handle,
        index, name, sizeof(name), &handle);
    if (dsp_err != AEE_SUCCESS) {
      return IREE_HAL_HEXAGON_MAKE_STATUS_FROM_DSP_ERR(
          dsp_err, "could not list the functions of the DSP executable");
    }
    // No handle: past the last export.
    if (!handle) {
      break;
    }
    if (executable->function_count == executable->function_capacity) {
      IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
          executable->host_allocator, 16, sizeof(*executable->functions),
          &executable->function_capacity, (void **)&executable->functions));
    }
    iree_hal_hexagon_function_t *function =
        &executable->functions[executable->function_count];
    iree_host_size_t length = strlen(name);
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        executable->host_allocator, length + 1, (void **)&function->name));
    memcpy(function->name, name, length + 1);
    function->handle = handle;
    ++executable->function_count;
  }

  return iree_ok_status();
}

iree_status_t iree_hal_hexagon_executable_create(
    const iree_hal_executable_params_t *executable_params,
    iree_allocator_t host_allocator, rpc_session_handle_t rpc_session_handle,
    iree_hal_executable_t **out_executable) {
  IREE_ASSERT_ARGUMENT(executable_params);
  IREE_ASSERT_ARGUMENT(out_executable);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_executable = NULL;

  // Allocate storage for the executable and its associated data structures.
  iree_hal_hexagon_executable_t *executable = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*executable),
                                (void **)&executable));
  iree_hal_resource_initialize(&iree_hal_hexagon_executable_vtable,
                               &executable->resource);
  executable->host_allocator = host_allocator;
  executable->rpc_session_handle = rpc_session_handle;
  executable->profile_id = (uint64_t)iree_atomic_fetch_add(
      &iree_hal_hexagon_executable_next_profile_id, 1,
      iree_memory_order_relaxed);

  // TODO(hexagon): load executable module(s). Note that the input data should
  // be treated as untrusted and should be verified to the best ability the
  // format provides. A target that cannot provide verification will be treated
  // as unsafe. For JIT-style implementations as much work as possible should be
  // done here so that errors can be propagated back to users - do not defer
  // preparation.
  //
  // In general the executable should only retain information required to
  // service the command buffer implementation that will be dispatching entry
  // points within it. Optionally information can be retained for tracing and
  // debugging.
  //
  // Implementations with flexible formats (ELF, etc) can directly use those for
  // metadata as well with custom sections. If an implementation does not have a
  // flexible format or support linking and requires several modules a wrapper
  // can be used instead. In upstream IREE HALs Flatbuffers is used and is the
  // preferred format (zero-copy, mmappable, verifiable, near header-only dep
  // with no binary size or runtime overheads, etc) and is the easiest to use,
  // but you do you.

  iree_status_t status = iree_hal_hexagon_executable_set_up(
      executable_params, rpc_session_handle, executable);

  if (iree_status_is_ok(status)) {
    *out_executable = (iree_hal_executable_t *)executable;
  } else {
    iree_hal_executable_destroy((iree_hal_executable_t *)executable);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

rpc_executable_handle_t iree_hal_hexagon_executable_get_rpc_executable(
    iree_hal_executable_t *base_executable) {
  iree_hal_hexagon_executable_t *executable =
      iree_hal_hexagon_executable_cast(base_executable);
  if (!iree_hal_resource_is(&executable->resource,
                            &iree_hal_hexagon_executable_vtable)) {
    return 0;
  }
  return executable->rpc_executable_handle;
}

uint64_t
iree_hal_hexagon_executable_profile_id(iree_hal_executable_t *base_executable) {
  return iree_hal_hexagon_executable_cast(base_executable)->profile_id;
}

static void
iree_hal_hexagon_executable_destroy(iree_hal_executable_t *base_executable) {
  iree_hal_hexagon_executable_t *executable =
      iree_hal_hexagon_executable_cast(base_executable);
  iree_allocator_t host_allocator = executable->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  // TODO(hexagon): release any implementation resources.
  if (executable->so_file_path) {
    unlink(executable->so_file_path);
    iree_allocator_free(host_allocator, executable->so_file_path);
  }

  for (iree_host_size_t i = 0; i < executable->function_count; ++i) {
    iree_allocator_free(host_allocator, executable->functions[i].name);
  }
  iree_allocator_free(host_allocator, executable->functions);

  iree_allocator_free(host_allocator, executable);

  IREE_TRACE_ZONE_END(z0);
}

// The IREE HAL VM module resolves executable functions by name at module init
// (iree_hal_module_executable_lookup_function -> lookup_function_by_name).
// The executable lists the DSP's exports when it is loaded, so a function's
// token is its index in that list, as profiles and replay number functions;
// dispatch commands carry its DSP function handle.
static iree_host_size_t
iree_hal_hexagon_executable_function_count(iree_hal_executable_t *base) {
  return iree_hal_hexagon_executable_cast(base)->function_count;
}

static iree_status_t iree_hal_hexagon_executable_lookup_function_by_name(
    iree_hal_executable_t *base, iree_string_view_t name,
    iree_hal_executable_function_t *out_function) {
  iree_hal_hexagon_executable_t *executable =
      iree_hal_hexagon_executable_cast(base);
  for (iree_host_size_t i = 0; i < executable->function_count; ++i) {
    if (iree_string_view_equal(
            name, iree_make_cstring_view(executable->functions[i].name))) {
      *out_function = iree_hal_executable_function_from_index((uint32_t)i);
      return iree_ok_status();
    }
  }
  *out_function = iree_hal_executable_function_invalid();
  return iree_make_status(IREE_STATUS_NOT_FOUND,
                          "no hexagon export named '%.*s'", (int)name.size,
                          name.data);
}

// Only the name is known on the host; the other fields stay zero.
static iree_status_t iree_hal_hexagon_executable_function_info(
    iree_hal_executable_t *base, iree_hal_executable_function_t function,
    iree_hal_executable_function_info_t *out_info) {
  iree_hal_hexagon_executable_t *executable =
      iree_hal_hexagon_executable_cast(base);
  if (!iree_hal_executable_function_is_index_in_range(
          function, executable->function_count)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "hexagon executable function %" PRIu64 " out of range", function.value);
  }
  memset(out_info, 0, sizeof(*out_info));
  out_info->name = iree_make_cstring_view(
      executable->functions[iree_hal_executable_function_index(function)].name);
  return iree_ok_status();
}

iree_status_t iree_hal_hexagon_executable_function_handle(
    iree_hal_executable_t *base_executable,
    iree_hal_executable_function_t function,
    rpc_function_handle_t *out_handle) {
  iree_hal_hexagon_executable_t *executable =
      iree_hal_hexagon_executable_cast(base_executable);
  if (!iree_hal_executable_function_is_index_in_range(
          function, executable->function_count)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "hexagon executable function %" PRIu64 " out of range", function.value);
  }
  *out_handle =
      executable->functions[iree_hal_executable_function_index(function)]
          .handle;
  return iree_ok_status();
}

static iree_status_t iree_hal_hexagon_executable_function_parameters(
    iree_hal_executable_t *base, iree_hal_executable_function_t function,
    iree_host_size_t capacity,
    iree_hal_executable_function_parameter_t *out_parameters) {
  (void)base;
  (void)function;
  (void)capacity;
  (void)out_parameters;
  return iree_make_status(
      IREE_STATUS_UNIMPLEMENTED,
      "hexagon executable parameter reflection not implemented");
}

// Hexagon executables do not expose global buffers.
static iree_status_t iree_hal_hexagon_executable_lookup_global_by_name(
    iree_hal_executable_t *base, iree_string_view_t name,
    iree_hal_queue_affinity_t queue_affinity, iree_hal_buffer_t **out_buffer) {
  (void)base;
  (void)name;
  (void)queue_affinity;
  *out_buffer = NULL;
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "hexagon executable global lookup not implemented");
}

static const iree_hal_executable_vtable_t iree_hal_hexagon_executable_vtable = {
    .destroy = iree_hal_hexagon_executable_destroy,
    .function_count = iree_hal_hexagon_executable_function_count,
    .function_info = iree_hal_hexagon_executable_function_info,
    .function_parameters = iree_hal_hexagon_executable_function_parameters,
    .lookup_function_by_name =
        iree_hal_hexagon_executable_lookup_function_by_name,
    .lookup_global_by_name = iree_hal_hexagon_executable_lookup_global_by_name,
};
