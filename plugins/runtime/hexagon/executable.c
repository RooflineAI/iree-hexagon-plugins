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
#include "iree/hal/api.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_executable_t
//===----------------------------------------------------------------------===//

typedef struct iree_hal_hexagon_executable_t {
  iree_hal_resource_t resource;
  iree_allocator_t host_allocator;
  rpc_session_handle_t rpc_session_handle; // not owned, owner: device
  /// path of the .so file, NULL once the file has been deleted
  char *so_file_path;
  rpc_executable_handle_t rpc_executable_handle;
  // The exported functions in export (ordinal) order, as listed by the DSP:
  // their DSP function handles and names (pointing into name_storage).
  iree_host_size_t function_count;
  rpc_function_handle_t *function_handles;
  iree_string_view_t *function_names;
  char *name_storage;
} iree_hal_hexagon_executable_t;

static const iree_hal_executable_vtable_t iree_hal_hexagon_executable_vtable;

static iree_hal_hexagon_executable_t *
iree_hal_hexagon_executable_cast(iree_hal_executable_t *base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_hexagon_executable_vtable);
  return (iree_hal_hexagon_executable_t *)base_value;
}

/// Fetches the export table (function handles and names) from the DSP, for
/// the index-based reflection queries.
static iree_status_t iree_hal_hexagon_executable_list_functions(
    iree_hal_hexagon_executable_t *executable) {
  // The DSP fills the buffers only if both are big enough. Start with a guess
  // that fits most executables, and retry once with the reported sizes.
  int capacity = 16;
  int names_capacity = 1024;
  for (int attempt = 0; attempt < 2; ++attempt) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        executable->host_allocator,
        (iree_host_size_t)capacity * sizeof(*executable->function_handles),
        (void **)&executable->function_handles));
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        executable->host_allocator, (iree_host_size_t)names_capacity,
        (void **)&executable->name_storage));
    int function_count = 0;
    int names_length = 0;
    int dsp_err = hexagon_dsp_executable_functions(
        executable->rpc_session_handle, executable->rpc_executable_handle,
        executable->function_handles, capacity, executable->name_storage,
        names_capacity, &function_count, &names_length);
    if (dsp_err != AEE_SUCCESS) {
      return IREE_HAL_HEXAGON_MAKE_STATUS_FROM_DSP_ERR(
          dsp_err, "could not list the executable's functions on DSP");
    }
    if (function_count <= capacity && names_length <= names_capacity) {
      executable->function_count = (iree_host_size_t)function_count;
      break;
    }
    // else: give the dsp larger buffers to fill in all information
    iree_allocator_free(executable->host_allocator,
                        executable->function_handles);
    iree_allocator_free(executable->host_allocator, executable->name_storage);
    executable->function_handles = NULL;
    executable->name_storage = NULL;
    if (attempt == 1) {
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "the DSP's export table changed size");
    }
    capacity = iree_max(function_count, 1);
    names_capacity = iree_max(names_length, 1);
  }

  if (executable->function_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      executable->host_allocator,
      executable->function_count * sizeof(*executable->function_names),
      (void **)&executable->function_names));
  const char *name = executable->name_storage;
  for (iree_host_size_t i = 0; i < executable->function_count; ++i) {
    executable->function_names[i] = iree_make_cstring_view(name);
    name += executable->function_names[i].size + 1;
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_hexagon_executable_set_up(
    const iree_hal_executable_params_t *executable_params,
    rpc_session_handle_t rpc_session_handle, int keep_executable_files,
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
    // No file was created, so there is nothing to delete later. Create the
    // status first, as freeing might change errno.
    iree_status_t status =
        IREE_HAL_HEXAGON_MAKE_STATUS_FROM_ERRNO("could not open .so file");
    iree_allocator_free(executable->host_allocator, executable->so_file_path);
    executable->so_file_path = NULL;
    return status;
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

  // The DSP is done with the file once the load call returns (the loader has
  // copied the code to DSP memory), so delete it right away, unless it should
  // be kept for tools that read symbols from it. Otherwise, it is deleted when
  // the executable is destroyed.
  if (!keep_executable_files) {
    unlink(executable->so_file_path);
    iree_allocator_free(executable->host_allocator, executable->so_file_path);
    executable->so_file_path = NULL;
  }

  if (dsp_err != AEE_SUCCESS) {
    return IREE_HAL_HEXAGON_MAKE_STATUS_FROM_DSP_ERR(
        dsp_err, "could not load .so file on DSP");
  }

  return iree_hal_hexagon_executable_list_functions(executable);
}

iree_status_t iree_hal_hexagon_executable_create(
    const iree_hal_executable_params_t *executable_params,
    iree_allocator_t host_allocator, rpc_session_handle_t rpc_session_handle,
    int keep_executable_files, iree_hal_executable_t **out_executable) {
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
      executable_params, rpc_session_handle, keep_executable_files, executable);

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

static void
iree_hal_hexagon_executable_destroy(iree_hal_executable_t *base_executable) {
  iree_hal_hexagon_executable_t *executable =
      iree_hal_hexagon_executable_cast(base_executable);
  iree_allocator_t host_allocator = executable->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  if (executable->rpc_executable_handle) {
    // Nothing to do on failure: destroy cannot report errors.
    (void)hexagon_dsp_executable_close(executable->rpc_session_handle,
                                       executable->rpc_executable_handle);
  }
  iree_allocator_free(host_allocator, executable->function_handles);
  iree_allocator_free(host_allocator, executable->function_names);
  iree_allocator_free(host_allocator, executable->name_storage);
  if (executable->so_file_path) {
    unlink(executable->so_file_path);
    iree_allocator_free(host_allocator, executable->so_file_path);
  }

  iree_allocator_free(host_allocator, executable);

  IREE_TRACE_ZONE_END(z0);
}

// The IREE HAL VM module resolves executable functions by name at module init
// (iree_hal_module_executable_lookup_function -> lookup_function_by_name). The
// names are only known to the executable library loaded on the DSP, so the
// lookup is forwarded to the DSP, which returns a DSP function handle. That
// handle is the opaque function token and is passed back to the DSP in
// dispatch commands.
//
// The index-based reflection queries (used e.g. by HAL replay recording) are
// served from the export table fetched from the DSP at load time, so
// function_info accepts both a dense export index and a DSP function handle.
// The two cannot collide: a handle is a DSP heap address, far above any index.
static iree_host_size_t
iree_hal_hexagon_executable_function_count(iree_hal_executable_t *base) {
  return iree_hal_hexagon_executable_cast(base)->function_count;
}

static iree_status_t iree_hal_hexagon_executable_lookup_function_by_name(
    iree_hal_executable_t *base, iree_string_view_t name,
    iree_hal_executable_function_t *out_function) {
  iree_hal_hexagon_executable_t *executable =
      iree_hal_hexagon_executable_cast(base);
  *out_function = iree_hal_executable_function_invalid();

  // The RPC interface needs a NUL-terminated name.
  char *name_cstr = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      executable->host_allocator, name.size + 1, (void **)&name_cstr));
  memcpy(name_cstr, name.data, name.size);
  name_cstr[name.size] = '\0';

  rpc_function_handle_t function_handle = 0;
  int dsp_err = hexagon_dsp_executable_lookup_function(
      executable->rpc_session_handle, executable->rpc_executable_handle,
      name_cstr, &function_handle);
  iree_allocator_free(executable->host_allocator, name_cstr);
  if (dsp_err == AEE_ERESOURCENOTFOUND) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "no hexagon export named '%.*s'", (int)name.size,
                            name.data);
  }
  if (dsp_err != AEE_SUCCESS) {
    return IREE_HAL_HEXAGON_MAKE_STATUS_FROM_DSP_ERR(
        dsp_err, "could not look up function on DSP");
  }

  *out_function =
      iree_hal_executable_function_from_value((uint64_t)function_handle);
  return iree_ok_status();
}

static iree_status_t iree_hal_hexagon_executable_function_info(
    iree_hal_executable_t *base, iree_hal_executable_function_t function,
    iree_hal_executable_function_info_t *out_info) {
  iree_hal_hexagon_executable_t *executable =
      iree_hal_hexagon_executable_cast(base);
  memset(out_info, 0, sizeof(*out_info));
  iree_host_size_t index = executable->function_count;
  if (iree_hal_executable_function_is_index_in_range(
          function, executable->function_count)) {
    index = iree_hal_executable_function_index(function);
  } else {
    for (iree_host_size_t i = 0; i < executable->function_count; ++i) {
      if ((uint64_t)executable->function_handles[i] == function.value) {
        index = i;
        break;
      }
    }
  }
  if (index == executable->function_count) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "no hexagon export for function token %" PRIu64,
                            function.value);
  }
  // Only the name is known on the host. The export table on the DSP has no
  // constant or binding counts, so those are reported as 0.
  out_info->name = executable->function_names[index];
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
