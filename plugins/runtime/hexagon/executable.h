// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_HEXAGON_EXECUTABLE_H_
#define IREE_HAL_DRIVERS_HEXAGON_EXECUTABLE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#include "hexagon/serialize/rpc_types.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_executable_t
//===----------------------------------------------------------------------===//

// Creates a {Qualcomm Hexagon} executable from a binary in memory. Each
// executable may contain multiple entry points and be composed of several
// modules presented to the HAL as a single instance. See
// iree_hal_executable_params_t for more information about the lifetime of the
// resources referenced within.
iree_status_t iree_hal_hexagon_executable_create(
    const iree_hal_executable_params_t *executable_params,
    iree_allocator_t host_allocator, rpc_session_handle_t rpc_session_handle,
    iree_hal_executable_t **out_executable);

// Return the RPC executable handle.
// If the passed executable is not a Hexagon executable, return 0.
rpc_executable_handle_t iree_hal_hexagon_executable_get_rpc_executable(
    iree_hal_executable_t *base_executable);

// Return the DSP function handle of |function|, a token of
// |base_executable|'s lookup_function_by_name. Must be called with a Hexagon
// executable.
iree_status_t iree_hal_hexagon_executable_function_handle(
    iree_hal_executable_t *base_executable,
    iree_hal_executable_function_t function, rpc_function_handle_t *out_handle);

// Returns the process-local nonzero id naming |base_executable| in profiles.
uint64_t
iree_hal_hexagon_executable_profile_id(iree_hal_executable_t *base_executable);

#endif // IREE_HAL_DRIVERS_HEXAGON_EXECUTABLE_H_
