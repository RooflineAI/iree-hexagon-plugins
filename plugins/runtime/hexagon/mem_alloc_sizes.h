// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_HEXAGON_MEM_ALLOC_SIZES_H_
#define IREE_HAL_DRIVERS_HEXAGON_MEM_ALLOC_SIZES_H_

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>

// Width in bytes of an HVX vector register.
#define IREE_HAL_HEXAGON_MEM_ALLOC_ALIGN 128

// Return the minimum RPC extent including its HVX guard and the preferred
// physical extent. Neither changes the logical HAL buffer size.
static inline bool iree_hal_hexagon_mem_alloc_sizes(uint64_t size,
                                                   uint64_t max_class_size,
                                                   int *minimum,
                                                   int *preferred) {
  // rpcmem_alloc takes a signed int. Check before adding the guard as the
  // caller can pass a full-width device size.
  if (size > INT_MAX) return false;
  const uint64_t mask = IREE_HAL_HEXAGON_MEM_ALLOC_ALIGN - 1;
  uint64_t required = (size + IREE_HAL_HEXAGON_MEM_ALLOC_ALIGN + mask) & ~mask;
  if (required > INT_MAX) return false;
  *minimum = *preferred = (int)required;

  // Equal extents let later immutable FDs occupy evicted mapping windows.
  // Limit padding to 1/8 of a class and skip small buffers entirely.
  for (uint64_t extent = UINT64_C(256) << 20;
       extent <= max_class_size && extent <= INT_MAX; extent *= 2) {
    if (required <= extent) {
      uint64_t pad = extent >= (UINT64_C(512) << 20) ? extent / 4 : extent / 8;
      if (size >= extent - pad) *preferred = (int)extent;
      break;
    }
  }
  return true;
}

#endif // IREE_HAL_DRIVERS_HEXAGON_MEM_ALLOC_SIZES_H_
