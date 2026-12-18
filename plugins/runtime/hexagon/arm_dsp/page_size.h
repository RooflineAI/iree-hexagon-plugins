// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_HEXAGON_ARM_DSP_PAGE_SIZE_H_
#define IREE_HAL_DRIVERS_HEXAGON_ARM_DSP_PAGE_SIZE_H_

/// The memory page size of both the ARM host and the DSP: 4 KB. rpcmem_alloc()
/// starts every allocation on a page boundary. Neither rpcmem nor QuRT provides
/// a preprocessor constant for it.
#define HEXAGON_RT_ARM_DSP_PAGE_SIZE (4096)

#endif // IREE_HAL_DRIVERS_HEXAGON_ARM_DSP_PAGE_SIZE_H_
