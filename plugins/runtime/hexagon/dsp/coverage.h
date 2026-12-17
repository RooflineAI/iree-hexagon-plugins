// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_HEXAGON_DSP_COVERAGE_H_
#define IREE_HAL_HEXAGON_DSP_COVERAGE_H_

#if defined(IREE_HAL_HEXAGON_DSP_COVERAGE)
// Coverage builds (--//plugins/runtime/hexagon:coverage): appends the DSP
// coverage counters to dsp.profraw on the device and resets them.
void hexagon_dsp_coverage_write(void);
#else
static inline void hexagon_dsp_coverage_write(void) {}
#endif

#endif // IREE_HAL_HEXAGON_DSP_COVERAGE_H_
