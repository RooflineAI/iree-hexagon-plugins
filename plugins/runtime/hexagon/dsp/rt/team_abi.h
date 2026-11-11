// Copyright 2026 RooflineAI GmbH
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The worker team's numbers that compiled code is sized by. Header-only and
// not restricted to the DSP: the compilers' payloads take them from here.

#ifndef HEXAGON_DSP_RT_TEAM_ABI_H
#define HEXAGON_DSP_RT_TEAM_ABI_H

// Workers of a team at most, one per HVX context.
#define HEXAGON_RT_TEAM_WORKERS 6
// Transfers one DMA channel of a workgroup holds.
#define HEXAGON_RT_CHANNEL_TRANSFERS 8

#endif
