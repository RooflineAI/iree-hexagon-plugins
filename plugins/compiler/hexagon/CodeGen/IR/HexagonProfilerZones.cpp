// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Checks at build time that the ProfilerZone enum in HexagonEnums.td matches
// HEXAGON_PROFILER_ZONES in the runtime's profiler.h. The compiler passes the
// zone value to the DSP runtime unchanged, so the two lists must use the same
// values.

#include "hexagon/CodeGen/IR/HexagonAttrs.h"

#include "hexagon/arm_dsp/profiler.h"

namespace mlir::iree_compiler::IREE::Hexagon {
namespace {

constexpr int value(ProfilerZone zone) { return static_cast<int>(zone); }

// Fails when a zone is added or removed on one side only.
static_assert(getMaxEnumValForProfilerZone() + 1 == ZONES_COUNT,
              "ProfilerZone and HEXAGON_PROFILER_ZONES differ in size");

// Fails when a zone has a different value on the two sides.
static_assert(value(ProfilerZone::DspExecution) == DSP_EXECUTION);
static_assert(value(ProfilerZone::Schedule) == SCHEDULE);
static_assert(value(ProfilerZone::Kernel) == KERNEL);
static_assert(value(ProfilerZone::Barrier) == BARRIER);
static_assert(value(ProfilerZone::Copy) == COPY);
static_assert(value(ProfilerZone::Fill) == FILL);
static_assert(value(ProfilerZone::MemoryManagement) == MEMORY_MANAGEMENT);
static_assert(value(ProfilerZone::Marker) == MARKER);
static_assert(value(ProfilerZone::TransferWait) == TRANSFER_WAIT);
static_assert(value(ProfilerZone::Unknown) == UNKNOWN);

} // namespace
} // namespace mlir::iree_compiler::IREE::Hexagon
