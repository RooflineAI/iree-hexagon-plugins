// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_HAL_HEXAGONOPTIONS_H_
#define IREE_HEXAGON_HAL_HEXAGONOPTIONS_H_

#include "iree/compiler/Utils/OptionUtils.h"

#include <cstdint>
#include <string>

namespace mlir::iree_compiler::hexagon::target {

// These options describe the available fields that are reused in the Hexagon
// TargetDevice and TargetBackend. They are available as CLI arguments obviously
struct HexagonOptions {
  std::string version = "79";
  std::string features = "";
  std::string linker = "";
  // The most constant bytes a merged dispatch binds, in MiB: the runtime
  // pages a large model's weights through its residency budget, 3.5 GiB by
  // default, and holds all of a dispatch's at once. Llama 3.2 3B's decode,
  // in 256 MiB allocations, was fastest at 512 (1 GiB pages more).
  int64_t megakernelConstantMiB = 512;
  int64_t megakernelResidentMinKiB = 64;

  void bindOptions(mlir::iree_compiler::OptionsBinder &binder);
};

} // namespace mlir::iree_compiler::hexagon::target

#endif // IREE_HEXAGON_HAL_HEXAGONOPTIONS_H_
