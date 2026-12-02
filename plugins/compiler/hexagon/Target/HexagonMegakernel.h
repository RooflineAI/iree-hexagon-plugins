// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_HAL_HEXAGONMEGAKERNEL_H_
#define IREE_HEXAGON_HAL_HEXAGONMEGAKERNEL_H_

#include <string>

#include "iree/compiler/Dialect/HAL/Target/Megakernel.h"

namespace mlir::iree_compiler::hexagon::target {

// TargetBackend::refuseMergedCall: why a dispatch of |exportOp| can't run in
// a merged dispatch, empty if it can.
std::string refuseMergedCall(IREE::HAL::ExecutableExportOp exportOp);

// TargetBackend::refuseMergedLevels: why one merged dispatch can't hold the
// calls of |levels|, empty if it can.
std::string refuseMergedLevels(
    ArrayRef<SmallVector<IREE::HAL::ExecutableExportOp>> levels);
// The VTCM a merged dispatch of |levels| leaves free while it holds as many
// workers as each of its calls would alone; a call |inPlace| flags takes no
// shared VTCM of its own, and only the levels |live| flags keep theirs clear
// of the resident values.
std::optional<int64_t> mergedResidentBytes(
    ArrayRef<SmallVector<IREE::HAL::ExecutableExportOp>> levels,
    ArrayRef<SmallVector<bool>> inPlace, ArrayRef<bool> live,
    SmallVectorImpl<int64_t> *outLevelCaps = nullptr);
// TargetBackend::mergedStagedBinding: dispatch_resources' staged_binding.
std::optional<IREE::HAL::MegakernelStaging>
mergedStagedBinding(IREE::HAL::ExecutableExportOp exportOp);

// TargetBackend::emitMergedDispatch: the merged dispatch's function and its
// resources.
LogicalResult emitMergedDispatch(IREE::HAL::ExecutableExportOp mergedOp,
                                 OpBuilder &moduleBuilder,
                                 ArrayRef<IREE::HAL::MegakernelCall> calls);

} // namespace mlir::iree_compiler::hexagon::target

#endif // IREE_HEXAGON_HAL_HEXAGONMEGAKERNEL_H_
