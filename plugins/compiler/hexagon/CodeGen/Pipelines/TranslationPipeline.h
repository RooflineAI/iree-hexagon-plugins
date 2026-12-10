// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// This header declares the translation-stage Hexagon pipeline builder and
// feature policy accessors owned by TranslationPipeline.cpp.

#ifndef IREE_HEXAGON_CODEGEN_TRANSLATIONPIPELINE_H_
#define IREE_HEXAGON_CODEGEN_TRANSLATIONPIPELINE_H_

#include "hexagon/CodeGen/Passes.h"
#include "hexagon/CodeGen/TargetConfig.h"

namespace mlir::iree_compiler::hexagon::codegen {

void buildHexagonTranslationPassPipeline(
    mlir::OpPassManager &passManager,
    const HexagonPipelineOptions &pipelineOptions = HexagonPipelineOptions{});

bool isHexagonDeferredHmxUnpackEnabled();
int64_t getHexagonVTCMTileBudgetBytes();
HmxTileStorage getHmxTileStorage();
int64_t getHexagonHmxVTCMTileBudgetBytes();
int64_t getHexagonVTCMCapacityBytes();
bool isHexagonDoubleBufferingEnabled();
bool isHexagonDoubleBufferingOfOuterTileLoopsEnabled();

} // namespace mlir::iree_compiler::hexagon::codegen

#endif // IREE_HEXAGON_CODEGEN_TRANSLATIONPIPELINE_H_
