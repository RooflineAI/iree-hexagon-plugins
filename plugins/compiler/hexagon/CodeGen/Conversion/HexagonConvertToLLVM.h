// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// This header declares the Hexagon-specific conversion-to-LLVM pass factories.

#ifndef IREE_HEXAGON_CONVERSION_HEXAGONCONVERTTOLLVM_H_
#define IREE_HEXAGON_CONVERSION_HEXAGONCONVERTTOLLVM_H_

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::hexagon::codegen {

// Final conversion in one transaction, including HexagonMem, DMA, HexKL, HAL
// ABI, and standard-to-LLVM patterns.
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createHexagonConvertToLLVMPass(bool reassociateFpReductions);

// The pass's patterns for a body's standard dialects (affine, SCF, control
// flow, math, memref, func, arith, index, vector and ub), for one conversion
// with the target patterns below. The pass adds the HAL dispatch ABI between
// the two; a body of plain memref arguments, as a payload's, needs none.
void populateHexagonStandardToLLVMConversionPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    bool reassociateFpReductions);
// Its patterns for Hexagon's own ops: HMX, HexagonMem (VTCM) and DMA.
void populateHexagonTargetToLLVMConversionPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns);

} // namespace mlir::iree_compiler::hexagon::codegen

#endif // IREE_HEXAGON_CONVERSION_HEXAGONCONVERTTOLLVM_H_
