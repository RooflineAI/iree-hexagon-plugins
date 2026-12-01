// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_IR_HEXAGONOPS_H
#define IREE_HEXAGON_CODEGEN_IR_HEXAGONOPS_H

#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "hexagon/CodeGen/IR/HexagonDialect.h"
#include "hexagon/CodeGen/IR/HexagonTypes.h"

#include "mlir/Bytecode/BytecodeImplementation.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"

namespace mlir::iree_compiler::IREE::Hexagon {

class IREEHexagonDialect;

} // namespace mlir::iree_compiler::IREE::Hexagon

#define GET_OP_CLASSES
#include "hexagon/CodeGen/IR/HexagonOps.h.inc"

namespace mlir {
class RewritePatternSet;
} // namespace mlir

namespace mlir::iree_compiler::IREE::Hexagon {

/// Adds the fold `tensor.extract_slice(iree_hexagon.vtcm_empty)` ->
/// `iree_hexagon.vtcm_empty` of the slice's type: a slice of an empty VTCM
/// value is an empty VTCM value. Tiling an HMX matmul to one output tile then
/// leaves a one-tile (2 KB) read-out temporary instead of a slice of the
/// whole read-out grid.
void populateFoldVTCMEmptySlicePatterns(RewritePatternSet &patterns);

} // namespace mlir::iree_compiler::IREE::Hexagon

#endif // IREE_HEXAGON_CODEGEN_IR_HEXAGONOPS_H
