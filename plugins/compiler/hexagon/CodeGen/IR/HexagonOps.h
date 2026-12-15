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

namespace mlir::iree_compiler::IREE::Hexagon {

/// Whether the tensor `value` is in VTCM: a `vtcm_empty` or `stage_to_vtcm`
/// value, or a slice of one, also through the region arguments of the loops
/// that carry it (a loop's iter_args or shared outputs).
bool isVTCMTensor(Value value);

/// Whether dimension `dim` of the VTCM tensor `value` provably has element
/// stride 1 in the buffer it bufferizes to: every slice between `value` and
/// its `vtcm_empty` or `stage_to_vtcm` (through loop region arguments, as in
/// `isVTCMTensor`) takes that dimension at stride 1, and in that new,
/// row-major buffer every dimension after it has extent 1. The HMX unpack
/// kernel writes rows of contiguous elements, so a read-out may only be
/// forwarded into a destination whose innermost dimension has unit stride.
bool hasUnitElementStride(Value value, int64_t dim);

} // namespace mlir::iree_compiler::IREE::Hexagon

#endif // IREE_HEXAGON_CODEGEN_IR_HEXAGONOPS_H
