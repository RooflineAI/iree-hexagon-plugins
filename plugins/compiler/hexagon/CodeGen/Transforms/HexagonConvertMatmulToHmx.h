// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The analysis of a contraction HMX computes, shared by the pass and by
// schedules that convert a matmul to HMX themselves.

#ifndef IREE_HEXAGON_CODEGEN_TRANSFORMS_HEXAGONCONVERTMATMULTOHMX_H_
#define IREE_HEXAGON_CODEGEN_TRANSFORMS_HEXAGONCONVERTMATMULTOHMX_H_

#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"

namespace mlir::iree_compiler::hexagon::codegen {

// Matches the element types and contraction structure that the HMX path can
// handle, independent of how many batch dimensions are present: two f16 inputs,
// an f16 or f32 output, and exactly one M, N, and K iterator.
FailureOr<linalg::ContractionDimensions>
matchHmxContractionShape(linalg::LinalgOp linalgOp);

// Return the operand tensor dimension that carries iterator `iterDim`, or -1 if
// the iterator does not appear (as a plain dim) in the operand's indexing map.
int64_t operandDimForIterator(linalg::LinalgOp linalgOp, OpOperand *operand,
                              unsigned iterDim);

} // namespace mlir::iree_compiler::hexagon::codegen

#endif // IREE_HEXAGON_CODEGEN_TRANSFORMS_HEXAGONCONVERTMATMULTOHMX_H_
