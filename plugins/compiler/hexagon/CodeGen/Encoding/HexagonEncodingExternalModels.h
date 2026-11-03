// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_ENCODING_HEXAGONENCODINGEXTERNALMODELS_H_
#define IREE_HEXAGON_CODEGEN_ENCODING_HEXAGONENCODINGEXTERNALMODELS_H_

#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Dialect.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::iree_compiler::IREE::Hexagon {

// Attaches the layout interfaces of `#iree_hexagon.encoding_resolver`, which
// packs the weights of HMX matmuls ahead of time in early data tiling.
void registerEncodingExternalModels(DialectRegistry &registry);

// Where element (k, n) of a packed B lies in HMX's tile grid,
// [N/32, K/32, 16, 32, 2], as the resolver lays it out.
SmallVector<AffineExpr> getHmxWeightGridExprs(AffineExpr k, AffineExpr n);

} // namespace mlir::iree_compiler::IREE::Hexagon

#endif // IREE_HEXAGON_CODEGEN_ENCODING_HEXAGONENCODINGEXTERNALMODELS_H_
