// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_ENCODING_HEXAGONENCODINGEXTERNALMODELS_H_
#define IREE_HEXAGON_CODEGEN_ENCODING_HEXAGONENCODINGEXTERNALMODELS_H_

#include "mlir/IR/Dialect.h"

namespace mlir::iree_compiler::IREE::Hexagon {

// Attaches the layout interfaces of `#iree_hexagon.encoding_resolver`, which
// packs the weights of HMX matmuls ahead of time in early data tiling.
void registerEncodingExternalModels(DialectRegistry &registry);

} // namespace mlir::iree_compiler::IREE::Hexagon

#endif // IREE_HEXAGON_CODEGEN_ENCODING_HEXAGONENCODINGEXTERNALMODELS_H_
