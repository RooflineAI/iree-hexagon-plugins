// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_PLANNING_VTCMTRANSFER_H_
#define IREE_HEXAGON_CODEGEN_PLANNING_VTCMTRANSFER_H_

#include "mlir/IR/BuiltinTypes.h"
#include <optional>

namespace mlir::iree_compiler::hexagon::codegen::planning {

/// A copy between DDR and VTCM as one memref.dma_start, in the form
/// hexagon-mlir's DMAToLLVM lowers (see createDMAStartOp in
/// DMATransferUtil.cpp): either one contiguous transfer, or rows of `width`
/// elements that are `stride` elements apart in DDR and dense in VTCM. The
/// number of rows of a ragged tile is only known at runtime; `maxElements`
/// bounds the number of elements by the size of the VTCM buffer.
struct DMAShape {
  int64_t maxElements = 0;
  std::optional<int64_t> stride;
  int64_t width = 0;
};

/// Returns how the copy between `ddrType` and `vtcmType`, a view of
/// `bufferType`, is issued as a single asynchronous DMA, or nullopt if it
/// can't be one. A memref of rank > 2 is taken as rows of its dense trailing
/// dimensions (e.g. a block of whole tiles of a packed HMX grid). Only the
/// number of rows may be dynamic, for rank 1 or 2: it is then bounded by the
/// size of the buffer.
std::optional<DMAShape> getDMAShape(MemRefType ddrType, MemRefType vtcmType,
                                    MemRefType bufferType);

} // namespace mlir::iree_compiler::hexagon::codegen::planning

#endif // IREE_HEXAGON_CODEGEN_PLANNING_VTCMTRANSFER_H_
