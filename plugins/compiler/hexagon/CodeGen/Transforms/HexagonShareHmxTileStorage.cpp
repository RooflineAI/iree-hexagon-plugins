// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "hexagon/CodeGen/Passes.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONSHAREHMXTILESTORAGEPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {
namespace Hmx = IREE::Hexagon;

// A compact, static logical matrix in one owned allocation.
memref::AllocOp getLogicalTile(Value value) {
  auto alloc = value.getDefiningOp<memref::AllocOp>();
  if (!alloc)
    return {};
  MemRefType type = alloc.getType();
  ArrayRef<int64_t> shape = type.getShape();
  if (!type.getElementType().isF16() || !type.getLayout().isIdentity() ||
      (shape.size() != 2 && !(shape.size() == 3 && shape.front() == 1)))
    return {};
  if (!llvm::all_of(shape.take_back(2), [](int64_t size) { return size > 0; }))
    return {};
  return alloc;
}

bool isBeforeInBlock(Operation *first, Operation *second) {
  return first->getBlock() == second->getBlock() &&
         first->isBeforeInBlock(second);
}

// Allow only transparent subviews and synchronous matmuls. A loop nested under
// another operation may capture or run the buffer asynchronously; admit only
// sequential scf.for nests on the appropriate side of the layout change.
bool hasOnlyMatmulUses(Value root, Operation *transform, Operation *except) {
  SmallVector<Value> todo{root};
  while (!todo.empty()) {
    Value value = todo.pop_back_val();
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (user == except)
        continue;
      if (auto view = dyn_cast<memref::SubViewOp>(user)) {
        todo.push_back(view.getResult());
        continue;
      }
      auto matmul = dyn_cast<Hmx::HmxMatmulOp>(user);
      if (!matmul)
        return false;
      bool outputUse = &use == &matmul.getAccMutable();
      if (!outputUse)
        return false;
      Operation *anchor = user;
      while (anchor->getBlock() != transform->getBlock()) {
        anchor = anchor->getParentOp();
        if (!anchor || !isa<scf::ForOp>(anchor))
          return false;
      }
      if (!isBeforeInBlock(anchor, transform))
        return false;
    }
  }
  return true;
}

bool isCompatible(memref::AllocOp logical, memref::AllocOp packed,
                  bool includeGeneralGrids) {
  if (!logical || !packed || logical->getBlock() != packed->getBlock() ||
      logical.getType().getMemorySpace() != packed.getType().getMemorySpace())
    return false;
  ArrayRef<int64_t> shape = logical.getType().getShape().take_back(2);
  int64_t rows = shape[0], cols = shape[1];
  if (!Hmx::isHmxInPlaceGrid(packed.getType(), rows, cols))
    return false;
  return Hmx::supportsHmxInPlaceShape(rows, cols, /*transposed=*/false,
                                      includeGeneralGrids);
}

void shareTile(IRRewriter &rewriter, memref::AllocOp logical,
               memref::AllocOp packed) {
  // Both are static allocations in this block. Move the packed storage into
  // scope for the compact output view; its size already includes padding.
  if (logical->isBeforeInBlock(packed))
    rewriter.moveOpBefore(packed, logical);
  rewriter.setInsertionPoint(logical);
  auto rows = Hmx::createHmxCompactView(rewriter, logical.getLoc(), packed,
                                        logical.getType());
  rewriter.modifyOpInPlace(packed, [&] {
    packed.setAlignment(std::max<uint64_t>(
        {Hmx::kHmxAlignment, logical.getAlignment().value_or(0),
         packed.getAlignment().value_or(0)}));
  });
  rewriter.replaceOp(logical, rows);
}

// The readout may span multiple matmuls writing subviews. Reuse its grid only
// when the destination is dead on entry and no observer needs the old layout.
void tryShareUnpack(IRRewriter &rewriter, Hmx::HmxUnpackOp unpack,
                    bool includeGeneralGrids) {
  if (unpack.getMode() == Hmx::HmxReadoutMode::Accumulate)
    return;
  auto logical = getLogicalTile(unpack.getDest());
  Value source = unpack.getSource();
  Operation *reader = unpack;
  auto slice = source.getDefiningOp<memref::SubViewOp>();
  if (slice) {
    if (!slice->hasOneUse() || !slice.hasZeroOffset() || !slice.hasUnitStride())
      return;
    source = slice.getSource();
    reader = slice;
  }
  auto packed = source.getDefiningOp<memref::AllocOp>();
  if (!isCompatible(logical, packed, includeGeneralGrids) ||
      !hasOnlyMatmulUses(packed, unpack, reader))
    return;
  // A rank-reducing slice is legal only when it represents the entire grid.
  if (slice &&
      (!slice.getType().hasStaticShape() ||
       slice.getType().getNumElements() != packed.getType().getNumElements()))
    return;
  for (Operation *user : logical.getResult().getUsers()) {
    if (user == unpack)
      continue;
    auto copy = dyn_cast<memref::CopyOp>(user);
    if (!copy || copy.getSource() != logical || !isBeforeInBlock(unpack, copy))
      return;
  }
  auto shape = logical.getType().getShape().take_back(2);
  shareTile(rewriter, logical, packed);
  rewriter.setInsertionPoint(unpack);
  Hmx::HmxUnpackInPlaceOp::create(rewriter, unpack.getLoc(), packed, shape[0],
                                  shape[1]);
  rewriter.eraseOp(unpack);
  if (slice)
    rewriter.eraseOp(slice);
}

class HexagonShareHmxTileStoragePass final
    : public impl::HexagonShareHmxTileStoragePassBase<
          HexagonShareHmxTileStoragePass> {
public:
  using Base::Base;

private:
  void runOnOperation() override {
    auto &body = getOperation().getFunctionBody();
    if (!body.hasOneBlock())
      return;
    // Keep the layout change outside loops. Synchronous matmuls nested in
    // loops may consume or produce the packed layout between changes.
    IRRewriter rewriter(&getContext());
    for (Operation &op : llvm::make_early_inc_range(body.front())) {
      if (auto unpack = dyn_cast<Hmx::HmxUnpackOp>(op))
        tryShareUnpack(rewriter, unpack, includeGeneralGrids);
    }
  }
};
} // namespace
} // namespace mlir::iree_compiler::hexagon::codegen
