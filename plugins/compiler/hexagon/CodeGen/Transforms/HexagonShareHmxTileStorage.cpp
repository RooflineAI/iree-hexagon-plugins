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
enum class MatmulUse { ReadAfterPack, WriteBeforeUnpack };
bool hasOnlyMatmulUses(Value root, Operation *transform, Operation *except,
                       MatmulUse expected) {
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
      bool readAfterPack = expected == MatmulUse::ReadAfterPack;
      bool outputUse = &use == &matmul.getAccMutable();
      if (readAfterPack ? outputUse : !outputUse)
        return false;
      Operation *anchor = user;
      while (anchor->getBlock() != transform->getBlock()) {
        anchor = anchor->getParentOp();
        if (!anchor || !isa<scf::ForOp>(anchor))
          return false;
      }
      if (!(readAfterPack ? isBeforeInBlock(transform, anchor)
                          : isBeforeInBlock(anchor, transform)))
        return false;
    }
  }
  return true;
}

bool isCompatible(memref::AllocOp logical, memref::AllocOp packed,
                  bool transpose, bool includeGeneralGrids) {
  if (!logical || !packed || logical->getBlock() != packed->getBlock() ||
      logical.getType().getMemorySpace() != packed.getType().getMemorySpace())
    return false;
  ArrayRef<int64_t> shape = logical.getType().getShape().take_back(2);
  int64_t rows = shape[transpose ? 1 : 0], cols = shape[transpose ? 0 : 1];
  if (!Hmx::isHmxInPlaceGrid(packed.getType(), rows, cols))
    return false;
  int64_t tile = Hmx::kHmxLogicalTileSize;
  if (includeGeneralGrids || (rows <= tile && cols <= tile))
    return true;
  // Full panels have fast paths without the general fragment permutation
  // or a compact-to-padded row copy. Other proven shapes are available in
  // capacity mode.
  return rows % tile == 0 && cols % tile == 0 &&
         (transpose ? rows == tile : cols <= 2 * tile);
}

void shareTile(IRRewriter &rewriter, memref::AllocOp logical,
               memref::AllocOp packed) {
  // Both are static allocations in this block. Move the packed storage into
  // scope for the original staging copy; its size already includes padding.
  if (logical->isBeforeInBlock(packed))
    rewriter.moveOpBefore(packed, logical);
  rewriter.setInsertionPoint(logical);
  auto group = [](MemRefType type) {
    return SmallVector<ReassociationIndices>{
        llvm::to_vector_of<int64_t>(llvm::seq<int64_t>(type.getRank()))};
  };
  auto loc = logical.getLoc();
  Value flat = memref::CollapseShapeOp::create(rewriter, loc, packed,
                                               group(packed.getType()));
  int64_t elements = logical.getType().getNumElements();
  if (elements != packed.getType().getNumElements()) {
    auto prefixType = MemRefType::get(
        {elements}, logical.getType().getElementType(),
        MemRefLayoutAttrInterface{}, logical.getType().getMemorySpace());
    flat = memref::SubViewOp::create(
        rewriter, loc, prefixType, flat, ArrayRef<int64_t>{0},
        ArrayRef<int64_t>{elements}, ArrayRef<int64_t>{1});
  }
  auto rows = memref::ExpandShapeOp::create(rewriter, loc, logical.getType(),
                                            flat, group(logical.getType()));
  rewriter.modifyOpInPlace(packed, [&] {
    packed.setAlignment(std::max<uint64_t>(
        {Hmx::kHmxAlignment, logical.getAlignment().value_or(0),
         packed.getAlignment().value_or(0)}));
  });
  rewriter.replaceOp(logical, rows.getResult());
}

// A synchronous staging copy initializes the tile once before the pack.
// Requiring the actual copy and pack as its only users excludes escaped
// aliases, repeated packs, subviews, explicit frees and asynchronous DMA.
void trySharePack(IRRewriter &rewriter, Hmx::HmxPackOp pack,
                  bool includeGeneralGrids) {
  bool transpose = pack.getDim() == 1;
  auto logical = getLogicalTile(pack.getSource());
  auto packed = pack.getDest().getDefiningOp<memref::AllocOp>();
  if (!isCompatible(logical, packed, transpose, includeGeneralGrids) ||
      !llvm::hasNItems(logical.getResult().getUses(), 2))
    return;
  for (Operation *user : logical.getResult().getUsers()) {
    if (user == pack)
      continue;
    auto copy = dyn_cast<memref::CopyOp>(user);
    if (!copy || copy.getTarget() != logical || !isBeforeInBlock(copy, pack))
      return;
  }
  if (!hasOnlyMatmulUses(packed, pack, pack, MatmulUse::ReadAfterPack))
    return;
  auto shape = logical.getType().getShape().take_back(2);
  shareTile(rewriter, logical, packed);
  rewriter.setInsertionPoint(pack);
  Hmx::HmxPackInPlaceOp::create(rewriter, pack.getLoc(), packed,
                                shape[transpose ? 1 : 0],
                                shape[transpose ? 0 : 1], transpose);
  rewriter.eraseOp(pack);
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
  if (!isCompatible(logical, packed, false, includeGeneralGrids) ||
      !hasOnlyMatmulUses(packed, unpack, reader, MatmulUse::WriteBeforeUnpack))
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
      if (auto pack = dyn_cast<Hmx::HmxPackOp>(op))
        trySharePack(rewriter, pack, includeGeneralGrids);
      else if (auto unpack = dyn_cast<Hmx::HmxUnpackOp>(op))
        tryShareUnpack(rewriter, unpack, includeGeneralGrids);
    }
  }
};
} // namespace
} // namespace mlir::iree_compiler::hexagon::codegen
