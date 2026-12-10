// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "hexagon/CodeGen/Passes.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONSHAREHMXTILESTORAGEPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {
namespace Hmx = IREE::Hexagon;

// A compact logical tile in one owned allocation. The physical storage always
// holds the complete 2 KiB tile, including any padding.
memref::AllocOp getLogicalTile(Value value) {
  auto alloc = value.getDefiningOp<memref::AllocOp>();
  if (!alloc)
    return {};
  MemRefType type = alloc.getType();
  ArrayRef<int64_t> shape = type.getShape();
  if (!type.getElementType().isF16() || !type.getLayout().isIdentity() ||
      (shape.size() != 2 && !(shape.size() == 3 && shape.front() == 1)))
    return {};
  if (!llvm::all_of(shape.take_back(2), [](int64_t size) {
        return size > 0 && size <= Hmx::kHmxLogicalTileSize;
      }))
    return {};
  return alloc;
}

bool isBeforeInBlock(Operation *first, Operation *second) {
  return first->getBlock() == second->getBlock() &&
         first->isBeforeInBlock(second);
}

// HMX op verification checks the packed suffix and matching batch. Requiring
// exactly one tile and an identity layout also rules out holes and offsets.
bool isCompatible(memref::AllocOp logical, memref::AllocOp packed) {
  if (!logical || !packed || !packed.getType().hasStaticShape() ||
      !packed.getType().getLayout().isIdentity())
    return false;
  return logical->getBlock() == packed->getBlock() &&
         logical.getType().getMemorySpace() ==
             packed.getType().getMemorySpace() &&
         packed.getType().getNumElements() ==
             Hmx::kHmxLogicalTileSize * Hmx::kHmxLogicalTileSize;
}

void shareTile(IRRewriter &rewriter, memref::AllocOp logical,
               memref::AllocOp packed) {
  // Both are static allocations in this block. Move the packed storage into
  // scope for the original staging copy; its size already includes padding.
  if (logical->isBeforeInBlock(packed))
    packed->moveBefore(logical);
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
  packed.setAlignment(std::max<uint64_t>({Hmx::kHmxAlignment,
                                          logical.getAlignment().value_or(0),
                                          packed.getAlignment().value_or(0)}));
  rewriter.replaceOp(logical, rows.getResult());
}

template <typename InPlaceOp>
void replaceWithInPlaceOp(IRRewriter &rewriter, Operation *op,
                          memref::AllocOp logical, memref::AllocOp packed) {
  ArrayRef<int64_t> shape = logical.getType().getShape().take_back(2);
  shareTile(rewriter, logical, packed);
  rewriter.setInsertionPoint(op);
  InPlaceOp::create(rewriter, op->getLoc(), packed, shape[0], shape[1]);
  rewriter.eraseOp(op);
}

// A synchronous staging copy initializes the tile once before the pack.
// Requiring the actual copy and pack as its only users excludes escaped
// aliases, repeated packs, subviews, explicit frees and asynchronous DMA.
void trySharePack(IRRewriter &rewriter, Hmx::HmxPackOp pack) {
  if (pack.getDim() != 0)
    return;
  auto logical = getLogicalTile(pack.getSource());
  auto packed = pack.getDest().getDefiningOp<memref::AllocOp>();
  if (!isCompatible(logical, packed) ||
      !llvm::hasNItems(logical.getResult().getUses(), 2))
    return;
  for (Operation *user : logical.getResult().getUsers()) {
    if (user == pack)
      continue;
    auto copy = dyn_cast<memref::CopyOp>(user);
    if (!copy || copy.getTarget() != logical || !isBeforeInBlock(copy, pack))
      return;
  }
  for (Operation *user : packed.getResult().getUsers()) {
    if (user == pack)
      continue;
    if (!isa<Hmx::HmxMatmulOp>(user) || !isBeforeInBlock(pack, user))
      return;
  }
  replaceWithInPlaceOp<Hmx::HmxPackInPlaceOp>(rewriter, pack, logical, packed);
}

// The matmul writes a whole tile. Only forward that write if the prior value
// of the destination is dead and the readout has no other observer.
void tryShareUnpack(IRRewriter &rewriter, Hmx::HmxUnpackOp unpack) {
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
  if (!isCompatible(logical, packed) ||
      !llvm::hasNItems(packed.getResult().getUses(), 2))
    return;
  for (Operation *user : packed.getResult().getUsers()) {
    if (user == reader)
      continue;
    auto matmul = dyn_cast<Hmx::HmxMatmulOp>(user);
    if (!matmul || matmul.getAcc() != packed ||
        !isBeforeInBlock(logical, matmul) || !isBeforeInBlock(matmul, unpack))
      return;
  }
  if (slice && !isBeforeInBlock(logical, slice))
    return;
  for (Operation *user : logical.getResult().getUsers()) {
    if (user == unpack)
      continue;
    auto copy = dyn_cast<memref::CopyOp>(user);
    if (!copy || copy.getSource() != logical || !isBeforeInBlock(unpack, copy))
      return;
  }
  replaceWithInPlaceOp<Hmx::HmxUnpackInPlaceOp>(rewriter, unpack, logical,
                                                packed);
  if (slice)
    rewriter.eraseOp(slice);
}

class HexagonShareHmxTileStoragePass final
    : public impl::HexagonShareHmxTileStoragePassBase<
          HexagonShareHmxTileStoragePass> {
  void runOnOperation() override {
    auto &body = getOperation().getFunctionBody();
    if (!body.hasOneBlock())
      return;
    // The straight-line case has no backedge over the destructive transform.
    // Leave loop-carried storage and pipelined transfers to their own planner.
    IRRewriter rewriter(&getContext());
    for (Operation &op : llvm::make_early_inc_range(body.front())) {
      if (auto pack = dyn_cast<Hmx::HmxPackOp>(op))
        trySharePack(rewriter, pack);
      else if (auto unpack = dyn_cast<Hmx::HmxUnpackOp>(op))
        tryShareUnpack(rewriter, unpack);
    }
  }
};
} // namespace
} // namespace mlir::iree_compiler::hexagon::codegen
