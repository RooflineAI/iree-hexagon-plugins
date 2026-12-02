// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "hexagon/CodeGen/Passes.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONFOLDHMXREADOUTINTOCOPYPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

/// After tiling to one output tile, a consumer that only copies the read-out
/// tile of an unpack that does not read its destination (overwrite, narrow)
/// into a VTCM destination, possibly moving unit dimensions (attention's
/// [batch, M, N] -> [M, batch, N] output), is a write of the tile's rows and
/// columns at a stride. The unpack does that itself: it writes a
/// rank-reducing slice of the consumer's destination, and the consumer goes.
/// Only if the destination's columns provably have unit stride: the kernel
/// writes contiguous rows.
/// Without this, the copy is left to bufferization as a scalar copy loop.
struct ReadoutIntoCopyConsumer final : OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp generic,
                                PatternRewriter &rewriter) const override {
    if (generic.getNumDpsInputs() != 1 || generic.getNumDpsInits() != 1 ||
        generic.getNumParallelLoops() != generic.getNumLoops()) {
      return failure();
    }
    Block *body = generic.getBody();
    auto yield = cast<linalg::YieldOp>(body->getTerminator());
    if (body->getOperations().size() != 1 ||
        yield.getValues().front() != body->getArgument(0)) {
      return failure();
    }
    OpOperand *input = generic.getDpsInputOperand(0);
    OpOperand *init = generic.getDpsInitOperand(0);
    auto unpack =
        input->get().getDefiningOp<IREE::Hexagon::TensorHmxUnpackOp>();
    if (!unpack || !unpack->hasOneUse() ||
        unpack.getMode() == IREE::Hexagon::HmxReadoutMode::Accumulate ||
        !IREE::Hexagon::isVTCMTensor(init->get())) {
      return failure();
    }
    // One read-out tile.
    auto sourceType = cast<RankedTensorType>(unpack.getSource().getType());
    int64_t tileRank = IREE::Hexagon::kHmxTileRank;
    if (llvm::any_of(sourceType.getShape().drop_back(tileRank),
                     [](int64_t size) { return size != 1; })) {
      return failure();
    }
    // The tile's rows and columns keep their order in the destination; every
    // other destination dimension is a unit dimension.
    AffineMap inputMap = generic.getMatchingIndexingMap(input);
    AffineMap initMap = generic.getMatchingIndexingMap(init);
    if (!inputMap.isPermutation() || !initMap.isPermutation()) {
      return failure();
    }
    int64_t rank = inputMap.getNumResults();
    MLIRContext *context = rewriter.getContext();
    std::optional<unsigned> rowDim = initMap.getResultPosition(
        getAffineDimExpr(inputMap.getDimPosition(rank - 2), context));
    std::optional<unsigned> colDim = initMap.getResultPosition(
        getAffineDimExpr(inputMap.getDimPosition(rank - 1), context));
    auto initType = cast<RankedTensorType>(init->get().getType());
    if (!rowDim || !colDim || *rowDim >= *colDim) {
      return failure();
    }
    // The unpack kernel writes rows of contiguous elements, so the tile's
    // columns must have unit stride in the destination.
    if (!IREE::Hexagon::hasUnitElementStride(init->get(), *colDim)) {
      return failure();
    }
    for (int64_t dim = 0; dim < initType.getRank(); ++dim) {
      if (dim != *rowDim && dim != *colDim && initType.getDimSize(dim) != 1) {
        return failure();
      }
    }

    Location loc = generic.getLoc();
    SmallVector<OpFoldResult> offsets(initType.getRank(),
                                      rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes =
        tensor::getMixedSizes(rewriter, loc, init->get());
    SmallVector<OpFoldResult> strides(initType.getRank(),
                                      rewriter.getIndexAttr(1));
    auto destType = RankedTensorType::get(
        {initType.getDimSize(*rowDim), initType.getDimSize(*colDim)},
        initType.getElementType());
    Value dest = tensor::ExtractSliceOp::create(
        rewriter, loc, destType, init->get(), offsets, sizes, strides);
    Value tile = unpack.getSource();
    if (sourceType.getRank() != tileRank) {
      auto tileType =
          RankedTensorType::get(sourceType.getShape().take_back(tileRank),
                                sourceType.getElementType());
      SmallVector<OpFoldResult> tileOffsets(sourceType.getRank(),
                                            rewriter.getIndexAttr(0));
      SmallVector<OpFoldResult> tileSizes = llvm::map_to_vector(
          sourceType.getShape(), [&](int64_t size) -> OpFoldResult {
            return rewriter.getIndexAttr(size);
          });
      SmallVector<OpFoldResult> tileStrides(sourceType.getRank(),
                                            rewriter.getIndexAttr(1));
      tile = tensor::ExtractSliceOp::create(
          rewriter, loc, tileType, tile, tileOffsets, tileSizes, tileStrides);
    }
    auto readout = IREE::Hexagon::TensorHmxUnpackOp::create(
        rewriter, loc, TypeRange{destType}, tile, dest, unpack.getMode());
    rewriter.replaceOpWithNewOp<tensor::InsertSliceOp>(
        generic, readout.getResult(), init->get(), offsets, sizes, strides);
    rewriter.eraseOp(unpack);
    return success();
  }
};

struct HexagonFoldHmxReadoutIntoCopyPass final
    : impl::HexagonFoldHmxReadoutIntoCopyPassBase<
          HexagonFoldHmxReadoutIntoCopyPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ReadoutIntoCopyConsumer>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::hexagon::codegen
