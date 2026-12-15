// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/Passes.h"

#include "hexagon/CodeGen/IR/HexagonDialect.h"
#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "hexagon/CodeGen/Pipelines/TranslationPipeline.h"
#include "hexagon/Common/Common.h"
#include "hexagon/dsp/rt/vtcm_allocation.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

#define DEBUG_TYPE "iree-hexagon-lower-vtcm-staging"

namespace mlir::iree_compiler::hexagon::codegen {
namespace {

namespace IREEHexagon = mlir::iree_compiler::IREE::Hexagon;

#define GEN_PASS_DEF_HEXAGONLOWERVTCMSTAGINGPASS
#include "hexagon/CodeGen/Passes.h.inc"

struct LowerStageToVTCMPattern
    : public OpRewritePattern<IREEHexagon::StageToVTCMOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(IREEHexagon::StageToVTCMOp copyOp,
                                PatternRewriter &rewriter) const override {
    auto tensorType = cast<RankedTensorType>(copyOp.getResult().getType());
    // alloc_tensor with a copy source does NOT take explicit dynamic-size
    // operands: the verifier rejects them, and the shape is inferred from the
    // copy source instead.  This is safe even when tensorType is dynamic.
    auto allocOp = bufferization::AllocTensorOp::create(
        rewriter, copyOp.getLoc(), tensorType,
        /*dynamicSizes=*/ValueRange{}, copyOp.getSource());
    allocOp.setMemorySpaceAttr(
        rewriter.getI64IntegerAttr(::mlir::hexagon::VTCM_ADDRESS_SPACE));
    rewriter.replaceOp(copyOp, allocOp.getResult());
    return success();
  }
};

struct LowerVTCMEmptyPattern
    : public OpRewritePattern<IREEHexagon::VTCMEmptyOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(IREEHexagon::VTCMEmptyOp allocOp,
                                PatternRewriter &rewriter) const override {
    auto tensorType = cast<RankedTensorType>(allocOp.getResult().getType());
    // Pass the dynamic sizes carried by the op through to alloc_tensor.
    // The resulting dynamic alloc_tensor is later staticized by
    // HexagonPadDynamicVTCMAllocPass (ValueBoundsConstraintSet upper bound)
    // and hoisted outside loops by HoistStaticallyBoundAllocationsPass.
    auto loweredAllocOp = bufferization::AllocTensorOp::create(
        rewriter, allocOp.getLoc(), tensorType, allocOp.getDynamicSizes());
    loweredAllocOp.setMemorySpaceAttr(
        rewriter.getI64IntegerAttr(::mlir::hexagon::VTCM_ADDRESS_SPACE));
    rewriter.replaceOp(allocOp, loweredAllocOp.getResult());
    return success();
  }
};

// A deferred readout carries one grid through sequential loops. Each innermost
// iteration writes a matmul tile into the grid. Check the SSA edges as well as
// the producer names: an escaping view or a second result could keep the old
// packed layout alive after the loop.
static bool isPrivateReadoutLoop(scf::ForOp loop) {
  while (loop.getNumResults() == 1) {
    auto iterArg = loop.getRegionIterArgs().front();
    auto yielded =
        cast<scf::YieldOp>(loop.getBody()->getTerminator()).getOperand(0);
    if (!yielded.hasOneUse())
      return false;
    if (auto inner = yielded.getDefiningOp<scf::ForOp>()) {
      if (!iterArg.hasOneUse() || inner.getNumRegionIterArgs() != 1 ||
          inner.getInitArgs().front() != iterArg)
        return false;
      loop = inner;
      continue;
    }
    auto insert = yielded.getDefiningOp<tensor::InsertSliceOp>();
    if (!insert || insert.getDest() != iterArg ||
        !llvm::hasNItems(iterArg.getUses(), 2))
      return false;
    auto matmul =
        insert.getSource().getDefiningOp<IREEHexagon::TensorHmxMatmulOp>();
    if (!matmul || !matmul->hasOneUse())
      return false;
    auto tile = matmul.getAcc().getDefiningOp<tensor::ExtractSliceOp>();
    return tile && tile->hasOneUse() && tile.getSource() == iterArg;
  }
  return false;
}

// Find the entire private grid. Tiling a single-tile unpack can leave a
// rank-reducing extract_slice of exactly the full allocation.
static Value getPrivateReadoutGrid(Value source, OpOperand *&sharedInit) {
  if (!source.hasOneUse())
    return {};
  if (auto slice = source.getDefiningOp<tensor::ExtractSliceOp>()) {
    auto type = slice.getSourceType();
    if (!type.hasStaticShape() || !slice.getType().hasStaticShape() ||
        !slice.hasZeroOffset() || !slice.hasUnitStride() ||
        slice.getType().getNumElements() != type.getNumElements())
      return {};
    source = slice.getSource();
    if (!source.hasOneUse())
      return {};
  }
  OpOperand *init = nullptr;
  if (auto matmul = source.getDefiningOp<IREEHexagon::TensorHmxMatmulOp>())
    init = &matmul.getAccMutable();
  else if (auto loop = source.getDefiningOp<scf::ForOp>();
           loop && isPrivateReadoutLoop(loop))
    init = loop.getTiedLoopInit(cast<OpResult>(source));
  if (!init || !init->get().getDefiningOp<IREEHexagon::VTCMEmptyOp>())
    return {};
  // CSE may give the readout and input packs the same undefined tensor.
  // Independent write-only destinations can be split when materializing
  // storage. Leave any actual reader of the original grid alone.
  for (OpOperand &use : init->get().getUses()) {
    if (&use == init)
      continue;
    auto pack = dyn_cast<IREEHexagon::TensorHmxPackOp>(use.getOwner());
    if (!pack || &use != &pack.getDestMutable())
      return {};
    sharedInit = init;
  }
  return source;
}

// Finish a whole-grid overwrite at the tensor/buffer boundary. Redirect only
// terminal copies, so no tensor alias of the compact view needs to be created.
// Each copy stays at its original program point and keeps its destination view.
static void lowerPrivateReadout(IRRewriter &rewriter,
                                IREEHexagon::TensorHmxUnpackOp unpack) {
  if (unpack.getMode() != IREEHexagon::HmxReadoutMode::Overwrite ||
      unpack.getPermutation() || !unpack.getDest().hasOneUse() ||
      !unpack.getDest().getDefiningOp<IREEHexagon::VTCMEmptyOp>())
    return;
  auto logical = unpack.getDest().getType();
  if (!logical.getElementType().isF16() || !logical.hasStaticShape() ||
      (logical.getRank() != 2 &&
       !(logical.getRank() == 3 && logical.getDimSize(0) == 1)))
    return;
  OpOperand *sharedInit = nullptr;
  Value source = getPrivateReadoutGrid(unpack.getSource(), sharedInit);
  if (!source)
    return;
  auto gridShape = cast<RankedTensorType>(source.getType()).getShape();
  auto space = rewriter.getI64IntegerAttr(::mlir::hexagon::VTCM_ADDRESS_SPACE);
  auto gridType = MemRefType::get(gridShape, logical.getElementType(),
                                  MemRefLayoutAttrInterface{}, space);
  auto matrix = logical.getShape().take_back(2);
  if (!IREEHexagon::isHmxInPlaceGrid(gridType, matrix[0], matrix[1]))
    return;
  // Both disjoint readout buffers must coexist during unpack. Their size is
  // a lower bound independent of operand aliasing and double-buffer schedules.
  // Permit general permutations when even this pair exceeds the budget. Tile
  // selection takes no credit for this terminal rewrite.
  int64_t elementBytes = gridType.getElementTypeBitWidth() / 8;
  int64_t compactBytes = llvm::alignTo(logical.getNumElements() * elementBytes,
                                       HEXAGON_DSP_VTCM_MIN_ALLOCATION_BYTES);
  int64_t disjointBytes =
      gridType.getNumElements() * elementBytes + compactBytes;
  int64_t budget = std::min(getHexagonHmxVTCMTileBudgetBytes(),
                            getHexagonVTCMCapacityBytes());
  if (!IREEHexagon::supportsHmxInPlaceShape(
          matrix[0], matrix[1], false,
          /*includeGeneralGrids=*/disjointBytes > budget))
    return;
  SmallVector<IREE::Codegen::StoreToBufferOp> stores;
  for (Operation *user : unpack->getUsers()) {
    auto store = dyn_cast<IREE::Codegen::StoreToBufferOp>(user);
    if (!store || store->getBlock() != unpack->getBlock())
      return;
    stores.push_back(store);
  }
  if (stores.empty())
    return;
  if (sharedInit) {
    // A real allocation keeps the readout private through further CSE.
    rewriter.setInsertionPoint(sharedInit->getOwner());
    auto empty = sharedInit->get().getDefiningOp<IREEHexagon::VTCMEmptyOp>();
    auto alloc = bufferization::AllocTensorOp::create(
        rewriter, empty.getLoc(), empty.getResult().getType(),
        empty.getDynamicSizes());
    alloc.setMemorySpaceAttr(space);
    rewriter.modifyOpInPlace(sharedInit->getOwner(),
                             [&] { sharedInit->set(alloc.getResult()); });
  }
  rewriter.setInsertionPoint(unpack);
  auto loc = unpack.getLoc();
  // Writable to_buffer lets One-Shot Bufferize see the destructive readout.
  Value grid =
      bufferization::ToBufferOp::create(rewriter, loc, gridType, source);
  IREEHexagon::HmxUnpackOp::create(rewriter, loc, grid, Value{},
                                   unpack.getMode(),
                                   rewriter.getI64IntegerAttr(matrix[0]),
                                   rewriter.getI64IntegerAttr(matrix[1]));
  auto compactType =
      MemRefType::get(logical.getShape(), logical.getElementType(),
                      MemRefLayoutAttrInterface{}, space);
  Value compact =
      IREEHexagon::createHmxCompactView(rewriter, loc, grid, compactType);
  for (auto store : stores) {
    rewriter.setInsertionPoint(store);
    memref::CopyOp::create(rewriter, store.getLoc(), compact,
                           store.getBuffer());
    rewriter.eraseOp(store);
  }
  rewriter.eraseOp(unpack);
}

struct HexagonLowerVTCMStagingPass
    : impl::HexagonLowerVTCMStagingPassBase<HexagonLowerVTCMStagingPass> {
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IREEHexagon::IREEHexagonDialect,
                    bufferization::BufferizationDialect, memref::MemRefDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    if (isHexagonHmxInPlaceEnabled()) {
      // Only a terminal readout, after every tile loop has completed.
      auto &body = getOperation().getFunctionBody();
      if (body.hasOneBlock()) {
        IRRewriter rewriter(context);
        for (auto unpack : llvm::make_early_inc_range(
                 body.front().getOps<IREEHexagon::TensorHmxUnpackOp>()))
          lowerPrivateReadout(rewriter, unpack);
      }
    }
    RewritePatternSet patterns(context);
    patterns.insert<LowerStageToVTCMPattern, LowerVTCMEmptyPattern>(context);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      getOperation().emitOpError(
          "failed to lower iree_hexagon VTCM staging ops");
      return signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createHexagonLowerVTCMStagingPass() {
  return std::make_unique<HexagonLowerVTCMStagingPass>();
}

} // namespace mlir::iree_compiler::hexagon::codegen
