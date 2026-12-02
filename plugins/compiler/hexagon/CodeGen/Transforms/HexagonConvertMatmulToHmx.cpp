// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Converts eligible f16 linalg.matmul operations to tensor-level HMX layout
// and compute operations. This pass runs after VTCM tiling and hmx-stage batch
// tiling, and before HMX tile-grid tiling.
//
// Each operand is packed into a grid of complete 32x32 HMX tiles. Within a
// tile, the row dimension is interleaved as:
//   packed[..., p, c, s] = source[..., 2p + s, c]
//
// Static upper bounds determine the physical tile grids, so ragged and bounded
// dynamic shapes are accepted. Runtime pack kernels zero-fill partial tiles;
// the unpack preserves the logical output shape. The unpack receives a
// two-dimensional lowering config and becomes the root that tiles and fuses the
// HMX matmul producer.

#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "hexagon/CodeGen/Passes.h"
#include "hexagon/CodeGen/Strategy/Planning/Strategies/Strategy.h"

#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <optional>

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONCONVERTMATMULTOHMXPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

namespace linalg = mlir::linalg;

// Rounds `dim` up to the next multiple of the 32x32x32 HMX tile size.
static int64_t alignToHmxTile(int64_t dim) {
  return IREE::Hexagon::getHmxElementCapacity(
      IREE::Hexagon::getHmxTileCount(dim));
}

// Static upper bound of `value`'s dimension `dim`, rounded up to a whole HMX
// tile. For a static dim this is just the dim rounded up; for a dynamic dim
// (e.g. a VTCM boundary tile bounded by an affine.min) it uses the analyzable
// upper bound. This is the physical size of the padded tile-major buffer; the
// runtime only ever fills the valid `value`-sized region of it.
static FailureOr<int64_t> alignedUpperBound(Value value, int64_t dim) {
  FailureOr<int64_t> ub = ValueBoundsConstraintSet::computeConstantBound(
      presburger::BoundType::UB, {value, dim}, /*stopCondition=*/nullptr,
      ValueBoundsOptions{/*closedUB=*/true});
  if (failed(ub)) {
    return failure();
  }
  return alignToHmxTile(*ub);
}

// Matches the element types and contraction structure that the HMX path can
// handle, independent of how many batch dimensions are present: two f16 inputs,
// an f16 or f32 output, and exactly one M, N, and K iterator.
static FailureOr<linalg::ContractionDimensions>
matchHmxContractionShape(linalg::LinalgOp linalgOp) {
  if (!linalgOp.hasPureTensorSemantics() || linalgOp.getNumDpsInputs() != 2 ||
      linalgOp.getNumDpsInits() != 1 ||
      !planning::hasHmxElementTypes(linalgOp)) {
    return failure();
  }

  FailureOr<linalg::ContractionDimensions> contractionDims =
      linalg::inferContractionDims(linalgOp);
  if (failed(contractionDims) || contractionDims->m.size() != 1 ||
      contractionDims->n.size() != 1 || contractionDims->k.size() != 1) {
    return failure();
  }
  return contractionDims;
}

// Return the operand tensor dimension that carries iterator `iterDim`, or -1 if
// the iterator does not appear (as a plain dim) in the operand's indexing map.
static int64_t operandDimForIterator(linalg::LinalgOp linalgOp,
                                     OpOperand *operand, unsigned iterDim) {
  AffineMap map = linalgOp.getMatchingIndexingMap(operand);
  for (unsigned i = 0, e = map.getNumResults(); i < e; ++i) {
    if (auto dim = dyn_cast<AffineDimExpr>(map.getResult(i))) {
      if (dim.getPosition() == iterDim) {
        return static_cast<int64_t>(i);
      }
    }
  }
  return -1;
}

struct HmxMatmulInfo {
  linalg::MatmulOp op;
  int64_t lhsInterleaveDim;
  int64_t rhsInterleaveDim;
  int64_t mUpperBound;
  int64_t nUpperBound;
  int64_t kUpperBound;
};

// Analyzes a named matmul. An empty optional means that the operation is not an
// HMX candidate. A failure means that an HMX candidate violates a pipeline
// invariant and conversion cannot safely continue.
static FailureOr<std::optional<HmxMatmulInfo>>
analyzeHmxMatmul(linalg::MatmulOp matmulOp) {
  FailureOr<linalg::ContractionDimensions> contractionDims =
      matchHmxContractionShape(matmulOp);
  if (failed(contractionDims) || !contractionDims->batch.empty()) {
    return std::optional<HmxMatmulInfo>{};
  }

  auto outputType = dyn_cast<RankedTensorType>(
      matmulOp.getDpsInitOperand(0)->get().getType());
  if (!outputType || outputType.getRank() != 2) {
    return std::optional<HmxMatmulInfo>{};
  }

  unsigned mDim = contractionDims->m.front();
  unsigned kDim = contractionDims->k.front();
  OpOperand *lhsOperand = matmulOp.getDpsInputOperand(0);
  OpOperand *rhsOperand = matmulOp.getDpsInputOperand(1);
  int64_t lhsInterleaveDim = operandDimForIterator(matmulOp, lhsOperand, mDim);
  int64_t rhsInterleaveDim = operandDimForIterator(matmulOp, rhsOperand, kDim);
  if (!planning::isHmxLowerableMatmul(matmulOp)) {
    matmulOp.emitError("unsupported HMX matmul operand layout (rank-2 "
                       "operands with a canonical MxN output required)");
    return failure();
  }
  assert(lhsInterleaveDim >= 0 && lhsInterleaveDim <= 1 &&
         rhsInterleaveDim >= 0 && rhsInterleaveDim <= 1 &&
         "isHmxLowerableMatmul implies rank-2 operands holding M and K");

  // Every operand is a slice of a value staged into VTCM (or of an empty VTCM
  // value) by VTCM tiling, which this pass runs after. The buffer forms of the
  // HMX ops verify memory space 1 after bufferization, so an operand outside
  // VTCM fails there, loudly.
  Value lhs = lhsOperand->get();
  Value rhs = rhsOperand->get();
  FailureOr<int64_t> mUpperBound = alignedUpperBound(lhs, lhsInterleaveDim);
  FailureOr<int64_t> kUpperBound = alignedUpperBound(lhs, 1 - lhsInterleaveDim);
  FailureOr<int64_t> nUpperBound = alignedUpperBound(rhs, 1 - rhsInterleaveDim);
  if (failed(mUpperBound) || failed(kUpperBound) || failed(nUpperBound)) {
    matmulOp.emitError("could not bound HMX matmul shapes for packing");
    return failure();
  }
  if (*mUpperBound <= 0 || *nUpperBound <= 0 || *kUpperBound <= 0) {
    matmulOp.emitError("HMX matmul requires positive bounded M, N, and K");
    return failure();
  }

  return std::optional<HmxMatmulInfo>{
      HmxMatmulInfo{matmulOp, lhsInterleaveDim, rhsInterleaveDim, *mUpperBound,
                    *nUpperBound, *kUpperBound}};
}

// True for a named f16 batch matmul that would be HMX-eligible after removing
// its batch dimensions. The batch dim should have been tiled to 1 before this
// pass so the rank-reducing pattern above could collapse it to a plain matmul;
// a leftover batch dim means that tiling did not happen.
static bool isUntiledBatchedHmxMatmul(linalg::LinalgOp linalgOp) {
  if (!isa<linalg::BatchMatmulOp>(linalgOp.getOperation())) {
    return false;
  }
  FailureOr<linalg::ContractionDimensions> contractionDims =
      matchHmxContractionShape(linalgOp);
  if (failed(contractionDims) || contractionDims->batch.empty()) {
    return false;
  }

  SmallVector<int64_t> loopRanges = linalgOp.getStaticLoopRanges();
  for (unsigned dim : {contractionDims->m.front(), contractionDims->n.front(),
                       contractionDims->k.front()}) {
    // Ragged (non-multiple-of-32) static dims are accepted; the pack pass pads
    // them up to a whole tile. Only dynamic dims are rejected for now.
    if (dim >= loopRanges.size() || loopRanges[dim] == ShapedType::kDynamic) {
      return false;
    }
  }

  return true;
}

static IREE::Hexagon::LoweringConfigAttr
getHmxUnpackLoweringConfig(MLIRContext *context) {
  llvm::SmallVector<NamedAttribute> items;
  // Preserve the root-anchor marker in the HMX unpack domain: [m_tile, n_tile].
  items.emplace_back(
      IREE::Hexagon::getTilingLevelName(
          IREE::Hexagon::TilingLevel::DistributionTiles),
      IREE::Hexagon::LoweringConfigAttr::getTilingLevelAttr(context, {0, 0}));
  // One HMX output tile per iteration of the tile grid.
  items.emplace_back(
      IREE::Hexagon::getTilingLevelName(IREE::Hexagon::TilingLevel::HmxTiles),
      IREE::Hexagon::LoweringConfigAttr::getTilingLevelAttr(context, {1, 1}));
  return IREE::Hexagon::LoweringConfigAttr::get(context, items);
}

// Drops the unit dimension `pos` of `value` with a rank-reducing extract_slice.
static FailureOr<Value> dropSingletonDimAt(PatternRewriter &rewriter,
                                           Value value, int64_t pos) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || pos < 0 || pos >= type.getRank() || type.getDimSize(pos) != 1) {
    return failure();
  }

  SmallVector<int64_t> droppedShape(type.getShape());
  droppedShape.erase(droppedShape.begin() + pos);
  auto droppedType = RankedTensorType::get(droppedShape, type.getElementType());
  Location loc = value.getLoc();
  SmallVector<OpFoldResult> offsets(type.getRank(), rewriter.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(type.getRank(), rewriter.getIndexAttr(1));
  return tensor::ExtractSliceOp::create(
             rewriter, loc, droppedType, value, offsets,
             tensor::getMixedSizes(rewriter, loc, value), strides)
      .getResult();
}

static FailureOr<AffineMap> dropUnitBatchDim(AffineMap map,
                                             unsigned batchIteratorDim,
                                             int64_t operandBatchDim) {
  if (map.getNumSymbols() != 0 || map.getNumDims() == 0 ||
      operandBatchDim < 0 ||
      operandBatchDim >= static_cast<int64_t>(map.getNumResults())) {
    return failure();
  }

  auto batchExpr = dyn_cast<AffineDimExpr>(map.getResult(operandBatchDim));
  if (!batchExpr || batchExpr.getPosition() != batchIteratorDim) {
    return failure();
  }

  MLIRContext *context = map.getContext();
  SmallVector<AffineExpr> dimReplacements;
  dimReplacements.reserve(map.getNumDims());
  for (unsigned i = 0, e = map.getNumDims(); i < e; ++i) {
    if (i < batchIteratorDim) {
      dimReplacements.push_back(getAffineDimExpr(i, context));
    } else if (i > batchIteratorDim) {
      dimReplacements.push_back(getAffineDimExpr(i - 1, context));
    } else {
      // This replacement must not be used by any remaining result expression:
      // the batch result is dropped below.
      dimReplacements.push_back(getAffineDimExpr(0, context));
    }
  }

  SmallVector<AffineExpr> results;
  results.reserve(map.getNumResults() - 1);
  for (auto [i, expr] : llvm::enumerate(map.getResults())) {
    if (static_cast<int64_t>(i) == operandBatchDim) {
      continue;
    }
    if (expr.isFunctionOfDim(batchIteratorDim)) {
      return failure();
    }
    results.push_back(expr.replaceDimsAndSymbols(dimReplacements, {}));
  }

  return AffineMap::get(map.getNumDims() - 1, /*symbolCount=*/0, results,
                        context);
}

// Rank-reduces a unit-batch batch_matmul to a matmul by dropping only the batch
// dimension, preserving the (possibly transposed) maps of the other dimensions.
// MLIR's generic contraction rank-reduction is not used: besides rejecting
// user-defined maps, it also drops unit M and N dimensions (matmul -> vecmat /
// matvec), which turns an HMX-eligible matmul into an op HMX cannot take.
struct RankReduceUnitBatchMatmul final
    : public OpRewritePattern<linalg::BatchMatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::BatchMatmulOp batchMatmulOp,
                                PatternRewriter &rewriter) const override {
    if (!batchMatmulOp.hasPureTensorSemantics() ||
        batchMatmulOp.getNumDpsInputs() != 2 ||
        batchMatmulOp.getNumDpsInits() != 1 ||
        batchMatmulOp.getResultTensors().size() != 1) {
      return failure();
    }

    FailureOr<linalg::ContractionDimensions> contractionDims =
        linalg::inferContractionDims(batchMatmulOp);
    if (failed(contractionDims) || contractionDims->batch.size() != 1 ||
        contractionDims->m.size() != 1 || contractionDims->n.size() != 1 ||
        contractionDims->k.size() != 1) {
      return failure();
    }

    unsigned batchDim = contractionDims->batch.front();
    OpOperand *lhsOperand = batchMatmulOp.getDpsInputOperand(0);
    OpOperand *rhsOperand = batchMatmulOp.getDpsInputOperand(1);
    OpOperand *accOperand = batchMatmulOp.getDpsInitOperand(0);
    SmallVector<OpOperand *> operands = {lhsOperand, rhsOperand, accOperand};

    SmallVector<int64_t> operandBatchDims;
    operandBatchDims.reserve(operands.size());
    for (OpOperand *operand : operands) {
      int64_t operandBatchDim =
          operandDimForIterator(batchMatmulOp, operand, batchDim);
      if (operandBatchDim < 0) {
        return failure();
      }
      auto type = dyn_cast<RankedTensorType>(operand->get().getType());
      if (!type || type.getDimSize(operandBatchDim) != 1) {
        return failure();
      }
      operandBatchDims.push_back(operandBatchDim);
    }

    // Validate every indexing map before creating slice operations. Pattern
    // rewrites must not mutate the IR and then return failure: another pattern
    // may continue from the partially rewritten operation.
    SmallVector<AffineMap> collapsedMaps;
    collapsedMaps.reserve(3);
    for (auto [map, dim] : llvm::zip_equal(batchMatmulOp.getIndexingMapsArray(),
                                           operandBatchDims)) {
      FailureOr<AffineMap> collapsedMap = dropUnitBatchDim(map, batchDim, dim);
      if (failed(collapsedMap)) {
        return failure();
      }
      collapsedMaps.push_back(*collapsedMap);
    }

    SmallVector<Value> collapsedOperands;
    collapsedOperands.reserve(operands.size());
    for (auto [operand, dim] : llvm::zip_equal(operands, operandBatchDims)) {
      // Operand types and singleton dimensions were checked above, so these
      // slices cannot fail after mutation begins.
      collapsedOperands.push_back(
          *dropSingletonDimAt(rewriter, operand->get(), dim));
    }

    Location loc = batchMatmulOp.getLoc();
    auto collapsedInitType =
        cast<RankedTensorType>(collapsedOperands[2].getType());
    auto matmulOp = linalg::MatmulOp::create(
        rewriter, loc, TypeRange{collapsedInitType},
        ValueRange{collapsedOperands[0], collapsedOperands[1]},
        ValueRange{collapsedOperands[2]});
    matmulOp.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(collapsedMaps));
    for (NamedAttribute attr : batchMatmulOp->getAttrs()) {
      if (attr.getName() ==
              linalg::LinalgDialect::kMemoizedIndexingMapsAttrName ||
          attr.getName() == "indexing_maps") {
        continue;
      }
      matmulOp->setAttr(attr.getName(), attr.getValue());
    }

    // Insert the result back where its init was sliced from, which
    // bufferizes in place.
    Value init = accOperand->get();
    int64_t rank = cast<RankedTensorType>(init.getType()).getRank();
    Value inserted = tensor::InsertSliceOp::create(
        rewriter, loc, matmulOp.getResultTensors().front(), init,
        SmallVector<OpFoldResult>(rank, rewriter.getIndexAttr(0)),
        tensor::getMixedSizes(rewriter, loc, init),
        SmallVector<OpFoldResult>(rank, rewriter.getIndexAttr(1)));
    rewriter.replaceOp(batchMatmulOp, inserted);
    return success();
  }
};

// `rows` and `cols` are already whole multiples of the logical tile size, so
// the tile counts divide exactly.
static RankedTensorType getHmxTileGridType(int64_t rows, int64_t cols,
                                           Type elementType) {
  return RankedTensorType::get(
      {IREE::Hexagon::getHmxTileCount(rows),
       IREE::Hexagon::getHmxTileCount(cols), IREE::Hexagon::kHmxTileRows,
       IREE::Hexagon::kHmxTileColumns, IREE::Hexagon::kHmxTileInterleave},
      elementType);
}

static void rewriteMatmulToHmx(IRRewriter &rewriter,
                               const HmxMatmulInfo &info) {
  linalg::MatmulOp matmulOp = info.op;
  Location loc = matmulOp.getLoc();
  rewriter.setInsertionPoint(matmulOp);

  auto createVtcmEmpty = [&](RankedTensorType type) -> Value {
    return IREE::Hexagon::VTCMEmptyOp::create(rewriter, loc, type,
                                              /*dynamicSizes=*/ValueRange{})
        .getResult();
  };
  auto packTiles = [&](Value source, int64_t rows, int64_t cols,
                       int64_t interleaveDim) -> Value {
    auto sourceType = cast<RankedTensorType>(source.getType());
    Value destination = createVtcmEmpty(
        getHmxTileGridType(rows, cols, sourceType.getElementType()));
    return IREE::Hexagon::TensorHmxPackOp::create(
               rewriter, loc, TypeRange{destination.getType()}, source,
               destination, rewriter.getI64IntegerAttr(interleaveDim))
        .getResult();
  };

  Value lhs = matmulOp.getDpsInputOperand(0)->get();
  Value rhs = matmulOp.getDpsInputOperand(1)->get();
  Value output = matmulOp.getDpsInitOperand(0)->get();

  // The packed buffers cover complete 32x32 tiles. Pack kernels zero-fill the
  // parts outside the logical source extents, which supports ragged and bounded
  // dynamic shapes without tensor.pad operations in this pass.
  Value packedLhs =
      packTiles(lhs, info.mUpperBound, info.kUpperBound, info.lhsInterleaveDim);
  Value packedRhs =
      packTiles(rhs, info.kUpperBound, info.nUpperBound, info.rhsInterleaveDim);

  // The v79 target intrinsics and HexKL currently expose only an f16
  // accumulator conversion/read sequence.
  // TODO: Preserve full accumulator precision for f32 outputs.
  Value accumulatorRead = createVtcmEmpty(getHmxTileGridType(
      info.mUpperBound, info.nUpperBound, rewriter.getF16Type()));
  auto hmxMatmul = IREE::Hexagon::TensorHmxMatmulOp::create(
      rewriter, loc, accumulatorRead.getType(), packedLhs, packedRhs,
      accumulatorRead);

  // Preserve the logical output extent while the physical HMX grid remains
  // padded. TensorHmxUnpackOp clips boundary destination slices, and runtime
  // lowering passes those logical row and column counts to the unpack kernel.
  auto unpack = IREE::Hexagon::TensorHmxUnpackOp::create(
      rewriter, loc, TypeRange{output.getType()}, hmxMatmul.getResult(), output,
      IREE::Hexagon::HmxReadoutMode::Accumulate);
  setLoweringConfig(unpack, getHmxUnpackLoweringConfig(rewriter.getContext()));

  rewriter.replaceOp(matmulOp, unpack.getResult());
}

struct HexagonConvertMatmulToHmxPass final
    : public impl::HexagonConvertMatmulToHmxPassBase<
          HexagonConvertMatmulToHmxPass> {
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<linalg::LinalgDialect, tensor::TensorDialect,
                    arith::ArithDialect, IREE::Codegen::IREECodegenDialect,
                    IREE::Hexagon::IREEHexagonDialect>();
  }

  void runOnOperation() override {
    mlir::FunctionOpInterface funcOp = getOperation();

    // Reduce named batch_matmul operations whose batch dimension has already
    // been tiled to one into linalg.matmul. Only the batch dimension is
    // dropped: unit M, N or K dimensions are legal HMX operands (padded to a
    // tile) and must stay part of the matmul.
    {
      RewritePatternSet patterns(&getContext());
      patterns.add<RankReduceUnitBatchMatmul>(&getContext());
      if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
        return signalPassFailure();
      }
    }

    // linalg.generic contractions are excluded in this pass. Supporting them
    // later requires validating their region semantics, not only their maps and
    // iterator types.
    SmallVector<linalg::MatmulOp> matmuls;
    funcOp.walk(
        [&](linalg::MatmulOp matmulOp) { matmuls.push_back(matmulOp); });

    // This is checking that the pass is being used the way it is expected
    bool foundUntiledHmxBatchMatmul = false;
    funcOp.walk([&](linalg::LinalgOp linalgOp) {
      if (isUntiledBatchedHmxMatmul(linalgOp)) {
        foundUntiledHmxBatchMatmul = true;
        linalgOp.emitError()
            << "HMX-eligible batch matmul still has a batch dimension; "
               "expected the batch dimension to have been tiled to 1 before "
               "this pass so "
               "it could be rank-reduced to a plain matmul (see the "
               "hmx-stage batch tiling in "
               "addHexagonHmxMatmulExpertPassPipeline)";
      }
    });
    if (foundUntiledHmxBatchMatmul) {
      return signalPassFailure();
    }

    SmallVector<HmxMatmulInfo> eligibleMatmuls;
    for (linalg::MatmulOp matmulOp : matmuls) {
      FailureOr<std::optional<HmxMatmulInfo>> info = analyzeHmxMatmul(matmulOp);
      if (failed(info)) {
        return signalPassFailure();
      }
      if (*info) {
        eligibleMatmuls.push_back(**info);
      }
    }

    IRRewriter rewriter(&getContext());
    for (const HmxMatmulInfo &info : eligibleMatmuls) {
      rewriteMatmulToHmx(rewriter, info);
    }
    WalkResult result = funcOp.walk([&](linalg::LinalgOp op) {
      if (!isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op))
        return WalkResult::advance();
      op.emitOpError("unconverted matmul in the HMX pipeline");
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::iree_compiler::hexagon::codegen
