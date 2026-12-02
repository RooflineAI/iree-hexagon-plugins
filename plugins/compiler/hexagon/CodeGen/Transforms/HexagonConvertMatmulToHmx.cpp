// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Converts eligible f16 linalg.matmul and linalg.batch_matmul operations to
// tensor-level HMX layout and compute operations. This pass runs after VTCM
// tiling, inside its loop nest, and before HMX tile-grid tiling.
//
// Each operand is packed into a grid of complete 32x32 HMX tiles, one grid per
// batch. Within a tile, the row dimension is interleaved as:
//   packed[..., p, c, s] = source[..., 2p + s, c]
//
// Static upper bounds determine the physical tile grids, so ragged and bounded
// dynamic shapes are accepted. Runtime pack kernels zero-fill partial tiles;
// the unpack preserves the logical output shape. The batch stays a dimension of
// the HMX ops: one pack per operand covers every batch of the VTCM tile, and
// the batch kernels take slices at any element address, so batches of any
// shape can share a VTCM tile. The unpack receives a lowering config over
// [batch?, M tiles, N tiles] and becomes the root that tiles and fuses the HMX
// matmul producer.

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
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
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
  linalg::LinalgOp op;
  // 1 for a batch matmul, whose batch is the leading dimension of every
  // operand; 0 otherwise.
  int64_t batchRank;
  // The static batch extent, when batchRank is 1.
  int64_t batch;
  // Which of the two matrix dimensions carries M (LHS) and K (RHS), counted
  // after the batch dimension.
  int64_t lhsInterleaveDim;
  int64_t rhsInterleaveDim;
  int64_t mUpperBound;
  int64_t nUpperBound;
  int64_t kUpperBound;
};

// Analyzes a named (batch) matmul. An empty optional means that the operation
// is not an HMX candidate. A failure means that an HMX candidate violates a
// pipeline invariant and conversion cannot safely continue.
static FailureOr<std::optional<HmxMatmulInfo>>
analyzeHmxMatmul(linalg::LinalgOp linalgOp) {
  FailureOr<linalg::ContractionDimensions> contractionDims =
      matchHmxContractionShape(linalgOp);
  if (failed(contractionDims) || contractionDims->batch.size() > 1) {
    return std::optional<HmxMatmulInfo>{};
  }
  int64_t batchRank = contractionDims->batch.size();

  auto outputType = dyn_cast<RankedTensorType>(
      linalgOp.getDpsInitOperand(0)->get().getType());
  if (!outputType || outputType.getRank() != 2 + batchRank) {
    return std::optional<HmxMatmulInfo>{};
  }

  unsigned mDim = contractionDims->m.front();
  unsigned kDim = contractionDims->k.front();
  OpOperand *lhsOperand = linalgOp.getDpsInputOperand(0);
  OpOperand *rhsOperand = linalgOp.getDpsInputOperand(1);
  Value out = linalgOp.getDpsInitOperand(0)->get();
  if (!planning::isHmxLowerableMatmul(linalgOp)) {
    linalgOp.emitError("unsupported HMX matmul operand layout (operands "
                       "with a canonical MxN output required)");
    return failure();
  }
  // The HMX ops take the batch as the leading dimension of every operand,
  // which linalg.batch_matmul's verifier already requires.
  int64_t lhsInterleaveDim =
      operandDimForIterator(linalgOp, lhsOperand, mDim) - batchRank;
  int64_t rhsInterleaveDim =
      operandDimForIterator(linalgOp, rhsOperand, kDim) - batchRank;
  assert(lhsInterleaveDim >= 0 && lhsInterleaveDim <= 1 &&
         rhsInterleaveDim >= 0 && rhsInterleaveDim <= 1 &&
         "isHmxLowerableMatmul implies matrix operands holding M and K");

  // Every operand is a slice of a value staged into VTCM (or of an empty VTCM
  // value) by VTCM tiling, which this pass runs after. The buffer forms of the
  // HMX ops verify memory space 1 after bufferization, so an operand outside
  // VTCM fails there, loudly.
  Value lhs = lhsOperand->get();
  Value rhs = rhsOperand->get();
  // The batch is not padded: every batch of the grids holds one batch of the
  // operands, and the tiled unpack walks the grid's batches one to one.
  int64_t batch = 1;
  if (batchRank) {
    batch = cast<RankedTensorType>(lhs.getType()).getDimSize(0);
    if (ShapedType::isDynamic(batch) ||
        llvm::any_of(ValueRange{rhs, out}, [&](Value value) {
          return cast<RankedTensorType>(value.getType()).getDimSize(0) != batch;
        })) {
      linalgOp.emitError("HMX batch matmul needs a static batch extent in "
                         "its VTCM tile");
      return failure();
    }
  }
  FailureOr<int64_t> mUpperBound =
      alignedUpperBound(lhs, batchRank + lhsInterleaveDim);
  FailureOr<int64_t> kUpperBound =
      alignedUpperBound(lhs, batchRank + 1 - lhsInterleaveDim);
  FailureOr<int64_t> nUpperBound =
      alignedUpperBound(rhs, batchRank + 1 - rhsInterleaveDim);
  if (failed(mUpperBound) || failed(kUpperBound) || failed(nUpperBound)) {
    linalgOp.emitError("could not bound HMX matmul shapes for packing");
    return failure();
  }
  if (*mUpperBound <= 0 || *nUpperBound <= 0 || *kUpperBound <= 0) {
    linalgOp.emitError("HMX matmul requires positive bounded M, N, and K");
    return failure();
  }

  return std::optional<HmxMatmulInfo>{HmxMatmulInfo{
      linalgOp, batchRank, batch, lhsInterleaveDim, rhsInterleaveDim,
      *mUpperBound, *nUpperBound, *kUpperBound}};
}

static IREE::Hexagon::LoweringConfigAttr
getHmxUnpackLoweringConfig(Operation *matmul, int64_t batchRank) {
  auto *context = matmul->getContext();
  llvm::SmallVector<NamedAttribute> items;
  using Config = IREE::Hexagon::LoweringConfigAttr;
  if (auto config = getLoweringConfig<Config>(matmul))
    if (auto packAtHmx = config.getPackAtHmx())
      items.emplace_back(Config::kPackAtHmx, packAtHmx);
  // Preserve the root-anchor marker in the HMX unpack domain:
  // [batch?, m_tile, n_tile].
  items.emplace_back(IREE::Hexagon::getTilingLevelName(
                         IREE::Hexagon::TilingLevel::DistributionTiles),
                     IREE::Hexagon::LoweringConfigAttr::getTilingLevelAttr(
                         context, SmallVector<int64_t>(batchRank + 2, 0)));
  // One HMX output tile of one batch per iteration of the tile grid.
  items.emplace_back(
      IREE::Hexagon::getTilingLevelName(IREE::Hexagon::TilingLevel::HmxTiles),
      IREE::Hexagon::LoweringConfigAttr::getTilingLevelAttr(
          context, SmallVector<int64_t>(batchRank + 2, 1)));
  return IREE::Hexagon::LoweringConfigAttr::get(context, items);
}

// `rows` and `cols` are already whole multiples of the logical tile size, so
// the tile counts divide exactly. `batchShape` is empty or the batch extent.
static RankedTensorType getHmxTileGridType(ArrayRef<int64_t> batchShape,
                                           int64_t rows, int64_t cols,
                                           Type elementType) {
  SmallVector<int64_t> shape(batchShape);
  shape.append({IREE::Hexagon::getHmxTileCount(rows),
                IREE::Hexagon::getHmxTileCount(cols),
                IREE::Hexagon::kHmxTileRows, IREE::Hexagon::kHmxTileColumns,
                IREE::Hexagon::kHmxTileInterleave});
  return RankedTensorType::get(shape, elementType);
}

static void rewriteMatmulToHmx(IRRewriter &rewriter,
                               const HmxMatmulInfo &info) {
  linalg::LinalgOp matmulOp = info.op;
  Location loc = matmulOp.getLoc();
  rewriter.setInsertionPoint(matmulOp);
  SmallVector<int64_t> batchShape;
  if (info.batchRank) {
    batchShape.push_back(info.batch);
  }

  auto createVtcmEmpty = [&](RankedTensorType type) -> Value {
    return IREE::Hexagon::VTCMEmptyOp::create(rewriter, loc, type,
                                              /*dynamicSizes=*/ValueRange{})
        .getResult();
  };
  auto packTiles = [&](Value source, int64_t rows, int64_t cols,
                       int64_t interleaveDim) -> Value {
    auto sourceType = cast<RankedTensorType>(source.getType());
    Value destination = createVtcmEmpty(getHmxTileGridType(
        batchShape, rows, cols, sourceType.getElementType()));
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
      batchShape, info.mUpperBound, info.nUpperBound, rewriter.getF16Type()));
  auto hmxMatmul = IREE::Hexagon::TensorHmxMatmulOp::create(
      rewriter, loc, accumulatorRead.getType(), packedLhs, packedRhs,
      accumulatorRead);

  // Preserve the logical output extent while the physical HMX grid remains
  // padded. TensorHmxUnpackOp clips boundary destination slices, and runtime
  // lowering passes those logical row and column counts to the unpack kernel.
  auto unpack = IREE::Hexagon::TensorHmxUnpackOp::create(
      rewriter, loc, TypeRange{output.getType()}, hmxMatmul.getResult(), output,
      IREE::Hexagon::HmxReadoutMode::Accumulate);
  setLoweringConfig(unpack,
                    getHmxUnpackLoweringConfig(matmulOp, info.batchRank));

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

    // The M, N and K upper bounds are read through the `tensor.dim`s that VTCM
    // tiling sized the staged operands with. Resolve those to the values they
    // are defined by (e.g. a dispatch load's dynamic size, whose bound is
    // known), so that the bounds analysis below can see through them.
    {
      RewritePatternSet patterns(&getContext());
      memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
      if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
        return signalPassFailure();
      }
    }

    // linalg.generic contractions are excluded in this pass. Supporting them
    // later requires validating their region semantics, not only their maps and
    // iterator types.
    SmallVector<linalg::LinalgOp> matmuls;
    funcOp.walk([&](linalg::LinalgOp linalgOp) {
      if (isa<linalg::MatmulOp, linalg::BatchMatmulOp>(linalgOp)) {
        matmuls.push_back(linalgOp);
      }
    });

    SmallVector<HmxMatmulInfo> eligibleMatmuls;
    for (linalg::LinalgOp matmulOp : matmuls) {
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
