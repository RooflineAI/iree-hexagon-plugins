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
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <optional>

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONCONVERTMATMULTOHMXPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

namespace linalg = mlir::linalg;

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
  auto tile = planning::getHmxMatmulTile(linalgOp);
  if (failed(tile))
    return failure();
  HmxMatmulInfo info{linalgOp,
                     tile->batchRank,
                     tile->batch,
                     tile->lhsInterleaveDim,
                     tile->rhsInterleaveDim,
                     tile->mUpperBound,
                     tile->nUpperBound,
                     tile->kUpperBound};
  return std::optional<HmxMatmulInfo>{info};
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
