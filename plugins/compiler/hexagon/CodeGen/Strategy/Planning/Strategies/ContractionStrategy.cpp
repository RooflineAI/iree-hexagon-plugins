// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Strategy.h"
#include "StrategySupport.h"

#include "../DecisionTrace.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

namespace mlir::iree_compiler::hexagon::codegen::planning {
namespace {

// Legacy safety cap used to bound intermediate tensor tiles. It is not derived
// from a cache or register-pressure model.
constexpr int64_t kCacheTileCap = 64;

std::optional<linalg::ContractionDimensions>
analyzeSupportedContraction(linalg::LinalgOp op, bool allowOuterM = false) {
  // The current policies model matmul-shaped contractions with exactly one
  // M, N, and K dimension and at most one batch dimension. With `allowOuterM`,
  // more than one M dimension is accepted: `m` is reordered so that its last
  // entry is the M dimension innermost in the output, and the others are tiled
  // to 1 like batch. This covers e.g. 1x1 convolutions whose result is stored
  // into a padded tensor, where H and W cannot be collapsed.
  auto dimensions = linalg::inferContractionDims(op);
  if (failed(dimensions) || dimensions->m.empty() ||
      (!allowOuterM && dimensions->m.size() != 1) ||
      dimensions->n.size() != 1 || dimensions->k.size() != 1 ||
      dimensions->batch.size() > 1)
    return std::nullopt;
  if (dimensions->m.size() > 1) {
    if (op.getNumDpsInits() != 1)
      return std::nullopt;
    AffineMap outputMap = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
    // Every M dimension appears in the output of a contraction, so the
    // positions are defined.
    llvm::stable_sort(dimensions->m, [&](unsigned lhs, unsigned rhs) {
      return *outputMap.getResultPosition(
                 getAffineDimExpr(lhs, op.getContext())) <
             *outputMap.getResultPosition(
                 getAffineDimExpr(rhs, op.getContext()));
    });
  }
  return std::move(*dimensions);
}

/// Returns the M dimension that is tiled like a matmul M; the others are outer
/// M dimensions tiled to 1.
unsigned getPrimaryM(const linalg::ContractionDimensions &dimensions) {
  return dimensions.m.back();
}

ArrayRef<unsigned> getOuterMs(const linalg::ContractionDimensions &dimensions) {
  return ArrayRef<unsigned>(dimensions.m).drop_back();
}

SmallVector<TileDecision> inferContractionComputeTile(
    const PlanningContext &context, const OpShape &shape, linalg::LinalgOp op,
    const linalg::ContractionDimensions &dimensions, bool useHmx) {
  constexpr int64_t kContractionMTile = 8;
  constexpr int64_t kContractionKTile = 8;
  SmallVector<TileDecision> tiles(shape.dimensions.size());
  unsigned m = getPrimaryM(dimensions);
  unsigned n = dimensions.n.front();
  unsigned k = dimensions.k.front();
  Type accumulatorType = op.getDpsInitOperand(0)->get().getType();
  int64_t vectorWidth = getTypeNativeVectorWidth(context, accumulatorType);
  int64_t mTile = kContractionMTile;
  int64_t nTile = vectorWidth;
  int64_t kTile = std::min<int64_t>(kContractionKTile, nTile);

  bool transposedRhs = false;
  for (int64_t i = 0; i < op.getNumDpsInputs(); ++i) {
    AffineMap map = op.getIndexingMapsArray()[i];
    bool hasN = llvm::any_of(map.getResults(), [n](AffineExpr expression) {
      auto dim = dyn_cast<AffineDimExpr>(expression);
      return dim && dim.getPosition() == n;
    });
    if (!hasN)
      continue;
    if (auto dim =
            dyn_cast<AffineDimExpr>(map.getResult(map.getNumResults() - 1)))
      transposedRhs = dim.getPosition() == k;
    break;
  }
  if (transposedRhs) {
    // With B[..., n, k], vectorizing N requires strided/gather loads. Use a
    // temporary fallback to guarantee correct execution, that keeps M/N scalar
    // and tiles the contiguous K dimension to one native vector; a layout-aware
    // policy can replace this or this case could be entirely avoided through
    // compile-time packing. Another option would be to switch to a different
    // algorithm (away from outer-product). The public ggml repository contains
    // an example using inner product + reduction instead.
    mTile = 1;
    nTile = 1;
    kTile = vectorWidth;
  }
  for (unsigned batch : dimensions.batch)
    tiles[batch] = TileDecision{1};
  for (unsigned outerM : getOuterMs(dimensions))
    tiles[outerM] = TileDecision{1};
  if (useHmx) {
    // M/N are fixed by the HMX hardware tile. K remains untiled here and is
    // handled by the HMX packing and tensor-unit lowering path.
    tiles[m] = TileDecision{isHmxS8Contraction(op) ? context.target.hmxS8M
                                                   : context.target.hmxM,
                            /*hardwareFixed=*/true};
    tiles[n] = TileDecision{context.target.hmxN, /*hardwareFixed=*/true};
    return tiles;
  }
  tiles[m] = TileDecision{
      chooseStaticTilingFactor(shape.dimensions[m].staticExtent, mTile)};
  int64_t nBound = shape.dimensions[n].staticExtent;
  // Preserve the full vector width for ragged N bounds; the tensor-semantics
  // The Hexagon multi-tiling pipeline peels the remainder instead of requiring
  // an exact divisor as M and K do.
  tiles[n] = TileDecision{
      ShapedType::isDynamic(nBound) ? nTile : std::min(nBound, nTile)};
  tiles[k] = TileDecision{
      chooseStaticTilingFactor(shape.dimensions[k].staticExtent, kTile)};
  return tiles;
}

} // namespace

AffineMap getHmxTruncatingCopyMap(linalg::GenericOp generic) {
  if (!generic || generic.getNumDpsInputs() != 1 ||
      generic.getNumDpsInits() != 1 || generic.getNumReductionLoops() != 0) {
    return {};
  }
  Value input = generic.getDpsInputOperand(0)->get();
  Value init = generic.getDpsInitOperand(0)->get();
  auto initType = cast<ShapedType>(init.getType());
  auto maps = generic.getIndexingMapsArray();
  if (!maps.front().isPermutation() || !maps.back().isPermutation())
    return {};
  AffineMap perm = maps.back().compose(inversePermutation(maps.front()));
  auto inputType = cast<ShapedType>(input.getType());
  if (!initType.getElementType().isF16() || !initType.getRank() ||
      perm.getNumResults() != initType.getRank() ||
      perm.getDimPosition(initType.getRank() - 1) != initType.getRank() - 1 ||
      !llvm::all_of(llvm::seq<unsigned>(0, perm.getNumResults()),
                    [&](unsigned axis) {
                      return initType.getDimSize(axis) ==
                             inputType.getDimSize(perm.getDimPosition(axis));
                    })) {
    return {};
  }
  Block *body = generic.getBody();
  if (body->getOperations().size() != 2) {
    return {};
  }
  auto truncf = dyn_cast<arith::TruncFOp>(body->front());
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  if (!truncf || truncf.getRoundingmodeAttr() ||
      truncf.getIn() != body->getArgument(0) ||
      yield.getValues().front() != truncf.getResult()) {
    return {};
  }
  return perm;
}

bool isHmxCandidateContraction(linalg::LinalgOp op) {
  return linalg::isaContractionOpInterface(op) &&
         analyzeSupportedContraction(op).has_value() && hasHmxElementTypes(op);
}

bool isHmxS8Contraction(linalg::LinalgOp op) {
  if (op.getNumDpsInits() != 1 ||
      !getElementTypeOrSelf(op.getDpsInitOperand(0)->get().getType())
           .isInteger(32) ||
      !llvm::all_of(op.getDpsInputs(), [](Value input) {
        return getElementTypeOrSelf(input.getType()).isInteger(8);
      }))
    return false;
  // The kernels read signed inputs: a cast_unsigned matmul extends with extui.
  return llvm::all_of(op.getDpsInputOperands(), [&](OpOperand *input) {
    return llvm::all_of(op.getMatchingBlockArgument(input).getUsers(),
                        llvm::IsaPred<arith::ExtSIOp>);
  });
}

bool hasHmxElementTypes(linalg::LinalgOp op) {
  // HMX lowering takes f16 inputs into f16 or f32, and signed i8 inputs into
  // i32.
  if (op.getNumDpsInits() != 1)
    return false;
  if (isHmxS8Contraction(op))
    return true;
  Type outputElementType =
      getElementTypeOrSelf(op.getDpsInitOperand(0)->get().getType());
  return (outputElementType.isF16() || outputElementType.isF32()) &&
         llvm::all_of(op.getDpsInputs(), [](Value input) {
           return getElementTypeOrSelf(input.getType()).isF16();
         });
}

bool isHmxLowerableMatmul(linalg::LinalgOp op) {
  if (!isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op.getOperation()) ||
      !hasHmxElementTypes(op))
    return false;
  std::optional<linalg::ContractionDimensions> dimensions =
      analyzeSupportedContraction(op);
  if (!dimensions)
    return false;
  // A larger K could overflow the part of the accumulator that is read. An
  // unknown one is bounded by its operand's tile, if at all, so reject it too.
  if (isHmxS8Contraction(op)) {
    int64_t k = op.getStaticLoopRanges()[dimensions->k.front()];
    if (ShapedType::isDynamic(k) || k > IREE::Hexagon::kHmxS8MaxK)
      return false;
  }
  // HMX writes a canonical MxN output tile; a transposed output is rejected.
  AffineMap outputMap = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
  MLIRContext *context = op.getContext();
  std::optional<unsigned> m = outputMap.getResultPosition(
      getAffineDimExpr(dimensions->m.front(), context));
  std::optional<unsigned> n = outputMap.getResultPosition(
      getAffineDimExpr(dimensions->n.front(), context));
  return m && n && *m < *n;
}

FailureOr<HmxMatmulTile> getHmxMatmulTile(linalg::LinalgOp op,
                                          ArrayRef<int64_t> plannedSizes) {
  if (!isHmxLowerableMatmul(op) || !op.hasPureTensorSemantics() ||
      op.getNumDpsInputs() != 2)
    return op.emitError("unsupported HMX matmul operand layout (operands with "
                        "a canonical MxN output required)");
  auto dims = *analyzeSupportedContraction(op);
  int64_t batchRank = dims.batch.size();
  for (Value operand : op->getOperands()) {
    auto type = dyn_cast<RankedTensorType>(operand.getType());
    if (!type || type.getRank() != batchRank + 2)
      return op.emitError("unsupported HMX matmul operand layout");
  }
  auto matrixAxis = [&](unsigned operand, unsigned loop) {
    auto map = op.getMatchingIndexingMap(op.getDpsInputOperand(operand));
    auto axis = map.getResultPosition(getAffineDimExpr(loop, op.getContext()));
    return axis ? static_cast<int64_t>(*axis) : int64_t{-1};
  };
  int64_t lhsM = matrixAxis(0, dims.m.front());
  int64_t rhsK = matrixAxis(1, dims.k.front());
  int64_t lhsK = matrixAxis(0, dims.k.front());
  int64_t rhsN = matrixAxis(1, dims.n.front());
  if (batchRank > 1 || lhsM < batchRank || lhsK < batchRank ||
      rhsK < batchRank || rhsN < batchRank)
    return op.emitError("unsupported HMX matmul operand layout");
  int64_t batch = 1;
  if (batchRank) {
    auto source =
        cast<RankedTensorType>(op.getDpsInputOperand(0)->get().getType());
    batch = plannedSizes.empty() ? source.getDimSize(0)
                                 : plannedSizes[dims.batch.front()];
    if (batch <= 0 || llvm::any_of(op->getOperands(), [&](Value v) {
          int64_t extent = cast<RankedTensorType>(v.getType()).getDimSize(0);
          if (plannedSizes.empty())
            return extent != batch;
          return ShapedType::isDynamic(extent) ? batch != 1
                                               : extent % batch != 0;
        }))
      return op.emitError(
          "HMX batch matmul needs a static batch extent in its VTCM tile");
  }
  auto bound = [&](unsigned operand, int64_t axis,
                   unsigned loop) -> FailureOr<int64_t> {
    if (!plannedSizes.empty())
      return plannedSizes[loop];
    return ValueBoundsConstraintSet::computeConstantBound(
        presburger::BoundType::UB,
        {op.getDpsInputOperand(operand)->get(), axis},
        /*stopCondition=*/nullptr, ValueBoundsOptions{/*closedUB=*/true});
  };
  auto m = bound(0, lhsM, dims.m.front());
  auto n = bound(1, rhsN, dims.n.front());
  auto k = bound(0, lhsK, dims.k.front());
  if (failed(m) || failed(n) || failed(k))
    return op.emitError("could not bound HMX matmul shapes for packing");
  if (*m <= 0 || *n <= 0 || *k <= 0)
    return op.emitError("HMX matmul requires positive bounded M, N, and K");
  auto padded = [](int64_t extent,
                   int64_t tileSize = IREE::Hexagon::kHmxLogicalTileSize) {
    return static_cast<int64_t>(llvm::alignTo(extent, tileSize));
  };
  int64_t mTileSize = isHmxS8Contraction(op)
                          ? IREE::Hexagon::kHmxS8ActivationRows
                          : IREE::Hexagon::kHmxLogicalTileSize;
  return HmxMatmulTile{batchRank,
                       batch,
                       lhsM - batchRank,
                       rhsK - batchRank,
                       padded(*m, mTileSize),
                       padded(*n),
                       padded(*k)};
}

FailureOr<std::optional<DispatchStrategy>>
selectHmxStrategy(const PlanningContext &context,
                  const DispatchShape &dispatchShape) {
  auto linalgOp = dyn_cast_or_null<linalg::LinalgOp>(dispatchShape.root);
  if (!linalgOp || !isHmxCandidateContraction(linalgOp))
    return std::optional<DispatchStrategy>{};
  if (!isHmxLowerableMatmul(linalgOp)) {
    linalgOp->emitWarning()
        << "matmul-like '" << linalgOp->getName()
        << "' is not lowered to HMX: only named linalg.matmul and "
           "linalg.batch_matmul with an MxN output are, and i8 ones only "
           "with a static K up to 32768; planning it without HMX";
    context.trace.record(DecisionStage::Strategy, DecisionKind::Rejected,
                         "HMX-eligible contraction is not a named "
                         "linalg.matmul or linalg.batch_matmul with an MxN "
                         "output, or is an i8 one with a dynamic K or a K "
                         "above 32768");
    return std::optional<DispatchStrategy>{};
  }
  std::optional<linalg::ContractionDimensions> dimensions =
      analyzeSupportedContraction(linalgOp);

  const OpShape &shape = getRootShape(dispatchShape);
  SmallVector<TileDecision> compute = inferContractionComputeTile(
      context, shape, linalgOp, *dimensions, /*useHmx=*/true);

  DispatchStrategy strategy;
  strategy.pipeline = IREE::Hexagon::LoweringPipeline::HmxMatmulExpert;
  strategy.rootTiling.distributionTile =
      SmallVector<TileDecision>(shape.dimensions.size());
  strategy.rootTiling.cacheTile =
      SmallVector<TileDecision>(shape.dimensions.size());
  strategy.rootTiling.computeTile = std::move(compute);

  return std::optional<DispatchStrategy>(std::move(strategy));
}

FailureOr<std::optional<DispatchStrategy>>
selectContractionStrategy(const PlanningContext &context,
                          const DispatchShape &dispatchShape) {
  auto linalgOp = dyn_cast_or_null<linalg::LinalgOp>(dispatchShape.root);
  if (!linalgOp || !linalg::isaContractionOpInterface(linalgOp))
    return std::optional<DispatchStrategy>{};
  std::optional<linalg::ContractionDimensions> dimensions =
      analyzeSupportedContraction(linalgOp, /*allowOuterM=*/true);
  if (!dimensions)
    return std::optional<DispatchStrategy>{};

  const OpShape &shape = getRootShape(dispatchShape);

  DispatchStrategy strategy;
  strategy.rootTiling.distributionTile =
      SmallVector<TileDecision>(shape.dimensions.size());
  strategy.rootTiling.cacheTile =
      SmallVector<TileDecision>(shape.dimensions.size());
  SmallVector<TileDecision> compute = inferContractionComputeTile(
      context, shape, linalgOp, *dimensions, /*useHmx=*/false);
  strategy.pipeline = IREE::Hexagon::LoweringPipeline::MultiTilingExpert;
  strategy.requestLoopPeeling = linalgOp.hasPureTensorSemantics();
  strategy.rootTiling.computeTile = std::move(compute);
  for (unsigned batch : dimensions->batch)
    strategy.rootTiling.cacheTile[batch] = TileDecision{1};
  for (unsigned outerM : getOuterMs(*dimensions))
    strategy.rootTiling.cacheTile[outerM] = TileDecision{1};
  for (unsigned dimension : {getPrimaryM(*dimensions), dimensions->n.front()}) {
    strategy.rootTiling.cacheTile[dimension] =
        TileDecision{chooseStaticTilingFactor(
            shape.dimensions[dimension].staticExtent, kCacheTileCap)};
  }

  return std::optional<DispatchStrategy>(std::move(strategy));
}

FailureOr<std::optional<DispatchStrategy>>
selectUnsupportedContractionFallback(const PlanningContext &,
                                     const DispatchShape &dispatchShape) {
  auto linalgOp = dyn_cast_or_null<linalg::LinalgOp>(dispatchShape.root);
  if (!linalgOp || !linalg::isaContractionOpInterface(linalgOp) ||
      analyzeSupportedContraction(linalgOp, /*allowOuterM=*/true))
    return std::optional<DispatchStrategy>{};

  return std::optional<DispatchStrategy>(
      makeHexagonDefaultStrategy(dispatchShape));
}

FailureOr<std::optional<OpComputeTilePlan>>
selectContractionComputeTile(const PlanningContext &context,
                             const DispatchShape &,
                             const DispatchStrategy &strategy,
                             const PipelineContract &, const OpShape &opShape) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(opShape.op);
  if (!linalgOp || !linalg::isaContractionOpInterface(linalgOp))
    return std::optional<OpComputeTilePlan>{};
  std::optional<linalg::ContractionDimensions> dimensions =
      analyzeSupportedContraction(linalgOp, /*allowOuterM=*/true);
  if (!dimensions)
    return std::optional<OpComputeTilePlan>{};

  bool useHmx =
      strategy.pipeline == IREE::Hexagon::LoweringPipeline::HmxMatmulExpert &&
      hasHmxElementTypes(linalgOp);
  SmallVector<TileDecision> compute = inferContractionComputeTile(
      context, opShape, linalgOp, *dimensions, useHmx);

  return std::optional<OpComputeTilePlan>(
      OpComputeTilePlan{opShape.op, std::move(compute)});
}

} // namespace mlir::iree_compiler::hexagon::codegen::planning
