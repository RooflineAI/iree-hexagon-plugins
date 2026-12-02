// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Strategy.h"
#include "StrategySupport.h"

#include "../DecisionTrace.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"

#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/STLExtras.h"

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
    tiles[m] = TileDecision{context.target.hmxM, /*hardwareFixed=*/true};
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

std::optional<HmxPackedContractionDims>
matchHmxPackedContraction(linalg::LinalgOp op) {
  if (!isa<linalg::GenericOp>(op.getOperation()) || op.getNumDpsInputs() != 2 ||
      op.getNumDpsInits() != 1 || !linalg::isaContractionOpInterface(op) ||
      !hasHmxElementTypes(op))
    return std::nullopt;
  FailureOr<linalg::ContractionDimensions> dimensions =
      linalg::inferContractionDims(op);
  if (failed(dimensions) || !dimensions->batch.empty() ||
      dimensions->m.size() != 1 || dimensions->n.size() != 2 ||
      dimensions->k.empty() || dimensions->k.size() > 3)
    return std::nullopt;
  // The loop dimension of each result of `map`, or nothing if one is not a
  // plain dimension.
  auto dimsOf = [](AffineMap map) -> std::optional<SmallVector<unsigned>> {
    SmallVector<unsigned> dims;
    for (AffineExpr expression : map.getResults()) {
      auto dim = dyn_cast<AffineDimExpr>(expression);
      if (!dim)
        return std::nullopt;
      dims.push_back(dim.getPosition());
    }
    return dims;
  };
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  std::optional<SmallVector<unsigned>> a = dimsOf(maps[0]);
  std::optional<SmallVector<unsigned>> b = dimsOf(maps[1]);
  std::optional<SmallVector<unsigned>> c = dimsOf(maps[2]);
  // C [m, nt, nc]; B [nt, k..., nc(, s)]; A [m, k...(, s)].
  if (!a || !b || !c || c->size() != 3 || b->size() < 3 ||
      a->size() != b->size() - 1)
    return std::nullopt;
  HmxPackedContractionDims dims;
  dims.m = (*c)[0];
  dims.nTiles = (*c)[1];
  dims.nColumns = (*c)[2];
  if (b->back() != dims.nColumns) {
    dims.kPair = b->back();
    dims.k.assign(b->begin() + 1, b->end() - 2);
  } else {
    dims.k.assign(b->begin() + 1, b->end() - 1);
  }
  SmallVector<unsigned> expectedA = {dims.m};
  llvm::append_range(expectedA, dims.k);
  if (dims.kPair)
    expectedA.push_back(*dims.kPair);
  SmallVector<unsigned> expectedB = {dims.nTiles};
  llvm::append_range(expectedB, dims.k);
  expectedB.push_back(dims.nColumns);
  if (dims.kPair)
    expectedB.push_back(*dims.kPair);
  SmallVector<int64_t> ranges = op.getStaticLoopRanges();
  if (dims.k.empty() || *a != expectedA || *b != expectedB ||
      ranges[dims.nColumns] != IREE::Hexagon::kHmxLogicalTileSize ||
      (dims.kPair &&
       ranges[*dims.kPair] != IREE::Hexagon::kHmxTileInterleave) ||
      ShapedType::isDynamic(ranges[dims.nTiles]) ||
      llvm::any_of(dims.k, [&](unsigned dim) {
        return ShapedType::isDynamic(ranges[dim]);
      }))
    return std::nullopt;
  // K is a whole number of tiles, and K... is (K/32, 16) or (K/2) with the row
  // pairs, (K/32, 32) or (K) without.
  int64_t k = dims.kPair ? IREE::Hexagon::kHmxTileInterleave : 1;
  for (unsigned dim : dims.k)
    k *= ranges[dim];
  int64_t innerK = dims.kPair ? IREE::Hexagon::kHmxTileRows
                              : IREE::Hexagon::kHmxLogicalTileSize;
  if (k % IREE::Hexagon::kHmxLogicalTileSize != 0 || dims.k.size() > 2 ||
      (dims.k.size() == 2 && ranges[dims.k[1]] != innerK))
    return std::nullopt;
  return dims;
}

bool isHmxCandidateContraction(linalg::LinalgOp op) {
  if (matchHmxPackedContraction(op))
    return true;
  return linalg::isaContractionOpInterface(op) &&
         analyzeSupportedContraction(op).has_value() && hasHmxElementTypes(op);
}

bool hasHmxElementTypes(linalg::LinalgOp op) {
  // HMX lowering is currently restricted to f16 inputs into f16 or
  // f32.
  // TODO FIXME: Hardware also supports int8 though.
  if (op.getNumDpsInits() != 1)
    return false;
  Type outputElementType =
      getElementTypeOrSelf(op.getDpsInitOperand(0)->get().getType());
  return (outputElementType.isF16() || outputElementType.isF32()) &&
         llvm::all_of(op.getDpsInputs(), [](Value input) {
           return getElementTypeOrSelf(input.getType()).isF16();
         });
}

bool isHmxLowerableMatmul(linalg::LinalgOp op) {
  if (matchHmxPackedContraction(op))
    return true;
  if (!isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op.getOperation()) ||
      !hasHmxElementTypes(op))
    return false;
  std::optional<linalg::ContractionDimensions> dimensions =
      analyzeSupportedContraction(op);
  if (!dimensions)
    return false;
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
  auto bound = [&](unsigned operand, int64_t axis,
                   unsigned loop) -> FailureOr<int64_t> {
    if (!plannedSizes.empty())
      return plannedSizes[loop];
    return ValueBoundsConstraintSet::computeConstantBound(
        presburger::BoundType::UB,
        {op.getDpsInputOperand(operand)->get(), axis},
        /*stopCondition=*/nullptr, ValueBoundsOptions{/*closedUB=*/true});
  };
  auto padded = [](int64_t extent) {
    return IREE::Hexagon::getHmxElementCapacity(
        IREE::Hexagon::getHmxTileCount(extent));
  };
  if (auto packed = matchHmxPackedContraction(op)) {
    // M can end at a partial tile. The physical K axes and N tile count
    // are static by the packed contraction contract.
    auto m = bound(0, 0, packed->m);
    if (failed(m))
      return op.emitError("could not bound HMX matmul shapes for packing");
    SmallVector<int64_t> ranges = op.getStaticLoopRanges();
    ArrayRef<int64_t> sizes =
        plannedSizes.empty() ? ArrayRef<int64_t>(ranges) : plannedSizes;
    int64_t k = packed->kPair ? sizes[*packed->kPair] : 1;
    for (unsigned dim : packed->k)
      k *= sizes[dim];
    if (*m <= 0 || sizes[packed->nTiles] <= 0 || k <= 0)
      return op.emitError("HMX matmul requires positive bounded M, N, and K");
    return HmxMatmulTile{
        0,          1,
        0,          0,
        padded(*m), IREE::Hexagon::getHmxElementCapacity(sizes[packed->nTiles]),
        k};
  }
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
  auto m = bound(0, lhsM, dims.m.front());
  auto n = bound(1, rhsN, dims.n.front());
  auto k = bound(0, lhsK, dims.k.front());
  if (failed(m) || failed(n) || failed(k))
    return op.emitError("could not bound HMX matmul shapes for packing");
  if (*m <= 0 || *n <= 0 || *k <= 0)
    return op.emitError("HMX matmul requires positive bounded M, N, and K");
  return HmxMatmulTile{batchRank,        batch,      lhsM - batchRank,
                       rhsK - batchRank, padded(*m), padded(*n),
                       padded(*k)};
}

FailureOr<std::optional<DispatchStrategy>>
selectHmxStrategy(const PlanningContext &context,
                  const DispatchShape &dispatchShape) {
  if (!context.options.enableHmxMatmul)
    return std::optional<DispatchStrategy>{};
  auto linalgOp = dyn_cast_or_null<linalg::LinalgOp>(dispatchShape.root);
  if (!linalgOp || !isHmxCandidateContraction(linalgOp))
    return std::optional<DispatchStrategy>{};
  if (!isHmxLowerableMatmul(linalgOp)) {
    linalgOp->emitWarning()
        << "matmul-like '" << linalgOp->getName()
        << "' is not lowered to HMX: only named linalg.matmul and "
           "linalg.batch_matmul with an MxN output are; planning it without "
           "HMX";
    context.trace.record(DecisionStage::Strategy, DecisionKind::Rejected,
                         "HMX-eligible contraction is not a named "
                         "linalg.matmul or linalg.batch_matmul with an MxN "
                         "output");
    return std::optional<DispatchStrategy>{};
  }
  const OpShape &shape = getRootShape(dispatchShape);
  SmallVector<TileDecision> compute;
  if (std::optional<HmxPackedContractionDims> packed =
          matchHmxPackedContraction(linalgOp)) {
    // One HMX output tile: 32 rows of M, one N tile of 32 columns.
    compute.resize(shape.dimensions.size());
    compute[packed->m] =
        TileDecision{context.target.hmxM, /*hardwareFixed=*/true};
    compute[packed->nTiles] = TileDecision{1, /*hardwareFixed=*/true};
    compute[packed->nColumns] =
        TileDecision{context.target.hmxN, /*hardwareFixed=*/true};
  } else {
    std::optional<linalg::ContractionDimensions> dimensions =
        analyzeSupportedContraction(linalgOp);
    compute = inferContractionComputeTile(context, shape, linalgOp, *dimensions,
                                          /*useHmx=*/true);
  }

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
