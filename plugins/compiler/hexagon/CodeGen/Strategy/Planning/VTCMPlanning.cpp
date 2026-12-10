// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "VTCMPlanning.h"

#include "DecisionTrace.h"
#include "Strategies/Strategy.h"
#include "Strategies/StrategySupport.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"

#include "hexagon/Common/Common.h"
#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "hexagon/Conversion/LinalgToLLVM/VTCMTilingOptions.h"
#include "hexagon/dsp/rt/vtcm_allocation.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/MathExtras.h"

#include <tuple>

namespace mlir::iree_compiler::hexagon::codegen::planning {
namespace {

LogicalResult handleUnavailableVTCM(const PlanningContext &context,
                                    const DispatchShape &dispatchShape,
                                    const PipelineContract &contract,
                                    const Twine &requiredDiagnostic,
                                    const Twine &traceMessage) {
  if (contract.vtcmRequirement == VTCMRequirement::Required) {
    context.trace.record(DecisionStage::Resource, DecisionKind::Rejected,
                         Twine("required VTCM plan unavailable: ") +
                             traceMessage);
    dispatchShape.root->emitError(requiredDiagnostic);
    return failure();
  }
  // The pipeline keeps its ordinary, non-VTCM strategy.
  context.trace.record(DecisionStage::Resource, DecisionKind::Fallback,
                       Twine("optional VTCM plan unavailable: ") +
                           traceMessage);
  return success();
}

LogicalResult suppressCacheTiling(const PlanningContext &context,
                                  const DispatchShape &dispatchShape,
                                  DispatchStrategy &strategy) {
  const OpShape *rootShape = findOpShape(dispatchShape, dispatchShape.root);
  if (!rootShape)
    return failure();
  for (auto [dimension, tile] :
       llvm::enumerate(strategy.rootTiling.cacheTile)) {
    if (tile.size == 0)
      continue;
    int64_t previousSize = tile.size;
    tile.size = 0;
    context.trace.recordAdjustment(
        DecisionStage::Resource, rootShape->ordinal,
        dispatchShape.root->getName().getStringRef(), "root cache tile",
        dimension, previousSize, 0,
        "successful VTCM staging suppresses cache tiling");
  }
  return success();
}

/// The upper bound of each loop of `op` (see getLoopUpperBound), or kDynamic
/// if there is none.
SmallVector<int64_t> getLoopUpperBounds(linalg::LinalgOp op) {
  SmallVector<int64_t> bounds = op.getStaticLoopRanges();
  for (auto [loop, bound] : llvm::enumerate(bounds)) {
    if (ShapedType::isDynamic(bound))
      bound = getLoopUpperBound(op, loop).value_or(ShapedType::kDynamic);
  }
  return bounds;
}

/// Why hexagon-mlir's footprint model cannot bound what HexagonVTCMTilingPass
/// stages for `op`, or std::nullopt if it can.
std::optional<StringRef>
getUnboundedFootprintReason(linalg::LinalgOp op,
                            ArrayRef<int64_t> loopUpperBounds) {
  // The footprint is computed from the operands' element sizes.
  if (!llvm::all_of(op->getOperandTypes(), [](Type type) {
        return ::mlir::hexagon::getElementSizeInBytes(type).has_value();
      }))
    return StringRef("unsupported operand element type");
  // A dynamic parallel dimension is tiled, which bounds what is staged of it,
  // but a reduction is staged whole at its runtime extent, which only its
  // upper bound bounds.
  for (auto [bound, iterator] :
       llvm::zip_equal(loopUpperBounds, op.getIteratorTypesArray())) {
    if (linalg::isReductionIterator(iterator) && ShapedType::isDynamic(bound))
      return StringRef("dynamic reduction dimension has no upper bound");
  }
  return std::nullopt;
}

/// Whether `tiles` leaves every reduction dimension of `op` whole, i.e. at
/// least its upper bound.
bool keepsReductionsWhole(linalg::LinalgOp op, ArrayRef<int64_t> tiles,
                          ArrayRef<int64_t> loopUpperBounds) {
  for (auto [tile, bound, iterator] :
       llvm::zip_equal(tiles, loopUpperBounds, op.getIteratorTypesArray())) {
    if (linalg::isReductionIterator(iterator) && tile < bound)
      return false;
  }
  return true;
}

/// Returns VTCM tile sizes for `op` that HexagonVTCMTilingPass can realize, or
/// std::nullopt if hexagon-mlir finds none that fit in VTCM.
///
/// The pass distributes only the parallel loops over its scf.forall and stages
/// every reduction dimension whole. A tile is therefore only valid if it keeps
/// each reduction at its full extent: only then is the footprint that
/// hexagon-mlir checks against VTCM capacity the one that is actually staged.
///
/// 1. The unrestricted search runs first, and its result is kept if it keeps
///    the reductions whole. This is hexagon-mlir's own priority order (each
///    dimension ranked by how much halving it shrinks the footprint, parallel
///    dimensions before reductions), so every root that fits without tiling a
///    reduction keeps the plan it always had.
/// 2. Otherwise the search is rerun over the parallel dimensions only, so it
///    cannot shrink a reduction. hexagon-mlir visits an explicit dimension
///    list in the order given, not in its ranked order; that is why this is
///    the fallback rather than the only search. An empty list would mean "all
///    dimensions" to hexagon-mlir, so a root with no parallel dimension stops
///    after step 1.
///
/// No fit means the reductions alone are too large for VTCM. The search is a
/// heuristic (it visits each dimension at most twice), so in rare cases it can
/// miss a fit that unit parallel tiles would give.
std::optional<SmallVector<int64_t>>
determineStagedTileSizes(const PlanningContext &context, linalg::LinalgOp op,
                         ArrayRef<int64_t> loopUpperBounds) {
  const int64_t budgetBytes = context.options.vtcmTileBudgetBytes;
  std::optional<SmallVector<int64_t>> tiles =
      ::mlir::hexagon::determineTileSizes(op, budgetBytes, /*tilingDims=*/{},
                                          loopUpperBounds);
  if (tiles && keepsReductionsWhole(op, *tiles, loopUpperBounds))
    return tiles;

  SmallVector<unsigned> parallelDims;
  op.getParallelDims(parallelDims);
  if (parallelDims.empty())
    return std::nullopt;
  context.trace.record(DecisionStage::Resource, DecisionKind::Adjusted,
                       "VTCM tile search found no tile that keeps the "
                       "reduction dimensions whole; "
                       "retrying over parallel dimensions only");
  return ::mlir::hexagon::determineTileSizes(
      op, budgetBytes, llvm::to_vector_of<int64_t>(parallelDims),
      loopUpperBounds);
}

/// Tile candidates for a dimension of static `extent` on an HMX unit with
/// `hmxTile`-element tiles: every divisor of `extent` that is a multiple of
/// `hmxTile`, or the whole extent (padded by HMX) if there is none.
SmallVector<int64_t> getHmxTileCandidates(int64_t extent, int64_t hmxTile) {
  SmallVector<int64_t> candidates;
  for (int64_t tile = hmxTile; tile <= extent; tile += hmxTile) {
    if (extent % tile == 0)
      candidates.push_back(tile);
  }
  if (candidates.empty())
    candidates.push_back(extent);
  return candidates;
}

/// Every divisor of `extent`: the batch tiles of an HMX matmul. The HMX ops
/// take any number of whole batches per VTCM tile, and their kernels take the
/// batches' slices at any element address. Only a partial last batch tile is
/// excluded: the HMX conversion needs a static batch extent.
SmallVector<int64_t> getDivisors(int64_t extent) {
  SmallVector<int64_t> divisors;
  for (int64_t tile = 1; tile <= extent; ++tile) {
    if (extent % tile == 0)
      divisors.push_back(tile);
  }
  return divisors;
}

// A tensor tile keeps the physical strides of the underlying DDR matrix.
static SmallVector<int64_t>
getStagingStrides(Value value,
                  IREE::TensorExt::DispatchTensorStoreOp store = {}) {
  auto type = cast<RankedTensorType>(value.getType());
  auto denseStrides = [&](ArrayRef<int64_t> shape) {
    return MemRefType::get(shape, type.getElementType())
        .getStridesAndOffset()
        .first;
  };
  auto sliceStrides = [&](SmallVector<int64_t> base, ArrayRef<int64_t> steps,
                          const llvm::SmallBitVector &dropped) {
    SmallVector<int64_t> strides;
    for (auto [i, step] : llvm::enumerate(steps)) {
      if (dropped.test(i))
        continue;
      int64_t stride;
      if (ShapedType::isDynamic(base[i]) || ShapedType::isDynamic(step) ||
          llvm::MulOverflow(base[i], step, stride))
        stride = ShapedType::kDynamic;
      strides.push_back(stride);
    }
    return strides;
  };
  if (store)
    return sliceStrides(denseStrides(store.getTargetType().getShape()),
                        store.getStaticStrides(), store.getDroppedDims());
  if (auto slice = value.getDefiningOp<tensor::ExtractSliceOp>())
    return sliceStrides(getStagingStrides(slice.getSource()),
                        slice.getStaticStrides(), slice.getDroppedDims());
  if (auto load = value.getDefiningOp<IREE::TensorExt::DispatchTensorLoadOp>())
    return sliceStrides(denseStrides(load.getSourceType().getShape()),
                        load.getStaticStrides(), load.getDroppedDims());
  return denseStrides(type.getShape());
}

// Dispatch-wide VTCM tiling also stages the final result of a fused
// elementwise consumer. Its matrix axes can have different physical strides
// from the intermediate matmul, as with a [B,M,N] to [M,B,N] readout.
struct ConsumerStore {
  OpOperand *destination;
  AffineMap rootMap;
  SmallVector<int64_t> strides;
};

static SmallVector<ConsumerStore> getConsumerStores(linalg::LinalgOp root) {
  SmallVector<ConsumerStore> stores;
  AffineMap rootOutput = root.getMatchingIndexingMap(root.getDpsInitOperand(0));
  for (OpOperand &use : root->getResult(0).getUses()) {
    auto user = dyn_cast<linalg::LinalgOp>(use.getOwner());
    if (!user || user.getNumDpsInputs() != 1 || user.getNumDpsInits() != 1 ||
        user.isDpsInit(&use) ||
        user.getNumParallelLoops() != user.getNumLoops())
      continue;
    OpOperand *dest = user.getDpsInitOperand(0);
    AffineMap input = user.getMatchingIndexingMap(&use);
    AffineMap output = user.getMatchingIndexingMap(dest);
    if (!input.isPermutation() || !output.isPermutation())
      continue;
    AffineMap map =
        output.compose(inversePermutation(input)).compose(rootOutput);
    for (Operation *sink : user->getResult(0).getUsers()) {
      auto store = dyn_cast<IREE::TensorExt::DispatchTensorStoreOp>(sink);
      if (store || sink->hasTrait<OpTrait::ReturnLike>())
        stores.push_back({dest, map, getStagingStrides(dest->get(), store)});
    }
  }
  return stores;
}

struct StagingTransfer {
  MemRefType ddr;
  MemRefType vtcm;
  bool isOutput;
  bool supportsDMA() const {
    return isOutput ? ::mlir::hexagon::canLowerCopyToDMA(vtcm, ddr)
                    : ::mlir::hexagon::canLowerCopyToDMA(ddr, vtcm);
  }
  // The lowering loops over non-unit outer dimensions when the innermost
  // two dimensions need strided DMA. Oversize 2-D descriptors are split
  // again by the runtime into one synchronous DMA per row.
  bool needsMultipleDescriptors() const {
    if (!ddr.hasStaticShape() || ::mlir::hexagon::isContiguousMemrefType(ddr))
      return false;
    int64_t stride, width;
    if (!::mlir::hexagon::isStridedMultiDimMemrefType(ddr, stride, width))
      return false;
    const int64_t elementBytes = ddr.getElementTypeBitWidth() / 8;
    return llvm::any_of(ddr.getShape().drop_back(2),
                        [](int64_t dim) { return dim > 1; }) ||
           width > UINT16_MAX / elementBytes ||
           stride > UINT16_MAX / elementBytes ||
           ddr.getShape()[ddr.getRank() - 2] > UINT16_MAX;
  }
};

static StagingTransfer getStagingTransfer(OpOperand &operand, AffineMap map,
                                          ArrayRef<int64_t> strides,
                                          ArrayRef<int64_t> tiles,
                                          ArrayRef<int64_t> staticRanges,
                                          bool isOutput) {
  auto type = cast<RankedTensorType>(operand.get().getType());
  SmallVector<int64_t> slabShape;
  for (auto [index, expr] : llvm::enumerate(map.getResults())) {
    auto dim = dyn_cast<AffineDimExpr>(expr);
    if (!dim) {
      slabShape.push_back(type.getDimSize(index));
      continue;
    }
    unsigned pos = dim.getPosition();
    slabShape.push_back(tiles[pos] != 1 &&
                                ShapedType::isDynamic(staticRanges[pos])
                            ? ShapedType::kDynamic
                            : tiles[pos]);
  }
  Builder builder(type.getContext());
  auto layout =
      StridedLayoutAttr::get(type.getContext(), ShapedType::kDynamic, strides);
  return {MemRefType::get(slabShape, type.getElementType(), layout),
          MemRefType::get(
              slabShape, type.getElementType(), MemRefLayoutAttrInterface{},
              builder.getI64IntegerAttr(::mlir::hexagon::VTCM_ADDRESS_SPACE)),
          isOutput};
}

enum class InputPackCost { Disjoint, Specialized, General };

// A whole, statically shaped dispatch input can be copied into an owned grid.
// A second use can survive VTCM tiling as another observer of the compact copy.
static InputPackCost classifyInputPack(Value input, AffineMap map,
                                       unsigned rowLoop, bool enabled) {
  if (!enabled || !input.hasOneUse() ||
      !input.getDefiningOp<IREE::TensorExt::DispatchTensorLoadOp>())
    return InputPackCost::Disjoint;
  auto type = cast<RankedTensorType>(input.getType());
  if (!type.hasStaticShape() ||
      !(type.getRank() == 2 ||
        (type.getRank() == 3 && type.getDimSize(0) == 1)))
    return InputPackCost::Disjoint;
  auto shape = type.getShape().take_back(2);
  bool transpose = map.getResult(map.getNumResults() - 2) !=
                   getAffineDimExpr(rowLoop, input.getContext());
  int64_t rows = shape[transpose], cols = shape[!transpose];
  if (IREE::Hexagon::supportsHmxInPlaceShape(rows, cols, transpose, false))
    return InputPackCost::Specialized;
  if (IREE::Hexagon::supportsHmxInPlaceShape(rows, cols, transpose, true))
    return InputPackCost::General;
  return InputPackCost::Disjoint;
}

struct InputStoragePlan {
  int64_t bytes;
  unsigned generalPacks;
  std::array<bool, 2> share;
};

// Specialized panels can always reuse eligible staging. A general permutation
// costs extra kernel work: use the fewest such permutations that fit the
// budget, or the hard limit if this tile must exceed the soft budget.
static std::optional<InputStoragePlan>
selectInputStorage(int64_t disjointBytes, int64_t budget, int64_t limit,
                   const std::array<InputPackCost, 2> &costs,
                   const std::array<int64_t, 2> &savings) {
  InputStoragePlan plan{disjointBytes, 0, {}};
  std::array<int64_t, 2> generalSavings{};
  for (unsigned i = 0; i < costs.size(); ++i) {
    if (costs[i] == InputPackCost::Specialized && savings[i]) {
      plan.bytes -= savings[i];
      plan.share[i] = true;
    } else if (costs[i] == InputPackCost::General) {
      generalSavings[i] = savings[i];
    }
  }
  const int64_t minimum = plan.bytes - generalSavings[0] - generalSavings[1];
  if (minimum > limit)
    return std::nullopt;
  const int64_t target = minimum <= budget ? std::min(budget, limit) : limit;
  // Taking the larger saving first minimizes the number of general kernels.
  unsigned first = generalSavings[1] > generalSavings[0] ? 1 : 0;
  for (unsigned i : {first, 1u - first}) {
    if (plan.bytes <= target)
      break;
    plan.share[i] = true;
    plan.bytes -= generalSavings[i];
    ++plan.generalPacks;
  }
  return plan;
}

/// Returns VTCM tile sizes for an HMX matmul root, or std::nullopt if `op` is
/// not a contraction with one M, N and K dimension each and at most one batch
/// dimension, or if a loop has no upper bound in `loopUpperBounds`.
///
/// A dynamic loop is sized by its upper bound: M and N tiles are HMX-aligned
/// divisors of their upper bounds (a dynamic extent leaves a partial last
/// tile, which HMX pads) and K is staged whole. The tile with the least
/// DDR <-> VTCM traffic wins: an operand whose dimensions are all untiled is
/// the same in every iteration, so it is copied once and not double-buffered
/// (keeping M whole does this for the LHS). Footprints follow hexagon-mlir's
/// model, per operand the product of the tile extents its indexing map reads
/// times its element size. The footprint also counts what the HMX lowering
/// allocates in VTCM: with per-tile padding, a
/// packed grid can be many times its operand (32x for an 8x4 f16 operand).
///
/// The budget is the HMX budget (`hmxVTCMTileBudgetBytes`), for everything
/// this search counts; the HVX budget of other dispatches does not apply.
/// Tiles within the budget win over tiles that overrun it. A deep K can leave
/// no HMX-aligned tile within the budget, so overrunning it is allowed up to
/// a fixed factor, and never past the VTCM capacity: the budget is not the
/// VTCM size, and the runtime only runs a dispatch that declares more with
/// fewer others at the same time.
std::optional<SmallVector<int64_t>>
selectHmxTileSizes(const PlanningContext &context, linalg::LinalgOp op,
                   ArrayRef<int64_t> loopUpperBounds, bool requestDeferred,
                   VTCMPlan &plan) {
  // collect m and n dims
  FailureOr<linalg::ContractionDimensions> dimensions =
      linalg::inferContractionDims(op);
  if (failed(dimensions) || dimensions->m.size() != 1 ||
      dimensions->n.size() != 1 || dimensions->k.empty() ||
      dimensions->batch.size() > 1)
    return std::nullopt;
  SmallVector<int64_t> ranges(loopUpperBounds);
  if (llvm::any_of(ranges, ShapedType::isDynamic))
    return std::nullopt;

  unsigned m = dimensions->m.front();
  unsigned n = dimensions->n.front();
  // K is staged whole.
  int64_t k = 1;
  for (unsigned dim : dimensions->k)
    k *= ranges[dim];
  std::optional<unsigned> batch;
  if (!dimensions->batch.empty())
    batch = dimensions->batch.front();
  SmallVector<int64_t> tiles(ranges);
  // A batched unpack may target an interleaved destination (e.g. [M,B,N]).
  // The grid kernel requires disjoint destination batch spans.
  bool deferUnpack = requestDeferred && !batch;
  // Folding f32-to-f16 consumers may introduce a compact f16 unpack
  // destination before the epilogue. Its lifetime spans the deferred grid.
  // Reserve its upper bound here, even if forwarding later removes it.
  bool mayNeedUnpackDestination =
      deferUnpack &&
      cast<ShapedType>(op->getResult(0).getType()).getElementType().isF32() &&
      llvm::any_of(op->getResult(0).getUsers(), [](Operation *user) {
        return isa<linalg::GenericOp>(user);
      });

  // This search counts the second buffers per operand itself, so the HMX
  // budget is the total, not halved for double buffering.
  const bool doubleBuffering = context.options.doubleBuffering;
  const int64_t budgetBytes = context.options.hmxVTCMTileBudgetBytes;
  // if a double buffered tile does not fit HMX: allow overrun:
  // "steal" vtcm from other dispatches, since the HMX part is on the critical
  // path rt will manage vtcm and dont start other dispatches, if they dont fit
  constexpr int64_t kMaxBudgetOverrun = 2;
  const int64_t maxBytes = std::min(kMaxBudgetOverrun * budgetBytes,
                                    context.options.vtcmCapacityBytes);

  std::optional<SmallVector<int64_t>> best;
  std::tuple<bool, bool, bool, int64_t, int64_t, int64_t, unsigned> bestRank;
  SmallVector<std::pair<unsigned, MemRefType>> bestNonDMA;
  auto maps = op.getIndexingMapsArray();
  const std::array<InputPackCost, 2> packCosts = {
      classifyInputPack(op->getOperand(0), maps[0], m,
                        context.options.enableHmxInPlace),
      classifyInputPack(op->getOperand(1), maps[1], dimensions->k.front(),
                        context.options.enableHmxInPlace)};

  auto staticRanges = op.getStaticLoopRanges();
  auto strides = llvm::map_to_vector(
      op->getOperands(), [](Value v) { return getStagingStrides(v); });
  auto consumerStores = getConsumerStores(op);
  // A dynamic batch extent is sized by its upper bound like M and N, but a
  // partial batch tile cannot be padded, so it is tiled to 1.
  SmallVector<int64_t> batchTiles{1};
  if (batch && ShapedType::isStatic(op.getStaticLoopRanges()[*batch]))
    batchTiles = getDivisors(ranges[*batch]);
  for (int64_t batchTile : batchTiles) {
    if (batch)
      tiles[*batch] = batchTile;
    for (int64_t mTile : getHmxTileCandidates(ranges[m], context.target.hmxM)) {
      for (int64_t nTile :
           getHmxTileCandidates(ranges[n], context.target.hmxN)) {
        tiles[m] = mTile;
        tiles[n] = nTile;
        int64_t numTiles = 1;
        // collect metrict to compare against other tiles
        // num tiles
        for (auto [range, tile] : llvm::zip_equal(ranges, tiles))
          numTiles *= range / tile;
        std::array<int64_t, 2> sharedBytes{};
        int64_t vtcmBytes = 0, trafficBytes = 0;
        bool multipleDescriptors = false;
        SmallVector<std::pair<unsigned, MemRefType>> nonDMA;
        auto checkTransfer = [&](unsigned index,
                                 const StagingTransfer &transfer) {
          if (!transfer.supportsDMA())
            nonDMA.emplace_back(index, transfer.ddr);
          else
            multipleDescriptors |= transfer.needsMultipleDescriptors();
        };
        for (auto [i, store] : llvm::enumerate(consumerStores))
          checkTransfer(op->getNumOperands() + i,
                        getStagingTransfer(*store.destination, store.rootMap,
                                           store.strides, tiles, staticRanges,
                                           /*isOutput=*/true));
        for (auto &operand : op->getOpOperands()) {
          unsigned idx = operand.getOperandNumber();
          auto map = maps[idx];
          auto type = operand.get().getType();
          auto transfer =
              getStagingTransfer(operand, map, strides[idx], tiles,
                                 staticRanges, op.isDpsInit(&operand));
          checkTransfer(idx, transfer);
          int64_t bytes = *::mlir::hexagon::getElementSizeInBytes(type);
          for (AffineExpr expression : map.getResults()) {
            if (auto dim = dyn_cast<AffineDimExpr>(expression))
              bytes *= tiles[dim.getPosition()];
          }
          // The operand's tile is the same in every iteration if every
          // dimension it reads is untiled.
          bool invariant =
              llvm::all_of(map.getResults(), [&](AffineExpr expression) {
                auto dim = dyn_cast<AffineDimExpr>(expression);
                return !dim ||
                       tiles[dim.getPosition()] == ranges[dim.getPosition()];
              });
          // Only invariant inputs are guaranteed one staging slot. Keep
          // charging every DMA slot for varying operands and separate storage
          // for inner packs.
          // The DSP rounds each compact allocation separately. Copy traffic
          // uses the logical byte count; sharing eliminates a whole allocation
          // slot.
          int64_t slotBytes =
              llvm::alignTo(bytes, HEXAGON_DSP_VTCM_MIN_ALLOCATION_BYTES);
          if (idx < packCosts.size() && invariant)
            sharedBytes[idx] = slotBytes;
          // count invariant tiles only once
          vtcmBytes +=
              (doubleBuffering && !invariant) ? 2 * slotBytes : slotBytes;
          trafficBytes += invariant ? bytes : bytes * numTiles;
        }
        const int64_t mTiles = llvm::divideCeil(mTile, context.target.hmxM);
        const int64_t nTiles = llvm::divideCeil(nTile, context.target.hmxN);
        const int64_t kTiles = llvm::divideCeil(k, context.target.hmxK);
        const int64_t stripBytes = kTiles * context.target.hmxTileBytes;
        int64_t readoutTiles = deferUnpack ? mTiles * nTiles : 1;
        int64_t readoutBytes = readoutTiles * context.target.hmxTileBytes;
        if (mayNeedUnpackDestination && readoutTiles > 1)
          readoutBytes += llvm::alignTo(mTile * nTile * 2,
                                        HEXAGON_DSP_VTCM_MIN_ALLOCATION_BYTES);
        for (bool innerA : {false, true}) {
          for (bool innerB : {false, true}) {
            int64_t aGrid = innerA ? 1 : batchTile * mTiles;
            int64_t bGrid = innerB ? 1 : batchTile * nTiles;
            int64_t bytes = vtcmBytes + (aGrid + bGrid) * stripBytes +
                            readoutBytes + context.target.hmxConfigBytes;
            auto storage = selectInputStorage(
                bytes, budgetBytes, maxBytes, packCosts,
                {innerA ? 0 : sharedBytes[0], innerB ? 0 : sharedBytes[1]});
            if (!storage)
              continue;
            // Each inner pack produces one strip per output tile. An outer
            // pack shares all its strips across the other output dimension;
            // a fully invariant operand can also move outside the VTCM loop.
            bool wholeBatch = !batch || batchTile == ranges[*batch];
            int64_t aPacks =
                innerA
                    ? numTiles * batchTile * mTiles * nTiles
                    : aGrid *
                          ((wholeBatch && mTile == ranges[m]) ? 1 : numTiles);
            int64_t bPacks =
                innerB
                    ? numTiles * batchTile * mTiles * nTiles
                    : bGrid *
                          ((wholeBatch && nTile == ranges[n]) ? 1 : numTiles);
            auto rank =
                std::make_tuple(!nonDMA.empty(), storage->bytes > budgetBytes,
                                multipleDescriptors,
                                trafficBytes + (aPacks + bPacks) * stripBytes,
                                numTiles, -nTile, storage->generalPacks);
            if (best && rank >= bestRank)
              continue;
            best = tiles;
            bestRank = rank;
            bestNonDMA = nonDMA;
            plan.stageAndPack.clear();
            if (storage->share[0])
              plan.stageAndPack.push_back(0);
            if (storage->share[1])
              plan.stageAndPack.push_back(1);
            plan.unpackAfterHmx = deferUnpack && readoutTiles > 1;
            plan.packAtHmx.clear();
            if (innerA)
              plan.packAtHmx.push_back(0);
            if (innerB)
              plan.packAtHmx.push_back(1);
          }
        }
      }
    }
  }
  if (!best && deferUnpack) {
    // The full output grid may not fit even when a single readout tile
    // and fused operand packs fit. Try that schedule before generic tiling.
    return selectHmxTileSizes(context, op, loopUpperBounds,
                              /*requestDeferred=*/false, plan);
  }
  if (best && !bestNonDMA.empty()) {
    auto diag = op.emitWarning() << "no all-DMA HMX staging tile; selected [";
    llvm::interleaveComma(*best, diag);
    diag << "] with budget " << budgetBytes << " bytes and capacity "
         << context.options.vtcmCapacityBytes << " bytes; K is staged whole";
    for (auto [index, slab] : bestNonDMA) {
      if (index < op->getNumOperands())
        diag << "; operand " << index;
      else
        diag << "; fused result " << index - op->getNumOperands();
      diag << " DDR slab " << slab;
    }
    diag << "; DMA requires static contiguous or 2-D strided transfers; "
            "native 2-D stride and width are limited to 65535 bytes; "
            "noncontiguous fallback uses scalar memrefCopy on the DSP";
  }
  return best;
}

} // namespace

LogicalResult planVTCMTiling(const PlanningContext &context,
                             const DispatchShape &dispatchShape,
                             const PipelineContract &contract,
                             DispatchStrategy &strategy) {
  if (contract.vtcmRequirement == VTCMRequirement::Unsupported)
    return success();

  auto linalgOp = dyn_cast_or_null<linalg::LinalgOp>(dispatchShape.root);
  if (!linalgOp || !linalgOp.hasPureTensorSemantics()) {
    return handleUnavailableVTCM(
        context, dispatchShape, contract,
        "selected Hexagon pipeline requires a tensor-semantics root for VTCM "
        "tiling",
        "root is not a tensor-semantics Linalg operation");
  }
  // Dynamic loops are sized by their upper bounds, both to check that a
  // reduction staged whole fits and to search the tiles of the others.
  SmallVector<int64_t> loopUpperBounds = getLoopUpperBounds(linalgOp);
  if (contract.hmx != LoopTilingScope::Unused &&
      llvm::is_contained(loopUpperBounds, 0))
    return linalgOp.emitError("HMX matmul requires positive iteration bounds");
  if (std::optional<StringRef> reason =
          getUnboundedFootprintReason(linalgOp, loopUpperBounds)) {
    return handleUnavailableVTCM(
        context, dispatchShape, contract,
        Twine("failed to derive required VTCM tile sizes: ") + *reason,
        *reason);
  }
  // HMX matmuls get HMX-aligned tiles from this stage. Otherwise the VTCM
  // layout policy remains owned by the Hexagon lowering utility, searching
  // within the tile budget from the planning options; this planning stage only
  // restricts it to tiles the VTCM tiling pass can realize, and records the
  // result in the dispatch plan.
  std::optional<SmallVector<int64_t>> tileSizes;
  VTCMPlan vtcm;
  if (contract.hmx != LoopTilingScope::Unused)
    tileSizes = selectHmxTileSizes(context, linalgOp, loopUpperBounds,
                                   context.options.deferHmxUnpack, vtcm);
  if (!tileSizes)
    tileSizes = determineStagedTileSizes(context, linalgOp, loopUpperBounds);
  if (!tileSizes) {
    return handleUnavailableVTCM(
        context, dispatchShape, contract,
        "failed to derive required VTCM tile sizes: the root does not fit in "
        "VTCM with its reduction dimensions staged whole",
        "root does not fit with its reduction dimensions staged whole");
  }

  if (contract.hmx != LoopTilingScope::Unused &&
      failed(getHmxMatmulTile(linalgOp, *tileSizes)))
    return failure();

  for (int64_t tile : *tileSizes)
    vtcm.tileSizes.push_back(TileDecision{tile});
  strategy.rootTiling.vtcm = std::move(vtcm);

  if (failed(suppressCacheTiling(context, dispatchShape, strategy)))
    return failure();

  const OpShape *rootShape = findOpShape(dispatchShape, dispatchShape.root);
  if (!rootShape)
    return failure();
  context.trace.recordTilePlan(
      DecisionStage::Resource, DecisionKind::Selected, rootShape->ordinal,
      dispatchShape.root->getName().getStringRef(), "root VTCM tile",
      strategy.rootTiling.vtcm->tileSizes);
  return success();
}

} // namespace mlir::iree_compiler::hexagon::codegen::planning
