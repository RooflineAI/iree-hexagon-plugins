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

#include "hexagon/CodeGen/DMAShape.h"
#include "hexagon/Common/Common.h"
#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "hexagon/Conversion/LinalgToLLVM/VTCMTilingOptions.h"
#include "hexagon/dsp/rt/vtcm_allocation.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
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
  // The other inputs of the consumer, e.g. the scales of a quantized result,
  // with their maps from the root's loops.
  SmallVector<std::pair<unsigned, AffineMap>> otherInputs;
};

static FailureOr<SmallVector<ConsumerStore>>
getConsumerStores(linalg::LinalgOp root) {
  SmallVector<ConsumerStore> stores;
  AffineMap rootOutput = root.getMatchingIndexingMap(root.getDpsInitOperand(0));
  for (OpOperand &use : root->getResult(0).getUses()) {
    auto user = dyn_cast<linalg::LinalgOp>(use.getOwner());
    // TODO: Count the consumers of an f16 root that have several inputs too.
    if (!user || (user.getNumDpsInputs() != 1 && !isHmxS8Contraction(root)) ||
        user.getNumDpsInits() != 1 || user.isDpsInit(&use) ||
        user.getNumParallelLoops() != user.getNumLoops())
      continue;
    OpOperand *dest = user.getDpsInitOperand(0);
    AffineMap input = user.getMatchingIndexingMap(&use);
    AffineMap output = user.getMatchingIndexingMap(dest);
    if (!input.isPermutation() || !output.isPermutation())
      continue;
    AffineMap toRoot = inversePermutation(input).compose(rootOutput);
    AffineMap map = output.compose(toRoot);
    for (Operation *sink : user->getResult(0).getUsers()) {
      auto store = dyn_cast<IREE::TensorExt::DispatchTensorStoreOp>(sink);
      if (!store && !sink->hasTrait<OpTrait::ReturnLike>())
        continue;
      ConsumerStore consumer{
          dest, map, getStagingStrides(dest->get(), store), {}};
      for (OpOperand *other : user.getDpsInputOperands()) {
        if (other == &use)
          continue;
        Type type = other->get().getType();
        auto bytes = ::mlir::hexagon::getElementSizeInBytes(type);
        if (!bytes)
          return user.emitError(
                     "cannot size fused HMX consumer input for VTCM: ")
                 << type;
        consumer.otherInputs.emplace_back(
            *bytes, user.getMatchingIndexingMap(other).compose(toRoot));
      }
      stores.push_back(std::move(consumer));
    }
  }
  return stores;
}

struct StagingTransfer {
  MemRefType ddr;
  MemRefType vtcm;
  bool isOutput;
  // Whether the copy can become a DMA. With dynamic strides, that can depend on
  // a check at run time. Copies that never become a DMA rank a tile lower.
  bool supportsDMA() const {
    using ::mlir::hexagon::classifyCopyToDMA;
    return (isOutput ? classifyCopyToDMA(vtcm, ddr)
                     : classifyCopyToDMA(ddr, vtcm)) !=
           ::mlir::hexagon::CopyToDMA::Never;
  }
  // The lowering loops over non-unit outer dimensions when the DDR view is not
  // contiguous. Oversize 2-D descriptors are split into several queued
  // transfers. UserDMA::copy2D returns the last one's token. Descriptor
  // allocation can wait when the ring is full. Dynamic sizes or strides may
  // need several descriptors, so they count as if they do.
  bool needsMultipleDescriptors() const {
    if (::mlir::hexagon::isContiguousMemrefType(ddr))
      return false;
    SmallVector<int64_t> strides = ddr.getStridesAndOffset().first;
    if (!ddr.hasStaticShape() || llvm::any_of(strides, ShapedType::isDynamic))
      return true;
    const int64_t rank = ddr.getRank();
    const int64_t elementBytes = ddr.getElementTypeBitWidth() / 8;
    return llvm::any_of(ddr.getShape().drop_back(2),
                        [](int64_t dim) { return dim > 1; }) ||
           ddr.getDimSize(rank - 1) > UINT16_MAX / elementBytes ||
           strides[rank - 2] > UINT16_MAX / elementBytes ||
           ddr.getDimSize(rank - 2) > UINT16_MAX;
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

// A root stored directly to DDR uses the strides of the store target. A
// fused or multiply-used result may have a different staging layout.
static IREE::TensorExt::DispatchTensorStoreOp getDirectStore(Value result) {
  if (!result.hasOneUse())
    return {};
  return dyn_cast<IREE::TensorExt::DispatchTensorStoreOp>(
      *result.getUsers().begin());
}

// A type-changing epilogue stores a separately typed tile. The producer
// remains a single intermediate unless unpack can forward the store.
static std::optional<unsigned>
getConsumerElementBytes(linalg::LinalgOp op, ArrayRef<ConsumerStore> stores) {
  Value product = op->getResult(0);
  if (stores.size() != 1 || !product.hasOneUse())
    return std::nullopt;
  OpOperand *dest = stores.front().destination;
  auto sourceType = cast<ShapedType>(product.getType());
  auto destType = cast<ShapedType>(dest->get().getType());
  if (sourceType.getElementType() == destType.getElementType() ||
      !getDirectStore(dest->getOwner()->getResult(0)))
    return std::nullopt;
  return ::mlir::hexagon::getElementSizeInBytes(destType);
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

// VTCM tiling creates a compact destination for a direct store. If the
// consumer is a foldable truncation, unpack writes that destination directly.
static bool forwardsNarrowStore(linalg::LinalgOp op,
                                ArrayRef<ConsumerStore> stores) {
  if (!getConsumerElementBytes(op, stores) || !isHmxLowerableMatmul(op))
    return false;
  auto fill = op.getDpsInitOperand(0)->get().getDefiningOp<linalg::FillOp>();
  FloatAttr init;
  return fill && fill->hasOneUse() &&
         matchPattern(fill.getInputs().front(), m_Constant(&init)) &&
         init.getValue().isPosZero() &&
         getHmxTruncatingCopyMap(dyn_cast<linalg::GenericOp>(
             stores.front().destination->getOwner()));
}

struct HmxTileStaging {
  std::array<int64_t, 2> invariantInputBytes{};
  HmxVTCMEstimate estimate;
  int64_t numTiles = 1;
  int64_t trafficBytes = 0;
  bool multipleDescriptors = false;
  SmallVector<std::pair<unsigned, MemRefType>> nonDMA;

  void recordTransfer(unsigned index, const StagingTransfer &transfer) {
    if (!transfer.supportsDMA())
      nonDMA.emplace_back(index, transfer.ddr);
    else
      multipleDescriptors |= transfer.needsMultipleDescriptors();
  }
};

// VTCM tiling builds its loops in root iteration order. A direct load is
// hoisted until the innermost tiled coordinate used by its slice. A final
// store stays in the innermost loop that contributes to its output.
static int getStagingLoop(AffineMap map, ArrayRef<int64_t> tiles,
                          ArrayRef<int64_t> ranges) {
  int loop = -1;
  for (AffineExpr expr : map.getResults()) {
    if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
      unsigned pos = dim.getPosition();
      if (tiles[pos] != ranges[pos])
        loop = std::max(loop, static_cast<int>(pos));
    }
  }
  return loop;
}

struct StagingLoops {
  // The DMA pipeliner skips a loop and its enclosing loops when a
  // synchronous copy would remain.
  // TODO: Explore prefetching the next input tile during HMX compute when
  // the output store needs multiple DMA descriptors. If lowering supports
  // that schedule, count a second slot here for the prefetched input.
  int innermostSynchronous = -1;
  int innermostLoad = -1;

  void record(int loop, const StagingTransfer &transfer) {
    if (loop < 0)
      return;
    if (!transfer.isOutput)
      innermostLoad = std::max(innermostLoad, loop);
    // Dynamic bounds/strides and rank-reducing unit dimensions can change
    // the descriptor seen after bufferization. Keep the reservation then.
    if (!transfer.ddr.hasStaticShape() ||
        llvm::is_contained(transfer.ddr.getShape(), 1) ||
        llvm::any_of(transfer.ddr.getStridesAndOffset().first,
                     ShapedType::isDynamic))
      return;
    if (!getSingleDMAShape(transfer.ddr, transfer.vtcm, transfer.vtcm))
      innermostSynchronous = std::max(innermostSynchronous, loop);
  }

  int64_t slots(int loop, const PlanningOptions &options) const {
    if (!options.doubleBuffering || loop < 0 || loop <= innermostSynchronous ||
        (!options.doubleBufferOuterTileLoops && loop < innermostLoad))
      return 1;
    return 2;
  }
};

// Gather the root's maps, strides and consumer stores once for the tile search.
struct HmxStagingModel {
  HmxStagingModel(linalg::LinalgOp op, ArrayRef<ConsumerStore> stores)
      : op(op), maps(op.getIndexingMapsArray()),
        staticRanges(op.getStaticLoopRanges()),
        strides(llvm::map_to_vector(
            op->getOperands(), [](Value v) { return getStagingStrides(v); })),
        consumerStores(stores),
        consumerElementBytes(getConsumerElementBytes(op, consumerStores)),
        forwardsReadout(forwardsNarrowStore(op, consumerStores)),
        directCopies(op->getNumOperands()) {
    for (OpOperand *input : op.getDpsInputOperands())
      if (input->get().getDefiningOp<IREE::TensorExt::DispatchTensorLoadOp>())
        directCopies.set(input->getOperandNumber());
    if (auto directStore = getDirectStore(op->getResult(0))) {
      OpOperand *init = op.getDpsInitOperand(0);
      directCopies.set(init->getOperandNumber());
      strides[init->getOperandNumber()] =
          getStagingStrides(init->get(), directStore);
    }
  }

  StagingLoops analyzeTransfers(ArrayRef<int64_t> tiles,
                                ArrayRef<int64_t> ranges,
                                ArrayRef<int> operandLoops,
                                HmxTileStaging &cost);
  HmxTileStaging costTile(ArrayRef<int64_t> tiles, ArrayRef<int64_t> ranges,
                          const PlanningOptions &options);

  linalg::LinalgOp op;
  SmallVector<AffineMap> maps;
  SmallVector<int64_t> staticRanges;
  SmallVector<SmallVector<int64_t>> strides;
  ArrayRef<ConsumerStore> consumerStores;
  std::optional<unsigned> consumerElementBytes;
  bool forwardsReadout;
  llvm::SmallBitVector directCopies;
};

StagingLoops HmxStagingModel::analyzeTransfers(ArrayRef<int64_t> tiles,
                                               ArrayRef<int64_t> ranges,
                                               ArrayRef<int> operandLoops,
                                               HmxTileStaging &cost) {
  StagingLoops loops;
  // Only actual DDR copies can block other transfers. In particular a fill
  // or an intermediate produced by fusion is not an input DMA.
  bool staticNest = llvm::none_of(staticRanges, ShapedType::isDynamic);
  for (auto [i, store] : llvm::enumerate(consumerStores)) {
    auto transfer =
        getStagingTransfer(*store.destination, store.rootMap, store.strides,
                           tiles, staticRanges, true);
    cost.recordTransfer(op->getNumOperands() + i, transfer);
    if (staticNest && consumerElementBytes)
      loops.record(getStagingLoop(store.rootMap, tiles, ranges), transfer);
  }
  for (auto &operand : op->getOpOperands()) {
    unsigned idx = operand.getOperandNumber();
    auto transfer = getStagingTransfer(operand, maps[idx], strides[idx], tiles,
                                       staticRanges, op.isDpsInit(&operand));
    cost.recordTransfer(idx, transfer);
    if (staticNest && directCopies.test(idx))
      loops.record(operandLoops[idx], transfer);
  }
  return loops;
}

HmxTileStaging HmxStagingModel::costTile(ArrayRef<int64_t> tiles,
                                         ArrayRef<int64_t> ranges,
                                         const PlanningOptions &options) {
  HmxTileStaging cost;
  for (auto [range, tile] : llvm::zip_equal(ranges, tiles))
    cost.numTiles *= range / tile;
  auto operandLoops = llvm::map_to_vector(
      maps, [&](AffineMap map) { return getStagingLoop(map, tiles, ranges); });
  const int innermostLoop = *llvm::max_element(operandLoops);
  StagingLoops loops = analyzeTransfers(tiles, ranges, operandLoops, cost);
  auto countElements = [&](AffineMap map) {
    int64_t elements = 1;
    for (AffineExpr expr : map.getResults()) {
      if (auto dim = dyn_cast<AffineDimExpr>(expr))
        elements *= tiles[dim.getPosition()];
    }
    return elements;
  };
  for (auto &operand : op->getOpOperands()) {
    unsigned idx = operand.getOperandNumber();
    auto map = maps[idx];
    auto type = operand.get().getType();
    int64_t elements = countElements(map);
    int64_t bytes = elements * *::mlir::hexagon::getElementSizeInBytes(type);
    int loop = operandLoops[idx];
    // For a fused producer the indexing map alone does not establish where
    // its staging copy lands. Budget for the innermost possible loop.
    int possibleLoop =
        loop >= 0 && !directCopies.test(idx) ? innermostLoop : loop;
    int64_t slots = loops.slots(possibleLoop, options);
    if (consumerElementBytes && op.isDpsInit(&operand)) {
      // The input and output indexing maps of this consumer are
      // permutations, so both tile views have the same element count.
      int64_t consumerBytes =
          llvm::alignTo(elements * *consumerElementBytes,
                        HEXAGON_DSP_VTCM_MIN_ALLOCATION_BYTES);
      cost.estimate.consumerOutput = {consumerBytes, slots};
      slots = forwardsReadout ? 0 : 1;
    }
    int64_t slotBytes =
        llvm::alignTo(bytes, HEXAGON_DSP_VTCM_MIN_ALLOCATION_BYTES);
    cost.estimate.staged.push_back({slotBytes, slots});
    if (idx < cost.invariantInputBytes.size() && loop < 0)
      cost.invariantInputBytes[idx] = slotBytes;
    cost.trafficBytes += loop < 0 ? bytes : bytes * cost.numTiles;
  }
  for (const ConsumerStore &store : consumerStores) {
    for (auto [elementBytes, map] : store.otherInputs) {
      int64_t bytes = llvm::alignTo(countElements(map) * elementBytes,
                                    HEXAGON_DSP_VTCM_MIN_ALLOCATION_BYTES);
      cost.estimate.staged.push_back(
          {bytes, loops.slots(getStagingLoop(map, tiles, ranges), options)});
    }
  }

  return cost;
}

using HmxTileRank =
    std::tuple<bool, bool, bool, int64_t, int64_t, int64_t, unsigned>;
struct HmxTileChoice {
  SmallVector<int64_t> tiles;
  HmxTileRank rank;
  HmxVTCMEstimate estimate;
  SmallVector<std::pair<unsigned, MemRefType>> nonDMA;
  std::array<bool, 2> shared;
  bool innerA;
  bool innerB;
};

struct HmxTileSearch {
  ArrayRef<int64_t> ranges;
  unsigned m, n;
  std::optional<unsigned> batch;
  // M and N of one output tile.
  int64_t hmxM, hmxN;
  // Bytes of the packed tiles of A and B that one output tile reads.
  int64_t stripBytesA, stripBytesB;
  int64_t readoutBytes, configBytes;
  int64_t budgetBytes, maxBytes;
  std::array<InputPackCost, 2> packCosts;
  std::optional<HmxTileChoice> best;

  void considerPackPlacements(ArrayRef<int64_t> tiles, HmxTileStaging staging) {
    const int64_t batchTile = batch ? tiles[*batch] : 1;
    const int64_t mTiles = llvm::divideCeil(tiles[m], hmxM);
    const int64_t nTiles = llvm::divideCeil(tiles[n], hmxN);
    const bool wholeBatch = !batch || batchTile == ranges[*batch];
    const int64_t innerPacks = staging.numTiles * batchTile * mTiles * nTiles;
    const int64_t aGridUses =
        wholeBatch && tiles[m] == ranges[m] ? 1 : staging.numTiles;
    const int64_t bGridUses =
        wholeBatch && tiles[n] == ranges[n] ? 1 : staging.numTiles;
    auto &estimate = staging.estimate;
    estimate.readout = readoutBytes;
    estimate.config = configBytes;
    for (bool innerA : {false, true}) {
      for (bool innerB : {false, true}) {
        int64_t aGrid = innerA ? 1 : batchTile * mTiles;
        int64_t bGrid = innerB ? 1 : batchTile * nTiles;
        estimate.packedA = aGrid * stripBytesA;
        estimate.packedB = bGrid * stripBytesB;
        auto storage = selectInputStorage(
            estimate.totalBytes(), budgetBytes, maxBytes, packCosts,
            {innerA ? 0 : staging.invariantInputBytes[0],
             innerB ? 0 : staging.invariantInputBytes[1]});
        if (!storage)
          continue;
        // An inner pack runs per output tile. An outer pack reuses its grid
        // across the other output dimension, and across VTCM tiles if
        // invariant.
        int64_t aPacks = innerA ? innerPacks : aGrid * aGridUses;
        int64_t bPacks = innerB ? innerPacks : bGrid * bGridUses;
        HmxTileRank rank{!staging.nonDMA.empty(),
                         storage->bytes > budgetBytes,
                         staging.multipleDescriptors,
                         staging.trafficBytes + aPacks * stripBytesA +
                             bPacks * stripBytesB,
                         staging.numTiles,
                         -tiles[n],
                         storage->generalPacks};
        // Keep the first placement on a tie (outer packs are visited first).
        if (!best || rank < best->rank) {
          best = HmxTileChoice{
              llvm::to_vector(tiles), rank,   estimate, staging.nonDMA,
              storage->share,         innerA, innerB};
          for (unsigned i = 0; i < storage->share.size(); ++i)
            if (storage->share[i])
              best->estimate.staged[i].buffers = 0;
        }
      }
    }
  }
};

static void warnNonDMA(linalg::LinalgOp op, const HmxTileChoice &choice,
                       const PlanningOptions &options) {
  auto diag = op.emitWarning() << "no all-DMA HMX staging tile; selected [";
  llvm::interleaveComma(choice.tiles, diag);
  diag << "] with budget " << options.hmxVTCMTileBudgetBytes
       << " bytes and capacity " << options.vtcmCapacityBytes
       << " bytes; K is staged whole";
  for (auto [index, slab] : choice.nonDMA) {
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

/// Search batch/M/N tile sizes with K staged whole. Within the hard limit,
/// prefer all-DMA candidates, then candidates within the HMX budget, then
/// single-descriptor transfers, then less staging and packing traffic.
std::optional<SmallVector<int64_t>>
selectHmxTileSizes(const PlanningContext &context, linalg::LinalgOp op,
                   ArrayRef<ConsumerStore> stores, ArrayRef<int64_t> ranges,
                   VTCMPlan &plan) {
  FailureOr<linalg::ContractionDimensions> dimensions =
      linalg::inferContractionDims(op);
  if (failed(dimensions) || dimensions->m.size() != 1 ||
      dimensions->n.size() != 1 || dimensions->k.empty() ||
      dimensions->batch.size() > 1 ||
      llvm::any_of(ranges, ShapedType::isDynamic))
    return std::nullopt;

  unsigned m = dimensions->m.front(), n = dimensions->n.front();
  int64_t k = 1;
  for (unsigned dim : dimensions->k)
    k *= ranges[dim];
  const auto &target = context.target;
  const bool isS8 = isHmxS8Contraction(op);
  const int64_t hmxM = isS8 ? target.hmxS8M : target.hmxM;
  const int64_t kTiles = llvm::divideCeil(k, target.hmxK);
  // An i8 weight grid has one more row of tiles, which holds the read-out
  // configuration, so there is no separate config buffer.
  const int64_t stripBytesA = kTiles * target.hmxTileBytes;
  const int64_t stripBytesB = isS8 ? (kTiles + 1) * target.hmxS8WeightTileBytes
                                   : kTiles * target.hmxTileBytes;
  const int64_t budget = context.options.hmxVTCMTileBudgetBytes;
  // Reserve headroom for concurrent dispatches when possible. A deep K can
  // require an over-budget tile, but the device capacity is a hard limit.
  constexpr int64_t kMaxBudgetOverrun = 2;
  const int64_t maxBytes =
      std::min(kMaxBudgetOverrun * budget, context.options.vtcmCapacityBytes);
  HmxStagingModel staging(op, stores);
  std::optional<unsigned> batch;
  SmallVector<int64_t> batchTiles{1};
  if (!dimensions->batch.empty()) {
    batch = dimensions->batch.front();
    // A dynamic batch is bounded but cannot pad a partial batch tile.
    if (ShapedType::isStatic(staging.staticRanges[*batch]))
      batchTiles = getDivisors(ranges[*batch]);
  }
  // The in-place pack kernels are f16 only.
  const bool packInPlace = context.options.enableHmxInPlace && !isS8;
  std::array<InputPackCost, 2> packCosts{
      classifyInputPack(op->getOperand(0), staging.maps[0], m, packInPlace),
      classifyInputPack(op->getOperand(1), staging.maps[1],
                        dimensions->k.front(), packInPlace)};
  HmxTileSearch search{ranges,
                       m,
                       n,
                       batch,
                       hmxM,
                       target.hmxN,
                       stripBytesA,
                       stripBytesB,
                       isS8 ? target.hmxS32ReadoutTileBytes
                            : target.hmxTileBytes,
                       isS8 ? 0 : target.hmxConfigBytes,
                       budget,
                       maxBytes,
                       packCosts,
                       std::nullopt};
  auto mCandidates = getHmxTileCandidates(ranges[m], hmxM);
  auto nCandidates = getHmxTileCandidates(ranges[n], target.hmxN);
  SmallVector<int64_t> tiles(ranges);
  for (int64_t batchTile : batchTiles) {
    if (batch)
      tiles[*batch] = batchTile;
    for (int64_t mTile : mCandidates) {
      tiles[m] = mTile;
      for (int64_t nTile : nCandidates) {
        tiles[n] = nTile;
        search.considerPackPlacements(
            tiles, staging.costTile(tiles, ranges, context.options));
      }
    }
  }
  if (!search.best)
    return std::nullopt;

  HmxTileChoice &choice = *search.best;
  plan.packInStagingBuffer.clear();
  for (auto [i, shared] : llvm::enumerate(choice.shared))
    if (shared)
      plan.packInStagingBuffer.push_back(i);
  plan.packAtHmx.clear();
  if (choice.innerA)
    plan.packAtHmx.push_back(0);
  if (choice.innerB)
    plan.packAtHmx.push_back(1);
  context.trace.recordHmxVTCMEstimate(
      op->getParentOfType<FunctionOpInterface>().getName(), choice.tiles,
      choice.estimate, budget);
  if (!choice.nonDMA.empty())
    warnNonDMA(op, choice, context.options);
  return std::move(choice.tiles);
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
  if (contract.hmx != LoopTilingScope::Unused) {
    auto stores = getConsumerStores(linalgOp);
    if (failed(stores))
      return failure();
    tileSizes =
        selectHmxTileSizes(context, linalgOp, *stores, loopUpperBounds, vtcm);
  }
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
