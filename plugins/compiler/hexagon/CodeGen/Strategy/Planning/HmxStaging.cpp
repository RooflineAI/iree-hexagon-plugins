// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "HmxStaging.h"

#include "Strategies/Strategy.h"
#include "Strategies/StrategySupport.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"

#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/IR/Matchers.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::iree_compiler::hexagon::codegen::planning {

FailureOr<HmxStaging> HmxStaging::get(const PlanningContext &context,
                                      linalg::LinalgOp root,
                                      ArrayRef<int64_t> bounds) {
  FailureOr<linalg::ContractionDimensions> dims =
      linalg::inferContractionDims(root);
  if (failed(dims) || dims->m.size() != 1 || dims->n.size() != 1 ||
      dims->k.empty() || dims->batch.size() > 1)
    return failure();
  int64_t k = 1;
  for (unsigned dim : dims->k) {
    if (ShapedType::isDynamic(bounds[dim]))
      return failure();
    k *= bounds[dim];
  }
  std::optional<unsigned> batch;
  if (!dims->batch.empty())
    batch = dims->batch.front();
  const TargetInfo &target = context.target;
  HmxStaging staging(context, root, bounds, dims->m.front(), dims->n.front(),
                     batch,
                     llvm::divideCeil(k, target.hmxK) * target.hmxTileBytes);
  return staging;
}

namespace {

// Dispatch-wide VTCM tiling also stages the final result of a fused
// elementwise consumer. Its matrix axes can have different physical strides
// from the intermediate matmul, as with a [B,M,N] to [M,B,N] readout.
template <typename ConsumerStore>
SmallVector<ConsumerStore> getConsumerStores(linalg::LinalgOp root) {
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

} // namespace

HmxStaging::HmxStaging(const PlanningContext &context, linalg::LinalgOp root,
                       ArrayRef<int64_t> bounds, unsigned m, unsigned n,
                       std::optional<unsigned> batch, int64_t stripBytes)
    : context(context), root(root), bounds(bounds), m(m), n(n), batch(batch),
      stripBytes(stripBytes),
      consumerStores(getConsumerStores<ConsumerStore>(root)) {
  // A whole, statically shaped dispatch input can be copied into an owned
  // grid. A second use can survive VTCM tiling as another observer of the
  // compact copy.
  auto classify = [&](OpOperand *input, unsigned rowLoop) {
    Value value = input->get();
    if (!context.options.enableHmxInPlace || !value.hasOneUse() ||
        !value.getDefiningOp<IREE::TensorExt::DispatchTensorLoadOp>())
      return PackCost::Disjoint;
    auto type = cast<RankedTensorType>(value.getType());
    if (!type.hasStaticShape() ||
        !(type.getRank() == 2 ||
          (type.getRank() == 3 && type.getDimSize(0) == 1)))
      return PackCost::Disjoint;
    AffineMap map = root.getMatchingIndexingMap(input);
    auto shape = type.getShape().take_back(2);
    bool transpose = map.getResult(map.getNumResults() - 2) !=
                     getAffineDimExpr(rowLoop, value.getContext());
    int64_t rows = shape[transpose], cols = shape[!transpose];
    if (IREE::Hexagon::supportsHmxInPlaceShape(rows, cols, transpose, false))
      return PackCost::Specialized;
    if (IREE::Hexagon::supportsHmxInPlaceShape(rows, cols, transpose, true))
      return PackCost::General;
    return PackCost::Disjoint;
  };
  FailureOr<linalg::ContractionDimensions> dims =
      linalg::inferContractionDims(root);
  packCosts = {classify(root.getDpsInputOperand(0), m),
               classify(root.getDpsInputOperand(1), dims->k.front())};

  // A type-changing epilogue stores a separately typed tile. The accumulator
  // remains a single intermediate unless unpack can forward the store.
  Value product = root->getResult(0);
  if (consumerStores.size() != 1 || !product.hasOneUse())
    return;
  OpOperand *dest = consumerStores.front().destination;
  auto sourceType = cast<ShapedType>(product.getType());
  auto destType = cast<ShapedType>(dest->get().getType());
  if (sourceType.getElementType() == destType.getElementType() ||
      !getDirectStore(dest->getOwner()->getResult(0)))
    return;
  consumerElementBytes = ::mlir::hexagon::getElementSizeInBytes(destType);
  // If the epilogue is a foldable truncation, unpack writes the compact
  // destination VTCM tiling creates for the store directly.
  auto fill = root.getDpsInitOperand(0)->get().getDefiningOp<linalg::FillOp>();
  FloatAttr init;
  forwardsReadout =
      isHmxLowerableMatmul(root) && fill && fill->hasOneUse() &&
      matchPattern(fill.getInputs().front(), m_Constant(&init)) &&
      init.getValue().isPosZero() &&
      getHmxTruncatingCopyMap(dyn_cast<linalg::GenericOp>(dest->getOwner()));
}

void HmxStaging::adjustUses(SmallVector<StagedUse> &uses) const {
  linalg::LinalgOp root = this->root;
  OpOperand *accumulator = root.getDpsInitOperand(0);
  bool permutationEpilogue = !consumerStores.empty() && !consumerElementBytes;
  for (StagedUse &use : uses) {
    // HMX starts the accumulator from the fill's value.
    if (use.rootFill)
      use.dropped = true;
    if (use.operand == accumulator) {
      if (consumerElementBytes) {
        use.kind = StagedUseKind::Scratch;
        use.fixedBuffers = forwardsReadout ? 0 : 1;
      } else if (permutationEpilogue) {
        const ConsumerStore &store = consumerStores.front();
        use.kind = StagedUseKind::Store;
        use.map = store.rootMap;
        use.strides = store.strides;
      }
    }
    if (permutationEpilogue &&
        llvm::any_of(consumerStores, [&](const ConsumerStore &store) {
          return store.destination == use.operand;
        }))
      use.dropped = true;
  }
}

SmallVector<int64_t> HmxStaging::getHmxTiles() const {
  SmallVector<int64_t> tiles(bounds.size(), 0);
  tiles[m] = context.target.hmxM;
  tiles[n] = context.target.hmxN;
  return tiles;
}

SmallVector<HmxPlacement>
HmxStaging::getPlacements(ArrayRef<int64_t> tiles, const StagingModel &model,
                          const StagingEstimate &estimate, int64_t budget,
                          int64_t limit) const {
  linalg::LinalgOp root = this->root;
  const TargetInfo &target = context.target;
  const int64_t batchTile = batch ? tiles[*batch] : 1;
  const int64_t mTiles = llvm::divideCeil(tiles[m], target.hmxM);
  const int64_t nTiles = llvm::divideCeil(tiles[n], target.hmxN);
  const bool wholeBatch = !batch || batchTile >= bounds[*batch];
  const int64_t innerPacks = saturatingMul(
      saturatingMul(estimate.numTiles, batchTile), mTiles * nTiles);
  const int64_t aGridUses =
      wholeBatch && tiles[m] >= bounds[m] ? 1 : estimate.numTiles;
  const int64_t bGridUses =
      wholeBatch && tiles[n] >= bounds[n] ? 1 : estimate.numTiles;

  // An input staged once, outside of the tile loops, can be packed in its
  // staging buffer, saving that buffer.
  std::array<std::optional<unsigned>, 2> invariantBuffer;
  for (auto [index, buffer] : llvm::enumerate(estimate.buffers)) {
    if (buffer.use < 0 || buffer.loop >= 0 || buffer.remainder)
      continue;
    OpOperand *operand = model.getUse(buffer.use).operand;
    for (unsigned input : {0u, 1u}) {
      if (operand == root.getDpsInputOperand(input))
        invariantBuffer[input] = index;
    }
  }

  SmallVector<HmxPlacement> placements;
  for (bool innerA : {false, true}) {
    for (bool innerB : {false, true}) {
      int64_t aGrid = innerA ? 1 : batchTile * mTiles;
      int64_t bGrid = innerB ? 1 : batchTile * nTiles;
      HmxPlacement placement;
      placement.innerA = innerA;
      placement.innerB = innerB;
      placement.buffers = {{-1, "packed A", aGrid * stripBytes, 1},
                           {-1, "packed B", bGrid * stripBytes, 1},
                           {-1, "read-out", target.hmxTileBytes, 1},
                           {-1, "config", target.hmxConfigBytes, 1}};
      int64_t bytes = estimate.totalBytes();
      for (const StagedBuffer &buffer : placement.buffers)
        bytes += buffer.getBytes();

      // Specialized panels always reuse eligible staging. A general
      // permutation costs extra kernel work: use the fewest such
      // permutations that fit the budget, or the limit if this tile must
      // exceed the budget.
      std::array<int64_t, 2> savings{}, generalSavings{};
      std::array<bool, 2> share{};
      for (unsigned i : {0u, 1u}) {
        bool inner = i == 0 ? innerA : innerB;
        if (inner || !invariantBuffer[i])
          continue;
        const StagedBuffer &buffer = estimate.buffers[*invariantBuffer[i]];
        savings[i] = buffer.getBytes();
        if (packCosts[i] == PackCost::Specialized && savings[i]) {
          bytes -= savings[i];
          share[i] = true;
        } else if (packCosts[i] == PackCost::General) {
          generalSavings[i] = savings[i];
        }
      }
      const int64_t minimum = bytes - generalSavings[0] - generalSavings[1];
      if (minimum > limit)
        continue;
      const int64_t target =
          minimum <= budget ? std::min(budget, limit) : limit;
      // Taking the larger saving first minimizes the number of general packs.
      unsigned first = generalSavings[1] > generalSavings[0] ? 1 : 0;
      for (unsigned i : {first, 1u - first}) {
        if (bytes <= target || !generalSavings[i])
          continue;
        share[i] = true;
        bytes -= generalSavings[i];
        ++placement.generalPacks;
      }
      for (unsigned i : {0u, 1u}) {
        if (share[i])
          placement.sharedInputs.push_back(i);
      }
      placement.totalBytes = bytes;
      // An inner pack runs per output tile. An outer pack reuses its grid
      // across the other output dimension, and across VTCM tiles if
      // invariant.
      int64_t aPacks = innerA ? innerPacks : saturatingMul(aGrid, aGridUses);
      int64_t bPacks = innerB ? innerPacks : saturatingMul(bGrid, bGridUses);
      placement.packBytes =
          saturatingMul(saturatingAdd(aPacks, bPacks), stripBytes);
      placements.push_back(std::move(placement));
    }
  }
  return placements;
}

void HmxStaging::apply(const HmxPlacement &placement, VTCMPlan &plan) const {
  plan.packInStagingBuffer.assign(placement.sharedInputs.begin(),
                                  placement.sharedInputs.end());
  plan.packAtHmx.clear();
  if (placement.innerA)
    plan.packAtHmx.push_back(0);
  if (placement.innerB)
    plan.packAtHmx.push_back(1);
}

void HmxStaging::addBuffers(const HmxPlacement &placement,
                            const StagingModel &model,
                            StagingEstimate &estimate) const {
  linalg::LinalgOp root = this->root;
  for (StagedBuffer &buffer : estimate.buffers) {
    if (buffer.use < 0 || buffer.loop >= 0 || buffer.remainder)
      continue;
    for (unsigned input : placement.sharedInputs) {
      if (model.getUse(buffer.use).operand == root.getDpsInputOperand(input))
        buffer.buffers = 0;
    }
  }
  estimate.buffers.append(placement.buffers);
}

} // namespace mlir::iree_compiler::hexagon::codegen::planning
