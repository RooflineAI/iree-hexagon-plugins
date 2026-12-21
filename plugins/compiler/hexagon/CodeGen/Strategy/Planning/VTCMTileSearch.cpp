// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "VTCMTileSearch.h"

#include "DecisionTrace.h"
#include "HmxStaging.h"

#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <tuple>

namespace mlir::iree_compiler::hexagon::codegen::planning {

// The copy-time model
// ===================
//
// The search ranks tiles by how long their DDR <-> VTCM copies take, which is
// what the tile decides. The compute is the same for every tile and is not
// modelled. A copy of `bytes` bytes in `rows` rows (the product of all but
// its innermost dimension) takes, each time it runs:
//
//   a DMA:          kDMANsPerDescriptor * descriptors
//                   + kDMANsPerStridedRow * rows   (strided DMAs only)
//                   + bytes / kDMABytesPerNs
//   a scalar copy:  kScalarNsPerRow * rows + bytes / kScalarBytesPerNs
//
// HMX packing writes its grids at kDMABytesPerNs.
//
// The descriptor term is the fixed cost of issuing a DMA and waiting for it.
// It makes small tiles expensive: a descriptor costs as much as moving
// 7 KiB. A tile has at least one descriptor per transfer; a slice that the
// lowering splits (see StagingTransfer::getDescriptors) has one per part.
// Short strided rows move less than one DDR burst per row, hence the row
// term. A scalar copy, a loop or hexagon_runtime_memref_copy on the DSP, is
// about 35 times slower than a DMA, plus a call per row.
//
// What the model leaves out:
//   - Overlap. A double-buffered DMA overlaps with the compute of the
//     neighbouring tile but is counted in full: without a compute model the
//     overlap is unknown. The search does not decide double buffering; it
//     only counts the second buffers against the budget.
//   - Threads. FormVirtualThreads splits the compute of a tile over
//     threads; how well depends on the tile, but the copies do not.
//   - Effects of the tile on the compute. The calibration found one: an
//     elementwise op over a [64, 256, 1024] tensor took 13 ms with
//     [*, 64, 1024]-element tiles of 128 KiB, against 4 ms with tiles of
//     32 KiB or 512 KiB, whatever the copies.
//
// Calibration. The constants were fitted on a v79 phone with dispatches that
// move 32 MiB of f16 in and out of VTCM through an elementwise op, with
// double buffering off and forced VTCM tiles: contiguous tiles of 8 KiB to
// 2 MiB, 2-D strided tiles with rows of 128 B to 2 KiB, slices split into 4
// to 64 descriptors, and slices that fall back to the scalar copy. The fit
// predicts the measured times within 35%, apart from the effect above; the
// row terms come from tiles of rows of 128 B (DMA) and 144 B (scalar). To
// refit, dump such dispatches with --iree-hal-dump-executable-benchmarks-to,
// edit the `vtcm` tile of their lowering config, compile them with
// --iree-hexagon-enable-double-buffering=false and fit the formulas to the
// times of iree-benchmark-module.
constexpr double kDMABytesPerNs = 18;
constexpr double kDMANsPerDescriptor = 400;
constexpr double kDMANsPerStridedRow = 10;
constexpr double kScalarBytesPerNs = 0.5;
constexpr double kScalarNsPerRow = 200;

double getCopyTime(const StagingEstimate &estimate, int64_t packBytes) {
  double time = packBytes / kDMABytesPerNs;
  for (const StagedCopy &copy : estimate.copies) {
    double once;
    if (copy.kind == CopyKind::Scalar) {
      once = kScalarNsPerRow * copy.rows + copy.bytes / kScalarBytesPerNs;
    } else {
      once =
          kDMANsPerDescriptor * copy.descriptors + copy.bytes / kDMABytesPerNs;
      if (copy.strided)
        once += kDMANsPerStridedRow * copy.rows;
    }
    time += once * copy.executions;
  }
  return time;
}

namespace {

/// The cartesian product of the per-loop candidates is searched exhaustively
/// up to this size; beyond it, the loops with the most candidates keep only
/// powers of two.
constexpr int64_t kMaxCandidates = 4096;

SmallVector<int64_t> getDivisors(int64_t extent) {
  SmallVector<int64_t> divisors;
  for (int64_t tile = 1; tile <= extent; ++tile) {
    if (extent % tile == 0)
      divisors.push_back(tile);
  }
  return divisors;
}

/// Tile candidates per root loop, largest first. Reductions are staged whole.
///
/// A parallel loop takes the divisors of its extent; the innermost one keeps
/// whole vectors. A dynamic loop takes powers of two up to its upper bound,
/// or up to StagingModel::kUnboundedExtent without one.
///
/// An M or N loop of an HMX matmul (`hmxTiles` non-zero) takes the multiples
/// of the HMX tile that divide its extent. If none does, it takes every
/// multiple, with a partial last tile, which HMX pads like an extent below
/// the HMX tile; HMX then computes the same padded extent for each of them.
/// With `padded`, it also takes the divisors below the HMX tile, which HMX
/// pads to a whole HMX tile: the search only tries them when nothing larger
/// fits. A dynamic M or N takes the powers of two from the HMX tile on.
/// The batch loop takes its divisors, or 1 if it is dynamic: the HMX
/// conversion needs a static batch extent.
SmallVector<SmallVector<int64_t>>
getCandidates(linalg::LinalgOp root, ArrayRef<int64_t> bounds,
              ArrayRef<int64_t> hmxTiles, std::optional<unsigned> hmxBatch,
              bool padded) {
  SmallVector<int64_t> ranges = root.getStaticLoopRanges();
  SmallVector<utils::IteratorType> iterators = root.getIteratorTypesArray();
  std::optional<unsigned> vectorSize =
      ::mlir::hexagon::computeDataTileSize(root);
  SmallVector<SmallVector<int64_t>> candidates;
  for (auto [loop, bound] : llvm::enumerate(bounds)) {
    SmallVector<int64_t> tiles;
    bool dynamic = ShapedType::isDynamic(ranges[loop]);
    int64_t limit =
        ShapedType::isDynamic(bound) ? StagingModel::kUnboundedExtent : bound;
    if (linalg::isReductionIterator(iterators[loop])) {
      tiles.push_back(bound);
    } else if (hmxBatch == loop && dynamic) {
      tiles.push_back(1);
    } else if (int64_t hmxTile = hmxTiles[loop]; hmxTile > 0) {
      if (dynamic) {
        for (int64_t tile = hmxTile; tile < limit; tile *= 2)
          tiles.push_back(tile);
        tiles.push_back(limit);
      } else {
        for (int64_t tile = hmxTile; tile < bound; tile += hmxTile) {
          if (bound % tile == 0)
            tiles.push_back(tile);
        }
        if (tiles.empty()) {
          for (int64_t tile = hmxTile; tile < bound; tile += hmxTile)
            tiles.push_back(tile);
        }
        tiles.push_back(bound);
        if (padded) {
          for (int64_t tile : getDivisors(bound)) {
            if (tile < hmxTile && tile < bound)
              tiles.push_back(tile);
          }
        }
      }
    } else if (dynamic) {
      for (int64_t tile = 1; tile < limit; tile *= 2)
        tiles.push_back(tile);
      tiles.push_back(limit);
    } else {
      tiles = getDivisors(bound);
      if (loop + 1 == bounds.size() && vectorSize && bound >= *vectorSize) {
        llvm::erase_if(tiles, [&](int64_t tile) {
          return tile != bound && tile % *vectorSize != 0;
        });
      }
    }
    llvm::sort(tiles, std::greater<int64_t>());
    candidates.push_back(std::move(tiles));
  }
  auto count = [&] {
    int64_t total = 1;
    for (const SmallVector<int64_t> &tiles : candidates)
      total = std::min(total * static_cast<int64_t>(tiles.size()),
                       kMaxCandidates + 1);
    return total;
  };
  while (count() > kMaxCandidates) {
    auto *widest =
        llvm::max_element(candidates, [](const SmallVector<int64_t> &a,
                                         const SmallVector<int64_t> &b) {
          return a.size() < b.size();
        });
    // Keep the whole extent, the powers of two, and then every other tile.
    SmallVector<int64_t> kept;
    for (auto [index, tile] : llvm::enumerate(*widest)) {
      if (index == 0 || llvm::isPowerOf2_64(tile))
        kept.push_back(tile);
    }
    if (kept.size() == widest->size()) {
      kept.clear();
      for (auto [index, tile] : llvm::enumerate(*widest)) {
        if (index % 2 == 0 || index + 1 == widest->size())
          kept.push_back(tile);
      }
    }
    // Every round must drop a candidate: with two left, keep the whole
    // extent.
    if (kept.size() == widest->size())
      kept.resize(1);
    *widest = std::move(kept);
  }
  return candidates;
}

/// Over budget, copy time, tiles, smaller N tile, general in-place packs.
using TileRank = std::tuple<bool, double, int64_t, int64_t, unsigned>;

struct TileChoice {
  TileRank rank;
  SmallVector<int64_t> tiles;
  StagingEstimate estimate;
  std::optional<HmxPlacement> placement;
};

} // namespace

std::optional<SmallVector<int64_t>>
selectVTCMTileSizes(const PlanningContext &context,
                    const DispatchShape &dispatchShape, linalg::LinalgOp root,
                    ArrayRef<int64_t> loopUpperBounds, bool hmx,
                    bool peelsTileLoops, VTCMPlan &plan) {
  FailureOr<SmallVector<StagedUse>> uses = collectStagedUses(dispatchShape);
  if (failed(uses)) {
    context.trace.record(DecisionStage::Resource, DecisionKind::Rejected,
                         "VTCM staging model does not cover a non-Linalg or "
                         "buffer-semantics op of the dispatch");
    return std::nullopt;
  }
  std::optional<HmxStaging> hmxStaging;
  if (hmx) {
    FailureOr<HmxStaging> staging =
        HmxStaging::get(context, root, loopUpperBounds);
    if (failed(staging)) {
      context.trace.record(DecisionStage::Resource, DecisionKind::Rejected,
                           "HMX staging model needs one M, one N, at most one "
                           "batch and a static K dimension");
      return std::nullopt;
    }
    hmxStaging.emplace(std::move(*staging));
    hmxStaging->adjustUses(*uses);
  }
  StagingModel model(root, loopUpperBounds, dispatchShape, std::move(*uses),
                     context.options, peelsTileLoops);
  SmallVector<int64_t> hmxTiles =
      hmxStaging ? hmxStaging->getHmxTiles()
                 : SmallVector<int64_t>(loopUpperBounds.size(), 0);

  const int64_t budget = context.options.vtcmTileBudgetBytes;
  // A deep reduction can require an over-budget tile, but the capacity is a
  // hard limit; the budget leaves room for concurrent dispatches.
  constexpr int64_t kMaxBudgetOverrun = 2;
  const int64_t limit =
      std::min(kMaxBudgetOverrun * budget, context.options.vtcmCapacityBytes);

  std::optional<TileChoice> best;
  auto consider = [&](ArrayRef<int64_t> tiles, const StagingEstimate &estimate,
                      int64_t bytes, int64_t packBytes, int64_t nTile,
                      unsigned generalPacks, const HmxPlacement *placement) {
    if (bytes > limit)
      return;
    TileRank rank{bytes > budget, getCopyTime(estimate, packBytes),
                  estimate.numTiles, -nTile, generalPacks};
    if (best && !(rank < best->rank))
      return;
    best = TileChoice{rank, llvm::to_vector(tiles), estimate, std::nullopt};
    if (placement)
      best->placement = *placement;
  };

  auto search = [&](bool padded) {
    SmallVector<SmallVector<int64_t>> candidates = getCandidates(
        root, loopUpperBounds, hmxTiles,
        hmxStaging ? hmxStaging->getBatchLoop() : std::nullopt, padded);
    SmallVector<size_t> choice(candidates.size(), 0);
    SmallVector<int64_t> tiles(candidates.size());
    while (true) {
      for (auto [loop, index] : llvm::enumerate(choice))
        tiles[loop] = candidates[loop][index];
      StagingEstimate estimate = model.estimate(tiles);
      if (!hmxStaging) {
        consider(tiles, estimate, estimate.totalBytes(), 0, 0, 0, nullptr);
      } else {
        // Outer packs are visited first and win a tie.
        for (const HmxPlacement &placement :
             hmxStaging->getPlacements(tiles, model, estimate, budget, limit))
          consider(tiles, estimate, placement.totalBytes, placement.packBytes,
                   tiles[hmxStaging->getNLoop()], placement.generalPacks,
                   &placement);
      }
      // Advance the innermost loop first.
      int loop = static_cast<int>(choice.size()) - 1;
      for (; loop >= 0; --loop) {
        if (++choice[loop] < candidates[loop].size())
          break;
        choice[loop] = 0;
      }
      if (loop < 0)
        break;
    }
  };
  search(/*padded=*/false);
  // HMX pads M and N tiles below its tile; try them only if nothing else fits.
  if (!best && hmxStaging)
    search(/*padded=*/true);
  if (!best)
    return std::nullopt;

  StagingEstimate &estimate = best->estimate;
  if (best->placement) {
    hmxStaging->apply(*best->placement, plan);
    hmxStaging->addBuffers(*best->placement, model, estimate);
  }
  context.trace.recordVTCMReport([&](llvm::raw_ostream &os) {
    os << "VTCM plan @"
       << root->getParentOfType<FunctionOpInterface>().getName() << " tile=[";
    llvm::interleaveComma(best->tiles, os);
    os << "] budget=" << budget << " bytes\n";
    for (const StagedBuffer &buffer : estimate.buffers) {
      os << "  " << buffer.label;
      if (buffer.remainder)
        os << " (remainder)";
      os << ": " << buffer.buffers << " x " << buffer.bytesPerBuffer << " = "
         << buffer.getBytes() << '\n';
    }
    os << "  estimated copy time: "
       << static_cast<int64_t>(std::get<1>(best->rank) / 1000) << " us\n"
       << "  estimated VTCM bytes: " << estimate.totalBytes() << '\n';
  });
  warnScalarCopies(root, best->tiles, model, estimate, budget);
  return std::move(best->tiles);
}

} // namespace mlir::iree_compiler::hexagon::codegen::planning
