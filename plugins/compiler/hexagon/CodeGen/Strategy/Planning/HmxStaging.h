// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_PLANNING_HMXSTAGING_H_
#define IREE_HEXAGON_CODEGEN_PLANNING_HMXSTAGING_H_

#include "VTCMStaging.h"

namespace mlir::iree_compiler::hexagon::codegen::planning {

/// Where the HMX lowering packs the inputs of one VTCM tile, and the VTCM
/// buffers it needs for that besides the staged slices.
struct HmxPlacement {
  /// The packed grids, the read-out tile and the HMX config.
  SmallVector<StagedBuffer> buffers;
  /// The inputs packed in their staging buffer, which then needs no grid of
  /// its own.
  SmallVector<int64_t, 2> sharedInputs;
  /// Whether input 0 (A) and input 1 (B) are packed per output tile, at the
  /// HMX op, rather than once per VTCM tile.
  bool innerA = false;
  bool innerB = false;
  /// Total VTCM bytes, with the shared buffers removed.
  int64_t totalBytes = 0;
  /// Bytes the packs write over the whole dispatch.
  int64_t packBytes = 0;
  /// Packs that reuse a staging buffer with the general in-place kernel.
  unsigned generalPacks = 0;
};

/// What the HMX lowering of a matmul root adds to the VTCM staging model: the
/// packed input grids, the read-out tile and the HMX config, and buffers that
/// the lowering allocates differently from other roots.
class HmxStaging {
public:
  /// Fails unless the root has one M, one N and at most one batch dimension.
  static FailureOr<HmxStaging> get(const PlanningContext &context,
                                   linalg::LinalgOp root,
                                   ArrayRef<int64_t> bounds);

  /// Adjusts the staged uses of the dispatch to the HMX lowering:
  ///   - a fill of the accumulator is folded into the read-out;
  ///   - with a type-changing epilogue, the accumulator is a single scratch
  ///     tile, or none if unpack writes the epilogue's store directly;
  ///   - with a same-type permutation epilogue, unpack writes the result in
  ///     place of the accumulator, so the accumulator is the store.
  void adjustUses(SmallVector<StagedUse> &uses) const;

  /// The HMX tile of each root loop: hmxM for M, hmxN for N, else 0.
  SmallVector<int64_t> getHmxTiles() const;
  std::optional<unsigned> getBatchLoop() const { return batch; }
  unsigned getNLoop() const { return n; }

  /// The pack placements of `tiles` whose VTCM fits in `limit` bytes,
  /// preferring to stay within `budget`.
  SmallVector<HmxPlacement> getPlacements(ArrayRef<int64_t> tiles,
                                          const StagingModel &model,
                                          const StagingEstimate &estimate,
                                          int64_t budget, int64_t limit) const;

  /// Adds the buffers of `placement` to `estimate`, without the staging
  /// buffers its packs reuse.
  void addBuffers(const HmxPlacement &placement, const StagingModel &model,
                  StagingEstimate &estimate) const;

  /// Records the selected placement in `plan`.
  void apply(const HmxPlacement &placement, VTCMPlan &plan) const;

private:
  enum class PackCost { Disjoint, Specialized, General };
  struct ConsumerStore {
    OpOperand *destination;
    AffineMap rootMap;
    SmallVector<int64_t> strides;
  };

  HmxStaging(const PlanningContext &context, linalg::LinalgOp root,
             ArrayRef<int64_t> bounds, unsigned m, unsigned n,
             std::optional<unsigned> batch, int64_t stripBytes);

  const PlanningContext &context;
  linalg::LinalgOp root;
  SmallVector<int64_t> bounds;
  unsigned m, n;
  std::optional<unsigned> batch;
  /// The bytes of one packed row or column of tiles over the whole of K.
  int64_t stripBytes;
  std::array<PackCost, 2> packCosts;
  SmallVector<ConsumerStore> consumerStores;
  std::optional<unsigned> consumerElementBytes;
  bool forwardsReadout = false;
};

} // namespace mlir::iree_compiler::hexagon::codegen::planning

#endif // IREE_HEXAGON_CODEGEN_PLANNING_HMXSTAGING_H_
