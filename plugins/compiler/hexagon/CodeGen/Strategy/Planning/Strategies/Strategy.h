// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_PLANNING_STRATEGIES_STRATEGY_H_
#define IREE_HEXAGON_CODEGEN_PLANNING_STRATEGIES_STRATEGY_H_

#include "../DispatchPlanTypes.h"
#include "../PipelineContract.h"

#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include <optional>

namespace mlir::linalg {
class LinalgOp;
} // namespace mlir::linalg

namespace mlir::iree_compiler::hexagon::codegen::planning {

/// Returns whether `op` has the element types HMX supports: f16 inputs and an
/// f16 or f32 output.
bool hasHmxElementTypes(linalg::LinalgOp op);

/// Returns whether `op` is a contraction the HMX strategy can plan: one M, N
/// and K dimension, at most one batch dimension, and HMX element types, or a
/// prepacked-B contraction (matchHmxPackedContraction). HMX lowering
/// additionally requires isHmxLowerableMatmul.
bool isHmxCandidateContraction(linalg::LinalgOp op);

/// Returns whether `op` is what HexagonConvertMatmulToHmx lowers: a named
/// linalg.matmul or linalg.batch_matmul with HMX element types, one M, N and K
/// dimension, at most one batch dimension, and an output that keeps M before N.
/// A prepacked-B contraction (matchHmxPackedContraction) is lowered too.
bool isHmxLowerableMatmul(linalg::LinalgOp op);

/// The loop dimensions of a contraction whose B the Hexagon encoding resolver
/// packed (HexagonEncodingExternalModels.cpp), as dispatch formation leaves it:
/// C [M, N/32, 32], and either
/// - A [M, K..., 2] and B [N/32, K..., 32, 2], the N-major HMX tile grid, with
///   K... either (K/32, 16) or, collapsed, (K/2), and the final 2 the row pair
///   that HMX interleaves; or
/// - A [M, K...] and B [N/32, K..., 32], each N tile a row-major [K, 32]
///   block, with K... either (K/32, 32) or (K). This is the grid with its
///   row-pair interleave moved into the indexing map, which dispatch formation
///   does to a B packed in the program (an activation) rather than ahead of
///   time.
struct HmxPackedContractionDims {
  unsigned m = 0;
  /// N tiles and the 32 columns within one.
  unsigned nTiles = 0;
  unsigned nColumns = 0;
  /// The K dimensions other than the row pair, outermost first.
  SmallVector<unsigned> k;
  /// The row pair (2), when B holds interleaved tiles.
  std::optional<unsigned> kPair;
};

/// Matches the prepacked-B contraction above (unbatched, A with M outermost,
/// HMX element types), or returns std::nullopt.
std::optional<HmxPackedContractionDims>
matchHmxPackedContraction(linalg::LinalgOp op);

/// Layout and padded packing extents for one named or prepacked HMX matmul
/// tile.
struct HmxMatmulTile {
  int64_t batchRank, batch, lhsInterleaveDim, rhsInterleaveDim;
  int64_t mUpperBound, nUpperBound, kUpperBound;
};

/// Validate a planned tile (sizes in iteration order) or the realized tensor
/// operands after VTCM tiling. The latter must prove every packing extent.
FailureOr<HmxMatmulTile> getHmxMatmulTile(linalg::LinalgOp op,
                                          ArrayRef<int64_t> plannedSizes = {});

/// A dispatch strategy selector has three outcomes:
///   - success(nullopt): it does not apply;
///   - success(strategy): it selected a complete dispatch strategy;
///   - failure: it matched but could not produce a legal strategy.
using StrategySelector = FailureOr<std::optional<DispatchStrategy>> (*)(
    const PlanningContext &, const DispatchShape &);

struct StrategyCandidate {
  llvm::StringRef name;
  StrategySelector select = nullptr;
};

/// Per-op compute-tile policies use the same three-way result.
using ComputeTilePolicySelector = FailureOr<std::optional<OpComputeTilePlan>> (
        *)(const PlanningContext &, const DispatchShape &,
           const DispatchStrategy &, const PipelineContract &, const OpShape &);

struct TilePolicy {
  // name is only used for logging and tracing
  llvm::StringRef name;
  ComputeTilePolicySelector select = nullptr;
};

// === Strategies ===
FailureOr<std::optional<DispatchStrategy>>
selectBufferCopyStrategy(const PlanningContext &, const DispatchShape &);
FailureOr<std::optional<DispatchStrategy>>
selectConvolutionStrategy(const PlanningContext &, const DispatchShape &);
FailureOr<std::optional<DispatchStrategy>>
selectHmxStrategy(const PlanningContext &, const DispatchShape &);
FailureOr<std::optional<DispatchStrategy>>
selectContractionStrategy(const PlanningContext &, const DispatchShape &);
FailureOr<std::optional<DispatchStrategy>>
selectUnsupportedContractionFallback(const PlanningContext &,
                                     const DispatchShape &);
FailureOr<std::optional<DispatchStrategy>>
selectGenericStrategy(const PlanningContext &, const DispatchShape &);
FailureOr<std::optional<DispatchStrategy>>
selectDefaultTilingInterfaceStrategy(const PlanningContext &,
                                     const DispatchShape &);
DispatchStrategy makeHexagonDefaultStrategy(const DispatchShape &);
// === Tiling policies ===
FailureOr<std::optional<OpComputeTilePlan>>
selectBufferCopyComputeTile(const PlanningContext &, const DispatchShape &,
                            const DispatchStrategy &, const PipelineContract &,
                            const OpShape &);
FailureOr<std::optional<OpComputeTilePlan>>
selectConvolutionComputeTile(const PlanningContext &, const DispatchShape &,
                             const DispatchStrategy &, const PipelineContract &,
                             const OpShape &);
FailureOr<std::optional<OpComputeTilePlan>>
selectContractionComputeTile(const PlanningContext &, const DispatchShape &,
                             const DispatchStrategy &, const PipelineContract &,
                             const OpShape &);
FailureOr<std::optional<OpComputeTilePlan>>
selectGenericComputeTile(const PlanningContext &, const DispatchShape &,
                         const DispatchStrategy &, const PipelineContract &,
                         const OpShape &);
FailureOr<std::optional<OpComputeTilePlan>>
selectDefaultTilingInterfaceComputeTile(const PlanningContext &,
                                        const DispatchShape &,
                                        const DispatchStrategy &,
                                        const PipelineContract &,
                                        const OpShape &);

} // namespace mlir::iree_compiler::hexagon::codegen::planning

#endif // IREE_HEXAGON_CODEGEN_PLANNING_STRATEGIES_STRATEGY_H_
