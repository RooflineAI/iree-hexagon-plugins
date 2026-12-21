// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_PLANNING_VTCMTILESEARCH_H_
#define IREE_HEXAGON_CODEGEN_PLANNING_VTCMTILESEARCH_H_

#include "DispatchPlanTypes.h"
#include "VTCMStaging.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"

namespace mlir::iree_compiler::hexagon::codegen::planning {

/// Returns the VTCM tile of `root`, in root loop order, or std::nullopt if no
/// tile fits.
///
/// HexagonVTCMTilingPass fuses the whole dispatch into the root's tile loops
/// and stages every slice in them, so the search costs every op of
/// `dispatchShape` (see VTCMStaging.h); reductions are staged whole. An HMX
/// matmul (`hmx`) gets tiles that are multiples of the HMX tile, and the
/// search also costs its packed grids and places its packs (see
/// HmxStaging.h), recording the placement in `plan`.
///
/// Every tile is ranked by:
///   1. whether its VTCM exceeds PlanningOptions::vtcmTileBudgetBytes. A tile
///      may exceed the budget only if none fits, up to twice the budget and
///      at most PlanningOptions::vtcmCapacityBytes;
///   2. the estimated time of its copies (see getCopyTime);
///   3. fewer tiles; for an HMX matmul, then larger N tiles and fewer general
///      in-place packs.
/// The first candidate wins a tie: larger outer tiles come first.
std::optional<SmallVector<int64_t>>
selectVTCMTileSizes(const PlanningContext &context,
                    const DispatchShape &dispatchShape, linalg::LinalgOp root,
                    ArrayRef<int64_t> loopUpperBounds, bool hmx,
                    bool peelsTileLoops, VTCMPlan &plan);

/// The estimated time, in nanoseconds, of the DDR <-> VTCM copies of a
/// candidate tile and of `packBytes` bytes of HMX packing. See the model in
/// VTCMTileSearch.cpp.
double getCopyTime(const StagingEstimate &estimate, int64_t packBytes = 0);

} // namespace mlir::iree_compiler::hexagon::codegen::planning

#endif // IREE_HEXAGON_CODEGEN_PLANNING_VTCMTILESEARCH_H_
