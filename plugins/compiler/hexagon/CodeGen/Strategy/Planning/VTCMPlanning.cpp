// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "VTCMPlanning.h"

#include "DecisionTrace.h"
#include "Strategies/Strategy.h"
#include "Strategies/StrategySupport.h"
#include "VTCMTileSearch.h"

#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"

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

/// Why the VTCM staging models cannot bound what HexagonVTCMTilingPass stages
/// for `op`, or std::nullopt if they can.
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
  // An empty iteration domain moves nothing: there is no tile to stage.
  if (llvm::is_contained(loopUpperBounds, 0)) {
    return handleUnavailableVTCM(
        context, dispatchShape, contract,
        "failed to derive required VTCM tile sizes: the root has an empty "
        "iteration domain",
        "root has an empty iteration domain");
  }
  if (std::optional<StringRef> reason =
          getUnboundedFootprintReason(linalgOp, loopUpperBounds)) {
    return handleUnavailableVTCM(
        context, dispatchShape, contract,
        Twine("failed to derive required VTCM tile sizes: ") + *reason,
        *reason);
  }
  // HexagonVTCMTilingPass stages the whole dispatch in the root's tile
  // loops; the search costs all of it, and an HMX matmul's packing buffers
  // (see VTCMTileSearch.h). A root with nothing that fits keeps no VTCM plan.
  bool hmx = contract.hmx != LoopTilingScope::Unused;
  bool peelsTileLoops =
      contract.loopPeeling == LoopPeelingSupport::Unconditional ||
      (contract.loopPeeling == LoopPeelingSupport::TranslationInfoControlled &&
       strategy.requestLoopPeeling);
  VTCMPlan vtcm;
  std::optional<SmallVector<int64_t>> tileSizes =
      selectVTCMTileSizes(context, dispatchShape, linalgOp, loopUpperBounds,
                          hmx, peelsTileLoops, vtcm);
  if (!tileSizes) {
    return handleUnavailableVTCM(
        context, dispatchShape, contract,
        "failed to derive required VTCM tile sizes: the root does not fit in "
        "VTCM with its reduction dimensions staged whole",
        "root does not fit with its reduction dimensions staged whole");
  }

  if (hmx && failed(getHmxMatmulTile(linalgOp, *tileSizes)))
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
