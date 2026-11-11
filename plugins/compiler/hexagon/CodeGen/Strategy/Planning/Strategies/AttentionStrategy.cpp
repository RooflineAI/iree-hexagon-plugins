// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Strategy.h"

#include "StrategySupport.h"

#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/IndexingUtils.h"
#include "mlir/IR/BuiltinTypes.h"

#include <algorithm>

namespace mlir::iree_compiler::hexagon::codegen::planning {

/// Online attention computes, per tile of keys, the scores over the head
/// dimension, their running maximum and sum, and the value product. The head
/// dimensions stay whole: K1 as on LLVMCPU, since online attention cannot split
/// it, and N so that the scores aren't recomputed for each tile of it. The
/// innermost K2 dimension takes as many keys as half the register file holds of
/// the step's widest operand, the keys' or the values' tile in f32, so that the
/// step doesn't spill. Every other dimension takes one element.
FailureOr<std::optional<DispatchStrategy>>
selectAttentionStrategy(const PlanningContext &context,
                        const DispatchShape &dispatchShape) {
  auto attention =
      dyn_cast_or_null<IREE::LinalgExt::OnlineAttentionOp>(dispatchShape.root);
  if (!attention)
    return std::optional<DispatchStrategy>{};

  FailureOr<IREE::LinalgExt::AttentionOpDetail> detail =
      IREE::LinalgExt::AttentionOpDetail::get(
          attention.getQueryMap(), attention.getKeyMap(),
          attention.getValueMap(), attention.getOutputMap());
  if (failed(detail)) {
    attention.emitError("cannot infer the attention dimensions");
    return failure();
  }

  const OpShape &shape = getRootShape(dispatchShape);
  int64_t vectorWidth = getTypeNativeVectorWidth(
      context, Float32Type::get(attention.getContext()));
  int64_t budget =
      context.target.architecturalVectorRegisterCount / 2 * vectorWidth;
  SmallVector<TileDecision> compute(shape.dimensions.size(), TileDecision{1});
  // shortcut: a dynamic head dim stays whole and fails to vectorize; tile it
  // when a model has one.
  auto wholeRow = [&](ArrayRef<int64_t> dimensions) {
    int64_t row = 1;
    for (int64_t dimension : dimensions) {
      compute[dimension] = TileDecision{0};
      int64_t extent = shape.dimensions[dimension].staticExtent;
      row = ShapedType::isDynamic(extent) ? budget
                                          : std::min(budget, row * extent);
    }
    return row;
  };
  int64_t widestRow =
      std::max(wholeRow(detail->getK1Dims()), wholeRow(detail->getNDims()));
  if (!detail->getK2Dims().empty()) {
    int64_t innermost = detail->getK2Dims().back();
    compute[innermost] = TileDecision{
        chooseStaticTilingFactor(shape.dimensions[innermost].staticExtent,
                                 std::max<int64_t>(1, budget / widestRow))};
  }

  DispatchStrategy strategy;
  strategy.pipeline =
      IREE::Hexagon::LoweringPipeline::LinalgExtTileAndVectorize;
  strategy.rootTiling.distributionTile =
      SmallVector<TileDecision>(shape.dimensions.size());
  strategy.rootTiling.cacheTile =
      SmallVector<TileDecision>(shape.dimensions.size());
  strategy.rootTiling.computeTile = std::move(compute);
  return std::optional<DispatchStrategy>(std::move(strategy));
}

} // namespace mlir::iree_compiler::hexagon::codegen::planning
