// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_PLANNING_DISPATCHPLANTYPES_H_
#define IREE_HEXAGON_CODEGEN_PLANNING_DISPATCHPLANTYPES_H_

#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace mlir::iree_compiler::hexagon::codegen::planning {

using GlobalDimId = uint32_t;

/// Root allocations costed by the HMX tile search, before bufferization.
struct HmxVTCMEstimate {
  struct StagedOperand {
    int64_t bytesPerBuffer;
    int64_t buffers;
  };
  SmallVector<StagedOperand, 3> staged;
  StagedOperand consumerOutput{0, 0};
  int64_t packedA = 0;
  int64_t packedB = 0;
  int64_t readout = 0;
  int64_t config = 0;

  int64_t totalBytes() const {
    int64_t total = packedA + packedB + readout + config;
    for (auto operand : staged)
      total += operand.bytesPerBuffer * operand.buffers;
    return total + consumerOutput.bytesPerBuffer * consumerOutput.buffers;
  }
};

/// One tile decision before it is assigned to an encoded tiling level.
struct TileDecision {
  /// Zero means that this dimension has no explicit tile at the selected
  /// level.
  int64_t size = 0;
  /// Whether this size is fixed by the hardware and cannot be adjusted by
  /// later planning stages.
  bool hardwareFixed = false;
  /// Additional active constraints can be represented here when needed. For
  /// example, root/non-root negotiation may eventually need a
  /// `mustDivideEnclosingTile` field.
};

/// Dispatch-wide facts for a unified loop dimension.
///
/// Iterator type and static extent deliberately do not live here: one global
/// dimension may appear with different iterator types or bounds on different
/// operations.
struct GlobalDim {
  GlobalDimId id = 0;
  bool presentInRoot = false;
};

/// An operation's local presentation of one unified dispatch dimension.
struct LocalDim {
  uint32_t position = 0;
  GlobalDimId global = 0;
  int64_t staticExtent = ShapedType::kDynamic;
  utils::IteratorType iteratorType = utils::IteratorType::parallel;
};

/// Ordered dimension information for one compute operation.
struct OpShape {
  Operation *op = nullptr;
  // Index of an operation inside the dispatch after topological sorting.
  uint32_t ordinal = 0;
  llvm::SmallVector<LocalDim> dimensions;
};

/// Root selection plus the local/global dimension graph produced by dispatch
/// analysis.
struct DispatchShape {
  FunctionOpInterface entryPoint;
  Operation *root = nullptr;
  llvm::SmallVector<GlobalDim> globalDimensions;
  llvm::SmallVector<OpShape> operations;
};

enum class ComputeTileLevel { CommonParallel, Reduction, InnerParallel };

/// Returns the lowering-config spelling of a compute tile level.
StringRef stringifyComputeTileLevel(ComputeTileLevel level);

/// Mechanical level classification shared by verification and encoding. Tile
/// sizes remain policy decisions; this only partitions them by iterator type
/// and root coverage.
ComputeTileLevel classifyComputeTileLevel(const DispatchShape &dispatchShape,
                                          const LocalDim &dimension);

/// Finds the shape entry for `op`, or returns null if `op` is not analyzed.
const OpShape *findOpShape(const DispatchShape &shape, Operation *op);

/// Returns the analyzed root shape. Callers must already have established that
/// the dispatch has an analyzable root.
const OpShape &getRootShape(const DispatchShape &shape);

/// Hardware derived invariants. Only the vector width is currently read from
/// the executable target; the rest are hardcoded.
// Possible improvement: read the rest from the executable target as well.
struct TargetInfo {
  /// Fallback HVX width when the executable target does not provide one.
  int64_t nativeVectorBytes = 128;
  /// Widest vector lane HVX computes on natively. Wider elements, such as i64,
  /// are split or lowered lane by lane. (also see
  /// llvm/lib/Target/Hexagon/HexagonSubtarget.h)
  int64_t maxNativeLaneBits = 32;
  int64_t architecturalVectorRegisterCount = 32;
  int64_t hmxM = 32;
  int64_t hmxN = 32;
  int64_t hmxK = 32;
  /// M of one i8 multiply; N and K are those of f16.
  int64_t hmxS8M = 64;
  /// Bytes of one packed f16 HMX tile ([16, 32, 2]), which is also the size of
  /// a read-out tile.
  int64_t hmxTileBytes = 2048;
  /// Bytes of the HMX output config buffer.
  int64_t hmxConfigBytes = 2048;
  /// Bytes of one packed i8 weight tile and of one i32 read-out tile. An i8
  /// activation tile has hmxTileBytes.
  int64_t hmxS8WeightTileBytes = 1024;
  int64_t hmxS32ReadoutTileBytes = 8192;
};

/// User-controlled planning behavior.
struct PlanningOptions {
  /// VTCM bytes the root VTCM tile search may use.
  int64_t vtcmTileBudgetBytes;
  bool enableHmxInPlace = true;
  /// Whether VTCM tile loops are double-buffered. `vtcmTileBudgetBytes` is
  /// then already halved.
  bool doubleBuffering = false;
  /// With double buffering enabled, also consider VTCM tile loops that
  /// contain another VTCM tile loop.
  bool doubleBufferOuterTileLoops = true;
  /// VTCM bytes the HMX matmul tile search plans for, in total: it counts
  /// second buffers and the HMX lowering's buffers itself, so this is not
  /// halved for double buffering.
  int64_t hmxVTCMTileBudgetBytes;
  /// VTCM bytes of the target. No HMX tile the search counts exceeds it.
  int64_t vtcmCapacityBytes;
};

class DecisionTrace;

/// Inputs shared by every planning stage.
struct PlanningContext {
  FunctionOpInterface entryPoint;
  TargetInfo target;
  const PlanningOptions options;
  DecisionTrace &trace;
};

/// Hexagon-specific outer tensor staging, encoded as the `vtcm` stage of the
/// root's lowering config and applied before the other stages by the VTCM
/// tiling pass.
struct VTCMPlan {
  /// Matmul input indices (0 = lhs, 1 = rhs) whose outer pack reuses its
  /// private VTCM staging buffer. Stage into the compact prefix of the padded
  /// grid and pack there, eliminating one allocation per listed input.
  llvm::SmallVector<int64_t, 2> packInStagingBuffer;
  /// Matmul input indices whose packs are fused into the HMX output-tile
  /// loop. Other packs stay outside for reuse across output tiles. An inner
  /// pack cannot share the outer staging buffer for that input.
  llvm::SmallVector<int64_t, 2> packAtHmx;
  llvm::SmallVector<TileDecision> tileSizes;
};

/// Root-only loop/staging decisions.
/// These affect the whole dispatch and there is therefore no per-op form of
/// this type.
struct RootTilingPlan {
  std::optional<VTCMPlan> vtcm;
  llvm::SmallVector<TileDecision> distributionTile;
  llvm::SmallVector<TileDecision> cacheTile;
  /// The root's compute/fusion tile in root-local loop order. This is the sole
  /// source of root compute tiling; root operations do not also receive an
  /// OpComputeTilePlan.
  llvm::SmallVector<TileDecision> computeTile;
};

/// One dispatch-level strategy and its root-only decisions.
struct DispatchStrategy {
  IREE::Hexagon::LoweringPipeline pipeline =
      IREE::Hexagon::LoweringPipeline::Default;
  /// Whether encoding should request the pipeline's translation-info-controlled
  /// loop peeling. This is a strategy policy, separate from whether the
  /// selected pipeline supports or unconditionally performs peeling.
  bool requestLoopPeeling = false;
  RootTilingPlan rootTiling;
};

/// One independently realizable compute tile for one non-root operation.
struct OpComputeTilePlan {
  Operation *op = nullptr;
  llvm::SmallVector<TileDecision> computeTile;
  // A future resource model may attach typed estimates here, such as the
  // expected number of vector registers used by this tile.
};

/// Complete, still-unencoded result of planning a dispatch.
struct DispatchPlan {
  DispatchStrategy strategy;
  llvm::SmallVector<OpComputeTilePlan> nonRootComputeTilePlans;
};

} // namespace mlir::iree_compiler::hexagon::codegen::planning

#endif // IREE_HEXAGON_CODEGEN_PLANNING_DISPATCHPLANTYPES_H_
