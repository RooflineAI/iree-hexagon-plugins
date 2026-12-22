// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "hexagon/CodeGen/Passes.h"

#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/IntegerDivisibilityAnalysis.h"
#include "mlir/Analysis/DataFlow/SparseAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONVERIFYHMXRUNTIMEABIPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

// These checks verify the ABI between bufferized HMX IR and the DSP runtime
// kernels. They are required for correctness, not merely optimization hints:
// the kernels use VTCM-only HMX/HVX instructions, address packed buffers with
// fixed tile shapes and implicit strides, and HMX instructions need packed and
// config buffers `IREE::Hexagon::kHmxAlignment`-aligned. Row-major buffers
// (pack sources, unpack destinations) need only their element's alignment: the
// batch kernels read and write rows at any address.
// They run before the conversion to LLVM, which passes the buffers to the
// kernels as bare pointers: there, the element type, memory space, layout, and
// alignment information would no longer be available.

bool isVtcm(MemRefType type) { return type.getMemorySpaceAsInt() == 1; }

bool hasUnitInnerStride(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(type.getStridesAndOffset(strides, offset)) &&
         !strides.empty() && strides.back() == 1;
}

// A rank-5 tile grid with an identity layout satisfies this by construction, so
// callers holding a grid should prefer `MemRefLayoutAttrInterface::isIdentity`.
// It is the rank-3 tile carved out of a grid by tiling that needs the explicit
// stride check, because its layout is non-identity but still addressable.
bool hasContiguousTileSuffixLayout(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset))) {
    return false;
  }
  // Contiguous strides of the tile; kHmxTileStrides for an f16 one.
  auto tile = type.getShape().take_back(IREE::Hexagon::kHmxTileRank);
  return ArrayRef<int64_t>(strides).take_back(IREE::Hexagon::kHmxTileRank) ==
         ArrayRef<int64_t>({tile[1] * tile[2], tile[2], 1});
}

LogicalResult verifyRuntimeBufferPlacementAndAlignment(
    Operation *op, Value value, StringRef role, int64_t requiredAlignment,
    DataFlowSolver &solver) {
  // The operation verifiers establish the buffer type, shape, and element type.
  // This pass only checks requirements imposed by the current runtime lowering.
  auto type = cast<MemRefType>(value.getType());
  if (!isVtcm(type)) {
    op->emitOpError() << role << " must be in VTCM memory space 1";
    return failure();
  }
  if (!IREE::Hexagon::providesHmxAlignment(value, requiredAlignment, solver)) {
    op->emitOpError() << role << " must be known to be " << requiredAlignment
                      << "-byte aligned; use an aligned allocation or "
                         "memref.assume_alignment";
    return failure();
  }
  return success();
}

// An upper bound of dimension `dim` of the memref `value` from the static
// shapes of the views it is carved from: a view never extends past its source.
FailureOr<int64_t> getViewExtentBound(Value value, int64_t dim) {
  auto type = cast<MemRefType>(value.getType());
  if (!type.isDynamicDim(dim)) {
    return type.getDimSize(dim);
  }
  if (auto castOp = value.getDefiningOp<memref::CastOp>()) {
    return getViewExtentBound(castOp.getSource(), dim);
  }
  if (auto subviewOp = value.getDefiningOp<memref::SubViewOp>()) {
    llvm::SmallBitVector dropped = subviewOp.getDroppedDims();
    int64_t sourceDim = 0;
    for (int64_t resultDim = -1;; ++sourceDim) {
      if (!dropped.test(sourceDim) && ++resultDim == dim) {
        break;
      }
    }
    return getViewExtentBound(subviewOp.getSource(), sourceDim);
  }
  return failure();
}

// An upper bound of dimension `dim` of the memref `value`: its static size,
// or the tighter of the value-bounds analysis and the view-extent bound.
FailureOr<int64_t> getDimensionUpperBound(Value value, int64_t dim) {
  auto type = cast<ShapedType>(value.getType());
  if (!type.isDynamicDim(dim)) {
    return type.getDimSize(dim);
  }
  // Transposition changes dimension numbers but preserves each extent,
  // including the bounds proved for a ragged tile of the original view.
  if (auto transpose = value.getDefiningOp<memref::TransposeOp>())
    return getDimensionUpperBound(
        transpose.getIn(), transpose.getPermutation().getDimPosition(dim));
  FailureOr<int64_t> upperBound =
      ValueBoundsConstraintSet::computeConstantBound(
          presburger::BoundType::UB, {value, dim}, /*stopCondition=*/nullptr,
          ValueBoundsOptions{/*closedUB=*/true});
  FailureOr<int64_t> extent = getViewExtentBound(value, dim);
  if (succeeded(extent)) {
    upperBound =
        succeeded(upperBound) ? std::min(*upperBound, *extent) : *extent;
  }
  return upperBound;
}

// Checks the kernel call that lowers `op` against the kernel's contract
// (HmxKernelContracts.h). Dynamic matrix extents are replaced by their proven
// upper bounds; anything else the call needs and the types do not give fails.
template <typename CallT>
LogicalResult
verifyKernelContract(Operation *op, const CallT &call,
                     std::optional<std::string> (*check)(const CallT &)) {
  if (std::optional<std::string> error = check(call)) {
    return op->emitOpError() << "violates the HMX kernel contract: " << *error;
  }
  return success();
}

std::optional<int64_t> boundOrUnknown(Value value, int64_t dim) {
  FailureOr<int64_t> bound = getDimensionUpperBound(value, dim);
  return succeeded(bound) ? *bound : IREE::Hexagon::kUnknownHmxKernelArgument;
}

LogicalResult verifyPackKernelContract(IREE::Hexagon::HmxPackOp op) {
  auto sourceType = cast<MemRefType>(op.getSource().getType());
  int64_t batchRank = sourceType.getRank() - 2;
  int64_t dim = op.getDim();
  return verifyKernelContract(
      op,
      IREE::Hexagon::getHmxPackKernelCall(
          sourceType, cast<MemRefType>(op.getDest().getType()), dim,
          boundOrUnknown(op.getSource(), batchRank + dim),
          boundOrUnknown(op.getSource(), batchRank + 1 - dim)),
      &IREE::Hexagon::checkHmxPackKernelCall);
}

LogicalResult verifyUnpackKernelContract(IREE::Hexagon::HmxUnpackOp op) {
  auto destType = cast<MemRefType>(op.getDest().getType());
  int64_t batchRank = destType.getRank() - 2;
  return verifyKernelContract(op,
                              IREE::Hexagon::getHmxUnpackKernelCall(
                                  cast<MemRefType>(op.getSource().getType()),
                                  destType, op.getMode(),
                                  boundOrUnknown(op.getDest(), batchRank),
                                  boundOrUnknown(op.getDest(), batchRank + 1)),
                              &IREE::Hexagon::checkHmxUnpackKernelCall);
}

// The pack kernel reads source rows at any element address (f16), and writes
// a 2048-aligned, contiguous tile grid; the rest is its argument contract,
// which also requires the grid to cover the source's proven extents.
LogicalResult verifyPackRuntimePreconditions(IREE::Hexagon::HmxPackOp op,
                                             DataFlowSolver &solver) {
  if (!op.getDest())
    return verifyRuntimeBufferPlacementAndAlignment(
        op, op.getSource(), "tile", IREE::Hexagon::kHmxAlignment, solver);
  auto sourceType = cast<MemRefType>(op.getSource().getType());
  auto packedType = cast<MemRefType>(op.getDest().getType());
  if (failed(verifyRuntimeBufferPlacementAndAlignment(
          op, op.getSource(), "source",
          IREE::Hexagon::getHmxElementSizeBytes(sourceType.getElementType()),
          solver)) ||
      failed(verifyRuntimeBufferPlacementAndAlignment(
          op, op.getDest(), "destination",
          IREE::Hexagon::getHmxTileAlignment(packedType), solver))) {
    return failure();
  }
  if (!cast<MemRefType>(op.getDest().getType()).getLayout().isIdentity()) {
    return op.emitOpError(
               "destination must be a contiguous [..., 16, 32, 2] tile grid"),
           failure();
  }
  return verifyPackKernelContract(op);
}

// The unpack kernels read a 2048-aligned, contiguous read-out grid (or one
// tile of it), and write destination rows at any element address; the rest is
// their argument contract, which also requires the grid to cover the
// destination's proven extents.
LogicalResult verifyUnpackRuntimePreconditions(IREE::Hexagon::HmxUnpackOp op,
                                               DataFlowSolver &solver) {
  if (!op.getDest())
    return verifyRuntimeBufferPlacementAndAlignment(
        op, op.getSource(), "tile", IREE::Hexagon::kHmxAlignment, solver);
  auto sourceType = cast<MemRefType>(op.getSource().getType());
  auto destType = cast<MemRefType>(op.getDest().getType());
  int64_t elementBytes =
      IREE::Hexagon::getHmxElementSizeBytes(destType.getElementType());
  if (failed(verifyRuntimeBufferPlacementAndAlignment(
          op, op.getSource(), "source", IREE::Hexagon::kHmxAlignment,
          solver)) ||
      failed(verifyRuntimeBufferPlacementAndAlignment(
          op, op.getDest(), "destination", elementBytes, solver))) {
    return failure();
  }
  // A grid must be fully contiguous, which for the verified [..., 16, 32, 2]
  // shape already implies the per-tile strides. A rank-3 tile is a subview of
  // one, so only its innermost strides can be required.
  bool sourceIsTile = sourceType.getRank() == IREE::Hexagon::kHmxTileRank;
  if (sourceIsTile ? !hasContiguousTileSuffixLayout(sourceType)
                   : !sourceType.getLayout().isIdentity()) {
    return op.emitOpError(
               "source must use a contiguous [..., 16, 32, 2] tile layout"),
           failure();
  }
  return verifyUnpackKernelContract(op);
}

LogicalResult
verifyAccSetupReadRuntimePreconditions(IREE::Hexagon::HmxAccSetupReadOp op,
                                       DataFlowSolver &solver) {
  if (failed(verifyRuntimeBufferPlacementAndAlignment(
          op, op.getConfig(), "config", IREE::Hexagon::kHmxAlignment,
          solver))) {
    return failure();
  }
  auto type = cast<MemRefType>(op.getConfig().getType());
  if (!hasUnitInnerStride(type)) {
    return op.emitOpError("config must be contiguous"), failure();
  }
  return success();
}

LogicalResult verifyMmaRuntimePreconditions(IREE::Hexagon::HmxMmaOp op,
                                            DataFlowSolver &solver) {
  SmallVector<StringRef> roles = {"lhs", "rhs"};
  for (auto [value, role] :
       llvm::zip_equal(ValueRange{op.getLhs(), op.getRhs()}, roles)) {
    auto type = cast<MemRefType>(value.getType());
    if (failed(verifyRuntimeBufferPlacementAndAlignment(
            op, value, role, IREE::Hexagon::getHmxTileAlignment(type),
            solver))) {
      return failure();
    }
    if (!hasContiguousTileSuffixLayout(type)) {
      return op.emitOpError()
                 << role << " must be one contiguous [16, 32, 2] HMX tile",
             failure();
    }
  }
  return success();
}

LogicalResult verifyAccReadRuntimePreconditions(IREE::Hexagon::HmxAccReadOp op,
                                                DataFlowSolver &solver) {
  if (failed(verifyRuntimeBufferPlacementAndAlignment(
          op, op.getDest(), "destination", IREE::Hexagon::kHmxAlignment,
          solver))) {
    return failure();
  }
  auto type = cast<MemRefType>(op.getDest().getType());
  if (!hasContiguousTileSuffixLayout(type)) {
    return op.emitOpError(
               "destination must be a contiguous [16, 32, 2] HMX tile"),
           failure();
  }
  if (Value config = op.getConfig()) {
    auto configType = cast<MemRefType>(config.getType());
    if (failed(verifyRuntimeBufferPlacementAndAlignment(
            op, config, "config",
            IREE::Hexagon::getHmxTileAlignment(configType), solver)))
      return failure();
    if (!hasContiguousTileSuffixLayout(configType))
      return op.emitOpError("config must be one contiguous weight tile"),
             failure();
  }
  return success();
}

LogicalResult verifyHmxRuntimeBufferPreconditions(FunctionOpInterface funcOp,
                                                  DataFlowSolver &solver) {
  LogicalResult result = success();
  funcOp.walk([&](Operation *op) {
    LogicalResult opResult =
        llvm::TypeSwitch<Operation *, LogicalResult>(op)
            .Case<IREE::Hexagon::HmxPackOp>([&](auto op) {
              return verifyPackRuntimePreconditions(op, solver);
            })
            .Case<IREE::Hexagon::HmxUnpackOp>([&](auto op) {
              return verifyUnpackRuntimePreconditions(op, solver);
            })
            .Case<IREE::Hexagon::HmxAccSetupReadOp>([&](auto op) {
              return verifyAccSetupReadRuntimePreconditions(op, solver);
            })
            .Case<IREE::Hexagon::HmxMmaOp>([&](auto op) {
              return verifyMmaRuntimePreconditions(op, solver);
            })
            .Case<IREE::Hexagon::HmxAccReadOp>([&](auto op) {
              return verifyAccReadRuntimePreconditions(op, solver);
            })
            .Default([](Operation *) { return success(); });
    if (failed(opResult)) {
      result = failure();
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return result;
}

LogicalResult
verifyHmxRuntimeLoweringPreconditions(FunctionOpInterface funcOp) {
  // TODO: I have triggered many bugs between the codegen and the expected
  // shape from the microkernels that were difficult to debug. Therefore, I
  // have added verification between the expected input and the
  // generated one (note that the actual logic of this file is minimal
  // compared to the verification process). I believe this should be
  // generalized to more microkernels and standardized instead of being an
  // ad-hoc check in this file.
  DataFlowSolver solver;
  solver.load<dataflow::DeadCodeAnalysis>();
  solver.load<dataflow::SparseConstantPropagation>();
  solver.load<dataflow::IntegerDivisibilityAnalysis>();
  if (failed(solver.initializeAndRun(funcOp))) {
    funcOp.emitError("failed to analyze HMX alignment divisibility");
    return failure();
  }
  return verifyHmxRuntimeBufferPreconditions(funcOp, solver);
}

LogicalResult verifyHmxRuntimeABI(ModuleOp moduleOp) {
  for (func::FuncOp funcOp : moduleOp.getOps<func::FuncOp>()) {
    if (failed(verifyHmxRuntimeLoweringPreconditions(funcOp))) {
      return failure();
    }
  }
  return success();
}

struct HexagonVerifyHmxRuntimeABIPass final
    : public impl::HexagonVerifyHmxRuntimeABIPassBase<
          HexagonVerifyHmxRuntimeABIPass> {
  void runOnOperation() override {
    if (failed(verifyHmxRuntimeABI(getOperation()))) {
      return signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::hexagon::codegen
