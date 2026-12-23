// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/IR/HexagonOps.h"

#include "hexagon/CodeGen/IR/HexagonDialect.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SmallBitVector.h"

#define GET_OP_CLASSES
#include "hexagon/CodeGen/IR/HexagonOps.cpp.inc"

namespace mlir::iree_compiler::IREE::Hexagon {
namespace {

void addReadEffect(
    OpOperand *operand,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), operand,
                       SideEffects::DefaultResource::get());
}

void addWriteEffect(
    OpOperand *operand,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), operand,
                       SideEffects::DefaultResource::get());
}

} // namespace

void StageToVTCMOp::populateBoundsForShapedValueDim(
    Value value, int64_t dim, ValueBoundsConstraintSet &cstr) {
  assert(value == getResult() && "invalid value");
  // Staging moves the value, so its shape is the source's.
  cstr.bound(value)[dim] == cstr.getExpr(getSource(), dim);
}

void VTCMEmptyOp::populateBoundsForShapedValueDim(
    Value value, int64_t dim, ValueBoundsConstraintSet &cstr) {
  assert(value == getResult() && "invalid value");
  auto resultType = cast<RankedTensorType>(value.getType());
  if (!resultType.isDynamicDim(dim)) {
    cstr.bound(value)[dim] == resultType.getDimSize(dim);
    return;
  }
  cstr.bound(value)[dim] ==
      getDynamicSizes()[resultType.getDynamicDimIndex(dim)];
}

LogicalResult VTCMEmptyOp::verify() {
  auto resultType = cast<RankedTensorType>(getResult().getType());
  if (getDynamicSizes().size() != resultType.getNumDynamicDims()) {
    return emitOpError("expected ")
           << resultType.getNumDynamicDims()
           << " dynamic size operands for the result type, got "
           << getDynamicSizes().size();
  }
  return success();
}

namespace {

// Checks a buffer kernel call against its contract when every argument is
// known; the rest is proven by HexagonVerifyHmxRuntimeABIPass, which can bound
// dynamic extents.
template <typename CallT>
LogicalResult
verifyStaticKernelCall(Operation *op, const CallT &call,
                       std::optional<std::string> (*check)(const CallT &)) {
  if (!isKnownHmxKernelCall(call)) {
    return success();
  }
  if (std::optional<std::string> error = check(call)) {
    return op->emitOpError() << "violates the HMX kernel contract: " << *error;
  }
  return success();
}

LogicalResult verifyInPlaceGrid(Operation *op, Value grid, int64_t rows,
                                int64_t cols) {
  if (!isHmxInPlaceGrid(cast<MemRefType>(grid.getType()), rows, cols))
    return op->emitOpError("requires a contiguous f16 HMX grid matching the "
                           "logical extents within the in-place kernel limit");
  return verifyHmxBufferInVTCM(op, grid, "tile");
}

} // namespace

LogicalResult HmxPackOp::verify() {
  if (!getDest()) {
    if (getDim() > 1)
      return emitOpError("dim must be 0 or 1");
    if (!getRows() || !getCols())
      return emitOpError("in-place packing requires logical rows and cols");
    return verifyInPlaceGrid(getOperation(), getSource(), *getRows(),
                             *getCols());
  }
  if (getRows() || getCols())
    return emitOpError("packing into a separate destination derives rows and "
                       "cols from the source");
  auto sourceType = cast<MemRefType>(getSource().getType());
  auto destType = cast<MemRefType>(getDest().getType());
  if (failed(verifyHmxPackContract(getOperation(), sourceType, destType,
                                   getDim())) ||
      failed(verifyHmxBufferInVTCM(getOperation(), getSource(), "source")) ||
      failed(verifyHmxBufferInVTCM(getOperation(), getDest(), "destination"))) {
    return failure();
  }
  return verifyStaticKernelCall(
      getOperation(), getHmxPackKernelCall(sourceType, destType, getDim()),
      &checkHmxPackKernelCall);
}

LogicalResult TensorHmxPackOp::verify() {
  auto src = getSource().getType();
  auto dest = getDest().getType();
  if (failed(verifyHmxPackContract(getOperation(), src, dest, getDim())))
    return failure();
  if (getStageInPlace()) {
    auto grid = MemRefType::get(dest.getShape(), dest.getElementType());
    auto matrix = src.getShape().take_back(2);
    if (!src.hasStaticShape() ||
        !isHmxInPlaceGrid(grid, matrix[getDim()], matrix[1 - getDim()]))
      return emitOpError("stage_in_place requires a static logical matrix and "
                         "its exact padded in-place grid");
  }
  return success();
}

// `bias` is added before the f16 rounding, which an i32 read-out does not have.
static LogicalResult verifyNoS8Bias(Operation *op, Type lhs, FloatAttr bias) {
  if (bias && getElementTypeOrSelf(lhs).isInteger(8))
    return op->emitOpError("an i8 matmul takes no bias");
  return success();
}

LogicalResult HmxMatmulOp::verify() {
  if (failed(verifyNoS8Bias(getOperation(), getLhs().getType(), getBiasAttr())))
    return failure();
  if (failed(verifyHmxMatmulContract(getOperation(), getLhs().getType(),
                                     getRhs().getType(), getAcc().getType(),
                                     /*allowSingleTileAccumulator=*/true))) {
    return failure();
  }
  for (auto [value, role] :
       {std::pair{getLhs(), "lhs"}, std::pair{getRhs(), "rhs"},
        std::pair{getAcc(), "accumulator"}}) {
    if (failed(verifyHmxBufferInVTCM(getOperation(), value, role))) {
      return failure();
    }
  }
  return success();
}

LogicalResult TensorHmxMatmulOp::verify() {
  if (failed(verifyNoS8Bias(getOperation(), getLhs().getType(), getBiasAttr())))
    return failure();
  return verifyHmxMatmulContract(getOperation(), getLhs().getType(),
                                 getRhs().getType(), getAcc().getType(),
                                 /*allowSingleTileAccumulator=*/false);
}

LogicalResult HmxUnpackOp::verify() {
  if (!getDest()) {
    if (getMode() != HmxReadoutMode::Overwrite)
      return emitOpError("in-place unpacking requires overwrite mode");
    if (!getRows() || !getCols())
      return emitOpError("in-place unpacking requires logical rows and cols");
    return verifyInPlaceGrid(getOperation(), getSource(), *getRows(),
                             *getCols());
  }
  if (getRows() || getCols())
    return emitOpError("unpacking into a separate destination derives rows and "
                       "cols from the destination");
  auto sourceType = cast<MemRefType>(getSource().getType());
  auto destType = cast<MemRefType>(getDest().getType());
  if (failed(verifyHmxUnpackContract(getOperation(), sourceType, destType)) ||
      failed(verifyHmxBufferInVTCM(getOperation(), getSource(), "source")) ||
      failed(verifyHmxBufferInVTCM(getOperation(), getDest(), "destination"))) {
    return failure();
  }
  return verifyStaticKernelCall(
      getOperation(), getHmxUnpackKernelCall(sourceType, destType, getMode()),
      &checkHmxUnpackKernelCall);
}

unsigned TensorHmxUnpackOp::getDestDim(unsigned logicalDim) {
  auto permutation = getPermutation();
  if (!permutation)
    return logicalDim;
  return llvm::find(*permutation, logicalDim) - permutation->begin();
}

RankedTensorType TensorHmxUnpackOp::getLogicalDestType() {
  auto dest = getDest().getType();
  SmallVector<int64_t> shape;
  for (int64_t dim = 0; dim < dest.getRank(); ++dim)
    shape.push_back(dest.getDimSize(getDestDim(dim)));
  return dest.clone(shape);
}

LogicalResult TensorHmxUnpackOp::verify() {
  if (auto perm = getPermutation()) {
    int64_t rank = getDest().getType().getRank();
    llvm::SmallBitVector seen(rank);
    if (rank == 0 || static_cast<int64_t>(perm->size()) != rank)
      return emitOpError("permutation must match the destination rank");
    for (int64_t dim : *perm) {
      if (dim < 0 || dim >= rank || seen.test(dim))
        return emitOpError(
            "permutation must contain every destination axis once");
      seen.set(dim);
    }
    if (perm->back() != rank - 1)
      return emitOpError("permutation must preserve the innermost dimension");
  }
  return verifyHmxUnpackContract(getOperation(), getSource().getType(),
                                 getLogicalDestType());
}

LogicalResult HmxAccSetupReadOp::verify() {
  auto configType = dyn_cast<MemRefType>(getConfig().getType());
  if (!configType || configType.getRank() != 1 ||
      !configType.getElementType().isInteger(8) ||
      ShapedType::isDynamic(configType.getDimSize(0)) ||
      configType.getDimSize(0) < kHmxConfigBytes) {
    return emitOpError("config must be a static rank-1 i8 memref containing at "
                       "least 256 bytes");
  }
  return success();
}

LogicalResult HmxMmaOp::verify() {
  if (isHmxS32Accumulator(getAccIn().getType())) {
    for (auto [value, role, tileRole, shape] :
         {std::tuple{getLhs(), "lhs", HmxTileRole::Activation, "[16, 32, 4]"},
          std::tuple{getRhs(), "rhs", HmxTileRole::Weight, "[8, 32, 4]"}}) {
      if (!isHmxS8SingleTile(cast<MemRefType>(value.getType()), tileRole,
                             /*allowSingletonGrid=*/true))
        return emitOpError()
               << role << " must be one i8 " << shape << " HMX tile";
    }
    return success();
  }
  auto verifySide = [&](Value value, StringRef role) {
    // Tiling reduces a grid to one tile without dropping its rank, so both the
    // rank-3 tile and a singleton rank-5 grid reach the MMA.
    return verifyHmxSingleF16Tile(getOperation(),
                                  cast<MemRefType>(value.getType()), role,
                                  /*allowSingletonGrid=*/true);
  };
  if (failed(verifySide(getLhs(), "lhs"))) {
    return failure();
  }
  if (failed(verifySide(getRhs(), "rhs"))) {
    return failure();
  }
  // Keep operand/accumulator compatibility separate from type legality so new
  // hardware accumulator modes cannot be paired with the f16 MMA by accident.
  // Only `accIn` needs checking: `AllTypesMatch<["accIn", "accOut"]>` in the
  // operation definition already ties the result accumulator to it.
  if (!isHmxAccumulator(getAccIn().getType())) {
    return emitOpError("input and result accumulators must have type "
                       "!iree_hexagon.hmx.acc<32x32xf32>");
  }
  return success();
}

LogicalResult HmxAccReadOp::verify() {
  auto destType = cast<MemRefType>(getDest().getType());
  if (isHmxS32Accumulator(getAcc().getType())) {
    if (!isHmxS8SingleTile(destType, HmxTileRole::Readout,
                           /*allowSingletonGrid=*/false))
      return emitOpError("destination must be one i32 [16, 32, 4] HMX tile");
    if (!getConfig() ||
        !isHmxS8SingleTile(cast<MemRefType>(getConfig().getType()),
                           HmxTileRole::Weight, /*allowSingletonGrid=*/true))
      return emitOpError("an i32 accumulator needs a config, the i8 "
                         "[8, 32, 4] tile after the weights");
    return success();
  }
  if (getConfig())
    return emitOpError("only an i32 accumulator takes a config");
  // The legal accumulator set may grow independently of this f16 read format.
  if (!isHmxAccumulator(getAcc().getType())) {
    return emitOpError(
        "accumulator must have type !iree_hexagon.hmx.acc<32x32xf32>");
  }
  return verifyHmxSingleF16Tile(getOperation(), destType, "destination",
                                /*allowSingletonGrid=*/false);
}

void HmxPackOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  addReadEffect(&getSourceMutable(), effects);
  // The write targets the last operand in both forms: dest when present,
  // otherwise the same grid that supplies the compact input.
  addWriteEffect(&getOperation()->getOpOperands().back(), effects);
}

void HmxMatmulOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  addReadEffect(&getLhsMutable(), effects);
  addReadEffect(&getRhsMutable(), effects);
  addWriteEffect(&getAccMutable(), effects);
}

void HmxUnpackOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  addReadEffect(&getSourceMutable(), effects);
  OpOperand *output = &getOperation()->getOpOperands().back();
  if (getDest() && getMode() == HmxReadoutMode::Accumulate)
    addReadEffect(output, effects);
  addWriteEffect(output, effects);
}

namespace {

/// An HMX op whose init is never read (pack, matmul) needs only storage of the
/// init's type there. When the init is a slice of an empty VTCM value, use an
/// empty VTCM value of the slice's type instead: tiling a matmul to one output
/// tile then reads out into a one-tile (2 KB) temporary, not into a slice of
/// the whole read-out grid. Only the init of such an op is replaced, so no
/// in-place relation between the slice and its source is lost.
template <typename OpTy>
struct EmptyInitFromSliceOfVTCMEmpty final : OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    OpOperand *init = op.getDpsInitOperand(0);
    auto sliceOp = init->get().template getDefiningOp<tensor::ExtractSliceOp>();
    if (!sliceOp ||
        !sliceOp.getSource().template getDefiningOp<VTCMEmptyOp>()) {
      return failure();
    }
    // The dynamic sizes of the kept (not rank-reduced) dims, in order.
    RankedTensorType resultType = sliceOp.getResultType();
    llvm::SmallBitVector dropped = sliceOp.getDroppedDims();
    SmallVector<Value> dynamicSizes;
    for (auto [dim, size] : llvm::enumerate(sliceOp.getMixedSizes())) {
      if (!dropped.test(dim)) {
        if (auto value = dyn_cast<Value>(size)) {
          dynamicSizes.push_back(value);
        }
      }
    }
    if (static_cast<int64_t>(dynamicSizes.size()) !=
        resultType.getNumDynamicDims()) {
      return failure();
    }
    auto empty = VTCMEmptyOp::create(rewriter, sliceOp.getLoc(), resultType,
                                     dynamicSizes);
    rewriter.modifyOpInPlace(op, [&] { init->set(empty); });
    return success();
  }
};

} // namespace

bool isVTCMTensor(Value value) {
  while (true) {
    if (auto slice = value.getDefiningOp<tensor::ExtractSliceOp>()) {
      value = slice.getSource();
      continue;
    }
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      auto loop =
          dyn_cast<LoopLikeOpInterface>(argument.getOwner()->getParentOp());
      OpOperand *init = loop ? loop.getTiedLoopInit(argument) : nullptr;
      if (!init) {
        return false;
      }
      value = init->get();
      continue;
    }
    if (auto pack = value.getDefiningOp<TensorHmxPackOp>()) {
      value = pack.getDest();
      continue;
    }
    return value.getDefiningOp<VTCMEmptyOp>() ||
           value.getDefiningOp<StageToVTCMOp>();
  }
}

bool hasUnitElementStride(Value value, int64_t dim) {
  while (true) {
    if (auto slice = value.getDefiningOp<tensor::ExtractSliceOp>()) {
      // The source dimension that `dim` of the slice takes.
      llvm::SmallBitVector dropped = slice.getDroppedDims();
      int64_t sourceDim = -1;
      for (int64_t resultDim = -1; resultDim < dim;) {
        if (!dropped.test(++sourceDim)) {
          ++resultDim;
        }
      }
      if (!isOneInteger(slice.getMixedStrides()[sourceDim])) {
        return false;
      }
      value = slice.getSource();
      dim = sourceDim;
      continue;
    }
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      auto loop =
          dyn_cast<LoopLikeOpInterface>(argument.getOwner()->getParentOp());
      OpOperand *init = loop ? loop.getTiedLoopInit(argument) : nullptr;
      if (!init) {
        return false;
      }
      value = init->get();
      continue;
    }
    if (!value.getDefiningOp<VTCMEmptyOp>() &&
        !value.getDefiningOp<StageToVTCMOp>()) {
      return false;
    }
    ArrayRef<int64_t> shape =
        cast<RankedTensorType>(value.getType()).getShape();
    return llvm::all_of(shape.drop_front(dim + 1),
                        [](int64_t size) { return size == 1; });
  }
}

void TensorHmxPackOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                  MLIRContext *context) {
  results.add<EmptyInitFromSliceOfVTCMEmpty<TensorHmxPackOp>>(context);
}

void TensorHmxMatmulOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                    MLIRContext *context) {
  results.add<EmptyInitFromSliceOfVTCMEmpty<TensorHmxMatmulOp>>(context);
}

/// Registers the operations generated from HexagonOps.td with the dialect.
void IREEHexagonDialect::registerOperations() {
  addOperations<
#define GET_OP_LIST
#include "hexagon/CodeGen/IR/HexagonOps.cpp.inc"
      >();
}

} // namespace mlir::iree_compiler::IREE::Hexagon
