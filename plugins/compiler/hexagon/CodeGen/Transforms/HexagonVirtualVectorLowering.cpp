// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Derived from Codegen/LLVMCPU/LLVMCPUVirtualVectorLowering.cpp at IREE
// revision a45adeaa6115e446c898e6eb21fb6edc0e65ddc4.

#include "hexagon/CodeGen/Passes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/Transforms/Transforms.h"
#include "iree/compiler/Codegen/Dialect/VectorExt/IR/VectorExtOps.h"
#include "iree/compiler/Codegen/Dialect/VectorExt/Transforms/Transforms.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/Transforms/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/StringSwitch.h"

#define DEBUG_TYPE "iree-hexagon-virtual-vector-lowering"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONVIRTUALVECTORLOWERINGPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

// Returns true if `type` is a row-major contiguous memref. For such memrefs the
// per-dimension form `[i0, ..., i_{k-1} + idx]` and the linearize/delinearize
// form address the same byte for each lane. Identity-layout memrefs (with
// static or dynamic shape) qualify by construction; an explicit strided layout
// qualifies only when its strides form the row-major contiguous sequence,
// which currently requires a static shape.
static bool isRowMajorContiguousMemRef(MemRefType type) {
  if (type.getLayout().isIdentity()) {
    return true;
  }
  return memref::isStaticShapeAndContiguousRowMajor(type);
}

// IREE-local override of upstream `Gather1DToConditionalLoads` (in
// mlir/lib/Dialect/Vector/Transforms/LowerVectorGather.cpp). Registered with
// higher benefit alongside the upstream pattern so that this version takes
// precedence on its target case (a rank > 1 row-major contiguous memref base)
// and the upstream pattern handles every other case.
//
// Upstream emits, per lane, a
// `delinearize(linearize(offsets, shape) + idx, shape)` to produce N-D load
// indices. It recovers the flatten index behavior from vectorization, which
// corrects the indices for strided memrefs. Because the "OOB access" needs to
// take strides into account, and it recovers the logical indices. It is a
// correct form for loading ops. However, it adds additional computation, which
// is not easy to remove, when it is a contiguous memref. For such cases, the
// vector.load -> LLVM dialect lowering linearizes the indices based on the
// strides, which results in the same physical address. Thus, the correction is
// not needed, because we rely on the vector -> LLVM lowering for the fixup.
// From the upstream doc, the value is target specific, so it is hard to
// upstream this "optimization".
// The root cause is the flatten index behavior of vectorization, and it is not
// an easy fix today.
struct ContiguousMemrefGather1DToConditionalLoads
    : OpRewritePattern<vector::GatherOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::GatherOp op,
                                PatternRewriter &rewriter) const override {
    VectorType resultTy = op.getType();
    if (resultTy.getRank() != 1) {
      return rewriter.notifyMatchFailure(op, "unsupported rank");
    }
    if (resultTy.isScalable()) {
      return rewriter.notifyMatchFailure(op, "not a fixed-width vector");
    }

    auto memType = dyn_cast<MemRefType>(op.getBase().getType());
    if (!memType) {
      return rewriter.notifyMatchFailure(op, "non-memref base");
    }
    if (memType.getRank() <= 1) {
      return rewriter.notifyMatchFailure(op, "rank-1 memref handled upstream");
    }
    if (!isRowMajorContiguousMemRef(memType)) {
      return rewriter.notifyMatchFailure(op, "not row-major contiguous");
    }

    Location loc = op.getLoc();
    Type elemTy = resultTy.getElementType();
    VectorType elemVecTy = VectorType::get({1}, elemTy);

    Value condMask = op.getMask();
    Value base = op.getBase();
    Value indexVec = rewriter.createOrFold<arith::IndexCastOp>(
        loc, op.getIndexVectorType().clone(rewriter.getIndexType()),
        op.getIndices());
    auto loadOffsets = llvm::to_vector(op.getOffsets());
    Value lastLoadOffset = loadOffsets.back();

    Value result = op.getPassThru();
    BoolAttr nontemporalAttr = nullptr;
    IntegerAttr alignmentAttr = op.getAlignmentAttr();

    for (int64_t i = 0, e = resultTy.getNumElements(); i < e; ++i) {
      int64_t thisIdx[1] = {i};
      Value condition =
          vector::ExtractOp::create(rewriter, loc, condMask, thisIdx);
      Value index = vector::ExtractOp::create(rewriter, loc, indexVec, thisIdx);
      loadOffsets.back() =
          rewriter.createOrFold<arith::AddIOp>(loc, lastLoadOffset, index);

      auto loadBuilder = [&](OpBuilder &b, Location loc) {
        Value load =
            vector::LoadOp::create(b, loc, elemVecTy, base, loadOffsets,
                                   nontemporalAttr, alignmentAttr);
        int64_t zeroIdx[1] = {0};
        Value extracted = vector::ExtractOp::create(b, loc, load, zeroIdx);
        Value newResult =
            vector::InsertOp::create(b, loc, extracted, result, thisIdx);
        scf::YieldOp::create(b, loc, newResult);
      };
      auto passThruBuilder = [result](OpBuilder &b, Location loc) {
        scf::YieldOp::create(b, loc, result);
      };

      result = scf::IfOp::create(rewriter, loc, condition,
                                 /*thenBuilder=*/loadBuilder,
                                 /*elseBuilder=*/passThruBuilder)
                   .getResult(0);
    }

    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Lowers an add-contraction whose reduction dimensions all have size 1, such
/// as the one a split reduction produces for a sum of products
/// (`vector<1x32xf32>, vector<1x32xf32> into vector<32xf32>`), to an
/// elementwise multiply and add. Upstream only does that with the
/// `ParallelArith` lowering, and only drops unit parallel dimensions, so with
/// `OuterProduct` such a contraction is unrolled into one scalar multiply-add
/// per lane. Under a `vector.mask`, the lanes outside the mask keep the
/// accumulator.
struct UnitReductionContractToElementwise final
    : OpRewritePattern<vector::ContractionOp> {
  using Base::Base;

  // Reshapes `value`, indexed by `map`, to the accumulator's shape: drops its
  // unit reduction dimensions and orders the rest as `accDims`.
  static FailureOr<Value> toAccShape(PatternRewriter &rewriter, Location loc,
                                     Value value, AffineMap map,
                                     ArrayRef<int64_t> accDims,
                                     ArrayRef<vector::IteratorType> iterators,
                                     VectorType accType) {
    auto type = cast<VectorType>(value.getType());
    SmallVector<int64_t> kept, shape;
    for (auto [i, expr] : llvm::enumerate(map.getResults())) {
      int64_t dim = cast<AffineDimExpr>(expr).getPosition();
      if (iterators[dim] == vector::IteratorType::reduction)
        continue;
      kept.push_back(dim);
      shape.push_back(type.getDimSize(i));
    }
    if (kept.size() != accDims.size())
      return failure();
    SmallVector<int64_t> permutation;
    for (int64_t dim : accDims) {
      auto it = llvm::find(kept, dim);
      if (it == kept.end())
        return failure();
      permutation.push_back(std::distance(kept.begin(), it));
    }
    Value result = vector::ShapeCastOp::create(
        rewriter, loc, VectorType::get(shape, type.getElementType()), value);
    if (!llvm::equal(permutation, llvm::seq<int64_t>(0, permutation.size())))
      result = vector::TransposeOp::create(rewriter, loc, result, permutation);
    if (cast<VectorType>(result.getType()).getShape() != accType.getShape())
      return failure();
    return result;
  }

  LogicalResult matchAndRewrite(vector::ContractionOp op,
                                PatternRewriter &rewriter) const override {
    auto accType = dyn_cast<VectorType>(op.getAccType());
    auto lhsType = op.getLhsType();
    if (!accType || op.getKind() != vector::CombiningKind::ADD ||
        lhsType.isScalable() || op.getRhsType() != lhsType ||
        accType.getElementType() != lhsType.getElementType())
      return rewriter.notifyMatchFailure(op, "not a same-type add contraction");
    SmallVector<vector::IteratorType> iterators = op.getIteratorTypesArray();
    SmallVector<int64_t> bounds;
    op.getIterationBounds(bounds);
    for (auto [iterator, bound] : llvm::zip_equal(iterators, bounds)) {
      if (iterator == vector::IteratorType::reduction && bound != 1)
        return rewriter.notifyMatchFailure(op, "a reduction is not unit");
    }
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    SmallVector<int64_t> accDims;
    for (AffineExpr expr : maps[2].getResults()) {
      auto dim = dyn_cast<AffineDimExpr>(expr);
      if (!dim)
        return failure();
      accDims.push_back(dim.getPosition());
    }
    for (AffineMap map : ArrayRef(maps).take_front(2)) {
      if (!map.isProjectedPermutation())
        return rewriter.notifyMatchFailure(op, "not a projected permutation");
    }

    auto maskOp = dyn_cast<vector::MaskOp>(op->getParentOp());
    if (maskOp && maskOp.hasPassthru())
      return rewriter.notifyMatchFailure(op, "masked with a passthru");
    Operation *root = maskOp ? maskOp.getOperation() : op.getOperation();
    Location loc = op.getLoc();
    rewriter.setInsertionPoint(root);
    FailureOr<Value> lhs = toAccShape(rewriter, loc, op.getLhs(), maps[0],
                                      accDims, iterators, accType);
    FailureOr<Value> rhs = toAccShape(rewriter, loc, op.getRhs(), maps[1],
                                      accDims, iterators, accType);
    if (failed(lhs) || failed(rhs))
      return rewriter.notifyMatchFailure(op, "an operand misses acc dims");
    Value acc = op.getAcc();
    Value result;
    if (isa<FloatType>(accType.getElementType())) {
      auto fmf = arith::FastMathFlags::contract;
      Value product = arith::MulFOp::create(rewriter, loc, *lhs, *rhs, fmf);
      result = arith::AddFOp::create(rewriter, loc, product, acc, fmf);
    } else {
      Value product = arith::MulIOp::create(rewriter, loc, *lhs, *rhs);
      result = arith::AddIOp::create(rewriter, loc, product, acc);
    }
    if (maskOp) {
      // The mask covers the iteration space, so it reshapes like an operand
      // indexed by the identity.
      AffineMap identity =
          AffineMap::getMultiDimIdentityMap(bounds.size(), op.getContext());
      FailureOr<Value> mask =
          toAccShape(rewriter, loc, maskOp.getMask(), identity, accDims,
                     iterators, accType.clone(rewriter.getI1Type()));
      if (failed(mask))
        return failure();
      result = arith::SelectOp::create(rewriter, loc, *mask, result, acc);
    }
    rewriter.replaceOp(root, result);
    return success();
  }
};

/// Rewrites a masked 1-D `vector.reduction` into a select of the reduction's
/// identity into the masked-off lanes, followed by an unmasked reduction. The
/// LLVM conversion turns a masked reduction into an `llvm.vp.reduce.*`
/// intrinsic, which carries no fast-math flags, so LLVM expands it into one
/// scalar operation per lane even when float reductions may be reassociated.
/// The unmasked reduction gets the reassociation flag and is lowered as a tree
/// of vector operations.
struct MaskedReductionToSelect final : OpRewritePattern<vector::MaskOp> {
  using Base::Base;

  /// Returns the value for the masked-off lanes, or null if there is none.
  /// It follows `llvm::getReductionIdentity`, which LLVM uses when it expands
  /// `llvm.vp.reduce.*`. The unmasked reduction keeps its fast-math flags, so
  /// the padding must not be a value those flags exclude: under `nnan` it is
  /// not NaN and under `ninf` it is not infinite. Float addition pads with
  /// -0.0, the only value that leaves a sum of negative zeros unchanged.
  /// `index` is rejected because its width depends on the target.
  static TypedAttr getPadding(vector::CombiningKind kind, Type elementType,
                              arith::FastMathFlags flags, Builder &builder) {
    using vector::CombiningKind;
    if (auto floatType = dyn_cast<FloatType>(elementType)) {
      const llvm::fltSemantics &semantics = floatType.getFloatSemantics();
      bool noNaNs =
          arith::bitEnumContainsAll(flags, arith::FastMathFlags::nnan);
      bool noInfs =
          arith::bitEnumContainsAll(flags, arith::FastMathFlags::ninf);
      // The value that never wins a max (negative) or a min (positive).
      // `maxnumf` and `minnumf` ignore a NaN operand, while `maximumf` and
      // `minimumf` propagate it.
      auto extreme = [&](bool negative, bool propagatesNaN) -> TypedAttr {
        if (!noNaNs && !propagatesNaN)
          return builder.getFloatAttr(floatType,
                                      APFloat::getQNaN(semantics, negative));
        if (!noInfs)
          return builder.getFloatAttr(floatType,
                                      APFloat::getInf(semantics, negative));
        return builder.getFloatAttr(floatType,
                                    APFloat::getLargest(semantics, negative));
      };
      switch (kind) {
      case CombiningKind::ADD:
        return builder.getFloatAttr(
            floatType, APFloat::getZero(semantics, /*Negative=*/true));
      case CombiningKind::MUL:
        return builder.getFloatAttr(floatType, 1.0);
      case CombiningKind::MAXNUMF:
        return extreme(/*negative=*/true, /*propagatesNaN=*/false);
      case CombiningKind::MINNUMF:
        return extreme(/*negative=*/false, /*propagatesNaN=*/false);
      case CombiningKind::MAXIMUMF:
        return extreme(/*negative=*/true, /*propagatesNaN=*/true);
      case CombiningKind::MINIMUMF:
        return extreme(/*negative=*/false, /*propagatesNaN=*/true);
      default:
        return {};
      }
    }
    auto intType = dyn_cast<IntegerType>(elementType);
    if (!intType)
      return {};
    unsigned width = intType.getWidth();
    switch (kind) {
    case CombiningKind::ADD:
    case CombiningKind::OR:
    case CombiningKind::XOR:
    case CombiningKind::MAXUI:
      return builder.getIntegerAttr(intType, APInt::getZero(width));
    case CombiningKind::MUL:
      return builder.getIntegerAttr(intType, APInt(width, 1));
    case CombiningKind::AND:
    case CombiningKind::MINUI:
      return builder.getIntegerAttr(intType, APInt::getAllOnes(width));
    case CombiningKind::MAXSI:
      return builder.getIntegerAttr(intType, APInt::getSignedMinValue(width));
    case CombiningKind::MINSI:
      return builder.getIntegerAttr(intType, APInt::getSignedMaxValue(width));
    default:
      return {};
    }
  }

  LogicalResult matchAndRewrite(vector::MaskOp maskOp,
                                PatternRewriter &rewriter) const override {
    auto reduction =
        dyn_cast_if_present<vector::ReductionOp>(maskOp.getMaskableOp());
    if (!reduction || maskOp.hasPassthru())
      return rewriter.notifyMatchFailure(maskOp, "not a masked reduction");
    VectorType vectorType = reduction.getSourceVectorType();
    if (vectorType.getRank() != 1 || vectorType.isScalable())
      return rewriter.notifyMatchFailure(maskOp, "not a fixed 1-D reduction");
    TypedAttr padding =
        getPadding(reduction.getKind(), vectorType.getElementType(),
                   reduction.getFastmath(), rewriter);
    if (!padding)
      return rewriter.notifyMatchFailure(maskOp, "no padding for the kind");
    Location loc = reduction.getLoc();
    rewriter.setInsertionPoint(maskOp);
    Value splat = arith::ConstantOp::create(
        rewriter, loc, DenseElementsAttr::get(vectorType, padding));
    Value selected = arith::SelectOp::create(rewriter, loc, maskOp.getMask(),
                                             reduction.getVector(), splat);
    rewriter.replaceOpWithNewOp<vector::ReductionOp>(
        maskOp, reduction.getKind(), selected, reduction.getAcc(),
        reduction.getFastmath());
    return success();
  }
};

class HexagonVirtualVectorLoweringPass
    : public impl::HexagonVirtualVectorLoweringPassBase<
          HexagonVirtualVectorLoweringPass> {
public:
  using Base::Base;
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<
        affine::AffineDialect, arith::ArithDialect, linalg::LinalgDialect,
        memref::MemRefDialect, scf::SCFDialect, tensor::TensorDialect,
        vector::VectorDialect, LLVM::LLVMDialect, IREE::Util::UtilDialect>();
  }
  void runOnOperation() override;
};

void HexagonVirtualVectorLoweringPass::runOnOperation() {
  MLIRContext *ctx = &getContext();
  mlir::FunctionOpInterface funcOp = getOperation();

  auto vectorMultiReductionLowering =
      vector::VectorMultiReductionLowering::InnerReduction;
  auto vectorContractLowering = vector::VectorContractLowering::OuterProduct;
  auto vectorTransferSplit =
      llvm::StringSwitch<vector::VectorTransferSplit>(
          splitVectorTransfersTo.getValue())
          .Case("none", vector::VectorTransferSplit::None)
          .Case("memref-copy", vector::VectorTransferSplit::MemRefCopy)
          .Case("vector-transfers", vector::VectorTransferSplit::VectorTransfer)
          .Default(vector::VectorTransferSplit::None);

  auto vectorTransformOptions =
      vector::VectorTransformsOptions()
          .setVectorTransformsOptions(vectorContractLowering)
          .setVectorMultiReductionLowering(vectorMultiReductionLowering)
          .setVectorTransferSplit(vectorTransferSplit);

  // Lower high-level vector operations using shared patterns.
  {
    RewritePatternSet patterns(ctx);
    vector::populateVectorToVectorCanonicalizationPatterns(patterns);

    // Unroll ND transfer_gather/scatter to rank 1, lower contiguous ones to
    // vector.transfer_read/write, lower rank-1 non-contiguous ones to
    // vector.gather/scatter.
    IREE::VectorExt::populateVectorTransferGatherScatterLoweringPatterns(
        patterns);
    IREE::VectorExt::TransferGatherOp::getCanonicalizationPatterns(patterns,
                                                                   ctx);
    IREE::VectorExt::TransferScatterOp::getCanonicalizationPatterns(patterns,
                                                                    ctx);
    IREE::VectorExt::populateLowerTransferGatherScatterToVectorPatterns(
        patterns);

    vector::populateVectorGatherToConditionalLoadPatterns(patterns);
    // Higher benefit so this takes precedence over the upstream
    // `Gather1DToConditionalLoads` on the contiguous-memref case it targets;
    // upstream still owns every other case (rank-1, scalable, tensor base,
    // non-row-major-contiguous memref).
    patterns.add<ContiguousMemrefGather1DToConditionalLoads>(ctx,
                                                             /*benefit=*/100);
    vector::populateVectorGatherLoweringPatterns(patterns);
    patterns.add<UnitReductionContractToElementwise>(ctx, /*benefit=*/2);
    patterns.add<MaskedReductionToSelect>(ctx);
    vector::populateVectorContractLoweringPatterns(
        patterns, vectorTransformOptions.vectorContractLowering,
        /*benefit=*/1,
        /*disableOuterProductLowering=*/false);
    // This pattern will transform vector loads whose elements are used in a
    // scalar fashion into scalar loads. This will let scalar loads to be folded
    // into broadcast/arithmetic operations and reduce register pressure.
    vector::populateScalarVectorTransferLoweringPatterns(
        patterns, /*benefit=*/1,
        /*allowMultipleUses=*/true);
    vector::populateVectorTransferPermutationMapLoweringPatterns(patterns);
    vector::populateVectorMultiReductionReorderPatterns(
        patterns, vectorMultiReductionLowering);
    vector::populateVectorMultiReductionFlatteningPatterns(
        patterns, vectorMultiReductionLowering);
    vector::populateVectorMultiReductionUnrollingPatterns(
        patterns, vectorMultiReductionLowering);
    populateVectorTransferFullPartialPatterns(patterns, vectorTransformOptions);

    // Lower vector-semantics `iree_codegen.inner_tiled` ops through their
    // kind interface: unroll non-unit iter dims, drop the now-unit iter
    // domain, then replace the op with the underlying operations emitted by
    // its kind. Note that the preceding
    // `DropVectorUnitDimsPass` only handles `vector.*` ops; the op-specific
    // `populateDropInnerTiledUnitDimsPatterns` here handles the iter
    // dimensions of `inner_tiled` itself, so they don't conflict.
    IREE::Codegen::populateUnrollInnerTiledPatterns(patterns);
    IREE::Codegen::populateDropInnerTiledUnitDimsPatterns(patterns);
    IREE::Codegen::populateLowerInnerTiledPatterns(patterns);

    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  // The `inner_tiled` lowering patterns above wrap their per-intrinsic ACC
  // distribute/reassemble in `IREE::Util::HoistableConversionOp` pairs so
  // those conversions can sink/hoist out of any reduction loop wrapping the
  // intrinsic. Cancel the surviving inverse pairs in this function — anything
  // that didn't get hoisted out is a trivial round-trip and folds away here.
  if (failed(IREE::Util::eliminateHoistableConversions(funcOp))) {
    return signalPassFailure();
  }
}
} // namespace
} // namespace mlir::iree_compiler::hexagon::codegen
