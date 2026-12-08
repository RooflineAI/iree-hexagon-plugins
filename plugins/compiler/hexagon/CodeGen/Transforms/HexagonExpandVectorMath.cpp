// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Expands vector math ops that HVX has no instruction for into ops it has.
//
// The Hexagon LLVM backend has no HVX lowering for a vector `llvm.floor` or
// `llvm.fma`, so it unrolls them into one scalar `floorf` call or one scalar
// fused multiply-add per lane. The polynomial approximations that
// iree-codegen-math-transform emits for exp, tanh, erf, log, ... are built
// from exactly these two ops, so every lane of every exp became scalar code.
//
//   * math.fma -> arith.mulf + arith.addf. This rounds the product before the
//     add. The fma ops reaching here come from those approximations, whose
//     own error (2^-22.5 relative for exp) dominates the extra half ulp; the
//     Cephes routines they are derived from use a separate multiply and add.
//   * math.floor -> integer operations on the bit pattern. Exact for every
//     input, including -0.0, subnormals, infinities and NaN, and independent
//     of how HVX rounds or flushes floating-point arithmetic.
//
// Scalar ops are left alone: the scalar core has a fused multiply-add, and a
// scalar floor is a single library call.

#include "hexagon/CodeGen/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONEXPANDVECTORMATHPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

static bool isFloatVector(Type type) {
  auto vectorType = dyn_cast<VectorType>(type);
  return vectorType && isa<FloatType>(vectorType.getElementType());
}

struct ExpandVectorFma final : OpRewritePattern<math::FmaOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(math::FmaOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatVector(op.getType())) {
      return rewriter.notifyMatchFailure(op, "not a float vector");
    }
    arith::FastMathFlags fastmath = op.getFastmath();
    Value product = arith::MulFOp::create(rewriter, op.getLoc(), op.getA(),
                                          op.getB(), fastmath);
    rewriter.replaceOpWithNewOp<arith::AddFOp>(op, product, op.getC(),
                                               fastmath);
    return success();
  }
};

// floor(x) on the bits u of x, with p mantissa bits and exponent bias B
// (the branch-free form of musl's floorf):
//
//   e = biased exponent of u - B          (unbiased exponent)
//   e < 0, |x| < 1:  +0 for x >= +0, -0 for x = -0, -1.0 for x < -0
//   otherwise:       m = (2^p - 1) >> clamp(e, 0, p)   (fraction bits)
//                    floor = (x < 0 ? u + m : u) & ~m
//
// Clearing the fraction bits truncates toward zero. For a negative x with a
// non-zero fraction, adding m first carries one unit into the integer part
// (and on into the exponent when needed), which rounds away from zero. For
// e >= p, which includes infinities and NaN, m is 0 and x is returned
// unchanged. The clamp also keeps every shift amount below the bit width.
struct ExpandVectorFloor final : OpRewritePattern<math::FloorOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(math::FloorOp op,
                                PatternRewriter &rewriter) const override {
    auto vectorType = dyn_cast<VectorType>(op.getType());
    if (!vectorType) {
      return rewriter.notifyMatchFailure(op, "not a vector");
    }
    auto floatType = dyn_cast<FloatType>(vectorType.getElementType());
    if (!floatType ||
        !(floatType.isF16() || floatType.isBF16() || floatType.isF32())) {
      return rewriter.notifyMatchFailure(op, "not f16, bf16 or f32");
    }

    Location loc = op.getLoc();
    unsigned width = floatType.getWidth();
    int64_t mantissaBits = floatType.getFPMantissaWidth() - 1;
    int64_t bias = -(
        llvm::APFloat::semanticsMinExponent(floatType.getFloatSemantics()) - 1);
    int64_t exponentMask = (int64_t(1) << (width - 1 - mantissaBits)) - 1;
    int64_t fractionMask = (int64_t(1) << mantissaBits) - 1;
    int64_t signMask = int64_t(1) << (width - 1);
    int64_t minusOne = signMask | (bias << mantissaBits);

    auto intType = vectorType.clone(rewriter.getIntegerType(width));
    // Bit patterns are given as non-negative values below 2^width, or as -1.
    auto cst = [&](int64_t value) -> Value {
      llvm::APInt bits(width, value, /*isSigned=*/value < 0);
      return arith::ConstantOp::create(
          rewriter, loc,
          DenseElementsAttr::get(intType, rewriter.getIntegerAttr(
                                              intType.getElementType(), bits)));
    };
    using Pred = arith::CmpIPredicate;

    Value bits =
        arith::BitcastOp::create(rewriter, loc, intType, op.getOperand());
    Value isNegative =
        arith::CmpIOp::create(rewriter, loc, Pred::slt, bits, cst(0));
    Value biasedExponent = arith::AndIOp::create(
        rewriter, loc,
        arith::ShRUIOp::create(rewriter, loc, bits, cst(mantissaBits)),
        cst(exponentMask));
    Value exponent =
        arith::SubIOp::create(rewriter, loc, biasedExponent, cst(bias));

    // |x| >= 1: clear the fraction bits, after rounding negatives away from 0.
    Value shift = arith::MinSIOp::create(
        rewriter, loc, arith::MaxSIOp::create(rewriter, loc, exponent, cst(0)),
        cst(mantissaBits));
    Value fraction =
        arith::ShRUIOp::create(rewriter, loc, cst(fractionMask), shift);
    Value rounded = arith::SelectOp::create(
        rewriter, loc, isNegative,
        arith::AddIOp::create(rewriter, loc, bits, fraction), bits);
    Value integral = arith::AndIOp::create(
        rewriter, loc, rounded,
        arith::XOrIOp::create(rewriter, loc, fraction, cst(-1)));

    // |x| < 1: the result is +0, -0 or -1.0.
    Value magnitude =
        arith::AndIOp::create(rewriter, loc, bits, cst(signMask - 1));
    Value isNonZero =
        arith::CmpIOp::create(rewriter, loc, Pred::ne, magnitude, cst(0));
    Value negativeResult = arith::SelectOp::create(
        rewriter, loc, isNonZero, cst(minusOne), cst(signMask));
    Value small = arith::SelectOp::create(rewriter, loc, isNegative,
                                          negativeResult, cst(0));

    Value isSmall =
        arith::CmpIOp::create(rewriter, loc, Pred::slt, exponent, cst(0));
    Value result =
        arith::SelectOp::create(rewriter, loc, isSmall, small, integral);
    rewriter.replaceOpWithNewOp<arith::BitcastOp>(op, vectorType, result);
    return success();
  }
};

class HexagonExpandVectorMathPass final
    : public impl::HexagonExpandVectorMathPassBase<
          HexagonExpandVectorMathPass> {
public:
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ExpandVectorFma, ExpandVectorFloor>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::hexagon::codegen
