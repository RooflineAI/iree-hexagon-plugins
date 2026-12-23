// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Simplifies scalar code in the bodies of linalg ops that would keep them from
// being vectorized well. Runs before strategy selection, which looks for
// gathers and 64-bit values in the bodies.
//
// Attention masks need all three patterns: an index that is wrapped if it is
// negative hides a contiguous load, the causal mask compares indices as i64,
// and "is the whole row masked" is a reduction over booleans stored as i8.

#include "hexagon/CodeGen/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONSIMPLIFYLINALGBODIESPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

/// Folds `index < 0` and `index >= 0` for a `linalg.index`.
struct FoldSignOfLinalgIndex final : OpRewritePattern<arith::CmpIOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(arith::CmpIOp cmp,
                                PatternRewriter &rewriter) const override {
    Value lhs = cmp.getLhs();
    if (auto cast = lhs.getDefiningOp<arith::IndexCastOp>()) {
      // Narrowing can set the sign bit, e.g. index 128 becomes -128 in i8.
      if (!lhs.getType().isInteger(64))
        return failure();
      lhs = cast.getIn();
    }
    if (!lhs.getDefiningOp<linalg::IndexOp>() ||
        !matchPattern(cmp.getRhs(), m_Zero()))
      return failure();
    bool result;
    if (cmp.getPredicate() == arith::CmpIPredicate::slt)
      result = false;
    else if (cmp.getPredicate() == arith::CmpIPredicate::sge)
      result = true;
    else
      return failure();
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        cmp, rewriter.getBoolAttr(result));
    return success();
  }
};

/// Compares two indices directly instead of their values cast to i64. The cast
/// extends the sign, so this holds for signed predicates and equality.
struct CompareIndicesWithoutCast final : OpRewritePattern<arith::CmpIOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(arith::CmpIOp cmp,
                                PatternRewriter &rewriter) const override {
    auto lhs = cmp.getLhs().getDefiningOp<arith::IndexCastOp>();
    auto rhs = cmp.getRhs().getDefiningOp<arith::IndexCastOp>();
    if (!lhs || !rhs || !cmp.getLhs().getType().isInteger(64) ||
        !lhs.getIn().getType().isIndex() || !rhs.getIn().getType().isIndex())
      return failure();
    switch (cmp.getPredicate()) {
    case arith::CmpIPredicate::ult:
    case arith::CmpIPredicate::ule:
    case arith::CmpIPredicate::ugt:
    case arith::CmpIPredicate::uge:
      return failure();
    default:
      break;
    }
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(cmp, cmp.getPredicate(),
                                               lhs.getIn(), rhs.getIn());
    return success();
  }
};

/// extui(andi(a, trunci(b))) -> andi(extui(a), b), for an i1 `a`. The extended
/// `a` is 0 or 1, so the upper bits of `b` do not matter. If `b` is the
/// accumulator, the vectorizer then sees an `and` reduction.
struct AndOnWideBooleans final : OpRewritePattern<arith::ExtUIOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(arith::ExtUIOp ext,
                                PatternRewriter &rewriter) const override {
    auto andOp = ext.getIn().getDefiningOp<arith::AndIOp>();
    if (!andOp || !andOp->hasOneUse() || !andOp.getType().isInteger(1))
      return failure();
    Value narrow = andOp.getLhs();
    auto trunc = andOp.getRhs().getDefiningOp<arith::TruncIOp>();
    if (!trunc) {
      narrow = andOp.getRhs();
      trunc = andOp.getLhs().getDefiningOp<arith::TruncIOp>();
    }
    if (!trunc || trunc.getIn().getType() != ext.getType())
      return failure();
    Value wide =
        arith::ExtUIOp::create(rewriter, ext.getLoc(), ext.getType(), narrow);
    rewriter.replaceOpWithNewOp<arith::AndIOp>(ext, wide, trunc.getIn());
    return success();
  }
};

struct HexagonSimplifyLinalgBodiesPass final
    : public impl::HexagonSimplifyLinalgBodiesPassBase<
          HexagonSimplifyLinalgBodiesPass> {
  void runOnOperation() override {
    SmallVector<Operation *> ops;
    getOperation().walk([&](linalg::GenericOp generic) {
      generic.getBody()->walk([&](Operation *op) {
        if (isa<arith::ArithDialect>(op->getDialect()))
          ops.push_back(op);
      });
    });
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldSignOfLinalgIndex, CompareIndicesWithoutCast,
                 AndOnWideBooleans>(&getContext());
    (void)applyOpPatternsGreedily(ops, std::move(patterns));
  }
};

} // namespace

} // namespace mlir::iree_compiler::hexagon::codegen
