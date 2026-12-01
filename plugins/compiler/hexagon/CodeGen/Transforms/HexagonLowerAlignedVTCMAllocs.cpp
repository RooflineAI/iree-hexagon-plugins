// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/Passes.h"

#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONLOWERALIGNEDVTCMALLOCSPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

struct LowerAlignedVTCMAlloc final : OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp op,
                                PatternRewriter &rewriter) const override {
    MemRefType type = op.getType();
    std::optional<uint64_t> alignment = op.getAlignment();
    if (!alignment || type.getMemorySpaceAsInt() != 1 ||
        !type.hasStaticShape()) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<hexagonmem::AllocOp>(
        op, type, ValueRange{},
        rewriter.getI64IntegerAttr(static_cast<int64_t>(*alignment)));
    return success();
  }
};

struct HexagonLowerAlignedVTCMAllocsPass final
    : impl::HexagonLowerAlignedVTCMAllocsPassBase<
          HexagonLowerAlignedVTCMAllocsPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<hexagonmem::HexagonMemDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<LowerAlignedVTCMAlloc>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::hexagon::codegen
