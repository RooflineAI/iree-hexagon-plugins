// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Test only: tiles HMX unpacks and fuses their producers with upstream SCF
// tile-and-fuse, to exercise the HMX ops' TilingInterface in lit tests.

#include "hexagon/CodeGen/IR/HexagonDialect.h"
#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONTESTHMXTILEANDFUSEPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

struct HexagonTestHmxTileAndFusePass final
    : impl::HexagonTestHmxTileAndFusePassBase<HexagonTestHmxTileAndFusePass> {
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, scf::SCFDialect,
                    tensor::TensorDialect, IREE::Hexagon::IREEHexagonDialect>();
  }

  void runOnOperation() override {
    FunctionOpInterface funcOp = getOperation();
    MLIRContext *context = &getContext();
    SmallVector<IREE::Hexagon::TensorHmxUnpackOp> unpacks;
    funcOp.walk(
        [&](IREE::Hexagon::TensorHmxUnpackOp op) { unpacks.push_back(op); });

    RewritePatternSet cleanup(context);
    tensor::ExtractSliceOp::getCanonicalizationPatterns(cleanup, context);
    tensor::populateMergeConsecutiveInsertExtractSlicePatterns(cleanup);
    IREE::Hexagon::TensorHmxPackOp::getCanonicalizationPatterns(cleanup,
                                                                context);
    IREE::Hexagon::TensorHmxMatmulOp::getCanonicalizationPatterns(cleanup,
                                                                  context);
    FrozenRewritePatternSet frozenCleanup(std::move(cleanup));

    IRRewriter rewriter(context);
    for (IREE::Hexagon::TensorHmxUnpackOp unpack : unpacks) {
      scf::SCFTilingOptions tilingOptions;
      tilingOptions.setTileSizes(getAsIndexOpFoldResult(
          context, SmallVector<int64_t>(tileSizes.begin(), tileSizes.end())));
      tilingOptions.setLoopType(scf::SCFTilingOptions::LoopType::ForallOp);
      scf::SCFTileAndFuseOptions options;
      options.setTilingOptions(tilingOptions);
      options.cleanupPatterns = frozenCleanup;
      rewriter.setInsertionPoint(unpack);
      FailureOr<scf::SCFTileAndFuseResult> result =
          scf::tileConsumerAndFuseProducersUsingSCF(
              rewriter, cast<TilingInterface>(unpack.getOperation()), options);
      if (failed(result)) {
        unpack.emitOpError("failed to tile and fuse");
        return signalPassFailure();
      }
      for (auto [original, replacement] : result->replacements) {
        rewriter.replaceAllUsesWith(original, replacement);
      }
    }
    // Apply the same cleanup to what the tiling left outside the loops.
    if (failed(applyPatternsGreedily(funcOp, frozenCleanup))) {
      return signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::hexagon::codegen
