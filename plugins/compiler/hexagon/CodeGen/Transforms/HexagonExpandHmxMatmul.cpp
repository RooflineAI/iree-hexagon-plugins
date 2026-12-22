// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Expands the bufferized `iree_hexagon.hmx.matmul` into the HMX primitives.
// Runs after bufferization and only expands: every data buffer (packed grids,
// the read-out tile) was allocated, and aligned, before bufferization.
//
// The op covers one 32x32 output tile, all of K:
//
//   hmx.matmul ins(%lhs : memref<1x(K/32)x16x32x2xf16, 1>,
//                  %rhs : memref<(K/32)x1x16x32x2xf16, 1>)
//              outs(%acc : memref<1x1x16x32x2xf16, 1>)
//
// and becomes (a leading unit batch dimension is dropped):
//
//   %cfg = hexagonmem.alloc() <alignment = 2048> : memref<2048xi8, 1>
//   hmx.acc.setup_read %cfg                       // hoisted when preserved
//   %a0 = hmx.acc.zero
//   %aK = scf.for %k = 0 to K step 32 iter_args(%it = %a0) {
//     %lt = subview %lhs[0, %k/32, 0, 0, 0] [1, 1, 16, 32, 2]
//     %rt = subview %rhs[%k/32, 0, 0, 0, 0] [1, 1, 16, 32, 2]
//     %n  = hmx.mma %lt, %rt, %it
//     scf.yield %n
//   }
//   hmx.acc.read %aK, subview(%acc)[16, 32, 2]
//
// An i8 matmul expands the same way, with a 64x32 output tile and no
// setup_read: its read takes the configuration that the packed weight grid
// holds in the row of tiles after K.
//
// The 2 KB accumulator-read config is the one allocation this pass makes: it
// is hardware read-out state, not data, and lives for the whole function.

#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "hexagon/CodeGen/Passes.h"

#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/CallInterfaces.h"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONEXPANDHMXMATMULPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

// The native f16 accumulator-read kernel programs a 256-byte bias table at
// the start of its config buffer. A full tile-sized allocation keeps the
// config aligned to `IREE::Hexagon::kHmxAlignment`, as required by the
// HMX runtime ABI verifier.
constexpr int64_t kHmxAccReadConfigBytes = 2048;

/// Creates the physical accumulator-read tile for a singleton grid with
/// `batchRank` leading unit batch dims.
static Value createAccumulatorReadSubview(OpBuilder &builder, Location loc,
                                          Value grid, int64_t batchRank) {
  auto gridType = cast<MemRefType>(grid.getType());
  OpFoldResult zero = builder.getIndexAttr(0);
  OpFoldResult one = builder.getIndexAttr(1);
  int64_t rank = IREE::Hexagon::kHmxTileGridRank + batchRank;
  SmallVector<int64_t> resultShape(
      gridType.getShape().take_back(IREE::Hexagon::kHmxTileRank));
  SmallVector<OpFoldResult> offsets(rank, zero);
  SmallVector<OpFoldResult> sizes(batchRank + 2, one);
  llvm::append_range(sizes,
                     getAsIndexOpFoldResult(builder.getContext(), resultShape));
  SmallVector<OpFoldResult> strides(rank, one);
  MemRefType resultType = memref::SubViewOp::inferRankReducedResultType(
      resultShape, gridType, offsets, sizes, strides);
  return memref::SubViewOp::create(builder, loc, resultType, grid, offsets,
                                   sizes, strides)
      .getResult();
}

struct HexagonExpandHmxMatmulPass final
    : public impl::HexagonExpandHmxMatmulPassBase<HexagonExpandHmxMatmulPass> {
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect,
                    hexagonmem::HexagonMemDialect,
                    IREE::Hexagon::IREEHexagonDialect>();
  }

  void runOnOperation() override {
    mlir::FunctionOpInterface funcOp = getOperation();

    SmallVector<IREE::Hexagon::HmxMatmulOp> matmuls;
    Operation *primitive = nullptr;
    bool mayClobberReadState = false;
    funcOp.getFunctionBody().walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<FunctionOpInterface>(op))
        return WalkResult::skip();
      if (auto matmul = dyn_cast<IREE::Hexagon::HmxMatmulOp>(op)) {
        matmuls.push_back(matmul);
      } else if (isa<IREE::Hexagon::HmxAccSetupReadOp,
                     IREE::Hexagon::HmxAccZeroOp, IREE::Hexagon::HmxMmaOp,
                     IREE::Hexagon::HmxAccReadOp>(op)) {
        primitive = op;
      } else if (isa<CallOpInterface, LLVM::CallIntrinsicOp, LLVM::InlineAsmOp>(
                     op)) {
        mayClobberReadState = true;
      }
      return WalkResult::advance();
    });
    if (matmuls.empty()) {
      return;
    }

    // Explicit primitives own their accumulator and read configuration. A
    // high-level matmul also clears the accumulator and sets the read state;
    // neither sequence can preserve the other across arbitrary control flow.
    if (primitive) {
      primitive->emitError("cannot mix HMX accumulator primitives with "
                           "hmx.matmul before expansion");
      return signalPassFailure();
    }

    IRRewriter rewriter(&getContext());

    auto createEntryAlloc = [&](MemRefType type, int64_t alignment) -> Value {
      OpBuilder::InsertionGuard guard(rewriter);
      Block &entryBlock = funcOp.getFunctionBody().front();
      rewriter.setInsertionPointToStart(&entryBlock);
      return hexagonmem::AllocOp::create(rewriter, funcOp.getLoc(), type,
                                         ValueRange{},
                                         rewriter.getI64IntegerAttr(alignment))
          .getBuffer();
    };

    auto configTy =
        MemRefType::get({kHmxAccReadConfigBytes}, rewriter.getI8Type(),
                        MemRefLayoutAttrInterface{},
                        IntegerAttr::get(rewriter.getI32Type(), 1));
    auto isS8 = [](IREE::Hexagon::HmxMatmulOp op) {
      return cast<MemRefType>(op.getLhs().getType())
          .getElementType()
          .isInteger(8);
    };
    // An i8 matmul brings its own configuration, and overwrites the f16 one.
    bool anyS8 = llvm::any_of(matmuls, isS8);
    Value config;
    if (!llvm::all_of(matmuls, isS8))
      config = createEntryAlloc(configTy, IREE::Hexagon::kHmxAlignment);
    FloatAttr firstBias = matmuls.front().getBiasAttr();
    bool canHoistSetup =
        config && !anyS8 && !mayClobberReadState &&
        llvm::all_of(matmuls, [&](IREE::Hexagon::HmxMatmulOp op) {
          return op.getBiasAttr() == firstBias;
        });
    if (canHoistSetup) {
      rewriter.setInsertionPointAfterValue(config);
      IREE::Hexagon::HmxAccSetupReadOp::create(rewriter, funcOp.getLoc(),
                                               config, firstBias);
    }

    for (IREE::Hexagon::HmxMatmulOp op : matmuls) {
      // A function can interleave differently configured reads across loop
      // iterations or branches. Calls and inline assembly may also reprogram
      // the device. Restore the selected state at each use in these cases.
      if (!canHoistSetup && !isS8(op)) {
        rewriter.setInsertionPoint(op);
        IREE::Hexagon::HmxAccSetupReadOp::create(rewriter, op.getLoc(), config,
                                                 op.getBiasAttr());
      }
      if (failed(expand(rewriter, op))) {
        return signalPassFailure();
      }
    }

    if (!config)
      return;

    // The configuration buffer is introduced after buffer deallocation has
    // already run, so give it an explicit function-scoped lifetime. Keep it
    // alive through all HMX accumulator reads and release it on every function
    // exit. Note that this is not strictly necessary and deallocation could
    // happen just afterregister accumulation configuration has finished.
    for (Block &block : funcOp.getFunctionBody()) {
      Operation *terminator = block.getTerminator();
      if (!terminator->hasTrait<OpTrait::ReturnLike>()) {
        continue;
      }
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(terminator);
      hexagonmem::DeallocOp::create(rewriter, terminator->getLoc(), config);
    }
  }

  LogicalResult expand(IRRewriter &rewriter, IREE::Hexagon::HmxMatmulOp op) {
    Location loc = op.getLoc();
    Value originalAcc = op.getAcc();
    auto lhsTy = cast<MemRefType>(op.getLhs().getType());
    auto rhsTy = cast<MemRefType>(op.getRhs().getType());
    auto accTy = cast<MemRefType>(originalAcc.getType());

    // The verifier guarantees rank-5 inputs, static matching K grids, and a
    // rank-3 tile or rank-5 accumulator grid. It also already requires
    // singleton M and N grids whenever the accumulator is the rank-3 tile; this
    // check extends that to the rank-5 accumulator form, because expansion
    // supports only one M/N output tile.
    int64_t batchRank = lhsTy.getRank() - IREE::Hexagon::kHmxTileGridRank;

    int64_t nDim = batchRank + 1;
    int64_t kDim = batchRank;
    if (lhsTy.getDimSize(batchRank) != 1 || rhsTy.getDimSize(nDim) != 1 ||
        (batchRank == 1 && lhsTy.getDimSize(0) != 1)) {
      return op.emitError("hmx.matmul expansion expects singleton batch, M "
                          "and N tile grids");
    }

    // K comes from the number of activation K tiles.
    int64_t kTiles = lhsTy.getShape()[batchRank + 1];
    int64_t k = IREE::Hexagon::getHmxElementCapacity(kTiles);

    bool isS8 = lhsTy.getElementType().isInteger(8);
    auto accType = IREE::Hexagon::HmxAccType::get(
        rewriter.getContext(),
        {IREE::Hexagon::getHmxTileRowExtent(lhsTy),
         IREE::Hexagon::kHmxLogicalTileSize},
        isS8 ? Type(rewriter.getI32Type()) : Type(rewriter.getF32Type()));

    rewriter.setInsertionPoint(op);
    // The read-out goes straight into the accumulator buffer, which exists
    // since bufferization: the one-tile grid's tile, or the rank-3 tile itself.
    // Its alignment was set where it was allocated, and is proven by
    // HexagonVerifyHmxRuntimeABIPass.
    Value acc = accTy.getRank() >= IREE::Hexagon::kHmxTileGridRank
                    ? createAccumulatorReadSubview(rewriter, loc, originalAcc,
                                                   batchRank)
                    : originalAcc;

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value cK = arith::ConstantIndexOp::create(rewriter, loc, k);
    Value cStep = arith::ConstantIndexOp::create(
        rewriter, loc, IREE::Hexagon::kHmxLogicalTileSize);

    // The tile at row or K tile `index` of a grid: lhs is [B?, 1, K, ...], rhs
    // [B?, K, 1, ...].
    auto tileAt = [&](OpBuilder &b, Location loc, Value grid, int64_t gridDim,
                      OpFoldResult index) -> Value {
      auto gridType = cast<MemRefType>(grid.getType());
      auto tile = getAsIndexOpFoldResult(
          b.getContext(),
          gridType.getShape().take_back(IREE::Hexagon::kHmxTileRank));
      int64_t rank = batchRank + IREE::Hexagon::kHmxTileGridRank;
      SmallVector<OpFoldResult> offsets(rank, b.getIndexAttr(0));
      offsets[gridDim] = index;
      SmallVector<OpFoldResult> sizes(batchRank + 2, b.getIndexAttr(1));
      llvm::append_range(sizes, tile);
      SmallVector<OpFoldResult> strides(rank, b.getIndexAttr(1));
      if (batchRank == 0) {
        return memref::SubViewOp::create(b, loc, grid, offsets, sizes, strides);
      }
      // Drop the unit batch dim: the MMA takes a [1, 1, tile...] tile.
      SmallVector<int64_t> tileShape{1, 1};
      llvm::append_range(tileShape, gridType.getShape().take_back(
                                        IREE::Hexagon::kHmxTileRank));
      MemRefType tileType = memref::SubViewOp::inferRankReducedResultType(
          tileShape, gridType, offsets, sizes, strides);
      return memref::SubViewOp::create(b, loc, tileType, grid, offsets, sizes,
                                       strides);
    };

    auto expandOneTile = [&](OpBuilder &builder, Location loc, Value lhsBase,
                             Value rhsBase, Value accTile) {
      Value accZero =
          IREE::Hexagon::HmxAccZeroOp::create(builder, loc, accType).getAcc();
      auto forOp = scf::ForOp::create(
          builder, loc, c0, cK, cStep, ValueRange{accZero},
          [&](OpBuilder &b, Location loc, Value iv, ValueRange iterArgs) {
            Value accIn = iterArgs[0];
            Value kTile = arith::DivUIOp::create(
                b, loc, iv,
                arith::ConstantIndexOp::create(
                    b, loc, IREE::Hexagon::kHmxLogicalTileSize));

            Value lhsTile = tileAt(b, loc, lhsBase, batchRank + 1, kTile);
            Value rhsTile = tileAt(b, loc, rhsBase, kDim, kTile);

            Value next = IREE::Hexagon::HmxMmaOp::create(
                             b, loc, accType, lhsTile, rhsTile, accIn)
                             .getAccOut();
            scf::YieldOp::create(b, loc, next);
          });
      Value readConfig;
      if (isS8)
        readConfig =
            tileAt(builder, loc, rhsBase, kDim, builder.getIndexAttr(kTiles));
      IREE::Hexagon::HmxAccReadOp::create(builder, loc, forOp.getResult(0),
                                          accTile, readConfig);
    };

    expandOneTile(rewriter, loc, op.getLhs(), op.getRhs(), acc);

    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

} // namespace mlir::iree_compiler::hexagon::codegen
