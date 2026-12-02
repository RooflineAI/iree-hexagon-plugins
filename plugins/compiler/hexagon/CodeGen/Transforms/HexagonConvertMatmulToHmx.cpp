// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Converts eligible f16 linalg.matmul and linalg.batch_matmul operations to
// tensor-level HMX layout and compute operations. This pass runs after VTCM
// tiling, inside its loop nest, and before HMX tile-grid tiling.
//
// Each operand is packed into a grid of complete 32x32 HMX tiles, one grid per
// batch. Within a tile, the row dimension is interleaved as:
//   packed[..., p, c, s] = source[..., 2p + s, c]
//
// Static upper bounds determine the physical tile grids, so ragged and bounded
// dynamic shapes are accepted. Runtime pack kernels zero-fill partial tiles;
// the unpack preserves the logical output shape. The batch stays a dimension of
// the HMX ops: one pack per operand covers every batch of the VTCM tile, and
// the batch kernels take slices at any element address, so batches of any
// shape can share a VTCM tile. The unpack receives a lowering config over
// [batch?, M tiles, N tiles] and becomes the root that tiles and fuses the HMX
// matmul producer.

#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "hexagon/CodeGen/Passes.h"
#include "hexagon/CodeGen/Strategy/Planning/Strategies/Strategy.h"

#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <optional>

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONCONVERTMATMULTOHMXPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

namespace linalg = mlir::linalg;

// Rounds `dim` up to the next multiple of the 32x32x32 HMX tile size.
static int64_t alignToHmxTile(int64_t dim) {
  return IREE::Hexagon::getHmxElementCapacity(
      IREE::Hexagon::getHmxTileCount(dim));
}

// Static upper bound of `value`'s dimension `dim`, rounded up to a whole HMX
// tile. For a static dim this is just the dim rounded up; for a dynamic dim
// (e.g. a VTCM boundary tile bounded by an affine.min) it uses the analyzable
// upper bound. This is the physical size of the padded tile-major buffer; the
// runtime only ever fills the valid `value`-sized region of it.
static FailureOr<int64_t> alignedUpperBound(Value value, int64_t dim) {
  FailureOr<int64_t> ub = ValueBoundsConstraintSet::computeConstantBound(
      presburger::BoundType::UB, {value, dim}, /*stopCondition=*/nullptr,
      ValueBoundsOptions{/*closedUB=*/true});
  if (failed(ub)) {
    return failure();
  }
  return alignToHmxTile(*ub);
}

// Matches the element types and contraction structure that the HMX path can
// handle, independent of how many batch dimensions are present: two f16 inputs,
// an f16 or f32 output, and exactly one M, N, and K iterator.
static FailureOr<linalg::ContractionDimensions>
matchHmxContractionShape(linalg::LinalgOp linalgOp) {
  if (!linalgOp.hasPureTensorSemantics() || linalgOp.getNumDpsInputs() != 2 ||
      linalgOp.getNumDpsInits() != 1 ||
      !planning::hasHmxElementTypes(linalgOp)) {
    return failure();
  }

  FailureOr<linalg::ContractionDimensions> contractionDims =
      linalg::inferContractionDims(linalgOp);
  if (failed(contractionDims) || contractionDims->m.size() != 1 ||
      contractionDims->n.size() != 1 || contractionDims->k.size() != 1) {
    return failure();
  }
  return contractionDims;
}

// Return the operand tensor dimension that carries iterator `iterDim`, or -1 if
// the iterator does not appear (as a plain dim) in the operand's indexing map.
static int64_t operandDimForIterator(linalg::LinalgOp linalgOp,
                                     OpOperand *operand, unsigned iterDim) {
  AffineMap map = linalgOp.getMatchingIndexingMap(operand);
  for (unsigned i = 0, e = map.getNumResults(); i < e; ++i) {
    if (auto dim = dyn_cast<AffineDimExpr>(map.getResult(i))) {
      if (dim.getPosition() == iterDim) {
        return static_cast<int64_t>(i);
      }
    }
  }
  return -1;
}

struct HmxMatmulInfo {
  linalg::LinalgOp op;
  // 1 for a batch matmul, whose batch is the leading dimension of every
  // operand; 0 otherwise.
  int64_t batchRank;
  // The static batch extent, when batchRank is 1.
  int64_t batch;
  // Which of the two matrix dimensions carries M (LHS) and K (RHS), counted
  // after the batch dimension.
  int64_t lhsInterleaveDim;
  int64_t rhsInterleaveDim;
  int64_t mUpperBound;
  int64_t nUpperBound;
  int64_t kUpperBound;
  // A prepacked B (planning::matchHmxPackedContraction): B is the N-major
  // tile grid already, A is [M, K..., 2] and C [M, N/32, 32]. A and C are
  // collapsed to matrices around the HMX ops; B is used as is.
  std::optional<planning::HmxPackedContractionDims> packed;
  // How the result is read out, and into what (see selectReadout).
  IREE::Hexagon::HmxReadoutMode mode =
      IREE::Hexagon::HmxReadoutMode::Accumulate;
  // The +0.0 fill init that overwrite and narrow erase.
  linalg::FillOp zeroFill;
  // Narrow: the uses of the f32 result whose payload only rounds it to f16.
  SmallVector<OpOperand *> truncfUses;
  // Narrow: a consumer that only rounds the result, elementwise, into a VTCM
  // destination. The read-out then writes that destination directly.
  linalg::GenericOp truncfCopy;
};

//===----------------------------------------------------------------------===//
// Read-out mode selection.
//
// An HMX matmul accumulates its whole K in the HMX accumulator and reads it
// out once, as f16 (TensorHmxMatmulOp). The unpack then either adds that
// read-out into the matmul's init (accumulate), or stores it (overwrite into
// f32, narrow into f16), leaving the init unread. Storing is exact only when
// the init is +0.0: x + 0.0 == x except that -0.0 + 0.0 is +0.0, a zero-sign
// difference we accept. Narrow also drops a truncf to f16: rounding the
// widened f16 read-out back to f16 returns it, so that truncf is exact too,
// for default (to-nearest-even) rounding.
//
// The conditions are local to this matmul, so they hold whatever K this op
// covers, including one chunk of a split K:
// - overwrite needs a +0.0 fill init used only by this matmul. Overwriting
//   that init equals accumulating into it, for any K.
// - narrow also needs every use of the result to be a payload that only
//   rounds it to f16. It then rewrites exactly that rounding of this op's
//   result. A K chunk's result feeds the next chunk (as its init) or a
//   combining add, so it never qualifies.
//===----------------------------------------------------------------------===//

// The init when it is a `linalg.fill` of +0.0 whose only use is the matmul.
static linalg::FillOp getPositiveZeroFill(Value init) {
  auto fill = init.getDefiningOp<linalg::FillOp>();
  if (!fill || !fill->hasOneUse()) {
    return {};
  }
  FloatAttr value;
  if (!matchPattern(fill.getInputs().front(), m_Constant(&value)) ||
      !value.getValue().isPosZero()) {
    return {};
  }
  return fill;
}

// The uses of `result` if every one is an input of a linalg.generic whose
// payload only rounds it to f16 with default rounding; empty otherwise.
static SmallVector<OpOperand *> getTruncfOnlyUses(Value result) {
  SmallVector<OpOperand *> uses;
  for (OpOperand &use : result.getUses()) {
    auto generic = dyn_cast<linalg::GenericOp>(use.getOwner());
    if (!generic || !generic.isDpsInput(&use)) {
      return {};
    }
    for (Operation *user : generic.getMatchingBlockArgument(&use).getUsers()) {
      auto truncf = dyn_cast<arith::TruncFOp>(user);
      if (!truncf || !truncf.getType().isF16() ||
          truncf.getRoundingmodeAttr()) {
        return {};
      }
    }
    uses.push_back(&use);
  }
  return uses;
}

// `generic` when it is nothing but an elementwise truncf of its one input into
// a VTCM destination of the same shape whose rows are contiguous (unit inner
// stride, as the unpack kernel writes them), so that the read-out can write
// that destination itself. Otherwise the f16 read-out goes to contiguous
// storage and the consumer stays, as a copy.
static AffineMap getReadoutPermutation(linalg::GenericOp generic) {
  auto maps = generic.getIndexingMapsArray();
  if (!maps.front().isPermutation() || !maps.back().isPermutation())
    return {};
  return maps.back().compose(inversePermutation(maps.front()));
}

static linalg::GenericOp getTruncfCopy(linalg::GenericOp generic) {
  if (generic.getNumDpsInputs() != 1 || generic.getNumDpsInits() != 1 ||
      generic.getNumReductionLoops() != 0) {
    return {};
  }
  Value input = generic.getDpsInputOperand(0)->get();
  Value init = generic.getDpsInitOperand(0)->get();
  auto initType = cast<ShapedType>(init.getType());
  AffineMap perm = getReadoutPermutation(generic);
  auto inputType = cast<ShapedType>(input.getType());
  if (!perm || perm.getNumResults() != initType.getRank() ||
      perm.getDimPosition(initType.getRank() - 1) != initType.getRank() - 1 ||
      !llvm::all_of(llvm::seq<unsigned>(0, perm.getNumResults()),
                    [&](unsigned axis) {
                      return initType.getDimSize(axis) ==
                             inputType.getDimSize(perm.getDimPosition(axis));
                    }) ||
      !IREE::Hexagon::isVTCMTensor(init) ||
      !IREE::Hexagon::hasUnitElementStride(init, initType.getRank() - 1)) {
    return {};
  }
  Block *body = generic.getBody();
  if (body->getOperations().size() != 2) {
    return {};
  }
  auto truncf = dyn_cast<arith::TruncFOp>(body->front());
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  if (!truncf || truncf.getIn() != body->getArgument(0) ||
      yield.getValues().front() != truncf.getResult()) {
    return {};
  }
  return generic;
}

// Selects the read-out mode of `info.op` (see above). Anything that does not
// meet every condition of overwrite or narrow stays accumulate.
static void selectReadout(HmxMatmulInfo &info) {
  linalg::LinalgOp op = info.op;
  linalg::FillOp zeroFill = getPositiveZeroFill(op.getDpsInitOperand(0)->get());
  if (!zeroFill) {
    return;
  }
  info.zeroFill = zeroFill;
  Value result = op->getResult(0);
  // An f16 result is the f16 read-out itself.
  if (cast<ShapedType>(result.getType()).getElementType().isF16()) {
    info.mode = IREE::Hexagon::HmxReadoutMode::Narrow;
    return;
  }
  info.truncfUses = getTruncfOnlyUses(result);
  if (info.truncfUses.empty()) {
    info.mode = IREE::Hexagon::HmxReadoutMode::Overwrite;
    return;
  }
  info.mode = IREE::Hexagon::HmxReadoutMode::Narrow;
  if (info.truncfUses.size() == 1) {
    info.truncfCopy = getTruncfCopy(
        cast<linalg::GenericOp>(info.truncfUses.front()->getOwner()));
  }
}

// Analyzes a named (batch) matmul. An empty optional means that the operation
// is not an HMX candidate. A failure means that an HMX candidate violates a
// pipeline invariant and conversion cannot safely continue.
static FailureOr<std::optional<HmxMatmulInfo>>
analyzeHmxMatmul(linalg::LinalgOp linalgOp) {
  if (std::optional<planning::HmxPackedContractionDims> packed =
          planning::matchHmxPackedContraction(linalgOp)) {
    if (!linalgOp.hasPureTensorSemantics()) {
      return std::optional<HmxMatmulInfo>{};
    }
    // A [M, K..., 2], B [N/32, K..., 32, 2]: K is the product of A's
    // dimensions after M.
    Value lhs = linalgOp.getDpsInputOperand(0)->get();
    auto lhsType = cast<RankedTensorType>(lhs.getType());
    auto rhsType =
        cast<RankedTensorType>(linalgOp.getDpsInputOperand(1)->get().getType());
    FailureOr<int64_t> mUpperBound = alignedUpperBound(lhs, 0);
    if (failed(mUpperBound)) {
      linalgOp.emitError("could not bound HMX matmul shapes for packing");
      return failure();
    }
    int64_t k = 1;
    for (int64_t dim = 1; dim < lhsType.getRank(); ++dim) {
      k *= lhsType.getDimSize(dim);
    }
    HmxMatmulInfo info{
        linalgOp,
        /*batchRank=*/0,
        /*batch=*/1,
        /*lhsInterleaveDim=*/0,
        /*rhsInterleaveDim=*/0,
        *mUpperBound,
        IREE::Hexagon::getHmxElementCapacity(rhsType.getDimSize(0)),
        k};
    info.packed = packed;
    selectReadout(info);
    // C is [M, N/32, 32]. The two N axes must remain adjacent to collapse
    // the consumer destination to the rank-two logical matrix.
    if (info.truncfCopy && !getReadoutPermutation(info.truncfCopy).isIdentity())
      info.truncfCopy = {};
    return std::optional<HmxMatmulInfo>{info};
  }
  FailureOr<linalg::ContractionDimensions> contractionDims =
      matchHmxContractionShape(linalgOp);
  if (failed(contractionDims) || contractionDims->batch.size() > 1) {
    return std::optional<HmxMatmulInfo>{};
  }
  int64_t batchRank = contractionDims->batch.size();

  auto outputType = dyn_cast<RankedTensorType>(
      linalgOp.getDpsInitOperand(0)->get().getType());
  if (!outputType || outputType.getRank() != 2 + batchRank) {
    return std::optional<HmxMatmulInfo>{};
  }

  unsigned mDim = contractionDims->m.front();
  unsigned kDim = contractionDims->k.front();
  OpOperand *lhsOperand = linalgOp.getDpsInputOperand(0);
  OpOperand *rhsOperand = linalgOp.getDpsInputOperand(1);
  Value out = linalgOp.getDpsInitOperand(0)->get();
  if (!planning::isHmxLowerableMatmul(linalgOp)) {
    linalgOp.emitError("unsupported HMX matmul operand layout (operands "
                       "with a canonical MxN output required)");
    return failure();
  }
  // The HMX ops take the batch as the leading dimension of every operand:
  // linalg.batch_matmul requires it to lead where it appears, and a batch that
  // an operand broadcasts over is not a batch dimension of the contraction.
  int64_t lhsInterleaveDim =
      operandDimForIterator(linalgOp, lhsOperand, mDim) - batchRank;
  int64_t rhsInterleaveDim =
      operandDimForIterator(linalgOp, rhsOperand, kDim) - batchRank;
  assert(lhsInterleaveDim >= 0 && lhsInterleaveDim <= 1 &&
         rhsInterleaveDim >= 0 && rhsInterleaveDim <= 1 &&
         "isHmxLowerableMatmul implies matrix operands holding M and K");

  // Every operand is a slice of a value staged into VTCM (or of an empty VTCM
  // value) by VTCM tiling, which this pass runs after. The buffer forms of the
  // HMX ops verify memory space 1 after bufferization, so an operand outside
  // VTCM fails there, loudly.
  Value lhs = lhsOperand->get();
  Value rhs = rhsOperand->get();
  // The batch is not padded: every batch of the grids holds one batch of the
  // operands, and the tiled unpack walks the grid's batches one to one.
  int64_t batch = 1;
  if (batchRank) {
    batch = cast<RankedTensorType>(lhs.getType()).getDimSize(0);
    if (ShapedType::isDynamic(batch) ||
        llvm::any_of(ValueRange{rhs, out}, [&](Value value) {
          return cast<RankedTensorType>(value.getType()).getDimSize(0) != batch;
        })) {
      linalgOp.emitError("HMX batch matmul needs a static batch extent in "
                         "its VTCM tile");
      return failure();
    }
  }
  FailureOr<int64_t> mUpperBound =
      alignedUpperBound(lhs, batchRank + lhsInterleaveDim);
  FailureOr<int64_t> kUpperBound =
      alignedUpperBound(lhs, batchRank + 1 - lhsInterleaveDim);
  FailureOr<int64_t> nUpperBound =
      alignedUpperBound(rhs, batchRank + 1 - rhsInterleaveDim);
  if (failed(mUpperBound) || failed(kUpperBound) || failed(nUpperBound)) {
    linalgOp.emitError("could not bound HMX matmul shapes for packing");
    return failure();
  }
  if (*mUpperBound <= 0 || *nUpperBound <= 0 || *kUpperBound <= 0) {
    linalgOp.emitError("HMX matmul requires positive bounded M, N, and K");
    return failure();
  }

  HmxMatmulInfo info{linalgOp,         batchRank,        batch,
                     lhsInterleaveDim, rhsInterleaveDim, *mUpperBound,
                     *nUpperBound,     *kUpperBound};
  selectReadout(info);
  return std::optional<HmxMatmulInfo>{info};
}

static IREE::Hexagon::LoweringConfigAttr
getHmxUnpackLoweringConfig(Operation *matmul, int64_t batchRank) {
  auto *context = matmul->getContext();
  llvm::SmallVector<NamedAttribute> items;
  using Config = IREE::Hexagon::LoweringConfigAttr;
  if (auto config = getLoweringConfig<Config>(matmul))
    if (auto packAtHmx = config.getPackAtHmx())
      items.emplace_back(Config::kPackAtHmx, packAtHmx);
  // Preserve the root-anchor marker in the HMX unpack domain:
  // [batch?, m_tile, n_tile].
  items.emplace_back(IREE::Hexagon::getTilingLevelName(
                         IREE::Hexagon::TilingLevel::DistributionTiles),
                     IREE::Hexagon::LoweringConfigAttr::getTilingLevelAttr(
                         context, SmallVector<int64_t>(batchRank + 2, 0)));
  // One HMX output tile of one batch per iteration of the tile grid.
  items.emplace_back(
      IREE::Hexagon::getTilingLevelName(IREE::Hexagon::TilingLevel::HmxTiles),
      IREE::Hexagon::LoweringConfigAttr::getTilingLevelAttr(
          context, SmallVector<int64_t>(batchRank + 2, 1)));
  return IREE::Hexagon::LoweringConfigAttr::get(context, items);
}

// `rows` and `cols` are already whole multiples of the logical tile size, so
// the tile counts divide exactly. `batchShape` is empty or the batch extent.
static RankedTensorType getHmxTileGridType(ArrayRef<int64_t> batchShape,
                                           int64_t rows, int64_t cols,
                                           Type elementType) {
  SmallVector<int64_t> shape(batchShape);
  shape.append({IREE::Hexagon::getHmxTileCount(rows),
                IREE::Hexagon::getHmxTileCount(cols),
                IREE::Hexagon::kHmxTileRows, IREE::Hexagon::kHmxTileColumns,
                IREE::Hexagon::kHmxTileInterleave});
  return RankedTensorType::get(shape, elementType);
}

static void rewriteMatmulToHmx(IRRewriter &rewriter,
                               const HmxMatmulInfo &info) {
  linalg::LinalgOp matmulOp = info.op;
  Location loc = matmulOp.getLoc();
  rewriter.setInsertionPoint(matmulOp);
  SmallVector<int64_t> batchShape;
  if (info.batchRank) {
    batchShape.push_back(info.batch);
  }

  auto createVtcmEmpty = [&](RankedTensorType type) -> Value {
    return IREE::Hexagon::VTCMEmptyOp::create(rewriter, loc, type,
                                              /*dynamicSizes=*/ValueRange{})
        .getResult();
  };
  auto packTiles = [&](Value source, int64_t rows, int64_t cols,
                       int64_t interleaveDim) -> Value {
    auto sourceType = cast<RankedTensorType>(source.getType());
    Value destination = createVtcmEmpty(getHmxTileGridType(
        batchShape, rows, cols, sourceType.getElementType()));
    return IREE::Hexagon::TensorHmxPackOp::create(
               rewriter, loc, TypeRange{destination.getType()}, source,
               destination, rewriter.getI64IntegerAttr(interleaveDim),
               IREE::Hexagon::HmxGridOrder::RowMajor)
        .getResult();
  };

  Value lhs = matmulOp.getDpsInputOperand(0)->get();
  Value rhs = matmulOp.getDpsInputOperand(1)->get();
  Value output = matmulOp.getDpsInitOperand(0)->get();

  // A prepacked B is the N-major grid; with its K tiles and their 16 row
  // pairs collapsed into one dimension, they are split again. Without the
  // interleave (an activation B, packed in the program), each N tile is a
  // row-major [K, 32] block, packed here as one batch per N tile. A is the
  // [M, K] matrix with K expanded, so it collapses back.
  IREE::Hexagon::HmxGridOrder rhsGridOrder =
      IREE::Hexagon::HmxGridOrder::RowMajor;
  Value packedRhs;
  if (info.packed) {
    auto lhsType = cast<RankedTensorType>(lhs.getType());
    if (lhsType.getRank() > 2) {
      ReassociationIndices kGroup =
          llvm::to_vector(llvm::seq<int64_t>(1, lhsType.getRank()));
      lhs = tensor::CollapseShapeOp::create(
          rewriter, loc, lhs, SmallVector<ReassociationIndices>{{0}, kGroup});
    }
    auto rhsType = cast<RankedTensorType>(rhs.getType());
    int64_t kTiles = info.kUpperBound / IREE::Hexagon::kHmxLogicalTileSize;
    if (!info.packed->kPair) {
      if (rhsType.getRank() == 4) {
        rhs = tensor::CollapseShapeOp::create(
            rewriter, loc, rhs,
            SmallVector<ReassociationIndices>{{0}, {1, 2}, {3}});
      }
      batchShape = {rhsType.getDimSize(0)};
      Value blocks =
          packTiles(rhs, info.kUpperBound, IREE::Hexagon::kHmxLogicalTileSize,
                    /*interleaveDim=*/0);
      batchShape.clear();
      rhs = tensor::CollapseShapeOp::create(
          rewriter, loc, blocks,
          SmallVector<ReassociationIndices>{{0}, {1, 2}, {3}, {4}, {5}});
    } else if (rhsType.getRank() == 4) {
      SmallVector<int64_t> shape = {
          rhsType.getDimSize(0), kTiles, IREE::Hexagon::kHmxTileRows,
          IREE::Hexagon::kHmxTileColumns, IREE::Hexagon::kHmxTileInterleave};
      rhs = tensor::ExpandShapeOp::create(
          rewriter, loc, RankedTensorType::get(shape, rhsType.getElementType()),
          rhs, SmallVector<ReassociationIndices>{{0}, {1, 2}, {3}, {4}});
    }
    packedRhs = rhs;
    rhsGridOrder = IREE::Hexagon::HmxGridOrder::ColumnMajor;
  }

  // The packed buffers cover complete 32x32 tiles. Pack kernels zero-fill the
  // parts outside the logical source extents, which supports ragged and bounded
  // dynamic shapes without tensor.pad operations in this pass.
  Value packedLhs =
      packTiles(lhs, info.mUpperBound, info.kUpperBound, info.lhsInterleaveDim);
  if (!packedRhs) {
    packedRhs = packTiles(rhs, info.kUpperBound, info.nUpperBound,
                          info.rhsInterleaveDim);
  }

  // The v79 target intrinsics and HexKL currently expose only an f16
  // accumulator conversion/read sequence.
  // TODO: Preserve full accumulator precision for f32 outputs.
  Value accumulatorRead = createVtcmEmpty(getHmxTileGridType(
      batchShape, info.mUpperBound, info.nUpperBound, rewriter.getF16Type()));
  auto hmxMatmul = IREE::Hexagon::TensorHmxMatmulOp::create(
      rewriter, loc, accumulatorRead.getType(), packedLhs, packedRhs,
      accumulatorRead, rhsGridOrder);

  // The destination of the read-out. Accumulate adds into the init. Overwrite
  // and narrow do not read their destination, so they write where the init's
  // +0.0 fill wrote, or, for a narrowed f32 result, where the consumer that
  // only rounds it writes; otherwise into a new (unfilled) f16 VTCM value of
  // the init's shape. The consumer's permutation is carried by the unpack.
  linalg::FillOp zeroFill = info.zeroFill;
  linalg::GenericOp truncfCopy = info.truncfCopy;
  Value destination = output;
  if (info.mode != IREE::Hexagon::HmxReadoutMode::Accumulate) {
    destination = zeroFill.getDpsInitOperand(0)->get();
  }
  if (truncfCopy) {
    destination = truncfCopy.getDpsInitOperand(0)->get();
  } else if (!info.truncfUses.empty()) {
    SmallVector<Value> dynamicSizes;
    if (auto empty = destination.getDefiningOp<IREE::Hexagon::VTCMEmptyOp>()) {
      dynamicSizes = llvm::to_vector(empty.getDynamicSizes());
    } else {
      for (OpFoldResult size :
           tensor::getMixedSizes(rewriter, loc, destination)) {
        if (auto value = dyn_cast<Value>(size)) {
          dynamicSizes.push_back(value);
        }
      }
    }
    auto type = cast<RankedTensorType>(destination.getType())
                    .clone(rewriter.getF16Type());
    destination =
        IREE::Hexagon::VTCMEmptyOp::create(rewriter, loc, type, dynamicSizes);
  }

  // Preserve the logical output extent while the physical HMX grid remains
  // padded. TensorHmxUnpackOp clips boundary destination slices, and runtime
  // lowering passes those logical row and column counts to the unpack kernel.
  // A read-out into the consumer's destination replaces the consumer, where
  // that destination is defined.
  if (truncfCopy) {
    rewriter.setInsertionPoint(truncfCopy);
  }
  DenseI64ArrayAttr permutation;
  if (truncfCopy) {
    auto map = getReadoutPermutation(truncfCopy);
    if (!map.isIdentity()) {
      SmallVector<int64_t> dims;
      for (unsigned i = 0; i < map.getNumResults(); ++i)
        dims.push_back(map.getDimPosition(i));
      permutation = rewriter.getDenseI64ArrayAttr(dims);
    }
  }
  // A prepacked contraction's C is [M, N/32, 32]: the unpack writes it as the
  // [M, N] matrix, and its result is expanded back.
  Value unpackDest = destination;
  SmallVector<ReassociationIndices> outputGroups = {{0}, {1, 2}};
  if (info.packed) {
    unpackDest = tensor::CollapseShapeOp::create(rewriter, loc, destination,
                                                 outputGroups);
  }
  auto unpack = IREE::Hexagon::TensorHmxUnpackOp::create(
      rewriter, loc, TypeRange{unpackDest.getType()}, hmxMatmul.getResult(),
      unpackDest, info.mode, permutation);
  setLoweringConfig(unpack,
                    getHmxUnpackLoweringConfig(matmulOp, info.batchRank));
  Value readout = unpack.getResult();
  if (info.packed) {
    readout = tensor::ExpandShapeOp::create(
        rewriter, loc, destination.getType(), readout, outputGroups,
        tensor::getMixedSizes(rewriter, loc, destination));
  }

  if (truncfCopy) {
    // The consumer's result is the read-out.
    rewriter.replaceOp(truncfCopy, readout);
    rewriter.eraseOp(matmulOp);
  } else if (!info.truncfUses.empty()) {
    // Each consumer takes the f16 read-out, and its truncf goes away.
    for (OpOperand *use : info.truncfUses) {
      auto generic = cast<linalg::GenericOp>(use->getOwner());
      BlockArgument argument = generic.getMatchingBlockArgument(use);
      rewriter.modifyOpInPlace(generic, [&] {
        use->set(readout);
        argument.setType(rewriter.getF16Type());
      });
      for (Operation *user : llvm::make_early_inc_range(argument.getUsers())) {
        rewriter.replaceOp(user, argument);
      }
    }
    rewriter.eraseOp(matmulOp);
  } else {
    rewriter.replaceOp(matmulOp, readout);
  }
  if (zeroFill) {
    // Its destination goes too when only the fill wrote it (narrow).
    Value filled = zeroFill.getDpsInitOperand(0)->get();
    rewriter.eraseOp(zeroFill);
    if (auto empty = filled.getDefiningOp<IREE::Hexagon::VTCMEmptyOp>();
        empty && empty->use_empty()) {
      rewriter.eraseOp(empty);
    }
  }
}

struct HexagonConvertMatmulToHmxPass final
    : public impl::HexagonConvertMatmulToHmxPassBase<
          HexagonConvertMatmulToHmxPass> {
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<linalg::LinalgDialect, tensor::TensorDialect,
                    arith::ArithDialect, IREE::Codegen::IREECodegenDialect,
                    IREE::Hexagon::IREEHexagonDialect>();
  }

  void runOnOperation() override {
    mlir::FunctionOpInterface funcOp = getOperation();

    // The M, N and K upper bounds are read through the `tensor.dim`s that VTCM
    // tiling sized the staged operands with. Resolve those to the values they
    // are defined by (e.g. a dispatch load's dynamic size, whose bound is
    // known), so that the bounds analysis below can see through them.
    {
      RewritePatternSet patterns(&getContext());
      memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
      if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
        return signalPassFailure();
      }
    }

    // Of the linalg.generic contractions, only the prepacked-B form is taken,
    // whose body matchHmxPackedContraction validates as a contraction. Other
    // generics would need their region semantics validated, not only their
    // maps and iterator types.
    SmallVector<linalg::LinalgOp> matmuls;
    funcOp.walk([&](linalg::LinalgOp linalgOp) {
      if (isa<linalg::MatmulOp, linalg::BatchMatmulOp>(linalgOp) ||
          planning::matchHmxPackedContraction(linalgOp)) {
        matmuls.push_back(linalgOp);
      }
    });

    SmallVector<HmxMatmulInfo> eligibleMatmuls;
    for (linalg::LinalgOp matmulOp : matmuls) {
      FailureOr<std::optional<HmxMatmulInfo>> info = analyzeHmxMatmul(matmulOp);
      if (failed(info)) {
        return signalPassFailure();
      }
      if (*info) {
        eligibleMatmuls.push_back(**info);
      }
    }

    IRRewriter rewriter(&getContext());
    for (const HmxMatmulInfo &info : eligibleMatmuls) {
      rewriteMatmulToHmx(rewriter, info);
    }
    WalkResult result = funcOp.walk([&](linalg::LinalgOp op) {
      if (!isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op) &&
          !planning::matchHmxPackedContraction(op))
        return WalkResult::advance();
      op.emitOpError("unconverted matmul in the HMX pipeline");
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::iree_compiler::hexagon::codegen
