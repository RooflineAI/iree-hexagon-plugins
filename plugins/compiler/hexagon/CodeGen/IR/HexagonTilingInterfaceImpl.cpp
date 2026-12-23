// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/IR/HexagonOps.h"

#include "hexagon/CodeGen/IR/HmxContracts.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/TilingInterface.h"

namespace mlir::iree_compiler::IREE::Hexagon {

/// Scales an HMX tile-grid coordinate to a logical tensor coordinate.
static OpFoldResult multiplyByHmxTileSize(OpBuilder &builder, Location loc,
                                          OpFoldResult value,
                                          int64_t tileSize) {
  AffineExpr d0;
  bindDims(builder.getContext(), d0);
  return affine::makeComposedFoldedAffineApply(builder, loc, d0 * tileSize,
                                               value);
}

/// Conservatively proves that an offset is aligned to a logical HMX tile.
/// TilingInterface hooks have no pipeline DataFlowSolver to query, so this
/// recognizes the small set of expressions emitted by the tiling pipeline.
/// Runtime ABI validation uses IntegerDivisibilityAnalysis instead.
static bool isKnownHmxTileAligned(OpFoldResult offset, int64_t tileSize) {
  if (std::optional<int64_t> constant = getConstantIntValue(offset)) {
    return *constant % tileSize == 0;
  }
  Value value = cast<Value>(offset);
  if (auto apply = value.getDefiningOp<affine::AffineApplyOp>()) {
    return apply.getAffineMap().getResult(0).isMultipleOf(tileSize);
  }
  if (auto mul = value.getDefiningOp<arith::MulIOp>()) {
    APInt constant;
    return (matchPattern(mul.getLhs(), m_ConstantInt(&constant)) &&
            constant.srem(tileSize) == 0) ||
           (matchPattern(mul.getRhs(), m_ConstantInt(&constant)) &&
            constant.srem(tileSize) == 0);
  }
  if (auto add = value.getDefiningOp<arith::AddIOp>()) {
    return isKnownHmxTileAligned(add.getLhs(), tileSize) &&
           isKnownHmxTileAligned(add.getRhs(), tileSize);
  }
  if (auto sub = value.getDefiningOp<arith::SubIOp>()) {
    return isKnownHmxTileAligned(sub.getLhs(), tileSize) &&
           isKnownHmxTileAligned(sub.getRhs(), tileSize);
  }
  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    Operation *parentOp = blockArg.getOwner()->getParentOp();
    if (auto forallOp = dyn_cast_or_null<scf::ForallOp>(parentOp)) {
      auto ivs = forallOp.getInductionVars();
      auto it = llvm::find(ivs, blockArg);
      if (it != ivs.end()) {
        unsigned index = it - ivs.begin();
        return isKnownHmxTileAligned(forallOp.getMixedLowerBound()[index],
                                     tileSize) &&
               isKnownHmxTileAligned(forallOp.getMixedStep()[index], tileSize);
      }
    }
    if (auto forOp = dyn_cast_or_null<scf::ForOp>(parentOp)) {
      if (blockArg == forOp.getInductionVar()) {
        return isKnownHmxTileAligned(forOp.getLowerBound(), tileSize) &&
               isKnownHmxTileAligned(forOp.getStep(), tileSize);
      }
    }
  }
  return false;
}

/// Matches the boundary size emitted by the generic tiler for a static ragged
/// extent: `affine.min(extent - aligned_offset, tileSize)`. This mirrors the
/// private `getBoundedTileSize` helper in MLIR's TileUsingInterface.cpp.
/// Accepting only this exact form keeps interior partial tiles and arbitrary
/// dynamic sizes unfusable.
static bool isExactClippedHmxTileSize(OpFoldResult size, OpFoldResult offset,
                                      int64_t extent, int64_t tileSize) {
  if (ShapedType::isDynamic(extent)) {
    return false;
  }
  auto sizeValue = dyn_cast<Value>(size);
  auto offsetValue = dyn_cast<Value>(offset);
  if (!sizeValue || !offsetValue) {
    return false;
  }
  auto minOp = sizeValue.getDefiningOp<affine::AffineMinOp>();
  if (!minOp) {
    return false;
  }
  AffineMap map = minOp.getAffineMap();
  // An additional bound may ask for fewer rows or columns than the tile.
  if (map.getNumResults() != 2) {
    return false;
  }
  auto operandIt = llvm::find(minOp.getOperands(), offsetValue);
  if (operandIt == minOp.getOperands().end()) {
    return false;
  }
  unsigned operandNumber = operandIt - minOp.getOperands().begin();
  if (operandNumber >= map.getNumDims()) {
    return false;
  }
  AffineExpr remainder = getAffineConstantExpr(extent, map.getContext()) -
                         getAffineDimExpr(operandNumber, map.getContext());
  bool hasFullTile = false;
  bool hasRemainder = false;
  for (AffineExpr result : map.getResults()) {
    hasFullTile |= result == getAffineConstantExpr(tileSize, map.getContext());
    hasRemainder |= result == remainder;
  }
  return hasFullTile && hasRemainder;
}

/// Checks that one logical dimension describes exactly one full or clipped
/// HMX tile at `offset`.
static bool isExactLogicalHmxTileSize(int64_t extent, OpFoldResult offset,
                                      OpFoldResult size, int64_t tileSize) {
  if (!isKnownHmxTileAligned(offset, tileSize)) {
    return false;
  }

  std::optional<int64_t> constantSize = getConstantIntValue(size);
  if (!constantSize) {
    return isExactClippedHmxTileSize(size, offset, extent, tileSize);
  }
  if (*constantSize <= 0 || *constantSize > tileSize) {
    return false;
  }

  std::optional<int64_t> constantOffset = getConstantIntValue(offset);
  if (ShapedType::isDynamic(extent) || !constantOffset) {
    return *constantSize == tileSize &&
           (ShapedType::isDynamic(extent) || extent % tileSize == 0);
  }
  int64_t expectedSize = std::min(tileSize, extent - *constantOffset);
  return expectedSize > 0 && *constantSize == expectedSize;
}

/// Returns whether every logical destination extent is a whole number of 32x32
/// HMX tiles. Consumer fusion needs this: `getResultTilePosition` is invoked on
/// the *tiled* consumer, whose destination is already one clipped tile, so it
/// can no longer recover the untiled extent needed to clip a boundary tile.
/// With aligned extents every tile is a full 32x32 tile and no clipping is
/// required. Ragged destinations still tile and still fuse in the producer
/// direction, where the hook runs on the untiled op.
/// (`tileRows` is 64 instead of 32 for an i32 read-out.)
static bool hasTileAlignedLogicalDest(RankedTensorType destType,
                                      int64_t batchRank, int64_t tileRows) {
  if (destType.getRank() != batchRank + 2) {
    return false;
  }
  auto isAligned = [&](int64_t dim, int64_t tileSize) {
    int64_t extent = destType.getDimSize(dim);
    return !ShapedType::isDynamic(extent) && extent % tileSize == 0;
  };
  return isAligned(batchRank, tileRows) &&
         isAligned(batchRank + 1, kHmxLogicalTileSize);
}

/// Checks the subset of logical result tiles that maps to exactly one physical
/// tile. Dynamic/ragged result tiles are still supported by ordinary tiling;
/// consumer fusion is rejected unless this mapping can be proven exactly.
static bool isSingleLogicalHmxResultTile(RankedTensorType resultType,
                                         int64_t batchRank,
                                         ArrayRef<OpFoldResult> offsets,
                                         ArrayRef<OpFoldResult> sizes,
                                         int64_t tileRows) {
  if (resultType.getRank() != batchRank + 2 || offsets.size() != 2 ||
      sizes.size() != 2) {
    return false;
  }
  for (unsigned dim : {0u, 1u}) {
    if (!isExactLogicalHmxTileSize(resultType.getDimSize(batchRank + dim),
                                   offsets[dim], sizes[dim],
                                   dim == 0 ? tileRows : kHmxLogicalTileSize)) {
      return false;
    }
  }
  return true;
}

// These methods implement TilingInterface. See
// mlir/Interfaces/TilingInterface.td for the generic method contracts; the
// comments below describe the HMX-specific iteration and tile mappings.
//
// Every iteration domain is an outer tile grid, in tiles: [B?, d0, d1], all
// parallel. The trailing [16, 32, 2] dims of a packed value are one physical
// tile and are never split.

namespace {

/// Number of leading batch dims of a packed grid (rank 5 or 6).
int64_t getGridBatchRank(Value grid) {
  return cast<RankedTensorType>(grid.getType()).getRank() - kHmxTileGridRank;
}

/// An iteration domain over the outer dims [0, batchRank + 2) of `grid`.
SmallVector<Range> getOuterGridDomain(OpBuilder &builder, Location loc,
                                      Value grid, int64_t batchRank) {
  OpFoldResult zero = builder.getIndexAttr(0);
  OpFoldResult one = builder.getIndexAttr(1);
  SmallVector<Range> domain;
  for (int64_t dim = 0; dim < batchRank + 2; ++dim) {
    domain.push_back(
        Range{zero, tensor::getMixedSize(builder, loc, grid, dim), one});
  }
  return domain;
}

/// Whether an iteration tile has static sizes in the two tile-grid dims
/// [batchRank, batchRank + 2). The verifiers require static tile-grid dims
/// (the kernel call contracts are checked on them), and SCF tiling gives a
/// dynamic size only to the edge block of a tile size that does not divide
/// the grid. Building that block would create an op the verifier rejects, so
/// tiling refuses it: a tile size must divide the tile grid. Batch dims may be
/// dynamic and are not checked.
bool hasStaticGridTileSizes(int64_t batchRank, ArrayRef<OpFoldResult> sizes) {
  return llvm::all_of(sizes.slice(batchRank, 2), [](OpFoldResult size) {
    return getConstantIntValue(size).has_value();
  });
}

/// Offsets, sizes and strides of the grid slice [outer..., 16, 32, 2] at the
/// outer coordinates `offsets` / `sizes`.
void getGridSlice(OpBuilder &builder, Location loc, Value grid,
                  ArrayRef<OpFoldResult> outerOffsets,
                  ArrayRef<OpFoldResult> outerSizes,
                  SmallVector<OpFoldResult> &offsets,
                  SmallVector<OpFoldResult> &sizes,
                  SmallVector<OpFoldResult> &strides) {
  int64_t rank = cast<RankedTensorType>(grid.getType()).getRank();
  offsets.assign(outerOffsets.begin(), outerOffsets.end());
  sizes.assign(outerSizes.begin(), outerSizes.end());
  for (int64_t dim = outerOffsets.size(); dim < rank; ++dim) {
    offsets.push_back(builder.getIndexAttr(0));
    sizes.push_back(tensor::getMixedSize(builder, loc, grid, dim));
  }
  strides.assign(rank, builder.getIndexAttr(1));
}

Value extractGridSlice(OpBuilder &builder, Location loc, Value grid,
                       ArrayRef<OpFoldResult> outerOffsets,
                       ArrayRef<OpFoldResult> outerSizes) {
  SmallVector<OpFoldResult> offsets, sizes, strides;
  getGridSlice(builder, loc, grid, outerOffsets, outerSizes, offsets, sizes,
               strides);
  return tensor::ExtractSliceOp::create(builder, loc, grid, offsets, sizes,
                                        strides)
      .getResult();
}

/// Whether a slice of a packed grid takes whole physical tiles: every dim
/// from `outerRank` on is complete, at offset 0.
bool takesWholeTiles(RankedTensorType type, int64_t outerRank,
                     ArrayRef<OpFoldResult> offsets,
                     ArrayRef<OpFoldResult> sizes) {
  if (offsets.size() != static_cast<size_t>(type.getRank()) ||
      sizes.size() != offsets.size()) {
    return false;
  }
  for (int64_t dim = outerRank; dim < type.getRank(); ++dim) {
    std::optional<int64_t> offset = getConstantIntValue(offsets[dim]);
    std::optional<int64_t> size = getConstantIntValue(sizes[dim]);
    if (!offset || *offset != 0 || !size || *size != type.getDimSize(dim)) {
      return false;
    }
  }
  return true;
}

/// The logical [start, start + size) of a matrix dim of `matrix` covered by
/// the grid tiles [tileOffset, tileOffset + tileSize), clipped to the matrix.
/// When the grid has exactly ceil(extent / 32) tiles over a static extent, no
/// tile starts past the extent, so only the size of the last tile is clipped
/// (and nothing is when the extent is a multiple of 32).
///
/// Otherwise the grid is an upper bound (a dynamic extent, as in the last,
/// partial VTCM tile), and tiles past the extent cover nothing: their size is
/// 0 and their start is clamped to the last multiple of 32 within the extent,
/// so the slice stays in bounds and its start stays a provable multiple of 32
/// (the HMX kernels need the destination row start aligned).
///
/// `logicalTileSize` is the extent of one tile in this dim, 32 above.
std::pair<OpFoldResult, OpFoldResult>
getClippedLogicalRange(OpBuilder &builder, Location loc, Value matrix,
                       unsigned dim, int64_t gridTiles, OpFoldResult tileOffset,
                       OpFoldResult tileSize, int64_t logicalTileSize) {
  MLIRContext *context = builder.getContext();
  AffineExpr d0, d1, d2;
  bindDims(context, d0, d1, d2);
  OpFoldResult start =
      multiplyByHmxTileSize(builder, loc, tileOffset, logicalTileSize);
  OpFoldResult size =
      multiplyByHmxTileSize(builder, loc, tileSize, logicalTileSize);
  int64_t extent = cast<RankedTensorType>(matrix.getType()).getDimSize(dim);
  bool exactGrid = !ShapedType::isDynamic(extent) &&
                   getHmxTileCount(extent, logicalTileSize) == gridTiles;
  if (exactGrid && extent % logicalTileSize == 0) {
    return {start, size};
  }
  OpFoldResult mixedExtent = tensor::getMixedSize(builder, loc, matrix, dim);
  if (exactGrid) {
    return {start,
            affine::makeComposedFoldedAffineMin(
                builder, loc, AffineMap::get(3, 0, {d0, d1 - d2}, context),
                {size, mixedExtent, start})};
  }
  // The size is a min whose results include the tile size, so value bounds
  // still see the 32-row bound the HMX ops require.
  OpFoldResult remaining = affine::makeComposedFoldedAffineMax(
      builder, loc,
      AffineMap::get(2, 0, {builder.getAffineConstantExpr(0), d0 - d1},
                     context),
      {mixedExtent, start});
  OpFoldResult clampedStart = affine::makeComposedFoldedAffineMin(
      builder, loc,
      AffineMap::get(2, 0, {d0, d1.floorDiv(logicalTileSize) * logicalTileSize},
                     context),
      {start, mixedExtent});
  size = affine::makeComposedFoldedAffineMin(
      builder, loc, AffineMap::get(2, 0, {d0, d1}, context), {size, remaining});
  return {clampedStart, size};
}

} // namespace

//===----------------------------------------------------------------------===//
// TensorHmxMatmulOp
//===----------------------------------------------------------------------===//

/// The read-out grid's [B?, M_tiles, N_tiles]. K is not a loop of the op: it
/// is accumulated whole inside each iteration (see the op description).
SmallVector<Range> TensorHmxMatmulOp::getIterationDomain(OpBuilder &builder) {
  return getOuterGridDomain(builder, getLoc(), getAcc(),
                            getGridBatchRank(getAcc()));
}

SmallVector<utils::IteratorType> TensorHmxMatmulOp::getLoopIteratorTypes() {
  return SmallVector<utils::IteratorType>(getGridBatchRank(getAcc()) + 2,
                                          utils::IteratorType::parallel);
}

/// Consumer fusion takes any block of whole read-out tiles.
bool TensorHmxMatmulOp::isOpFusableWithConsumerSlice(
    unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes) {
  auto resultType = cast<RankedTensorType>(getResult().getType());
  return resultNumber == 0 &&
         takesWholeTiles(resultType, getGridBatchRank(getAcc()) + 2, offsets,
                         sizes);
}

/// A block [B?, M, N] of output tiles reads the matching A rows of tiles and B
/// columns of tiles over all of K. The slices are reported, so the producers
/// of A and B (packs) can be fused; whether to fuse them is the caller's
/// choice (a pack fused into a loop over the other operand's tiles packs the
/// same tiles again in every iteration).
FailureOr<TilingResult>
TensorHmxMatmulOp::getTiledImplementation(OpBuilder &builder,
                                          ArrayRef<OpFoldResult> offsets,
                                          ArrayRef<OpFoldResult> sizes) {
  int64_t batchRank = getGridBatchRank(getAcc());
  if (offsets.size() != static_cast<size_t>(batchRank + 2) ||
      sizes.size() != offsets.size() ||
      !hasStaticGridTileSizes(batchRank, sizes)) {
    return failure();
  }
  Location loc = getLoc();
  OpFoldResult zero = builder.getIndexAttr(0);
  ArrayRef<OpFoldResult> batchOffsets = offsets.take_front(batchRank);
  ArrayRef<OpFoldResult> batchSizes = sizes.take_front(batchRank);
  OpFoldResult mOffset = offsets[batchRank], nOffset = offsets[batchRank + 1];
  OpFoldResult mSize = sizes[batchRank], nSize = sizes[batchRank + 1];
  OpFoldResult kTiles =
      tensor::getMixedSize(builder, loc, getLhs(), batchRank + 1);

  auto withBatch = [&](ArrayRef<OpFoldResult> batch, OpFoldResult a,
                       OpFoldResult b) {
    SmallVector<OpFoldResult> result(batch);
    result.append({a, b});
    return result;
  };
  Value lhsSlice = extractGridSlice(builder, loc, getLhs(),
                                    withBatch(batchOffsets, mOffset, zero),
                                    withBatch(batchSizes, mSize, kTiles));

  // All rows of tiles: in an i8 weight grid, one more than the K tiles.
  OpFoldResult rhsTiles =
      tensor::getMixedSize(builder, loc, getRhs(), batchRank);
  Value rhsSlice = extractGridSlice(builder, loc, getRhs(),
                                    withBatch(batchOffsets, zero, nOffset),
                                    withBatch(batchSizes, rhsTiles, nSize));
  Value accSlice = extractGridSlice(builder, loc, getAcc(), offsets, sizes);

  auto tiledOp =
      TensorHmxMatmulOp::create(builder, loc, accSlice.getType(), lhsSlice,
                                rhsSlice, accSlice, getBiasAttr());
  return TilingResult{
      {tiledOp},
      SmallVector<Value>(tiledOp->getResults()),
      {lhsSlice.getDefiningOp(), rhsSlice.getDefiningOp(),
       accSlice.getDefiningOp()},
  };
}

LogicalResult TensorHmxMatmulOp::getResultTilePosition(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, SmallVector<OpFoldResult> &resultOffsets,
    SmallVector<OpFoldResult> &resultSizes) {
  if (resultNumber != 0) {
    return failure();
  }
  SmallVector<OpFoldResult> strides;
  getGridSlice(builder, getLoc(), getAcc(), offsets, sizes, resultOffsets,
               resultSizes, strides);
  return success();
}

FailureOr<TilingResult> TensorHmxMatmulOp::generateResultTileValue(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes) {
  SmallVector<OpFoldResult> iterOffsets, iterSizes;
  if (failed(getIterationDomainTileFromResultTile(
          builder, resultNumber, offsets, sizes, iterOffsets, iterSizes))) {
    return failure();
  }
  return getTiledImplementation(builder, iterOffsets, iterSizes);
}

/// A result slice of whole tiles maps to its outer coordinates.
LogicalResult TensorHmxMatmulOp::getIterationDomainTileFromResultTile(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes,
    SmallVectorImpl<OpFoldResult> &iterDomainOffsets,
    SmallVectorImpl<OpFoldResult> &iterDomainSizes) {
  int64_t outerRank = getGridBatchRank(getAcc()) + 2;
  if (resultNumber != 0 ||
      !takesWholeTiles(cast<RankedTensorType>(getResult().getType()), outerRank,
                       offsets, sizes)) {
    return failure();
  }
  iterDomainOffsets.assign(offsets.begin(), offsets.begin() + outerRank);
  iterDomainSizes.assign(sizes.begin(), sizes.begin() + outerRank);
  return success();
}

//===----------------------------------------------------------------------===//
// TensorHmxPackOp
//===----------------------------------------------------------------------===//

/// The destination grid's [B?, grid dim 0, grid dim 1].
SmallVector<Range> TensorHmxPackOp::getIterationDomain(OpBuilder &builder) {
  return getOuterGridDomain(builder, getLoc(), getDest(),
                            getGridBatchRank(getDest()));
}

SmallVector<utils::IteratorType> TensorHmxPackOp::getLoopIteratorTypes() {
  return SmallVector<utils::IteratorType>(getGridBatchRank(getDest()) + 2,
                                          utils::IteratorType::parallel);
}

/// A block of grid tiles packs the rows and columns of the source those tiles
/// cover, clipped to the source.
FailureOr<TilingResult>
TensorHmxPackOp::getTiledImplementation(OpBuilder &builder,
                                        ArrayRef<OpFoldResult> offsets,
                                        ArrayRef<OpFoldResult> sizes) {
  // The chosen layout change owns an entire staging grid. Consumers tile
  // slices of its result; cloning it into the inner loop would restage input.
  if (getStageInPlace())
    return failure();
  int64_t batchRank = getGridBatchRank(getDest());
  if (offsets.size() != static_cast<size_t>(batchRank + 2) ||
      sizes.size() != offsets.size() ||
      !hasStaticGridTileSizes(batchRank, sizes)) {
    return failure();
  }
  Location loc = getLoc();
  auto destType = cast<RankedTensorType>(getDest().getType());

  // Grid dims holding the row tiles and the column tiles.
  int64_t rowGridDim = batchRank;
  int64_t colGridDim = batchRank + 1;
  // Source dims holding the logical rows and columns.
  unsigned rowSourceDim = batchRank + getDim();
  unsigned colSourceDim = batchRank + 1 - getDim();

  std::pair<OpFoldResult, OpFoldResult> rows;
  if (isHmxS8Weight(destType)) {
    // The last row of tiles depends on all rows of the source.
    if (!isConstantIntValue(offsets[rowGridDim], 0) ||
        !isConstantIntValue(sizes[rowGridDim], destType.getDimSize(rowGridDim)))
      return failure();
    rows = {builder.getIndexAttr(0),
            tensor::getMixedSize(builder, loc, getSource(), rowSourceDim)};
  } else {
    rows = getClippedLogicalRange(builder, loc, getSource(), rowSourceDim,
                                  destType.getDimSize(rowGridDim),
                                  offsets[rowGridDim], sizes[rowGridDim],
                                  getHmxTileRowExtent(destType));
  }
  auto cols = getClippedLogicalRange(
      builder, loc, getSource(), colSourceDim, destType.getDimSize(colGridDim),
      offsets[colGridDim], sizes[colGridDim], kHmxLogicalTileSize);
  SmallVector<OpFoldResult> sourceOffsets(offsets.take_front(batchRank));
  SmallVector<OpFoldResult> sourceSizes(sizes.take_front(batchRank));
  sourceOffsets.resize(batchRank + 2);
  sourceSizes.resize(batchRank + 2);
  sourceOffsets[rowSourceDim] = rows.first;
  sourceSizes[rowSourceDim] = rows.second;
  sourceOffsets[colSourceDim] = cols.first;
  sourceSizes[colSourceDim] = cols.second;
  auto sourceSlice = tensor::ExtractSliceOp::create(
      builder, loc, getSource(), sourceOffsets, sourceSizes,
      SmallVector<OpFoldResult>(batchRank + 2, builder.getIndexAttr(1)));
  Value destSlice = extractGridSlice(builder, loc, getDest(), offsets, sizes);

  auto tiledOp = TensorHmxPackOp::create(builder, loc, destSlice.getType(),
                                         sourceSlice.getResult(), destSlice,
                                         getDimAttr(), UnitAttr{});
  return TilingResult{
      {tiledOp},
      SmallVector<Value>(tiledOp->getResults()),
      {sourceSlice, destSlice.getDefiningOp()},
  };
}

LogicalResult TensorHmxPackOp::getResultTilePosition(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, SmallVector<OpFoldResult> &resultOffsets,
    SmallVector<OpFoldResult> &resultSizes) {
  if (resultNumber != 0) {
    return failure();
  }
  SmallVector<OpFoldResult> strides;
  getGridSlice(builder, getLoc(), getDest(), offsets, sizes, resultOffsets,
               resultSizes, strides);
  return success();
}

/// A result slice of whole tiles maps to its outer coordinates, which is what
/// producer fusion into a matmul loop asks for.
LogicalResult TensorHmxPackOp::getIterationDomainTileFromResultTile(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes,
    SmallVectorImpl<OpFoldResult> &iterDomainOffsets,
    SmallVectorImpl<OpFoldResult> &iterDomainSizes) {
  int64_t outerRank = getGridBatchRank(getDest()) + 2;
  if (resultNumber != 0 ||
      !takesWholeTiles(cast<RankedTensorType>(getResult().getType()), outerRank,
                       offsets, sizes)) {
    return failure();
  }
  iterDomainOffsets.assign(offsets.begin(), offsets.begin() + outerRank);
  iterDomainSizes.assign(sizes.begin(), sizes.begin() + outerRank);
  return success();
}

FailureOr<TilingResult> TensorHmxPackOp::generateResultTileValue(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes) {
  SmallVector<OpFoldResult> iterOffsets, iterSizes;
  if (failed(getIterationDomainTileFromResultTile(
          builder, resultNumber, offsets, sizes, iterOffsets, iterSizes))) {
    return failure();
  }
  return getTiledImplementation(builder, iterOffsets, iterSizes);
}

//===----------------------------------------------------------------------===//
// TensorHmxUnpackOp
//===----------------------------------------------------------------------===//

/// The source grid's [B?, M_tiles, N_tiles].
///
/// A rank-3 source is a single terminal physical tile with no outer grid left
/// to traverse, so it reports an empty domain. The TilingInterface has no way
/// to say "not tileable", but an empty domain is handled safely: `tileUsingSCF`
/// sees no tile sizes, takes its `all_of(tileSizes, isZeroInteger)` early
/// return, and leaves the op untouched instead of building a degenerate loop
/// nest.
SmallVector<Range> TensorHmxUnpackOp::getIterationDomain(OpBuilder &builder) {
  auto sourceType = cast<RankedTensorType>(getSource().getType());
  if (sourceType.getRank() == kHmxTileRank) {
    return {};
  }
  return getOuterGridDomain(builder, getLoc(), getSource(),
                            getGridBatchRank(getSource()));
}

/// Stays in lockstep with `getIterationDomain`.
SmallVector<utils::IteratorType> TensorHmxUnpackOp::getLoopIteratorTypes() {
  auto sourceType = cast<RankedTensorType>(getSource().getType());
  if (sourceType.getRank() == kHmxTileRank) {
    return {};
  }
  return SmallVector<utils::IteratorType>(getGridBatchRank(getSource()) + 2,
                                          utils::IteratorType::parallel);
}

namespace {

/// Whether an iteration tile is one unbatched output tile, which unpacks from
/// a rank-3 source tile.
bool isSingleUnbatchedTile(int64_t batchRank, ArrayRef<OpFoldResult> sizes) {
  return batchRank == 0 && llvm::all_of(sizes, [](OpFoldResult size) {
           return isConstantIntValue(size, 1);
         });
}

/// The destination range for the iteration tile `offsets` / `sizes` of an
/// unpack: the batch tile, and the logical rows and columns of the output
/// tiles, clipped to the destination.
void getUnpackDestRange(OpBuilder &builder, Location loc, TensorHmxUnpackOp op,
                        int64_t batchRank, int64_t mTiles, int64_t nTiles,
                        ArrayRef<OpFoldResult> offsets,
                        ArrayRef<OpFoldResult> sizes,
                        SmallVector<OpFoldResult> &destOffsets,
                        SmallVector<OpFoldResult> &destSizes) {
  Value dest = op.getDest();
  destOffsets.assign(offsets.begin(), offsets.begin() + batchRank);
  destSizes.assign(sizes.begin(), sizes.begin() + batchRank);
  // A grid may have more tiles than a dynamic destination needs (it is sized
  // by an upper bound), so tiles past the destination's end take an empty,
  // in-bounds slice.
  auto rows = getClippedLogicalRange(
      builder, loc, dest, op.getDestDim(batchRank), mTiles, offsets[batchRank],
      sizes[batchRank], getHmxTileRowExtent(op.getSource().getType()));
  auto cols = getClippedLogicalRange(builder, loc, dest, batchRank + 1, nTiles,
                                     offsets[batchRank + 1],
                                     sizes[batchRank + 1], kHmxLogicalTileSize);
  destOffsets.append({rows.first, cols.first});
  destSizes.append({rows.second, cols.second});
  if (auto perm = op.getPermutation()) {
    SmallVector<OpFoldResult> logicalOffsets = destOffsets,
                              logicalSizes = destSizes;
    for (auto [axis, logical] : llvm::enumerate(*perm)) {
      destOffsets[axis] = logicalOffsets[logical];
      destSizes[axis] = logicalSizes[logical];
    }
  }
}

Value extractUnpackDestSlice(OpBuilder &builder, Location loc,
                             TensorHmxUnpackOp op, int64_t batchRank,
                             int64_t mTiles, int64_t nTiles,
                             ArrayRef<OpFoldResult> offsets,
                             ArrayRef<OpFoldResult> sizes) {
  SmallVector<OpFoldResult> destOffsets, destSizes;
  getUnpackDestRange(builder, loc, op, batchRank, mTiles, nTiles, offsets,
                     sizes, destOffsets, destSizes);
  return tensor::ExtractSliceOp::create(
             builder, loc, op.getDest(), destOffsets, destSizes,
             SmallVector<OpFoldResult>(batchRank + 2, builder.getIndexAttr(1)))
      .getResult();
}

} // namespace

/// Allows producer fusion only through complete physical source tiles.
bool TensorHmxUnpackOp::isOpFusableWithProducerSlices(
    ArrayRef<unsigned> operandNumbers,
    ArrayRef<SmallVector<OpFoldResult>> allOffsets,
    ArrayRef<SmallVector<OpFoldResult>> allSizes) {
  if (operandNumbers.size() != allOffsets.size() ||
      operandNumbers.size() != allSizes.size()) {
    return false;
  }
  // Only the packed source can be fused through, so exactly one slice is
  // expected; the destination is filled in by the fusion driver.
  if (operandNumbers.size() != 1 || operandNumbers[0] != 0) {
    return false;
  }
  auto sourceType = cast<RankedTensorType>(getSource().getType());
  if (sourceType.getRank() == kHmxTileRank) {
    return false;
  }
  int64_t batchRank = getGridBatchRank(getSource());
  auto destType = getLogicalDestType();
  if (!hasTileAlignedLogicalDest(destType, batchRank,
                                 getHmxTileRowExtent(sourceType))) {
    return false;
  }
  return takesWholeTiles(sourceType, batchRank + 2, allOffsets[0],
                         allSizes[0]) &&
         hasStaticGridTileSizes(batchRank, allSizes[0]);
}

/// Materializes the source tiles and the corresponding, possibly partial,
/// logical destination. One unbatched output tile reads a rank-3 source tile.
FailureOr<TilingResult>
TensorHmxUnpackOp::getTiledImplementation(OpBuilder &builder,
                                          ArrayRef<OpFoldResult> offsets,
                                          ArrayRef<OpFoldResult> sizes) {
  auto sourceType = cast<RankedTensorType>(getSource().getType());
  // Only a grid source has an outer grid that can be tiled.
  if (sourceType.getRank() == kHmxTileRank) {
    return failure();
  }
  int64_t batchRank = getGridBatchRank(getSource());
  if (offsets.size() != static_cast<size_t>(batchRank + 2) ||
      sizes.size() != offsets.size() ||
      !hasStaticGridTileSizes(batchRank, sizes)) {
    return failure();
  }
  Location loc = getLoc();
  Value sourceSlice;
  if (isSingleUnbatchedTile(batchRank, sizes)) {
    SmallVector<OpFoldResult> sliceOffsets, sliceSizes, strides;
    getGridSlice(builder, loc, getSource(), offsets, sizes, sliceOffsets,
                 sliceSizes, strides);
    auto tileType =
        RankedTensorType::get(sourceType.getShape().take_back(kHmxTileRank),
                              sourceType.getElementType());
    sourceSlice = tensor::ExtractSliceOp::create(
        builder, loc, tileType, getSource(), sliceOffsets, sliceSizes, strides);
  } else {
    sourceSlice = extractGridSlice(builder, loc, getSource(), offsets, sizes);
  }
  Value destSlice = extractUnpackDestSlice(
      builder, loc, *this, batchRank, sourceType.getDimSize(batchRank),
      sourceType.getDimSize(batchRank + 1), offsets, sizes);
  auto tiledOp =
      TensorHmxUnpackOp::create(builder, loc, destSlice.getType(), sourceSlice,
                                destSlice, getMode(), getPermutationAttr());
  return TilingResult{
      {tiledOp},
      SmallVector<Value>(tiledOp->getResults()),
      {sourceSlice.getDefiningOp(), destSlice.getDefiningOp()},
  };
}

/// Builds the consumer tile that uses the supplied fused producer tile.
FailureOr<TilingResult>
TensorHmxUnpackOp::getTiledImplementationFromOperandTiles(
    OpBuilder &builder, ArrayRef<unsigned> operandNumbers,
    ArrayRef<SmallVector<OpFoldResult>> allOffsets,
    ArrayRef<SmallVector<OpFoldResult>> allSizes) {
  SmallVector<OpFoldResult> iterOffsets, iterSizes;
  if (failed(getIterationDomainTileFromOperandTiles(builder, operandNumbers,
                                                    allOffsets, allSizes,
                                                    iterOffsets, iterSizes))) {
    return failure();
  }
  auto sourceType = cast<RankedTensorType>(getSource().getType());
  int64_t batchRank = getGridBatchRank(getSource());
  Value destSlice = extractUnpackDestSlice(
      builder, getLoc(), *this, batchRank, sourceType.getDimSize(batchRank),
      sourceType.getDimSize(batchRank + 1), iterOffsets, iterSizes);
  // Keep the original source operand here. The SCF consumer-fusion utility
  // replaces this operand with the already-computed producer tile after this
  // hook returns.
  auto tiledOp = TensorHmxUnpackOp::create(
      builder, getLoc(), destSlice.getType(), getSource(), destSlice, getMode(),
      getPermutationAttr());
  return TilingResult{
      {tiledOp},
      SmallVector<Value>(tiledOp->getResults()),
      {destSlice.getDefiningOp()},
  };
}

/// Projects complete packed source tiles onto the outer grid.
LogicalResult TensorHmxUnpackOp::getIterationDomainTileFromOperandTiles(
    OpBuilder &builder, ArrayRef<unsigned> operandNumbers,
    ArrayRef<SmallVector<OpFoldResult>> allOffsets,
    ArrayRef<SmallVector<OpFoldResult>> allSizes,
    SmallVectorImpl<OpFoldResult> &iterDomainOffsets,
    SmallVectorImpl<OpFoldResult> &iterDomainSizes) {
  if (!isOpFusableWithProducerSlices(operandNumbers, allOffsets, allSizes)) {
    return failure();
  }
  int64_t outerRank = getGridBatchRank(getSource()) + 2;
  iterDomainOffsets.assign(allOffsets[0].begin(),
                           allOffsets[0].begin() + outerRank);
  iterDomainSizes.assign(allSizes[0].begin(), allSizes[0].begin() + outerRank);
  return success();
}

/// Maps an iteration tile to its in-bounds logical result coordinates.
LogicalResult TensorHmxUnpackOp::getResultTilePosition(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, SmallVector<OpFoldResult> &resultOffsets,
    SmallVector<OpFoldResult> &resultSizes) {
  auto sourceType = cast<RankedTensorType>(getSource().getType());
  if (resultNumber != 0 || sourceType.getRank() == kHmxTileRank) {
    return failure();
  }
  int64_t batchRank = getGridBatchRank(getSource());
  if (offsets.size() != static_cast<size_t>(batchRank + 2)) {
    return failure();
  }
  // The verifier ties the result to the destination, so the extents are read
  // from the `dest` operand rather than from this op's own result.
  getUnpackDestRange(builder, getLoc(), *this, batchRank,
                     sourceType.getDimSize(batchRank),
                     sourceType.getDimSize(batchRank + 1), offsets, sizes,
                     resultOffsets, resultSizes);
  return success();
}

/// Maps a logical result tile of exactly one output tile per batch back to
/// the source grid (consumer fusion of an unpack's result).
FailureOr<TilingResult> TensorHmxUnpackOp::generateResultTileValue(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes) {
  auto sourceType = cast<RankedTensorType>(getSource().getType());
  if (resultNumber != 0 || sourceType.getRank() == kHmxTileRank) {
    return failure();
  }
  int64_t batchRank = getGridBatchRank(getSource());
  auto resultType = getLogicalDestType();
  SmallVector<OpFoldResult> logicalOffsets, logicalSizes;
  if (offsets.size() != static_cast<size_t>(batchRank + 2) ||
      offsets.size() != sizes.size())
    return failure();
  for (int64_t dim = 0; dim < batchRank + 2; ++dim) {
    logicalOffsets.push_back(offsets[getDestDim(dim)]);
    logicalSizes.push_back(sizes[getDestDim(dim)]);
  }
  offsets = logicalOffsets;
  sizes = logicalSizes;
  if (!isSingleLogicalHmxResultTile(
          resultType, batchRank, offsets.drop_front(batchRank),
          sizes.drop_front(batchRank), getHmxTileRowExtent(sourceType))) {
    return failure();
  }
  Location loc = getLoc();
  AffineExpr d0;
  bindDims(builder.getContext(), d0);
  auto toTileOffset = [&](OpFoldResult value, int64_t tileSize) {
    return affine::makeComposedFoldedAffineApply(builder, loc,
                                                 d0.floorDiv(tileSize), value);
  };
  SmallVector<OpFoldResult> iterOffsets(offsets.take_front(batchRank));
  SmallVector<OpFoldResult> iterSizes(sizes.take_front(batchRank));
  iterOffsets.append(
      {toTileOffset(offsets[batchRank], getHmxTileRowExtent(sourceType)),
       toTileOffset(offsets[batchRank + 1], kHmxLogicalTileSize)});
  iterSizes.append({builder.getIndexAttr(1), builder.getIndexAttr(1)});
  return getTiledImplementation(builder, iterOffsets, iterSizes);
}

// Inner-tile alignment hints describe linalg pack/unpack dimensions. HMX
// uses fixed physical tiles, so these overloads preserve its existing mapping.
FailureOr<TilingResult> TensorHmxMatmulOp::getTiledImplementation(
    OpBuilder &builder, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, ArrayRef<InnerTileAlignment>) {
  return getTiledImplementation(builder, offsets, sizes);
}

FailureOr<TilingResult> TensorHmxMatmulOp::generateResultTileValue(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, ArrayRef<InnerTileAlignment>) {
  return generateResultTileValue(builder, resultNumber, offsets, sizes);
}

FailureOr<TilingResult> TensorHmxPackOp::getTiledImplementation(
    OpBuilder &builder, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, ArrayRef<InnerTileAlignment>) {
  return getTiledImplementation(builder, offsets, sizes);
}

FailureOr<TilingResult> TensorHmxPackOp::generateResultTileValue(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, ArrayRef<InnerTileAlignment>) {
  return generateResultTileValue(builder, resultNumber, offsets, sizes);
}

FailureOr<TilingResult> TensorHmxUnpackOp::getTiledImplementation(
    OpBuilder &builder, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, ArrayRef<InnerTileAlignment>) {
  return getTiledImplementation(builder, offsets, sizes);
}

FailureOr<TilingResult> TensorHmxUnpackOp::generateResultTileValue(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, ArrayRef<InnerTileAlignment>) {
  return generateResultTileValue(builder, resultNumber, offsets, sizes);
}

FailureOr<TilingResult>
TensorHmxUnpackOp::getTiledImplementationFromOperandTiles(
    OpBuilder &builder, ArrayRef<unsigned> operandNumbers,
    ArrayRef<SmallVector<OpFoldResult>> allOffsets,
    ArrayRef<SmallVector<OpFoldResult>> allSizes,
    ArrayRef<InnerTileAlignment>) {
  return getTiledImplementationFromOperandTiles(builder, operandNumbers,
                                                allOffsets, allSizes);
}

LogicalResult TensorHmxUnpackOp::getIterationDomainTileFromOperandTiles(
    OpBuilder &builder, ArrayRef<unsigned> operandNumbers,
    ArrayRef<SmallVector<OpFoldResult>> allOffsets,
    ArrayRef<SmallVector<OpFoldResult>> allSizes,
    SmallVectorImpl<OpFoldResult> &iterDomainOffsets,
    SmallVectorImpl<OpFoldResult> &iterDomainSizes,
    ArrayRef<InnerTileAlignment>) {
  return getIterationDomainTileFromOperandTiles(
      builder, operandNumbers, allOffsets, allSizes, iterDomainOffsets,
      iterDomainSizes);
}

} // namespace mlir::iree_compiler::IREE::Hexagon
