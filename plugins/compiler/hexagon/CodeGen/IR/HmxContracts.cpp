// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/IR/HmxContracts.h"

#include "hexagon/CodeGen/IR/HexagonTypes.h"
#include "hexagon/dsp/ukernel/hmx/abi.h"

#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"

#include "mlir/Analysis/DataFlow/IntegerDivisibilityAnalysis.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"

#include <numeric>

namespace mlir::iree_compiler::IREE::Hexagon {
namespace {

// Fails closed for operations without an integer-divisibility model, including
// index casts. Add an upstream model if such offsets become part of the HMX
// lowering rather than guessing here.
bool isKnownMultipleOf(Value value, int64_t requiredMultiple,
                       DataFlowSolver &solver) {
  const auto *lattice =
      solver.lookupState<dataflow::IntegerDivisibilityLattice>(value);
  if (!lattice || lattice->getValue().isUninitialized()) {
    return false;
  }
  const ConstantIntDivisibility &divisibility = lattice->getValue().getValue();
  return divisibility.udiv() % requiredMultiple == 0 ||
         divisibility.sdiv() % requiredMultiple == 0;
}

// Byte offset that `subviewOp` adds to its source base address, reduced modulo
// `requiredAlignment`. Fails when the offset cannot be proven to preserve
// alignment.
FailureOr<int64_t> getSubViewByteOffsetModulo(memref::SubViewOp subviewOp,
                                              int64_t requiredAlignment,
                                              DataFlowSolver &solver) {
  auto sourceType = cast<MemRefType>(subviewOp.getSource().getType());
  SmallVector<int64_t> sourceStrides;
  int64_t sourceOffset;
  if (failed(sourceType.getStridesAndOffset(sourceStrides, sourceOffset))) {
    return failure();
  }
  int64_t elementBytes = getHmxElementSizeBytes(sourceType.getElementType());
  if (elementBytes == 0) {
    return failure();
  }

  int64_t byteOffsetModulo = 0;
  for (auto [offset, stride] :
       llvm::zip_equal(subviewOp.getMixedOffsets(), sourceStrides)) {
    if (ShapedType::isDynamic(stride)) {
      return failure();
    }
    int64_t strideBytes = stride * elementBytes;
    int64_t strideBytesModulo = strideBytes % requiredAlignment;
    std::optional<int64_t> constantOffset = getConstantIntValue(offset);
    if (!constantOffset) {
      // A dynamic offset preserves alignment when it is a multiple of
      // alignment/gcd(alignment, strideBytes). For example, a 32-column f32
      // tile offset is a multiple of 32; multiplied by its 4-byte innermost
      // stride it preserves 128-byte alignment.
      int64_t requiredOffsetMultiple =
          requiredAlignment /
          std::gcd(std::abs(strideBytes), requiredAlignment);
      if (!isKnownMultipleOf(cast<Value>(offset), requiredOffsetMultiple,
                             solver)) {
        return failure();
      }
      continue;
    }
    byteOffsetModulo +=
        ((*constantOffset % requiredAlignment) * strideBytesModulo) %
        requiredAlignment;
    byteOffsetModulo %= requiredAlignment;
  }
  return byteOffsetModulo;
}

} // namespace

bool supportsHmxInPlaceShape(int64_t rows, int64_t cols, bool transposed,
                             bool includeGeneralGrids) {
  constexpr int64_t limit = IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES;
  constexpr int64_t tile = kHmxLogicalTileSize;
  if (rows <= 0 || cols <= 0 || rows > limit * tile || cols > limit * tile ||
      getHmxTileCount(rows) * getHmxTileCount(cols) > limit)
    return false;
  return includeGeneralGrids || (rows <= tile && cols <= tile) ||
         (rows % tile == 0 && cols % tile == 0 &&
          (transposed ? rows == tile : cols <= 2 * tile));
}

bool isHmxInPlaceGrid(MemRefType type, int64_t rows, int64_t cols) {
  if (!type.getElementType().isF16() || !hasStaticHmxTileSuffix(type) ||
      !type.hasStaticShape() || !type.getLayout().isIdentity() ||
      !supportsHmxInPlaceShape(rows, cols, false, true))
    return false;
  int64_t rt = getHmxTileCount(rows), ct = getHmxTileCount(cols);
  ArrayRef<int64_t> shape = type.getShape().drop_back(kHmxTileRank);
  if (shape.empty())
    return rt == 1 && ct == 1;
  if (shape.size() == 3 && shape.front() == 1)
    shape = shape.drop_front();
  return shape.size() == 2 && shape[0] == rt && shape[1] == ct;
}

Value createHmxCompactView(OpBuilder &builder, Location loc, Value grid,
                           MemRefType logicalType) {
  auto group = [](MemRefType type) {
    return SmallVector<ReassociationIndices>{
        llvm::to_vector_of<int64_t>(llvm::seq<int64_t>(type.getRank()))};
  };
  Value flat = memref::CollapseShapeOp::create(
      builder, loc, grid, group(cast<MemRefType>(grid.getType())));
  int64_t elements = logicalType.getNumElements();
  if (elements != cast<MemRefType>(grid.getType()).getNumElements()) {
    auto prefixType = MemRefType::get({elements}, logicalType.getElementType(),
                                      MemRefLayoutAttrInterface{},
                                      logicalType.getMemorySpace());
    flat = memref::SubViewOp::create(
        builder, loc, prefixType, flat, ArrayRef<int64_t>{0},
        ArrayRef<int64_t>{elements}, ArrayRef<int64_t>{1});
  }
  return memref::ExpandShapeOp::create(builder, loc, logicalType, flat,
                                       group(logicalType));
}

bool hasStaticHmxTileSuffix(ShapedType type) {
  if (!type || type.getRank() < kHmxTileRank) {
    return false;
  }
  ArrayRef<int64_t> shape = type.getShape();
  return shape.take_back(kHmxTileRank) ==
         ArrayRef<int64_t>({kHmxTileRows, kHmxTileColumns, kHmxTileInterleave});
}

bool isHmxTileGrid(ShapedType type) {
  return type && type.getRank() == kHmxTileGridRank;
}

bool hasPositiveStaticTileGrid(ShapedType type) {
  for (unsigned dim : {0u, 1u}) {
    int64_t size = type.getDimSize(dim);
    if (ShapedType::isDynamic(size) || size <= 0) {
      return false;
    }
  }
  return true;
}

bool isHmxF16Tile(ShapedType type, bool requireGrid) {
  int64_t expectedRank = requireGrid ? kHmxTileGridRank : kHmxTileRank;
  return type && type.getRank() == expectedRank &&
         type.getElementType().isF16() && hasStaticHmxTileSuffix(type) &&
         (!requireGrid || hasPositiveStaticTileGrid(type));
}

bool isHmxAccumulator(Type type) {
  auto accType = dyn_cast<HmxAccType>(type);
  return accType &&
         accType.getShape() ==
             ArrayRef<int64_t>({kHmxLogicalTileSize, kHmxLogicalTileSize}) &&
         accType.getElementType().isF32();
}

LogicalResult verifyHmxF16Tile(Operation *op, ShapedType type, StringRef role,
                               bool requireGrid) {
  int64_t expectedRank = requireGrid ? kHmxTileGridRank : kHmxTileRank;
  if (type.getRank() != expectedRank || !type.getElementType().isF16()) {
    return op->emitOpError()
           << role << " must be a rank-" << expectedRank << " f16 HMX "
           << (requireGrid ? "tile grid" : "tile");
  }
  if (!hasStaticHmxTileSuffix(type)) {
    return op->emitOpError()
           << role << " must have the static physical suffix [16, 32, 2]";
  }
  if (requireGrid && !hasPositiveStaticTileGrid(type)) {
    return op->emitOpError()
           << role << " must have positive static tile-grid dimensions";
  }
  return success();
}

LogicalResult verifyHmxSingleF16Tile(Operation *op, ShapedType type,
                                     StringRef role, bool allowSingletonGrid) {
  bool grid = allowSingletonGrid && isHmxTileGrid(type);
  if (!isHmxF16Tile(type, /*requireGrid=*/grid) ||
      (grid && (type.getDimSize(0) != 1 || type.getDimSize(1) != 1))) {
    return op->emitOpError() << role << " must be one f16 [16, 32, 2] HMX tile";
  }
  return success();
}

int64_t getHmxBatchRank(ShapedType type, int64_t unbatchedRank) {
  int64_t batchRank = type.getRank() - unbatchedRank;
  return batchRank == 0 || batchRank == 1 ? batchRank : -1;
}

namespace {

// Verifies an f16 grid [B?, g0, g1, 16, 32, 2] with `batchRank` leading batch
// dims and positive static outer grid dims.
LogicalResult verifyHmxF16Grid(Operation *op, ShapedType type, StringRef role,
                               int64_t batchRank) {
  if (type.getRank() != kHmxTileGridRank + batchRank ||
      !type.getElementType().isF16()) {
    return op->emitOpError()
           << role << " must be a rank-" << kHmxTileGridRank + batchRank
           << " f16 HMX tile grid";
  }
  if (!hasStaticHmxTileSuffix(type)) {
    return op->emitOpError()
           << role << " must have the static physical suffix [16, 32, 2]";
  }
  for (int64_t dim : {batchRank, batchRank + 1}) {
    int64_t size = type.getDimSize(dim);
    if (ShapedType::isDynamic(size) || size <= 0) {
      return op->emitOpError()
             << role << " must have positive static tile-grid dimensions";
    }
  }
  return success();
}

// Verifies that two batch dims agree when both are static.
LogicalResult verifyBatchMatches(Operation *op, ShapedType a, StringRef aRole,
                                 ShapedType b, StringRef bRole,
                                 int64_t batchRank) {
  if (batchRank == 0) {
    return success();
  }
  int64_t aBatch = a.getDimSize(0), bBatch = b.getDimSize(0);
  if (!ShapedType::isDynamic(aBatch) && !ShapedType::isDynamic(bBatch) &&
      aBatch != bBatch) {
    return op->emitOpError()
           << aRole << " and " << bRole << " batch dimensions must match";
  }
  return success();
}

// Verifies that `tiles` tiles cover a static `extent`.
LogicalResult verifyTilesCover(Operation *op, int64_t tiles, int64_t extent,
                               StringRef what) {
  if (!ShapedType::isDynamic(extent) && tiles < getHmxTileCount(extent)) {
    return op->emitOpError() << what << " (" << tiles << ") do not cover ceil("
                             << extent << "/32) = " << getHmxTileCount(extent);
  }
  return success();
}

} // namespace

LogicalResult verifyHmxPackContract(Operation *op, ShapedType sourceType,
                                    ShapedType destType, int64_t dim) {
  int64_t batchRank = getHmxBatchRank(sourceType, 2);
  if (batchRank < 0 || !sourceType.getElementType().isF16()) {
    return op->emitOpError(
        "source must be a rank-2 f16 matrix or a rank-3 batch of them");
  }
  if (failed(verifyHmxF16Grid(op, destType, "destination", batchRank)) ||
      failed(verifyBatchMatches(op, sourceType, "source", destType,
                                "destination", batchRank))) {
    return failure();
  }
  if (dim != 0 && dim != 1) {
    return op->emitOpError("dim must be 0 or 1");
  }
  int64_t rows = sourceType.getDimSize(batchRank + dim);
  int64_t cols = sourceType.getDimSize(batchRank + 1 - dim);

  int64_t rowTiles = destType.getDimSize(batchRank);
  int64_t colTiles = destType.getDimSize(batchRank + 1);
  if (failed(verifyTilesCover(op, rowTiles, rows,
                              "destination grid's row tiles")) ||
      failed(verifyTilesCover(op, colTiles, cols,
                              "destination grid's column tiles"))) {
    return failure();
  }
  return success();
}

LogicalResult verifyHmxMatmulContract(Operation *op, ShapedType lhsType,
                                      ShapedType rhsType, ShapedType accType,
                                      bool allowSingleTileAccumulator) {
  int64_t batchRank = getHmxBatchRank(lhsType, kHmxTileGridRank);
  if (batchRank < 0) {
    return op->emitOpError("lhs must be a rank-5 f16 HMX tile grid or a "
                           "rank-6 batch of them");
  }
  if (failed(verifyHmxF16Grid(op, lhsType, "lhs", batchRank)) ||
      failed(verifyHmxF16Grid(op, rhsType, "rhs", batchRank)) ||
      failed(
          verifyBatchMatches(op, lhsType, "lhs", rhsType, "rhs", batchRank))) {
    return failure();
  }

  int64_t mTiles = lhsType.getDimSize(batchRank);
  int64_t kTiles = lhsType.getDimSize(batchRank + 1);
  int64_t rhsKTiles = rhsType.getDimSize(batchRank);
  int64_t nTiles = rhsType.getDimSize(batchRank + 1);
  if (kTiles != rhsKTiles) {
    return op->emitOpError("lhs and rhs K tile counts must match");
  }
  bool singleTileAcc = allowSingleTileAccumulator && batchRank == 0 &&
                       accType.getRank() == kHmxTileRank;
  if (singleTileAcc) {
    if (failed(verifyHmxF16Tile(op, accType, "accumulator",
                                /*requireGrid=*/false))) {
      return failure();
    }
    if (mTiles != 1 || nTiles != 1) {
      return op->emitOpError(
          "a rank-3 accumulator requires singleton lhs M and rhs N grids");
    }
    return success();
  }
  if (failed(verifyHmxF16Grid(op, accType, "accumulator", batchRank)) ||
      failed(verifyBatchMatches(op, lhsType, "lhs", accType, "accumulator",
                                batchRank))) {
    return failure();
  }
  if (accType.getDimSize(batchRank) != mTiles ||
      accType.getDimSize(batchRank + 1) != nTiles) {
    return op->emitOpError(
        "accumulator grid must match lhs M and rhs N tile counts");
  }
  return success();
}

LogicalResult verifyHmxUnpackContract(Operation *op, ShapedType sourceType,
                                      ShapedType destType) {
  bool singleTile = sourceType.getRank() == kHmxTileRank;
  int64_t batchRank =
      singleTile ? 0 : getHmxBatchRank(sourceType, kHmxTileGridRank);
  if (batchRank < 0) {
    return op->emitOpError("source must be a rank-3 HMX tile, a rank-5 tile "
                           "grid or a rank-6 batch of grids");
  }
  if (singleTile
          ? failed(verifyHmxF16Tile(op, sourceType, "source",
                                    /*requireGrid=*/false))
          : failed(verifyHmxF16Grid(op, sourceType, "source", batchRank))) {
    return failure();
  }
  Type element = destType.getElementType();
  if (destType.getRank() != 2 + batchRank ||
      (!element.isF16() && !element.isF32())) {
    return op->emitOpError() << "destination must be a rank-" << 2 + batchRank
                             << " f16 or f32 value";
  }
  if (failed(verifyBatchMatches(op, sourceType, "source", destType,
                                "destination", batchRank))) {
    return failure();
  }
  int64_t rows = destType.getDimSize(batchRank);
  int64_t cols = destType.getDimSize(batchRank + 1);
  if (singleTile) {
    for (int64_t size : {rows, cols}) {
      if (!ShapedType::isDynamic(size) && size > kHmxLogicalTileSize) {
        return op->emitOpError(
            "a rank-3 source can unpack at most one logical 32x32 tile");
      }
    }
    return success();
  }
  if (failed(verifyTilesCover(op, sourceType.getDimSize(batchRank), rows,
                              "source grid's row tiles")) ||
      failed(verifyTilesCover(op, sourceType.getDimSize(batchRank + 1), cols,
                              "source grid's column tiles"))) {
    return failure();
  }
  return success();
}

LogicalResult verifyHmxBufferInVTCM(Operation *op, Value buffer,
                                    StringRef role) {
  auto type = cast<MemRefType>(buffer.getType());
  auto space = dyn_cast_if_present<IntegerAttr>(type.getMemorySpace());
  if (!space || space.getInt() != 1) {
    return op->emitOpError() << role << " must be in VTCM (memory space 1)";
  }
  return success();
}

namespace {

// A static size or stride, or kUnknownHmxKernelArgument.
int64_t known(int64_t value) {
  return ShapedType::isDynamic(value) ? kUnknownHmxKernelArgument : value;
}

// Strides of `type`, all unknown when it has no strided layout.
SmallVector<int64_t> getKnownStrides(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset))) {
    return SmallVector<int64_t>(type.getRank(), kUnknownHmxKernelArgument);
  }
  for (int64_t &stride : strides) {
    stride = known(stride);
  }
  return strides;
}

} // namespace

HmxPackKernelCall getHmxPackKernelCall(MemRefType sourceType,
                                       MemRefType destType, int64_t dim,
                                       std::optional<int64_t> rows,
                                       std::optional<int64_t> cols) {
  int64_t batchRank = sourceType.getRank() - 2;
  SmallVector<int64_t> sourceStrides = getKnownStrides(sourceType);
  SmallVector<int64_t> destStrides = getKnownStrides(destType);

  HmxPackKernelCall call;
  call.batchCount = batchRank ? known(sourceType.getDimSize(0)) : 1;
  call.sourceBatchStride = batchRank ? sourceStrides[0] : 0;
  call.destBatchStride = batchRank ? destStrides[0] : 0;
  // The kernel walks the stored rows of the source, whichever axis they are.
  call.sourceStride = sourceStrides[batchRank];
  call.sourceElementStride = sourceStrides[batchRank + 1];
  call.actualRows =
      rows.value_or(known(sourceType.getDimSize(batchRank + dim)));
  call.actualCols =
      cols.value_or(known(sourceType.getDimSize(batchRank + 1 - dim)));
  call.rowTiles = destType.getDimSize(batchRank);
  call.colTiles = destType.getDimSize(batchRank + 1);
  call.flags = (dim == 1 ? IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED : 0u);
  return call;
}

HmxUnpackKernelCall getHmxUnpackKernelCall(MemRefType sourceType,
                                           MemRefType destType,
                                           HmxReadoutMode mode,
                                           std::optional<int64_t> rows,
                                           std::optional<int64_t> cols) {
  bool singleTile = sourceType.getRank() == kHmxTileRank;
  int64_t batchRank = destType.getRank() - 2;
  SmallVector<int64_t> sourceStrides = getKnownStrides(sourceType);
  SmallVector<int64_t> destStrides = getKnownStrides(destType);
  HmxUnpackKernelCall call;
  call.batchCount = batchRank ? known(destType.getDimSize(0)) : 1;
  call.sourceBatchStride = batchRank ? sourceStrides[0] : 0;
  call.destBatchStride = batchRank ? destStrides[0] : 0;
  call.destStride = destStrides[batchRank];
  call.destElementStride = destStrides[batchRank + 1];
  call.actualRows = rows.value_or(known(destType.getDimSize(batchRank)));
  call.actualCols = cols.value_or(known(destType.getDimSize(batchRank + 1)));
  call.rowTiles = singleTile ? 1 : sourceType.getDimSize(batchRank);
  call.colTiles = singleTile ? 1 : sourceType.getDimSize(batchRank + 1);
  call.mode = mode == HmxReadoutMode::Accumulate
                  ? IREE_HEXAGON_HMX_UNPACK_ACCUMULATE
                  : IREE_HEXAGON_HMX_UNPACK_OVERWRITE;
  return call;
}

bool isKnownHmxKernelCall(const HmxPackKernelCall &call) {
  return llvm::none_of(
      std::initializer_list<int64_t>{
          call.batchCount, call.destBatchStride, call.sourceBatchStride,
          call.sourceStride, call.sourceElementStride, call.actualRows,
          call.actualCols, call.rowTiles, call.colTiles, call.flags},
      [](int64_t v) { return v == kUnknownHmxKernelArgument; });
}

bool isKnownHmxKernelCall(const HmxUnpackKernelCall &call) {
  return llvm::none_of(
      std::initializer_list<int64_t>{
          call.batchCount, call.destBatchStride, call.sourceBatchStride,
          call.destStride, call.destElementStride, call.actualRows,
          call.actualCols, call.rowTiles, call.colTiles, call.mode},
      [](int64_t v) { return v == kUnknownHmxKernelArgument; });
}

Value getHmxMemRefViewSource(Value value) {
  if (auto transpose = value.getDefiningOp<memref::TransposeOp>())
    return transpose.getIn();
  if (auto castOp = value.getDefiningOp<memref::CastOp>()) {
    return castOp.getSource();
  }
  if (auto collapseOp = value.getDefiningOp<memref::CollapseShapeOp>()) {
    return collapseOp.getSrc();
  }
  if (auto expandOp = value.getDefiningOp<memref::ExpandShapeOp>()) {
    return expandOp.getSrc();
  }
  if (auto subviewOp = value.getDefiningOp<memref::SubViewOp>()) {
    return subviewOp.getSource();
  }
  return {};
}

std::optional<int64_t> getDeclaredHmxAlignment(Value value) {
  if (auto assumeOp = value.getDefiningOp<memref::AssumeAlignmentOp>()) {
    return static_cast<int64_t>(assumeOp.getAlignment());
  }
  if (auto allocOp = value.getDefiningOp<memref::AllocOp>()) {
    return static_cast<int64_t>(allocOp.getAlignment().value_or(0));
  }
  if (auto allocaOp = value.getDefiningOp<memref::AllocaOp>()) {
    return static_cast<int64_t>(allocaOp.getAlignment().value_or(0));
  }
  if (auto allocOp = value.getDefiningOp<hexagonmem::AllocOp>()) {
    return static_cast<int64_t>(allocOp.getAlignment());
  }
  return std::nullopt;
}

unsigned getHmxElementSizeBytes(Type elementType) {
  if (elementType.isF16() || elementType.isBF16()) {
    return 2;
  }
  if (elementType.isF32() || elementType.isInteger(32)) {
    return 4;
  }
  if (elementType.isInteger(8)) {
    return 1;
  }
  return 0;
}

bool providesHmxAlignment(Value value, int64_t requiredAlignment,
                          DataFlowSolver &solver) {
  if (std::optional<int64_t> declared = getDeclaredHmxAlignment(value)) {
    // A missing alignment on an allocation guarantees natural element
    // alignment only. Zero is divisible by every alignment, so do not feed
    // the sentinel for an unspecified alignment into the divisibility test.
    int64_t alignment = *declared;
    if (alignment == 0)
      alignment = getHmxElementSizeBytes(
          cast<MemRefType>(value.getType()).getElementType());
    return alignment > 0 && alignment % requiredAlignment == 0;
  }

  auto subviewOp = value.getDefiningOp<memref::SubViewOp>();
  if (!subviewOp) {
    // Every other view forwards its source's base address unchanged.
    Value source = getHmxMemRefViewSource(value);
    return source && providesHmxAlignment(source, requiredAlignment, solver);
  }
  if (!providesHmxAlignment(subviewOp.getSource(), requiredAlignment, solver)) {
    return false;
  }
  FailureOr<int64_t> byteOffsetModulo =
      getSubViewByteOffsetModulo(subviewOp, requiredAlignment, solver);
  return succeeded(byteOffsetModulo) && *byteOffsetModulo == 0;
}
} // namespace mlir::iree_compiler::IREE::Hexagon
