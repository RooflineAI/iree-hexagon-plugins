// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/DMAShape.h"

#include "mlir/IR/BuiltinAttributes.h"

namespace mlir::iree_compiler::hexagon::codegen {
namespace {

// Limits of the UserDMA descriptors (UserDMADescriptors.h): the length of a
// 1D transfer has 24 bits; the width, height and strides of a 2D transfer
// have 16 bits each. The runtime rejects longer 1D transfers and copies wider
// 2D transfers row by row, synchronously.
constexpr int64_t kMax1DTransferBytes = 0xFFFFFF;
constexpr int64_t kMax2DFieldValue = 0xFFFF;

/// The elements of a row: all dimensions but the first, which counts the
/// rows. A rank-1 memref has rows of one element, so its length may be
/// dynamic like the number of rows of any other.
std::optional<int64_t> getRowWidth(MemRefType type) {
  ArrayRef<int64_t> row = type.getShape().drop_front();
  if (llvm::any_of(row, ShapedType::isDynamic))
    return std::nullopt;
  int64_t width = 1;
  for (int64_t size : row)
    width *= size;
  return width;
}

/// Returns the static row stride of a memref whose rows (everything after the
/// first dimension; a rank 1 memref is one row) are dense, or nullopt. A
/// single row has no row stride either; its rows are dense.
std::optional<int64_t> getRowStride(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)) || strides.back() != 1)
    return std::nullopt;
  std::optional<int64_t> width = getRowWidth(type);
  if (!width)
    return std::nullopt;
  // Walk outwards so each stride is known before it is multiplied.
  for (int64_t dim = type.getRank() - 1; dim > 1; --dim) {
    if (strides[dim - 1] != strides[dim] * type.getDimSize(dim))
      return std::nullopt;
  }
  if (type.getRank() == 1 || type.getDimSize(0) == 1)
    return *width;
  if (ShapedType::isDynamic(strides.front()))
    return std::nullopt;
  return strides.front();
}

/// `type` without its leading unit dimensions, which do not move the DMA's
/// start address.
MemRefType dropLeadingUnitDims(MemRefType type) {
  unsigned leading = 0;
  while (leading + 1 < type.getRank() && type.getDimSize(leading) == 1)
    ++leading;
  if (leading == 0)
    return type;
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)))
    return type;
  MemRefLayoutAttrInterface layout;
  ArrayRef<int64_t> innerStrides = ArrayRef(strides).drop_front(leading);
  if (!type.getLayout().isIdentity())
    layout = StridedLayoutAttr::get(type.getContext(), offset, innerStrides);
  return MemRefType::get(type.getShape().drop_front(leading),
                         type.getElementType(), layout, type.getMemorySpace());
}

} // namespace

std::optional<DMAShape> getSingleDMAShape(MemRefType ddrType,
                                          MemRefType vtcmType,
                                          MemRefType bufferType) {
  ddrType = dropLeadingUnitDims(ddrType);
  vtcmType = dropLeadingUnitDims(vtcmType);
  for (MemRefType type : {ddrType, vtcmType}) {
    if (type.getRank() < 1 || !getRowWidth(type))
      return std::nullopt;
  }
  if (!bufferType.hasStaticShape())
    return std::nullopt;
  bool multiDimRows = ddrType.getRank() > 2 || vtcmType.getRank() > 2;
  if (multiDimRows &&
      (!vtcmType.hasStaticShape() || ddrType.getRank() != vtcmType.getRank() ||
       ddrType.getShape().drop_front() != vtcmType.getShape().drop_front()))
    return std::nullopt;
  Type elementType = ddrType.getElementType();
  if (elementType != vtcmType.getElementType() || !elementType.isIntOrFloat() ||
      elementType.getIntOrFloatBitWidth() % 8 != 0)
    return std::nullopt;
  int64_t elementBytes = elementType.getIntOrFloatBitWidth() / 8;
  int64_t maxElements = vtcmType.hasStaticShape() ? vtcmType.getNumElements()
                                                  : bufferType.getNumElements();
  int64_t width = *getRowWidth(vtcmType);
  if (maxElements == 0 || *getRowWidth(ddrType) != width)
    return std::nullopt;
  // The lowering takes the row stride in VTCM to be the width.
  if (getRowStride(vtcmType) != width)
    return std::nullopt;

  std::optional<int64_t> stride = getRowStride(ddrType);
  if (!stride || *stride < width)
    return std::nullopt;
  if (*stride == width) {
    if (maxElements * elementBytes > kMax1DTransferBytes)
      return std::nullopt;
    return DMAShape{maxElements, std::nullopt, 0};
  }
  if (width * elementBytes > kMax2DFieldValue ||
      maxElements / width > kMax2DFieldValue ||
      *stride * elementBytes > kMax2DFieldValue)
    return std::nullopt;
  return DMAShape{maxElements, *stride, width};
}

} // namespace mlir::iree_compiler::hexagon::codegen
