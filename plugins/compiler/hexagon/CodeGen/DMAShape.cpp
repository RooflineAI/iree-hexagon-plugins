// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/DMAShape.h"

namespace mlir::iree_compiler::hexagon::codegen {
namespace {

// Limits of the UserDMA descriptors (UserDMADescriptors.h): the length of a
// 1D transfer has 24 bits; the width, height and strides of a 2D transfer
// have 16 bits each. The runtime rejects longer 1D transfers and copies wider
// 2D transfers row by row, synchronously.
constexpr int64_t kMax1DTransferBytes = 0xFFFFFF;
constexpr int64_t kMax2DFieldValue = 0xFFFF;

/// Returns the static row stride of a rank 1 or 2 memref whose rows are dense
/// (i.e. whose innermost stride is 1), or nullopt. A rank 1 memref is one
/// row. A single row has no row stride either; its rows are dense.
std::optional<int64_t> getRowStride(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)) || strides.back() != 1)
    return std::nullopt;
  int64_t width = type.getShape().back();
  if (type.getRank() == 1 || type.getDimSize(0) == 1)
    return width;
  if (ShapedType::isDynamic(strides.front()))
    return std::nullopt;
  return strides.front();
}

} // namespace

std::optional<DMAShape> getSingleDMAShape(MemRefType ddrType,
                                          MemRefType vtcmType,
                                          MemRefType bufferType) {
  for (MemRefType type : {ddrType, vtcmType}) {
    if (type.getRank() < 1 || type.getRank() > 2 ||
        ShapedType::isDynamic(type.getShape().back()))
      return std::nullopt;
  }
  if (!bufferType.hasStaticShape())
    return std::nullopt;
  Type elementType = ddrType.getElementType();
  if (elementType != vtcmType.getElementType() || !elementType.isIntOrFloat() ||
      elementType.getIntOrFloatBitWidth() % 8 != 0)
    return std::nullopt;
  int64_t elementBytes = elementType.getIntOrFloatBitWidth() / 8;
  int64_t maxElements = vtcmType.hasStaticShape() ? vtcmType.getNumElements()
                                                  : bufferType.getNumElements();
  int64_t width = vtcmType.getShape().back();
  if (maxElements == 0 || ddrType.getShape().back() != width)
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
