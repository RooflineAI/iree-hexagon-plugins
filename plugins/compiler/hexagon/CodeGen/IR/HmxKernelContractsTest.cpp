// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// One valid call per kernel, then one violation of each rule.

#include "hexagon/CodeGen/IR/HmxKernelContracts.h"

#include "hexagon/dsp/ukernel/hmx/abi.h"

#include "iree/testing/gtest.h"

namespace mlir::iree_compiler::IREE::Hexagon {
namespace {

using ::testing::HasSubstr;

// Three ragged 33x33 batches, as in ROO-2548: 2x2 tiles per batch, grids four
// tiles apart.
HmxPackKernelCall validPack() {
  HmxPackKernelCall call;
  call.batchCount = 3;
  call.destBatchStride = 4 * 1024;
  call.sourceBatchStride = 33 * 33; // Unaligned batches are fine.
  call.sourceStride = 33;
  call.actualRows = 33;
  call.actualCols = 33;
  call.rowTiles = 2;
  call.colTiles = 2;
  call.flags = IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED |
               IREE_HEXAGON_HMX_PACK_GRID_COLUMN_MAJOR;
  return call;
}

HmxUnpackKernelCall validUnpack() {
  HmxUnpackKernelCall call;
  call.batchCount = 3;
  call.destBatchStride = 33 * 33 + 1;
  call.sourceBatchStride = 4 * 1024;
  call.destStride = 33;
  call.actualRows = 33;
  call.actualCols = 33;
  call.rowTiles = 2;
  call.colTiles = 2;
  call.mode = IREE_HEXAGON_HMX_UNPACK_OVERWRITE;
  return call;
}

std::string packError(HmxPackKernelCall call) {
  return checkHmxPackKernelCall(call).value_or("");
}
std::string unpackError(HmxUnpackKernelCall call) {
  return checkHmxUnpackKernelCall(call).value_or("");
}

TEST(HmxKernelContracts, ValidCalls) {
  EXPECT_EQ(checkHmxPackKernelCall(validPack()), std::nullopt);
  EXPECT_EQ(checkHmxUnpackKernelCall(validUnpack()), std::nullopt);
  HmxUnpackKernelCall accumulate = validUnpack();
  accumulate.mode = IREE_HEXAGON_HMX_UNPACK_ACCUMULATE;
  EXPECT_EQ(checkHmxUnpackKernelCall(accumulate), std::nullopt);
  // One batch: the batch strides are not read, so may be anything.
  HmxPackKernelCall single = validPack();
  single.batchCount = 1;
  single.destBatchStride = kUnknownHmxKernelArgument;
  single.sourceBatchStride = 5;
  EXPECT_EQ(checkHmxPackKernelCall(single), std::nullopt);
}

TEST(HmxKernelContracts, PackUnknownArgument) {
  HmxPackKernelCall call = validPack();
  call.sourceStride = kUnknownHmxKernelArgument;
  EXPECT_THAT(packError(call), HasSubstr("source stride must be known"));
}

TEST(HmxKernelContracts, PackArgumentOutOfRange) {
  HmxPackKernelCall call = validPack();
  call.sourceStride = int64_t{1} << 32;
  EXPECT_THAT(packError(call), HasSubstr("does not fit"));
  call = validPack();
  call.sourceStride = -1;
  EXPECT_THAT(packError(call), HasSubstr("does not fit"));
}

TEST(HmxKernelContracts, PackUnknownFlag) {
  HmxPackKernelCall call = validPack();
  call.flags = 0x4;
  EXPECT_THAT(packError(call), HasSubstr("pack flags (4)"));
}

TEST(HmxKernelContracts, PackStridedRows) {
  HmxPackKernelCall call = validPack();
  call.sourceElementStride = 2;
  EXPECT_THAT(packError(call), HasSubstr("source rows must be contiguous"));
}

TEST(HmxKernelContracts, PackEmptyBatchOrGrid) {
  HmxPackKernelCall call = validPack();
  call.batchCount = 0;
  EXPECT_THAT(packError(call), HasSubstr("batch count must be at least 1"));
  call = validPack();
  call.colTiles = 0;
  EXPECT_THAT(packError(call), HasSubstr("at least one tile"));
}

TEST(HmxKernelContracts, PackGridDoesNotCover) {
  HmxPackKernelCall call = validPack();
  call.actualRows = 65;
  EXPECT_THAT(packError(call), HasSubstr("row tiles (2) do not cover"));
  call = validPack();
  call.actualCols = 65;
  EXPECT_THAT(packError(call), HasSubstr("column tiles (2) do not cover"));
}

TEST(HmxKernelContracts, PackBatchStrideNotWholeTiles) {
  HmxPackKernelCall call = validPack();
  call.destBatchStride = 4 * 1024 + 32;
  EXPECT_THAT(packError(call), HasSubstr("multiple of one tile"));
}

TEST(HmxKernelContracts, PackBatchesOverlap) {
  HmxPackKernelCall call = validPack();
  call.destBatchStride = 3 * 1024;
  EXPECT_THAT(packError(call), HasSubstr("packed batches would overlap"));
}

TEST(HmxKernelContracts, UnpackUnknownMode) {
  HmxUnpackKernelCall call = validUnpack();
  call.mode = 2;
  EXPECT_THAT(unpackError(call), HasSubstr("unpack mode (2)"));
}

TEST(HmxKernelContracts, UnpackUnknownArgument) {
  HmxUnpackKernelCall call = validUnpack();
  call.destBatchStride = kUnknownHmxKernelArgument;
  EXPECT_THAT(unpackError(call),
              HasSubstr("destination batch stride must be known"));
}

TEST(HmxKernelContracts, UnpackGridDoesNotCover) {
  HmxUnpackKernelCall call = validUnpack();
  call.actualCols = 65;
  EXPECT_THAT(unpackError(call), HasSubstr("column tiles (2) do not cover"));
}

TEST(HmxKernelContracts, UnpackStridedRows) {
  HmxUnpackKernelCall call = validUnpack();
  call.destElementStride = 0;
  EXPECT_THAT(unpackError(call),
              HasSubstr("destination rows must be contiguous"));
}

TEST(HmxKernelContracts, UnpackRowsOverlap) {
  HmxUnpackKernelCall call = validUnpack();
  call.destStride = 32;
  EXPECT_THAT(unpackError(call), HasSubstr("destination rows would overlap"));
}

TEST(HmxKernelContracts, UnpackDestinationBatchesOverlap) {
  HmxUnpackKernelCall call = validUnpack();
  call.destBatchStride = 32 * 33 + 32; // One element short of 33x33.
  EXPECT_THAT(unpackError(call), HasSubstr("batches would overlap"));
}

TEST(HmxKernelContracts, UnpackSourceBatchStride) {
  HmxUnpackKernelCall call = validUnpack();
  call.sourceBatchStride = 4 * 1024 + 2;
  EXPECT_THAT(unpackError(call), HasSubstr("multiple of one tile"));
  call = validUnpack();
  call.sourceBatchStride = 2 * 1024;
  EXPECT_THAT(unpackError(call), HasSubstr("packed batches would overlap"));
}

} // namespace
} // namespace mlir::iree_compiler::IREE::Hexagon
