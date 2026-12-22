// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Call contracts of the HMX batch pack and unpack kernels
// (plugins/runtime/hexagon/dsp/ukernel/hmx/api.h): what one call's integer
// arguments must satisfy for the kernel to compute what it documents. They
// cover the arguments themselves; buffer placement and base alignment are the
// buffer placement contract in HmxContracts.h.
//
// Kept free of MLIR so that the rules can be unit-tested on their own; the
// memref-level op verifiers and HexagonVerifyHmxRuntimeABIPass call them with
// the values they can prove, and pass kUnknownHmxKernelArgument for the rest.
// Every rule that needs an unknown value fails: the kernels do not check their
// arguments.

#ifndef IREE_HEXAGON_CODEGEN_IR_HMXKERNELCONTRACTS_H_
#define IREE_HEXAGON_CODEGEN_IR_HMXKERNELCONTRACTS_H_

#include <cstdint>
#include <optional>
#include <string>

namespace mlir::iree_compiler::IREE::Hexagon {

/// An argument value the caller cannot prove.
inline constexpr int64_t kUnknownHmxKernelArgument = INT64_MIN;

/// The packed tiles a kernel call works on. The defaults are the f16 tiles.
struct HmxKernelTile {
  /// Rows of the matrix in one tile. Every tile has 32 columns.
  int64_t rows = 32;
  /// Elements of one packed tile.
  int64_t elements = 1024;
  /// Rows of tiles at the end of the grid that hold no part of the matrix.
  int64_t extraRowTiles = 0;
  /// The kernel's valid flags, for a pack.
  int64_t validFlags = 0x1;
};

/// Arguments of one `iree_hexagon_hmx_pack_{f16,s8}` call. Strides are in
/// elements. `actualRows` / `actualCols` are upper bounds of the logical
/// extents (rows are the interleaved axis). The batch strides are not read
/// when `batchCount` is 1.
struct HmxPackKernelCall {
  int64_t batchCount = 1;
  int64_t destBatchStride = 0;
  int64_t sourceBatchStride = 0;
  int64_t sourceStride = 0;
  /// Elements between neighbours in a source row; the kernel needs 1.
  int64_t sourceElementStride = 1;
  int64_t actualRows = 0;
  int64_t actualCols = 0;
  int64_t rowTiles = 0;
  int64_t colTiles = 0;
  int64_t flags = 0;
  HmxKernelTile tile = {};
};

/// Arguments of one `iree_hexagon_hmx_unpack_{f16_to_{f16,f32},s32_to_s32}`
/// call, in the same conventions.
struct HmxUnpackKernelCall {
  int64_t batchCount = 1;
  int64_t destBatchStride = 0;
  int64_t sourceBatchStride = 0;
  int64_t destStride = 0;
  /// Elements between neighbours in a destination row; the kernel needs 1.
  int64_t destElementStride = 1;
  int64_t actualRows = 0;
  int64_t actualCols = 0;
  int64_t rowTiles = 0;
  int64_t colTiles = 0;
  int64_t mode = 0;
  HmxKernelTile tile = {};
};

/// Returns why `call` violates the pack kernel's contract, or std::nullopt:
/// - every argument fits the kernel's uint32_t parameter;
/// - `flags` has only the kernel's valid bits;
/// - source rows are contiguous (element stride 1);
/// - at least one batch and one tile per grid axis, and the grid covers
///   ceil(actual / tile extent) tiles on each axis;
/// - with several batches, the destination grids are whole tiles apart
///   (each stays aligned to its tile size) and do not overlap.
/// The source has no alignment or stride requirement beyond its element: the
/// kernel reads rows at any address.
std::optional<std::string>
checkHmxPackKernelCall(const HmxPackKernelCall &call);

/// Returns why `call` violates an unpack kernel's contract, or std::nullopt:
/// - every argument fits the kernel's uint32_t parameter;
/// - `mode` is IREE_HEXAGON_HMX_UNPACK_ACCUMULATE or _OVERWRITE;
/// - destination rows are contiguous (element stride 1);
/// - at least one batch and one tile per grid axis, and the grid covers
///   ceil(actual / tile extent) tiles on each axis;
/// - destination rows do not overlap (stride >= columns when there is more
///   than one row), nor, with several batches, do destination batches;
/// - with several batches, the source grids are whole tiles apart and do not
///   overlap.
/// The destination has no alignment requirement beyond its element.
std::optional<std::string>
checkHmxUnpackKernelCall(const HmxUnpackKernelCall &call);

} // namespace mlir::iree_compiler::IREE::Hexagon

#endif // IREE_HEXAGON_CODEGEN_IR_HMXKERNELCONTRACTS_H_
