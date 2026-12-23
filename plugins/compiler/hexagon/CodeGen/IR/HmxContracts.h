// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_IR_HMXCONTRACTS_H_
#define IREE_HEXAGON_CODEGEN_IR_HMXCONTRACTS_H_

#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "hexagon/CodeGen/IR/HmxKernelContracts.h"

#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"

#include <array>
#include <optional>

namespace mlir {
class Operation;

namespace iree_compiler::IREE::Hexagon {

// TODO: Think about a better way to setup these constants other than hardcoded
// values.
inline constexpr int64_t kHmxLogicalTileSize = 32;
inline constexpr int64_t kHmxTileRows = 16;
inline constexpr int64_t kHmxTileColumns = 32;
inline constexpr int64_t kHmxTileInterleave = 2;
inline constexpr int64_t kHmxConfigBytes = 256;

/// Rank of one physical HMX tile ([16, 32, 2]) and of a tile grid
/// ([row_tiles, column_tiles, 16, 32, 2]). Both forms appear on the
/// buffer-level operations: tiling reduces a grid to a single tile without
/// changing rank, while expansion and unpacking also accept the already
/// rank-reduced tile.
inline constexpr int64_t kHmxTileRank = 3;
inline constexpr int64_t kHmxTileGridRank = 5;

/// Base-address alignment, in bytes, that every HMX instruction requires of the
/// VTCM buffers it addresses: packed tile grids, accumulator read-out tiles,
/// and the accumulator-read config block. Bufferization allocates the HMX tile
/// buffers with it (the Hexagon allocation function in
/// Pipelines/Bufferization.cpp), `HexagonExpandHmxMatmulPass` allocates the
/// config with it, and `HexagonVerifyHmxRuntimeABIPass` rejects any buffer it
/// cannot prove, so they must agree on a single value.
inline constexpr int64_t kHmxAlignment = 2048;

/// Innermost three strides, in elements, of a contiguous physical [16, 32, 2]
/// HMX tile. The runtime kernels address tiles through these implicit strides
/// rather than reading them from a descriptor.
inline constexpr std::array<int64_t, 3> kHmxTileStrides = {
    kHmxTileColumns * kHmxTileInterleave, kHmxTileInterleave, 1};

/// Number of whole tiles of `tileSize` elements needed to cover `elements`.
constexpr int64_t getHmxTileCount(int64_t elements,
                                  int64_t tileSize = kHmxLogicalTileSize) {
  return (elements + tileSize - 1) / tileSize;
}

/// Number of logical elements covered by `tiles` whole 32x32 tiles.
constexpr int64_t getHmxElementCapacity(int64_t tiles) {
  return tiles * kHmxLogicalTileSize;
}

//===----------------------------------------------------------------------===//
// Tile types.
//
// A tile [groups, 32, interleave] holds groups * interleave rows and 32 columns
// of a matrix. Its element type and shape say what it is:
//
//   f16 matmul   activation, weight, read-out   [16, 32, 2] f16   32 rows
//   i8 matmul    activation (A)                 [16, 32, 4] i8    64 rows
//                weight (B)                     [8, 32, 4]  i8    32 rows
//                read-out                       [16, 32, 4] i32   64 rows
//
// An i8 weight grid has one more row of tiles than B needs, its last one. It
// holds the read-out configuration of each tile column (see
// IREE_HEXAGON_HMX_PACK_S8_WEIGHT in dsp/ukernel/hmx/abi.h), which depends on
// all weights of the column. The grid can therefore not be split along K.
//===----------------------------------------------------------------------===//

inline constexpr int64_t kHmxS8Interleave = 4;
inline constexpr int64_t kHmxS8ActivationGroups = 16;
inline constexpr int64_t kHmxS8WeightGroups = 8;
/// M of one i8 multiply. N and K are kHmxLogicalTileSize.
inline constexpr int64_t kHmxS8ActivationRows =
    kHmxS8ActivationGroups * kHmxS8Interleave;
/// The largest K whose i32 results the read-out gives exactly: the accumulator
/// has to stay below 2^30, and grows by up to 255 * 128 for each K.
inline constexpr int64_t kHmxS8MaxK = 32768;

enum class HmxTileRole { Activation, Weight, Readout };

/// The [groups, 32, interleave] shape of a tile of an f16 or i8 matmul.
std::array<int64_t, 3> getHmxTileShape(bool isS8, HmxTileRole role);

/// Rows of the matrix that one tile of `type`, a tile or a grid, holds.
int64_t getHmxTileRowExtent(ShapedType type);

/// Whether `type` is a grid (or tile) of i8 weights.
bool isHmxS8Weight(ShapedType type);

/// Rows of tiles at the end of the grid `type` that hold no part of the matrix.
int64_t getHmxExtraRowTiles(ShapedType type);

/// Base-address alignment of one tile of `type`, in bytes.
int64_t getHmxTileAlignment(ShapedType type);

/// Whether `type` is one i8 or i32 tile of an i8 matmul in `role`, or, with
/// `allowSingletonGrid`, a rank-5 grid of one.
bool isHmxS8SingleTile(ShapedType type, HmxTileRole role,
                       bool allowSingletonGrid);

/// Returns whether `type` is exactly !iree_hexagon.hmx.acc<64x32xi32>.
bool isHmxS32Accumulator(Type type);

/// Returns whether `type` has the statically shaped physical HMX tile suffix
/// [16, 32, 2]. This does not validate memory layout or alignment.
bool hasStaticHmxTileSuffix(ShapedType type);

/// Returns the compact matrix over the zero-offset prefix of a padded HMX grid.
Value createHmxCompactView(OpBuilder &builder, Location loc, Value grid,
                           MemRefType logicalType);

/// Whether the kernel supports the matrix extents and requested fast/capacity
/// policy.
bool supportsHmxInPlaceShape(int64_t rows, int64_t cols, bool transposed,
                             bool includeGeneralGrids);

/// Whether this owned contiguous f16 grid exactly covers the compact matrix
/// and fits the runtime grid permutation scratch limit.
bool isHmxInPlaceGrid(MemRefType type, int64_t rows, int64_t cols);

/// Returns whether `type` is a rank-5 HMX tile grid rather than a rank-3 single
/// physical tile. Only meaningful once the rank is known to be one of the two.
bool isHmxTileGrid(ShapedType type);

/// Returns whether the leading two tile-grid dimensions of `type` are static
/// and positive. Runtime lowering derives the grid capacity from them, so they
/// may not be dynamic even when the logical extents they cover are.
bool hasPositiveStaticTileGrid(ShapedType type);

/// Returns whether `type` is an f16 HMX tile: a rank-3 physical [16, 32, 2]
/// tile when `requireGrid` is false, or a rank-5 grid of them with positive
/// static tile counts when it is true. This is the single definition of the
/// tile shape contract; the `verify*` entry points below only choose how to
/// report it.
bool isHmxF16Tile(ShapedType type, bool requireGrid);

/// Returns whether `type` is exactly !iree_hexagon.hmx.acc<32x32xf32>.
bool isHmxAccumulator(Type type);

/// Verifies `isHmxF16Tile`, reporting which part of the contract failed. Used
/// where several tile forms are legal and the distinction helps the reader.
LogicalResult verifyHmxF16Tile(Operation *op, ShapedType type, StringRef role,
                               bool requireGrid);

/// Verifies that `type` holds exactly one f16 HMX tile, reporting a single
/// combined diagnostic. When `allowSingletonGrid` is true a rank-5 grid of one
/// tile is also accepted. Used by the primitives that have only one legal
/// operand shape, where naming it outright beats a staged diagnostic.
LogicalResult verifyHmxSingleF16Tile(Operation *op, ShapedType type,
                                     StringRef role, bool allowSingletonGrid);

/// Number of leading batch dimensions (0 or 1) of an HMX operand whose
/// unbatched rank is `unbatchedRank`; -1 when the rank is neither.
int64_t getHmxBatchRank(ShapedType type, int64_t unbatchedRank);

/// Verifies the shape and element-type contract shared by tensor and buffer HMX
/// pack operations: an f16 or i8 source [B?, rows, cols] (`dim` 0) or
/// [B?, cols, rows] (`dim` 1), and a grid [B?, g0, g1, tile...] of the same
/// element type whose
/// outer dims are (row tiles, col tiles), with matching batch and static grid
/// dims that cover the static source extents. Dynamic source extents are
/// checked at the runtime-lowering boundary.
LogicalResult verifyHmxPackContract(Operation *op, ShapedType sourceType,
                                    ShapedType destType, int64_t dim);

/// Verifies an HMX matmul: f16 or i8 grids lhs [B?, M_t, K_t, ...] (row-major
/// A), rhs [B?, K_t, N_t, ...], acc [B?, M_t, N_t, ...], with matching batch
/// and tile counts (an i8 rhs has K_t + 1 rows of tiles, and an i32 acc). When
/// `allowSingleTileAccumulator` is true, `accType` may be the rank-3
/// read-out tile of the buffer form, for singleton M and N grids.
LogicalResult verifyHmxMatmulContract(Operation *op, ShapedType lhsType,
                                      ShapedType rhsType, ShapedType accType,
                                      bool allowSingleTileAccumulator);

/// Verifies an HMX unpack: an f16 read-out grid [B?, M_t, N_t, 16, 32, 2] (or
/// one rank-3 tile) and an f16 or f32 destination [B?, M, N], or both i32.
LogicalResult verifyHmxUnpackContract(Operation *op, ShapedType sourceType,
                                      ShapedType destType);

/// Verifies that every buffer operand of an HMX buffer op lives in VTCM
/// (memory space 1), which HMX and the kernels address directly.
LogicalResult verifyHmxBufferInVTCM(Operation *op, Value buffer,
                                    StringRef role);

/// The `flags` argument of the pack kernel for a grid `destType`.
int64_t getHmxPackFlags(MemRefType destType, int64_t dim);

/// The pack-kernel call that lowers an `hmx.pack` of these buffers. Unknown
/// values (dynamic sizes or strides) are kUnknownHmxKernelArgument, except
/// that `rows` / `cols` overrides the matrix extents when given (an upper
/// bound proven elsewhere).
HmxPackKernelCall getHmxPackKernelCall(MemRefType sourceType,
                                       MemRefType destType, int64_t dim,
                                       std::optional<int64_t> rows = {},
                                       std::optional<int64_t> cols = {});

/// The unpack-kernel call that lowers an `hmx.unpack` of these buffers, in the
/// same conventions. A rank-3 source is a 1x1 grid.
HmxUnpackKernelCall getHmxUnpackKernelCall(MemRefType sourceType,
                                           MemRefType destType,
                                           HmxReadoutMode mode,
                                           std::optional<int64_t> rows = {},
                                           std::optional<int64_t> cols = {});

/// Whether every argument of the call is known.
bool isKnownHmxKernelCall(const HmxPackKernelCall &call);
bool isKnownHmxKernelCall(const HmxUnpackKernelCall &call);

//===----------------------------------------------------------------------===//
// Buffer placement contract.
//
// Where a VTCM buffer's base address comes from. Allocations set it when they
// are created; `HexagonVerifyHmxRuntimeABIPass` has to *prove* it before raw
// pointers are handed to the runtime kernels.
//
// Unlike the shape contracts above, these are not usable from an operation
// verifier: they inspect the surrounding IR and should not be run at any time.
//===----------------------------------------------------------------------===//

/// If `value` is produced by a memref operation that only reshapes or restricts
/// a buffer (cast, collapse_shape, expand_shape, subview), returns the buffer
/// it views. Returns a null Value otherwise, including for allocations,
/// `memref.assume_alignment` (which is an alignment source, not a transparent
/// view), block arguments, and operations this model does not cover.
///
/// A view's base address is derived from its source, so proving alignment
/// means walking this chain to the allocation.
Value getHmxMemRefViewSource(Value value);

/// Returns the alignment guaranteed by an allocation-like operation
/// (`memref.alloc`, `memref.alloca`, `hexagonmem.alloc`, or an explicit
/// `memref.assume_alignment`). Returns nullopt when `value` is not defined by
/// such an operation at all; an allocation that declares no alignment yields 0.
/// This looks only at the defining operation; `getHmxMemRefViewSource` sees
/// through views.
std::optional<int64_t> getDeclaredHmxAlignment(Value value);

/// Size in bytes of an element type the HMX runtime ABI can address, or 0 for
/// any other type. Pointer arithmetic and alignment reasoning both fail closed
/// on 0 rather than guessing a width.
unsigned getHmxElementSizeBytes(Type elementType);

/// Proves that the base address of `value` is a multiple of
/// `requiredAlignment`. Follows the `getHmxMemRefViewSource` view chain,
/// additionally accounting for the byte offset that a `memref.subview` adds;
/// dynamic offsets are proven through the integer-divisibility analysis carried
/// by `solver`, and anything unproven fails closed.
bool providesHmxAlignment(Value value, int64_t requiredAlignment,
                          DataFlowSolver &solver);

} // namespace iree_compiler::IREE::Hexagon
} // namespace mlir

#endif // IREE_HEXAGON_CODEGEN_IR_HMXCONTRACTS_H_
