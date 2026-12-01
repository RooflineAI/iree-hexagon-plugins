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
/// and the accumulator-read config block. `HexagonExpandHmxMatmulPass` creates
/// the allocations that must satisfy this, and `HexagonVerifyHmxRuntimeABIPass`
/// rejects the ones it cannot prove, so the two must agree on a single value.
inline constexpr int64_t kHmxAlignment = 2048;

/// Innermost three strides, in elements, of a contiguous physical [16, 32, 2]
/// HMX tile. The runtime kernels address tiles through these implicit strides
/// rather than reading them from a descriptor.
inline constexpr std::array<int64_t, 3> kHmxTileStrides = {
    kHmxTileColumns * kHmxTileInterleave, kHmxTileInterleave, 1};

/// Number of whole 32x32 logical tiles needed to cover `elements`.
constexpr int64_t getHmxTileCount(int64_t elements) {
  return (elements + kHmxLogicalTileSize - 1) / kHmxLogicalTileSize;
}

/// Number of logical elements covered by `tiles` whole 32x32 tiles.
constexpr int64_t getHmxElementCapacity(int64_t tiles) {
  return tiles * kHmxLogicalTileSize;
}

/// Returns whether `type` has the statically shaped physical HMX tile suffix
/// [16, 32, 2]. This does not validate memory layout or alignment.
bool hasStaticHmxTileSuffix(ShapedType type);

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
/// pack operations: an f16 source [B?, rows, cols] (`dim` 0) or
/// [B?, cols, rows] (`dim` 1), and an f16 grid [B?, g0, g1, 16, 32, 2] whose
/// outer dims are (row tiles, col tiles) in `row_major` order and (col tiles,
/// row tiles) in `column_major` order, with matching batch and static grid
/// dims that cover the static source extents. Dynamic source extents are
/// checked at the runtime-lowering boundary.
LogicalResult verifyHmxPackContract(Operation *op, ShapedType sourceType,
                                    ShapedType destType, int64_t dim,
                                    HmxGridOrder gridOrder);

/// Verifies an HMX matmul: f16 grids lhs [B?, M_t, K_t, ...] (row-major A),
/// rhs [B?, K_t, N_t, ...] or [B?, N_t, K_t, ...] (`rhsGridOrder`), acc
/// [B?, M_t, N_t, ...], with matching batch and tile counts. When
/// `allowSingleTileAccumulator` is true, `accType` may be the rank-3
/// read-out tile of the buffer form, for singleton M and N grids.
LogicalResult verifyHmxMatmulContract(Operation *op, ShapedType lhsType,
                                      ShapedType rhsType, ShapedType accType,
                                      HmxGridOrder rhsGridOrder,
                                      bool allowSingleTileAccumulator);

/// Verifies an HMX unpack: an f16 read-out grid [B?, M_t, N_t, 16, 32, 2] (or
/// one rank-3 tile) and a destination [B?, M, N] whose element type `mode`
/// allows: f16 or f32 for `accumulate`, f32 for `overwrite`, f16 for
/// `narrow`.
LogicalResult verifyHmxUnpackContract(Operation *op, ShapedType sourceType,
                                      ShapedType destType, HmxReadoutMode mode);

/// Verifies that every buffer operand of an HMX buffer op lives in VTCM
/// (memory space 1), which HMX and the kernels address directly.
LogicalResult verifyHmxBufferInVTCM(Operation *op, Value buffer,
                                    StringRef role);

/// The pack-kernel call that lowers an `hmx.pack` of these buffers. Unknown
/// values (dynamic sizes or strides) are kUnknownHmxKernelArgument, except
/// that `rows` / `cols` overrides the matrix extents when given (an upper
/// bound proven elsewhere).
HmxPackKernelCall getHmxPackKernelCall(MemRefType sourceType,
                                       MemRefType destType, int64_t dim,
                                       HmxGridOrder gridOrder,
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
// Where a VTCM buffer's base address comes from. Two passes reason about this:
// `HexagonExpandHmxMatmulPass` has to *produce* HMX
// operands whose base address is `kHmxAlignment`-aligned, and
// `HexagonVerifyHmxRuntimeABIPass` has to *prove* that they are before raw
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
/// A view's base address is derived from its source, so every caller must
/// follow the same chain: proving alignment means walking to the allocation,
/// and repairing alignment means replacing that allocation rather than the
/// view.
Value getHmxMemRefViewSource(Value value);

/// Walks `getHmxMemRefViewSource` to the buffer that actually owns the storage
/// behind `value`. Returns `value` itself when it is not a view.
Value getHmxAllocationBase(Value value);

/// Returns the alignment guaranteed by an allocation-like operation
/// (`memref.alloc`, `memref.alloca`, `hexagonmem.alloc`, or an explicit
/// `memref.assume_alignment`). Returns nullopt when `value` is not defined by
/// such an operation at all; an allocation that declares no alignment yields 0.
/// This looks only at the defining operation; use `getHmxAllocationBase` first
/// to see through views.
std::optional<int64_t> getDeclaredHmxAlignment(Value value);

/// Size in bytes of an element type the HMX runtime ABI can address, or 0 for
/// any other type. Pointer arithmetic and alignment reasoning both fail closed
/// on 0 rather than guessing a width.
unsigned getHmxElementSizeBytes(Type elementType);

/// Proves that the base address of `value` is a multiple of
/// `requiredAlignment`. Follows the same view chain as `getHmxAllocationBase`,
/// additionally accounting for the byte offset that a `memref.subview` adds;
/// dynamic offsets are proven through the integer-divisibility analysis carried
/// by `solver`, and anything unproven fails closed.
bool providesHmxAlignment(Value value, int64_t requiredAlignment,
                          DataFlowSolver &solver);

} // namespace iree_compiler::IREE::Hexagon
} // namespace mlir

#endif // IREE_HEXAGON_CODEGEN_IR_HMXCONTRACTS_H_
