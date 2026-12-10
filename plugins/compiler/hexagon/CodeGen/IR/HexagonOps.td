// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_IR_HEXAGONOPS
#define IREE_HEXAGON_CODEGEN_IR_HEXAGONOPS

include "hexagon/CodeGen/IR/HexagonAttrs.td"
include "hexagon/CodeGen/IR/HexagonDialect.td"
include "hexagon/CodeGen/IR/HexagonEnums.td"
include "hexagon/CodeGen/IR/HexagonTypes.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/TilingInterface.td"
include "mlir/Interfaces/ValueBoundsOpInterface.td"

//===----------------------------------------------------------------------===//
// Base op class.
//===----------------------------------------------------------------------===//

class IREEHexagon_Op<string mnemonic, list<Trait> traits = []> :
    Op<IREEHexagon_Dialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Runtime state ops.
//===----------------------------------------------------------------------===//

def IREEHexagon_GetRuntimeStateOp :
    IREEHexagon_Op<"get_runtime_state", [Pure]> {
  let summary = "Get the active Hexagon runtime state";
  let description = [{
    Produces the runtime state used by the surrounding dispatch. The operation
    lowers to loading the runtime state pointer from Hexagon's extended dispatch
    state. As the loaded pointer is not changing while a dispatch is running and
    nothing else that is compiled in a dispatch can read or write this pointer,
    it is safe here to not annotate [MemoryEffects<[MemRead]>].
  }];

  let arguments = (ins);

  let results = (outs IREEHexagon_RuntimeStateType:$state);

  let assemblyFormat = "attr-dict `:` type($state)";
}

//===----------------------------------------------------------------------===//
// Profiler marker ops.
//===----------------------------------------------------------------------===//

def IREEHexagon_ProfilerBeginOp :
    IREEHexagon_Op<"profiler.begin", [MemoryEffects<[MemWrite]>]> {
  let summary = "Begin a Hexagon DSP profiler marker zone";
  let description = [{
    Marks the beginning of a generated profiler zone. The operation lowers to
    `hexagon_runtime_profiler_zone_begin`.
  }];

  let arguments = (ins
      IREEHexagon_RuntimeStateType:$state,
      IREEHexagon_ProfilerZoneAttr:$zone_type,
      OptionalAttr<StrAttr>:$extra_info
  );

  let results = (outs IREEHexagon_ProfilerRecordType:$record);

  let assemblyFormat =
      "$state prop-dict attr-dict `:` type($state) `->` type($record)";
}

def IREEHexagon_ProfilerEndOp :
    IREEHexagon_Op<"profiler.end", [MemoryEffects<[MemWrite]>]> {
  let summary = "End a Hexagon DSP profiler marker zone";
  let description = [{
    Marks the end of a generated profiler zone. The operation lowers to
    `hexagon_runtime_profiler_zone_end`. The `record` operand is the value
    produced by the corresponding `profiler.begin` operation.
  }];

  let arguments = (ins IREEHexagon_ProfilerRecordType:$record);

  let assemblyFormat = "$record attr-dict `:` type($record)";
}

//===----------------------------------------------------------------------===//
// VTCM staging operations.
//===----------------------------------------------------------------------===//

def IREEHexagon_StageToVTCMOp :
    IREEHexagon_Op<"stage_to_vtcm",
                   [AllTypesMatch<["source", "result"]>, Pure,
                    DeclareOpInterfaceMethods<ValueBoundsOpInterface,
                        ["populateBoundsForShapedValueDim"]>]> {
  let summary = [{
    Mark a tensor value for later materialization in VTCM.
  }];
  let description = [{
    Tensor-level marker indicating that the given tensor value should be
    materialized in VTCM after tiling is complete.

    This op does not perform a copy, allocate storage, initiate DMA, or
    otherwise model a memory side effect. It is intentionally `Pure`: generic
    tensor tiling and fusion passes may clone, move, speculate, or DCE this op
    using normal SSA value semantics.

    This op is used as an opaque fusion barrier. Unlike
    `bufferization.alloc_tensor copy(...)`, it does not implement
    `TilingInterface` and is not a `linalg::LinalgOp`, so downstream SCF
    producer-fusion utilities do not tile/fuse through it.

    This is important because `bufferization.alloc_tensor copy(...)` carries
    allocation effects. Some tiling/fusion utilities may speculatively clone
    producers before rejecting them for fusion; if those producers already
    carry allocation effects, the dead clones are not removed by standard DCE.
    Keeping this op as a pure tensor-level marker avoids introducing real
    allocation effects before tiling is complete.

    `HexagonLowerVTCMStagingPass` must lower this op immediately before
    bufferization to `bufferization.alloc_tensor copy(...)` with the
    appropriate VTCM memory-space/materialization semantics. No
    `stage_to_vtcm` ops should survive past that lowering boundary.
  }];

  let arguments = (ins
    AnyRankedTensor:$source
  );

  let results = (outs
    AnyRankedTensor:$result
  );

  let assemblyFormat = [{
    $source attr-dict `:` type($result)
  }];
}

def IREEHexagon_VTCMEmptyOp :
    IREEHexagon_Op<"vtcm_empty",
                   [Pure,
                    DeclareOpInterfaceMethods<ValueBoundsOpInterface,
                        ["populateBoundsForShapedValueDim"]>]> {
  let summary = [{
    Create a tensor-level empty value that should later materialize in VTCM.
  }];
  let description = [{
    Tensor-level marker for an uninitialized tensor value that should be
    materialized in VTCM after tiling is complete.

    This op is analogous to a VTCM-placed `tensor.empty` at the tensor IR
    level. It is expected to be lowered to
    `bufferization.alloc_tensor` before bufferization.

    For more information, read the description from its sister op `IREEHexagon_StageToVTCMOp`.
  }];

  // Explicit size values for each dynamic dimension in $result, following the
  // same convention as tensor.empty. Must have exactly as many entries as
  // there are `?` dimensions in the result type.
  let arguments = (ins Variadic<Index>:$dynamicSizes);

  let results = (outs
    AnyRankedTensor:$result
  );

  let assemblyFormat = [{
    `(` $dynamicSizes `)` attr-dict `:` type($result)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// HMX compute operations.
//
// Packed grids. HMX multiplies 32x32 tiles of f16. A logical matrix
// [rows][cols], whose rows are the interleaved axis (M for A, K for B), is
// packed into tiles of shape [16, 32, 2]:
//   tile (r, c)[p, q, s] = matrix[32 * r + 2 * p + s, 32 * c + q],
// zero outside the matrix. A grid holds the tiles in [row_tiles, col_tiles, 16, 32, 2] order. Every operand may have one leading
// batch dimension; the batch dimensions of an op's operands agree.
//
// Operands of these ops live in VTCM. The tensor forms leave that to the code
// that creates them (operands are slices of staged values); the buffer forms
// check memory space 1.
//===----------------------------------------------------------------------===//

def IREEHexagon_HmxReadoutModeProp : EnumProp<IREEHexagon_HmxReadoutMode>;

def IREEHexagon_HmxMatmulOp :
    IREEHexagon_Op<"hmx.matmul",
                   [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Buffer form of hmx.tensor_matmul";
  let description = [{
    Same semantics as `hmx.tensor_matmul`, on buffers: writes the f16
    read-out grid into `acc`, which it does not read.
    `HexagonExpandHmxMatmulPass` expands it into the HMX primitives
    (`hmx.acc.zero`, a K loop of `hmx.mma`, `hmx.acc.read`); it must cover one
    output tile by then. `acc` may also be the rank-3 read-out tile itself.
  }];

  let arguments = (ins
    AnyMemRef:$lhs,
    AnyMemRef:$rhs,
    AnyMemRef:$acc
  );

  let results = (outs);

  let assemblyFormat = [{
    `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $acc `:` type($acc) `)` prop-dict attr-dict
  }];

  let hasVerifier = 1;
}

def IREEHexagon_HmxPackOp :
    IREEHexagon_Op<"hmx.pack",
                   [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Buffer form of hmx.tensor_pack";
  let description = [{
    Same semantics as `hmx.tensor_pack`, on buffers: writes the packed grid
    into `dest`, which it does not read. Lowered to a call of the HMX pack
    kernel, whose argument contract (`checkHmxPackKernelCall`) the verifier
    checks whenever the call is static.
  }];

  let arguments = (ins
    AnyMemRef:$source,
    AnyMemRef:$dest,
    I64Attr:$dim
  );

  let results = (outs);

  let assemblyFormat = [{
    `ins` `(` $source `:` type($source) `)` `outs` `(` $dest `:` type($dest) `)`
    prop-dict attr-dict
  }];

  let hasVerifier = 1;
}

def IREEHexagon_HmxUnpackOp :
    IREEHexagon_Op<"hmx.unpack",
                   [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Buffer form of hmx.tensor_unpack";
  let description = [{
    Same semantics as `hmx.tensor_unpack`, on buffers. Reads `dest` only in
    `accumulate` mode. Lowered to a call of an HMX unpack kernel, whose
    argument contract (`checkHmxUnpackKernelCall`) the verifier checks
    whenever the call is static.
  }];

  let arguments = (ins
    AnyMemRef:$source,
    AnyMemRef:$dest,
    IREEHexagon_HmxReadoutModeProp:$mode
  );

  let results = (outs);

  let assemblyFormat = [{
    `ins` `(` $source `:` type($source) `)` `outs` `(` $dest `:` type($dest) `)`
    prop-dict attr-dict
  }];

  let hasVerifier = 1;
}

// Destructive buffer-level layouts share one physical tile grid. Logical
// matrix extents can be smaller than its padded capacity.
class IREEHexagon_HmxInPlaceTileOp<string mnemonic, dag extra = (ins)> : IREEHexagon_Op<mnemonic> {
  let arguments = !con((ins Arg<AnyMemRef, "aligned tile storage", [MemRead, MemWrite]>:$tile,
      ConfinedAttr<I64Attr, [IntPositive]>:$rows,
      ConfinedAttr<I64Attr, [IntPositive]>:$cols), extra);
  let assemblyFormat = "$tile prop-dict attr-dict `:` type($tile)";
  let hasVerifier = 1;
}

def IREEHexagon_HmxPackInPlaceOp : IREEHexagon_HmxInPlaceTileOp<"hmx.pack_in_place", (ins UnitAttr:$transposed)> {
  let summary = "Pack the compact f16 matrix at the start of the tile grid, padding with zero";
}

def IREEHexagon_HmxUnpackInPlaceOp : IREEHexagon_HmxInPlaceTileOp<"hmx.unpack_in_place"> {
  let summary = "Unpack a readout grid into its compact row-major f16 prefix";
}

def IREEHexagon_TensorHmxMatmulOp :
    IREEHexagon_Op<"hmx.tensor_matmul",
                   [AllTypesMatch<["acc", "result"]>,
                    DestinationStyleOpInterface,
                    DeclareOpInterfaceMethods<TilingInterface,
                       ["getIterationDomain",
                        "getLoopIteratorTypes",
                        "isOpFusableWithConsumerSlice",
                        "getResultTilePosition",
                        "getTiledImplementation",
                        "getIterationDomainTileFromResultTile",
                        "generateResultTileValue"]>,
                    Pure]> {
  let summary = "HMX matmul of packed grids: one f16 read-out per output tile";
  let description = [{
    `lhs` is A packed `row_major` ([B?, M_tiles, K_tiles, 16, 32, 2], rows =
    M); `rhs` is B packed as [B?, K_tiles, N_tiles, ...] (rows = K); the result is the read-out grid
    [B?, M_tiles, N_tiles, 16, 32, 2], which holds C = A x B in the packed
    layout (rows = M).

    For every output tile, HMX accumulates the products over **all** K tiles
    in its accumulator, at f32 precision or more, then reads the accumulator
    out once, rounded to f16. The op therefore cannot be split along K: its
    iteration domain is [B?, M_tiles, N_tiles], all parallel, and K stays
    inside each iteration. K can only be split on `linalg`, before
    conversion; each chunk then becomes its own op, with its own rounding.
    The init is not read, so a slice of an empty VTCM value as init
    canonicalizes to an empty VTCM value of the slice's type. Tile sizes must
    divide the two tile-grid dims: a non-dividing size would give the edge block
    a dynamic tile grid, which the verifier rejects, so tiling fails instead.

    The init `acc` is not read: it only provides the result's shape and
    storage. An initial value of the matmul (a bias, or anything that is not
    an empty buffer) is the destination of the `hmx.tensor_unpack` that reads
    this result.
  }];

  let arguments = (ins
    AnyRankedTensor:$lhs,
    AnyRankedTensor:$rhs,
    AnyRankedTensor:$acc
  );

  let results = (outs
    AnyRankedTensor:$result
  );

  let assemblyFormat = [{
    `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $acc `:` type($acc) `)` prop-dict attr-dict `->` type($result)
  }];

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() { return getAccMutable(); }
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def IREEHexagon_TensorHmxStagePackOp :
    IREEHexagon_Op<"hmx.tensor_stage_pack", [Pure]> {
  let summary = "Stage and pack an input into one private padded VTCM grid";
  let description = [{
    The result has the values and layout of tensor_pack. Bufferization
    allocates one aligned grid, copies the static logical matrix into its
    compact prefix, and changes the layout there. The source remains readable.
    Like stage_to_vtcm this operation forms a fusion boundary: the entire
    input tile is staged once before the packed grid is sliced by consumers.
  }];
  let arguments = (ins AnyRankedTensor:$source, I64Attr:$dim);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$source prop-dict attr-dict `:` type($source) `->` type($result)";
  let extraClassDeclaration = [{ MemRefType getStorageType(); }];
  let hasVerifier = 1;
}

def IREEHexagon_TensorHmxPackOp :
    IREEHexagon_Op<"hmx.tensor_pack",
                   [AllTypesMatch<["dest", "result"]>,
                    DestinationStyleOpInterface,
                    DeclareOpInterfaceMethods<TilingInterface,
                       ["getIterationDomain",
                        "getLoopIteratorTypes",
                        "getResultTilePosition",
                        "getTiledImplementation",
                        "getIterationDomainTileFromResultTile",
                        "generateResultTileValue"]>,
                    Pure]> {
  let summary = "Packs an f16 matrix into an HMX tile grid";
  let description = [{
    Packs the logical matrix of `source` into the row-major grid `dest` (see the section comment). `source` is [B?, rows, cols]
    when `dim` is 0 and [B?, cols, rows] (transposed) when `dim` is 1: `dim`
    names the matrix dimension of the source that holds the interleaved rows.
    Grid tiles beyond the matrix, and the parts of boundary tiles beyond it,
    are zero, so the grid may be larger than ceil(extent / 32) tiles. The
    destination is not read, so a slice of an empty VTCM value as destination
    canonicalizes to an empty VTCM value of the slice's type.

    The iteration domain is the outer grid, in tiles: [B?, grid dim 0,
    grid dim 1], all parallel. A tile of it reads the matching rows and
    columns of the source, clipped to the source. Tile sizes must divide the two
    tile-grid dims: a non-dividing size would give the edge block a dynamic tile
    grid, which the verifier rejects, so tiling fails instead.
  }];

  let arguments = (ins
    AnyRankedTensor:$source,
    AnyRankedTensor:$dest,
    I64Attr:$dim
  );

  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    `ins` `(` $source `:` type($source) `)` `outs` `(` $dest `:` type($dest) `)`
    prop-dict attr-dict `->` type($result)
  }];

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() { return getDestMutable(); }
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def IREEHexagon_TensorHmxUnpackOp :
    IREEHexagon_Op<"hmx.tensor_unpack",
                   [AllTypesMatch<["dest", "result"]>,
                    DestinationStyleOpInterface,
                    DeclareOpInterfaceMethods<TilingInterface,
                       ["getIterationDomain",
                        "getLoopIteratorTypes",
                        "isOpFusableWithProducerSlices",
                        "getResultTilePosition",
                        "getTiledImplementation",
                        "getTiledImplementationFromOperandTiles",
                        "getIterationDomainTileFromOperandTiles",
                        "generateResultTileValue"]>,
                    Pure]> {
  let summary = "Writes an HMX read-out grid into a row-major destination";
  let description = [{
    `source` is an f16 read-out grid [B?, M_tiles, N_tiles, 16, 32, 2]
    (`row_major`, rows = M), as `hmx.tensor_matmul` produces; `dest` is the
    row-major [B?, M, N] matrix it writes, of which only the elements inside
    the matrix are written, so the grid may be larger than the matrix.
    `mode` decides how:
    - `accumulate`: dest + read-out, the read-out widened to an f32
      destination or added in f16 to an f16 one. The destination is read:
      this is how a matmul's initial value (zero, a bias) enters the result.
    - `overwrite`: store the read-out directly into f16 or widen it into
      f32. On a +0.0-filled destination this preserves the value except
      for the sign of a negative zero read-out.

    The optional permutation lists logical axes in destination order. The
    contiguous column axis must remain last. For example [1, 0, 2] writes
    each logical [batch, row, column] at [row, batch, column].

    The HMX conversion selects overwrite for a matmul whose init is a +0.0
    fill used only by that matmul. It can write f16 when every use of an f32
    result only rounds it to f16, or when the result is already f16. Both
    conditions are local to the matmul, so they hold for one chunk of a split
    K as well: overwriting a +0.0 init equals accumulating into it for any K,
    and a chunk's result feeds the next chunk or a combining add, never only
    a rounding.

    A rank-3 source ([16, 32, 2]) is one tile. The iteration domain is the
    outer grid, in tiles: [B?, M_tiles, N_tiles], all parallel. Tile sizes must
    divide the two tile-grid dims: a non-dividing size would give the edge block
    a dynamic tile grid, which the verifier rejects, so tiling fails instead.
  }];

  let arguments = (ins
    AnyRankedTensor:$source,
    AnyRankedTensor:$dest,
    IREEHexagon_HmxReadoutModeProp:$mode,
    OptionalAttr<DenseI64ArrayAttr>:$permutation
  );

  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    `ins` `(` $source `:` type($source) `)` `outs` `(` $dest `:` type($dest) `)`
    prop-dict attr-dict `->` type($result)
  }];

  let extraClassDeclaration = [{
    unsigned getDestDim(unsigned logicalDim);
    ::mlir::RankedTensorType getLogicalDestType();
    ::mlir::MutableOperandRange getDpsInitsMutable() { return getDestMutable(); }
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// HMX tensor-unit primitives (post-bufferization).
//===----------------------------------------------------------------------===//

def IREEHexagon_HmxAccZeroOp :
    IREEHexagon_Op<"hmx.acc.zero", [MemoryEffects<[MemWrite]>]> {
  let summary = "Clear the HMX accumulator, producing a zeroed accumulator value";
  let description = [{
    Models `Q6_mxclracc_hf`: clears the HMX accumulator register state and
    yields a fresh accumulator SSA value. The memory-write effect pins ordering
    against the other HMX ops (all touch the single global accumulator).
  }];

  let results = (outs IREEHexagon_HmxAccType:$acc);

  let assemblyFormat = "attr-dict `:` qualified(type($acc))";
}

def IREEHexagon_HmxAccSetupReadOp :
    IREEHexagon_Op<"hmx.acc.setup_read", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Program HMX accumulator read conversion state";
  let description = [{
    Programs the bias/scale state consumed by `hmx.acc.read`. For the FP16
    read-out path this is a pass-through bias block in VTCM: scale=1.0 and all
    other terms zero. The setup is separate from `hmx.acc.read` because the
    hardware state persists and should be initialized once before the tile loop,
    not reloaded for every accumulator read.
  }];

  let arguments = (ins AnyMemRef:$config);

  let results = (outs);

  let assemblyFormat = "$config attr-dict `:` type($config)";

  let hasVerifier = 1;
}

def IREEHexagon_HmxMmaOp :
    IREEHexagon_Op<"hmx.mma",
                   [AllTypesMatch<["accIn", "accOut"]>,
                    MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "One 32x32x32 HMX multiply-accumulate into the accumulator";
  let description = [{
    Models one activation/weight multiply pair
    (`Q6_activation_hf_mxmem_RR` + `Q6_weight_hf_mxmem_RR`): reads one HMX-layout
    activation tile (`lhs`) and weight tile (`rhs`) from VTCM and accumulates
    their product into `accIn`, yielding the updated accumulator `accOut`.
  }];

  let arguments = (ins
    AnyMemRef:$lhs,
    AnyMemRef:$rhs,
    IREEHexagon_HmxAccType:$accIn
  );

  let results = (outs IREEHexagon_HmxAccType:$accOut);

  let assemblyFormat = [{
    $lhs `,` $rhs `,` $accIn attr-dict `:`
    type($lhs) `,` type($rhs) `,` qualified(type($accIn)) `->`
    qualified(type($accOut))
  }];

  let hasVerifier = 1;
}

def IREEHexagon_HmxAccReadOp :
    IREEHexagon_Op<"hmx.acc.read", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Read the HMX accumulator out to a VTCM buffer";
  let description = [{
    Models `Q6_mxmem_AR_after_hf`: converts/reads the accumulator register state
    and writes it into the destination VTCM buffer `dest`. Destination-passing
    style (no SSA result); consumers read `dest`.
  }];

  let arguments = (ins
    IREEHexagon_HmxAccType:$acc,
    AnyMemRef:$dest
  );

  let results = (outs);

  let assemblyFormat = "$acc `,` $dest attr-dict `:` qualified(type($acc)) `,` type($dest)";

  let hasVerifier = 1;
}

#endif // IREE_HEXAGON_CODEGEN_IR_HEXAGONOPS
