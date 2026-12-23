// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Argument values of the HMX pack and unpack kernels (api.h). Header-only and
// not restricted to the DSP: the compiler checks every kernel call against the
// same values (hexagon/CodeGen/IR/HmxContracts.h).

#ifndef IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_ABI_H_
#define IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_ABI_H_

// Logical edge of an HMX tile, and the elements and bytes of one packed f16
// tile. Packed grids, batch strides of packed grids and read-out tiles are
// whole tiles, so every packed tile starts IREE_HEXAGON_HMX_TILE_BYTES-aligned
// when its grid does.
#define IREE_HEXAGON_HMX_TILE 32u
#define IREE_HEXAGON_HMX_TILE_ELEMENTS 1024u
#define IREE_HEXAGON_HMX_TILE_BYTES 2048u

// Tiles of the int8 path, i8 x i8 -> i32. One multiply is
// [64 x 32] * [32 x 32] -> [64 x 32]: twice the M of the f16 path.
//
// Activation (A) and weight (B) tiles hold groups of four rows, interleaved:
//   activation: tile[p, c, s] = matrix[4 * p + s, c], 16 groups, 64 rows
//   weight:     tile[p, c, s] = matrix[4 * p + s, c], 8 groups, 32 rows
// Activations are stored with the sign bit flipped (x + 128), as HMX reads them
// unsigned. The read-out subtracts the 128 again, see
// IREE_HEXAGON_HMX_PACK_S8_WEIGHT.
#define IREE_HEXAGON_HMX_S8_ACTIVATION_ROWS 64u
#define IREE_HEXAGON_HMX_S8_ACTIVATION_TILE_BYTES 2048u
#define IREE_HEXAGON_HMX_S8_WEIGHT_ROWS 32u
#define IREE_HEXAGON_HMX_S8_WEIGHT_TILE_BYTES 1024u
// The i32 read-out of one 64 x 32 output tile. Its layout is private to the
// read and unpack kernels.
#define IREE_HEXAGON_HMX_S32_READOUT_TILE_BYTES 8192u
#define IREE_HEXAGON_HMX_S32_READOUT_TILE_ELEMENTS 2048u

// The in-place grid kernels can list the moves of their vectors on the stack, 4
// bytes for each of the 16 vectors of a tile. Bound this scratch independently
// of VTCM capacity.
#define IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES 64u

// `flags` of iree_hexagon_hmx_pack_f16. Any other bit is invalid.
//
// The source is stored [cols][rows] instead of [rows][cols]; the packed tiles
// are those of the logical [rows][cols] matrix either way.
#define IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED 0x1u
#define IREE_HEXAGON_HMX_PACK_VALID_FLAGS                                      \
  IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED

// `flags` of iree_hexagon_hmx_pack_s8: the transposed flag above, and this one.
//
// Pack weight tiles instead of activation tiles. The grid then has one more row
// of tiles than the matrix needs, its last one. For each tile column, that tile
// holds what iree_hexagon_hmx_acc_read_s32 needs to read the product exactly,
// including the correction for the flipped sign of the activations. It covers
// all rows of the matrix, so a read-out must accumulate all of them.
#define IREE_HEXAGON_HMX_PACK_S8_WEIGHT 0x2u
#define IREE_HEXAGON_HMX_PACK_S8_VALID_FLAGS                                   \
  (IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED | IREE_HEXAGON_HMX_PACK_S8_WEIGHT)

// `mode` of the iree_hexagon_hmx_unpack_*_batch kernels.
//
// Accumulate: destination += read-out (the matmul's init is kept).
#define IREE_HEXAGON_HMX_UNPACK_ACCUMULATE 0u
// Overwrite: destination = read-out; the destination is not read. With an f16
// destination this is also the "narrow" read-out of an f32 matmul whose only
// use rounds it to f16: the f16 read-out is stored without conversion.
#define IREE_HEXAGON_HMX_UNPACK_OVERWRITE 1u

#endif // IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_ABI_H_
