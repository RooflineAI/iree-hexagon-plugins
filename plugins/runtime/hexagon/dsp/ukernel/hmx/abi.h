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

// `flags` of iree_hexagon_hmx_pack_f16_batch. Any other bit is invalid.
//
// The source is stored [cols][rows] instead of [rows][cols]; the packed tiles
// are those of the logical [rows][cols] matrix either way.
#define IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED 0x1u
// Tile (row_tile, col_tile) of a batch is stored at
// col_tile * row_tiles + row_tile instead of row_tile * col_tiles + col_tile.
// For a weight B ([K][N], rows = K) this is the N-major grid: each column of
// tiles, all of K, is contiguous.
#define IREE_HEXAGON_HMX_PACK_GRID_COLUMN_MAJOR 0x2u
#define IREE_HEXAGON_HMX_PACK_VALID_FLAGS                                      \
  (IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED |                                   \
   IREE_HEXAGON_HMX_PACK_GRID_COLUMN_MAJOR)

// `mode` of the iree_hexagon_hmx_unpack_*_batch kernels.
//
// Accumulate: destination += read-out (the matmul's init is kept).
#define IREE_HEXAGON_HMX_UNPACK_ACCUMULATE 0u
// Overwrite: destination = read-out; the destination is not read. With an f16
// destination this is also the "narrow" read-out of an f32 matmul whose only
// use rounds it to f16: the f16 read-out is stored without conversion.
#define IREE_HEXAGON_HMX_UNPACK_OVERWRITE 1u

#endif // IREE_HEXAGON_RUNTIME_DSP_UKERNEL_HMX_ABI_H_
