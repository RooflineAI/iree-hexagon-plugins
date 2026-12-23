// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/IR/HmxKernelContracts.h"

#include "hexagon/dsp/ukernel/hmx/abi.h"

#include <limits>

namespace mlir::iree_compiler::IREE::Hexagon {
namespace {

constexpr int64_t kTile = IREE_HEXAGON_HMX_TILE;

// The packed tiles of a kernel call.
struct Tile {
  // Rows of the matrix in one tile. Every tile has 32 columns.
  int64_t rows;
  int64_t elements;
  // Rows of tiles at the end of the grid that hold no part of the matrix.
  int64_t extraRowTiles;
};

constexpr Tile kF16Tile = {IREE_HEXAGON_HMX_TILE,
                           IREE_HEXAGON_HMX_TILE_ELEMENTS, 0};
// An i8 element is one byte.
constexpr Tile kS8ActivationTile = {IREE_HEXAGON_HMX_S8_ACTIVATION_ROWS,
                                    IREE_HEXAGON_HMX_S8_ACTIVATION_TILE_BYTES,
                                    0};
constexpr Tile kS8WeightTile = {IREE_HEXAGON_HMX_S8_WEIGHT_ROWS,
                                IREE_HEXAGON_HMX_S8_WEIGHT_TILE_BYTES, 1};
constexpr Tile kS32ReadoutTile = {IREE_HEXAGON_HMX_S8_ACTIVATION_ROWS,
                                  IREE_HEXAGON_HMX_S32_READOUT_TILE_ELEMENTS,
                                  0};

// The tiles a pack writes. Its flags must be valid.
Tile getPackedTile(const HmxPackKernelCall &call) {
  if (call.type == HmxKernelType::F16)
    return kF16Tile;
  return (call.flags & IREE_HEXAGON_HMX_PACK_S8_WEIGHT) ? kS8WeightTile
                                                        : kS8ActivationTile;
}

std::string unknown(const char *name) {
  return std::string(name) + " must be known at compile time";
}

// The kernels take every argument as uint32_t.
std::optional<std::string> checkUint32(const char *name, int64_t value) {
  if (value == kUnknownHmxKernelArgument) {
    return unknown(name);
  }
  if (value < 0 || value > std::numeric_limits<uint32_t>::max()) {
    return std::string(name) + " (" + std::to_string(value) +
           ") does not fit the kernel's uint32_t argument";
  }
  return std::nullopt;
}

// At least one batch and one tile per axis, and a grid that covers the
// logical extents.
std::optional<std::string> checkGrid(int64_t batchCount, int64_t actualRows,
                                     int64_t actualCols, int64_t rowTiles,
                                     int64_t colTiles, const Tile &tile) {
  if (batchCount < 1) {
    return "batch count must be at least 1";
  }
  rowTiles -= tile.extraRowTiles;
  if (rowTiles < 1 || colTiles < 1) {
    return "tile grid must have at least one tile on each axis";
  }
  if (actualRows > rowTiles * tile.rows) {
    return "row tiles (" + std::to_string(rowTiles) +
           ") do not cover ceil(rows/" + std::to_string(tile.rows) +
           ") for rows = " + std::to_string(actualRows);
  }
  if (actualCols > colTiles * kTile) {
    return "column tiles (" + std::to_string(colTiles) +
           ") do not cover ceil(columns/32) for columns = " +
           std::to_string(actualCols);
  }
  return std::nullopt;
}

// With several batches, packed grids must be whole tiles apart, which keeps
// every grid as aligned as the first, and must not overlap.
std::optional<std::string>
checkPackedBatchStride(const char *name, int64_t batchCount, int64_t stride,
                       int64_t rowTiles, int64_t colTiles, const Tile &tile) {
  if (batchCount == 1) {
    return std::nullopt;
  }
  if (stride % tile.elements != 0) {
    return std::string(name) + " (" + std::to_string(stride) +
           ") must be a multiple of one tile (" +
           std::to_string(tile.elements) + " elements)";
  }
  if (stride < rowTiles * colTiles * tile.elements) {
    return std::string(name) + " (" + std::to_string(stride) +
           ") is smaller than one grid; packed batches would overlap";
  }
  return std::nullopt;
}

} // namespace

std::optional<std::string>
checkHmxPackKernelCall(const HmxPackKernelCall &call) {
  for (auto [name, value] :
       {std::pair{"batch count", call.batchCount},
        std::pair{"destination batch stride", call.destBatchStride},
        std::pair{"source batch stride", call.sourceBatchStride},
        std::pair{"source stride", call.sourceStride},
        std::pair{"source element stride", call.sourceElementStride},
        std::pair{"rows", call.actualRows},
        std::pair{"columns", call.actualCols},
        std::pair{"row tiles", call.rowTiles},
        std::pair{"column tiles", call.colTiles},
        std::pair{"pack flags", call.flags}}) {
    if (call.batchCount == 1 &&
        std::string(name).find("batch stride") != std::string::npos) {
      continue; // Not read with one batch.
    }
    if (std::optional<std::string> error = checkUint32(name, value)) {
      return error;
    }
  }
  int64_t validFlags = call.type == HmxKernelType::F16
                           ? IREE_HEXAGON_HMX_PACK_VALID_FLAGS
                           : IREE_HEXAGON_HMX_PACK_S8_VALID_FLAGS;
  if ((call.flags & ~validFlags) != 0) {
    return "pack flags (" + std::to_string(call.flags) +
           ") have bits the kernel does not know";
  }
  if (call.sourceElementStride != 1) {
    return "source rows must be contiguous (element stride " +
           std::to_string(call.sourceElementStride) + ")";
  }
  Tile tile = getPackedTile(call);
  if (std::optional<std::string> error =
          checkGrid(call.batchCount, call.actualRows, call.actualCols,
                    call.rowTiles, call.colTiles, tile)) {
    return error;
  }
  return checkPackedBatchStride("destination batch stride", call.batchCount,
                                call.destBatchStride, call.rowTiles,
                                call.colTiles, tile);
}

std::optional<std::string>
checkHmxUnpackKernelCall(const HmxUnpackKernelCall &call) {
  for (auto [name, value] :
       {std::pair{"batch count", call.batchCount},
        std::pair{"destination batch stride", call.destBatchStride},
        std::pair{"source batch stride", call.sourceBatchStride},
        std::pair{"destination stride", call.destStride},
        std::pair{"destination element stride", call.destElementStride},
        std::pair{"rows", call.actualRows},
        std::pair{"columns", call.actualCols},
        std::pair{"row tiles", call.rowTiles},
        std::pair{"column tiles", call.colTiles},
        std::pair{"unpack mode", call.mode}}) {
    if (call.batchCount == 1 &&
        std::string(name).find("batch stride") != std::string::npos) {
      continue; // Not read with one batch.
    }
    if (std::optional<std::string> error = checkUint32(name, value)) {
      return error;
    }
  }
  if (call.mode != IREE_HEXAGON_HMX_UNPACK_ACCUMULATE &&
      call.mode != IREE_HEXAGON_HMX_UNPACK_OVERWRITE) {
    return "unpack mode (" + std::to_string(call.mode) +
           ") is neither ACCUMULATE nor OVERWRITE";
  }
  if (call.destElementStride != 1) {
    return "destination rows must be contiguous (element stride " +
           std::to_string(call.destElementStride) + ")";
  }
  Tile tile = call.type == HmxKernelType::F16 ? kF16Tile : kS32ReadoutTile;
  if (std::optional<std::string> error =
          checkGrid(call.batchCount, call.actualRows, call.actualCols,
                    call.rowTiles, call.colTiles, tile)) {
    return error;
  }
  if (call.actualRows > 1 && call.destStride < call.actualCols) {
    return "destination stride (" + std::to_string(call.destStride) +
           ") is smaller than the columns (" + std::to_string(call.actualCols) +
           "); destination rows would overlap";
  }
  if (call.batchCount > 1 && call.actualRows > 0 && call.actualCols > 0) {
    int64_t span = (call.actualRows - 1) * call.destStride + call.actualCols;
    if (call.destBatchStride < span) {
      return "destination batch stride (" +
             std::to_string(call.destBatchStride) +
             ") is smaller than one destination matrix (" +
             std::to_string(span) + " elements); batches would overlap";
    }
  }
  return checkPackedBatchStride("source batch stride", call.batchCount,
                                call.sourceBatchStride, call.rowTiles,
                                call.colTiles, tile);
}

} // namespace mlir::iree_compiler::IREE::Hexagon
