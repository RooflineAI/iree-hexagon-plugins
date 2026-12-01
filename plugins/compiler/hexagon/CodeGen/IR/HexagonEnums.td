// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_IR_HEXAGONENUMS
#define IREE_HEXAGON_CODEGEN_IR_HEXAGONENUMS

include "hexagon/CodeGen/IR/HexagonDialect.td"
include "mlir/IR/EnumAttr.td"

class IREEHexagon_I32EnumAttr<string name, string summary,
                              list<I32EnumAttrCase> cases>
    : I32EnumAttr<name, summary, cases> {
  let cppNamespace = "::mlir::iree_compiler::IREE::Hexagon";
  // The enum is wrapped in a dialect attribute (see HexagonAttrs.td), so no
  // specialized IntegerAttr-based attribute is generated here.
  let genSpecializedAttr = 0;
}

//===----------------------------------------------------------------------===//
// Lowering pipelines.
//===----------------------------------------------------------------------===//

def IREEHexagon_LP_Default : I32EnumAttrCase<"Default", 0>;
def IREEHexagon_LP_BufferOpsTileAndVectorize :
    I32EnumAttrCase<"BufferOpsTileAndVectorize", 1>;
def IREEHexagon_LP_MultiTilingExpert :
    I32EnumAttrCase<"MultiTilingExpert", 2>;
def IREEHexagon_LP_ConvTileAndDecomposeExpert :
    I32EnumAttrCase<"ConvTileAndDecomposeExpert", 3>;
def IREEHexagon_LP_HmxMatmulExpert :
    I32EnumAttrCase<"HmxMatmulExpert", 4>;
def IREEHexagon_LP_LinalgExtTileAndVectorize :
    I32EnumAttrCase<"LinalgExtTileAndVectorize", 6>;

def IREEHexagon_LoweringPipeline :
    IREEHexagon_I32EnumAttr<"LoweringPipeline",
                            "Hexagon lowering pipeline identifier", [
      IREEHexagon_LP_Default, IREEHexagon_LP_BufferOpsTileAndVectorize,
      IREEHexagon_LP_MultiTilingExpert,
      IREEHexagon_LP_ConvTileAndDecomposeExpert,
      IREEHexagon_LP_HmxMatmulExpert,
      IREEHexagon_LP_LinalgExtTileAndVectorize
    ]>;

//===----------------------------------------------------------------------===//
// Profiler zone types.
//===----------------------------------------------------------------------===//

// The cases mirror HEXAGON_PROFILER_ZONES in
// plugins/runtime/hexagon/arm_dsp/profiler.h, in declaration order. The values
// are passed to the DSP runtime unchanged and index the zone name table there,
// so the two lists must be kept in sync.
def IREEHexagon_ProfilerZoneDspExecution :
    I32EnumAttrCase<"DspExecution", 0, "dsp_execution">;
def IREEHexagon_ProfilerZoneSchedule :
    I32EnumAttrCase<"Schedule", 1, "schedule">;
def IREEHexagon_ProfilerZoneKernel :
    I32EnumAttrCase<"Kernel", 2, "kernel">;
def IREEHexagon_ProfilerZoneBarrier :
    I32EnumAttrCase<"Barrier", 3, "barrier">;
def IREEHexagon_ProfilerZoneCopy :
    I32EnumAttrCase<"Copy", 4, "copy">;
def IREEHexagon_ProfilerZoneFill :
    I32EnumAttrCase<"Fill", 5, "fill">;
def IREEHexagon_ProfilerZoneMemoryManagement :
    I32EnumAttrCase<"MemoryManagement", 6, "memory_management">;
def IREEHexagon_ProfilerZoneMarker :
    I32EnumAttrCase<"Marker", 7, "marker">;
def IREEHexagon_ProfilerZoneUnknown :
    I32EnumAttrCase<"Unknown", 8, "unknown">;

def IREEHexagon_ProfilerZone :
    IREEHexagon_I32EnumAttr<"ProfilerZone",
                            "Type of a Hexagon DSP profiler zone", [
      IREEHexagon_ProfilerZoneDspExecution,
      IREEHexagon_ProfilerZoneSchedule,
      IREEHexagon_ProfilerZoneKernel,
      IREEHexagon_ProfilerZoneBarrier,
      IREEHexagon_ProfilerZoneCopy,
      IREEHexagon_ProfilerZoneFill,
      IREEHexagon_ProfilerZoneMemoryManagement,
      IREEHexagon_ProfilerZoneMarker,
      IREEHexagon_ProfilerZoneUnknown
    ]>;

//===----------------------------------------------------------------------===//
// HMX operand layouts and read-out modes.
//===----------------------------------------------------------------------===//

// Order of the tiles of a packed HMX grid. A grid packs a logical matrix
// [rows][cols] whose rows are the interleaved axis (K for B, M for A) into
// tiles [16, 32, 2]: tile (r, c) holds
//   tile[p, q, s] = matrix[32 * r + 2 * p + s, 32 * c + q].
def IREEHexagon_HmxGridOrderRowMajor :
    I32EnumAttrCase<"RowMajor", 0, "row_major">;
def IREEHexagon_HmxGridOrderColumnMajor :
    I32EnumAttrCase<"ColumnMajor", 1, "column_major">;

def IREEHexagon_HmxGridOrder :
    IREEHexagon_I32EnumAttr<"HmxGridOrder",
                            "Order of the tiles of a packed HMX grid", [
      IREEHexagon_HmxGridOrderRowMajor, IREEHexagon_HmxGridOrderColumnMajor
    ]> {
  let description = [{
    `row_major`: the grid is [row_tiles, col_tiles, 16, 32, 2].
    `column_major`: the grid is [col_tiles, row_tiles, 16, 32, 2]; for a
    weight B ([K][N], rows = K) this is the N-major grid, in which each column
    of tiles, all of K, is contiguous.
  }];
}

// How an HMX unpack writes its destination.
def IREEHexagon_HmxReadoutAccumulate :
    I32EnumAttrCase<"Accumulate", 0, "accumulate">;
def IREEHexagon_HmxReadoutOverwrite :
    I32EnumAttrCase<"Overwrite", 1, "overwrite">;
def IREEHexagon_HmxReadoutNarrow :
    I32EnumAttrCase<"Narrow", 2, "narrow">;

def IREEHexagon_HmxReadoutMode :
    IREEHexagon_I32EnumAttr<"HmxReadoutMode",
                            "How an HMX unpack writes its destination", [
      IREEHexagon_HmxReadoutAccumulate, IREEHexagon_HmxReadoutOverwrite,
      IREEHexagon_HmxReadoutNarrow
    ]> {
  let description = [{
    `accumulate`: destination += read-out, the read-out widened to an f32
    destination or added in f16 to an f16 one. The destination is read.
    `overwrite`: f32 destination = widened read-out. Not read.
    `narrow`: f16 destination = read-out, stored without conversion. Not read.
  }];
}

#endif // IREE_HEXAGON_CODEGEN_IR_HEXAGONENUMS
