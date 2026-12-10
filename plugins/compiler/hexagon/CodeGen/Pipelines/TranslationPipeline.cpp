// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// This file owns top-level orchestration of Hexagon's lowering pipeline.

#include "hexagon/CodeGen/Pipelines/TranslationPipeline.h"

#include "hexagon/CodeGen/Passes.h"
#include "hexagon/CodeGen/Pipelines/LoweringPipelines.h"
#include "iree/compiler/Codegen/Common/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "iree-hexagon-pass-pipelines"

namespace mlir::iree_compiler::hexagon::codegen {

static llvm::cl::opt<int64_t> clHexagonVTCMTileBudgetBytes(
    "iree-hexagon-vtcm-tile-budget-bytes",
    llvm::cl::desc(
        "VTCM bytes the planner uses for dispatches other than HMX matmuls "
        "(see --iree-hexagon-hmx-vtcm-tile-budget-bytes), halved when double "
        "buffering. Not the VTCM size: smaller budgets allow for more "
        "asynchronous dispatches"),
    llvm::cl::init(2 * 1024 * 1024));

static llvm::cl::opt<HmxTileStorage> clHmxTileStorage(
    "iree-hexagon-hmx-tile-storage",
    llvm::cl::desc(
        "Select storage sharing for eligible HMX pack and unpack operations"),
    llvm::cl::values(clEnumValN(HmxTileStorage::Off, "off",
                                "Retain disjoint staging buffers"),
                     clEnumValN(HmxTileStorage::Fast, "fast",
                                "Share storage for single tiles and full "
                                "panels with specialized kernels"),
                     clEnumValN(HmxTileStorage::Capacity, "capacity",
                                "Share every supported grid, including slower "
                                "layout permutations")),
    llvm::cl::init(HmxTileStorage::Off));

static llvm::cl::opt<int64_t> clHexagonHmxVTCMTileBudgetBytes(
    "iree-hexagon-hmx-vtcm-tile-budget-bytes",
    llvm::cl::desc(
        "VTCM bytes the HMX matmul tile search plans for: every buffer of the "
        "dispatch's root that it counts, i.e. the staged operands (with their "
        "second buffers when double-buffered), the packed HMX grids, the "
        "read-out tile and the HMX config. Not halved for double buffering. "
        "A tile may overrun it, up to twice the budget but never past "
        "--iree-hexagon-vtcm-capacity-bytes, only when no HMX-aligned tile "
        "fits. The other dispatches keep "
        "--iree-hexagon-vtcm-tile-budget-bytes."),
    llvm::cl::init(4 * 1024 * 1024));

// 8 MiB is what the DSP runtime's VTCM pool reports on the v79 test device
// (`compute_resource_query_VTCM`, logged by the hexagon-mlir runtime as
// "VTCM: device=8388608 bytes, available=8388608 bytes"). The pool size is
// queried at runtime; the compiler has no other source for it.
static llvm::cl::opt<int64_t> clHexagonVTCMCapacityBytes(
    "iree-hexagon-vtcm-capacity-bytes",
    llvm::cl::desc("VTCM bytes of the target device (default: 8 MiB, the v79 "
                   "VTCM pool). A dispatch that declares more VTCM is a "
                   "compile error, since the DSP runtime would abort it."),
    llvm::cl::init(8 * 1024 * 1024));

static llvm::cl::opt<bool> clHexagonEnableDoubleBuffering(
    "iree-hexagon-enable-double-buffering",
    llvm::cl::desc(
        "Double-buffer the DDR <-> VTCM transfers of the VTCM tile loops, so "
        "that they overlap with the compute of the neighbouring tiles. The "
        "VTCM tile budget is halved to leave room for the second buffers."),
    llvm::cl::init(true));

static llvm::cl::opt<bool> clHexagonDoubleBufferOuterTileLoops(
    "iree-hexagon-double-buffer-outer-tile-loops",
    llvm::cl::desc("With --iree-hexagon-enable-double-buffering, also "
                   "double-buffer VTCM tile loops that contain another tile "
                   "loop (e.g. the M loop of an HMX matmul tiled in M and "
                   "N)."),
    llvm::cl::init(true));

static llvm::cl::opt<bool> clHexagonDeferHmxUnpack(
    "iree-hexagon-defer-hmx-unpack",
    llvm::cl::desc("Experimentally unpack an unbatched HMX output grid after "
                   "the HMX tile loop when the packed grid fits in VTCM"),
    llvm::cl::init(false));

bool isHexagonDeferredHmxUnpackEnabled() { return clHexagonDeferHmxUnpack; }

int64_t getHexagonVTCMTileBudgetBytes() { return clHexagonVTCMTileBudgetBytes; }

HmxTileStorage getHmxTileStorage() { return clHmxTileStorage; }

int64_t getHexagonHmxVTCMTileBudgetBytes() {
  return clHexagonHmxVTCMTileBudgetBytes;
}

int64_t getHexagonVTCMCapacityBytes() { return clHexagonVTCMCapacityBytes; }

bool isHexagonDoubleBufferingEnabled() {
  return clHexagonEnableDoubleBuffering;
}

bool isHexagonDoubleBufferingOfOuterTileLoopsEnabled() {
  return clHexagonDoubleBufferOuterTileLoops;
}

void buildHexagonTranslationPassPipeline(
    OpPassManager &variantPassManager,
    const HexagonPipelineOptions &pipelineOptions) {
  addHexagonExecutableLoweringPasses(variantPassManager, pipelineOptions);

  addHexagonVariantFinalizationPasses(variantPassManager);

  addHexagonPreLLVMConversionPasses(variantPassManager.nest<ModuleOp>());
  // Every allocation and HMX op is final here and still visible as such.
  variantPassManager.addPass(createHexagonAnnotateDispatchResourcesPass(
      HexagonAnnotateDispatchResourcesPassOptions{clHexagonVTCMCapacityBytes}));
  variantPassManager.addPass(createHexagonDMACacheBypassPass());
  addHexagonConvertToLLVMPasses(variantPassManager.nest<ModuleOp>());

  // Fold each iree_codegen.dispatch_config op back into its HAL export's
  // workgroup-count region and erase it, mirroring IREE's existing backends.
  // Without it the dispatch_config op survives to LLVM translation.
  buildCodegenTranslationPostProcessingPassPipeline(variantPassManager);

  LLVM_DEBUG({
    llvm::dbgs() << "Hexagon codegen pass pipeline:\n";
    variantPassManager.printAsTextualPipeline(llvm::dbgs());
    llvm::dbgs() << "\n";
  });
}

} // namespace mlir::iree_compiler::hexagon::codegen
