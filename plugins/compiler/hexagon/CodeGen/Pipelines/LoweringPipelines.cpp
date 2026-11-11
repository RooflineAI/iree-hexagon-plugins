// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// This file owns the expert pipelines used by the Hexagon backend.
// Its structure (as well as that of many of the pipelines) is based on
// LLVMCPU with some adaptations to the Hexagon architecture.

// Since this file closely mimics a fraction of passes.cpp
// from LLVMCPU, it is therefore relevant, at least for now, to open a diff
// of these two files to see the hexagon-specific differences.

#include "hexagon/CodeGen/Pipelines/LoweringPipelines.h"

#include "hexagon/CodeGen/Conversion/HexagonConvertToLLVM.h"
#include "hexagon/CodeGen/Pipelines/Bufferization.h"
#include "hexagon/CodeGen/Pipelines/TranslationPipeline.h"

#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "hexagon/Conversion/LinalgToLLVM/LinalgToLLVM.h"
#include "hexagon/Transforms/Transforms.h"
#include "iree/compiler/Codegen/Common/PassUtils.h"
#include "iree/compiler/Codegen/Common/Passes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.h"
#include "iree/compiler/Dialect/LinalgExt/Transforms/Passes.h"
#include "iree/compiler/Dialect/Util/Transforms/Passes.h"
#include "iree/compiler/Transforms/Passes.h"
#include "iree/compiler/Utils/PassUtils.h"
#include "mlir/Conversion/AsyncToLLVM/AsyncToLLVM.h"
#include "mlir/Conversion/ComplexToStandard/ComplexToStandard.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Async/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/CommandLine.h"

#include <algorithm>
#include <limits>

#define DEBUG_TYPE "iree-hexagon-pass-pipelines"

namespace mlir::iree_compiler::hexagon::codegen {
namespace IREE = mlir::iree_compiler::IREE;

static llvm::cl::opt<bool> clHexagonPatchFuncOps(
    "iree-hexagon-debug-patch-func-ops",
    llvm::cl::desc(
        "Perform the patches on func ops for debugging purpose. It should be "
        "used with `--iree-codegen-debug-patched-func-ops-file-name`."),
    llvm::cl::init(false), llvm::cl::Hidden);

static llvm::cl::opt<bool> clHexagonFailOnOutOfBoundsStackAllocation(
    "iree-hexagon-fail-on-out-of-bounds-stack-allocation",
    llvm::cl::desc("Fail if the upper bound of dynamic stack allocation cannot "
                   "be solved"),
    llvm::cl::init(true));

static llvm::cl::opt<bool> clHexagonFailOnLargeVector(
    "iree-hexagon-fail-on-large-vector",
    llvm::cl::desc("Fail if there are operations with large vectors"),
    llvm::cl::init(true));

static llvm::cl::opt<int64_t> clHexagonMaxAllowedNumberOfNativeVectors(
    "iree-hexagon-max-allowed-number-of-native-vectors",
    llvm::cl::desc("Budget, in native vectors, used by "
                   "--iree-hexagon-fail-on-large-vector"),
    llvm::cl::init(512));

static llvm::cl::opt<bool> clHexagonCheckLinalgVectorization(
    "iree-hexagon-check-linalg-vectorization",
    llvm::cl::desc(
        "Runs the pass to check if all the Linalg ops are vectorized"),
    llvm::cl::init(false));

static llvm::cl::opt<bool> clHexagonUseFastMinMaxOps(
    "iree-hexagon-use-fast-min-max-ops",
    llvm::cl::desc(
        "Use `arith.minf/maxf` instead of `arith.minimumf/maximumf` ops"),
    llvm::cl::init(false));

static llvm::cl::opt<bool> clHexagonEnableReassociateFpReductions(
    "iree-hexagon-reassociate-fp-reductions",
    llvm::cl::desc("Enables reassociation for FP reductions"),
    llvm::cl::init(true));

static llvm::cl::opt<bool> clHexagonInstrumentMemoryAccesses{
    "iree-hexagon-instrument-memory-accesses",
    llvm::cl::desc("Instrument memory accesses in dispatches when dispatch "
                   "instrumentation is enabled."),
    llvm::cl::init(false)};

static llvm::cl::opt<std::string> clHexagonExtraPassesBeforeLLVM(
    "iree-hexagon-extra-passes-before-llvm",
    llvm::cl::desc("Textual module pass pipeline run right before dispatch "
                   "resources are annotated for the Hexagon LLVM conversion"),
    llvm::cl::init(""));

static llvm::cl::opt<bool> clHexagonEnableProfilerMarkers(
    "iree-hexagon-enable-profiler-markers",
    llvm::cl::desc("Insert DSP profiler marker zones around selected Hexagon "
                   "kernel operations."),
    llvm::cl::init(false));

static llvm::cl::opt<unsigned> clHexagonVTCMTileNumThreads(
    "iree-hexagon-vtcm-tile-num-threads",
    llvm::cl::desc("Number of chunks the parallel loop of an op inside a VTCM "
                   "tile is split into, each run on an async worker thread "
                   "(scf.forall -> async.execute). 1 disables the threading, "
                   "0 gives every iteration its own chunk. Only applies to "
                   "the pipelines that use VTCM tiling."),
    llvm::cl::init(4)); // the default value Hexagon MLIR chooses

static bool isVTCMTileThreadingEnabled() {
  return clHexagonVTCMTileNumThreads != 1 && isHexagonVTCMTilingEnabled();
}

/// The preferred number of threads for FormVirtualThreads. The pass takes it
/// as an int and splits a loop of range r into steps of r / n (1 if r <= n),
/// so INT_MAX makes every iteration a chunk.
static int64_t getVTCMTileNumThreads() {
  if (clHexagonVTCMTileNumThreads == 0)
    return std::numeric_limits<int>::max();
  return std::min<int64_t>(clHexagonVTCMTileNumThreads,
                           std::numeric_limits<int>::max());
}

void addHexagonExecutableLoweringPasses(
    OpPassManager &variantPassManager,
    const HexagonPipelineOptions &pipelineOpt) {
  (void)pipelineOpt;
  OpPassManager &modulePassManager = variantPassManager.nest<ModuleOp>();
  modulePassManager.addPass(createLowerExecutableUsingTransformDialectPass());
  FunctionLikeNest(modulePassManager)
      .addPass(createHexagonLowerExecutableTargetPass);
  if (clHexagonPatchFuncOps) {
    modulePassManager.addPass(createPatchFuncOpsPass());
  }
}

void addHexagonTileAndDistributePasses(
    OpPassManager &funcPassManager, const HexagonPipelineOptions &pipelineOpt) {
  funcPassManager.addPass(
      createTileAndDistributeToWorkgroupsUsingForallOpPass());
  funcPassManager.addPass(createBufferizeDispatchTensorLoadStorePass());
  funcPassManager.addPass(createCombineResultLayoutTransformationPass());
  funcPassManager.addPass(createConfigTrackingCanonicalizerPass());
  funcPassManager.addPass(createCSEPass());
  funcPassManager.addPass(createFuseTensorPadWithConsumerPass());
  funcPassManager.addPass(createConcretizePadResultShapePass());
  funcPassManager.addPass(createPropagateDispatchSizeBoundsPass());
}

namespace {

//===---------------------------------------------------------------------===//
// Codegen pipelines.
//===---------------------------------------------------------------------===//

static void addLargeVectorCheck(OpPassManager &funcPassManager) {
  if (!clHexagonFailOnLargeVector)
    return;
  funcPassManager.addPass(createHexagonVerifyVectorSizeLegalityPass(
      HexagonVerifyVectorSizeLegalityPassOptions{
          clHexagonMaxAllowedNumberOfNativeVectors}));
}

static void buildHexagonVectorLoweringPipeline(
    OpPassManager &funcPassManager,
    const HexagonVectorLoweringPassOptions &options) {
  funcPassManager.addPass(createDropVectorUnitDimsPass());
  funcPassManager.addPass(createHexagonVirtualVectorLoweringPass(
      HexagonVirtualVectorLoweringPassOptions{options.splitVectorTransfersTo}));

  // Make sure we remove redundant vector ops (e.g., vector transposes) before
  // we lower them and can't be optimized away anymore.
  funcPassManager.addPass(createCanonicalizerPass());

  // We disable scalable lowerings for Hexagon
  VectorTransferLoweringPassOptions transferLoweringOptions{false};
  funcPassManager.addPass(
      createVectorTransferLoweringPass(transferLoweringOptions));
  funcPassManager.addPass(createHexagonVectorTransposeLoweringPass());

  // Potentially removes shape_cast and broadcast on unit dims before shape_cast
  // lowering.
  funcPassManager.addPass(createCanonicalizerPass());

  // 'vector.shape_cast' are very expensive operations that are even generated
  // by some of the lowerings above (e.g., transpose lowering). There are
  // chances to cancel them out if they are not lowered too early so we lower
  // them at the very end of the pass.
  funcPassManager.addPass(createHexagonVectorShapeCastLoweringPass());
}

} // namespace

void addHexagonBufferOpsTileAndVectorizePipeline(
    OpPassManager &funcPassManager, const HexagonPipelineOptions &pipelineOpt) {
  addHexagonTileAndDistributePasses(funcPassManager, pipelineOpt);

  // Skip tiling reduction loops because this is expected to apply on copy ops
  // only.
  funcPassManager.addPass(createHexagonTilePass(
      IREE::Hexagon::TilingLevel::VectorCommonParallelTiles,
      /*skipRootOp=*/false));
  // This is a divergence from the LLVMCPU pipeline. We do not want to peel
  // operations outside of workgroups since we are not using workgroups. This
  // would fully unroll copy operations in all cases, which crashes the LLVM
  // backend because of the code size explosion. Therefore, we only enable
  // peeling optionally.
  if (pipelineOpt.enablePeeling)
    funcPassManager.addPass(createHexagonPeelPass());
  {
    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    // TODO: Fix verification of large vectors. Currently it is not being
    // triggered when it should or being triggered excessively, which often
    // makes this check useless. This would prevent compilation size and time
    // exploding, easing development.
    addLargeVectorCheck(funcPassManager);
  }

  // Run IREE specific passes before vector lowering expert.
  funcPassManager.addPass(createRemoveSingleIterationLoopPass());

  {
    HexagonVectorLoweringPassOptions options;
    options.splitVectorTransfersTo = "linalg-copy";
    buildHexagonVectorLoweringPipeline(funcPassManager, options);
  }
}

// This is the pipeline executed when MultiTilingExpert is configured. This
// is the pipeline that executes, for example, when lowering linalg.batch_matmul
// operations that are lowered into linalg.generics in the current state.
void addHexagonMultiTilingExpertPassPipeline(
    OpPassManager &funcPassManager,
    IREE::Codegen::LoweringConfigAttrInterface loweringConfig,
    const HexagonPipelineOptions &pipelineOpt) {
  addHexagonTileAndDistributePasses(funcPassManager, pipelineOpt);

  // This dispatch-wide tiling runs before the LLVMCPU-derived tiling
  // passes so VTCM staging is the outer tensor tiling level.
  // It currently does not combine with workgroup level tiling properly.
  if (isHexagonVTCMTilingEnabled())
    funcPassManager.addPass(createHexagonVTCMTilingPass());

  // Parallelize inside the VTCM tile: the forall of the dispatch tile becomes
  // a sequential loop, so the only foralls left are the thread loops formed
  // here. They are protected from the forall-to-for conversions below and
  // are turned into async threads after bufferization.
  if (isVTCMTileThreadingEnabled()) {
    funcPassManager.addPass(createForallToForPass());
    ::mlir::hexagon::FormVirtualThreadsOptions threadOptions;
    threadOptions.preferredNumThreads = getVTCMTileNumThreads();
    funcPassManager.addPass(
        ::mlir::hexagon::createFormVirtualThreadsPass(threadOptions));
    funcPassManager.addPass(createHexagonMarkThreadForallsPass());
  }

  for (int i : IREE::Hexagon::getTilingLevelsAsInts()) {
    if (!loweringConfig.hasTilingLevel(i)) {
      continue;
    }
    auto level = static_cast<IREE::Hexagon::TilingLevel>(i);
    switch (level) {
    case IREE::Hexagon::TilingLevel::CacheParallelTiles:
    case IREE::Hexagon::TilingLevel::VectorCommonParallelTiles:
      funcPassManager.addPass(
          createHexagonTileAndFuseProducerConsumerPass(level));
      break;
    case IREE::Hexagon::TilingLevel::CacheReductionTiles:
      funcPassManager.addPass(
          createHexagonTileRootAndFuseInputOperandsPass(level));
      break;
    case IREE::Hexagon::TilingLevel::VectorReductionTiles:
      // Run SplitReductionPass before the final reduction Fuse pass, because
      // SplitReductionPass takes care of banked-tiling.
      funcPassManager.addPass(createHexagonSplitReductionPass(
          clHexagonEnableReassociateFpReductions));
      funcPassManager.addPass(
          createHexagonTileRootAndFuseInputOperandsPass(level));
      // Tile all the reduction ops for target vector sizes, which ensures
      // that all the dimensions are tiled in all the reduction ops. The root
      // op is already tiled, so it is skipped in the pass.
      funcPassManager.addPass(createHexagonTilePass(
          static_cast<IREE::Hexagon::TilingLevel>(i), /*skipRootOp=*/true));
      break;
    case IREE::Hexagon::TilingLevel::VectorInnerParallelTiles:
    case IREE::Hexagon::TilingLevel::DistributionTiles:
    case IREE::Hexagon::TilingLevel::VTCMTiles:
    case IREE::Hexagon::TilingLevel::HmxTiles:
    case IREE::Hexagon::TilingLevel::InvalidLevel:
      continue;
    };
    funcPassManager.addPass(createFuseTensorPadWithConsumerPass());
    funcPassManager.addPass(createConcretizePadResultShapePass());
  }

  // `VectorInnerParallelTiles` level models the tiling and fusion for the
  // dimensions that are not captured in root op. I.e., root op may not have the
  // config for the level. Thus, we use the last operation that has the tiling
  // level as anchor.
  funcPassManager.addPass(createHexagonTileLastOpAndFuseProducerConsumerPass(
      IREE::Hexagon::TilingLevel::VectorInnerParallelTiles));
  funcPassManager.addPass(createFuseTensorPadWithConsumerPass());
  funcPassManager.addPass(createConcretizePadResultShapePass());

  funcPassManager.addPass(createForallToForPass());
  if (pipelineOpt.enablePeeling) {
    funcPassManager.addPass(createHexagonPeelPass());
  }

  {
    funcPassManager.addPass(createTensorToVectorVectorizePadPass());
    funcPassManager.addPass(createHexagonTileToVectorSizePass());

    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    addLargeVectorCheck(funcPassManager);
  }

  // Coalesce and mark the VTCM tile loops for double buffering while the
  // staging ops still identify them.
  if (isHexagonDoubleBufferingEnabled())
    funcPassManager.addPass(createHexagonCoalesceVTCMLoopsPass());

  // Lower the iree_hexagon staging ops that HexagonVTCMTilingPass
  // emitted as fusion barriers into real bufferization.alloc_tensor ops.
  // This must happen after all tiling passes have run.
  if (isHexagonVTCMTilingEnabled())
    funcPassManager.addPass(createHexagonLowerVTCMStagingPass());

  addHexagonBufferizePasses(funcPassManager,
                            /*enableDoubleBuffering=*/
                            isHexagonDoubleBufferingEnabled());

  // Run IREE specific passes before vector lowering expert.
  funcPassManager.addPass(createPropagateDispatchSizeBoundsPass());
  funcPassManager.addPass(createRemoveSingleIterationLoopPass());

  if (isHexagonVTCMTilingEnabled()) {
    // We remove the HAL descriptor in order to call hexagon-mlir passes
    funcPassManager.addPass(createEraseHALDescriptorTypeFromMemRefPass());
    funcPassManager.addPass(::mlir::hexagon::createConvertToHexagonmemPass());
    if (clHexagonEnableProfilerMarkers)
      funcPassManager.addPass(createInsertProfilerMarkersPass());
    funcPassManager.addPass(::mlir::hexagon::createHexmemCpyToDMAPass());
    // HexmemCpyToDMA materializes short-lived DMA tag buffers as
    // `memref.alloc : memref<1xi32>` + `memref.dealloc`. These tags only carry
    // the dma token between `dma_start` and `dma_wait`, so keeping them on heap
    // introduces unnecessary malloc/free imports in the LLVM stage. Promote
    // just those DMA tag allocations to stack and drop their deallocs.
    funcPassManager.addPass(createPromoteDMATagAllocToStackPass());
    // Hoisting moves allocations to the function entry, also out of the
    // thread foralls. Give each thread its own slice first, so the hoisted
    // allocation is not shared between the threads.
    if (isVTCMTileThreadingEnabled())
      funcPassManager.addPass(createHexagonPrivatizeThreadAllocationsPass());
    // Hoist the newly introduced allocas out of loops
    funcPassManager.addPass(createHoistStaticallyBoundAllocationsPass());
    funcPassManager.addPass(createCSEPass());
    funcPassManager.addPass(createCanonicalizerPass());
    // The thread foralls become async threads -- after the hoisting.
    if (isVTCMTileThreadingEnabled())
      funcPassManager.addPass(createHexagonFormAsyncThreadsPass());
  }

  {
    HexagonVectorLoweringPassOptions options;
    options.splitVectorTransfersTo = "linalg-copy";
    buildHexagonVectorLoweringPipeline(funcPassManager, options);
  }
}

// HMX (tensor unit) matmul expert pipeline.
//
// VTCM tiling first isolates the dispatch tile and stages its operands. The HMX
// conversion then rearranges each eligible matmul into the tile-major hardware
// layout and replaces it with tileable tensor-level HMX operations. The hmx
// stage tiles batch dimensions to one before the conversion and splits the
// result over the HMX output tile grid after it; the optional inner-parallel
// level handles dimensions private to fused producers or consumers. K iteration
// is owned by HMX expansion rather than a generic reduction-tiling level.
void addHexagonHmxMatmulExpertPassPipeline(
    OpPassManager &funcPassManager, const HexagonPipelineOptions &pipelineOpt) {
  addHexagonTileAndDistributePasses(funcPassManager, pipelineOpt);

  // Note that strategy planning rejects an HMX strategy without VTCM.

  // This dispatch-wide tiling runs before the LLVMCPU-derived tiling
  // passes so VTCM staging is the outer tensor tiling level.
  // It currently does not combine with workgroup level tiling properly.
  funcPassManager.addPass(createCanonicalizerPass());
  funcPassManager.addPass(createCSEPass());
  funcPassManager.addPass(createHexagonVTCMTilingPass());
  funcPassManager.addPass(createCanonicalizerPass());
  funcPassManager.addPass(createCSEPass());

  // Batch matmul support: the HMX conversion/runtime path only handles a plain
  // (non-batched) matmul. The root's hmx stage tiles only the batch dimensions
  // to 1, leaving a batch_matmul<1x...> that HexagonConvertMatmulToHmx
  // rank-reduces to a plain matmul internally. A non-batched matmul has no hmx
  // stage, so this is a no-op for it.
  funcPassManager.addPass(createHexagonTilePass(
      IREE::Hexagon::TilingLevel::HmxTiles, /*skipRootOp=*/false));
  funcPassManager.addPass(createCanonicalizerPass());
  funcPassManager.addPass(createCSEPass());

  // HMX divergence from MultiTiling: after VTCM tiling has isolated the
  // dispatch tile, rearrange each matmul into the HMX tile-major layout and
  // replace it with a tileable HMX placeholder. Ragged (or dynamic) VTCM tiles
  // are handled by padding inside the rearrange: the pack destination
  // (tile-major buffer) is sized to the static upper bound of each dim and the
  // runtime zero-pads the boundary tiles, so the staged (DDR->VTCM) buffers
  // stay ragged. The hmx stage on the unpack then splits the HMX output tile
  // grid.
  funcPassManager.addPass(createHexagonConvertMatmulToHmxPass());

  // `hmx.tensor_unpack` carries a derived lowering config in the packed M/N
  // tile-grid domain. Sink the unpack, tensor hmx.matmul, and f32 init producer
  // into the per-HMX-tile loop while leaving the opaque operand packs outside.
  funcPassManager.addPass(createHexagonTileAndFuseProducerConsumerPass(
      IREE::Hexagon::TilingLevel::HmxTiles));
  funcPassManager.addPass(createCanonicalizerPass());
  funcPassManager.addPass(createCSEPass());

  // Realize dimensions that exist only on fused producers or consumers. This
  // is a no-op for an unfused matmul. This aims at avoiding unexpectedly big
  // tiles on producers and consumers given that the HMX tile size vastly
  // exceeds the available registers for these ops.
  funcPassManager.addPass(createHexagonTileLastOpAndFuseProducerConsumerPass(
      IREE::Hexagon::TilingLevel::VectorInnerParallelTiles));
  funcPassManager.addPass(createCanonicalizerPass());
  funcPassManager.addPass(createCSEPass());

  funcPassManager.addPass(createForallToForPass());

  {
    // Refine and vectorize fused operations. The HMX pack/matmul/unpack ops
    // lower through their dedicated bufferization and runtime-call path.
    funcPassManager.addPass(createHexagonTileToVectorSizePass());

    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    addLargeVectorCheck(funcPassManager);
  }

  // Coalesce and mark the VTCM tile loops for double buffering while the
  // staging ops still identify them.
  if (isHexagonDoubleBufferingEnabled())
    funcPassManager.addPass(createHexagonCoalesceVTCMLoopsPass());

  // Lower the iree_hexagon staging ops that HexagonVTCMTilingPass
  // emitted as fusion barriers into real bufferization.alloc_tensor ops.
  // This must happen after all tiling passes have run.
  funcPassManager.addPass(createHexagonLowerVTCMStagingPass());

  addHexagonBufferizePasses(funcPassManager,
                            /*enableDoubleBuffering=*/
                            isHexagonDoubleBufferingEnabled());

  funcPassManager.addPass(createPropagateDispatchSizeBoundsPass());
  funcPassManager.addPass(createRemoveSingleIterationLoopPass());

  funcPassManager.addPass(createEraseHALDescriptorTypeFromMemRefPass());
  funcPassManager.addPass(::mlir::hexagon::createConvertToHexagonmemPass());
  if (clHexagonEnableProfilerMarkers)
    funcPassManager.addPass(createInsertProfilerMarkersPass());
  funcPassManager.addPass(::mlir::hexagon::createHexmemCpyToDMAPass());
  funcPassManager.addPass(createPromoteDMATagAllocToStackPass());
  funcPassManager.addPass(createHoistStaticallyBoundAllocationsPass());
  funcPassManager.addPass(createCSEPass());
  funcPassManager.addPass(createCanonicalizerPass());

  funcPassManager.addPass(createHexagonExpandHmxMatmulPass());

  {
    HexagonVectorLoweringPassOptions options;
    options.splitVectorTransfersTo = "linalg-copy";
    buildHexagonVectorLoweringPipeline(funcPassManager, options);
  }
}

// TODO: This whole pipeline could possibly be removed altogether. I decided to
// keep it in case there is some unexpected lowering going through it, but this
// might be useless.

// TODO: Hexagon-mlir has its own convolution tiling pass. This should be tested
// and compared to the performance from this pipeline. Right now, hexagon-mlir's
// convolution operation is not included
void addHexagonConvTileAndDecomposeExpertPassPipeline(
    OpPassManager &funcPassManager, const HexagonPipelineOptions &pipelineOpt) {
  addHexagonTileAndDistributePasses(funcPassManager, pipelineOpt);

  funcPassManager.addPass(createHexagonTileAndFuseProducerConsumerPass(
      IREE::Hexagon::TilingLevel::VectorCommonParallelTiles));
  funcPassManager.addPass(createFuseTensorPadWithConsumerPass());
  funcPassManager.addPass(createConcretizePadResultShapePass());

  funcPassManager.addPass(createHexagonTileRootAndFuseInputOperandsPass(
      IREE::Hexagon::TilingLevel::VectorReductionTiles));
  funcPassManager.addPass(createDecomposeConvolutionToLowerDimOpsPass());
  funcPassManager.addPass(createFuseTensorPadWithConsumerPass());
  funcPassManager.addPass(createConcretizePadResultShapePass());

  // Convert forall to for before vectorization preparation.
  funcPassManager.addPass(iree_compiler::createForallToForPass());

  if (pipelineOpt.enablePeeling) {
    funcPassManager.addPass(createHexagonPeelPass());
  }

  {
    funcPassManager.addPass(createTensorToVectorVectorizePadPass());
    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    addLargeVectorCheck(funcPassManager);
  }

  // Eliminate redundant transfer_read/write to avoid stack allocations.
  funcPassManager.addPass(createOptimizeVectorTransferPass(
      OptimizeVectorTransferPassOptions{/*flatten=*/true}));

  addHexagonBufferizePasses(funcPassManager);

  // Run IREE specific passes before vector lowering expert.
  funcPassManager.addPass(createPropagateDispatchSizeBoundsPass());
  funcPassManager.addPass(createRemoveSingleIterationLoopPass());

  {
    HexagonVectorLoweringPassOptions options;
    // This shuffle is nonsensical and does not get used. Copied from LLVMCPU
    options.splitVectorTransfersTo = "shuffle";
    buildHexagonVectorLoweringPipeline(funcPassManager, options);
  }
}

// TODO: This lowering pipeline is supposed to be used when linalgExt ops are
// present (attention, FFT, Winograd). It looks like it might still be useful
// for now, but again, decide this later.
void addHexagonLinalgExtTileAndVectorizePipeline(
    OpPassManager &funcPassManager, const HexagonPipelineOptions &pipelineOpt) {
  addHexagonTileAndDistributePasses(funcPassManager, pipelineOpt);
  funcPassManager.addPass(createHexagonTileAndFuseProducerConsumerPass(
      IREE::Hexagon::TilingLevel::VectorCommonParallelTiles));
  funcPassManager.addPass(
      IREE::LinalgExt::createConvertAttentionToOnlineAttentionPass());
  funcPassManager.addPass(createHexagonTileRootAndFuseInputOperandsPass(
      IREE::Hexagon::TilingLevel::VectorReductionTiles));
  funcPassManager.addPass(
      IREE::LinalgExt::createDecomposeWinogradTransformPass());
  funcPassManager.addPass(IREE::LinalgExt::createDecomposeAttentionPass());
  funcPassManager.addPass(iree_compiler::createForallToForPass());

  {
    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    addLargeVectorCheck(funcPassManager);
  }

  addHexagonBufferizePasses(funcPassManager);

  {
    HexagonVectorLoweringPassOptions options;
    options.splitVectorTransfersTo = "linalg-copy";
    buildHexagonVectorLoweringPipeline(funcPassManager, options);
  }
}

// This is the executed pipeline when no specialized tiling strategy is used.
void addHexagonDefaultPassPipeline(
    OpPassManager &funcPassManager,
    const HexagonPipelineOptions &pipelineOptions) {
  addHexagonTileAndDistributePasses(funcPassManager, pipelineOptions);
  funcPassManager.addPass(createHexagonTileLastOpAndFuseProducerConsumerPass(
      IREE::Hexagon::TilingLevel::VectorCommonParallelTiles));
  addHexagonBufferizePasses(funcPassManager);
}

void addHexagonVariantFinalizationPasses(OpPassManager &variantPassManager) {
  OpPassManager &modulePassManager = variantPassManager.nest<ModuleOp>();
  modulePassManager.addPass(createReconcileTranslationInfoPass());
  modulePassManager.addPass(createCSEPass());
  modulePassManager.addPass(createResolveWorkgroupCountHintsPass());
  modulePassManager.addPass(createIREELowerAffinePass());
  modulePassManager.addPass(IREE::Util::createDropCompilerHintsPass());
}

void addHexagonPreLLVMConversionPasses(OpPassManager &modulePassManager) {
  if (isVTCMTileThreadingEnabled()) {
    // Outline each async.execute body into a
    // coroutine and lower the async ops to async.runtime ops.
    // This has to run before SCF is lowered to CF, since an async.execute
    // region must stay a single block.
    modulePassManager.addPass(createAsyncToAsyncRuntimePass());
    // The runtime's tokens and groups are reference counted, and the lowering
    // above inserts no drop_ref (see the reference counting comment in
    // mlir/include/mlir/Dialect/Async/IR/AsyncOps.td:679). The policy-based
    // variant suffices: each token is added to one group once and each group is
    // awaited once, which is what iree-hexagon-form-async-threads emits.
    modulePassManager.addPass(createAsyncRuntimePolicyBasedRefCountingPass());
  }

  FunctionLikeNest(modulePassManager)
      .addPass(createEraseHALDescriptorTypeFromMemRefPass);

  FunctionLikeNest(modulePassManager)
      // LinalgExt -> SCF
      .addPass(IREE::LinalgExt::createLinalgExtToLoopsPass)
      // Linalg -> SCF
      .addPass(createMemrefCopyToLinalgPass)
      .addPredicatedPass(clHexagonCheckLinalgVectorization,
                         createHexagonEmitVectorizationRemarksPass)
      .addPass(createConvertLinalgToLoopsPass)
      .addPass(createConvertBf16ArithToF32Pass)
      .addPass([]() {
        return createConvertUnsupportedFloatToIntBuffersPass(
            ConvertUnsupportedFloatToIntBuffersPassOptions{
                /*includeBf16=*/true,
                /*includeF8E5M2=*/false,
                /*includeF8E4M3FN=*/false,
                /*includeF8E5M2FNUZ=*/false,
                /*includeF8E4M3FNUZ=*/false,
                /*includeF8E8M0FNU=*/false,
            });
      })
      .addPass(createCanonicalizerPass)
      .addPass(createCSEPass);

  // Handled tensor-type constants.
  modulePassManager.addPass(createIREEBufferizeConstantsPass());

  FunctionLikeNest(modulePassManager)
      .addPass(createFoldTensorExtractOpPass)
      // Handle complex operation conversion.
      .addPass(createConvertComplexToStandardPass)
      // Math dialect ops rewrites, approximations, casts.
      .addPass(createMathTransformPass)
      .addPass(createHoistStaticallyBoundAllocationsPass)
      // Use `arith.minf/maxf` instead of `arith.minimumf/maximumf`.
      .addPredicatedPass(clHexagonUseFastMinMaxOps,
                         createReplaceSlowMinMaxOpsPass);

  VectorTransferLoweringPassOptions transferLoweringOptions;

  FunctionLikeNest(modulePassManager)
      // All structural buffer manipulations must conclude before this point.

      // The subview folding doesn't like potentially-out-of-bounds
      // vector.transfer_read and vector.transfer_write, lower them to loads and
      // stores here.
      .addPass([&]() {
        return createVectorTransferLoweringPass(transferLoweringOptions);
      })
      .addPass(memref::createFoldMemRefAliasOpsPass)
      .addPass(createIREEExpandStridedMetadataPass)
      .addPass(createCleanupBufferAllocViewPass)
      // Checking stack allocation before converting to CF dialect is easier.
      .addPass([&]() {
        return createHexagonCheckIRBeforeLLVMConversionPass(
            HexagonCheckIRBeforeLLVMConversionPassOptions{
                clHexagonFailOnOutOfBoundsStackAllocation});
      })
      // SCF -> CF
      .addPass(createSCFToControlFlowPass)
      .addPass(createCanonicalizerPass)
      .addPass(createCSEPass)
      // (HAL, IREE, Linalg, CF) -> LLVM
      .addPass(memref::createFoldMemRefAliasOpsPass)
      .addPass(createIREEAffineExpandIndexOpsPass)
      .addPass([&]() {
        arith::ArithExpandOpsPassOptions options;
        options.includeBf16 = true;
        options.includeF4E2M1 = true;
        options.includeF8E8M0 = true;
        return arith::createArithExpandOpsPass(options);
      })
      .addPass(createConvertUnsupportedFloatArithPass)
      .addPass(createEmulateNarrowTypePass)
      .addPass(createCanonicalizerPass)
      .addPass(createCSEPass)
      .addPredicatedPass(clHexagonInstrumentMemoryAccesses,
                         createInstrumentMemoryAccessesPass);

  if (!clHexagonExtraPassesBeforeLLVM.empty() &&
      failed(parsePassPipeline(clHexagonExtraPassesBeforeLLVM,
                               modulePassManager))) {
    llvm::reportFatalUsageError(
        "invalid --iree-hexagon-extra-passes-before-llvm");
  }
}

void addHexagonConvertToLLVMPasses(OpPassManager &modulePassManager) {
  // async.runtime and coroutine ops -> mlirAsyncRuntime* calls and LLVM
  // coroutine intrinsics.
  if (isVTCMTileThreadingEnabled())
    modulePassManager.addPass(createConvertAsyncToLLVMPass());
  modulePassManager.addPass(createHexagonVerifyHmxRuntimeABIPass());

  modulePassManager.addPass(createHexagonConvertToLLVMPass(
      /*reassociateFpReductions=*/false));
  modulePassManager.addPass(createCanonicalizerPass());
  modulePassManager.addPass(createCSEPass());

  // We rely on MLIR symbol visibility being correct after this point and
  // need to mirror the LLVM linkage that was assigned during conversion.
  modulePassManager.addPass(createHexagonSynchronizeSymbolVisibilityPass());

  modulePassManager.addPass(createCanonicalizerPass());
  modulePassManager.addPass(createCSEPass());
  modulePassManager.addNestedPass<LLVM::LLVMFuncOp>(
      createAddFastMathFlagsPass());
}

} // namespace mlir::iree_compiler::hexagon::codegen
