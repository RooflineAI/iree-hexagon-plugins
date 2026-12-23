// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_PASSES_TD_
#define IREE_HEXAGON_CODEGEN_PASSES_TD_

include "mlir/Pass/PassBase.td"

//------------------------------------------------------------------------------
// Hexagon Codegen passes (keep alphabetical)
//------------------------------------------------------------------------------

def HexagonAnnotateDispatchResourcesPass :
    Pass<"iree-hexagon-annotate-dispatch-resources",
         "IREE::HAL::ExecutableVariantOp"> {
  let summary = [{
      Records the hardware resources each dispatch uses on its
      hal.executable.export.
  }];
  let description = [{
    Walks each entry point and the functions it calls on the final IR before
    LLVM conversion and annotates its export with
    `#iree_hexagon.dispatch_resources`, which serialization encodes for the DSP
    scheduler:
    - `hmx`: the dispatch contains HMX ops.
    - `hvx`: the dispatch has vector values. LLVM's loop and SLP vectorizers
      are disabled, so no other HVX code appears later.
    - `threads`: the maximum number of tasks the dispatch launches to
      the async worker pool, 1 if it runs no tasks; a group of dynamic size or an `async.execute` declares
      it unbounded (INT64_MAX).
    - `vtcm_bytes`: the sum of every heap allocation at the size the runtime
      allocates for it. Heap memory, `malloc` included, is served from the
      VTCM pool.
    An export whose VTCM use cannot be bounded, e.g. because of a dynamically
    sized allocation, declares `vtcm_bytes = INT64_MAX`, so the DSP treats it as
    needing all of VTCM. A heap allocation still inside a loop (a loop op or
    a control-flow cycle) is an error: HoistStaticallyBoundAllocations should
    have moved it out, and counting it once would not bound the peak.

    A bounded `vtcm_bytes` above `vtcm-capacity-bytes` is an error: the DSP
    runtime aborts a dispatch that declares more VTCM than its pool holds.
  }];
  let dependentDialects = [
    "IREE::Hexagon::IREEHexagonDialect",
  ];
  let options = [
    Option<"vtcmCapacityBytes", "vtcm-capacity-bytes", "int64_t",
           /*default=*/"8 * 1024 * 1024",
           "VTCM bytes of the target. A dispatch that declares more is an "
           "error.">,
  ];
}

def HexagonAssignConstantOrdinalsPass :
    Pass<"iree-hexagon-assign-constant-ordinals", "IREE::HAL::ExecutableVariantOp"> {
  let summary = "Assigns executable constant ordinals across Hexagon variants";
}

def HexagonCheckIRBeforeLLVMConversionPass :
    InterfacePass<"iree-hexagon-check-ir-before-llvm-conversion", "mlir::FunctionOpInterface"> {
  let summary = "Checks stack allocation bounds before LLVM conversion";
  let options = [
    Option<"failOnOutOfBounds", "fail-on-out-of-bounds", "bool", "true",
           "Fails if the upper bound of dynamic stack allocation cannot be"
           "resolved or is more than the limit.">
  ];
}

def HexagonConvertMatmulToHmxPass :
    InterfacePass<"iree-hexagon-convert-matmul-to-hmx",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Convert eligible f16 linalg.matmul and linalg.batch_matmul operations
      into tensor-level HMX ops. Runs after VTCM tiling, inside its loop nest,
      and before HMX tile-grid tiling, so operands are slices of values staged
      into VTCM. Static, ragged, and bounded dynamic dimensions are padded to
      complete HMX tiles by the pack kernels. Results may be f16 or f32.
      Consumes pack_in_staging_buffer on the original matmul. Each listed input must
      have a private staging copy. Its source feeds a tensor_pack marked
      stage_in_place outside the HMX loop. Bufferization copies into the
      compact prefix of its padded VTCM destination and packs there in place.
      Decides each read-out's mode: with a +0.0 fill init and K whole, an f32
      result is overwritten and a result only rounded to f16 is narrowed (its
      truncf absorbed), the fill erased. A contraction explicitly marked with
      the unit attribute `iree_hexagon.allow_pre_rounding_bias` permits
      adding its finite nonzero scalar f16 fill to the HMX accumulator
      before conversion to f16. A single-use fill of this form can be
      absorbed when `--iree-hexagon-enable-hmx-readout-bias` is enabled
      (default). Other initial values accumulate after conversion.
  }];
}

def HexagonConvertToLLVMPass :
    Pass<"iree-hexagon-convert-to-llvm", "mlir::ModuleOp"> {
  let summary =
      "Perform final conversion from Linalg/HAL/Shape/Vector/Standard to LLVMIR dialect";
  let options = [
    Option<"reassociateFpReductions", "reassociateFpReductions", "bool",
            /*default=*/"false",
           "Specifies if FP add and mult reductions can be reordered">,
    Option<"targetTriple", "target-triple", "std::string", /*default=*/"",
           "Code generation target triple.">,
    Option<"targetDataLayout", "target-data-layout", "std::string",
           /*default=*/"",
           "Code generation target data layout.">,
  ];
}

def HexagonDMACacheBypassPass :
    Pass<"iree-hexagon-dma-cache-bypass", "IREE::HAL::ExecutableVariantOp"> {
  let summary = "Lets DMA transfers bypass the data cache where it is safe";
  let description = [{
    Lets DMA transfers bypass the data cache on their VTCM side, which is not
    cached, and when they read a binding with the Constant descriptor flag (an
    immutable global holding a constant resource, written in an earlier
    execution, after which the runtime flushed the cache). The memref.dma_start gets the bypass_src / bypass_dst
    unit attributes, which hexagon-mlir's DMA lowering reads.
  }];
}

def HexagonEmitVectorizationRemarksPass :
    InterfacePass<"iree-hexagon-emit-vectorization-remarks", "mlir::FunctionOpInterface"> {
  let summary = "Emit vectorization remarks on Linalg ops";
}

def HexagonExpandHmxMatmulPass :
    InterfacePass<"iree-hexagon-expand-hmx-matmul",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Expand the bufferized iree_hexagon.hmx.matmul (whole-K reduction for one
      32x32 output tile) into the real HMX op sequence: an hmx.acc.zero, a K
      reduction loop of hmx.mma over the per-k activation/weight tiles, and a
      final hmx.acc.read into the accumulator buffer. Runs after bufferization,
      on VTCM memrefs.
  }];
}

def HexagonLinkExecutablesPass :
    Pass<"iree-hexagon-link-executables", "mlir::ModuleOp"> {
  let summary = "Links Hexagon HAL executables within the top-level program module";
  let options = [
    Option<"target", "target", "std::string", "",
           "Target backend name whose executables will be linked by this pass.">
  ];
}

def HexagonLowerExecutableTargetPass :
    InterfacePass<"iree-hexagon-lower-executable-target",
                  "mlir::FunctionOpInterface"> {
  let summary =
      "Lower executable target using the pipeline carried on translation_info."
      "The purpose of this pass is to replace the equivalent pass in LLVMCPU of the same name."
      "This is the pass responsible for scheduling the pipeline selected during the Hexagon lowering-strategy pass."
      "Instead of calling the original LLVMCPU pipelines, it now calls the Hexagon ones.";
}

def HexagonVerifyHmxRuntimeABIPass :
    Pass<"iree-hexagon-verify-hmx-runtime-abi", "mlir::ModuleOp"> {
  let summary = [{
      Verify that bufferized HMX operations satisfy the native DSP kernel ABI
      before they are lowered to kernel calls during the conversion to LLVM.
  }];
}

def HexagonLowerVTCMStagingPass :
    InterfacePass<"iree-hexagon-lower-vtcm-staging",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Lower iree_hexagon VTCM staging ops to bufferization.alloc_tensor,
      preserving copies and materializing VTCM allocations.
  }];
}

def HexagonMathTransformPass :
    InterfacePass<"iree-hexagon-math-transform", "mlir::FunctionOpInterface"> {
  let summary = "Expands math ops into ops HVX and the scalar core have";
  let description = [{
    Hexagon's `iree-codegen-math-transform`: the same rewrites, f32 casts and
    polynomial approximations, plus expansions of `math.floor`, `math.ceil`,
    `math.trunc`, `math.roundeven`, `math.fma`, `math.exp` and `arith.divf` on
    f16 and f32 vectors of at least half an HVX register, which LLVM would run
    lane by lane. Where both apply, the HVX expansion wins, and it also takes
    the ops the approximations are built from. The HVX expansions need 128-byte
    HVX v68 or later; `math.exp` needs v79.
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "LLVM::LLVMDialect",
    "math::MathDialect",
    "scf::SCFDialect",
    "ub::UBDialect",
    "vector::VectorDialect",
  ];
  let options = [
    Option<"expandVectorMath", "expand-vector-math", "bool", "true",
           "Expand vector math ops that LLVM would run lane by lane on HVX">
  ];
}

def HexagonPeelPass :
    InterfacePass<"iree-hexagon-peel", "mlir::FunctionOpInterface"> {
  let summary = "Pass to perform peeling on non-distributed loops.";
}

def HexagonSelectLoweringStrategyPass :
    Pass<"iree-hexagon-select-lowering-strategy", "mlir::ModuleOp"> {
  let summary = [{
      Select lowering configs and translation_info for Hexagon dispatches.
  }];
}

def HexagonSpecializeHmxContractionsPass :
    InterfacePass<"iree-hexagon-specialize-hmx-contractions",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Rewrite HMX-eligible linalg.generic contractions as named linalg.matmul
      or linalg.batch_matmul operations.
  }];
}

def HexagonSplitReductionPass :
    InterfacePass<"iree-hexagon-split-reduction", "mlir::FunctionOpInterface"> {
  let summary = "Pass to splitReduce linalg operations.";
  let options = [
    Option<"enableFpReductionReordering", "enable-fp-reduction-reordering",
      "bool", /*default=*/"false",
      "Flag to enable reduction reordering on floating points.">,
  ];
}

def HexagonSynchronizeSymbolVisibilityPass :
    Pass<"iree-hexagon-synchronize-symbol-visibility", "ModuleOp"> {
  let summary = "Synchronizes LLVM linkage with MLIR symbol visibility";
}

def HexagonTileAndFuseProducerConsumerPass
    : InterfacePass<"iree-hexagon-tile-and-fuse-producer-consumer",
                    "mlir::FunctionOpInterface"> {
  let summary = "Pass to tile root op and fuse with producer and consumer "
                "TilingInterface ops.";
  let options =
      [Option<"tilingLevel", "tiling-level", "IREE::Hexagon::TilingLevel",
           /*default=*/"IREE::Hexagon::TilingLevel::VectorInnerParallelTiles",
           "The tiling level used to retrieve the configuration from lowering_config",
           [{llvm::cl::values(
              clEnumValN(IREE::Hexagon::TilingLevel::DistributionTiles, "distribution",
                         "Use `distribution` tile sizes."),
              clEnumValN(IREE::Hexagon::TilingLevel::CacheParallelTiles, "cache_parallel",
                         "Use `cache_parallel` tile sizes."),
              clEnumValN(IREE::Hexagon::TilingLevel::CacheReductionTiles, "cache_reduction",
                         "Use `cache_reduction` tile sizes."),
              clEnumValN(IREE::Hexagon::TilingLevel::VectorCommonParallelTiles, "vector_common_parallel",
                         "Use `vector_common_parallel` tile sizes."),
              clEnumValN(IREE::Hexagon::TilingLevel::VectorReductionTiles, "vector_reduction",
                         "Use `vector_reduction` tile sizes."),
              clEnumValN(IREE::Hexagon::TilingLevel::VectorInnerParallelTiles, "vector_inner_parallel",
                         "Use `vector_inner_parallel` tile sizes."),
              clEnumValN(IREE::Hexagon::TilingLevel::HmxTiles, "hmx",
                         "Use `hmx` tile sizes.")

           )}]>,
       Option<"onlyFuseProducerInputOperands",
              "only-fuse-producer-input-operands", "bool",
              /*default=*/"false",
              "Specifies if we only want to fuse producer's input operands. "
              "This is helpful to tile&fuse in case of reduction dimensions.">,
       Option<"anchorOnRootOp",
              "anchor-on-root-op", "bool",
              /*default=*/"true",
              "Anchor on the root op to start the tiling. Otherwise, find the "
              "last configured operations before and after the root op or ukernel.">];
}

def HexagonTilePass :
    InterfacePass<"iree-hexagon-tile", "mlir::FunctionOpInterface"> {
  let summary = "Pass to tile TilingInterface operations.";
  let description = [{
    Walk through all the TilingInterface operations and apply the tiling, if the
    given level is found in the operation's lowering config.
  }];
  let options = [
    Option<"tilingLevel", "tiling-level", "IREE::Hexagon::TilingLevel",
      /*default=*/"IREE::Hexagon::TilingLevel::InvalidLevel",
      "Tiling level used to retrieve the configuration from lowering_config.",
      [{llvm::cl::values(
        clEnumValN(IREE::Hexagon::TilingLevel::DistributionTiles, "distribution",
                   "Use `distribution` tile sizes."),
        clEnumValN(IREE::Hexagon::TilingLevel::CacheParallelTiles, "cache_parallel",
                   "Use `cache_parallel` tile sizes."),
        clEnumValN(IREE::Hexagon::TilingLevel::CacheReductionTiles, "cache_reduction",
                   "Use `cache_reduction` tile sizes."),
        clEnumValN(IREE::Hexagon::TilingLevel::VectorCommonParallelTiles, "vector_common_parallel",
                   "Use `vector_common_parallel` tile sizes."),
        clEnumValN(IREE::Hexagon::TilingLevel::VectorReductionTiles, "vector_reduction",
                   "Use `vector_reduction` tile sizes."),
        clEnumValN(IREE::Hexagon::TilingLevel::VectorInnerParallelTiles, "vector_inner_parallel",
                   "Use `vector_inner_parallel` tile sizes."),
        clEnumValN(IREE::Hexagon::TilingLevel::HmxTiles, "hmx",
                   "Use `hmx` tile sizes.")
      )}]>,
    Option<"skipRootOp", "skip-root-op", "bool", /*default=*/"false",
      "Do not tile the root op if the option is true.">
  ];
}

def HexagonTileToVectorSizePass :
    InterfacePass<"iree-hexagon-tile-to-vector-size", "mlir::FunctionOpInterface"> {
  let summary = "Tile TilingInterface operations to target vector size.";
  let description = [{
    Walk through all the TilingInterface operations and tiling the dimensions to
    target vector sizes, if the lowering config is present and the dimension is
    known as greater than the vector size.

    It is intended to be used before vectorization that avoids big vectors and
    stack buffers.
  }];
}

def HexagonVectorShapeCastLoweringPass :
    InterfacePass<"iree-hexagon-vector-shape-cast-lowering", "mlir::FunctionOpInterface"> {
  let summary = "Pass to lower vector.shape_cast ops.";
}

def HexagonSimplifyLinalgBodiesPass :
    InterfacePass<"iree-hexagon-simplify-linalg-bodies", "mlir::FunctionOpInterface"> {
  let summary = "Simplifies index and boolean arithmetic in linalg bodies that prevents good vectorization.";
}

def HexagonVectorizeCopiesPass :
    InterfacePass<"iree-hexagon-vectorize-copies", "mlir::FunctionOpInterface"> {
  let summary = "Rewrites memref.copy of a few whole native vectors into vector transfers.";
}

def HexagonVectorTransposeLoweringPass :
    InterfacePass<"iree-hexagon-vector-transpose-lowering", "mlir::FunctionOpInterface"> {
  let summary = "Pass to lower vector.transpose ops.";
}

def HexagonVerifyVectorSizeLegalityPass :
    InterfacePass<"iree-hexagon-verify-vector-size-legality", "mlir::FunctionOpInterface"> {
  let summary = "Signals errors when vector sizes or contraction iteration volumes reach the native-vector budget";
  let options = [
    Option<"maxAllowedNumberOfNativeVectors",
           "max-allowed-number-of-native-vectors", "int64_t", /*default=*/"512",
           "Budget, in native vectors, for any vector size or contraction "
           "iteration volume.">,
  ];
}

def HexagonVirtualVectorLoweringPass :
    InterfacePass<"iree-hexagon-virtual-vector-lowering", "mlir::FunctionOpInterface"> {
  let summary = "Pass to lower high level vector operations like contract or multidim reduce ops to lower level vector ops.";
  let options = [
    Option<"splitVectorTransfersTo", "split-transfers", "std::string",
      /*default=*/"",
      [{Split vector transfers between slow (masked) and fast "
        "(unmasked) variants. Possible options are:\n"
          "\tnone [default]: keep unsplit vector.transfer and pay the price\n"
          "\tmemref-copy: use memref.copy through a temporary buffer for the"
          " slow path\n"
          "\tvector-transfers: use extra small unmasked vector.transfers for"
          " the slow path\n}]>,
  ];
}

def HexagonVTCMTilingPass :
    InterfacePass<"iree-hexagon-vtcm-tiling",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Apply Hexagon config-driven VTCM staging and tiling to a dispatch.
  }];
}

def HexagonCoalesceVTCMLoopsPass :
    InterfacePass<"iree-hexagon-coalesce-vtcm-loops",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Coalesce the VTCM tile loops of a dispatch and mark them for double
      buffering.
  }];
  let description = [{
      Runs on tensors, while iree_hexagon.stage_to_vtcm still identifies the
      loops that stage tiles into VTCM. A perfect nest of such loops (the
      band) is coalesced into one loop, so that double buffering can prefetch
      across the whole dispatch instead of restarting at every outer
      iteration. Loops of a band that is not perfectly nested are left as
      they are. Every loop that directly stages tiles is marked with
      `iree_hexagon.vtcm_tile_loop` for iree-hexagon-pipeline-vtcm-transfers.

      VTCM tiling initially stages both matmul inputs inside one scf.forall.
      After it becomes nested M and N loops, OptimizeTensorInsertExtractSlices
      can hoist the A slice and its stage_to_vtcm out of N: A[m, :] is reused
      across N tiles, while B[:, n] changes with N and stays in the inner loop.
      Bufferization materializes the copies at these levels. The outer-tile-loops
      option controls whether to prefetch the next outer tile into a second
      buffer. Hoisting and reuse also apply with outer prefetch disabled.

      A band is only marked if its loops carry nothing but the DDR result
      from one iteration to the next. This guarantees that a VTCM buffer of
      the tile never holds data of a previous tile, which is what makes
      double-buffering the output buffers legal.

      Not supported, and not checked, are tiles whose DDR regions overlap
      those of the next iteration, e.g. a tile that is loaded, updated and
      stored back, and loaded again by the next iteration: the load of the
      next tile is issued before the store of the current one and would read
      stale data. Equally, the compute must not read parts of a VTCM buffer
      that the load of its iteration does not write, expecting the data of a
      previous tile there.
  }];
  let dependentDialects = [
    "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect",
  ];
}

def HexagonPipelineVTCMTransfersPass :
    InterfacePass<"iree-hexagon-pipeline-vtcm-transfers",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Double-buffer the DDR <-> VTCM transfers of the marked VTCM tile loops.
  }];
  let description = [{
      Runs on memrefs, before memref.copy is converted to hexagonmem. For each
      loop marked by iree-hexagon-coalesce-vtcm-loops, innermost first, every
      VTCM buffer staged from or to DDR gets a second buffer, and its copies
      become memref.dma_start/memref.dma_wait. The loop is rotated so that
      iteration t issues the loads of tile t+1 before it waits for the loads
      of tile t, computes, issues the stores of tile t and finally waits for
      the stores of tile t-1:

        loads(lb)
        scf.for %t {
          scf.if (%t + step < ub) { loads(%t + step) }
          wait loads(%t); compute(%t); stores(%t)
          scf.if (%t > lb) { wait stores(%t - step) }
        }
        wait stores(ub - step)

      The compute stays in place and is never cloned or modified; only the
      DMA issue and wait operations are duplicated. The loop is annotated so
      that LLVM does not peel it again.

      The VTCM side of a transfer may be a subview of the buffer, e.g. the
      valid rows of a ragged tile, whose number of rows is then only known at
      runtime. Subviews of a buffer that are hoisted out of the loop are moved
      back into it.

      A loop is left unchanged if any of its DDR <-> VTCM transfers can not
      become a single asynchronous DMA: the in-order DMA engine would make a
      remaining synchronous transfer wait for the prefetch.
  }];
  let options = [
    Option<"pipelineOuterTileLoops", "outer-tile-loops", "bool",
           /*default=*/"true",
           "Also double-buffer the tile loops that contain another tile loop, "
           "e.g. the M loop of an HMX matmul tiled in M and N. Its prefetch "
           "is issued before the inner loop, so the first load of the inner "
           "loop waits for it on the in-order DMA engine.">,
  ];
  let dependentDialects = [
    "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::LLVM::LLVMDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect",
  ];
}

def HexagonFormAsyncThreadsPass :
    InterfacePass<"iree-hexagon-form-async-threads",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Run the chunks of every thread forall as tasks of the thread pool.
  }];
  let description = [{
      Lowers each bufferized, one-dimensional scf.forall marked by
      iree-hexagon-mark-thread-foralls. Each of its N chunks becomes an
      async.execute region in one async group, which is awaited after the
      loop.
  }];
  let dependentDialects = [
    "::mlir::async::AsyncDialect",
    "::mlir::scf::SCFDialect",
  ];
}

def HexagonMarkThreadForallsPass :
    InterfacePass<"iree-hexagon-mark-thread-foralls",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Give every scf.forall without a mapping a local mapping so that
      iree-codegen-forall-to-for leaves it alone.
  }];
  let description = [{
      The scf.forall ops that remain after the VTCM tile has been
      sequentialized are the thread loops created by form-virtual-threads.
      They must survive the later forall-to-for conversions to reach
      form-async-threads after bufferization.
  }];
}

def HexagonPrivatizeThreadAllocationsPass :
    InterfacePass<"iree-hexagon-privatize-thread-allocations",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Give each chunk of a thread forall its own slice of the allocations in
      the forall body.
  }];
  let description = [{
      Every chunk of a thread forall runs on its own thread, so the scratch
      memory it allocates (memref.alloc, memref.alloca, hexagonmem.alloc)
      must stay private to the chunk. This pass replaces each
      allocation of type T in the body of a forall with N chunks by one
      allocation of N x T right before the forall, and the body uses the
      slice (iv - lb) / step of it. Hoisting that combined allocation afterwards is
      safe

      Allocations in the body must have a static shape and the forall static
      bounds. If the size of T is not a multiple of the alignment of the
      allocation, each slice is padded to it, so that every slice stays
      aligned.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::memref::MemRefDialect",
  ];
}

def InsertProfilerMarkersPass :
    InterfacePass<"iree-hexagon-insert-profiler-markers",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Insert Hexagon DSP profiler marker ops around selected high-level
      operations.
  }];
}

def PromoteDMATagAllocToStackPass :
    InterfacePass<"iree-hexagon-promote-dma-tag-alloc-to-stack",
                  "mlir::FunctionOpInterface"> {
  let summary = [{
      Convert HexmemCpyToDMA-generated DMA tag allocations from heap
      (memref.alloc memref<1xi32>) to stack (memref.alloca), and drop the
      matching dealloc.
  }];
}

#endif // IREE_HEXAGON_CODEGEN_PASSES_TD_
