// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/Pipelines/Bufferization.h"

#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "hexagon/CodeGen/Passes.h"
#include "hexagon/CodeGen/Pipelines/TranslationPipeline.h"
#include "hexagon/Transforms/Transforms.h"
#include "iree/compiler/Codegen/Common/Passes.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Transforms/Passes.h"

// This file is based on
// third-party/iree/compiler/src/iree/compiler/Codegen/Common/CPU/Passes.cpp,
// open it to the side for comparison if needed.

namespace mlir::iree_compiler::hexagon::codegen {
namespace {

mlir::LogicalResult memrefCopyFn(mlir::OpBuilder &builder, mlir::Location loc,
                                 mlir::Value from, mlir::Value to) {
  // Hexagon-mlir relies on memref copies to manage DMA operations instead of
  // linalg.copy, which is what was originally used by the LLVMCPU pipeline.
  mlir::memref::CopyOp::create(builder, loc, from, to);
  return mlir::success();
}

// Allocates the buffers bufferization creates. A VTCM buffer of HMX tiles
// (a packed grid or a read-out tile: f16 with the [16, 32, 2] tile suffix) is
// addressed by HMX instructions, so it gets the HMX base alignment here, where
// it is created. Everything else gets bufferization's default allocation.
mlir::FailureOr<mlir::Value> allocationFn(mlir::OpBuilder &builder,
                                          mlir::Location loc,
                                          mlir::MemRefType type,
                                          mlir::ValueRange dynamicSizes,
                                          unsigned alignment) {
  if (auto storage = type.getMemorySpace();
      storage && mlir::isa<IREE::HAL::DescriptorTypeAttr>(storage)) {
    // A HAL descriptor memory space is a runtime binding, not an allocation
    // target: allocate in the default space, as IREE's default does.
    type = mlir::MemRefType::get(type.getShape(), type.getElementType(),
                                 type.getLayout());
  }
  // Like IREE's default, other buffers get no explicit alignment, which keeps
  // the VTCM allocator's own minimum.
  bool isHmxTileBuffer = type.getMemorySpaceAsInt() == 1 &&
                         type.getElementType().isF16() &&
                         IREE::Hexagon::hasStaticHmxTileSuffix(type);
  mlir::IntegerAttr alignmentAttr =
      isHmxTileBuffer ? builder.getI64IntegerAttr(std::max<int64_t>(
                            alignment, IREE::Hexagon::kHmxAlignment))
                      : mlir::IntegerAttr();
  return mlir::memref::AllocOp::create(builder, loc, type, dynamicSizes,
                                       alignmentAttr)
      .getResult();
}

} // namespace

void addHexagonBufferizePasses(mlir::OpPassManager &funcPassManager,
                               bool enableDoubleBuffering) {
  // In order to take full advantage of hexagon's VTCM, we need to be able to
  // return allocations from within tiled loops. Their lifetime is managed by
  // the ownership-based deallocation pass below.
  mlir::iree_compiler::addIREEComprehensiveBufferizePasses(
      funcPassManager, allocationFn, memrefCopyFn,
      mlir::iree_compiler::LoopAllocationMode::CallerManagesLifetime);
  // Convert dynamic memref.alloc ops to static ones before
  // ConvertToHexagonmemPass, which only accepts fully static VTCM memrefs.
  // Remainder/partial tiles produce dynamic-sized allocs after bufferization;
  // this pass uses IntegerRangeAnalysis to find upper bounds and replaces each
  // with a static alloc + memref.subview.
  funcPassManager.addPass(createPadDynamicAllocPass());
  funcPassManager.addPass(mlir::bufferization::createBufferLoopHoistingPass());
  funcPassManager.addPass(
      mlir::bufferization::createOwnershipBasedBufferDeallocationPass());
  funcPassManager.addPass(
      mlir::bufferization::createBufferDeallocationSimplificationPass());
  funcPassManager.addPass(mlir::bufferization::createLowerDeallocationsPass());
  funcPassManager.addPass(mlir::createCanonicalizerPass());
  funcPassManager.addPass(createEraseHALDescriptorTypeFromMemRefPass());
  // Needs the buffers hoisted and deallocated, integer memory spaces for the
  // DMA ops, and the transfers still as memref.copy.
  if (enableDoubleBuffering) {
    funcPassManager.addPass(createHexagonPipelineVTCMTransfersPass(
        HexagonPipelineVTCMTransfersPassOptions{
            isHexagonDoubleBufferingOfOuterTileLoopsEnabled()}));
  }
  // ConvertToHexagonmem drops the alignment of the VTCM allocations it
  // converts; lower the ones with an explicit alignment first.
  funcPassManager.addPass(createHexagonLowerAlignedVTCMAllocsPass());
  funcPassManager.addPass(::mlir::hexagon::createConvertToHexagonmemPass());
}

} // namespace mlir::iree_compiler::hexagon::codegen
