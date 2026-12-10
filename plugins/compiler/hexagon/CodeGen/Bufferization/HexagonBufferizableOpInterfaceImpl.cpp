// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/Bufferization/HexagonBufferizableOpInterfaceImpl.h"

#include "hexagon/CodeGen/IR/HexagonDialect.h"
#include "hexagon/CodeGen/IR/HexagonOps.h"

#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "mlir/Dialect/Bufferization/IR/DstBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

using namespace mlir;
using namespace mlir::bufferization;

namespace mlir::iree_compiler::IREE::Hexagon {

namespace {

// Pack destinations, unpack sources and every matmul operand are physical
// HMX tiles. Only a local allocation can be strengthened here. The runtime
// ABI verifier also checks offsets on individual views and external buffers.
static void alignTileAllocation(RewriterBase &rewriter, Value value) {
  while (Value source = getHmxMemRefViewSource(value))
    value = source;
  if (auto alloc = value.getDefiningOp<memref::AllocOp>()) {
    if (alloc.getAlignment().value_or(0) < kHmxAlignment)
      rewriter.modifyOpInPlace(alloc, [&] {
        alloc.setAlignmentAttr(rewriter.getI64IntegerAttr(kHmxAlignment));
      });
  }
}

// The single result owns its storage. The source is read during staging and
// never aliases the result, including when both reside in VTCM.
struct StagePackInterface
    : BufferizableOpInterface::ExternalModel<StagePackInterface,
                                             TensorHmxStagePackOp> {
  bool bufferizesToAllocation(Operation *, Value) const { return true; }
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const bufferization::AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const bufferization::AnalysisState &) const {
    return false;
  }
  AliasingValueList
  getAliasingValues(Operation *, OpOperand &,
                    const bufferization::AnalysisState &) const {
    return {};
  }

  FailureOr<BufferLikeType> getBufferType(Operation *op, Value,
                                          const BufferizationOptions &,
                                          const BufferizationState &,
                                          SmallVector<Value> &) const {
    return cast<BufferLikeType>(
        cast<TensorHmxStagePackOp>(op).getStorageType());
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options,
                          BufferizationState &state) const {
    auto pack = cast<TensorHmxStagePackOp>(op);
    auto src = getBuffer(rewriter, pack.getSource(), options, state);
    if (failed(src))
      return failure();
    Location loc = op->getLoc();
    auto type = pack.getStorageType();
    auto grid = memref::AllocOp::create(rewriter, loc, type);
    grid.setAlignment(kHmxAlignment);
    auto shape = pack.getSource().getType().getShape();
    auto logicalType =
        MemRefType::get(shape, type.getElementType(),
                        MemRefLayoutAttrInterface{}, type.getMemorySpace());
    Value compact = createHmxCompactView(rewriter, loc, grid, logicalType);
    memref::CopyOp::create(rewriter, loc, *src, compact);
    auto matrix = shape.take_back(2);
    bool transpose = pack.getDim() == 1;
    HmxPackInPlaceOp::create(rewriter, loc, grid, matrix[transpose],
                             matrix[!transpose], transpose);
    replaceOpWithBufferizedValues(rewriter, op, grid.getResult());
    return success();
  }
};

// Generic bufferization for tensor-level HMX ops. These ops are pure tensor
// destination-passing-style operations; bufferization materializes the matching
// side-effecting buffer op and replaces the tensor result with the init buffer.
template <typename TensorOpTy, typename BufferOpTy>
struct HmxDpsOpInterface
    : public DstBufferizableOpInterfaceExternalModel<
          HmxDpsOpInterface<TensorOpTy, BufferOpTy>, TensorOpTy> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const bufferization::AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    if (!dpsOp.isDpsInit(&opOperand)) {
      return true;
    }
    // Pack and matmul fully overwrite their destinations: a matmul's init only
    // provides storage for the read-out grid. An unpack reads its destination
    // only in accumulate mode, where the read-out is added to it.
    auto unpack = dyn_cast<TensorHmxUnpackOp>(op);
    return unpack && unpack.getMode() == HmxReadoutMode::Accumulate;
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options,
                          BufferizationState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    // Already bufferized.
    if (dpsOp.hasPureBufferSemantics()) {
      return success();
    }
    if (!dpsOp.hasPureTensorSemantics()) {
      return op->emitError() << "op does not have pure tensor semantics";
    }

    SmallVector<Value> bufferOperands;
    bufferOperands.reserve(op->getNumOperands());
    for (Value operand : op->getOperands()) {
      if (isa<TensorType>(operand.getType())) {
        FailureOr<Value> buffer = getBuffer(rewriter, operand, options, state);
        if (failed(buffer)) {
          return failure();
        }
        bufferOperands.push_back(*buffer);
      } else {
        bufferOperands.push_back(operand);
      }
    }

    if constexpr (std::is_same_v<TensorOpTy, TensorHmxMatmulOp>) {
      for (Value grid : bufferOperands)
        alignTileAllocation(rewriter, grid);
    } else if constexpr (std::is_same_v<TensorOpTy, TensorHmxPackOp>) {
      alignTileAllocation(rewriter, bufferOperands.back());
    } else {
      alignTileAllocation(rewriter, bufferOperands.front());
    }

    // The init is the last operand; the tensor result aliases its buffer.
    Value initBuffer = bufferOperands.back();

    // The buffer op has the same inherent properties (layout, mode) as the
    // tensor op. They are not in `getAttrs()`, so copy them explicitly: a
    // dropped mode would silently default to accumulate.
    OperationState newState(op->getLoc(), BufferOpTy::getOperationName());
    if constexpr (std::is_same_v<TensorOpTy, TensorHmxUnpackOp>) {
      auto unpack = cast<TensorHmxUnpackOp>(op);
      if (auto permutation = unpack.getPermutation()) {
        auto map = inversePermutation(
            AffineMap::getPermutationMap(*permutation, rewriter.getContext()));
        bufferOperands.back() = memref::TransposeOp::create(
            rewriter, op->getLoc(), initBuffer, AffineMapAttr::get(map));
      }
      HmxUnpackOp::create(rewriter, op->getLoc(), bufferOperands.front(),
                          bufferOperands.back(), unpack.getMode());
      replaceOpWithBufferizedValues(rewriter, op, initBuffer);
      return success();
    }
    newState.propertiesAttr = op->getPropertiesAsAttribute();
    newState.addOperands(bufferOperands);
    newState.addAttributes(llvm::to_vector(op->getDiscardableAttrs()));
    rewriter.create(newState);

    replaceOpWithBufferizedValues(rewriter, op, initBuffer);
    return success();
  }
};

} // namespace

void registerBufferizableOpInterfaceExternalModels(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, IREEHexagonDialect *dialect) {
    TensorHmxMatmulOp::attachInterface<
        HmxDpsOpInterface<TensorHmxMatmulOp, HmxMatmulOp>>(*ctx);
    TensorHmxStagePackOp::attachInterface<StagePackInterface>(*ctx);
    TensorHmxPackOp::attachInterface<
        HmxDpsOpInterface<TensorHmxPackOp, HmxPackOp>>(*ctx);
    TensorHmxUnpackOp::attachInterface<
        HmxDpsOpInterface<TensorHmxUnpackOp, HmxUnpackOp>>(*ctx);
  });
}

} // namespace mlir::iree_compiler::IREE::Hexagon
