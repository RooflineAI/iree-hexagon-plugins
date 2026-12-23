// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Rewrites a `memref.copy` of a few whole native vectors into vector transfers.
//
// A transpose that keeps the innermost dimension is tiled into such copies: it
// only moves vectors, so vectorization folds it to a tensor slice copy. Without
// this pass they are lowered to loops over single elements.
//
// Other copies stay as they are: copies of dynamic shape, large ones, and those
// that do not fill whole vectors or have a stride in the innermost dimension.

#include "hexagon/CodeGen/Passes.h"
#include "hexagon/CodeGen/TargetConfig.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONVECTORIZECOPIESPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

// Larger copies would become vectors that do not fit into the registers.
constexpr int64_t kMaxNativeVectorsPerCopy = 4;

bool isVectorCopy(memref::CopyOp copy, int64_t nativeVectorBytes) {
  auto source = dyn_cast<MemRefType>(copy.getSource().getType());
  auto target = dyn_cast<MemRefType>(copy.getTarget().getType());
  if (!source || !target || !source.hasStaticShape() ||
      !target.hasStaticShape() || source.getRank() == 0 ||
      !source.isLastDimUnitStride() || !target.isLastDimUnitStride() ||
      !source.getElementType().isIntOrFloat())
    return false;
  const int64_t vectorBits = nativeVectorBytes * 8;
  const int64_t elementBits = source.getElementTypeBitWidth();
  const int64_t rowBits = source.getShape().back() * elementBits;
  const int64_t bits = source.getNumElements() * elementBits;
  // A zero outer extent would produce an invalid vector type.
  return bits > 0 && rowBits % vectorBits == 0 &&
         bits <= kMaxNativeVectorsPerCopy * vectorBits;
}

struct HexagonVectorizeCopiesPass final
    : public impl::HexagonVectorizeCopiesPassBase<HexagonVectorizeCopiesPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() override {
    mlir::FunctionOpInterface funcOp = getOperation();
    auto target = IREE::HAL::ExecutableTargetAttr::lookup(funcOp);
    std::optional<int64_t> vectorBytes =
        target ? getConfigNativeVectorSize(target.getConfiguration())
               : std::nullopt;
    if (!vectorBytes)
      return;
    SmallVector<memref::CopyOp> copies;
    funcOp.walk([&](memref::CopyOp copy) {
      if (isVectorCopy(copy, *vectorBytes))
        copies.push_back(copy);
    });
    IRRewriter rewriter(&getContext());
    for (memref::CopyOp copy : copies) {
      rewriter.setInsertionPoint(copy);
      if (failed(linalg::vectorizeCopy(rewriter, copy)))
        return signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::hexagon::codegen
