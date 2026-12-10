// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/Conversion/HexagonHmxToLLVM.h"

#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "hexagon/dsp/ukernel/hmx/abi.h"

#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::iree_compiler::hexagon::codegen {

namespace {

constexpr llvm::StringLiteral kHmxAccClearFn = "iree_hexagon_hmx_acc_clear_f16";
constexpr llvm::StringLiteral kHmxAccSetupReadFn =
    "iree_hexagon_hmx_acc_setup_read_f16";
constexpr llvm::StringLiteral kHmxPackFn = "iree_hexagon_hmx_pack_f16";
constexpr llvm::StringLiteral kHmxUnpackF32Fn =
    "iree_hexagon_hmx_unpack_f16_to_f32";
constexpr llvm::StringLiteral kHmxUnpackF16Fn =
    "iree_hexagon_hmx_unpack_f16_to_f16";
constexpr llvm::StringLiteral kHmxMmaFn = "iree_hexagon_hmx_mma_f16";
constexpr llvm::StringLiteral kHmxAccReadFn = "iree_hexagon_hmx_acc_read_f16";

// Replaces `op` with a call to the void runtime kernel `name`, declaring the
// kernel on first use. The only results HMX operations have are accumulator
// values, which convert to nothing.
LogicalResult replaceWithKernelCall(ConversionPatternRewriter &rewriter,
                                    Operation *op, StringRef name,
                                    ValueRange args) {
  FailureOr<LLVM::LLVMFuncOp> fn =
      LLVM::lookupOrCreateFn(rewriter, op->getParentOfType<ModuleOp>(), name,
                             llvm::to_vector(args.getTypes()),
                             LLVM::LLVMVoidType::get(rewriter.getContext()));
  if (failed(fn)) {
    return rewriter.notifyMatchFailure(op, "incompatible kernel declaration");
  }
  LLVM::CallOp::create(rewriter, op->getLoc(), *fn, args);
  rewriter.replaceOpWithMultiple(
      op, SmallVector<SmallVector<Value>>(op->getNumResults()));
  return success();
}

// The kernels take every size, count and stride as a 32-bit integer.
Value createI32(OpBuilder &builder, Location loc, int64_t value) {
  return LLVM::ConstantOp::create(builder, loc, builder.getI32Type(),
                                  builder.getI32IntegerAttr(value));
}

Value castToI32(OpBuilder &builder, Location loc, Value value) {
  if (value.getType().isInteger(32)) {
    return value;
  }
  return LLVM::TruncOp::create(builder, loc, builder.getI32Type(), value);
}

// Bundles a converted memref with its original type, from which static sizes
// and strides are read directly.
struct Buffer {
  Buffer(Value original, Value converted)
      : type(cast<MemRefType>(original.getType())), descriptor(converted) {}

  // A pointer to the first element: the aligned pointer advanced by the offset.
  Value pointer(OpBuilder &builder, Location loc,
                const LLVMTypeConverter &typeConverter) {
    return descriptor.bufferPtr(builder, loc, typeConverter, type);
  }

  Value size(OpBuilder &builder, Location loc, unsigned dim) {
    if (!type.isDynamicDim(dim)) {
      return createI32(builder, loc, type.getDimSize(dim));
    }
    return castToI32(builder, loc, descriptor.size(builder, loc, dim));
  }

  Value stride(OpBuilder &builder, Location loc, unsigned dim) {
    int64_t staticStride = type.getStridesAndOffset().first[dim];
    if (ShapedType::isStatic(staticStride)) {
      return createI32(builder, loc, staticStride);
    }
    return castToI32(builder, loc, descriptor.stride(builder, loc, dim));
  }

  MemRefType type;
  MemRefDescriptor descriptor;
};

// Both batch kernels take a batch count and two batch strides; an unbatched op
// is one batch, whose strides the kernels do not read.
struct BatchArguments {
  Value count;
  Value destStride;
  Value sourceStride;
};

BatchArguments getBatchArguments(OpBuilder &builder, Location loc,
                                 int64_t batchRank, Buffer &batched,
                                 Buffer &dest, Buffer &source) {
  if (batchRank == 0) {
    Value zero = createI32(builder, loc, 0);
    return {createI32(builder, loc, 1), zero, zero};
  }
  return {batched.size(builder, loc, 0), dest.stride(builder, loc, 0),
          source.stride(builder, loc, 0)};
}

// Calls iree_hexagon_hmx_pack_f16 with the arguments of
// IREE::Hexagon::getHmxPackKernelCall, which the runtime ABI verifier has
// checked against the kernel's contract.
struct ConvertPackOp : ConvertOpToLLVMPattern<IREE::Hexagon::HmxPackOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(IREE::Hexagon::HmxPackOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Buffer source(op.getSource(), adaptor.getSource());
    if (!op.getDest()) {
      int64_t rows = *op.getRows(), cols = *op.getCols();
      bool transpose = op.getDim() == 1;
      SmallVector<Value> args{
          source.pointer(rewriter, loc, *getTypeConverter()),
          createI32(rewriter, loc, rows), createI32(rewriter, loc, cols)};
      if (rows <= IREE_HEXAGON_HMX_TILE && cols <= IREE_HEXAGON_HMX_TILE)
        return replaceWithKernelCall(
            rewriter, op,
            transpose ? "iree_hexagon_hmx_pack_tile_transposed_in_place_f16"
                      : "iree_hexagon_hmx_pack_tile_in_place_f16",
            args);
      args.push_back(
          createI32(rewriter, loc,
                    transpose ? IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED : 0));
      return replaceWithKernelCall(
          rewriter, op, "iree_hexagon_hmx_pack_grid_in_place_f16", args);
    }
    Buffer dest(op.getDest(), adaptor.getDest());
    int64_t batchRank = source.type.getRank() - 2;
    // The kernel walks the stored rows of the source: with `dim` 1 they run
    // along the matrix's columns, and the transposed flag says so.
    int64_t dim = op.getDim();

    uint32_t flags = (dim == 1 ? IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED : 0u);
    BatchArguments batch =
        getBatchArguments(rewriter, loc, batchRank, source, dest, source);
    return replaceWithKernelCall(
        rewriter, op, kHmxPackFn,
        {dest.pointer(rewriter, loc, *getTypeConverter()),
         source.pointer(rewriter, loc, *getTypeConverter()), batch.count,
         batch.destStride, batch.sourceStride,
         source.stride(rewriter, loc, batchRank),
         source.size(rewriter, loc, batchRank + dim),
         source.size(rewriter, loc, batchRank + 1 - dim),
         dest.size(rewriter, loc, batchRank),
         dest.size(rewriter, loc, batchRank + 1),
         createI32(rewriter, loc, flags)});
  }
};

// Calls iree_hexagon_hmx_unpack_f16_to_{f32,f16}_batch with the arguments of
// IREE::Hexagon::getHmxUnpackKernelCall. The read-out is always f16; the
// destination element type picks the kernel. Tile counts come from the source
// grid (a rank-3 source is one tile), the logical rows and columns from the
// (possibly ragged) destination, of which the kernel writes only those.
struct ConvertUnpackOp : ConvertOpToLLVMPattern<IREE::Hexagon::HmxUnpackOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(IREE::Hexagon::HmxUnpackOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Buffer source(op.getSource(), adaptor.getSource());
    Buffer dest(op.getDest(), adaptor.getDest());
    int64_t batchRank = dest.type.getRank() - 2;
    bool singleTile = source.type.getRank() == IREE::Hexagon::kHmxTileRank;
    StringRef fnName =
        dest.type.getElementType().isF32() ? kHmxUnpackF32Fn : kHmxUnpackF16Fn;
    uint32_t mode = op.getMode() == IREE::Hexagon::HmxReadoutMode::Accumulate
                        ? IREE_HEXAGON_HMX_UNPACK_ACCUMULATE
                        : IREE_HEXAGON_HMX_UNPACK_OVERWRITE;
    BatchArguments batch =
        getBatchArguments(rewriter, loc, batchRank, dest, dest, source);
    return replaceWithKernelCall(
        rewriter, op, fnName,
        {dest.pointer(rewriter, loc, *getTypeConverter()),
         source.pointer(rewriter, loc, *getTypeConverter()), batch.count,
         batch.destStride, batch.sourceStride,
         dest.stride(rewriter, loc, batchRank),
         dest.size(rewriter, loc, batchRank),
         dest.size(rewriter, loc, batchRank + 1),
         singleTile ? createI32(rewriter, loc, 1)
                    : source.size(rewriter, loc, batchRank),
         singleTile ? createI32(rewriter, loc, 1)
                    : source.size(rewriter, loc, batchRank + 1),
         createI32(rewriter, loc, mode)});
  }
};

struct ConvertUnpackInPlaceOp
    : ConvertOpToLLVMPattern<IREE::Hexagon::HmxUnpackInPlaceOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(IREE::Hexagon::HmxUnpackInPlaceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Buffer tile(op.getTile(), adaptor.getTile());
    bool single = op.getRows() <= IREE_HEXAGON_HMX_TILE &&
                  op.getCols() <= IREE_HEXAGON_HMX_TILE;
    return replaceWithKernelCall(
        rewriter, op,
        single ? "iree_hexagon_hmx_unpack_tile_in_place_f16"
               : "iree_hexagon_hmx_unpack_grid_in_place_f16",
        {tile.pointer(rewriter, op.getLoc(), *getTypeConverter()),
         createI32(rewriter, op.getLoc(), op.getRows()),
         createI32(rewriter, op.getLoc(), op.getCols())});
  }
};

struct ConvertAccSetupReadOp
    : ConvertOpToLLVMPattern<IREE::Hexagon::HmxAccSetupReadOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(IREE::Hexagon::HmxAccSetupReadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Buffer config(op.getConfig(), adaptor.getConfig());
    Value ptr = config.pointer(rewriter, op.getLoc(), *getTypeConverter());
    if (FloatAttr bias = op.getBiasAttr()) {
      uint64_t bits = bias.getValue().bitcastToAPInt().getZExtValue();
      return replaceWithKernelCall(
          rewriter, op, "iree_hexagon_hmx_acc_setup_read_bias_f16",
          {ptr, createI32(rewriter, op.getLoc(), bits)});
    }
    return replaceWithKernelCall(rewriter, op, kHmxAccSetupReadFn, {ptr});
  }
};

struct ConvertAccZeroOp : ConvertOpToLLVMPattern<IREE::Hexagon::HmxAccZeroOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(IREE::Hexagon::HmxAccZeroOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    return replaceWithKernelCall(rewriter, op, kHmxAccClearFn, {});
  }
};

struct ConvertMmaOp : ConvertOpToLLVMPattern<IREE::Hexagon::HmxMmaOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(IREE::Hexagon::HmxMmaOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Buffer lhs(op.getLhs(), llvm::getSingleElement(adaptor.getLhs()));
    Buffer rhs(op.getRhs(), llvm::getSingleElement(adaptor.getRhs()));
    return replaceWithKernelCall(
        rewriter, op, kHmxMmaFn,
        {lhs.pointer(rewriter, loc, *getTypeConverter()),
         rhs.pointer(rewriter, loc, *getTypeConverter())});
  }
};

struct ConvertAccReadOp : ConvertOpToLLVMPattern<IREE::Hexagon::HmxAccReadOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(IREE::Hexagon::HmxAccReadOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Buffer dest(op.getDest(), llvm::getSingleElement(adaptor.getDest()));
    return replaceWithKernelCall(
        rewriter, op, kHmxAccReadFn,
        {dest.pointer(rewriter, op.getLoc(), *getTypeConverter())});
  }
};

} // namespace

void populateHexagonHmxToLLVMConversionPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns) {
  typeConverter.addConversion(
      [](IREE::Hexagon::HmxAccType, SmallVectorImpl<Type> &) {
        return success();
      });
  patterns.addWithLabel<ConvertUnpackInPlaceOp, ConvertPackOp, ConvertUnpackOp,
                        ConvertAccSetupReadOp, ConvertAccZeroOp, ConvertMmaOp,
                        ConvertAccReadOp>({"hexagon-hmx-to-llvm"},
                                          typeConverter);
}

} // namespace mlir::iree_compiler::hexagon::codegen
