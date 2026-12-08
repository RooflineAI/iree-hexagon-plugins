// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/Encoding/HexagonEncodingExternalModels.h"

#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "hexagon/CodeGen/IR/HexagonDialect.h"
#include "hexagon/CodeGen/IR/HmxContracts.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.h"
#include "iree/compiler/Codegen/Dialect/Codegen/Utils/Utils.h"
#include "iree/compiler/Codegen/ExternalInterfaces/Utils.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "iree/compiler/Dialect/Encoding/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"

namespace mlir::iree_compiler::IREE::Hexagon {
namespace {

using IREE::Codegen::MaterializeEncodingInfo;
using IREE::Codegen::TileSwizzle;

// B of an f16 matmul goes into HMX's grid of 32x32 tiles over N and K, each
// tile [16, 32, 2] with pairs of K interleaved, as TensorHmxPackOp lays it
// out. The grid is N-major: each column of tiles, all of K, is contiguous, so
// that any block of columns a schedule streams is one DMA transfer; the HMX
// kernels take its column stride. Only a matmul the HMX schedules take as a
// grid matmul is packed: A as [M, K], the result as [M, N], at least two rows
// (iree-v2's hexagon/scripts/library/hmx_f16.mlir leaves one to HVX), N in
// whole tiles and K in whole 16-byte rows, of any depth: those schedules take
// K in blocks, and a ragged K's last tile is padded with zeros, in B's pack
// here and in A's as the schedules pack it. A K of 48 or 80, as a YOLO
// concatenation's channels, then needs no copy of A padded to whole tiles.
// Every other operand keeps its layout.
MaterializeEncodingInfo getHmxWeightInfo(unsigned kPos, unsigned nPos) {
  MaterializeEncodingInfo info;
  info.outerDimsPerm = {nPos, kPos};
  info.innerDimsPos = {kPos, nPos};
  info.innerTileSizes = {kHmxLogicalTileSize, kHmxLogicalTileSize};
  TileSwizzle swizzle;
  swizzle.expandShape() = {{TileSwizzle::Dim::internal(kHmxTileRows),
                            TileSwizzle::Dim::internal(kHmxTileInterleave)},
                           {TileSwizzle::Dim::internal(kHmxTileColumns)}};
  swizzle.permutation() = {0, 2, 1};
  info.swizzle = swizzle;
  return info;
}

MaterializeEncodingInfo getHmxEncodingInfo(RankedTensorType type) {
  auto encoding = IREE::Encoding::getEncodingAttr(type);
  if (!encoding ||
      encoding.getOperandIndex().getInt() != IREE::Encoding::MATMUL_RHS) {
    return {};
  }
  SmallVector<Type> elementTypes = encoding.getElementTypesArray();
  if (elementTypes.size() != 3 || !elementTypes[0].isF16() ||
      !elementTypes[1].isF16() ||
      !(elementTypes[2].isF16() || elementTypes[2].isF32())) {
    return {};
  }
  MLIRContext *context = type.getContext();
  AffineExpr mDim, nDim, kDim;
  bindDims(context, mDim, nDim, kDim);
  SmallVector<AffineMap> maps = encoding.getRootMaps();
  SmallVector<int64_t> sizes = encoding.getIterationSizesArray();
  if (maps.size() != 3 || sizes.size() != 3 ||
      maps[0] != AffineMap::get(3, 0, {mDim, kDim}, context) ||
      maps[2] != AffineMap::get(3, 0, {mDim, nDim}, context)) {
    return {};
  }
  // A runtime M is fine: the schedules take row blocks of any size.
  int64_t m = sizes[0], n = sizes[1], k = sizes[2];
  if ((!ShapedType::isDynamic(m) && m < 2) || ShapedType::isDynamic(n) ||
      n % kHmxLogicalTileSize != 0 || ShapedType::isDynamic(k) || k % 8 != 0) {
    return {};
  }
  std::optional<unsigned> kPos = encoding.mapDimToOperandIndex(2);
  std::optional<unsigned> nPos = encoding.mapDimToOperandIndex(1);
  if (!kPos || !nPos) {
    return {};
  }
  return getHmxWeightInfo(*kPos, *nPos);
}

// An operand's indices, `results`, into its packed layout: the outer
// dimensions divided by their tiles, then each tile's expanded and permuted
// dimensions.
SmallVector<AffineExpr> getPackedExprs(ArrayRef<AffineExpr> results,
                                       const MaterializeEncodingInfo &info) {
  SmallVector<AffineExpr> packed;
  for (int64_t dim : info.outerDimsPerm) {
    AffineExpr expr = results[dim];
    auto *inner = llvm::find(info.innerDimsPos, dim);
    packed.push_back(inner == info.innerDimsPos.end()
                         ? expr
                         : expr.floorDiv(info.innerTileSizes[std::distance(
                               info.innerDimsPos.begin(), inner)]));
  }
  SmallVector<AffineExpr> tile;
  for (auto [dim, size, group] :
       llvm::zip_equal(info.innerDimsPos, info.innerTileSizes,
                       info.swizzle->expandShape())) {
    AffineExpr expr = results[dim];
    int64_t stride = size;
    for (auto [i, part] : llvm::enumerate(group)) {
      stride /= part.size();
      // The first part is below its size within the tile; a later one wraps
      // within the parts after it, which divide the tile.
      tile.push_back(i == 0 ? (expr % size).floorDiv(stride)
                            : expr.floorDiv(stride) % part.size());
    }
  }
  applyPermutationToVector(tile, info.swizzle->permutation());
  packed.append(tile);
  return packed;
}

// The matmul as a generic that reads B through its packed layout.
Operation *lowerContraction(OpBuilder &builder, linalg::LinalgOp op,
                            TypeRange resultTypes, ValueRange operands,
                            IREE::Encoding::LayoutMaterializerAttr layout) {
  int64_t numInputs = op.getNumDpsInputs();
  OpOperand *rhs = op.getDpsInputOperand(1);
  MaterializeEncodingInfo info = getEncodingInfoFromLayout(
      cast<RankedTensorType>(rhs->get().getType()), layout);
  if (IREE::Codegen::isIdentityLayout(info)) {
    return dropEncodingAndCloneOp(builder, op, operands.take_front(numInputs),
                                  operands.drop_front(numInputs));
  }
  if (!info.swizzle || !op.hasPureTensorSemantics()) {
    return nullptr;
  }
  AffineMap map = op.getMatchingIndexingMap(rhs);
  SmallVector<AffineExpr> packed = getPackedExprs(map.getResults(), info);
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  maps[rhs->getOperandNumber()] =
      AffineMap::get(map.getNumDims(), 0, packed, builder.getContext());
  auto generic = linalg::GenericOp::create(
      builder, op.getLoc(), resultTypes, operands.take_front(numInputs),
      operands.drop_front(numInputs), maps, op.getIteratorTypesArray());
  builder.cloneRegionBefore(op->getRegion(0), generic.getRegion(),
                            generic.getRegion().begin());
  return generic;
}

struct HexagonPackedLayoutMaterializer final
    : PackedLayoutMaterializerAttrExternalModelBase<
          HexagonPackedLayoutMaterializer, EncodingResolverAttr> {
  DictionaryAttr getConfiguration(Attribute attr) const {
    return cast<EncodingResolverAttr>(attr).getConfiguration();
  }

  MaterializeEncodingInfo getEncodingInfoImpl(Attribute attr,
                                              RankedTensorType type) const {
    return getHmxEncodingInfo(type);
  }
};

struct HexagonLayoutMaterializer final
    : EncodingLayoutMaterializerAttrExternalModelBase<HexagonLayoutMaterializer,
                                                      EncodingResolverAttr> {
  Operation *lowerOp(Attribute attr, OpBuilder &builder, Operation *op,
                     TypeRange convertedResTypes,
                     ValueRange convertedOperands) const {
    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (!linalgOp) {
      return nullptr;
    }
    auto layout = cast<IREE::Encoding::LayoutMaterializerAttr>(attr);
    if (auto fill = dyn_cast<linalg::FillOp>(op)) {
      return lowerFillOpWithResolvedLayouts(builder, fill, convertedResTypes,
                                            convertedOperands);
    }
    if (linalg::isaContractionOpInterface(linalgOp)) {
      return lowerContraction(builder, linalgOp, convertedResTypes,
                              convertedOperands, layout);
    }
    if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
      return lowerGenericOpWithResolvedLayouts(
          builder, generic, convertedResTypes, convertedOperands, layout);
    }
    // Any other operation keeps its layout, as a scaled matmul does.
    int64_t numInputs = linalgOp.getNumDpsInputs();
    return dropEncodingAndCloneOp(builder, op,
                                  convertedOperands.take_front(numInputs),
                                  convertedOperands.drop_front(numInputs));
  }
};

struct HexagonLayoutResolver final
    : IREE::Encoding::LayoutResolverAttr::ExternalModel<HexagonLayoutResolver,
                                                        EncodingResolverAttr> {
  // The layout depends on the encoding alone.
  Attribute cloneWithSimplifiedConfig(Attribute attr, DictionaryAttr) const {
    MLIRContext *context = attr.getContext();
    return EncodingResolverAttr::get(context, DictionaryAttr::get(context));
  }

  bool supportsEarlyDataTiling(Attribute) const { return true; }

  // Only weights are worth packing ahead: a dispatch already packs B into VTCM.
  bool earlyDataTilesConstantRhsOnly(Attribute) const { return true; }

  // Data tiling after dispatch creation keeps every layout.
  Attribute getLayout(Attribute attr, RankedTensorType) const {
    return IREE::Encoding::IdentityAttr::get(attr.getContext());
  }
  Attribute getUnifiedEncoding(Attribute attr, ArrayRef<Attribute>) const {
    return IREE::Encoding::IdentityAttr::get(attr.getContext());
  }
};

} // namespace

SmallVector<AffineExpr> getHmxWeightGridExprs(AffineExpr k, AffineExpr n) {
  return getPackedExprs({k, n}, getHmxWeightInfo(/*kPos=*/0, /*nPos=*/1));
}

void registerEncodingExternalModels(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *context, IREEHexagonDialect *) {
    EncodingResolverAttr::attachInterface<HexagonPackedLayoutMaterializer,
                                          HexagonLayoutMaterializer,
                                          HexagonLayoutResolver>(*context);
  });
}

} // namespace mlir::iree_compiler::IREE::Hexagon
