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
#include "iree/compiler/Codegen/Utils/EncodingUtils.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "iree/compiler/Dialect/Encoding/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"

namespace mlir::iree_compiler::IREE::Hexagon {
namespace {

using IREE::Codegen::MaterializeEncodingInfo;
using IREE::Codegen::TileSwizzle;

// B of an unbatched f16 matmul whose N and K are static multiples of 32 goes
// into the HMX tile grid; every other operand keeps its layout. The grid is
// N-major: [N/32, K/32, 16, 32, 2], tile[p, c, s] = B[2p + s, c].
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
  SmallVector<AffineMap> maps = encoding.getRootMaps();
  if (maps.size() != 3) {
    return {};
  }
  FailureOr<linalg::ContractionDimensions> cDims =
      linalg::inferContractionDims(maps);
  if (failed(cDims) || !cDims->batch.empty() || cDims->m.size() != 1 ||
      cDims->n.size() != 1 || cDims->k.size() != 1) {
    return {};
  }
  SmallVector<int64_t> sizes = encoding.getIterationSizesArray();
  int64_t n = sizes[cDims->n[0]], k = sizes[cDims->k[0]];
  if (ShapedType::isDynamic(n) || n % kHmxLogicalTileSize != 0 ||
      ShapedType::isDynamic(k) || k % kHmxLogicalTileSize != 0) {
    return {};
  }
  std::optional<unsigned> kPos = encoding.mapDimToOperandIndex(cDims->k[0]);
  std::optional<unsigned> nPos = encoding.mapDimToOperandIndex(cDims->n[0]);
  if (!kPos || !nPos || type.getRank() != 2) {
    return {};
  }
  MaterializeEncodingInfo info;
  info.outerDimsPerm = {*nPos, *kPos};
  info.innerDimsPos = {*kPos, *nPos};
  info.innerTileSizes = {kHmxLogicalTileSize, kHmxLogicalTileSize};
  TileSwizzle swizzle;
  swizzle.expandShape() = {{TileSwizzle::Dim::internal(kHmxTileRows),
                            TileSwizzle::Dim::internal(kHmxTileInterleave)},
                           {TileSwizzle::Dim::internal(kHmxTileColumns)}};
  swizzle.permutation() = {0, 2, 1};
  info.swizzle = swizzle;
  return info;
}

// Lowers a contraction whose B is packed. Standard tiling and the HMX pipeline
// need indexing maps that are projected permutations, so the packed tile
// coordinates are separate loop dimensions rather than floordiv/mod of N and
// K: N becomes (nt, nc) with n = 32 * nt + nc, and K becomes (kt, p, s) with
// k = 32 * kt + 2 * p + s. A and C are expanded to match:
//   A [M, K] -> [M, K/32, 16, 2]              (m, kt, p, s)
//   B packed [N/32, K/32, 16, 32, 2]           (nt, kt, p, nc, s)
//   C [M, N] -> [M, N/32, 32]                  (m, nt, nc)
// in whichever order A and C hold their dimensions; the result is collapsed
// back to C's type. Every other loop dimension keeps its place.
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
  FailureOr<linalg::ContractionDimensions> cDims =
      linalg::inferContractionDims(op);
  if (failed(cDims) || !op.hasPureTensorSemantics() || numInputs != 2 ||
      op.getNumDpsInits() != 1 || cDims->m.size() != 1 ||
      cDims->n.size() != 1 || cDims->k.size() != 1 || !cDims->batch.empty()) {
    return nullptr;
  }
  unsigned nDim = cDims->n.front();
  unsigned kDim = cDims->k.front();
  MLIRContext *context = builder.getContext();
  Location loc = op.getLoc();

  // The loop dimensions after expansion.
  SmallVector<SmallVector<AffineExpr>> newDims(op.getNumLoops());
  SmallVector<utils::IteratorType> iterators;
  unsigned next = 0;
  for (auto [dim, iterator] : llvm::enumerate(op.getIteratorTypesArray())) {
    int64_t count = dim == nDim ? 2 : dim == kDim ? 3 : 1;
    for (int64_t i = 0; i < count; ++i) {
      newDims[dim].push_back(getAffineDimExpr(next++, context));
      iterators.push_back(iterator);
    }
  }
  // The sizes the expanded N and K dimensions split into.
  auto groupSizes = [&](unsigned dim, int64_t extent) -> SmallVector<int64_t> {
    if (dim == nDim) {
      return {extent / kHmxLogicalTileSize, kHmxLogicalTileSize};
    }
    if (dim == kDim) {
      return {extent / kHmxLogicalTileSize, kHmxTileRows, kHmxTileInterleave};
    }
    return {extent};
  };
  // Expands `value` (A or C) along its N and K dimensions.
  auto expand = [&](Value value, AffineMap map, AffineMap &newMap,
                    SmallVector<ReassociationIndices> &reassociation) {
    auto type = cast<RankedTensorType>(value.getType());
    SmallVector<int64_t> shape;
    SmallVector<OpFoldResult> outputShape;
    SmallVector<AffineExpr> results;
    for (auto [i, expr] : llvm::enumerate(map.getResults())) {
      unsigned dim = cast<AffineDimExpr>(expr).getPosition();
      ReassociationIndices group;
      SmallVector<int64_t> sizes = groupSizes(dim, type.getDimSize(i));
      for (auto [size, newDim] : llvm::zip_equal(sizes, newDims[dim])) {
        group.push_back(shape.size());
        shape.push_back(size);
        outputShape.push_back(
            ShapedType::isDynamic(size)
                ? OpFoldResult(
                      tensor::DimOp::create(builder, loc, value, i).getResult())
                : OpFoldResult(builder.getIndexAttr(size)));
        results.push_back(newDim);
      }
      reassociation.push_back(group);
    }
    newMap = AffineMap::get(next, 0, results, context);
    return tensor::ExpandShapeOp::create(
               builder, loc,
               RankedTensorType::get(shape, type.getElementType()), value,
               reassociation, outputShape)
        .getResult();
  };

  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  if (!llvm::all_of(maps, [](AffineMap map) {
        return map.isProjectedPermutation(/*allowZeroInResults=*/false);
      })) {
    return nullptr;
  }
  AffineMap lhsMap, initMap;
  SmallVector<ReassociationIndices> lhsReassociation, initReassociation;
  Value lhs = expand(operands[0], maps[0], lhsMap, lhsReassociation);
  Value init =
      expand(operands[numInputs], maps[numInputs], initMap, initReassociation);
  // The packed B: [nt, kt, p, nc, s].
  AffineMap rhsMap =
      AffineMap::get(next, 0,
                     {newDims[nDim][0], newDims[kDim][0], newDims[kDim][1],
                      newDims[nDim][1], newDims[kDim][2]},
                     context);
  auto generic = linalg::GenericOp::create(
      builder, loc, TypeRange{init.getType()}, ValueRange{lhs, operands[1]},
      ValueRange{init}, ArrayRef<AffineMap>{lhsMap, rhsMap, initMap},
      iterators);
  builder.cloneRegionBefore(op->getRegion(0), generic.getRegion(),
                            generic.getRegion().begin());
  return tensor::CollapseShapeOp::create(builder, loc, resultTypes.front(),
                                         generic.getResult(0),
                                         initReassociation);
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
    int64_t numInputs = linalgOp.getNumDpsInputs();
    return dropEncodingAndCloneOp(builder, op,
                                  convertedOperands.take_front(numInputs),
                                  convertedOperands.drop_front(numInputs));
  }
};

struct HexagonLayoutResolver final
    : IREE::Encoding::LayoutResolverAttr::ExternalModel<HexagonLayoutResolver,
                                                        EncodingResolverAttr> {
  Attribute cloneWithSimplifiedConfig(Attribute attr, DictionaryAttr) const {
    MLIRContext *context = attr.getContext();
    return EncodingResolverAttr::get(context, DictionaryAttr::get(context));
  }
  Attribute getLayout(Attribute attr, RankedTensorType type) const {
    return EncodingResolverAttr::get(attr.getContext(),
                                     getPackedLayoutImpl(attr, type));
  }
  Attribute getUnifiedEncoding(Attribute attr,
                               ArrayRef<Attribute> encodings) const {
    // A global with several uses whose layouts disagree (e.g. a tied
    // embedding, gathered and used as the LM head's B) keeps the identity
    // layout; each packed use gets its own packed copy.
    return IREE::Encoding::IdentityAttr::get(attr.getContext());
  }
};

struct HexagonSerializableAttr final
    : IREE::Encoding::SerializableAttr::ExternalModel<HexagonSerializableAttr,
                                                      EncodingResolverAttr> {
  bool isSerialized(Attribute attr) const {
    DictionaryAttr configuration =
        cast<EncodingResolverAttr>(attr).getConfiguration();
    return configuration && configuration.contains(kEncodingInfoAttrName);
  }
  Value calculateStorageSizeInBytes(Attribute attr, Location loc,
                                    OpBuilder &builder, RankedTensorType type,
                                    ValueRange dynamicDims) const {
    return calculatePackedStorageSizeInBytesImpl(attr, loc, builder, type,
                                                 dynamicDims);
  }
};

} // namespace

void registerEncodingExternalModels(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *context, IREEHexagonDialect *) {
    EncodingResolverAttr::attachInterface<
        HexagonPackedLayoutMaterializer, HexagonLayoutMaterializer,
        HexagonLayoutResolver, HexagonSerializableAttr>(*context);
  });
}

} // namespace mlir::iree_compiler::IREE::Hexagon
