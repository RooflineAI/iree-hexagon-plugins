// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "VTCMStaging.h"

#include "Strategies/StrategySupport.h"

#include "hexagon/CodeGen/DMAShape.h"
#include "hexagon/Common/Common.h"
#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "hexagon/dsp/rt/vtcm_allocation.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::iree_compiler::hexagon::codegen::planning {

// A tensor tile keeps the physical strides of the underlying DDR matrix.
SmallVector<int64_t>
getStagingStrides(Value value, IREE::TensorExt::DispatchTensorStoreOp store) {
  auto type = cast<RankedTensorType>(value.getType());
  auto denseStrides = [&](ArrayRef<int64_t> shape) {
    return MemRefType::get(shape, type.getElementType())
        .getStridesAndOffset()
        .first;
  };
  auto sliceStrides = [&](SmallVector<int64_t> base, ArrayRef<int64_t> steps,
                          const llvm::SmallBitVector &dropped) {
    SmallVector<int64_t> strides;
    for (auto [i, step] : llvm::enumerate(steps)) {
      if (dropped.test(i))
        continue;
      int64_t stride;
      if (ShapedType::isDynamic(base[i]) || ShapedType::isDynamic(step) ||
          llvm::MulOverflow(base[i], step, stride))
        stride = ShapedType::kDynamic;
      strides.push_back(stride);
    }
    return strides;
  };
  if (store)
    return sliceStrides(denseStrides(store.getTargetType().getShape()),
                        store.getStaticStrides(), store.getDroppedDims());
  if (auto slice = value.getDefiningOp<tensor::ExtractSliceOp>())
    return sliceStrides(getStagingStrides(slice.getSource()),
                        slice.getStaticStrides(), slice.getDroppedDims());
  if (auto load = value.getDefiningOp<IREE::TensorExt::DispatchTensorLoadOp>())
    return sliceStrides(denseStrides(load.getSourceType().getShape()),
                        load.getStaticStrides(), load.getDroppedDims());
  return denseStrides(type.getShape());
}

// A root stored directly to DDR uses the strides of the store target. A
// fused or multiply-used result may have a different staging layout.
IREE::TensorExt::DispatchTensorStoreOp getDirectStore(Value result) {
  if (!result.hasOneUse())
    return {};
  return dyn_cast<IREE::TensorExt::DispatchTensorStoreOp>(
      *result.getUsers().begin());
}

bool StagingTransfer::supportsDMA() const {
  // A copy is a DMA only if the types prove it. A copy whose DDR view
  // hexmem-cpy-to-dma must check at run time is counted as a scalar copy.
  using ::mlir::hexagon::classifyCopyToDMA;
  return (isOutput ? classifyCopyToDMA(vtcm, ddr)
                   : classifyCopyToDMA(ddr, vtcm)) ==
         ::mlir::hexagon::CopyToDMA::Always;
}

int64_t StagingTransfer::getDescriptors() const {
  if (::mlir::hexagon::isContiguousMemrefType(ddr))
    return 1;
  SmallVector<int64_t> strides;
  int64_t offset;
  int64_t rank = ddr.getRank();
  if (rank < 2 || failed(ddr.getStridesAndOffset(strides, offset)) ||
      ShapedType::isDynamic(strides[rank - 2]))
    return 1;
  // A dynamic extent is at most the buffer's, the tile size.
  SmallVector<int64_t> shape(ddr.getShape());
  for (auto [index, size] : llvm::enumerate(shape)) {
    if (!ShapedType::isDynamic(size))
      continue;
    if (buffer.getRank() != rank || buffer.isDynamicDim(index))
      return 1;
    size = buffer.getDimSize(index);
  }
  // hexmem-cpy-to-dma issues one 2-D DMA per slab of the two innermost
  // dimensions. The runtime splits a slab whose row width or stride exceeds
  // the 16-bit descriptor fields into one transfer per row, and one with more
  // rows than that field into blocks of at most 65535 rows.
  const int64_t elementBytes =
      llvm::divideCeil(ddr.getElementTypeBitWidth(), 8);
  int64_t outer = 1;
  for (int64_t size : ArrayRef(shape).drop_back(2))
    outer = saturatingMul(outer, size);
  int64_t rows = shape[rank - 2];
  int64_t width = shape[rank - 1];
  int64_t stride = strides[rank - 2];
  bool rowFits =
      width <= UINT16_MAX / elementBytes && stride <= UINT16_MAX / elementBytes;
  int64_t perSlab = rowFits ? llvm::divideCeil(rows, UINT16_MAX) : rows;
  return saturatingMul(outer, perSlab);
}

bool StagingTransfer::isStrided() const {
  return !::mlir::hexagon::isContiguousMemrefType(ddr);
}

bool StagingTransfer::isSingleDMA() const {
  return getSingleDMAShape(ddr, vtcm, buffer).has_value();
}

StagingTransfer getStagingTransfer(OpOperand &operand, AffineMap map,
                                   ArrayRef<int64_t> strides,
                                   ArrayRef<int64_t> tiles,
                                   const llvm::SmallBitVector &dynamicLoops,
                                   bool isOutput) {
  auto type = cast<RankedTensorType>(operand.get().getType());
  SmallVector<int64_t> slabShape, bufferShape;
  for (auto [index, expr] : llvm::enumerate(map.getResults())) {
    auto dim = dyn_cast<AffineDimExpr>(expr);
    if (!dim) {
      slabShape.push_back(type.getDimSize(index));
      bufferShape.push_back(type.getDimSize(index));
      continue;
    }
    unsigned pos = dim.getPosition();
    slabShape.push_back(dynamicLoops.test(pos) ? ShapedType::kDynamic
                                               : tiles[pos]);
    bufferShape.push_back(tiles[pos]);
  }
  Builder builder(type.getContext());
  auto layout =
      StridedLayoutAttr::get(type.getContext(), ShapedType::kDynamic, strides);
  Attribute vtcmSpace =
      builder.getI64IntegerAttr(::mlir::hexagon::VTCM_ADDRESS_SPACE);
  return {MemRefType::get(slabShape, type.getElementType(), layout),
          MemRefType::get(slabShape, type.getElementType(),
                          MemRefLayoutAttrInterface{}, vtcmSpace),
          isOutput,
          MemRefType::get(bufferShape, type.getElementType(),
                          MemRefLayoutAttrInterface{}, vtcmSpace)};
}

namespace {

StringRef stringifyUseKind(StagedUseKind kind) {
  switch (kind) {
  case StagedUseKind::Load:
    return "load";
  case StagedUseKind::Store:
    return "store";
  case StagedUseKind::Scratch:
    return "scratch";
  }
  llvm_unreachable("unknown use kind");
}

/// Whether `value` is read from a dispatch input, possibly through slices:
/// a dispatch tensor load or, before dispatch formation, a function argument.
bool isDispatchInput(Value value) {
  while (auto slice = value.getDefiningOp<tensor::ExtractSliceOp>())
    value = slice.getSource();
  return isa<BlockArgument>(value) ||
         value.getDefiningOp<IREE::TensorExt::DispatchTensorLoadOp>();
}

/// How `result` leaves the dispatch: through a dispatch tensor store, whose
/// strides it takes, or, before dispatch formation, a function return.
std::optional<IREE::TensorExt::DispatchTensorStoreOp> findStore(Value result) {
  std::optional<IREE::TensorExt::DispatchTensorStoreOp> found;
  for (Operation *user : result.getUsers()) {
    if (auto store = dyn_cast<IREE::TensorExt::DispatchTensorStoreOp>(user))
      return store;
    if (user->hasTrait<OpTrait::ReturnLike>())
      found = IREE::TensorExt::DispatchTensorStoreOp();
  }
  return found;
}

/// Where the tile loops double-buffer the transfers of a region.
struct StagingLoops {
  int innermostSynchronous = -1;
  int innermostLoad = -1;

  /// Records a transfer staged in `loop`, which the pipeliner can only
  /// double-buffer if it is `pipelinable`.
  void record(int loop, const StagingTransfer &transfer, bool pipelinable) {
    if (!transfer.isOutput)
      innermostLoad = std::max(innermostLoad, loop);
    if (!pipelinable) {
      innermostSynchronous = std::max(innermostSynchronous, loop);
      return;
    }
    // Dynamic strides can change the descriptor seen after bufferization.
    // Keep the second buffer then.
    if (llvm::any_of(transfer.ddr.getStridesAndOffset().first,
                     ShapedType::isDynamic))
      return;
    if (!transfer.isSingleDMA())
      innermostSynchronous = std::max(innermostSynchronous, loop);
  }

  /// The pipeliner skips a loop and its enclosing loops when a synchronous
  /// copy would remain in it.
  int64_t slots(int loop, const PlanningOptions &options) const {
    if (!options.doubleBuffering || loop < 0 || loop <= innermostSynchronous ||
        (!options.doubleBufferOuterTileLoops && loop < innermostLoad))
      return 1;
    return 2;
  }
};

} // namespace

FailureOr<SmallVector<StagedUse>>
collectStagedUses(const DispatchShape &shape) {
  SmallVector<StagedUse> uses;
  for (const OpShape &opShape : shape.operations) {
    auto op = dyn_cast<linalg::LinalgOp>(opShape.op);
    if (!op || !op.hasPureTensorSemantics())
      return failure();
    SmallVector<int64_t> bounds = op.getStaticLoopRanges();
    for (auto [loop, bound] : llvm::enumerate(bounds)) {
      if (ShapedType::isDynamic(bound))
        bound = getLoopUpperBound(op, loop).value_or(ShapedType::kDynamic);
    }
    bool rootFill = false;
    if (auto fill = dyn_cast<linalg::FillOp>(op.getOperation());
        fill && fill->hasOneUse()) {
      OpOperand &use = *fill->getUses().begin();
      rootFill = use.getOwner() == shape.root &&
                 cast<linalg::LinalgOp>(shape.root).isDpsInit(&use);
    }
    for (OpOperand &operand : op->getOpOperands()) {
      if (!isa<RankedTensorType>(operand.get().getType()))
        continue;
      StagedUse use{op,
                    &opShape,
                    &operand,
                    StagedUseKind::Scratch,
                    op.getMatchingIndexingMap(&operand),
                    {},
                    bounds};
      use.rootFill = rootFill;
      if (op.isDpsInput(&operand)) {
        if (!isDispatchInput(operand.get()))
          continue;
        use.kind = StagedUseKind::Load;
        use.strides = getStagingStrides(operand.get());
      } else if (auto store = findStore(op.getTiedOpResult(&operand))) {
        use.kind = StagedUseKind::Store;
        use.strides = getStagingStrides(operand.get(), *store);
      } else if (isDispatchInput(operand.get())) {
        use.kind = StagedUseKind::Load;
        use.strides = getStagingStrides(operand.get());
      }
      llvm::raw_string_ostream label(use.label);
      label << "op#" << opShape.ordinal << ' ' << op->getName() << " operand "
            << operand.getOperandNumber() << " (" << stringifyUseKind(use.kind)
            << ')';
      uses.push_back(std::move(use));
    }
  }
  return uses;
}

int64_t StagedBuffer::getBytes() const {
  int64_t bytes = saturatingMul(bytesPerBuffer, buffers);
  if (bytes > std::numeric_limits<int64_t>::max() -
                  HEXAGON_DSP_VTCM_MIN_ALLOCATION_BYTES)
    return bytes;
  return llvm::alignTo(bytes, HEXAGON_DSP_VTCM_MIN_ALLOCATION_BYTES);
}

int64_t StagingEstimate::totalBytes() const {
  int64_t total = 0;
  for (const StagedBuffer &buffer : buffers)
    total = saturatingAdd(total, buffer.getBytes());
  return total;
}

/// One part of the tile loop nest after peeling: the full tiles, or the
/// remainder loop of a peeled loop with the loops inside of it.
struct StagingModel::Region {
  /// The slice extent along each root loop, which sizes the buffers.
  SmallVector<int64_t> tiles;
  /// Iterations of each root loop; 1 for a loop that is not tiled.
  SmallVector<int64_t> trips;
  /// The root loops that are tile loops.
  llvm::SmallBitVector loops;
  /// The loops along which the slice extent is only known at runtime.
  llvm::SmallBitVector dynamic;
  /// The loops HexagonPipelineVTCMTransfers can double-buffer: constant
  /// bounds and at least two iterations.
  llvm::SmallBitVector pipelinable;
  bool remainder = false;
};

StagingModel::StagingModel(linalg::LinalgOp root, ArrayRef<int64_t> bounds,
                           const DispatchShape &shape,
                           SmallVector<StagedUse> uses,
                           const PlanningOptions &options, bool peelsTileLoops)
    : root(root),
      bounds(llvm::map_to_vector(bounds,
                                 [](int64_t bound) {
                                   return ShapedType::isDynamic(bound)
                                              ? kUnboundedExtent
                                              : bound;
                                 })),
      ranges(root.getStaticLoopRanges()), uses(std::move(uses)),
      options(options), peelsTileLoops(peelsTileLoops) {
  rootPosition.assign(shape.globalDimensions.size(), -1);
  for (const LocalDim &dim : getRootShape(shape).dimensions)
    rootPosition[dim.global] = dim.position;
}

StagingEstimate StagingModel::estimate(ArrayRef<int64_t> tiles) const {
  unsigned numLoops = tiles.size();
  Region main{llvm::to_vector(tiles), SmallVector<int64_t>(numLoops, 1),
              llvm::SmallBitVector(numLoops), llvm::SmallBitVector(numLoops),
              llvm::SmallBitVector(numLoops)};
  SmallVector<unsigned> peeled;
  for (unsigned p = 0; p < numLoops; ++p) {
    int64_t tile = std::max<int64_t>(tiles[p], 1);
    bool dynamicRange = ShapedType::isDynamic(ranges[p]);
    if (!dynamicRange && tile >= ranges[p])
      continue;
    main.loops.set(p);
    bool partial = dynamicRange ? tile > 1 : ranges[p] % tile != 0;
    bool peel = peelsTileLoops && partial;
    main.trips[p] = peel ? std::max<int64_t>(bounds[p] / tile, 1)
                         : llvm::divideCeil(bounds[p], tile);
    main.dynamic[p] = partial && !peel;
    // A peeled dynamic loop keeps a dynamic upper bound.
    main.pipelinable[p] = !dynamicRange && main.trips[p] >= 2;
    if (peel)
      peeled.push_back(p);
  }

  StagingEstimate estimate;
  estimate.numTiles = 0;
  estimateRegion(main, estimate);
  // Loops nested in a remainder loop are not peeled again.
  for (auto [index, p] : llvm::enumerate(peeled)) {
    Region remainder = main;
    remainder.remainder = true;
    int64_t tile = std::max<int64_t>(tiles[p], 1);
    bool dynamicRange = ShapedType::isDynamic(ranges[p]);
    remainder.tiles[p] = dynamicRange ? tile - 1 : ranges[p] % tile;
    remainder.trips[p] = 1;
    remainder.dynamic[p] = dynamicRange;
    remainder.pipelinable.reset(p);
    for (unsigned q : ArrayRef<unsigned>(peeled).drop_front(index + 1)) {
      int64_t inner = std::max<int64_t>(tiles[q], 1);
      remainder.trips[q] = llvm::divideCeil(bounds[q], inner);
      remainder.dynamic.set(q);
      remainder.pipelinable[q] =
          ShapedType::isStatic(ranges[q]) && remainder.trips[q] >= 2;
    }
    estimateRegion(remainder, estimate);
  }
  return estimate;
}

void StagingModel::estimateRegion(const Region &region,
                                  StagingEstimate &estimate) const {
  struct Transfer {
    unsigned use;
    StagingTransfer transfer;
    int loop;
    int64_t bytes;
    int64_t rows;
  };
  SmallVector<Transfer> transfers;
  StagingLoops loops;
  // Loads staged so far: the value, the VTCM type and, per slice
  // dimension, the tile loop that offsets it (-1 for none).
  SmallVector<std::tuple<Value, MemRefType, SmallVector<int>>> loaded;

  int64_t tiles = 1;
  for (int64_t trips : region.trips)
    tiles = saturatingMul(tiles, trips);
  estimate.numTiles = saturatingAdd(estimate.numTiles, tiles);

  for (auto [index, use] : llvm::enumerate(uses)) {
    if (use.dropped)
      continue;
    // The op sees the root's tile on the dimensions it shares with the root
    // and its whole extent on the others. The root's own loops map one to
    // one: unification can merge them when one value feeds several of its
    // operands, as in a matmul of a tensor with itself.
    linalg::LinalgOp op = use.op;
    const bool isRoot = op.getOperation() == static_cast<Operation *>(root);
    SmallVector<int64_t> opRanges = op.getStaticLoopRanges();
    SmallVector<int64_t> localTiles(opRanges.size());
    llvm::SmallBitVector localDynamic(opRanges.size());
    SmallVector<int> localPosition(opRanges.size(), -1);
    for (const LocalDim &dim : use.shape->dimensions) {
      int position = isRoot ? dim.position : rootPosition[dim.global];
      localPosition[dim.position] = position;
      if (position >= 0) {
        localTiles[dim.position] = region.tiles[position];
        localDynamic[dim.position] = region.dynamic[position];
      } else {
        localTiles[dim.position] = use.bounds[dim.position];
        localDynamic[dim.position] =
            ShapedType::isDynamic(opRanges[dim.position]);
      }
    }
    auto type = cast<RankedTensorType>(use.operand->get().getType());
    SmallVector<int64_t> sliceShape;
    SmallVector<int> access;
    int loop = -1;
    for (auto [result, expr] : llvm::enumerate(use.map.getResults())) {
      auto dim = dyn_cast<AffineDimExpr>(expr);
      int64_t size =
          dim ? localTiles[dim.getPosition()] : type.getDimSize(result);
      sliceShape.push_back(ShapedType::isDynamic(size) ? 1 : size);
      if (!dim) {
        access.push_back(-1);
        continue;
      }
      int position = localPosition[dim.getPosition()];
      access.push_back(position >= 0 && region.loops.test(position) ? position
                                                                    : -1);
      if (position >= 0 && region.loops.test(position))
        loop = std::max(loop, position);
    }
    // The fill of the root's accumulator is hoisted out of the tile loops
    // into a buffer of its own, unless its slice depends on a tile loop over
    // a dynamic extent. It then stays in the loop until vectorization folds
    // it into the root's reduction.
    if (use.rootFill &&
        llvm::any_of(use.map.getResults(), [&](AffineExpr expr) {
          auto dim = dyn_cast<AffineDimExpr>(expr);
          int position = dim ? localPosition[dim.getPosition()] : -1;
          return position >= 0 && region.loops.test(position) &&
                 ShapedType::isDynamic(ranges[position]);
        }))
      continue;
    int64_t elements = 1;
    for (int64_t size : sliceShape)
      elements = saturatingMul(elements, size);
    int64_t rows = sliceShape.empty() || sliceShape.back() == 0
                       ? 1
                       : elements / sliceShape.back();
    int64_t bytes =
        saturatingMul(elements, *::mlir::hexagon::getElementSizeInBytes(type));
    if (use.kind == StagedUseKind::Scratch) {
      estimate.buffers.push_back({static_cast<int>(index), use.label, bytes,
                                  use.fixedBuffers.value_or(1), loop,
                                  region.remainder});
      continue;
    }
    StagingTransfer transfer =
        getStagingTransfer(*use.operand, use.map, use.strides, localTiles,
                           localDynamic, use.kind == StagedUseKind::Store);
    // Slices of one input that the ops read alike are staged once: the same
    // value along the same root loops, not just slices of the same shape.
    if (use.kind == StagedUseKind::Load) {
      auto key = std::make_tuple(use.operand->get(), transfer.vtcm, access);
      if (llvm::is_contained(loaded, key))
        continue;
      loaded.push_back(std::move(key));
    }
    if (loop >= 0)
      loops.record(loop, transfer, region.pipelinable.test(loop));
    transfers.push_back(
        {static_cast<unsigned>(index), transfer, loop, bytes, rows});
  }

  for (const Transfer &t : transfers) {
    const StagedUse &use = uses[t.use];
    int64_t slots = loops.slots(t.loop, options);
    CopyKind kind = CopyKind::Scalar;
    if (slots == 2)
      kind = CopyKind::AsyncDMA;
    else if (t.transfer.supportsDMA())
      kind = CopyKind::DMA;
    int64_t descriptors = 0;
    bool strided = false;
    if (kind != CopyKind::Scalar) {
      // A double-buffered copy is a single DMA; a synchronous one is what
      // hexmem-cpy-to-dma issues.
      descriptors =
          kind == CopyKind::AsyncDMA ? 1 : t.transfer.getDescriptors();
      strided = t.transfer.isStrided();
    }
    int64_t executions = 1;
    for (int position = 0; position <= t.loop; ++position)
      executions = saturatingMul(executions, region.trips[position]);
    estimate.copies.push_back({t.use, kind, t.bytes, t.rows, strided,
                               descriptors, executions, t.transfer.ddr});
    estimate.buffers.push_back({static_cast<int>(t.use), use.label, t.bytes,
                                use.fixedBuffers.value_or(slots), t.loop,
                                region.remainder});
  }
}

void warnScalarCopies(linalg::LinalgOp root, ArrayRef<int64_t> tiles,
                      const StagingModel &model,
                      const StagingEstimate &estimate, int64_t budget) {
  auto scalar = llvm::make_filter_range(estimate.copies, [](const auto &copy) {
    return copy.kind == CopyKind::Scalar;
  });
  if (scalar.empty())
    return;
  auto diag = root.emitWarning() << "no all-DMA VTCM staging tile; selected [";
  llvm::interleaveComma(tiles, diag);
  diag << "] with budget " << budget << " bytes";
  for (const StagedCopy &copy : scalar)
    diag << "; " << model.getUse(copy.use).label << " DDR slab " << copy.ddr;
  diag << "; a copy is a DMA if its types prove that its DDR side is rows "
          "with unit innermost stride; other copies are scalar copies on the "
          "DSP, or DMAs after a run-time check";
}

} // namespace mlir::iree_compiler::hexagon::codegen::planning
