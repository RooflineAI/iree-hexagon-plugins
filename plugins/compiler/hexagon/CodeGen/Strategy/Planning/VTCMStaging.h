// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_PLANNING_VTCMSTAGING_H_
#define IREE_HEXAGON_CODEGEN_PLANNING_VTCMSTAGING_H_

#include "DispatchPlanTypes.h"

#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>
#include <string>

namespace mlir::iree_compiler::hexagon::codegen::planning {

/// Products and sums of extents, trips and bytes saturate at INT64_MAX: an
/// unbounded dynamic extent counts as StagingModel::kUnboundedExtent, and a
/// few of them overflow int64_t. A saturated size exceeds every budget.
inline int64_t saturatingMul(int64_t a, int64_t b) {
  int64_t product;
  if (__builtin_mul_overflow(a, b, &product))
    return std::numeric_limits<int64_t>::max();
  return product;
}
inline int64_t saturatingAdd(int64_t a, int64_t b) {
  int64_t sum;
  if (__builtin_add_overflow(a, b, &sum))
    return std::numeric_limits<int64_t>::max();
  return sum;
}

// The staging model of the VTCM tile search: for a candidate tile of the
// root's loops, the VTCM buffers HexagonVTCMTilingPass and bufferization
// allocate for the whole dispatch, and the DDR <-> VTCM copies they need.
// It follows the lowering:
//   - The dispatch is fused into the root's tile loops. A slice of a dispatch
//     input is loaded, a result stored to the dispatch is written back, and
//     every other init is a scratch buffer.
//   - A load is placed in the innermost tile loop that indexes its slice; a
//     store in the innermost one that contributes to its output.
//   - HexagonPipelineVTCMTransfers double-buffers a tile loop with constant
//     bounds and at least two iterations if every transfer in it is a single
//     DMA and no synchronous one is left inside it.
//   - In the MultiTilingExpert pipeline, HexagonPeelPass peels a tile loop
//     whose last tile is partial; its remainder loop allocates buffers of its
//     own, at the size of the remainder. Full tiles then stage static slices.
//   - A synchronous copy becomes a DMA if hexmem-cpy-to-dma lowers it (static
//     shape) or if it is a single DMA of a dynamic number of rows (see
//     HexagonPipelineVTCMTransfers). Any other is a scalar copy.

/// The physical DDR strides of a tensor tile, derived from the dispatch tensor
/// it is loaded from or, with `store`, stored to.
SmallVector<int64_t>
getStagingStrides(Value value,
                  IREE::TensorExt::DispatchTensorStoreOp store = {});

/// The dispatch tensor store of `result`, if it is stored directly to DDR.
IREE::TensorExt::DispatchTensorStoreOp getDirectStore(Value result);

/// One DDR <-> VTCM copy of a candidate tile.
///
/// Only two copy shapes of static size become DMAs: a contiguous one, and one
/// whose two innermost dimensions are strided (see canLowerCopyToDMA and
/// getSingleDMAShape). A copy strided only in an outer dimension, such as
/// a [4, 16, 4096] tile of a [16, 1024, 4096] tensor, is neither: it is
/// lowered to the scalar hexagon_runtime_memref_copy, one memcpy per row on
/// the calling thread. Splitting it into one DMA per outer index is not
/// implemented, so the search avoids such tiles instead.
struct StagingTransfer {
  /// The slice in DDR and in VTCM. Its extent along a tile loop is dynamic
  /// when the loop's last tile is partial and not peeled.
  MemRefType ddr;
  MemRefType vtcm;
  bool isOutput;
  /// The VTCM buffer the slice is a view of: static, at the tile sizes.
  MemRefType buffer;
  /// Whether a synchronous copy of the static slice is lowered to DMAs.
  bool supportsDMA() const;
  /// The descriptors of the DMA. The lowering loops over the outer
  /// dimensions when the innermost two dimensions need a strided DMA, and
  /// splits an oversize 2-D descriptor into one 1-D transfer per row.
  int64_t getDescriptors() const;
  /// Whether the DMA is strided rather than one contiguous block.
  bool isStrided() const;
  /// Whether the copy can be a single DMA, as the tile loop pipeliner and the
  /// lowering of dynamic synchronous copies require. Unlike the static
  /// lowering, it takes slices with a dynamic number of rows.
  bool isSingleDMA() const;
};

/// The transfer of `operand`, read or written through `map` with DDR
/// `strides`, for the op loop tiles `tiles`. The slice is dynamic along the
/// loops in `dynamicLoops`.
StagingTransfer getStagingTransfer(OpOperand &operand, AffineMap map,
                                   ArrayRef<int64_t> strides,
                                   ArrayRef<int64_t> tiles,
                                   const llvm::SmallBitVector &dynamicLoops,
                                   bool isOutput);

enum class StagedUseKind { Load, Store, Scratch };

/// One tensor operand of a dispatch op that takes a VTCM buffer in the tile
/// loop.
struct StagedUse {
  linalg::LinalgOp op;
  const OpShape *shape;
  OpOperand *operand;
  StagedUseKind kind;
  /// The slice of the operand in the op's loops.
  AffineMap map;
  /// DDR strides of a load or a store, in the order of the slice dimensions.
  SmallVector<int64_t> strides;
  /// The op's loop bounds: static extents, else upper bounds, else dynamic.
  SmallVector<int64_t> bounds;
  /// How the report names the buffer.
  std::string label;
  /// The number of buffers, if the lowering fixes it (HMX accumulators).
  std::optional<int64_t> fixedBuffers;
  /// Whether it is the init of a fill of the root's accumulator.
  bool rootFill = false;
  /// Whether the lowering allocates nothing for it.
  bool dropped = false;
};

/// Collects the VTCM buffers HexagonVTCMTilingPass and bufferization give the
/// dispatch: a slice of a dispatch input is loaded, a result stored to the
/// dispatch is written back, and every other init is a scratch buffer. A fill
/// feeding a reduction thus takes two: its own and the accumulator. Fails
/// for ops the model does not cover.
FailureOr<SmallVector<StagedUse>> collectStagedUses(const DispatchShape &shape);

enum class CopyKind {
  /// Double-buffered: issued for the next tile while this one computes.
  AsyncDMA,
  /// Issued and waited for.
  DMA,
  /// A scalar loop or hexagon_runtime_memref_copy.
  Scalar,
};

/// One DDR <-> VTCM copy of a staged use, repeated `executions` times.
struct StagedCopy {
  unsigned use;
  CopyKind kind;
  int64_t bytes;
  /// Rows of the slice: the product of all but its innermost dimension.
  int64_t rows;
  /// Whether the DMA is strided, row by row.
  bool strided;
  /// DMA descriptors per copy.
  int64_t descriptors;
  int64_t executions;
  MemRefType ddr;
};

/// One VTCM allocation of `buffers` slots of `bytesPerBuffer` bytes each.
/// The slots of a double-buffered transfer are one allocation.
struct StagedBuffer {
  /// The staged use, or -1 for a buffer of the HMX lowering.
  int use;
  std::string label;
  int64_t bytesPerBuffer;
  int64_t buffers;
  /// The tile loop that stages it, or -1 outside of all of them.
  int loop = -1;
  /// Whether it belongs to the remainder loop of a peeled tile loop.
  bool remainder = false;

  /// The allocated bytes, aligned like the VTCM allocator.
  int64_t getBytes() const;
};

/// What a candidate tile costs in VTCM and in copies.
struct StagingEstimate {
  SmallVector<StagedBuffer> buffers;
  SmallVector<StagedCopy> copies;
  /// Iterations of the tile loop nest, over all of its peeled parts.
  int64_t numTiles = 1;

  int64_t totalBytes() const;
};

/// Costs candidate tiles of `root`'s loops for the dispatch `uses` belong to.
class StagingModel {
public:
  /// `bounds` sizes the root's loops (static extents, else upper bounds, else
  /// dynamic). `peelsTileLoops` tells whether the pipeline peels them.
  StagingModel(linalg::LinalgOp root, ArrayRef<int64_t> bounds,
               const DispatchShape &shape, SmallVector<StagedUse> uses,
               const PlanningOptions &options, bool peelsTileLoops);

  StagingEstimate estimate(ArrayRef<int64_t> tiles) const;
  ArrayRef<int64_t> getBounds() const { return bounds; }
  const StagedUse &getUse(unsigned index) const { return uses[index]; }

  /// A dynamic loop without an upper bound is assumed to be this long.
  static constexpr int64_t kUnboundedExtent = 1 << 16;

private:
  struct Region;
  void estimateRegion(const Region &region, StagingEstimate &estimate) const;

  linalg::LinalgOp root;
  SmallVector<int64_t> bounds;
  SmallVector<int64_t> ranges;
  SmallVector<StagedUse> uses;
  const PlanningOptions &options;
  bool peelsTileLoops;
  /// Root loop position of each global dimension, or -1.
  SmallVector<int> rootPosition;
};

/// Warns that `root` gets VTCM tile `tiles` although some of its copies are
/// scalar copies.
void warnScalarCopies(linalg::LinalgOp root, ArrayRef<int64_t> tiles,
                      const StagingModel &model,
                      const StagingEstimate &estimate, int64_t budget);

} // namespace mlir::iree_compiler::hexagon::codegen::planning

#endif // IREE_HEXAGON_CODEGEN_PLANNING_VTCMSTAGING_H_
