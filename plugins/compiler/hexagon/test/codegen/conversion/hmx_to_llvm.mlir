// This file checks the conversion of bufferized HMX operations to calls into the
// native DSP kernels: buffers are passed as pointers to their first element,
// sizes and strides as i32, and the accumulator value is erased. The inputs
// first go through the HMX runtime ABI verification, as in the pipeline.
// The conversion uses the production Hexagon data layout: 32-bit pointers and
// therefore a 32-bit index. Functions that allocate VTCM are dispatch entry
// points, since VTCM is allocated from the dispatch's partition; they read their
// dynamic values from push constants.
// RUN: iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-verify-hmx-runtime-abi,iree-hexagon-convert-to-llvm{target-data-layout=e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048},canonicalize,cse)' \
// RUN:   %s | FileCheck %s

// RUN: iree-opt --split-input-file --iree-hexagon-convert-to-llvm %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WARN
// WARN: staging copy in non_dma_staging from 'memref<4x32x128xf16, strided<[131072, 128, 1]>>' to 'memref<4x32x128xf16, 1>' falls back to scalar memrefCopy on the DSP

// The pack and unpack calls go to the batch kernels and take (dest, src,
// batch_count, dest_batch_stride, src_batch_stride, stride, actual_rows,
// actual_cols, row_tiles, col_tiles, flags | mode): tile counts from the padded
// grid, actual dims from the (possibly ragged) row-major buffer. An unbatched
// op is one batch with zero batch strides.
// The operands in this focused unit test are function arguments and therefore
// have no allocation provenance. These assumptions model the alignment
// guarantees that allocations carry in the full lowering pipeline.
// CHECK-LABEL: llvm.func internal @lower_layout_ops(
// CHECK-SAME:    %{{[^:]+}}: !llvm.ptr, %[[SRC_BASE:[^:]+]]: !llvm.ptr, %[[SRC_OFFSET:[^:]+]]: i32,
// CHECK-DAG:     %[[C16:.+]] = llvm.mlir.constant(16 : i32) : i32
// CHECK-DAG:     %[[C0:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-DAG:     %[[C1:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-DAG:     %[[C32:.+]] = llvm.mlir.constant(32 : i32) : i32
// CHECK-DAG:     %[[C512:.+]] = llvm.mlir.constant(512 : i32) : i32
// CHECK:         %[[SRC:.+]] = llvm.getelementptr %[[SRC_BASE]][%[[SRC_OFFSET]]] : (!llvm.ptr, i32) -> !llvm.ptr, f16
// CHECK:         %[[DST:.+]] = llvm.getelementptr %{{.+}}[%{{.+}}] : (!llvm.ptr, i32) -> !llvm.ptr, f32
// CHECK:         llvm.call @iree_hexagon_hmx_pack_f16(%{{.+}}, %[[SRC]], %[[C1]], %[[C0]], %[[C0]], %[[C512]], %[[C32]], %[[C512]], %[[C1]], %[[C16]], %[[C0]]) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
// CHECK:         llvm.call @iree_hexagon_hmx_unpack_f16_to_f32(%[[DST]], %{{.+}}, %[[C1]], %[[C0]], %[[C0]], %[[C512]], %[[C32]], %[[C32]], %[[C1]], %[[C1]], %[[C0]]) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
// CHECK-NOT:     llvm.ptrtoint
func.func private @lower_layout_ops(
    %src: memref<32x512xf16, strided<[512, 1], offset: ?>, 1>,
    %packed: memref<1x16x16x32x2xf16, 1>,
    %acc: memref<16x32x2xf16, 1>,
    %dst: memref<32x32xf32, strided<[512, 1], offset: ?>, 1>) {
  %src_aligned = memref.assume_alignment %src, 128 : memref<32x512xf16, strided<[512, 1], offset: ?>, 1>
  %packed_aligned = memref.assume_alignment %packed, 2048 : memref<1x16x16x32x2xf16, 1>
  %acc_aligned = memref.assume_alignment %acc, 2048 : memref<16x32x2xf16, 1>
  %dst_aligned = memref.assume_alignment %dst, 128 : memref<32x32xf32, strided<[512, 1], offset: ?>, 1>
  iree_hexagon.hmx.pack ins(%src_aligned : memref<32x512xf16, strided<[512, 1], offset: ?>, 1>)
      outs(%packed_aligned : memref<1x16x16x32x2xf16, 1>) <dim = 0>
  iree_hexagon.hmx.unpack ins(%acc_aligned : memref<16x32x2xf16, 1>)
      outs(%dst_aligned : memref<32x32xf32, strided<[512, 1], offset: ?>, 1>) <mode = accumulate>
  return
}

// -----

// This mirrors the normal pipeline: alignment comes from the allocations and
// the dynamically selected 32x32 tile, without memref.assume_alignment.
// CHECK-LABEL: llvm.func @lower_aligned_tiled_unpack(
// CHECK:         llvm.call @iree_hexagon_hmx_unpack_f16_to_f32(%{{.+}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
#pipeline_layout = #hal.pipeline.layout<constants = 2, bindings = []>
func.func @lower_aligned_tiled_unpack() {
  %row_tile = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : index
  %col_tile = hal.interface.constant.load layout(#pipeline_layout) ordinal(1) : index
  %c32 = arith.constant 32 : index
  %row = arith.muli %row_tile, %c32 : index
  %col = arith.muli %col_tile, %c32 : index
  %acc_grid = hexagonmem.alloc() <alignment = 2048> : memref<16x16x16x32x2xf16, 1>
  %dst = hexagonmem.alloc() : memref<512x512xf32, 1>
  %acc_tile = memref.subview %acc_grid[%row_tile, %col_tile, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1]
      : memref<16x16x16x32x2xf16, 1> to memref<16x32x2xf16, strided<[64, 2, 1], offset: ?>, 1>
  %dst_tile = memref.subview %dst[%row, %col] [32, 32] [1, 1]
      : memref<512x512xf32, 1> to memref<32x32xf32, strided<[512, 1], offset: ?>, 1>
  iree_hexagon.hmx.unpack ins(%acc_tile : memref<16x32x2xf16, strided<[64, 2, 1], offset: ?>, 1>)
      outs(%dst_tile : memref<32x32xf32, strided<[512, 1], offset: ?>, 1>)
      <mode = accumulate>
  return
}

// -----

// Value-bounds analysis proves that the dynamic logical source occupies at
// most the statically allocated 2x2 physical grid.
// CHECK-LABEL: llvm.func @lower_bounded_dynamic_pack(
// CHECK:         %[[REQUESTED:.+]] = llvm.load %{{.+}} : !llvm.ptr -> i32
// CHECK:         %[[ROWS:.+]] = llvm.intr.smin(%[[REQUESTED]], %{{.+}}) : (i32, i32) -> i32
// CHECK-NOT:     llvm.trunc
// CHECK:         llvm.call @iree_hexagon_hmx_pack_f16(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[ROWS]], %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
#pipeline_layout = #hal.pipeline.layout<constants = 2, bindings = []>
func.func @lower_bounded_dynamic_pack() {
  %requested_rows = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : index
  %rows = affine.min affine_map<(d0) -> (d0, 64)>(%requested_rows)
  %source_storage = hexagonmem.alloc() : memref<64x64xf16, 1>
  %source = memref.subview %source_storage[0, 0] [%rows, 64] [1, 1]
      : memref<64x64xf16, 1>
      to memref<?x64xf16, strided<[64, 1]>, 1>
  %packed = hexagonmem.alloc() <alignment = 2048>
      : memref<2x2x16x32x2xf16, 1>
  iree_hexagon.hmx.pack ins(%source : memref<?x64xf16, strided<[64, 1]>, 1>)
      outs(%packed : memref<2x2x16x32x2xf16, 1>) <dim = 0>
  return
}

// -----

// A dynamic boundary tile remains legal for rank-3 unpack when its extent is
// provably no larger than the one 32x32 physical tile.
// CHECK-LABEL: llvm.func @lower_bounded_dynamic_rank3_unpack(
// CHECK:         llvm.call @iree_hexagon_hmx_unpack_f16_to_f32(%{{.+}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
#pipeline_layout = #hal.pipeline.layout<constants = 2, bindings = []>
func.func @lower_bounded_dynamic_rank3_unpack() {
  %requested_cols = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : index
  %cols = affine.min affine_map<(d0) -> (d0, 32)>(%requested_cols)
  %source = hexagonmem.alloc() <alignment = 2048>
      : memref<16x32x2xf16, 1>
  %dest_storage = hexagonmem.alloc() : memref<32x32xf32, 1>
  %dest = memref.subview %dest_storage[0, 0] [32, %cols] [1, 1]
      : memref<32x32xf32, 1>
      to memref<32x?xf32, strided<[32, 1]>, 1>
  iree_hexagon.hmx.unpack ins(%source : memref<16x32x2xf16, 1>)
      outs(%dest : memref<32x?xf32, strided<[32, 1]>, 1>) <mode = accumulate>
  return
}

// -----

// A transpose-b operand pack (`dim = 1`, source stored N x K) sets the
// transposed-source flag (1): the kernel fuses the 32x32 transpose into the
// pack. Rows are the interleaved axis, K = source dim 1, and columns N = source
// dim 0; the tile counts are dest dims 0 and 1.
// CHECK-LABEL: llvm.func internal @lower_transposed_pack(
// CHECK-DAG:     %[[C0:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-DAG:     %[[C1:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-DAG:     %[[C16:.+]] = llvm.mlir.constant(16 : i32) : i32
// CHECK-DAG:     %[[C32:.+]] = llvm.mlir.constant(32 : i32) : i32
// CHECK-DAG:     %[[C512:.+]] = llvm.mlir.constant(512 : i32) : i32
// CHECK:         llvm.call @iree_hexagon_hmx_pack_f16(%{{.+}}, %{{.+}}, %[[C1]], %[[C0]], %[[C0]], %[[C512]], %[[C512]], %[[C32]], %[[C16]], %[[C1]], %[[C1]]) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
func.func private @lower_transposed_pack(
    %src: memref<32x512xf16, strided<[512, 1], offset: ?>, 1>,
    %packed: memref<16x1x16x32x2xf16, 1>) {
  %src_aligned = memref.assume_alignment %src, 128 : memref<32x512xf16, strided<[512, 1], offset: ?>, 1>
  %packed_aligned = memref.assume_alignment %packed, 2048 : memref<16x1x16x32x2xf16, 1>
  iree_hexagon.hmx.pack ins(%src_aligned : memref<32x512xf16, strided<[512, 1], offset: ?>, 1>)
      outs(%packed_aligned : memref<16x1x16x32x2xf16, 1>) <dim = 1>
  return
}

// -----

// An f16 output matmul unpacks into an f16 destination: the accumulator read-out
// tile is f16, so the lowering selects the non-widening runtime unpack
// (de-interleave only) instead of the f16->f32 (widen + add) variant.
// CHECK-LABEL: llvm.func internal @lower_unpack_f16_dest(
// CHECK-DAG:     %[[C0:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK:         llvm.call @iree_hexagon_hmx_unpack_f16_to_f16(%{{.+}}, %[[C0]]) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
func.func private @lower_unpack_f16_dest(
    %acc: memref<1x1x16x32x2xf16, 1>,
    %dst: memref<32x32xf16, strided<[512, 1], offset: ?>, 1>) {
  %acc_aligned = memref.assume_alignment %acc, 2048 : memref<1x1x16x32x2xf16, 1>
  %dst_aligned = memref.assume_alignment %dst, 128 : memref<32x32xf16, strided<[512, 1], offset: ?>, 1>
  iree_hexagon.hmx.unpack ins(%acc_aligned : memref<1x1x16x32x2xf16, 1>)
      outs(%dst_aligned : memref<32x32xf16, strided<[512, 1], offset: ?>, 1>)
      <mode = accumulate>
  return
}

// -----

// The rank-5 accumulator grid unpacks with a single call; the per-tile loop and
// boundary clamping live in the runtime, not in MLIR.
// CHECK-LABEL: llvm.func internal @lower_unpack_grid(
// CHECK-DAG:     %[[C96:.+]] = llvm.mlir.constant(96 : i32) : i32
// CHECK-DAG:     %[[C64:.+]] = llvm.mlir.constant(64 : i32) : i32
// CHECK-DAG:     %[[C128:.+]] = llvm.mlir.constant(128 : i32) : i32
// CHECK-DAG:     %[[C3:.+]] = llvm.mlir.constant(3 : i32) : i32
// CHECK-DAG:     %[[C2:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-DAG:     %[[C1:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-DAG:     %[[C0:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK:         llvm.call @iree_hexagon_hmx_unpack_f16_to_f32(%{{.+}}, %{{.+}}, %[[C1]], %[[C0]], %[[C0]], %[[C128]], %[[C64]], %[[C96]], %[[C2]], %[[C3]], %[[C0]]) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
// CHECK-NOT:     llvm.br
func.func private @lower_unpack_grid(
    %acc: memref<2x3x16x32x2xf16, 1>,
    %dst: memref<64x96xf32, strided<[128, 1], offset: ?>, 1>) {
  %acc_aligned = memref.assume_alignment %acc, 2048 : memref<2x3x16x32x2xf16, 1>
  %dst_aligned = memref.assume_alignment %dst, 128 : memref<64x96xf32, strided<[128, 1], offset: ?>, 1>
  iree_hexagon.hmx.unpack ins(%acc_aligned : memref<2x3x16x32x2xf16, 1>)
      outs(%dst_aligned : memref<64x96xf32, strided<[128, 1], offset: ?>, 1>)
      <mode = accumulate>
  return
}

// -----

// Three ragged source batches are packed into grids 4096 elements apart.
// CHECK-LABEL: llvm.func internal @lower_batched_pack(
// CHECK-DAG:     %[[C0:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-DAG:     %[[C2:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-DAG:     %[[C3:.+]] = llvm.mlir.constant(3 : i32) : i32
// CHECK-DAG:     %[[C33:.+]] = llvm.mlir.constant(33 : i32) : i32
// CHECK-DAG:     %[[C40:.+]] = llvm.mlir.constant(40 : i32) : i32
// CHECK-DAG:     %[[C1320:.+]] = llvm.mlir.constant(1320 : i32) : i32
// CHECK-DAG:     %[[C4096:.+]] = llvm.mlir.constant(4096 : i32) : i32
// CHECK:         llvm.call @iree_hexagon_hmx_pack_f16(%{{.+}}, %{{.+}}, %[[C3]], %[[C4096]], %[[C1320]], %[[C33]], %[[C40]], %[[C33]], %[[C2]], %[[C2]], %[[C0]]) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
func.func private @lower_batched_pack(
    %src: memref<3x40x33xf16, strided<[1320, 33, 1], offset: ?>, 1>,
    %packed: memref<3x2x2x16x32x2xf16, 1>) {
  %src_aligned = memref.assume_alignment %src, 2 : memref<3x40x33xf16, strided<[1320, 33, 1], offset: ?>, 1>
  %packed_aligned = memref.assume_alignment %packed, 2048 : memref<3x2x2x16x32x2xf16, 1>
  iree_hexagon.hmx.pack ins(%src_aligned : memref<3x40x33xf16, strided<[1320, 33, 1], offset: ?>, 1>)
      outs(%packed_aligned : memref<3x2x2x16x32x2xf16, 1>) <dim = 0>
  return
}

// -----

// A batched unpack into a ragged f32 destination at any f32 address, in
// overwrite mode (1): three batches, 33 x 33 each, with batch stride
// 1089 = 33 * 33 and read-out grids 2 * 2 tiles = 4096 elements apart.
// CHECK-LABEL: llvm.func internal @lower_batched_overwrite_unpack(
// CHECK-DAG:     %[[C1:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-DAG:     %[[C2:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-DAG:     %[[C3:.+]] = llvm.mlir.constant(3 : i32) : i32
// CHECK-DAG:     %[[C33:.+]] = llvm.mlir.constant(33 : i32) : i32
// CHECK-DAG:     %[[C1089:.+]] = llvm.mlir.constant(1089 : i32) : i32
// CHECK-DAG:     %[[C4096:.+]] = llvm.mlir.constant(4096 : i32) : i32
// CHECK:         llvm.call @iree_hexagon_hmx_unpack_f16_to_f32(%{{.+}}, %{{.+}}, %[[C3]], %[[C1089]], %[[C4096]], %[[C33]], %[[C33]], %[[C33]], %[[C2]], %[[C2]], %[[C1]]) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
func.func private @lower_batched_overwrite_unpack(
    %acc: memref<3x2x2x16x32x2xf16, 1>,
    %dst: memref<3x33x33xf32, strided<[1089, 33, 1], offset: ?>, 1>) {
  %acc_aligned = memref.assume_alignment %acc, 2048 : memref<3x2x2x16x32x2xf16, 1>
  %dst_aligned = memref.assume_alignment %dst, 4 : memref<3x33x33xf32, strided<[1089, 33, 1], offset: ?>, 1>
  iree_hexagon.hmx.unpack ins(%acc_aligned : memref<3x2x2x16x32x2xf16, 1>)
      outs(%dst_aligned : memref<3x33x33xf32, strided<[1089, 33, 1], offset: ?>, 1>)
      <mode = overwrite>
  return
}

// -----

// Overwrite (1) stores the read-out directly into an f16 destination.
// CHECK-LABEL: llvm.func internal @lower_overwrite_f16_unpack(
// CHECK-DAG:     %[[C1:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK:         llvm.call @iree_hexagon_hmx_unpack_f16_to_f16(%{{.+}}, %{{.+}}, %[[C1]], %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[C1]], %[[C1]], %[[C1]]) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> ()
func.func private @lower_overwrite_f16_unpack(
    %acc: memref<16x32x2xf16, 1>,
    %dst: memref<32x32xf16, strided<[40, 1], offset: ?>, 1>) {
  %acc_aligned = memref.assume_alignment %acc, 2048 : memref<16x32x2xf16, 1>
  %dst_aligned = memref.assume_alignment %dst, 2 : memref<32x32xf16, strided<[40, 1], offset: ?>, 1>
  iree_hexagon.hmx.unpack ins(%acc_aligned : memref<16x32x2xf16, 1>)
      outs(%dst_aligned : memref<32x32xf16, strided<[40, 1], offset: ?>, 1>)
      <mode = overwrite>
  return
}

// -----

// CHECK-LABEL: llvm.func internal @lower_acc_setup_read(
// CHECK-SAME:    %{{[^:]+}}: !llvm.ptr, %[[CONFIG:[^:]+]]: !llvm.ptr,
// CHECK:         %[[ZERO:.+]] = llvm.mlir.constant(0 : i32)
// CHECK:         llvm.call @iree_hexagon_hmx_acc_setup_read_f16(%[[CONFIG]], %[[ZERO]]) : (!llvm.ptr, i32) -> ()
func.func private @lower_acc_setup_read(%config: memref<256xi8, 1>) {
  %aligned = memref.assume_alignment %config, 2048 : memref<256xi8, 1>
  iree_hexagon.hmx.acc.setup_read %aligned : memref<256xi8, 1>
  return
}

// -----

// CHECK-LABEL: llvm.func internal @lower_acc_setup_bias(
// CHECK-SAME:    %{{[^:]+}}: !llvm.ptr, %[[CONFIG:[^:]+]]: !llvm.ptr,
// CHECK:         %[[BITS:.+]] = llvm.mlir.constant(51456 : i32)
// CHECK:         llvm.call @iree_hexagon_hmx_acc_setup_read_f16(%[[CONFIG]], %[[BITS]]) : (!llvm.ptr, i32) -> ()
func.func private @lower_acc_setup_bias(%config: memref<256xi8, 1>) {
  %aligned = memref.assume_alignment %config, 2048 : memref<256xi8, 1>
  iree_hexagon.hmx.acc.setup_read %aligned <bias = -10.0> : memref<256xi8, 1>
  return
}

// -----

// CHECK-LABEL: llvm.func internal @lower_direct_single_mma(
// CHECK:         llvm.call @iree_hexagon_hmx_acc_clear_f16() : () -> ()
// CHECK:         llvm.call @iree_hexagon_hmx_mma_f16(%{{.+}}, %{{.+}}) : (!llvm.ptr, !llvm.ptr) -> ()
// CHECK:         llvm.call @iree_hexagon_hmx_acc_read_f16(%{{.+}}) : (!llvm.ptr) -> ()
func.func private @lower_direct_single_mma(
    %lhs: memref<1x1x16x32x2xf16, 1>,
    %rhs: memref<1x1x16x32x2xf16, 1>,
    %dst: memref<16x32x2xf16, 1>) {
  %lhs_aligned = memref.assume_alignment %lhs, 2048 : memref<1x1x16x32x2xf16, 1>
  %rhs_aligned = memref.assume_alignment %rhs, 2048 : memref<1x1x16x32x2xf16, 1>
  %dst_aligned = memref.assume_alignment %dst, 2048 : memref<16x32x2xf16, 1>
  %acc0 = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<32x32xf32>
  %lhs_tile = memref.subview %lhs_aligned[0, 0, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1]
      : memref<1x1x16x32x2xf16, 1> to memref<1x1x16x32x2xf16, strided<[1024, 1024, 64, 2, 1]>, 1>
  %rhs_tile = memref.subview %rhs_aligned[0, 0, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1]
      : memref<1x1x16x32x2xf16, 1> to memref<1x1x16x32x2xf16, strided<[1024, 1024, 64, 2, 1]>, 1>
  %acc1 = iree_hexagon.hmx.mma %lhs_tile, %rhs_tile, %acc0
      : memref<1x1x16x32x2xf16, strided<[1024, 1024, 64, 2, 1]>, 1>,
        memref<1x1x16x32x2xf16, strided<[1024, 1024, 64, 2, 1]>, 1>,
        !iree_hexagon.hmx.acc<32x32xf32> -> !iree_hexagon.hmx.acc<32x32xf32>
  iree_hexagon.hmx.acc.read %acc1, %dst_aligned : !iree_hexagon.hmx.acc<32x32xf32>, memref<16x32x2xf16, 1>
  return
}

// -----

// The accumulator carried through the loop has no runtime value, so the block
// arguments that carried it are dropped.
// CHECK-LABEL: llvm.func internal @lower_acc_loop(
// CHECK:         llvm.call @iree_hexagon_hmx_acc_clear_f16() : () -> ()
// CHECK:         llvm.br ^[[LOOP:bb[0-9]+]](%{{.+}} : i32)
// CHECK:       ^[[LOOP]](%{{.+}}: i32):
// CHECK:         llvm.cond_br %{{.+}}, ^[[BODY:bb[0-9]+]], ^[[EXIT:bb[0-9]+]]{{$}}
// CHECK:       ^[[BODY]]:
// CHECK:         llvm.call @iree_hexagon_hmx_mma_f16(%{{.+}}, %{{.+}}) : (!llvm.ptr, !llvm.ptr) -> ()
// CHECK:         llvm.call @iree_hexagon_hmx_mma_f16(%{{.+}}, %{{.+}}) : (!llvm.ptr, !llvm.ptr) -> ()
// CHECK:         llvm.br ^[[LOOP]](%{{.+}} : i32)
// CHECK:       ^[[EXIT]]:
// CHECK:         llvm.call @iree_hexagon_hmx_acc_read_f16(%{{.+}}) : (!llvm.ptr) -> ()
func.func private @lower_acc_loop(
    %lhs: memref<1x16x16x32x2xf16, 1>,
    %rhs: memref<16x1x16x32x2xf16, 1>,
    %dst: memref<16x32x2xf16, 1>) {
  %lhs_aligned = memref.assume_alignment %lhs, 2048 : memref<1x16x16x32x2xf16, 1>
  %rhs_aligned = memref.assume_alignment %rhs, 2048 : memref<16x1x16x32x2xf16, 1>
  %dst_aligned = memref.assume_alignment %dst, 2048 : memref<16x32x2xf16, 1>
  %c0 = arith.constant 0 : index
  %c512 = arith.constant 512 : index
  %c32 = arith.constant 32 : index
  %acc0 = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<32x32xf32>
  cf.br ^loop(%c0, %acc0 : index, !iree_hexagon.hmx.acc<32x32xf32>)
^loop(%k: index, %iter: !iree_hexagon.hmx.acc<32x32xf32>):
  %continue = arith.cmpi slt, %k, %c512 : index
  cf.cond_br %continue, ^body, ^exit(%iter : !iree_hexagon.hmx.acc<32x32xf32>)
^body:
    %kt = arith.divui %k, %c32 : index
    %lhs_tile = memref.subview %lhs_aligned[0, %kt, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1]
        : memref<1x16x16x32x2xf16, 1> to memref<1x1x16x32x2xf16, strided<[16384, 1024, 64, 2, 1], offset: ?>, 1>
    %rhs_tile = memref.subview %rhs_aligned[%kt, 0, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1]
        : memref<16x1x16x32x2xf16, 1> to memref<1x1x16x32x2xf16, strided<[1024, 1024, 64, 2, 1], offset: ?>, 1>
    %next0 = iree_hexagon.hmx.mma %lhs_tile, %rhs_tile, %iter
        : memref<1x1x16x32x2xf16, strided<[16384, 1024, 64, 2, 1], offset: ?>, 1>,
          memref<1x1x16x32x2xf16, strided<[1024, 1024, 64, 2, 1], offset: ?>, 1>,
          !iree_hexagon.hmx.acc<32x32xf32> -> !iree_hexagon.hmx.acc<32x32xf32>
    %next1 = iree_hexagon.hmx.mma %lhs_tile, %rhs_tile, %next0
        : memref<1x1x16x32x2xf16, strided<[16384, 1024, 64, 2, 1], offset: ?>, 1>,
          memref<1x1x16x32x2xf16, strided<[1024, 1024, 64, 2, 1], offset: ?>, 1>,
          !iree_hexagon.hmx.acc<32x32xf32> -> !iree_hexagon.hmx.acc<32x32xf32>
    %next_k = arith.addi %k, %c32 : index
    cf.br ^loop(%next_k, %next1 : index, !iree_hexagon.hmx.acc<32x32xf32>)
^exit(%acc: !iree_hexagon.hmx.acc<32x32xf32>):
  iree_hexagon.hmx.acc.read %acc, %dst_aligned : !iree_hexagon.hmx.acc<32x32xf32>, memref<16x32x2xf16, 1>
  return
}

// -----

// CHECK-LABEL: llvm.func internal @lower_first_function()
// CHECK:         llvm.call @iree_hexagon_hmx_acc_clear_f16() : () -> ()
func.func private @lower_first_function() {
  %acc = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<32x32xf32>
  return
}

// CHECK-LABEL: llvm.func internal @lower_second_function()
// CHECK:         llvm.call @iree_hexagon_hmx_acc_clear_f16() : () -> ()
func.func private @lower_second_function() {
  %acc = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<32x32xf32>
  return
}

// -----

// CHECK-LABEL: llvm.func internal @non_dma_staging(
// CHECK: llvm.call @hexagon_runtime_memref_copy
func.func private @non_dma_staging(
    %src: memref<4x32x128xf16, strided<[131072, 128, 1]>>,
    %dst: memref<4x32x128xf16, 1>) {
  hexagonmem.copy %src, %dst : memref<4x32x128xf16, strided<[131072, 128, 1]>> to memref<4x32x128xf16, 1>
  return
}

// -----

// CHECK-LABEL: llvm.func internal @lower_in_place_tile(
// CHECK-DAG: %[[M:[a-z0-9_]+]] = llvm.mlir.constant(17 : i32)
// CHECK-DAG: %[[N:[a-z0-9_]+]] = llvm.mlir.constant(31 : i32)
// CHECK-DAG: %[[NORMAL:[a-z0-9_]+]] = llvm.mlir.constant(0 : i32)
// CHECK: llvm.call @iree_hexagon_hmx_pack_grid_in_place_f16(%[[BASE:[a-z0-9_]+]], %[[M]], %[[N]], %[[NORMAL]]) : (!llvm.ptr, i32, i32, i32) -> ()
// CHECK: llvm.call @iree_hexagon_hmx_unpack_grid_in_place_f16(%[[BASE]], %[[M]], %[[N]]) : (!llvm.ptr, i32, i32) -> ()
func.func private @lower_in_place_tile(%storage: memref<1x1x16x32x2xf16, 1>) {
  %tile = memref.assume_alignment %storage, 2048 : memref<1x1x16x32x2xf16, 1>
  iree_hexagon.hmx.pack ins(%tile : memref<1x1x16x32x2xf16, 1>) <dim = 0, rows = 17, cols = 31>
  iree_hexagon.hmx.unpack ins(%tile : memref<1x1x16x32x2xf16, 1>) <mode = overwrite, cols = 31, rows = 17>
  return
}

// -----

// CHECK-LABEL: llvm.func internal @lower_in_place_grid(
// CHECK: %[[TRANSPOSE:[a-z0-9_]+]] = llvm.mlir.constant(1 : i32)
// CHECK: llvm.call @iree_hexagon_hmx_pack_grid_in_place_f16({{.*}}, %[[TRANSPOSE]])
// CHECK: llvm.call @iree_hexagon_hmx_unpack_grid_in_place_f16
// CHECK: llvm.call @iree_hexagon_hmx_pack_grid_in_place_f16({{.*}}, %[[TRANSPOSE]])
func.func private @lower_in_place_grid(%arg0: memref<2x3x16x32x2xf16, 1>, %arg1: memref<16x32x2xf16, 1>) {
  %grid = memref.assume_alignment %arg0, 2048 : memref<2x3x16x32x2xf16, 1>
  %tile = memref.assume_alignment %arg1, 2048 : memref<16x32x2xf16, 1>
  iree_hexagon.hmx.pack ins(%grid : memref<2x3x16x32x2xf16, 1>) <dim = 1, rows = 60, cols = 95>
  iree_hexagon.hmx.unpack ins(%grid : memref<2x3x16x32x2xf16, 1>) <mode = overwrite, cols = 95, rows = 60>
  iree_hexagon.hmx.pack ins(%tile : memref<16x32x2xf16, 1>) <dim = 1, rows = 32, cols = 32>
  return
}
