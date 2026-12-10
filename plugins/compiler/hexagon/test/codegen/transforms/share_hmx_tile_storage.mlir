// RUN: iree-opt --mlir-print-assume-verified --pass-pipeline='builtin.module(func.func(iree-hexagon-share-hmx-tile-storage))' %s | FileCheck %s
// RUN: iree-opt --mlir-print-assume-verified --pass-pipeline='builtin.module(func.func(iree-hexagon-share-hmx-tile-storage{include-general-grids}))' %s | FileCheck %s --check-prefix=CAPACITY

// Local aliases for ordinary VTCM memrefs: a compact logical matrix and
// one physical HMX tile (1x1 tile grid, with adjacent rows interleaved).
!rows = memref<32x32xf16, 1>
!grid = memref<1x1x16x32x2xf16, 1>

// The two staging allocations carry both views. The pack still performs its
// shuffle, and a later accumulator read writes into the output allocation.
// CHECK-LABEL: func.func @pack_and_unpack(
// CHECK: %[[AP:[a-z0-9_]+]] = memref.alloc() alignment = 2048 : memref<1x1x16x32x2xf16, 1>
// CHECK: %[[AFLAT:[a-z0-9_]+]] = memref.collapse_shape %[[AP]]
// CHECK: %[[A:[a-z0-9_]+]] = memref.expand_shape %[[AFLAT]]
// CHECK: memref.copy %arg0, %[[A]]
// CHECK: iree_hexagon.hmx.pack_in_place %[[AP]] <rows = 32, cols = 32>
// CHECK: %[[CP:[a-z0-9_]+]] = memref.alloc() alignment = 2048 : memref<1x1x16x32x2xf16, 1>
// CHECK: %[[CFLAT:[a-z0-9_]+]] = memref.collapse_shape %[[CP]]
// CHECK: %[[C:[a-z0-9_]+]] = memref.expand_shape %[[CFLAT]]
// CHECK: iree_hexagon.hmx.matmul ins(%[[AP]], %arg1 : {{.*}}) outs(%[[CP]] :
// CHECK-NOT: memref.subview %[[CP]]
// CHECK: iree_hexagon.hmx.unpack_in_place %[[CP]] <rows = 32, cols = 32>
// CHECK: memref.copy %[[C]], %arg2
func.func @pack_and_unpack(%src: !rows, %rhs: !grid, %dst: !rows) {
  %a = memref.alloc() : !rows
  memref.copy %src, %a : !rows to !rows
  %ap = memref.alloc() alignment = 2048 : !grid
  iree_hexagon.hmx.pack ins(%a : !rows) outs(%ap : !grid) <dim = 0>
  %c = memref.alloc() : !rows
  %cp = memref.alloc() alignment = 2048 : !grid
  iree_hexagon.hmx.matmul ins(%ap, %rhs : !grid, !grid) outs(%cp : !grid)
  %tile = memref.subview %cp[0, 0, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1] : !grid to memref<16x32x2xf16, strided<[64, 2, 1]>, 1>
  iree_hexagon.hmx.unpack ins(%tile : memref<16x32x2xf16, strided<[64, 2, 1]>, 1>) outs(%c : !rows) <mode = overwrite>
  memref.copy %c, %dst : !rows to !rows
  return
}

// A later reader needs the unmodified matrix.
// CHECK-LABEL: func.func @live_source(
// CHECK-NOT: memref.collapse_shape
// CHECK: return
func.func @live_source(%src: !rows, %dst: !rows) {
  %a = memref.alloc() : !rows
  memref.copy %src, %a : !rows to !rows
  %ap = memref.alloc() alignment = 2048 : !grid
  iree_hexagon.hmx.pack ins(%a : !rows) outs(%ap : !grid) <dim = 0>
  memref.copy %a, %dst : !rows to !rows
  return
}

// The RHS transpose uses another shuffle.
// CHECK-LABEL: func.func @transposed(
// CHECK: iree_hexagon.hmx.pack_in_place {{.*}}transposed
// CHECK: return
func.func @transposed(%src: !rows) {
  %a = memref.alloc() : !rows
  memref.copy %src, %a : !rows to !rows
  %ap = memref.alloc() alignment = 2048 : !grid
  iree_hexagon.hmx.pack ins(%a : !rows) outs(%ap : !grid) <dim = 1>
  return
}

// The matmul must not clobber the destination's previous value.
// CHECK-LABEL: func.func @add_to_output(
// CHECK-NOT: memref.collapse_shape
// CHECK: return
func.func @add_to_output(%a: !grid, %b: !grid, %init: !rows) {
  %c = memref.alloc() : !rows
  memref.copy %init, %c : !rows to !rows
  %cp = memref.alloc() alignment = 2048 : !grid
  iree_hexagon.hmx.matmul ins(%a, %b : !grid, !grid) outs(%cp : !grid)
  iree_hexagon.hmx.unpack ins(%cp : !grid) outs(%c : !rows) <mode = accumulate>
  return
}

// A copy outside the loop does not refresh input bytes between iterations.
// CHECK-LABEL: func.func @repeated_pack(
// CHECK-NOT: memref.collapse_shape
// CHECK: return
func.func @repeated_pack(%src: !rows, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = memref.alloc() : !rows
  memref.copy %src, %a : !rows to !rows
  scf.for %i = %c0 to %n step %c1 {
    %ap = memref.alloc() alignment = 2048 : !grid
    iree_hexagon.hmx.pack ins(%a : !rows) outs(%ap : !grid) <dim = 0>
  }
  return
}

// More than one column tile introduces cross-tile dependencies.
// CHECK-LABEL: func.func @two_tiles(
// CHECK: iree_hexagon.hmx.pack_in_place {{.*}}<rows = 32, cols = 64>
// CHECK: return
func.func @two_tiles(%src: memref<32x64xf16, 1>) {
  %a = memref.alloc() : memref<32x64xf16, 1>
  memref.copy %src, %a : memref<32x64xf16, 1> to memref<32x64xf16, 1>
  %ap = memref.alloc() alignment = 2048 : memref<1x2x16x32x2xf16, 1>
  iree_hexagon.hmx.pack ins(%a : memref<32x64xf16, 1>) outs(%ap : memref<1x2x16x32x2xf16, 1>) <dim = 0>
  return
}

// A view into an externally owned output is not available as scratch.
// CHECK-LABEL: func.func @strided_output(
// CHECK-NOT: memref.collapse_shape
// CHECK: return
func.func @strided_output(%a: !grid, %b: !grid, %c: memref<32x32xf16, strided<[2048, 1], offset: ?>, 1>) {
  %cp = memref.alloc() alignment = 2048 : !grid
  iree_hexagon.hmx.matmul ins(%a, %b : !grid, !grid) outs(%cp : !grid)
  iree_hexagon.hmx.unpack ins(%cp : !grid) outs(%c : memref<32x32xf16, strided<[2048, 1], offset: ?>, 1>) <mode = overwrite>
  return
}

// Only 961 elements are copied into an allocation with space for 1024.
// CHECK-LABEL: func.func @ragged(
// CHECK: %[[SLOT:[a-z0-9_]+]] = memref.alloc() alignment = 2048 : memref<1x1x16x32x2xf16, 1>
// CHECK: %[[F:[a-z0-9_]+]] = memref.collapse_shape %[[SLOT]]
// CHECK: %[[P:[a-z0-9_]+]] = memref.subview %[[F]][0] [961] [1]
// CHECK: %[[ROWS:[a-z0-9_]+]] = memref.expand_shape %[[P]]
// CHECK: memref.copy %arg0, %[[ROWS]]
// CHECK: iree_hexagon.hmx.pack_in_place %[[SLOT]] <rows = 31, cols = 31>
func.func @ragged(%src: memref<31x31xf16, 1>) {
  %a = memref.alloc() : memref<31x31xf16, 1>
  memref.copy %src, %a : memref<31x31xf16, 1> to memref<31x31xf16, 1>
  %ap = memref.alloc() alignment = 2048 : !grid
  iree_hexagon.hmx.pack ins(%a : memref<31x31xf16, 1>) outs(%ap : !grid) <dim = 0>
  return
}

!panel = memref<1x2x16x32x2xf16, 1>
!panelRows = memref<32x64xf16, 1>

// Two full-width readouts in a sequential loop are followed by one overwrite.
// CHECK-LABEL: func.func @loop_then_unpack(
// CHECK: scf.for
// CHECK: iree_hexagon.hmx.matmul
// CHECK: iree_hexagon.hmx.unpack_in_place {{.*}} <rows = 32, cols = 64>
func.func @loop_then_unpack(%src: !grid, %dst: !panelRows) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c = memref.alloc() : !panelRows
  %cp = memref.alloc() alignment = 2048 : !panel
  scf.for %i = %c0 to %c2 step %c1 {
    %tile = memref.subview %cp[0, %i, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1] : !panel to memref<1x1x16x32x2xf16, strided<[2048,1024,64,2,1], offset: ?>, 1>
    iree_hexagon.hmx.matmul ins(%src, %src : !grid, !grid) outs(%tile : memref<1x1x16x32x2xf16, strided<[2048,1024,64,2,1], offset: ?>, 1>)
  }
  iree_hexagon.hmx.unpack ins(%cp : !panel) outs(%c : !panelRows) <mode = overwrite>
  memref.copy %c, %dst : !panelRows to !panelRows
  return
}

// A later reader through a packed subview must still see packed tile order.
// CHECK-LABEL: func.func @escaping_grid(
// CHECK-NOT: hmx.unpack_in_place
// CHECK: return
func.func @escaping_grid(%src: !panel, %out: !panelRows, %keep: !grid) {
  %c = memref.alloc() : !panelRows
  %cp = memref.alloc() alignment = 2048 : !panel
  %a = memref.alloc() alignment = 2048 : !grid
  iree_hexagon.hmx.matmul ins(%a, %src : !grid, !panel) outs(%cp : !panel)
  iree_hexagon.hmx.unpack ins(%cp : !panel) outs(%c : !panelRows) <mode = overwrite>
  %tile = memref.subview %cp[0, 0, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1] : !panel to memref<1x1x16x32x2xf16, strided<[2048,1024,64,2,1]>, 1>
  memref.copy %tile, %keep : memref<1x1x16x32x2xf16, strided<[2048,1024,64,2,1]>, 1> to !grid
  memref.copy %c, %out : !panelRows to !panelRows
  return
}

// CHECK-LABEL: func.func @general_grid(
// CHECK: iree_hexagon.hmx.pack ins
// CAPACITY-LABEL: func.func @general_grid(
// CAPACITY: iree_hexagon.hmx.pack_in_place {{.*}} <rows = 65, cols = 97>
func.func @general_grid(%src: memref<65x97xf16, 1>) {
  %a = memref.alloc() : memref<65x97xf16, 1>
  memref.copy %src, %a : memref<65x97xf16, 1> to memref<65x97xf16, 1>
  %ap = memref.alloc() alignment = 2048 : memref<3x4x16x32x2xf16, 1>
  iree_hexagon.hmx.pack ins(%a : memref<65x97xf16, 1>) outs(%ap : memref<3x4x16x32x2xf16, 1>) <dim = 0>
  return
}

// A parallel region may own an independent execution context. The buffer
// proof only follows consumers inside synchronous sequential scf.for nests.
// CHECK-LABEL: func.func @parallel_consumer(
// CHECK: iree_hexagon.hmx.pack ins
// CAPACITY-LABEL: func.func @parallel_consumer(
// CAPACITY: iree_hexagon.hmx.pack ins
func.func @parallel_consumer(%src: !rows, %rhs: !grid) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = memref.alloc() : !rows
  memref.copy %src, %a : !rows to !rows
  %ap = memref.alloc() alignment = 2048 : !grid
  iree_hexagon.hmx.pack ins(%a : !rows) outs(%ap : !grid) <dim = 0>
  scf.parallel (%i) = (%c0) to (%c1) step (%c1) {
    %out = memref.alloc() alignment = 2048 : !grid
    iree_hexagon.hmx.matmul ins(%ap, %rhs : !grid, !grid) outs(%out : !grid)
    scf.reduce
  }
  return
}
