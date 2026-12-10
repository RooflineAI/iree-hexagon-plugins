// RUN: iree-opt --mlir-print-assume-verified --pass-pipeline='builtin.module(func.func(iree-hexagon-share-hmx-tile-storage))' %s | FileCheck %s
// Local aliases for ordinary VTCM memrefs: a compact logical matrix and
// one physical HMX tile (1x1 tile grid, with adjacent rows interleaved).
!rows = memref<32x32xf16, 1>
!grid = memref<1x1x16x32x2xf16, 1>

// Once tensor input staging has been lowered, this pass only shares the
// accumulator readout and the compact overwrite destination.
// CHECK-LABEL: func.func @pack_and_unpack(
// CHECK: iree_hexagon.hmx.pack ins
// CHECK: %[[CP:[a-z0-9_]+]] = memref.alloc() alignment = 2048 : memref<1x1x16x32x2xf16, 1>
// CHECK: %[[CFLAT:[a-z0-9_]+]] = memref.collapse_shape %[[CP]]
// CHECK: %[[C:[a-z0-9_]+]] = memref.expand_shape %[[CFLAT]]
// CHECK: iree_hexagon.hmx.matmul ins(%{{.*}}, %arg1 : {{.*}}) outs(%[[CP]] :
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
