// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-expand-hmx-matmul))' \
// RUN:   --split-input-file %s | FileCheck %s

// The read-out takes its configuration from the row of weight tiles after K, so
// there is no config buffer and no setup_read.

// CHECK-LABEL: func.func @expand_s8(
// CHECK-NOT:   setup_read
// CHECK:       %[[RHS:.+]] = hexagonmem.alloc() <alignment = 2048> : memref<5x1x8x32x4xi8, 1>
// CHECK:       %[[READOUT:.+]] = hexagonmem.alloc() <alignment = 2048> : memref<16x32x4xi32, 1>
// CHECK-NOT:   hexagonmem.alloc
// CHECK-DAG:   %[[C128:.+]] = arith.constant 128 : index
// CHECK:       %[[ZERO:.+]] = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<64x32xi32>
// CHECK:       %[[ACC:.+]] = scf.for %{{.+}} = %{{.+}} to %[[C128]]
// CHECK:         iree_hexagon.hmx.mma
// CHECK:       %[[CONFIG:.+]] = memref.subview %[[RHS]][4, 0, 0, 0, 0] [1, 1, 8, 32, 4]
// CHECK:       iree_hexagon.hmx.acc.read %[[ACC]], %[[READOUT]] config(%[[CONFIG]]
func.func @expand_s8() {
  %lhs = hexagonmem.alloc() <alignment = 2048> : memref<1x4x16x32x4xi8, 1>
  %rhs = hexagonmem.alloc() <alignment = 2048> : memref<5x1x8x32x4xi8, 1>
  %acc = hexagonmem.alloc() <alignment = 2048> : memref<16x32x4xi32, 1>
  iree_hexagon.hmx.matmul
      ins(%lhs, %rhs : memref<1x4x16x32x4xi8, 1>, memref<5x1x8x32x4xi8, 1>)
      outs(%acc : memref<16x32x4xi32, 1>)
  return
}

// -----

// The i8 read-out overwrites the f16 configuration in the device, so the f16
// matmul next to it sets it up again at its own use, not once at the entry.

// CHECK-LABEL: func.func @expand_s8_next_to_f16(
// CHECK:       iree_hexagon.hmx.acc.read {{.*}} config(
// CHECK:       iree_hexagon.hmx.acc.setup_read
// CHECK:       iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<32x32xf32>
func.func @expand_s8_next_to_f16() {
  %lhs = hexagonmem.alloc() <alignment = 2048> : memref<1x1x16x32x4xi8, 1>
  %rhs = hexagonmem.alloc() <alignment = 2048> : memref<2x1x8x32x4xi8, 1>
  %acc = hexagonmem.alloc() <alignment = 2048> : memref<16x32x4xi32, 1>
  %f16 = hexagonmem.alloc() <alignment = 2048> : memref<1x1x16x32x2xf16, 1>
  %f16_acc = hexagonmem.alloc() <alignment = 2048> : memref<16x32x2xf16, 1>
  iree_hexagon.hmx.matmul
      ins(%lhs, %rhs : memref<1x1x16x32x4xi8, 1>, memref<2x1x8x32x4xi8, 1>)
      outs(%acc : memref<16x32x4xi32, 1>)
  iree_hexagon.hmx.matmul
      ins(%f16, %f16 : memref<1x1x16x32x2xf16, 1>, memref<1x1x16x32x2xf16, 1>)
      outs(%f16_acc : memref<16x32x2xf16, 1>)
  return
}
