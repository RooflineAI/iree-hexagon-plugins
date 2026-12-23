// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-verify-hmx-runtime-abi,iree-hexagon-convert-to-llvm{target-data-layout=e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048},canonicalize,cse)' \
// RUN:   %s | FileCheck %s

// The i8 ops call the i8 kernels. Batch strides count elements: an activation
// tile has 2048, a weight tile 1024. A weight pack has flag 2 set, and 3 when
// its source is transposed.

// CHECK-LABEL: llvm.func @lower_s8(
// CHECK-DAG:   %[[C1:.+]] = llvm.mlir.constant(1 : i32)
// CHECK-DAG:   %[[C0:.+]] = llvm.mlir.constant(0 : i32)
// CHECK-DAG:   %[[C2:.+]] = llvm.mlir.constant(2 : i32)
// CHECK-DAG:   %[[C3:.+]] = llvm.mlir.constant(3 : i32)
// CHECK-DAG:   %[[C32:.+]] = llvm.mlir.constant(32 : i32)
// CHECK-DAG:   %[[C64:.+]] = llvm.mlir.constant(64 : i32)
// CHECK:       llvm.call @iree_hexagon_hmx_pack_s8({{.+}}, %[[C1]], %[[C0]], %[[C0]], %[[C32]], %[[C64]], %[[C32]], %[[C1]], %[[C1]], %[[C0]])
// CHECK:       llvm.call @iree_hexagon_hmx_pack_s8({{.+}}, %[[C1]], %[[C0]], %[[C0]], %[[C32]], %[[C32]], %[[C32]], %[[C2]], %[[C1]], %[[C3]])
// CHECK:       llvm.call @iree_hexagon_hmx_acc_clear_s8()
// CHECK:       llvm.call @iree_hexagon_hmx_mma_s8(
// CHECK:       llvm.call @iree_hexagon_hmx_acc_read_s32(
// CHECK:       llvm.call @iree_hexagon_hmx_unpack_s32_to_s32({{.+}}, %[[C1]], %[[C0]], %[[C0]], %[[C32]], %[[C64]], %[[C32]], %[[C1]], %[[C1]], %[[C1]])
func.func @lower_s8() {
  %a = hexagonmem.alloc() : memref<64x32xi8, 1>
  %b = hexagonmem.alloc() : memref<32x32xi8, 1>
  %dst = hexagonmem.alloc() : memref<64x32xi32, 1>
  %lhs = hexagonmem.alloc() <alignment = 2048> : memref<1x1x16x32x4xi8, 1>
  %rhs = hexagonmem.alloc() <alignment = 2048> : memref<2x1x8x32x4xi8, 1>
  %acc = hexagonmem.alloc() <alignment = 2048> : memref<16x32x4xi32, 1>
  iree_hexagon.hmx.pack ins(%a : memref<64x32xi8, 1>)
      outs(%lhs : memref<1x1x16x32x4xi8, 1>) <dim = 0>
  iree_hexagon.hmx.pack ins(%b : memref<32x32xi8, 1>)
      outs(%rhs : memref<2x1x8x32x4xi8, 1>) <dim = 1>
  %w = memref.subview %rhs[0, 0, 0, 0, 0] [1, 1, 8, 32, 4] [1, 1, 1, 1, 1]
      : memref<2x1x8x32x4xi8, 1> to memref<1x1x8x32x4xi8, strided<[1024, 1024, 128, 4, 1]>, 1>
  %config = memref.subview %rhs[1, 0, 0, 0, 0] [1, 1, 8, 32, 4] [1, 1, 1, 1, 1]
      : memref<2x1x8x32x4xi8, 1> to memref<1x1x8x32x4xi8, strided<[1024, 1024, 128, 4, 1], offset: 1024>, 1>
  %zero = iree_hexagon.hmx.acc.zero : !iree_hexagon.hmx.acc<64x32xi32>
  %next = iree_hexagon.hmx.mma %lhs, %w, %zero
      : memref<1x1x16x32x4xi8, 1>, memref<1x1x8x32x4xi8, strided<[1024, 1024, 128, 4, 1]>, 1>,
        !iree_hexagon.hmx.acc<64x32xi32> -> !iree_hexagon.hmx.acc<64x32xi32>
  iree_hexagon.hmx.acc.read %next, %acc config(%config : memref<1x1x8x32x4xi8, strided<[1024, 1024, 128, 4, 1], offset: 1024>, 1>)
      : !iree_hexagon.hmx.acc<64x32xi32>, memref<16x32x4xi32, 1>
  iree_hexagon.hmx.unpack ins(%acc : memref<16x32x4xi32, 1>)
      outs(%dst : memref<64x32xi32, 1>) <mode = overwrite>
  return
}
