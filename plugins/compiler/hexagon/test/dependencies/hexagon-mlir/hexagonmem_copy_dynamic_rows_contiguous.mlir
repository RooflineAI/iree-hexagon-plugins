// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-convert-to-llvm)' \
// RUN:   %s -o - 2>&1 | FileCheck %s

// hexagonmem.copy ops that reach the LLVM conversion, with a number of rows
// only known at run time

// A layout with explicit strides that is contiguous for any number of rows is
// contiguous. The copy takes its size in bytes from the descriptor at run time.
// It used to fall back to a scalar memrefCopy. Rows of 64 out of 128 are not
// contiguous: HexmemCpyToDMA turns such a copy into a 2-D DMA before it gets
// here, so this conversion alone still falls back and warns. The warnings come
// before the module.

// CHECK-NOT:   warning: staging copy in contiguous_rows
// CHECK:       warning: staging copy in strided_rows
// CHECK-NOT:   warning: staging copy in contiguous_rows
// CHECK-LABEL: llvm.func internal @contiguous_rows
// CHECK-NOT:     @hexagon_runtime_memref_copy
// CHECK:         llvm.call @hexagon_runtime_copy_dsp
// CHECK-NOT:     @hexagon_runtime_memref_copy
// CHECK:         llvm.return
func.func private @contiguous_rows(%src: memref<?x64xf16, strided<[64, 1], offset: ?>>, %dst: memref<?x64xf16, strided<[64, 1], offset: ?>, 1>) {
  hexagonmem.copy %src, %dst : memref<?x64xf16, strided<[64, 1], offset: ?>> to memref<?x64xf16, strided<[64, 1], offset: ?>, 1>
  return
}

// CHECK-LABEL: llvm.func internal @strided_rows
// CHECK:         llvm.call @hexagon_runtime_memref_copy
func.func private @strided_rows(%src: memref<?x64xf16, strided<[128, 1], offset: ?>>, %dst: memref<?x64xf16, 1>) {
  hexagonmem.copy %src, %dst : memref<?x64xf16, strided<[128, 1], offset: ?>> to memref<?x64xf16, 1>
  return
}
