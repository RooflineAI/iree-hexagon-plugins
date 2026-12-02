// RUN: iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-lower-aligned-vtcm-allocs))' \
// RUN:   %s | FileCheck %s

// A VTCM allocation that asks for an alignment keeps it: it becomes a
// `hexagonmem.alloc` with that alignment, because the generic memref-to-
// hexagonmem conversion drops it. Allocations without an alignment, outside
// VTCM, or with a dynamic shape are left to that conversion.

func.func private @use(memref<4x4x16x32x2xf16, 1>, memref<8x128xf16, 1>, memref<4x4x16x32x2xf16>, memref<?x16x32x2xf16, 1>)

// CHECK-LABEL: func.func @lower_aligned_vtcm_allocs(
// CHECK:         %[[TILES:.+]] = hexagonmem.alloc() <alignment = 2048> : memref<4x4x16x32x2xf16, 1>
// CHECK:         %[[PLAIN:.+]] = memref.alloc() : memref<8x128xf16, 1>
// CHECK:         %[[DDR:.+]] = memref.alloc() alignment = 2048 : memref<4x4x16x32x2xf16>
// CHECK:         %[[DYN:.+]] = memref.alloc(%{{.+}}) alignment = 2048 : memref<?x16x32x2xf16, 1>
// CHECK:         memref.dealloc %[[TILES]]
func.func @lower_aligned_vtcm_allocs(%n: index) {
  %tiles = memref.alloc() alignment = 2048 : memref<4x4x16x32x2xf16, 1>
  %plain = memref.alloc() : memref<8x128xf16, 1>
  %ddr = memref.alloc() alignment = 2048 : memref<4x4x16x32x2xf16>
  %dyn = memref.alloc(%n) alignment = 2048 : memref<?x16x32x2xf16, 1>
  func.call @use(%tiles, %plain, %ddr, %dyn) : (memref<4x4x16x32x2xf16, 1>, memref<8x128xf16, 1>, memref<4x4x16x32x2xf16>, memref<?x16x32x2xf16, 1>) -> ()
  memref.dealloc %tiles : memref<4x4x16x32x2xf16, 1>
  memref.dealloc %plain : memref<8x128xf16, 1>
  memref.dealloc %ddr : memref<4x4x16x32x2xf16>
  memref.dealloc %dyn : memref<?x16x32x2xf16, 1>
  return
}
