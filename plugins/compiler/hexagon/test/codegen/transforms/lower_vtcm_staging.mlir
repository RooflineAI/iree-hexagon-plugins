// RUN: iree-opt --mlir-print-assume-verified --iree-hexagon-enable-hmx-in-place=false \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-lower-vtcm-staging))' \
// RUN:   --split-input-file %s | FileCheck %s

// RUN: iree-opt --mlir-print-assume-verified --iree-hexagon-enable-hmx-in-place \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-lower-vtcm-staging))' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=SHARE

// RUN: iree-opt --mlir-print-assume-verified --iree-hexagon-enable-hmx-in-place \
// RUN:   --iree-hexagon-hmx-vtcm-tile-budget-bytes=37247 \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-lower-vtcm-staging))' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=TIGHT
// RUN: iree-opt --mlir-print-assume-verified --iree-hexagon-enable-hmx-in-place \
// RUN:   --iree-hexagon-vtcm-capacity-bytes=37248 \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-lower-vtcm-staging))' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=FITS

// CHECK-LABEL: func.func @lower_vtcm_stage(
// CHECK: %[[COPY:.+]] = bufferization.alloc_tensor() copy(%arg0) <{memory_space = 1 : i64}> : tensor<4x4xf32>
// CHECK: return %[[COPY]] : tensor<4x4xf32>
// CHECK-NOT: iree_hexagon.stage_to_vtcm

func.func @lower_vtcm_stage(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %0 = iree_hexagon.stage_to_vtcm %arg0 : tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

// CHECK-LABEL: func.func @lower_vtcm_empty(
// CHECK: %[[ALLOC:.+]] = bufferization.alloc_tensor() <{memory_space = 1 : i64}> : tensor<4x4xf32>
// CHECK: return %[[ALLOC]] : tensor<4x4xf32>
// CHECK-NOT: iree_hexagon.vtcm_empty

func.func @lower_vtcm_empty() -> tensor<4x4xf32> {
  %0 = iree_hexagon.vtcm_empty() : tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

// Dynamic copy

// CHECK-LABEL: func.func @lower_vtcm_stage_dynamic(
// CHECK:     %[[COPY:.+]] = bufferization.alloc_tensor() copy(%arg0)
// CHECK-SAME:   <{memory_space = 1 : i64}> : tensor<?x4xf32>
// CHECK:     return %[[COPY]] : tensor<?x4xf32>
// CHECK-NOT: iree_hexagon.stage_to_vtcm

func.func @lower_vtcm_stage_dynamic(%arg0: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %0 = iree_hexagon.stage_to_vtcm %arg0 : tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}

// -----

// Dynamic allocation

// CHECK-LABEL: func.func @lower_vtcm_empty_dynamic(
// CHECK:     %[[ALLOC:.+]] = bufferization.alloc_tensor(%arg0)
// CHECK-SAME:   <{memory_space = 1 : i64}> : tensor<?x4xf32>
// CHECK:     return %[[ALLOC]] : tensor<?x4xf32>
// CHECK-NOT: iree_hexagon.vtcm_empty

func.func @lower_vtcm_empty_dynamic(%arg0: index) -> tensor<?x4xf32> {
  %0 = iree_hexagon.vtcm_empty(%arg0) : tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}

// -----

// CHECK-LABEL: func.func @deferred_overwrite(
// CHECK: iree_hexagon.hmx.tensor_unpack
// SHARE-LABEL: func.func @deferred_overwrite(
// The undefined grid feeds both a pack destination and the deferred loop.
// SHARE: %[[PACK_DEST:.+]] = bufferization.alloc_tensor()
// SHARE: iree_hexagon.hmx.tensor_pack {{.*}}outs(%[[PACK_DEST]]
// SHARE: %[[READ_DEST:.+]] = bufferization.alloc_tensor()
// SHARE: %[[READ:.+]] = scf.for {{.*}}iter_args({{.*}} = %[[READ_DEST]])
// SHARE: %[[GRID:.+]] = bufferization.to_buffer %[[READ]]
// SHARE: iree_hexagon.hmx.unpack ins(%[[GRID]] : {{[^)]+}}) <mode = overwrite, rows = 32, cols = 64>
// SHARE: memref.collapse_shape %[[GRID]]
// SHARE: %[[ROWS:.+]] = memref.expand_shape
// SHARE: memref.copy %[[ROWS]], %arg2
// SHARE-NOT: tensor_unpack
func.func @deferred_overwrite(%lhs: tensor<1x1x16x32x2xf16>, %rhs: tensor<1x1x16x32x2xf16>, %out: memref<32x64xf16, strided<[128, 1], offset: ?>>, %keep: memref<1x2x16x32x2xf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %init = iree_hexagon.vtcm_empty() : tensor<1x2x16x32x2xf16>
  %input = iree_codegen.load_from_buffer %out : memref<32x64xf16, strided<[128, 1], offset: ?>> -> tensor<32x64xf16>
  %packed = iree_hexagon.hmx.tensor_pack ins(%input : tensor<32x64xf16>) outs(%init : tensor<1x2x16x32x2xf16>) <dim = 0, stage_in_place> -> tensor<1x2x16x32x2xf16>
  iree_codegen.store_to_buffer %packed, %keep : tensor<1x2x16x32x2xf16> into memref<1x2x16x32x2xf16>
  %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%grid = %init) -> tensor<1x2x16x32x2xf16> {
    %tile = tensor.extract_slice %grid[0,%i,0,0,0][1,1,16,32,2][1,1,1,1,1] : tensor<1x2x16x32x2xf16> to tensor<1x1x16x32x2xf16>
    %product = iree_hexagon.hmx.tensor_matmul ins(%lhs, %rhs : tensor<1x1x16x32x2xf16>, tensor<1x1x16x32x2xf16>) outs(%tile : tensor<1x1x16x32x2xf16>) -> tensor<1x1x16x32x2xf16>
    %next = tensor.insert_slice %product into %grid[0,%i,0,0,0][1,1,16,32,2][1,1,1,1,1] : tensor<1x1x16x32x2xf16> into tensor<1x2x16x32x2xf16>
    scf.yield %next : tensor<1x2x16x32x2xf16>
  }
  %dest = iree_hexagon.vtcm_empty() : tensor<32x64xf16>
  %compact = iree_hexagon.hmx.tensor_unpack ins(%result : tensor<1x2x16x32x2xf16>) outs(%dest : tensor<32x64xf16>) <mode = overwrite> -> tensor<32x64xf16>
  iree_codegen.store_to_buffer %compact, %out : tensor<32x64xf16> into memref<32x64xf16, strided<[128, 1], offset: ?>>
  return
}

// -----

// SHARE-LABEL: func.func @packed_reader(
// SHARE-NOT: iree_hexagon.hmx.unpack ins
// SHARE: iree_hexagon.hmx.tensor_unpack
// SHARE: iree_codegen.store_to_buffer
// SHARE: iree_codegen.store_to_buffer
func.func @packed_reader(%lhs: tensor<1x1x16x32x2xf16>, %rhs: tensor<1x1x16x32x2xf16>, %out: memref<32x32xf16>, %keep: memref<1x1x16x32x2xf16>) {
  %init = iree_hexagon.vtcm_empty() : tensor<1x1x16x32x2xf16>
  %result = iree_hexagon.hmx.tensor_matmul ins(%lhs, %rhs : tensor<1x1x16x32x2xf16>, tensor<1x1x16x32x2xf16>) outs(%init : tensor<1x1x16x32x2xf16>) -> tensor<1x1x16x32x2xf16>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %compact = iree_hexagon.hmx.tensor_unpack ins(%result : tensor<1x1x16x32x2xf16>) outs(%dest : tensor<32x32xf16>) <mode = overwrite> -> tensor<32x32xf16>
  iree_codegen.store_to_buffer %compact, %out : tensor<32x32xf16> into memref<32x32xf16>
  iree_codegen.store_to_buffer %result, %keep : tensor<1x1x16x32x2xf16> into memref<1x1x16x32x2xf16>
  return
}

// -----

// SHARE-LABEL: func.func @prior_grid_reader(
// SHARE-NOT: iree_hexagon.hmx.unpack ins
// SHARE: iree_hexagon.hmx.tensor_unpack
func.func @prior_grid_reader(%lhs: tensor<1x1x16x32x2xf16>, %rhs: tensor<1x1x16x32x2xf16>, %out: memref<32x32xf16>, %keep: memref<1x1x16x32x2xf16>) {
  %init = iree_hexagon.vtcm_empty() : tensor<1x1x16x32x2xf16>
  %result = iree_hexagon.hmx.tensor_matmul ins(%lhs, %rhs : tensor<1x1x16x32x2xf16>, tensor<1x1x16x32x2xf16>) outs(%init : tensor<1x1x16x32x2xf16>) -> tensor<1x1x16x32x2xf16>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %compact = iree_hexagon.hmx.tensor_unpack ins(%result : tensor<1x1x16x32x2xf16>) outs(%dest : tensor<32x32xf16>) <mode = overwrite> -> tensor<32x32xf16>
  iree_codegen.store_to_buffer %compact, %out : tensor<32x32xf16> into memref<32x32xf16>
  iree_codegen.store_to_buffer %init, %keep : tensor<1x1x16x32x2xf16> into memref<1x1x16x32x2xf16>
  return
}

// -----

// SHARE-LABEL: func.func @accumulating(
// SHARE-NOT: iree_hexagon.hmx.unpack ins
// SHARE: iree_hexagon.hmx.tensor_unpack
func.func @accumulating(%lhs: tensor<1x1x16x32x2xf16>, %rhs: tensor<1x1x16x32x2xf16>, %out: memref<32x32xf16>, %keep: memref<1x1x16x32x2xf16>) {
  %init = iree_hexagon.vtcm_empty() : tensor<1x1x16x32x2xf16>
  %result = iree_hexagon.hmx.tensor_matmul ins(%lhs, %rhs : tensor<1x1x16x32x2xf16>, tensor<1x1x16x32x2xf16>) outs(%init : tensor<1x1x16x32x2xf16>) -> tensor<1x1x16x32x2xf16>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %compact = iree_hexagon.hmx.tensor_unpack ins(%result : tensor<1x1x16x32x2xf16>) outs(%dest : tensor<32x32xf16>) <mode = accumulate> -> tensor<32x32xf16>
  iree_codegen.store_to_buffer %compact, %out : tensor<32x32xf16> into memref<32x32xf16>
  return
}

// -----

// 65x97 f16 occupies 12,672 bytes compact and 24,576 bytes in the 3x4
// physical grid. Both must fit during disjoint unpack.
// SHARE-LABEL: func.func @general_overwrite(
// SHARE: iree_hexagon.hmx.tensor_unpack
// FITS-LABEL: func.func @general_overwrite(
// FITS: iree_hexagon.hmx.tensor_unpack
// TIGHT-LABEL: func.func @general_overwrite(
// TIGHT: iree_hexagon.hmx.unpack ins({{.*}}) <mode = overwrite, rows = 65, cols = 97>
// TIGHT: memref.copy
func.func @general_overwrite(%a: tensor<3x1x16x32x2xf16>, %b: tensor<1x4x16x32x2xf16>, %out: memref<65x97xf16>) {
  %acc = iree_hexagon.vtcm_empty() : tensor<3x4x16x32x2xf16>
  %result = iree_hexagon.hmx.tensor_matmul ins(%a, %b : tensor<3x1x16x32x2xf16>, tensor<1x4x16x32x2xf16>) outs(%acc : tensor<3x4x16x32x2xf16>) -> tensor<3x4x16x32x2xf16>
  %dest = iree_hexagon.vtcm_empty() : tensor<65x97xf16>
  %compact = iree_hexagon.hmx.tensor_unpack ins(%result : tensor<3x4x16x32x2xf16>) outs(%dest : tensor<65x97xf16>) <mode = overwrite> -> tensor<65x97xf16>
  iree_codegen.store_to_buffer %compact, %out : tensor<65x97xf16> into memref<65x97xf16>
  return
}
