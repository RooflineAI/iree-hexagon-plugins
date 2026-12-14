// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-convert-matmul-to-hmx))' \
// RUN:   --split-input-file %s | FileCheck %s
// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-convert-matmul-to-hmx,iree-hexagon-tile-and-fuse-producer-consumer{tiling-level=hmx},canonicalize,cse,iree-hexagon-lower-vtcm-staging),one-shot-bufferize)' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=BUFFER

// An f16 read-out is forwarded into the destination of a consumer that only
// rounds the result, but only if that destination's rows are contiguous: the
// unpack kernel writes rows of contiguous elements. Here the consumer writes
// every other column of a VTCM tensor (an interleaved layout), so the f16
// read-out goes to contiguous VTCM storage and the consumer stays, as a copy
// without its truncf. Forwarding it failed the kernel contract after
// bufferization ("destination rows must be contiguous (element stride 2)").

// CHECK-LABEL: func.func @f16_readout_into_strided_destination(
// CHECK:       %[[TILE:.+]] = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
// CHECK:       %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[TILE]] : tensor<32x32xf16>) <mode = overwrite>
// CHECK:       %[[OUT:.+]] = iree_hexagon.vtcm_empty() : tensor<32x64xf16>
// CHECK:       %[[EVEN:.+]] = tensor.extract_slice %[[OUT]][0, 0] [32, 32] [1, 2]
// CHECK:       linalg.generic {{.*}} ins(%[[READ]] : tensor<32x32xf16>) outs(%[[EVEN]] : tensor<32x32xf16>)
// CHECK-NEXT:  ^bb0(%[[IN:.+]]: f16, %{{.+}}: f16):
// CHECK-NEXT:    linalg.yield %[[IN]] : f16
// CHECK-NOT:   arith.truncf

// BUFFER-LABEL: func.func @f16_readout_into_strided_destination(
// BUFFER:       iree_hexagon.hmx.unpack {{.*}} outs(%{{.+}} : memref<32x32xf16, 1>) <mode = overwrite>
// BUFFER:       memref.copy %{{.+}}, %{{.+}} : memref<32x32xf16, 1> to memref<32x32xf16, strided<[64, 2]>, 1>
func.func @f16_readout_into_strided_destination(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x64xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %out = iree_hexagon.vtcm_empty() : tensor<32x64xf16>
  %even = tensor.extract_slice %out[0, 0] [32, 32] [1, 2]
      : tensor<32x64xf16> to tensor<32x32xf16>
  %rounded = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%even : tensor<32x32xf16>) {
  ^bb0(%in: f32, %o: f16):
    %t = arith.truncf %in : f32 to f16
    linalg.yield %t : f16
  } -> tensor<32x32xf16>
  %result = tensor.insert_slice %rounded into %out[0, 0] [32, 32] [1, 2]
      : tensor<32x32xf16> into tensor<32x64xf16>
  return %result : tensor<32x64xf16>
}

// -----

// The same consumer writing a unit-stride slice (the left half of each row)
// takes the read-out directly.

// CHECK-LABEL: func.func @f16_readout_into_unit_stride_slice(
// CHECK:       %[[OUT:.+]] = iree_hexagon.vtcm_empty() : tensor<32x64xf16>
// CHECK:       %[[LEFT:.+]] = tensor.extract_slice %[[OUT]][0, 0] [32, 32] [1, 1]
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[LEFT]] : tensor<32x32xf16>) <mode = overwrite>
// CHECK-NOT:   linalg.generic

// BUFFER-LABEL: func.func @f16_readout_into_unit_stride_slice(
// BUFFER:       iree_hexagon.hmx.unpack {{.*}} outs(%{{.+}} : memref<32x32xf16, strided<[64, 1]>, 1>) <mode = overwrite>
// BUFFER-NOT:   linalg.generic
func.func @f16_readout_into_unit_stride_slice(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x64xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %out = iree_hexagon.vtcm_empty() : tensor<32x64xf16>
  %left = tensor.extract_slice %out[0, 0] [32, 32] [1, 1]
      : tensor<32x64xf16> to tensor<32x32xf16>
  %rounded = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%left : tensor<32x32xf16>) {
  ^bb0(%in: f32, %o: f16):
    %t = arith.truncf %in : f32 to f16
    linalg.yield %t : f16
  } -> tensor<32x32xf16>
  %result = tensor.insert_slice %rounded into %out[0, 0] [32, 32] [1, 1]
      : tensor<32x32xf16> into tensor<32x64xf16>
  return %result : tensor<32x64xf16>
}
