// RUN: iree-opt --mlir-print-assume-verified \
// RUN:   --one-shot-bufferize \
// RUN:   --split-input-file %s | FileCheck %s

// The tensor-to-buffer boundary of the HMX ops. (materialize_in_destination
// into the buffer an in-place result already lives in leaves a self-copy,
// `memref.copy %x, %x`; it is not a data copy.) Operands are VTCM buffers
// (memory space 1), as in the pipeline, entering through to_tensor and
// leaving through materialize_in_destination. What bufferization copies
// follows from what each op reads: pack and matmul never read their
// destination, an unpack reads it only in accumulate mode.

// Without conflicts, the whole chain is in place: each op writes its
// destination buffer, and no buffer is allocated or copied.
// CHECK-LABEL: func.func @bufferize_hmx_chain(
// CHECK-SAME: %[[SOURCE:[^:]+]]: memref<32x32xf16, 1>
// CHECK-SAME: %[[LHS:[^:]+]]: memref<1x1x16x32x2xf16, 1>
// CHECK-SAME: %[[RHS:[^:]+]]: memref<1x1x16x32x2xf16, 1>
// CHECK-SAME: %[[PACKED:[^:]+]]: memref<1x1x16x32x2xf16, 1>
// CHECK-SAME: %[[RESULT:[^:]+]]: memref<32x32xf32, 1>
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: iree_hexagon.hmx.pack
// CHECK-SAME: ins(%[[SOURCE]]
// CHECK-SAME: outs(%[[PACKED]]
// CHECK: iree_hexagon.hmx.matmul
// CHECK-SAME: ins(%[[LHS]], %[[RHS]]
// CHECK-SAME: outs(%[[PACKED]]
// CHECK-SAME: bias = 1.500000e+00
// CHECK: iree_hexagon.hmx.unpack
// CHECK-SAME: ins(%[[PACKED]]
// CHECK-SAME: outs(%[[RESULT]]
// CHECK: return
func.func @bufferize_hmx_chain(
    %source_buffer: memref<32x32xf16, 1>,
    %lhs_buffer: memref<1x1x16x32x2xf16, 1>,
    %rhs_buffer: memref<1x1x16x32x2xf16, 1>,
    %packed_buffer: memref<1x1x16x32x2xf16, 1>,
    %result_buffer: memref<32x32xf32, 1>) {
  %source = bufferization.to_tensor %source_buffer restrict
      : memref<32x32xf16, 1> to tensor<32x32xf16>
  %lhs = bufferization.to_tensor %lhs_buffer restrict
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %rhs = bufferization.to_tensor %rhs_buffer restrict
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %packed = bufferization.to_tensor %packed_buffer restrict writable
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %result = bufferization.to_tensor %result_buffer restrict writable
      : memref<32x32xf32, 1> to tensor<32x32xf32>
  %packed_result = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<32x32xf16>)
      outs(%packed : tensor<1x1x16x32x2xf16>)
      <dim = 0>
      -> tensor<1x1x16x32x2xf16>
  %product = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<1x1x16x32x2xf16>,
                       tensor<1x1x16x32x2xf16>)
      outs(%packed_result : tensor<1x1x16x32x2xf16>) <bias = 1.5>

      -> tensor<1x1x16x32x2xf16>
  %unpacked = iree_hexagon.hmx.tensor_unpack
      ins(%product : tensor<1x1x16x32x2xf16>)
      outs(%result : tensor<32x32xf32>)
      <mode = accumulate>
      -> tensor<32x32xf32>
  bufferization.materialize_in_destination %unpacked in restrict writable
      %result_buffer : (tensor<32x32xf32>, memref<32x32xf32, 1>) -> ()
  return
}

// -----

// Reading the old destination after the pack forces an out-of-place result.
// Pack overwrites every physical tile, so the old contents are not copied.
// CHECK-LABEL: func.func @bufferize_write_only_pack_dest(
// CHECK:       %[[ALLOC:.+]] = memref.alloc() {{.*}}: memref<1x1x16x32x2xf16, 1>
// CHECK-NOT:   memref.copy {{.*}}, %[[ALLOC]]
// CHECK:       iree_hexagon.hmx.pack
// CHECK-SAME:  outs(%[[ALLOC]]
func.func @bufferize_write_only_pack_dest(
    %source_buffer: memref<32x32xf16, 1>,
    %dest_buffer: memref<1x1x16x32x2xf16, 1>,
    %out_buffer: memref<1x1x16x32x2xf16, 1>,
    %old_buffer: memref<1x1x16x32x2xf16, 1>) {
  %source = bufferization.to_tensor %source_buffer restrict
      : memref<32x32xf16, 1> to tensor<32x32xf16>
  %dest = bufferization.to_tensor %dest_buffer restrict writable
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %packed = iree_hexagon.hmx.tensor_pack
      ins(%source : tensor<32x32xf16>)
      outs(%dest : tensor<1x1x16x32x2xf16>)
      <dim = 0> -> tensor<1x1x16x32x2xf16>
  bufferization.materialize_in_destination %packed in restrict writable
      %out_buffer
      : (tensor<1x1x16x32x2xf16>, memref<1x1x16x32x2xf16, 1>) -> ()
  bufferization.materialize_in_destination %dest in restrict writable
      %old_buffer
      : (tensor<1x1x16x32x2xf16>, memref<1x1x16x32x2xf16, 1>) -> ()
  return
}

// -----

// The matmul's init only provides storage for the read-out grid: an
// out-of-place result is not initialized from it.
// CHECK-LABEL: func.func @bufferize_write_only_matmul_dest(
// CHECK:       %[[ALLOC:.+]] = memref.alloc() {{.*}}: memref<1x1x16x32x2xf16, 1>
// CHECK-NOT:   memref.copy {{.*}}, %[[ALLOC]]
// CHECK:       iree_hexagon.hmx.matmul
// CHECK-SAME:  outs(%[[ALLOC]]
func.func @bufferize_write_only_matmul_dest(
    %lhs_buffer: memref<1x1x16x32x2xf16, 1>,
    %rhs_buffer: memref<1x1x16x32x2xf16, 1>,
    %dest_buffer: memref<1x1x16x32x2xf16, 1>,
    %out_buffer: memref<1x1x16x32x2xf16, 1>,
    %old_buffer: memref<1x1x16x32x2xf16, 1>) {
  %lhs = bufferization.to_tensor %lhs_buffer restrict
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %rhs = bufferization.to_tensor %rhs_buffer restrict
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %dest = bufferization.to_tensor %dest_buffer restrict writable
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %product = iree_hexagon.hmx.tensor_matmul
      ins(%lhs, %rhs : tensor<1x1x16x32x2xf16>,
                       tensor<1x1x16x32x2xf16>)
      outs(%dest : tensor<1x1x16x32x2xf16>)
      -> tensor<1x1x16x32x2xf16>
  bufferization.materialize_in_destination %product in restrict writable
      %out_buffer
      : (tensor<1x1x16x32x2xf16>, memref<1x1x16x32x2xf16, 1>) -> ()
  bufferization.materialize_in_destination %dest in restrict writable
      %old_buffer
      : (tensor<1x1x16x32x2xf16>, memref<1x1x16x32x2xf16, 1>) -> ()
  return
}

// -----

// Accumulate mode adds the read-out to the destination, so an out-of-place
// result must first receive the destination's contents.
// CHECK-LABEL: func.func @bufferize_accumulate_unpack_dest(
// CHECK:       %[[ALLOC:.+]] = memref.alloc() {{.*}}: memref<32x32xf32, 1>
// CHECK-NEXT:  memref.copy %{{.+}}, %[[ALLOC]]
// CHECK-NEXT:  iree_hexagon.hmx.unpack
// CHECK-SAME:  outs(%[[ALLOC]]
// CHECK-SAME:  <mode = accumulate>
func.func @bufferize_accumulate_unpack_dest(
    %source_buffer: memref<1x1x16x32x2xf16, 1>,
    %dest_buffer: memref<32x32xf32, 1>,
    %out_buffer: memref<32x32xf32, 1>,
    %old_buffer: memref<32x32xf32, 1>) {
  %source = bufferization.to_tensor %source_buffer restrict
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %dest = bufferization.to_tensor %dest_buffer restrict writable
      : memref<32x32xf32, 1> to tensor<32x32xf32>
  %unpacked = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<1x1x16x32x2xf16>)
      outs(%dest : tensor<32x32xf32>)
      <mode = accumulate> -> tensor<32x32xf32>
  bufferization.materialize_in_destination %unpacked in restrict writable
      %out_buffer : (tensor<32x32xf32>, memref<32x32xf32, 1>) -> ()
  bufferization.materialize_in_destination %dest in restrict writable
      %old_buffer : (tensor<32x32xf32>, memref<32x32xf32, 1>) -> ()
  return
}

// -----

// Overwrite mode does not read its destination: the same conflict allocates a
// result buffer but copies nothing into it.
// CHECK-LABEL: func.func @bufferize_overwrite_unpack_dest(
// CHECK:       %[[ALLOC:.+]] = memref.alloc() {{.*}}: memref<32x32xf32, 1>
// CHECK-NOT:   memref.copy {{.*}}, %[[ALLOC]]
// CHECK:       iree_hexagon.hmx.unpack
// CHECK-SAME:  outs(%[[ALLOC]]
// CHECK-SAME:  <mode = overwrite>
func.func @bufferize_overwrite_unpack_dest(
    %source_buffer: memref<1x1x16x32x2xf16, 1>,
    %dest_buffer: memref<32x32xf32, 1>,
    %out_buffer: memref<32x32xf32, 1>,
    %old_buffer: memref<32x32xf32, 1>) {
  %source = bufferization.to_tensor %source_buffer restrict
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %dest = bufferization.to_tensor %dest_buffer restrict writable
      : memref<32x32xf32, 1> to tensor<32x32xf32>
  %unpacked = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<1x1x16x32x2xf16>)
      outs(%dest : tensor<32x32xf32>)
      <mode = overwrite> -> tensor<32x32xf32>
  bufferization.materialize_in_destination %unpacked in restrict writable
      %out_buffer : (tensor<32x32xf32>, memref<32x32xf32, 1>) -> ()
  bufferization.materialize_in_destination %dest in restrict writable
      %old_buffer : (tensor<32x32xf32>, memref<32x32xf32, 1>) -> ()
  return
}

// -----

// Overwrite also needs no initialization copy for an f16 destination.
// CHECK-LABEL: func.func @bufferize_overwrite_f16_unpack_dest(
// CHECK:       %[[ALLOC:.+]] = memref.alloc() {{.*}}: memref<32x32xf16, 1>
// CHECK-NOT:   memref.copy {{.*}}, %[[ALLOC]]
// CHECK:       iree_hexagon.hmx.unpack
// CHECK-SAME:  outs(%[[ALLOC]]
// CHECK-SAME:  <mode = overwrite> {test.readout_tag = "keep"}
func.func @bufferize_overwrite_f16_unpack_dest(
    %source_buffer: memref<1x1x16x32x2xf16, 1>,
    %dest_buffer: memref<32x32xf16, 1>,
    %out_buffer: memref<32x32xf16, 1>,
    %old_buffer: memref<32x32xf16, 1>) {
  %source = bufferization.to_tensor %source_buffer restrict
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %dest = bufferization.to_tensor %dest_buffer restrict writable
      : memref<32x32xf16, 1> to tensor<32x32xf16>
  %unpacked = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<1x1x16x32x2xf16>)
      outs(%dest : tensor<32x32xf16>)
      <mode = overwrite> {test.readout_tag = "keep"} -> tensor<32x32xf16>
  bufferization.materialize_in_destination %unpacked in restrict writable
      %out_buffer : (tensor<32x32xf16>, memref<32x32xf16, 1>) -> ()
  bufferization.materialize_in_destination %dest in restrict writable
      %old_buffer : (tensor<32x32xf16>, memref<32x32xf16, 1>) -> ()
  return
}

// -----

// Without the conflict, an overwrite unpack writes its destination in place.
// CHECK-LABEL: func.func @bufferize_overwrite_unpack_in_place(
// CHECK-SAME:  %[[SOURCE:[^:]+]]: memref<1x1x16x32x2xf16, 1>
// CHECK-SAME:  %[[DEST:[^:]+]]: memref<32x32xf32, 1>
// CHECK-NOT:   memref.alloc
// CHECK-NOT:   memref.copy
// CHECK:       iree_hexagon.hmx.unpack ins(%[[SOURCE]] {{.*}} outs(%[[DEST]]
// CHECK-SAME:  <mode = overwrite>
func.func @bufferize_overwrite_unpack_in_place(
    %source_buffer: memref<1x1x16x32x2xf16, 1>,
    %dest_buffer: memref<32x32xf32, 1>) {
  %source = bufferization.to_tensor %source_buffer restrict
      : memref<1x1x16x32x2xf16, 1> to tensor<1x1x16x32x2xf16>
  %dest = bufferization.to_tensor %dest_buffer restrict writable
      : memref<32x32xf32, 1> to tensor<32x32xf32>
  %unpacked = iree_hexagon.hmx.tensor_unpack
      ins(%source : tensor<1x1x16x32x2xf16>)
      outs(%dest : tensor<32x32xf32>)
      <mode = overwrite> -> tensor<32x32xf32>
  bufferization.materialize_in_destination %unpacked in restrict writable
      %dest_buffer : (tensor<32x32xf32>, memref<32x32xf32, 1>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @stage_transposed(
// CHECK: %[[GRID:.+]] = memref.alloc() alignment = 2048 : memref<2x1x16x32x2xf16, 1>
// CHECK: %[[FLAT:.+]] = memref.collapse_shape %[[GRID]]
// CHECK: %[[PREFIX:.+]] = memref.subview %[[FLAT]][0] [1023] [1]
// CHECK: %[[COMPACT:.+]] = memref.expand_shape %[[PREFIX]]
// CHECK: memref.copy %arg0, %[[COMPACT]]
// CHECK: iree_hexagon.hmx.pack ins(%[[GRID]] : {{.*}}) <dim = 1, rows = 33, cols = 31> {test.pack_tag = "keep"}
// CHECK-NOT: memref.alloc
// CHECK: return
func.func @stage_transposed(%input: memref<31x33xf16>, %out: memref<2x1x16x32x2xf16, 1>) {
  %src = bufferization.to_tensor %input restrict : memref<31x33xf16> to tensor<31x33xf16>
  %dest = bufferization.alloc_tensor() <{memory_space = 1 : i64}> : tensor<2x1x16x32x2xf16>
  %packed = iree_hexagon.hmx.tensor_pack ins(%src : tensor<31x33xf16>) outs(%dest : tensor<2x1x16x32x2xf16>) <dim = 1, stage_in_place> {test.pack_tag = "keep"} -> tensor<2x1x16x32x2xf16>
  bufferization.materialize_in_destination %packed in writable %out : (tensor<2x1x16x32x2xf16>, memref<2x1x16x32x2xf16, 1>) -> ()
  return
}
