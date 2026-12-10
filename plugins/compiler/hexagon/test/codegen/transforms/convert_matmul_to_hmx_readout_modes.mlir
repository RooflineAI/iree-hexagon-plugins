// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-convert-matmul-to-hmx))' \
// RUN:   --split-input-file %s | FileCheck %s

// RUN: iree-opt --mlir-print-assume-verified --iree-hexagon-enable-hmx-readout-bias=false \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-hexagon-convert-matmul-to-hmx))' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=OFF

// The read-out mode of each HMX matmul is decided at conversion. With a +0.0
// fill as init used only by the matmul, the read-out does not need the init:
// an f32 result is overwritten into the fill's destination (overwrite), and a
// result whose uses only round it to f16 is read out as f16, its
// truncf absorbed.
// Every other case stays accumulate. No mode leaves a fill behind, and the
// destinations are the fill's or the consumer's.

// CHECK-LABEL: func.func @overwrite_zero_fill(
// CHECK:       %[[DEST:.+]] = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
// CHECK-NOT:   linalg.fill
// CHECK:       %[[RESULT:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[DEST]] : tensor<32x32xf32>) <mode = overwrite>
// CHECK:       return %[[RESULT]]
func.func @overwrite_zero_fill(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xf32> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}

// -----

// The consumer only rounds the result to f16, elementwise, into a VTCM
// destination: the read-out writes that destination and replaces the
// consumer. No f32 value is left.

// CHECK-LABEL: func.func @narrow_into_consumer_destination(
// CHECK-NOT:   xf32>
// CHECK:       %[[DEST:.+]] = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
// CHECK:       %[[RESULT:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[DEST]] : tensor<32x32xf16>) <mode = overwrite>
// CHECK-NOT:   linalg.generic
// CHECK-NOT:   linalg.fill
// CHECK:       return %[[RESULT]]
func.func @narrow_into_consumer_destination(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// A batch matmul (attention QKᵀ) whose consumer only rounds it.

// CHECK-LABEL: func.func @narrow_batch_matmul(
// CHECK-NOT:   xf32>
// CHECK:       %[[DEST:.+]] = iree_hexagon.vtcm_empty() : tensor<8x32x32xf16>
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[DEST]] : tensor<8x32x32xf16>) <mode = overwrite>
// CHECK-NOT:   linalg.generic
func.func @narrow_batch_matmul(
    %lhs: tensor<8x32x64xf16>, %rhs: tensor<8x64x32xf16>)
    -> tensor<8x32x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<8x32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<8x64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<8x32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<8x32x32xf32>)
      -> tensor<8x32x32xf32>
  %product = linalg.batch_matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<8x32x64xf16>, tensor<8x64x32xf16>)
      outs(%filled : tensor<8x32x32xf32>) -> tensor<8x32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<8x32x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%product : tensor<8x32x32xf32>) outs(%dest : tensor<8x32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<8x32x32xf16>
  return %result : tensor<8x32x32xf16>
}

// -----

// The truncf may be fused with other f16 work in the consumer, here a residual
// add as in an LLM projection. The read-out goes into a new f16 VTCM value
// (unfilled for overwrite), and the consumer takes it as f16.

// CHECK-LABEL: func.func @narrow_fused_epilogue(
// CHECK-SAME:    %{{[^:]+}}: tensor<32x64xf16>, %{{[^:]+}}: tensor<64x32xf16>, %[[RESIDUAL:[^:]+]]: tensor<32x32xf16>
// CHECK-NOT:   xf32>
// CHECK:       %[[DEST:.+]] = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
// CHECK:       %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[DEST]] : tensor<32x32xf16>) <mode = overwrite>
// CHECK:       linalg.generic {{.*}} ins(%[[READ]], %[[RESIDUAL]] : tensor<32x32xf16>, tensor<32x32xf16>)
// CHECK-NEXT:  ^bb0(%[[IN:.+]]: f16, %[[RES:.+]]: f16, %{{.+}}: f16):
// CHECK-NEXT:    %[[SUM:.+]] = arith.addf %[[IN]], %[[RES]] : f16
// CHECK-NEXT:    linalg.yield %[[SUM]] : f16
// CHECK-NOT:   arith.truncf
// CHECK-NOT:   linalg.fill
func.func @narrow_fused_epilogue(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>,
    %residual: tensor<32x32xf16>) -> tensor<32x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product, %residual : tensor<32x32xf32>, tensor<32x32xf16>)
      outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %res: f16, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    %sum = arith.addf %rounded, %res : f16
    linalg.yield %sum : f16
  } -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// Several consumers may each round the result, one of them twice.

// CHECK-LABEL: func.func @narrow_multiple_consumers(
// CHECK-NOT:   xf32>
// CHECK:       %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} <mode = overwrite> {{.*}} -> tensor<32x32xf16>
// CHECK:       linalg.generic {{.*}} ins(%[[READ]] : tensor<32x32xf16>)
// CHECK:       linalg.generic {{.*}} ins(%[[READ]] : tensor<32x32xf16>)
// CHECK-NEXT:  ^bb0(%[[IN:.+]]: f16, %{{.+}}: f16):
// CHECK-NEXT:    %[[SQUARE:.+]] = arith.mulf %[[IN]], %[[IN]] : f16
// CHECK-NOT:   arith.truncf
func.func @narrow_multiple_consumers(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>)
    -> (tensor<32x32xf16>, tensor<32x32xf16>) {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %first = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<32x32xf16>
  %second = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %a = arith.truncf %in : f32 to f16
    %b = arith.truncf %in : f32 to f16
    %square = arith.mulf %a, %b : f16
    linalg.yield %square : f16
  } -> tensor<32x32xf16>
  return %first, %second : tensor<32x32xf16>, tensor<32x32xf16>
}

// -----

// A dynamic boundary tile keeps its dynamic extent on the new f16 VTCM value.

// CHECK-LABEL: func.func @narrow_bounded_dynamic_boundary(
// CHECK:       %[[N:.+]] = affine.min
// CHECK:       %[[DEST:.+]] = iree_hexagon.vtcm_empty(%[[N]]) : tensor<64x?xf16>
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[DEST]] : tensor<64x?xf16>) <mode = overwrite>
// CHECK-NOT:   arith.truncf
func.func @narrow_bounded_dynamic_boundary(
    %lhs: tensor<64x64xf16>, %rhs: tensor<64x128xf16>, %bias: tensor<64x?xf16>,
    %requested: index) -> tensor<64x?xf16> {
  %zero = arith.constant 0.0 : f32
  %n = affine.min affine_map<(d0) -> (d0, 128)>(%requested)
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<64x64xf16>
  %rhs_slice = tensor.extract_slice %rhs[0, 0] [64, %n] [1, 1]
      : tensor<64x128xf16> to tensor<64x?xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs_slice : tensor<64x?xf16>
  %init = iree_hexagon.vtcm_empty(%n) : tensor<64x?xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<64x?xf32>)
      -> tensor<64x?xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<64x64xf16>, tensor<64x?xf16>)
      outs(%filled : tensor<64x?xf32>) -> tensor<64x?xf32>
  %dest = iree_hexagon.vtcm_empty(%n) : tensor<64x?xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product, %bias : tensor<64x?xf32>, tensor<64x?xf16>)
      outs(%dest : tensor<64x?xf16>) {
  ^bb0(%in: f32, %b: f16, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    %sum = arith.addf %rounded, %b : f16
    linalg.yield %sum : f16
  } -> tensor<64x?xf16>
  return %result : tensor<64x?xf16>
}

// -----

// An f16 result with a +0.0 init is the f16 read-out itself: overwrite into the
// fill's destination. It equals accumulate on that +0.0-filled f16
// destination up to the sign of zero (+0.0 + -0.0 is +0.0).

// CHECK-LABEL: func.func @narrow_f16_result(
// CHECK:       %[[DEST:.+]] = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
// CHECK-NOT:   linalg.fill
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[DEST]] : tensor<32x32xf16>) <mode = overwrite>
func.func @narrow_f16_result(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xf16> {
  %zero = arith.constant 0.0 : f16
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %filled = linalg.fill ins(%zero : f16) outs(%init : tensor<32x32xf16>)
      -> tensor<32x32xf16>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf16>) -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// Inside a loop the fill writes a slice of the loop's output, and so does the
// read-out: no fresh initialized tensor in the loop, nothing for LICM to hoist.

// CHECK-LABEL: func.func @overwrite_into_loop_output(
// CHECK:       scf.forall {{.*}} shared_outs(%[[OUT:.+]] = %{{.+}}) -> (tensor<64x32xf32>)
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[OUT]]
// CHECK-NOT:     linalg.fill
// CHECK:         %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[SLICE]] : tensor<32x32xf32>) <mode = overwrite>
// CHECK:         tensor.parallel_insert_slice %[[READ]] into %[[OUT]]
func.func @overwrite_into_loop_output(
    %lhs: tensor<64x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<64x32xf32> {
  %zero = arith.constant 0.0 : f32
  %out = iree_hexagon.vtcm_empty() : tensor<64x32xf32>
  %result = scf.forall (%i) = (0) to (64) step (32)
      shared_outs(%iter = %out) -> (tensor<64x32xf32>) {
    %lhs_slice = tensor.extract_slice %lhs[%i, 0] [32, 64] [1, 1]
        : tensor<64x64xf16> to tensor<32x64xf16>
    %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs_slice : tensor<32x64xf16>
    %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
    %slice = tensor.extract_slice %iter[%i, 0] [32, 32] [1, 1]
        : tensor<64x32xf32> to tensor<32x32xf32>
    %filled = linalg.fill ins(%zero : f32) outs(%slice : tensor<32x32xf32>)
        -> tensor<32x32xf32>
    %product = linalg.matmul
        ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
        outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %product into %iter[%i, 0] [32, 32] [1, 1]
          : tensor<32x32xf32> into tensor<64x32xf32>
    }
  }
  return %result : tensor<64x32xf32>
}

// -----

// A consumer that only rounds, but into a destination outside VTCM, cannot be
// replaced by the read-out. The result is still narrow, read out into a new
// f16 VTCM value, and the consumer copies it.

// CHECK-LABEL: func.func @narrow_consumer_outside_vtcm(
// CHECK-NOT:   xf32>
// CHECK:       %[[DEST:.+]] = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
// CHECK:       %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[DEST]] : tensor<32x32xf16>) <mode = overwrite>
// CHECK:       linalg.generic {{.*}} ins(%[[READ]] : tensor<32x32xf16>)
// CHECK-NEXT:  ^bb0(%[[IN:.+]]: f16, %{{.+}}: f16):
// CHECK-NEXT:    linalg.yield %[[IN]] : f16
func.func @narrow_consumer_outside_vtcm(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = tensor.empty() : tensor<32x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// The consumer's destination is a per-iteration slice of a loop's shared
// output, defined after the matmul: the read-out writes it there, in the loop,
// and the copy is gone (from the tilefuse branch's
// read_out_f16_into_rounding_copy_output).

// CHECK-LABEL: func.func @narrow_into_loop_output_slice(
// CHECK:       scf.forall (%[[B:.+]]) in (4) shared_outs(%[[SHARED:.+]] = %{{.+}})
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[SHARED]][%[[B]], 0, 0] [1, 32, 32]
// CHECK:         %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[SLICE]] : tensor<1x32x32xf16>) <mode = overwrite>
// CHECK-NOT:     linalg.generic
// CHECK:         tensor.parallel_insert_slice %[[READ]] into %[[SHARED]][%[[B]], 0, 0] [1, 32, 32]
// CHECK-NOT:   xf32>
func.func @narrow_into_loop_output_slice(
    %lhs: tensor<4x32x64xf16>, %rhs: tensor<4x64x32xf16>)
    -> tensor<4x32x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<4x32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<4x64x32xf16>
  %acc = iree_hexagon.vtcm_empty() : tensor<4x32x32xf32>
  %output = iree_hexagon.vtcm_empty() : tensor<4x32x32xf16>
  %result = scf.forall (%b) in (4) shared_outs(%shared = %output)
      -> (tensor<4x32x32xf16>) {
    %lhs_b = tensor.extract_slice %lhs_vtcm[%b, 0, 0] [1, 32, 64] [1, 1, 1]
        : tensor<4x32x64xf16> to tensor<1x32x64xf16>
    %rhs_b = tensor.extract_slice %rhs_vtcm[%b, 0, 0] [1, 64, 32] [1, 1, 1]
        : tensor<4x64x32xf16> to tensor<1x64x32xf16>
    %acc_b = tensor.extract_slice %acc[%b, 0, 0] [1, 32, 32] [1, 1, 1]
        : tensor<4x32x32xf32> to tensor<1x32x32xf32>
    %filled = linalg.fill ins(%zero : f32) outs(%acc_b : tensor<1x32x32xf32>)
        -> tensor<1x32x32xf32>
    %product = linalg.batch_matmul
        ins(%lhs_b, %rhs_b : tensor<1x32x64xf16>, tensor<1x64x32xf16>)
        outs(%filled : tensor<1x32x32xf32>) -> tensor<1x32x32xf32>
    %out_b = tensor.extract_slice %shared[%b, 0, 0] [1, 32, 32] [1, 1, 1]
        : tensor<4x32x32xf16> to tensor<1x32x32xf16>
    %rounded = linalg.generic {
        indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                         affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
        iterator_types = ["parallel", "parallel", "parallel"]}
        ins(%product : tensor<1x32x32xf32>) outs(%out_b : tensor<1x32x32xf16>) {
    ^bb0(%in: f32, %out: f16):
      %h = arith.truncf %in : f32 to f16
      linalg.yield %h : f16
    } -> tensor<1x32x32xf16>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %rounded into %shared[%b, 0, 0] [1, 32, 32] [1, 1, 1]
          : tensor<1x32x32xf16> into tensor<4x32x32xf16>
    }
  }
  return %result : tensor<4x32x32xf16>
}

// -----

// In a loop whose f32 init is one batch of a VTCM value outside it, the new
// f16 VTCM value has that batch's shape and is created in the loop, so that a
// consumer that also transposes (attention P·V) reads it per iteration (from
// the tilefuse branch's read_out_f16_sliced_like_f32_accumulator).

// CHECK-LABEL: func.func @narrow_transposing_consumer(
// CHECK:       scf.forall
// CHECK:         iree_hexagon.hmx.tensor_unpack {{.*}} outs(%{{.*}} : tensor<32x1x32xf16>) <mode = overwrite, permutation = [1, 0, 2]>
// CHECK-NOT:     linalg.generic
// CHECK-NOT:     arith.truncf
// CHECK-NOT:   xf32>
func.func @narrow_transposing_consumer(
    %lhs: tensor<4x32x64xf16>, %rhs: tensor<4x64x32xf16>)
    -> tensor<32x4x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<4x32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<4x64x32xf16>
  %acc = iree_hexagon.vtcm_empty() : tensor<4x32x32xf32>
  %output = iree_hexagon.vtcm_empty() : tensor<32x4x32xf16>
  %result = scf.forall (%b) in (4) shared_outs(%shared = %output)
      -> (tensor<32x4x32xf16>) {
    %lhs_b = tensor.extract_slice %lhs_vtcm[%b, 0, 0] [1, 32, 64] [1, 1, 1]
        : tensor<4x32x64xf16> to tensor<1x32x64xf16>
    %rhs_b = tensor.extract_slice %rhs_vtcm[%b, 0, 0] [1, 64, 32] [1, 1, 1]
        : tensor<4x64x32xf16> to tensor<1x64x32xf16>
    %acc_b = tensor.extract_slice %acc[%b, 0, 0] [1, 32, 32] [1, 1, 1]
        : tensor<4x32x32xf32> to tensor<1x32x32xf32>
    %filled = linalg.fill ins(%zero : f32) outs(%acc_b : tensor<1x32x32xf32>)
        -> tensor<1x32x32xf32>
    %product = linalg.batch_matmul
        ins(%lhs_b, %rhs_b : tensor<1x32x64xf16>, tensor<1x64x32xf16>)
        outs(%filled : tensor<1x32x32xf32>) -> tensor<1x32x32xf32>
    %out_b = tensor.extract_slice %shared[0, %b, 0] [32, 1, 32] [1, 1, 1]
        : tensor<32x4x32xf16> to tensor<32x1x32xf16>
    %rounded = linalg.generic {
        indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                         affine_map<(d0, d1, d2) -> (d1, d0, d2)>],
        iterator_types = ["parallel", "parallel", "parallel"]}
        ins(%product : tensor<1x32x32xf32>) outs(%out_b : tensor<32x1x32xf16>) {
    ^bb0(%in: f32, %out: f16):
      %h = arith.truncf %in : f32 to f16
      linalg.yield %h : f16
    } -> tensor<32x1x32xf16>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %rounded into %shared[0, %b, 0] [32, 1, 32] [1, 1, 1]
          : tensor<32x1x32xf16> into tensor<32x4x32xf16>
    }
  }
  return %result : tensor<32x4x32xf16>
}

// -----

//===----------------------------------------------------------------------===//
// Negative cases.
//===----------------------------------------------------------------------===//

// A -0.0 init is read: -0.0 + x differs from x for x = +0.0 only in sign, but
// -0.0 is not +0.0, and the init is kept. Accumulate.

// CHECK-LABEL: func.func @accumulate_negative_zero_init(
// CHECK:       %[[INIT:.+]] = linalg.fill
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[INIT]] : tensor<32x32xf32>) <mode = accumulate>
// CHECK:       arith.truncf
func.func @accumulate_negative_zero_init(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xf16> {
  %neg_zero = arith.constant -0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%neg_zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// A nonzero init is part of the result. Accumulate.

// CHECK-LABEL: func.func @accumulate_nonzero_init(
// CHECK:       %[[INIT:.+]] = linalg.fill
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[INIT]] : tensor<32x32xf32>) <mode = accumulate>
func.func @accumulate_nonzero_init(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xf32> {
  %one = arith.constant 1.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%one : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}

// -----

// A broadcast bias as init. Accumulate.

// CHECK-LABEL: func.func @accumulate_bias_init(
// CHECK:       %[[BIAS:.+]] = linalg.generic
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[BIAS]] : tensor<32x32xf32>) <mode = accumulate>
func.func @accumulate_bias_init(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>, %bias: tensor<32xf32>)
    -> tensor<32x32xf32> {
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %broadcast = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%bias : tensor<32xf32>) outs(%init : tensor<32x32xf32>) {
  ^bb0(%b: f32, %out: f32):
    linalg.yield %b : f32
  } -> tensor<32x32xf32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%broadcast : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result : tensor<32x32xf32>
}

// -----

// The fill also has another use, so it stays, and so does the init it gives
// the matmul. Accumulate.

// CHECK-LABEL: func.func @accumulate_fill_with_other_uses(
// CHECK:       %[[INIT:.+]] = linalg.fill
// CHECK:       %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[INIT]] : tensor<32x32xf32>) <mode = accumulate>
// CHECK:       return %[[READ]], %[[INIT]]
func.func @accumulate_fill_with_other_uses(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>)
    -> (tensor<32x32xf32>, tensor<32x32xf32>) {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %result, %filled : tensor<32x32xf32>, tensor<32x32xf32>
}

// -----

// A hand-written K split: each matmul takes half of K from slices of the
// staged operands. The modes are chosen per chunk and do not depend on K being
// whole: the first chunk's init is a +0.0 fill used only by it, so it is
// overwritten (equal to accumulating into +0.0, for any K); its result feeds
// the second chunk, not only a rounding, so it is not narrowed. The second
// chunk accumulates into the first, and the truncf stays.

// CHECK-LABEL: func.func @accumulate_split_k(
// CHECK:       %[[INIT:.+]] = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
// CHECK-NOT:   linalg.fill
// CHECK:       %[[FIRST:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[INIT]] : tensor<32x32xf32>) <mode = overwrite>
// CHECK:       %[[SECOND:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[FIRST]] : tensor<32x32xf32>) <mode = accumulate>
// CHECK:       arith.truncf
func.func @accumulate_split_k(
    %lhs: tensor<32x128xf16>, %rhs: tensor<128x32xf16>) -> tensor<32x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x128xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<128x32xf16>
  %lhs_0 = tensor.extract_slice %lhs_vtcm[0, 0] [32, 64] [1, 1]
      : tensor<32x128xf16> to tensor<32x64xf16>
  %rhs_0 = tensor.extract_slice %rhs_vtcm[0, 0] [64, 32] [1, 1]
      : tensor<128x32xf16> to tensor<64x32xf16>
  %lhs_1 = tensor.extract_slice %lhs_vtcm[0, 64] [32, 64] [1, 1]
      : tensor<32x128xf16> to tensor<32x64xf16>
  %rhs_1 = tensor.extract_slice %rhs_vtcm[64, 0] [64, 32] [1, 1]
      : tensor<128x32xf16> to tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %first = linalg.matmul
      ins(%lhs_0, %rhs_0 : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %second = linalg.matmul
      ins(%lhs_1, %rhs_1 : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%first : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%second : tensor<32x32xf32>) outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// The external review's case: which half of K goes first is chosen at run
// time (`arith.select`), so no slice shows which part of K a chunk takes. The
// modes do not need to know: the first chunk is overwritten into its +0.0
// init, the second accumulates into it, and the truncf of the sum stays.

// CHECK-LABEL: func.func @split_k_selected_order(
// CHECK:       %[[INIT:.+]] = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
// CHECK-NOT:   linalg.fill
// CHECK:       %[[FIRST:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[INIT]] : tensor<32x32xf32>) <mode = overwrite>
// CHECK:       %[[SECOND:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} outs(%[[FIRST]] : tensor<32x32xf32>) <mode = accumulate>
// CHECK:       arith.truncf
// CHECK-NOT:   iree_hexagon.hmx.tensor_unpack {{.*}} -> tensor<32x32xf16>
func.func @split_k_selected_order(
    %lhs: tensor<32x128xf16>, %rhs: tensor<128x32xf16>, %low_first: i1)
    -> tensor<32x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x128xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<128x32xf16>
  %lhs_low = tensor.extract_slice %lhs_vtcm[0, 0] [32, 64] [1, 1]
      : tensor<32x128xf16> to tensor<32x64xf16>
  %rhs_low = tensor.extract_slice %rhs_vtcm[0, 0] [64, 32] [1, 1]
      : tensor<128x32xf16> to tensor<64x32xf16>
  %lhs_high = tensor.extract_slice %lhs_vtcm[0, 64] [32, 64] [1, 1]
      : tensor<32x128xf16> to tensor<32x64xf16>
  %rhs_high = tensor.extract_slice %rhs_vtcm[64, 0] [64, 32] [1, 1]
      : tensor<128x32xf16> to tensor<64x32xf16>
  %lhs_0 = arith.select %low_first, %lhs_low, %lhs_high : tensor<32x64xf16>
  %rhs_0 = arith.select %low_first, %rhs_low, %rhs_high : tensor<64x32xf16>
  %lhs_1 = arith.select %low_first, %lhs_high, %lhs_low : tensor<32x64xf16>
  %rhs_1 = arith.select %low_first, %rhs_high, %rhs_low : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %first = linalg.matmul
      ins(%lhs_0, %rhs_0 : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %second = linalg.matmul
      ins(%lhs_1, %rhs_1 : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%first : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%second : tensor<32x32xf32>) outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// A truncf with an explicit rounding mode is not the to-nearest-even rounding
// the read-out does. Overwrite (the +0.0 init is still not needed), truncf kept.

// CHECK-LABEL: func.func @overwrite_truncf_rounding_mode(
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} <mode = overwrite> {{.*}} -> tensor<32x32xf32>
// CHECK:       arith.truncf {{.*}} toward_zero
func.func @overwrite_truncf_rounding_mode(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in toward_zero : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// bf16 is not the read-out's type. Overwrite, truncf kept.

// CHECK-LABEL: func.func @overwrite_truncf_to_bf16(
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} <mode = overwrite> {{.*}} -> tensor<32x32xf32>
// CHECK:       arith.truncf {{.*}} : f32 to bf16
func.func @overwrite_truncf_to_bf16(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xbf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xbf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%dest : tensor<32x32xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %rounded = arith.truncf %in : f32 to bf16
    linalg.yield %rounded : bf16
  } -> tensor<32x32xbf16>
  return %result : tensor<32x32xbf16>
}

// -----

// The f32 result has a second use (it is also returned). Overwrite, truncf
// kept.

// CHECK-LABEL: func.func @overwrite_second_use(
// CHECK:       %[[READ:.+]] = iree_hexagon.hmx.tensor_unpack {{.*}} <mode = overwrite> {{.*}} -> tensor<32x32xf32>
// CHECK:       linalg.generic {{.*}} ins(%[[READ]] : tensor<32x32xf32>)
// CHECK:         arith.truncf
// CHECK:       return {{.*}}, %[[READ]]
func.func @overwrite_second_use(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>)
    -> (tensor<32x32xf16>, tensor<32x32xf32>) {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %rounded = arith.truncf %in : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<32x32xf16>
  return %result, %product : tensor<32x32xf16>, tensor<32x32xf32>
}

// -----

// A payload that also uses the value as f32 needs the f32 read-out.

// CHECK-LABEL: func.func @overwrite_f32_payload_use(
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}} <mode = overwrite> {{.*}} -> tensor<32x32xf32>
// CHECK:       arith.mulf {{.*}} : f32
// CHECK:       arith.truncf
func.func @overwrite_f32_payload_use(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xf16> {
  %zero = arith.constant 0.0 : f32
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf32>
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<32x32xf32>)
      -> tensor<32x32xf32>
  %product = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf32>) -> tensor<32x32xf32>
  %dest = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%product : tensor<32x32xf32>) outs(%dest : tensor<32x32xf16>) {
  ^bb0(%in: f32, %out: f16):
    %square = arith.mulf %in, %in : f32
    %rounded = arith.truncf %square : f32 to f16
    linalg.yield %rounded : f16
  } -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// CHECK-LABEL: func.func @permitted_pre_rounding_bias(
// CHECK-NOT:   linalg.fill
// CHECK:       iree_hexagon.hmx.tensor_matmul {{.*}}bias = -1.000000e+01
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}}<mode = overwrite>
// OFF-LABEL: func.func @permitted_pre_rounding_bias(
// OFF:       linalg.fill
// OFF:       iree_hexagon.hmx.tensor_unpack {{.*}}<mode = accumulate>
func.func @permitted_pre_rounding_bias(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xf16> {
  %bias = arith.constant -10.0 : f16
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %filled = linalg.fill ins(%bias : f16) outs(%init : tensor<32x32xf16>)
      -> tensor<32x32xf16>
  %result = linalg.matmul {iree_hexagon.allow_pre_rounding_bias}
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf16>) -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}

// -----

// CHECK-LABEL: func.func @strict_f16_bias(
// CHECK:       linalg.fill
// CHECK:       iree_hexagon.hmx.tensor_unpack {{.*}}<mode = accumulate>
// OFF-LABEL: func.func @strict_f16_bias(
// OFF:       linalg.fill
// OFF:       iree_hexagon.hmx.tensor_unpack {{.*}}<mode = accumulate>
func.func @strict_f16_bias(
    %lhs: tensor<32x64xf16>, %rhs: tensor<64x32xf16>) -> tensor<32x32xf16> {
  %bias = arith.constant -1.0 : f16
  %lhs_vtcm = iree_hexagon.stage_to_vtcm %lhs : tensor<32x64xf16>
  %rhs_vtcm = iree_hexagon.stage_to_vtcm %rhs : tensor<64x32xf16>
  %init = iree_hexagon.vtcm_empty() : tensor<32x32xf16>
  %filled = linalg.fill ins(%bias : f16) outs(%init : tensor<32x32xf16>)
      -> tensor<32x32xf16>
  %result = linalg.matmul
      ins(%lhs_vtcm, %rhs_vtcm : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%filled : tensor<32x32xf16>) -> tensor<32x32xf16>
  return %result : tensor<32x32xf16>
}
