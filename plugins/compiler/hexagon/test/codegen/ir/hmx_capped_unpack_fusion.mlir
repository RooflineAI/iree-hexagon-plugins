// RUN: iree-opt --mlir-print-assume-verified --canonicalize --transform-interpreter %s | FileCheck %s

// The consumer takes at most %limit rows from each 32-row block. Canonicalizing
// the two minima combines the consumer's cap with the ordinary boundary clip.
// After fusion, the row count passed to @consume must still depend on %limit.
module attributes {transform.with_named_sequence} {
  func.func private @consume(tensor<1x?x32xf32>)

  // CHECK-LABEL: func.func @unpack_capped_rows(
  // CHECK-SAME:    %[[LIMIT:[a-zA-Z0-9]+]]: index
  // CHECK:       scf.for %[[IV:[a-zA-Z0-9]+]] =
  // CHECK:         %[[ROWS:.+]] = affine.min {{.*}}(%[[IV]])[%[[LIMIT]]]
  // CHECK:         %[[SLICE:.+]] = tensor.extract_slice {{.*}}[1, %[[ROWS]], 32]
  // CHECK:         func.call @consume(%[[SLICE]])
  func.func @unpack_capped_rows(%grid: tensor<2x2x1x16x32x2xf16>,
                                %dest: tensor<2x35x32xf32>, %limit: index) {
    %matrix = iree_hexagon.hmx.tensor_unpack
        ins(%grid : tensor<2x2x1x16x32x2xf16>)
        outs(%dest : tensor<2x35x32xf32>)
        <mode = overwrite> -> tensor<2x35x32xf32>
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c35 = arith.constant 35 : index
    scf.for %iv = %c0 to %c35 step %c32 {
      %boundary = affine.min affine_map<(d0) -> (32, 35 - d0)> (%iv)
      %rows = affine.min affine_map<(d0, d1) -> (d0, d1)> (%boundary, %limit)
      %slice = tensor.extract_slice %matrix[0, %iv, 0] [1, %rows, 32] [1, 1, 1]
          : tensor<2x35x32xf32> to tensor<1x?x32xf32>
      func.call @consume(%slice) : (tensor<1x?x32xf32>) -> ()
    }
    return
  }

  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %unpack = transform.structured.match ops{["iree_hexagon.hmx.tensor_unpack"]} in %root
        : (!transform.any_op) -> !transform.any_op
    %loop = transform.structured.match ops{["scf.for"]} in %root
        : (!transform.any_op) -> !transform.any_op
    %fused, %containing = transform.structured.fuse_into_containing_op %unpack into %loop
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
