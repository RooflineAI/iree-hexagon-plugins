// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-vtcm-capacity-bytes=32768 --mlir-print-assume-verified --mlir-disable-threading --mlir-print-ir-before=iree-hexagon-vtcm-tiling --mlir-print-ir-after=iree-hexagon-expand-hmx-matmul,iree-hexagon-annotate-dispatch-resources -o %t.vmfb 2>&1 | FileCheck %s
// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-vtcm-capacity-bytes=32768 --iree-hexagon-enable-hmx-in-place=false --compile-to=executable-configurations --mlir-print-assume-verified -o - | FileCheck %s --check-prefix=OFF

// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-vtcm-capacity-bytes=32768 --iree-hexagon-enable-hmx-in-place --compile-to=executable-configurations --mlir-print-assume-verified -o - | FileCheck %s --check-prefix=REUSED

// CHECK: linalg.matmul {{.*}}pack_in_staging_buffer = [0, 1]{{.*}}vtcm = [64, 64, 64]
// CHECK: iree_hexagon.hmx.pack ins({{.*}}) <dim = {{[01]}}, rows = 64, cols = 64>
// CHECK: iree_hexagon.hmx.unpack ins({{.*}}) outs({{.*}}) <mode = overwrite>
// CHECK: vtcm_bytes = 28672
// OFF: linalg.matmul {{.*}}vtcm = [32, 32, 64]

func.func @main(%a: tensor<64x64xf16>, %b: tensor<64x64xf16>) -> tensor<64x64xf16> {
  %z = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<64x64xf16>
  %init = linalg.fill ins(%z : f16) outs(%empty : tensor<64x64xf16>) -> tensor<64x64xf16>
  %out = linalg.matmul ins(%a, %b : tensor<64x64xf16>, tensor<64x64xf16>) outs(%init : tensor<64x64xf16>) -> tensor<64x64xf16>
  return %out : tensor<64x64xf16>
}

// Both operands read the same 64x64 slice of one value, which is staged once.
// The planner does not pack in a staging buffer that both operands read.
// REUSED-LABEL: func.func @reused_dispatch_0_matmul
// REUSED-NOT: pack_in_staging_buffer
// REUSED: vtcm = [64, 64, 64]
func.func @reused(%a: tensor<64x64xf16>) -> tensor<64x64xf16> {
  %z = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<64x64xf16>
  %init = linalg.fill ins(%z : f16) outs(%empty : tensor<64x64xf16>) -> tensor<64x64xf16>
  %out = linalg.matmul ins(%a, %a : tensor<64x64xf16>, tensor<64x64xf16>) outs(%init : tensor<64x64xf16>) -> tensor<64x64xf16>
  return %out : tensor<64x64xf16>
}
