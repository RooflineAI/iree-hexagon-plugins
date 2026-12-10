// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-vtcm-capacity-bytes=32768 --iree-hexagon-hmx-tile-storage=fast --mlir-print-assume-verified --mlir-disable-threading --mlir-print-ir-before=iree-hexagon-vtcm-tiling --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources -o %t.vmfb 2>&1 | FileCheck %s
// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-vtcm-capacity-bytes=32768 --iree-hexagon-hmx-tile-storage=off --compile-to=executable-configurations --mlir-print-assume-verified -o - | FileCheck %s --check-prefix=OFF

// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-vtcm-capacity-bytes=32768 --iree-hexagon-hmx-tile-storage=fast --compile-to=executable-configurations --mlir-print-assume-verified -o - | FileCheck %s --check-prefix=REUSED

// CHECK: linalg.matmul {{.*}}stage_and_pack = [0, 1]{{.*}}vtcm = [64, 64, 64]
// CHECK: vtcm_bytes = 28672
// OFF: linalg.matmul {{.*}}vtcm = [32, 32, 64]

func.func @main(%a: tensor<64x64xf16>, %b: tensor<64x64xf16>) -> tensor<64x64xf16> {
  %z = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<64x64xf16>
  %init = linalg.fill ins(%z : f16) outs(%empty : tensor<64x64xf16>) -> tensor<64x64xf16>
  %out = linalg.matmul ins(%a, %b : tensor<64x64xf16>, tensor<64x64xf16>) outs(%init : tensor<64x64xf16>) -> tensor<64x64xf16>
  return %out : tensor<64x64xf16>
}

// Both operands use the same compact staging value. The planner retains the
// disjoint estimate even with fast sharing enabled.
// REUSED-LABEL: func.func @reused_dispatch_0_matmul
// REUSED-NOT: stage_and_pack
// REUSED: vtcm = [32, 32, 64]
func.func @reused(%a: tensor<64x64xf16>) -> tensor<64x64xf16> {
  %z = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<64x64xf16>
  %init = linalg.fill ins(%z : f16) outs(%empty : tensor<64x64xf16>) -> tensor<64x64xf16>
  %out = linalg.matmul ins(%a, %a : tensor<64x64xf16>, tensor<64x64xf16>) outs(%init : tensor<64x64xf16>) -> tensor<64x64xf16>
  return %out : tensor<64x64xf16>
}
