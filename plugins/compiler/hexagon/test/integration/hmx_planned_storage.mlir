// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-vtcm-capacity-bytes=32768 --mlir-print-assume-verified --mlir-disable-threading --mlir-print-ir-before=iree-hexagon-vtcm-tiling --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources -o %t.vmfb 2>&1 | FileCheck %s
// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-vtcm-capacity-bytes=32768 --iree-hexagon-enable-hmx-in-place=false --compile-to=executable-configurations --mlir-print-assume-verified -o - | FileCheck %s --check-prefix=OFF

// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-vtcm-capacity-bytes=32768 --iree-hexagon-enable-hmx-in-place --compile-to=executable-configurations --mlir-print-assume-verified -o - | FileCheck %s --check-prefix=REUSED

// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-vtcm-capacity-bytes=4194304 --iree-hexagon-enable-hmx-in-place --mlir-print-assume-verified --mlir-disable-threading --iree-hexagon-defer-hmx-unpack=true --iree-hexagon-report-hmx-vtcm --mlir-print-ir-after=iree-hexagon-convert-matmul-to-hmx --mlir-print-ir-before=iree-hexagon-vtcm-tiling --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources -o %t.vmfb 2>&1 | FileCheck %s --check-prefix=DEFER

// The kernel can compact its private readout grid after tiling. The planner
// reserves the compact destination until lowering proves its last use.
// DEFER-LABEL: HMX VTCM plan @main_dispatch
// DEFER: staged operand 2: 1 x [[#COMPACT:]] = 8192
// DEFER: estimated VTCM bytes: [[#PLAN:]]
// DEFER: linalg.matmul {{.*}}pack_in_staging_buffer = [0, 1]{{.*}}unpack_after_hmx
// DEFER-COUNT-2: iree_hexagon.hmx.tensor_pack {{.*}}stage_in_place
// DEFER: vtcm_bytes = [[#PLAN - COMPACT]]>

// CHECK: linalg.matmul {{.*}}pack_in_staging_buffer = [0, 1]{{.*}}vtcm = [64, 64, 64]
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
// disjoint estimate even with sharing enabled.
// REUSED-LABEL: func.func @reused_dispatch_0_matmul
// REUSED-NOT: pack_in_staging_buffer
// REUSED: vtcm = [32, 32, 64]
func.func @reused(%a: tensor<64x64xf16>) -> tensor<64x64xf16> {
  %z = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<64x64xf16>
  %init = linalg.fill ins(%z : f16) outs(%empty : tensor<64x64xf16>) -> tensor<64x64xf16>
  %out = linalg.matmul ins(%a, %a : tensor<64x64xf16>, tensor<64x64xf16>) outs(%init : tensor<64x64xf16>) -> tensor<64x64xf16>
  return %out : tensor<64x64xf16>
}
