// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-report-hmx-vtcm --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-enable-hmx-in-place --iree-hexagon-vtcm-capacity-bytes=34500 --mlir-disable-threading --mlir-print-assume-verified --mlir-print-ir-before=iree-hexagon-vtcm-tiling --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources -o %t.vmfb 2>&1 | FileCheck %s
// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false --iree-hexagon-enable-hmx-in-place --iree-hexagon-vtcm-capacity-bytes=4194304 --mlir-print-assume-verified --compile-to=executable-configurations -o - | FileCheck %s --check-prefix=ROOMY

// The compact buffers occupy 3968, 12288 and 6016 bytes after rounding
// their individual payloads. Omitting that rounding would select a schedule
// requiring 34560 bytes at a hard limit of 34500.
// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: linalg.matmul {{.*}}stage_and_pack = [
// CHECK: vtcm_bytes = [[ESTIMATE]]>
// ROOMY: linalg.matmul
// ROOMY-NOT: stage_and_pack
// ROOMY-SAME: vtcm = [31, 97, 63]

func.func @main(%a: tensor<31x63xf16>, %b: tensor<63x97xf16>) -> tensor<31x97xf16> {
   %zero = arith.constant 0.0 : f16
   %e = tensor.empty() : tensor<31x97xf16>
   %i = linalg.fill ins(%zero : f16) outs(%e : tensor<31x97xf16>) -> tensor<31x97xf16>
   %v = linalg.matmul  ins(%a, %b : tensor<31x63xf16>, tensor<63x97xf16>) outs(%i : tensor<31x97xf16>) -> tensor<31x97xf16>
   return %v : tensor<31x97xf16>
}
