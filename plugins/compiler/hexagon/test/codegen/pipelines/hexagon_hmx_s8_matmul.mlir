// RUN: iree-compile %s --iree-hal-target-device=hexagon --iree-hexagon-v=79 --iree-opt-data-tiling=false \
// RUN:   --iree-hexagon-report-hmx-vtcm --mlir-disable-threading \
// RUN:   --mlir-print-ir-after=iree-hexagon-annotate-dispatch-resources,iree-hexagon-convert-to-llvm -o %t.vmfb 2>&1 | FileCheck %s

// A quantized linear layer: an i8 matmul whose epilogue scales the i32 result
// to f16. It runs on HMX and allocates the VTCM that planning estimated.

// CHECK: estimated VTCM bytes: [[ESTIMATE:[0-9]+]]
// CHECK: hmx = true, threads = 1, vtcm_bytes = [[ESTIMATE]]>
// CHECK-NOT: call @iree_hexagon_hmx_acc_setup_read
// CHECK: llvm.call @iree_hexagon_hmx_pack_s8(
// CHECK: llvm.call @iree_hexagon_hmx_pack_s8(
// CHECK: llvm.call @iree_hexagon_hmx_acc_clear_s8(
// CHECK: llvm.call @iree_hexagon_hmx_mma_s8(
// CHECK: llvm.call @iree_hexagon_hmx_acc_read_s32(
// CHECK: llvm.call @iree_hexagon_hmx_unpack_s32_to_s32(
func.func @s8_linear(%a: tensor<128x1024xi8>, %b: tensor<256x1024xi8>, %sa: tensor<128xf32>, %sb: tensor<256xf32>) -> tensor<128x256xf16> {
  %zero = arith.constant 0 : i32
  %e = tensor.empty() : tensor<128x256xi32>
  %i = linalg.fill ins(%zero : i32) outs(%e : tensor<128x256xi32>) -> tensor<128x256xi32>
  %p = linalg.matmul indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (n, k)>, affine_map<(m, n, k) -> (m, n)>]
      ins(%a, %b : tensor<128x1024xi8>, tensor<256x1024xi8>) outs(%i : tensor<128x256xi32>) -> tensor<128x256xi32>
  %o = tensor.empty() : tensor<128x256xf16>
  %r = linalg.generic {indexing_maps = [affine_map<(m, n) -> (m, n)>, affine_map<(m, n) -> (m)>, affine_map<(m, n) -> (n)>, affine_map<(m, n) -> (m, n)>],
                       iterator_types = ["parallel", "parallel"]}
      ins(%p, %sa, %sb : tensor<128x256xi32>, tensor<128xf32>, tensor<256xf32>) outs(%o : tensor<128x256xf16>) {
  ^bb0(%x: i32, %s: f32, %t: f32, %out: f16):
    %0 = arith.sitofp %x : i32 to f32
    %1 = arith.mulf %0, %s : f32
    %2 = arith.mulf %1, %t : f32
    %3 = arith.truncf %2 : f32 to f16
    linalg.yield %3 : f16
  } -> tensor<128x256xf16>
  return %r : tensor<128x256xf16>
}
