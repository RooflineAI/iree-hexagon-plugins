// RUN: iree-opt --mlir-print-assume-verified --split-input-file --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' %s | FileCheck %s
// RUN: iree-opt --mlir-print-assume-verified --iree-hexagon-vtcm-tile-budget-bytes=6291456 --split-input-file --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' %s | FileCheck %s --check-prefix=BUDGET6

// RUN: iree-opt --mlir-print-assume-verified --split-input-file --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WARN

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", target_triple = "hexagon-unknown-unknown-elf"}>

// A slice of several batches is one 2-D DMA per batch, so the tile can span
// the batch.
// CHECK: vtcm = [4, 64, 1024, 128]
// CHECK: func.func @batch_strided(
func.func @batch_strided(%a: tensor<4x1024x128xf16>, %b: tensor<4x128x1024xf16>, %init: tensor<4x1024x1024xf32>) -> tensor<4x1024x1024xf32> attributes {hal.executable.target = #target} {
  %result = linalg.batch_matmul ins(%a, %b : tensor<4x1024x128xf16>, tensor<4x128x1024xf16>) outs(%init : tensor<4x1024x1024xf32>) -> tensor<4x1024x1024xf32>
  return %result : tensor<4x1024x1024xf32>
}

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", target_triple = "hexagon-unknown-unknown-elf"}>

// CHECK: vtcm = [16, 128, 128, 128]
// CHECK: func.func @attention(
func.func @attention(%a: tensor<16x128x128xf16>, %b: tensor<16x128x128xf16>, %init: tensor<16x128x128xf32>) -> tensor<16x128x128xf32> attributes {hal.executable.target = #target} {
  %result = linalg.batch_matmul ins(%a, %b : tensor<16x128x128xf16>, tensor<16x128x128xf16>) outs(%init : tensor<16x128x128xf32>) -> tensor<16x128x128xf32>
  return %result : tensor<16x128x128xf32>
}

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", target_triple = "hexagon-unknown-unknown-elf"}>

// CHECK: vtcm = [16, 70, 70, 128]
// CHECK: func.func @ragged(
func.func @ragged(%a: tensor<16x70x128xf16>, %b: tensor<16x128x70xf16>, %init: tensor<16x70x70xf32>) -> tensor<16x70x70xf32> attributes {hal.executable.target = #target} {
  %result = linalg.batch_matmul ins(%a, %b : tensor<16x70x128xf16>, tensor<16x128x70xf16>) outs(%init : tensor<16x70x70xf32>) -> tensor<16x70x70xf32>
  return %result : tensor<16x70x70xf32>
}

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", target_triple = "hexagon-unknown-unknown-elf"}>

// At 6 MiB the planner can stage all 128 rows of A and reuse them across N.
// BUDGET6: vtcm = [128, 32, 8192]
// BUDGET6: func.func @deep_k(
// CHECK: vtcm = [32, 32, 8192]
// CHECK: func.func @deep_k(
func.func @deep_k(%a: tensor<128x8192xf16>, %b: tensor<8192x2048xf16>, %init: tensor<128x2048xf32>) -> tensor<128x2048xf32> attributes {hal.executable.target = #target} {
  %result = linalg.matmul ins(%a, %b : tensor<128x8192xf16>, tensor<8192x2048xf16>) outs(%init : tensor<128x2048xf32>) -> tensor<128x2048xf32>
  return %result : tensor<128x2048xf32>
}


// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", target_triple = "hexagon-unknown-unknown-elf"}>

// A column stride of two survives every tile and cannot become a 2-D DMA.
// WARN: no all-DMA VTCM staging tile; selected [64, 64, 64] with budget 4194304 bytes
// WARN-SAME: op#0 linalg.matmul operand 0 (load) DDR slab 'memref<64x64xf16, strided<[128, 2], offset: ?>>'
// WARN-SAME: scalar copies on the DSP
func.func @non_unit_columns(%a: tensor<64x128xf16>, %b: tensor<64x64xf16>, %init: tensor<64x64xf32>) -> tensor<64x64xf32> attributes {hal.executable.target = #target} {
  %slice = tensor.extract_slice %a[0, 0] [64, 64] [1, 2] : tensor<64x128xf16> to tensor<64x64xf16>
  %result = linalg.matmul ins(%slice, %b : tensor<64x64xf16>, tensor<64x64xf16>) outs(%init : tensor<64x64xf32>) -> tensor<64x64xf32>
  return %result : tensor<64x64xf32>
}

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", target_triple = "hexagon-unknown-unknown-elf"}>

// A partial batch leaves gaps between rows of the physical [M, B, N] store.
// CHECK: vtcm = [32, 64, 64, 128]
// CHECK: func.func @transposed_attention_result(
func.func @transposed_attention_result(%a: tensor<32x128x128xf16>, %b: tensor<32x128x64xf16>,
    %init: tensor<32x128x64xf32>, %dst: tensor<128x32x64xf16>) -> tensor<128x32x64xf16> attributes {hal.executable.target = #target} {
  %p = linalg.batch_matmul ins(%a, %b : tensor<32x128x128xf16>, tensor<32x128x64xf16>)
      outs(%init : tensor<32x128x64xf32>) -> tensor<32x128x64xf32>
  %result = linalg.generic {indexing_maps = [affine_map<(b,m,n)->(b,m,n)>, affine_map<(b,m,n)->(m,b,n)>],
      iterator_types = ["parallel", "parallel", "parallel"]} ins(%p : tensor<32x128x64xf32>) outs(%dst : tensor<128x32x64xf16>) {
    ^bb0(%x: f32, %out: f16):
      %n = arith.truncf %x : f32 to f16
      linalg.yield %n : f16
  } -> tensor<128x32x64xf16>
  return %result : tensor<128x32x64xf16>
}
