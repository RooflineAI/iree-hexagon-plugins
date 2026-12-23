// RUN: iree-opt --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' \
// RUN:   --split-input-file %s | FileCheck %s

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-eabi-elf"}>

// A signed i8 matmul goes to HMX, whose output tile has 64 rows.

// CHECK-DAG: #[[ROOT:.+]] = #iree_hexagon.lowering_config<{{.*}}vector_common_parallel = [64, 32, 0], vtcm = [128, 256, 1024]>
// CHECK-DAG: #[[HMX:.+]] = #iree_codegen.translation_info<pipeline = #iree_hexagon.pipeline<HmxMatmulExpert>>
// CHECK: func.func @s8_matmul({{.*}}translation_info = #[[HMX]]
// CHECK: linalg.matmul {lowering_config = #[[ROOT]]}
func.func @s8_matmul(%lhs: tensor<128x1024xi8>, %rhs: tensor<1024x256xi8>) -> tensor<128x256xi32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<128x256xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<128x256xi32>) -> tensor<128x256xi32>
  %result = linalg.matmul ins(%lhs, %rhs : tensor<128x1024xi8>, tensor<1024x256xi8>) outs(%init : tensor<128x256xi32>) -> tensor<128x256xi32>
  return %result : tensor<128x256xi32>
}

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-eabi-elf"}>

// The kernels read signed inputs.

// CHECK-NOT: HmxMatmulExpert
// CHECK: func.func @u8_matmul(
func.func @u8_matmul(%lhs: tensor<128x1024xi8>, %rhs: tensor<1024x256xi8>) -> tensor<128x256xi32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<128x256xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<128x256xi32>) -> tensor<128x256xi32>
  %result = linalg.matmul {cast = #linalg.type_fn<cast_unsigned>} ins(%lhs, %rhs : tensor<128x1024xi8>, tensor<1024x256xi8>) outs(%init : tensor<128x256xi32>) -> tensor<128x256xi32>
  return %result : tensor<128x256xi32>
}

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-eabi-elf"}>

// With K above 32768 the accumulator could overflow the bits that are read.

// CHECK-NOT: HmxMatmulExpert
// CHECK: func.func @s8_matmul_k_too_deep(
func.func @s8_matmul_k_too_deep(%lhs: tensor<64x32800xi8>, %rhs: tensor<32800x32xi8>) -> tensor<64x32xi32> attributes {hal.executable.target = #target} {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<64x32xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<64x32xi32>) -> tensor<64x32xi32>
  %result = linalg.matmul ins(%lhs, %rhs : tensor<64x32800xi8>, tensor<32800x32xi8>) outs(%init : tensor<64x32xi32>) -> tensor<64x32xi32>
  return %result : tensor<64x32xi32>
}
