// Shapes the VTCM tile search must plan without crashing, hanging or
// overflowing: many loops with two candidate tiles each, i1 elements, an
// empty iteration domain, and dynamic extents with no upper bound.

// RUN: iree-opt --split-input-file --iree-hexagon-report-vtcm-plan \
// RUN:   --pass-pipeline='builtin.module(iree-hexagon-select-lowering-strategy)' \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s

// Thirteen loops of extent 2 give 8192 tile combinations, over the search's
// limit of 4096; pruning must still make progress.
// CHECK: VTCM plan @many_dims tile={{\[}}2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]

// An i1 element takes a byte.
// CHECK: VTCM plan @i1_convert tile={{\[}}256, 1024]
// CHECK: VTCM plan @i1_convert_direct tile={{\[}}1024, 256]

// An empty iteration domain stages nothing and keeps no VTCM plan.
// CHECK-NOT: VTCM plan @empty

// Four unbounded extents: products of their trips saturate instead of
// overflowing. With dynamic strides, no slice is provably rows, so every copy
// counts as a scalar copy.
// CHECK: VTCM plan @dyn4 tile={{\[}}1, 1, 1, 1024]
// CHECK-NOT: estimated VTCM bytes: -

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @many_dims(%a: tensor<2x2x2x2x2x2x2x2x2x2x2x2x2xf16>) -> tensor<2x2x2x2x2x2x2x2x2x2x2x2x2xf16> attributes {hal.executable.target = #target} {
  %e = tensor.empty() : tensor<2x2x2x2x2x2x2x2x2x2x2x2x2xf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12) -> (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12)>, affine_map<(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12) -> (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel", "parallel", "parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%a : tensor<2x2x2x2x2x2x2x2x2x2x2x2x2xf16>) outs(%e : tensor<2x2x2x2x2x2x2x2x2x2x2x2x2xf16>) {
  ^bb0(%x: f16, %o: f16):
    %s = arith.addf %x, %x : f16
    linalg.yield %s : f16
  } -> tensor<2x2x2x2x2x2x2x2x2x2x2x2x2xf16>
  return %r : tensor<2x2x2x2x2x2x2x2x2x2x2x2x2xf16>
}

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @i1_convert(%a: tensor<1024x256xi1>) -> tensor<256x1024xf16> attributes {hal.executable.target = #target} {
  %e = tensor.empty() : tensor<256x1024xf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%a : tensor<1024x256xi1>) outs(%e : tensor<256x1024xf16>) {
  ^bb0(%x: i1, %o: f16):
    %s = arith.uitofp %x : i1 to f16
    linalg.yield %s : f16
  } -> tensor<256x1024xf16>
  return %r : tensor<256x1024xf16>
}
func.func @i1_convert_direct(%a: tensor<1024x256xi1>) -> tensor<1024x256xf16> attributes {hal.executable.target = #target} {
  %e = tensor.empty() : tensor<1024x256xf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%a : tensor<1024x256xi1>) outs(%e : tensor<1024x256xf16>) {
  ^bb0(%x: i1, %o: f16):
    %s = arith.uitofp %x : i1 to f16
    linalg.yield %s : f16
  } -> tensor<1024x256xf16>
  return %r : tensor<1024x256xf16>
}

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @empty(%a: tensor<0x256xf16>) -> tensor<0x256xf16> attributes {hal.executable.target = #target} {
  %e = tensor.empty() : tensor<0x256xf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%a : tensor<0x256xf16>) outs(%e : tensor<0x256xf16>) {
  ^bb0(%x: f16, %o: f16):
    %s = arith.addf %x, %x : f16
    linalg.yield %s : f16
  } -> tensor<0x256xf16>
  return %r : tensor<0x256xf16>
}

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", max_stack_allocation_size = 16384 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @dyn4(%a: tensor<?x?x?x?xf32>) -> tensor<?x?x?x?xf32> attributes {hal.executable.target = #target} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %d0 = tensor.dim %a, %c0 : tensor<?x?x?x?xf32>
  %d1 = tensor.dim %a, %c1 : tensor<?x?x?x?xf32>
  %d2 = tensor.dim %a, %c2 : tensor<?x?x?x?xf32>
  %d3 = tensor.dim %a, %c3 : tensor<?x?x?x?xf32>
  %e = tensor.empty(%d0, %d1, %d2, %d3) : tensor<?x?x?x?xf32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%a : tensor<?x?x?x?xf32>) outs(%e : tensor<?x?x?x?xf32>) {
  ^bb0(%x: f32, %o: f32):
    %s = arith.addf %x, %x : f32
    linalg.yield %s : f32
  } -> tensor<?x?x?x?xf32>
  return %r : tensor<?x?x?x?xf32>
}
