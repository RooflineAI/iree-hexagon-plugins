// RUN: iree-opt \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-linalg-ext-convert-attention-to-online-attention),iree-hexagon-select-lowering-strategy)' \
// RUN:   %s | FileCheck %s

// A decode step's grouped attention: three query heads per key-value head, one
// query and a runtime number of keys.
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
func.func @grouped_decode_attention(%q: tensor<1x3x3x1x64xf16>, %k: tensor<1x3x?x64xf16>, %v: tensor<1x3x?x64xf16>) -> tensor<1x3x3x1x64xf16> attributes {hal.executable.target = #target} {
  %scale = arith.constant 1.250000e-01 : f16
  %empty = tensor.empty() : tensor<1x3x3x1x64xf16>
  %result = iree_linalg_ext.attention <indexing_maps = [
      affine_map<(b, h, g, s, t, e, ev) -> (b, h, g, s, e)>,
      affine_map<(b, h, g, s, t, e, ev) -> (b, h, t, e)>,
      affine_map<(b, h, g, s, t, e, ev) -> (b, h, t, ev)>,
      affine_map<(b, h, g, s, t, e, ev) -> ()>,
      affine_map<(b, h, g, s, t, e, ev) -> (b, h, g, s, ev)>]>
      ins(%q, %k, %v, %scale : tensor<1x3x3x1x64xf16>, tensor<1x3x?x64xf16>, tensor<1x3x?x64xf16>, f16)
      outs(%empty : tensor<1x3x3x1x64xf16>) {
  ^bb0(%score: f32):
    iree_linalg_ext.yield %score : f32
  } -> tensor<1x3x3x1x64xf16>
  return %result : tensor<1x3x3x1x64xf16>
}
// The head dims stay whole. Half the register file holds 8 keys of 64 f32.
// CHECK-DAG: #[[CONFIG:.+]] = #iree_hexagon.lowering_config<distribution = [0, 0, 0, 0, 0, 0, 0], vector_common_parallel = [1, 1, 1, 1, 0, 0, 0], vector_reduction = [0, 0, 0, 0, 8, 0, 0]>
// CHECK-DAG: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_hexagon.pipeline<LinalgExtTileAndVectorize>>
// CHECK: func.func @grouped_decode_attention(
// CHECK-SAME: translation_info = #[[TRANSLATION]]
// CHECK: iree_linalg_ext.online_attention
// CHECK-SAME: lowering_config = #[[CONFIG]]
