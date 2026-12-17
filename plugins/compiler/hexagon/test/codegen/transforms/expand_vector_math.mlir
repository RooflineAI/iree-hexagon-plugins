// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-hexagon-expand-vector-math))" %s | FileCheck %s
// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-hexagon-expand-vector-math{high-precision=true}))" %s | FileCheck %s --check-prefix=HIGH

// Rounding becomes integer ops on the bits, for every float type.

// CHECK-LABEL: func.func @rounding(
// CHECK-NOT:     math.
// CHECK:         arith.bitcast %{{.*}} : vector<32xf32> to vector<32xi32>
// CHECK:         arith.bitcast %{{.*}} : vector<64xf16> to vector<64xi16>
// CHECK:         arith.bitcast %{{.*}} : vector<64xbf16> to vector<64xi16>
// CHECK-NOT:     math.
// CHECK:         return
func.func @rounding(%a: vector<32xf32>, %b: vector<64xf16>, %c: vector<64xbf16>, %d: vector<3x32xf32>)
    -> (vector<32xf32>, vector<64xf16>, vector<64xbf16>, vector<3x32xf32>) {
  %0 = math.floor %a : vector<32xf32>
  %1 = math.ceil %b : vector<64xf16>
  %2 = math.trunc %c : vector<64xbf16>
  %3 = math.roundeven %d : vector<3x32xf32>
  return %0, %1, %2, %3 : vector<32xf32>, vector<64xf16>, vector<64xbf16>, vector<3x32xf32>
}

// -----

// CHECK-LABEL: func.func @fma(
//  CHECK-SAME:     %[[A:.+]]: vector<32xf32>, %[[B:.+]]: vector<32xf32>, %[[C:.+]]: vector<32xf32>)
//       CHECK:   %[[MUL:.+]] = arith.mulf %[[A]], %[[B]] : vector<32xf32>
//       CHECK:   %[[ADD:.+]] = arith.addf %[[MUL]], %[[C]] : vector<32xf32>
//       CHECK:   return %[[ADD]]
func.func @fma(%a: vector<32xf32>, %b: vector<32xf32>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = math.fma %a, %b, %c : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// f32 division takes three Newton steps and one product with the numerator.
// High precision adds the residual correction, in qf32.

// CHECK-LABEL: func.func @div_f32(
//   CHECK-NOT:   arith.divf
// CHECK-COUNT-3: arith.subf
//   CHECK-NOT:   arith.subf
//   CHECK-NOT:   llvm.call_intrinsic
//       CHECK:   return
//  HIGH-LABEL: func.func @div_f32(
//        HIGH:   llvm.call_intrinsic "llvm.hexagon.V6.vsub.qf32.mix.128B"
//        HIGH:   return
func.func @div_f32(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = arith.divf %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// f16 division goes through f32, where two steps are enough.

// CHECK-LABEL: func.func @div_f16(
// CHECK-COUNT-2: arith.extf {{.*}} : vector<64xf16> to vector<64xf32>
// CHECK-COUNT-2: arith.subf
//   CHECK-NOT:   arith.subf
//       CHECK:   arith.truncf {{.*}} : vector<64xf32> to vector<64xf16>
func.func @div_f16(%a: vector<64xf16>, %b: vector<64xf16>) -> vector<64xf16>
    attributes {hal.executable.target = #v79} {
  %0 = arith.divf %a, %b : vector<64xf16>
  return %0 : vector<64xf16>
}

// -----

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// The last coefficient tells the polynomial's degree: 5, or 6 with high
// precision.

// CHECK-LABEL: func.func @exp_f32(
//   CHECK-NOT:   math.exp
//   CHECK-DAG:   arith.constant 1007145997 : i32
//       CHECK:   llvm.call_intrinsic "llvm.hexagon.V6.vmpy.rt.sf.128B"
//       CHECK:   return
func.func @exp_f32(%a: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = math.exp %a : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// CHECK-LABEL: func.func @exp_f16(
//       CHECK:   arith.extf {{.*}} : vector<64xf16> to vector<64xf32>
//       CHECK:   llvm.call_intrinsic "llvm.hexagon.V6.vmpy.qf32.128B"
//       CHECK:   arith.truncf {{.*}} : vector<64xf32> to vector<64xf16>
func.func @exp_f16(%a: vector<64xf16>) -> vector<64xf16>
    attributes {hal.executable.target = #v79} {
  %0 = math.exp %a : vector<64xf16>
  return %0 : vector<64xf16>
}

// -----

// The intrinsics exp needs are not there before v79 or with 64-byte vectors.

#v75 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv75,+hvx-length128b", native_vector_size = 128 : i64}>
#short = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length64b", native_vector_size = 64 : i64}>

// CHECK-LABEL: func.func @exp_v75(
//       CHECK:   math.exp {{.*}} : vector<32xf32>
func.func @exp_v75(%a: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v75} {
  %0 = math.exp %a : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: func.func @exp_short_vectors(
//       CHECK:   math.exp {{.*}} : vector<32xf32>
func.func @exp_short_vectors(%a: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #short} {
  %0 = math.exp %a : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// Scalars have native instructions or one library call, and an exp on part of
// an HVX vector is left to iree-codegen-math-transform.

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// CHECK-LABEL: func.func @unchanged(
//       CHECK:   math.floor {{.*}} : f32
//       CHECK:   math.fma {{.*}} : f32
//       CHECK:   arith.divf {{.*}} : f32
//       CHECK:   math.exp {{.*}} : vector<8xf32>
func.func @unchanged(%a: f32, %b: f32, %c: f32, %d: vector<8xf32>) -> (f32, f32, f32, vector<8xf32>)
    attributes {hal.executable.target = #v79} {
  %0 = math.floor %a : f32
  %1 = math.fma %a, %b, %c : f32
  %2 = arith.divf %a, %b : f32
  %3 = math.exp %d : vector<8xf32>
  return %0, %1, %2, %3 : f32, f32, f32, vector<8xf32>
}
