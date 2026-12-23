// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-hexagon-math-transform))" %s | FileCheck %s
// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-hexagon-math-transform{expand-vector-math=false}))" %s | FileCheck %s --check-prefix=IREE

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// Rounding becomes integer ops on the bits. floor rounds negative values away
// from zero, ceil the others.

// Below one, where the exponent is negative, floor gives -1 for a negative
// nonzero value and a zero of the value's sign otherwise.

// CHECK-LABEL: func.func @floor_f32(
//   CHECK-NOT:   math.
//   CHECK-DAG:   %[[ONE:.+]] = arith.constant dense<1065353216> : vector<32xi32>
//   CHECK-DAG:   %[[BIAS:.+]] = arith.constant dense<127> : vector<32xi32>
//   CHECK-DAG:   %[[SIGNBIT:.+]] = arith.constant dense<-2147483648> : vector<32xi32>
//   CHECK-DAG:   %[[ABS:.+]] = arith.constant dense<2147483647> : vector<32xi32>
//   CHECK-DAG:   %[[ZERO:.+]] = arith.constant dense<0> : vector<32xi32>
//       CHECK:   %[[BITS:.+]] = arith.bitcast %{{.*}} : vector<32xf32> to vector<32xi32>
//       CHECK:   %[[MAG:.+]] = arith.andi %[[BITS]], %[[ABS]]
//       CHECK:   %[[SIGN:.+]] = arith.andi %[[BITS]], %[[SIGNBIT]]
//       CHECK:   %[[EXP:.+]] = arith.subi %{{.*}}, %[[BIAS]]
//       CHECK:   %[[SIGNEDONE:.+]] = arith.ori %[[SIGN]], %[[ONE]]
//       CHECK:   %[[NEG:.+]] = arith.cmpi slt, %[[BITS]], %[[ZERO]] : vector<32xi32>
//       CHECK:   %[[NONZERO:.+]] = arith.cmpi ne, %[[MAG]], %[[ZERO]]
//       CHECK:   %[[AWAY:.+]] = arith.andi %[[NEG]], %[[NONZERO]]
//       CHECK:   %[[SMALL:.+]] = arith.select %[[AWAY]], %[[SIGNEDONE]], %[[SIGN]]
//       CHECK:   %[[BELOWONE:.+]] = arith.cmpi slt, %[[EXP]], %[[ZERO]]
//       CHECK:   %[[R:.+]] = arith.select %[[BELOWONE]], %[[SMALL]], %{{.+}}
//   CHECK-NOT:   math.
//       CHECK:   arith.bitcast %[[R]] : vector<32xi32> to vector<32xf32>
func.func @floor_f32(%a: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = math.floor %a : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: func.func @ceil_f16(
//   CHECK-NOT:   math.
//       CHECK:   %[[ZERO:.+]] = arith.constant dense<0> : vector<64xi16>
//       CHECK:   %[[BITS:.+]] = arith.bitcast %{{.*}} : vector<64xf16> to vector<64xi16>
//       CHECK:   arith.cmpi sge, %[[BITS]], %[[ZERO]] : vector<64xi16>
//   CHECK-NOT:   math.
//       CHECK:   arith.bitcast %{{.*}} : vector<64xi16> to vector<64xf16>
func.func @ceil_f16(%a: vector<64xf16>) -> vector<64xf16>
    attributes {hal.executable.target = #v79} {
  %0 = math.ceil %a : vector<64xf16>
  return %0 : vector<64xf16>
}

// Neither comparison with the sign is there for trunc.

// CHECK-LABEL: func.func @trunc_f32(
//   CHECK-NOT:   math.
//   CHECK-NOT:   arith.cmpi sge
//       CHECK:   arith.cmpi slt, %{{.*}} : vector<32xi32>
//   CHECK-NOT:   arith.cmpi
//       CHECK:   return
func.func @trunc_f32(%a: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = math.trunc %a : vector<32xf32>
  return %0 : vector<32xf32>
}

// Below one, only a magnitude above 0.5 (0x3F000000) rounds to one: 0.5 is a
// tie to zero. Above, half a unit less one, plus one for an odd integral part.

// CHECK-LABEL: func.func @roundeven_f32(
//   CHECK-NOT:   math.
//   CHECK-DAG:   %[[HALF:.+]] = arith.constant dense<1056964608> : vector<3x32xi32>
//   CHECK-DAG:   %[[ONE:.+]] = arith.constant dense<1> : vector<3x32xi32>
//       CHECK:   %[[BELOW:.+]] = arith.shrui %[[FRACTION:.+]], %[[ONE]]
//       CHECK:   %[[UNIT:.+]] = arith.addi %[[FRACTION]], %[[ONE]]
//       CHECK:   %[[UNITBIT:.+]] = arith.andi %[[BITS:.+]], %[[UNIT]]
//       CHECK:   %[[ODD:.+]] = arith.cmpi ne, %[[UNITBIT]]
//       CHECK:   %[[INC:.+]] = arith.select %[[ODD]], %[[ONE]]
//       CHECK:   %[[ADD:.+]] = arith.addi %[[BELOW]], %[[INC]]
//       CHECK:   arith.addi %[[BITS]], %[[ADD]]
//       CHECK:   arith.cmpi sgt, %{{.*}}, %[[HALF]]
func.func @roundeven_f32(%a: vector<3x32xf32>) -> vector<3x32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = math.roundeven %a : vector<3x32xf32>
  return %0 : vector<3x32xf32>
}

// -----

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>
#v75 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv75,+hvx-length128b", native_vector_size = 128 : i64}>

// CHECK-LABEL: func.func @fma_f32(
//  CHECK-SAME:     %[[A:.+]]: vector<32xf32>, %[[B:.+]]: vector<32xf32>, %[[C:.+]]: vector<32xf32>)
//       CHECK:   %[[MUL:.+]] = arith.mulf %[[A]], %[[B]] fastmath<contract> : vector<32xf32>
//       CHECK:   %[[ADD:.+]] = arith.addf %[[MUL]], %[[C]] fastmath<contract> : vector<32xf32>
//       CHECK:   return %[[ADD]]
func.func @fma_f32(%a: vector<32xf32>, %b: vector<32xf32>, %c: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = math.fma %a, %b, %c fastmath<contract> : vector<32xf32>
  return %0 : vector<32xf32>
}

// On v79, the product of two f16 is exact as a qf32 pair, and the sum is rounded
// once.

// CHECK-LABEL: func.func @fma_f16(
//   CHECK-DAG:   %[[ONE:.+]] = arith.constant dense<1006648320> : vector<32xi32>
//       CHECK:   %[[P:.+]] = llvm.call_intrinsic "llvm.hexagon.V6.vmpy.qf32.hf.128B"
//  CHECK-SAME:     -> vector<64xi32>
//       CHECK:   %[[Z:.+]] = llvm.call_intrinsic "llvm.hexagon.V6.vmpy.qf32.hf.128B"(%{{.*}}, %[[ONE]])
// CHECK-COUNT-2: llvm.call_intrinsic "llvm.hexagon.V6.vadd.qf32.128B"
//       CHECK:   %[[PAIR:.+]] = vector.shuffle
//       CHECK:   llvm.call_intrinsic "llvm.hexagon.V6.vconv.hf.qf32.128B"(%[[PAIR]])
//   CHECK-NOT:   arith.extf
//       CHECK:   return
func.func @fma_f16(%a: vector<64xf16>, %b: vector<64xf16>, %c: vector<64xf16>) -> vector<64xf16>
    attributes {hal.executable.target = #v79} {
  %0 = math.fma %a, %b, %c : vector<64xf16>
  return %0 : vector<64xf16>
}

// Before v79, the product of two f16 is exact in f32.

// CHECK-LABEL: func.func @fma_f16_v75(
// CHECK-COUNT-3: arith.extf {{.*}} : vector<64xf16> to vector<64xf32>
//       CHECK:   arith.mulf {{.*}} : vector<64xf32>
//       CHECK:   arith.addf {{.*}} : vector<64xf32>
//       CHECK:   arith.truncf {{.*}} : vector<64xf32> to vector<64xf16>
func.func @fma_f16_v75(%a: vector<64xf16>, %b: vector<64xf16>, %c: vector<64xf16>) -> vector<64xf16>
    attributes {hal.executable.target = #v75} {
  %0 = math.fma %a, %b, %c : vector<64xf16>
  return %0 : vector<64xf16>
}

// -----

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// f32 division scales divisors whose reciprocal leaves the normal range, takes
// three Newton steps, the last one as r + r (1 - y r), and multiplies. The
// seeds of a zero and an infinity are meaningless: their reciprocals are an
// infinity and a zero of the divisor's sign. A NaN needs no case, as it
// propagates through the arithmetic.

// CHECK-LABEL: func.func @div_f32(
//   CHECK-NOT:   arith.divf
//   CHECK-DAG:   %[[ZERO:.+]] = arith.constant dense<0> : vector<32xi32>
//   CHECK-DAG:   %[[INF:.+]] = arith.constant dense<2139095040> : vector<32xi32>
//   CHECK-DAG:   %[[SIGNBIT:.+]] = arith.constant dense<-2147483648> : vector<32xi32>
//   CHECK-DAG:   %[[ABS:.+]] = arith.constant dense<2147483647> : vector<32xi32>
//   CHECK-DAG:   arith.constant dense<0x4B800000> : vector<32xf32>
//   CHECK-DAG:   arith.constant dense<6.250000e-02> : vector<32xf32>
// CHECK-COUNT-3: arith.subf
//  CHECK-NEXT:   arith.mulf
//  CHECK-NEXT:   %[[NEWTON:.+]] = arith.addf
//       CHECK:   %[[MAG:.+]] = arith.andi %[[YBITS:.+]], %[[ABS]]
//       CHECK:   %[[SIGN:.+]] = arith.andi %[[YBITS]], %[[SIGNBIT]]
//       CHECK:   %[[ISINF:.+]] = arith.cmpi eq, %[[MAG]], %[[INF]]
//       CHECK:   %[[ISZERO:.+]] = arith.cmpi eq, %[[MAG]], %[[ZERO]]
//       CHECK:   %[[SIGNEDZERO:.+]] = arith.bitcast %[[SIGN]] : vector<32xi32> to vector<32xf32>
//       CHECK:   %[[R1:.+]] = arith.select %[[ISINF]], %[[SIGNEDZERO]], %[[NEWTON]]
//       CHECK:   %[[SIGNEDINFBITS:.+]] = arith.ori %[[SIGN]], %[[INF]]
//       CHECK:   %[[SIGNEDINF:.+]] = arith.bitcast %[[SIGNEDINFBITS]] : vector<32xi32> to vector<32xf32>
//       CHECK:   %[[R2:.+]] = arith.select %[[ISZERO]], %[[SIGNEDINF]], %[[R1]]
//       CHECK:   arith.mulf %{{.+}}, %[[R2]]
//   CHECK-NOT:   arith.subf
//   CHECK-NOT:   llvm.call_intrinsic
//       CHECK:   return
func.func @div_f32(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = arith.divf %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// f16 division goes through f32, where two steps are enough and no divisor
// needs scaling.

// CHECK-LABEL: func.func @div_f16(
//   CHECK-NOT:   arith.constant dense<6.250000e-02>
// CHECK-COUNT-2: arith.extf {{.*}} : vector<64xf16> to vector<64xf32>
// CHECK-COUNT-2: arith.subf
//   CHECK-NOT:   arith.subf
// CHECK-COUNT-2: arith.cmpi eq
//       CHECK:   arith.truncf {{.*}} : vector<64xf32> to vector<64xf16>
func.func @div_f16(%a: vector<64xf16>, %b: vector<64xf16>) -> vector<64xf16>
    attributes {hal.executable.target = #v79} {
  %0 = arith.divf %a, %b : vector<64xf16>
  return %0 : vector<64xf16>
}

// A divisor with an exact reciprocal stays exact.

// CHECK-LABEL: func.func @div_by_power_of_two(
//  CHECK-SAME:     %[[A:.+]]: vector<64xf16>)
//       CHECK:   %[[C:.+]] = arith.constant dense<1.250000e-01> : vector<64xf16>
//  CHECK-NEXT:   %[[R:.+]] = arith.mulf %[[A]], %[[C]] : vector<64xf16>
//  CHECK-NEXT:   return %[[R]]
func.func @div_by_power_of_two(%a: vector<64xf16>) -> vector<64xf16>
    attributes {hal.executable.target = #v79} {
  %c = arith.constant dense<8.0> : vector<64xf16>
  %0 = arith.divf %a, %c : vector<64xf16>
  return %0 : vector<64xf16>
}

// Any other constant divisor takes its correctly rounded reciprocal, computed
// at compile time, an f16 one in f32.

// CHECK-LABEL: func.func @div_by_constant_f32(
//  CHECK-SAME:     %[[A:.+]]: vector<32xf32>)
//       CHECK:   %[[C:.+]] = arith.constant dense<[1.000000e+00, 0.333333343, 1.000000e+00
//  CHECK-NEXT:   %[[R:.+]] = arith.mulf %[[A]], %[[C]] : vector<32xf32>
//  CHECK-NEXT:   return %[[R]]
func.func @div_by_constant_f32(%a: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %c = arith.constant dense<[1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0]> : vector<32xf32>
  %0 = arith.divf %a, %c : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: func.func @div_by_constant_f16(
//  CHECK-SAME:     %[[A:.+]]: vector<64xf16>)
//       CHECK:   %[[C:.+]] = arith.constant dense<0.333333343> : vector<64xf32>
//  CHECK-NEXT:   %[[W:.+]] = arith.extf %[[A]] : vector<64xf16> to vector<64xf32>
//  CHECK-NEXT:   %[[P:.+]] = arith.mulf %[[W]], %[[C]] : vector<64xf32>
//  CHECK-NEXT:   %[[R:.+]] = arith.truncf %[[P]] : vector<64xf32> to vector<64xf16>
//  CHECK-NEXT:   return %[[R]]
func.func @div_by_constant_f16(%a: vector<64xf16>) -> vector<64xf16>
    attributes {hal.executable.target = #v79} {
  %c = arith.constant dense<3.0> : vector<64xf16>
  %0 = arith.divf %a, %c : vector<64xf16>
  return %0 : vector<64xf16>
}

// -----

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// The last coefficient tells the polynomial's degree: 5. Above the logarithm of
// the largest float the result is an infinity, below that of the smallest
// normal float a zero, and a NaN, found by its bits, is returned as it is.

// CHECK-LABEL: func.func @exp_f32(
//  CHECK-SAME:     %[[X:.+]]: vector<32xf32>)
//   CHECK-NOT:   math.exp
//   CHECK-DAG:   %[[INFBITS:.+]] = arith.constant dense<2139095040> : vector<32xi32>
//   CHECK-DAG:   %[[ABS:.+]] = arith.constant dense<2147483647> : vector<32xi32>
//   CHECK-DAG:   %[[ZERO:.+]] = arith.constant dense<0.000000e+00> : vector<32xf32>
//   CHECK-DAG:   %[[LOW:.+]] = arith.constant dense<-87.3365402> : vector<32xf32>
//   CHECK-DAG:   %[[INF:.+]] = arith.constant dense<0x7F800000> : vector<32xf32>
//   CHECK-DAG:   %[[HIGH:.+]] = arith.constant dense<88.7228317> : vector<32xf32>
//       CHECK:   arith.constant 1007144910 : i32
//       CHECK:   llvm.call_intrinsic "llvm.hexagon.V6.vmpy.rt.sf.128B"
//       CHECK:   %[[OVER:.+]] = arith.cmpf ogt, %[[X]], %[[HIGH]]
//       CHECK:   %[[R1:.+]] = arith.select %[[OVER]], %[[INF]], %{{.+}}
//       CHECK:   %[[UNDER:.+]] = arith.cmpf olt, %[[X]], %[[LOW]]
//       CHECK:   %[[R2:.+]] = arith.select %[[UNDER]], %[[ZERO]], %[[R1]]
//       CHECK:   %[[XBITS:.+]] = arith.bitcast %[[X]] : vector<32xf32> to vector<32xi32>
//       CHECK:   %[[MAG:.+]] = arith.andi %[[XBITS]], %[[ABS]]
//       CHECK:   %[[NAN:.+]] = arith.cmpi ugt, %[[MAG]], %[[INFBITS]]
//       CHECK:   %[[R:.+]] = arith.select %[[NAN]], %[[X]], %[[R2]]
//       CHECK:   return %[[R]]
func.func @exp_f32(%a: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = math.exp %a : vector<32xf32>
  return %0 : vector<32xf32>
}

// The intrinsics take one HVX register each.

// CHECK-LABEL: func.func @exp_pieces(
//  CHECK-SAME:     %[[A:.+]]: vector<2x64xf32>)
//       CHECK:   %[[ROW0:.+]] = vector.extract %[[A]][0] : vector<64xf32> from vector<2x64xf32>
//       CHECK:   vector.extract_strided_slice %[[ROW0]] offsets = [0], sizes = [32], strides = [1]
//       CHECK:   vector.extract_strided_slice %{{.*}} offsets = [32], sizes = [32], strides = [1]
//       CHECK:   vector.extract %[[A]][1] : vector<64xf32> from vector<2x64xf32>
//       CHECK:   vector.insert_strided_slice %{{.*}} offsets = [0, 0], strides = [1]
//       CHECK:   vector.insert_strided_slice %{{.*}} offsets = [0, 32], strides = [1]
//       CHECK:   vector.insert_strided_slice %{{.*}} offsets = [1, 0], strides = [1]
//       CHECK:   vector.insert_strided_slice %{{.*}} offsets = [1, 32], strides = [1]
func.func @exp_pieces(%a: vector<2x64xf32>) -> vector<2x64xf32>
    attributes {hal.executable.target = #v79} {
  %0 = math.exp %a : vector<2x64xf32>
  return %0 : vector<2x64xf32>
}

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

// The intrinsics of exp need v79. Before it, exp takes IREE's polynomial, whose
// floor and fma are expanded in turn.

#v75 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv75,+hvx-length128b", native_vector_size = 128 : i64}>

// CHECK-LABEL: func.func @v75(
//   CHECK-NOT:   llvm.call_intrinsic
//   CHECK-NOT:   arith.divf
//   CHECK-NOT:   math.
//       CHECK:   return
func.func @v75(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v75} {
  %0 = arith.divf %a, %b : vector<32xf32>
  %1 = math.exp %0 : vector<32xf32>
  return %1 : vector<32xf32>
}

// -----

// LLVM has HVX float arithmetic for 128-byte vectors only.

#short = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length64b", native_vector_size = 64 : i64}>
#scalar = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "", native_vector_size = 128 : i64}>

// CHECK-LABEL: func.func @short_vectors(
//  CHECK-NEXT:   math.floor
//  CHECK-NEXT:   math.fma
//  CHECK-NEXT:   arith.divf
//  CHECK-NEXT:   return
func.func @short_vectors(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #short} {
  %0 = math.floor %a : vector<32xf32>
  %1 = math.fma %0, %b, %b : vector<32xf32>
  %2 = arith.divf %1, %b : vector<32xf32>
  return %2 : vector<32xf32>
}

// CHECK-LABEL: func.func @no_hvx(
//  CHECK-NEXT:   math.floor
//  CHECK-NEXT:   math.fma
//  CHECK-NEXT:   arith.divf
//  CHECK-NEXT:   return
func.func @no_hvx(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #scalar} {
  %0 = math.floor %a : vector<32xf32>
  %1 = math.fma %0, %b, %b : vector<32xf32>
  %2 = arith.divf %1, %b : vector<32xf32>
  return %2 : vector<32xf32>
}

// -----

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// LLVM puts half an HVX register or more in a vector, and runs less, as any
// scalar, on the scalar core.

// CHECK-LABEL: func.func @half_register(
//   CHECK-NOT:   arith.divf
func.func @half_register(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32>
    attributes {hal.executable.target = #v79} {
  %0 = arith.divf %a, %b : vector<16xf32>
  return %0 : vector<16xf32>
}

// exp takes IREE's polynomial, built from floor and fma.

// CHECK-LABEL: func.func @unchanged(
//       CHECK:   math.floor {{.*}} : f32
//       CHECK:   math.fma {{.*}} : f32
//       CHECK:   arith.divf {{.*}} : f32
//       CHECK:   math.fma {{.*}} : vector<8xf32>
//       CHECK:   arith.divf {{.*}} : vector<8xf32>
//   CHECK-NOT:   math.exp
//       CHECK:   math.floor {{.*}} : vector<8xf32>
//   CHECK-NOT:   math.exp
func.func @unchanged(%a: f32, %b: f32, %c: f32, %d: vector<8xf32>) -> (f32, vector<8xf32>)
    attributes {hal.executable.target = #v79} {
  %0 = math.floor %a : f32
  %1 = math.fma %0, %b, %c : f32
  %2 = arith.divf %1, %b : f32
  %3 = math.fma %d, %d, %d : vector<8xf32>
  %4 = arith.divf %3, %d : vector<8xf32>
  %5 = math.exp %4 : vector<8xf32>
  return %2, %5 : f32, vector<8xf32>
}

// -----

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// IREE's approximations are built from ops that are expanded in turn: nothing
// is left for LLVM to run lane by lane. HVX has math.absf.

// CHECK-LABEL: func.func @approximations(
//   CHECK-NOT:   math.{{floor|ceil|roundeven|fma|exp|tanh|erf}}
//   CHECK-NOT:   arith.divf
//       CHECK:   return
func.func @approximations(%a: vector<32xf32>, %b: vector<64xf16>) -> (vector<32xf32>, vector<64xf16>)
    attributes {hal.executable.target = #v79} {
  %0 = math.tanh %a : vector<32xf32>
  %1 = math.erf %0 : vector<32xf32>
  %2 = math.tanh %b : vector<64xf16>
  return %1, %2 : vector<32xf32>, vector<64xf16>
}

// Without the expansion, the pass does what iree-codegen-math-transform does.

//  IREE-LABEL: func.func @iree_choices(
//        IREE:   math.floor {{.*}} : vector<32xf32>
//        IREE:   math.fma {{.*}} : vector<32xf32>
//    IREE-NOT:   math.exp
//    IREE-NOT:   math.sinh
//        IREE:   return
func.func @iree_choices(%a: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = math.exp %a : vector<32xf32>
  %1 = math.sinh %0 : vector<32xf32>
  return %1 : vector<32xf32>
}

// -----

#v79 = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu_features = "+hvxv79,+hvx-length128b", native_vector_size = 128 : i64}>

// f16 tanh and erf take their own fits, in f32, on x clamped to where the f16
// result reaches one. A NaN is kept by its bits.

// CHECK-LABEL: func.func @tanh_f16(
//   CHECK-DAG:   arith.constant dense<31744> : vector<64xi16>
//   CHECK-DAG:   arith.constant dense<4.500000e+00> : vector<64xf32>
//   CHECK-DAG:   arith.constant dense<0.437064052> : vector<64xf32>
//   CHECK-NOT:   math.
//       CHECK:   arith.extf {{.*}} : vector<64xf16> to vector<64xf32>
//   CHECK-NOT:   arith.divf
//       CHECK:   arith.truncf {{.*}} : vector<64xf32> to vector<64xf16>
//       CHECK:   arith.cmpi ugt
//       CHECK:   arith.select
func.func @tanh_f16(%a: vector<64xf16>) -> vector<64xf16>
    attributes {hal.executable.target = #v79} {
  %0 = math.tanh %a : vector<64xf16>
  return %0 : vector<64xf16>
}

// CHECK-LABEL: func.func @erf_f16(
//   CHECK-DAG:   arith.constant dense<2.700000e+00> : vector<64xf32>
//   CHECK-DAG:   arith.constant dense<-8.14947441E-7> : vector<64xf32>
//   CHECK-NOT:   math.
//       CHECK:   arith.truncf {{.*}} : vector<64xf32> to vector<64xf16>
func.func @erf_f16(%a: vector<64xf16>) -> vector<64xf16>
    attributes {hal.executable.target = #v79} {
  %0 = math.erf %a : vector<64xf16>
  return %0 : vector<64xf16>
}

// f32 tanh keeps IREE's polynomial.

// CHECK-LABEL: func.func @tanh_f32(
//   CHECK-NOT:   arith.constant dense<4.500000e+00>
//       CHECK:   return
func.func @tanh_f32(%a: vector<32xf32>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = math.tanh %a : vector<32xf32>
  return %0 : vector<32xf32>
}

// i32 to f32 is one instruction per register, from v73 on.

// CHECK-LABEL: func.func @sitofp_i32_f32(
//   CHECK-NOT:   arith.sitofp
// CHECK-COUNT-2: llvm.call_intrinsic "llvm.hexagon.V6.vconv.sf.w.128B"
//   CHECK-NOT:   arith.sitofp
//  IREE-LABEL: func.func @sitofp_i32_f32(
//        IREE:   arith.sitofp
func.func @sitofp_i32_f32(%a: vector<64xi32>) -> vector<64xf32>
    attributes {hal.executable.target = #v79} {
  %0 = arith.sitofp %a : vector<64xi32> to vector<64xf32>
  return %0 : vector<64xf32>
}

// Other integer types and part of a register are left alone.

// CHECK-LABEL: func.func @sitofp_other(
//       CHECK:   arith.sitofp %{{.*}} : vector<32xi16> to vector<32xf32>
//       CHECK:   arith.sitofp %{{.*}} : vector<20xi32> to vector<20xf32>
func.func @sitofp_other(%a: vector<32xi16>, %b: vector<20xi32>)
    -> (vector<32xf32>, vector<20xf32>)
    attributes {hal.executable.target = #v79} {
  %0 = arith.sitofp %a : vector<32xi16> to vector<32xf32>
  %1 = arith.sitofp %b : vector<20xi32> to vector<20xf32>
  return %0, %1 : vector<32xf32>, vector<20xf32>
}

// A single f16 is broadcast first and extended in HVX.

// CHECK-LABEL: func.func @broadcast_of_extf(
//   CHECK-NOT:   arith.extf
//       CHECK:   vector.broadcast %{{.*}} : vector<1xf16> to vector<64xf16>
//       CHECK:   llvm.call_intrinsic "llvm.hexagon.V6.vmpy.qf32.hf.128B"
//       CHECK:   llvm.call_intrinsic "llvm.hexagon.V6.vconv.sf.qf32.128B"
//   CHECK-NOT:   arith.extf
//       CHECK:   return
func.func @broadcast_of_extf(%a: vector<1xf16>) -> vector<32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = arith.extf %a : vector<1xf16> to vector<1xf32>
  %1 = vector.broadcast %0 : vector<1xf32> to vector<32xf32>
  return %1 : vector<32xf32>
}

// A rank-two singleton cannot broadcast directly into vector<64xf16>.
// CHECK-LABEL: func.func @broadcast_of_rank_two_extf(
// CHECK:         %[[EXT:.+]] = arith.extf %{{.*}} : vector<1x1xf16> to vector<1x1xf32>
// CHECK:         vector.broadcast %[[EXT]] : vector<1x1xf32> to vector<2x32xf32>
func.func @broadcast_of_rank_two_extf(%a: vector<1x1xf16>) -> vector<2x32xf32>
    attributes {hal.executable.target = #v79} {
  %0 = arith.extf %a : vector<1x1xf16> to vector<1x1xf32>
  %1 = vector.broadcast %0 : vector<1x1xf32> to vector<2x32xf32>
  return %1 : vector<2x32xf32>
}
