// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-hexagon-expand-vector-math))" --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @vector_fma
//  CHECK-SAME:   %[[A:.*]]: vector<32xf32>, %[[B:.*]]: vector<32xf32>, %[[C:.*]]: vector<32xf32>
//       CHECK:   %[[MUL:.*]] = arith.mulf %[[A]], %[[B]] fastmath<contract> : vector<32xf32>
//       CHECK:   %[[ADD:.*]] = arith.addf %[[MUL]], %[[C]] fastmath<contract> : vector<32xf32>
//       CHECK:   return %[[ADD]]
func.func @vector_fma(%a: vector<32xf32>, %b: vector<32xf32>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = math.fma %a, %b, %c fastmath<contract> : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// The scalar core has a fused multiply-add.
// CHECK-LABEL: func.func @scalar_fma_unchanged
//       CHECK:   math.fma
func.func @scalar_fma_unchanged(%a: f32, %b: f32, %c: f32) -> f32 {
  %0 = math.fma %a, %b, %c : f32
  return %0 : f32
}

// -----

// CHECK-LABEL: func.func @vector_floor_f32
//  CHECK-SAME:   %[[X:.*]]: vector<32xf32>
//   CHECK-DAG:   %[[ZERO:.*]] = arith.constant dense<0> : vector<32xi32>
//   CHECK-DAG:   %[[P:.*]] = arith.constant dense<23> : vector<32xi32>
//   CHECK-DAG:   %[[EXPMASK:.*]] = arith.constant dense<255> : vector<32xi32>
//   CHECK-DAG:   %[[BIAS:.*]] = arith.constant dense<127> : vector<32xi32>
//   CHECK-DAG:   %[[FRACMASK:.*]] = arith.constant dense<8388607> : vector<32xi32>
//   CHECK-DAG:   %[[ALLONES:.*]] = arith.constant dense<-1> : vector<32xi32>
//   CHECK-DAG:   %[[ABSMASK:.*]] = arith.constant dense<2147483647> : vector<32xi32>
//   CHECK-DAG:   %[[MINUSONE:.*]] = arith.constant dense<-1082130432> : vector<32xi32>
//   CHECK-DAG:   %[[SIGN:.*]] = arith.constant dense<-2147483648> : vector<32xi32>
//       CHECK:   %[[BITS:.*]] = arith.bitcast %[[X]] : vector<32xf32> to vector<32xi32>
//       CHECK:   %[[NEG:.*]] = arith.cmpi slt, %[[BITS]], %[[ZERO]]
//       CHECK:   %[[SHR:.*]] = arith.shrui %[[BITS]], %[[P]]
//       CHECK:   %[[BEXP:.*]] = arith.andi %[[SHR]], %[[EXPMASK]]
//       CHECK:   %[[EXP:.*]] = arith.subi %[[BEXP]], %[[BIAS]]
//       CHECK:   %[[LO:.*]] = arith.maxsi %[[EXP]], %[[ZERO]]
//       CHECK:   %[[SHIFT:.*]] = arith.minsi %[[LO]], %[[P]]
//       CHECK:   %[[FRAC:.*]] = arith.shrui %[[FRACMASK]], %[[SHIFT]]
//       CHECK:   %[[UP:.*]] = arith.addi %[[BITS]], %[[FRAC]]
//       CHECK:   %[[ROUNDED:.*]] = arith.select %[[NEG]], %[[UP]], %[[BITS]]
//       CHECK:   %[[NOTFRAC:.*]] = arith.xori %[[FRAC]], %[[ALLONES]]
//       CHECK:   %[[INTEGRAL:.*]] = arith.andi %[[ROUNDED]], %[[NOTFRAC]]
//       CHECK:   %[[MAG:.*]] = arith.andi %[[BITS]], %[[ABSMASK]]
//       CHECK:   %[[NZ:.*]] = arith.cmpi ne, %[[MAG]], %[[ZERO]]
//       CHECK:   %[[NEGRES:.*]] = arith.select %[[NZ]], %[[MINUSONE]], %[[SIGN]]
//       CHECK:   %[[SMALLRES:.*]] = arith.select %[[NEG]], %[[NEGRES]], %[[ZERO]]
//       CHECK:   %[[ISSMALL:.*]] = arith.cmpi slt, %[[EXP]], %[[ZERO]]
//       CHECK:   %[[RES:.*]] = arith.select %[[ISSMALL]], %[[SMALLRES]], %[[INTEGRAL]]
//       CHECK:   %[[OUT:.*]] = arith.bitcast %[[RES]] : vector<32xi32> to vector<32xf32>
//       CHECK:   return %[[OUT]]
//   CHECK-NOT:   math.floor
func.func @vector_floor_f32(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.floor %x : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// f16: 10 mantissa bits, bias 15, -1.0 = 0xBC00.
// CHECK-LABEL: func.func @vector_floor_f16
//   CHECK-DAG:   arith.constant dense<10> : vector<64xi16>
//   CHECK-DAG:   arith.constant dense<31> : vector<64xi16>
//   CHECK-DAG:   arith.constant dense<15> : vector<64xi16>
//   CHECK-DAG:   arith.constant dense<1023> : vector<64xi16>
//   CHECK-DAG:   arith.constant dense<-17408> : vector<64xi16>
//       CHECK:   arith.bitcast %{{.*}} : vector<64xf16> to vector<64xi16>
//       CHECK:   arith.bitcast %{{.*}} : vector<64xi16> to vector<64xf16>
//   CHECK-NOT:   math.floor
func.func @vector_floor_f16(%x: vector<64xf16>) -> vector<64xf16> {
  %0 = math.floor %x : vector<64xf16>
  return %0 : vector<64xf16>
}

// -----

// CHECK-LABEL: func.func @scalar_floor_unchanged
//       CHECK:   math.floor
func.func @scalar_floor_unchanged(%x: f32) -> f32 {
  %0 = math.floor %x : f32
  return %0 : f32
}
