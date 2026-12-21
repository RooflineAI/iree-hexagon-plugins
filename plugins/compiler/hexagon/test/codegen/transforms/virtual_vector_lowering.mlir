// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Adapted from Codegen/LLVMCPU/test/virtual_vector_lowering.mlir
// at IREE revision a45adeaa6115e446c898e6eb21fb6edc0e65ddc4.
// Fixed-width gather cases.
// The final two cases are adapted from Codegen/Dialect/VectorExt/Transforms/test/
// lower_transfer_gather_scatter_to_vector.mlir at the same IREE revision.

// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-hexagon-virtual-vector-lowering))" --split-input-file %s | FileCheck %s

// For an n-D row-major contiguous memref, the gather lowering should add the
// gather index directly into the innermost offset rather than emit a per-lane
// affine.linearize_index/affine.delinearize_index pair.

func.func @gather_contiguous_3d(%buffer: memref<50x40x40xi8>,
                                %idx: vector<8xindex>,
                                %mask: vector<8xi1>,
                                %pass: vector<8xi8>,
                                %i: index, %j: index, %k: index)
    -> vector<8xi8> {
  %r = vector.gather %buffer[%i, %j, %k] [%idx], %mask, %pass
     : memref<50x40x40xi8>, vector<8xindex>, vector<8xi1>, vector<8xi8>
       into vector<8xi8>
  return %r : vector<8xi8>
}

// CHECK-LABEL:   func.func @gather_contiguous_3d(
// CHECK-SAME:        %[[BUF:[^:]+]]: memref<50x40x40xi8>
// CHECK-SAME:        %[[I:[^:]+]]: index, %[[J:[^:]+]]: index, %[[K:[^:]+]]: index
// CHECK-NOT:   vector.gather
// CHECK-NOT:   affine.linearize_index
// CHECK-NOT:   affine.delinearize_index
// CHECK:       arith.addi %[[K]],
// CHECK:       vector.load %[[BUF]][%[[I]], %[[J]], %{{.+}}] : memref<50x40x40xi8>, vector<1xi8>

// -----

// For a non-contiguous (strided, non-row-major) memref, the gather lowering
// must keep the linearize/delinearize path because the per-dimension and
// linearized addresses no longer agree.

func.func @gather_non_contiguous_2d(
    %buffer: memref<10x20xf32, strided<[40, 1]>>,
    %idx: vector<4xindex>, %mask: vector<4xi1>, %pass: vector<4xf32>,
    %i: index, %j: index) -> vector<4xf32> {
  %r = vector.gather %buffer[%i, %j] [%idx], %mask, %pass
     : memref<10x20xf32, strided<[40, 1]>>, vector<4xindex>,
       vector<4xi1>, vector<4xf32> into vector<4xf32>
  return %r : vector<4xf32>
}

// CHECK-LABEL:   func.func @gather_non_contiguous_2d(
// CHECK-NOT:   vector.gather
// CHECK:       affine.linearize_index
// CHECK:       affine.delinearize_index

// -----

// Dynamic-shape identity-layout memref also qualifies as row-major contiguous,
// so the gather lowering should still take the contiguous path even though
// `memref::isStaticShapeAndContiguousRowMajor` returns false here.

func.func @gather_dynamic_identity_2d(%buffer: memref<?x?xf32>,
                                      %idx: vector<4xindex>,
                                      %mask: vector<4xi1>,
                                      %pass: vector<4xf32>,
                                      %i: index, %j: index) -> vector<4xf32> {
  %r = vector.gather %buffer[%i, %j] [%idx], %mask, %pass
     : memref<?x?xf32>, vector<4xindex>, vector<4xi1>, vector<4xf32>
       into vector<4xf32>
  return %r : vector<4xf32>
}

// CHECK-LABEL:   func.func @gather_dynamic_identity_2d(
// CHECK-SAME:        %[[BUF:[^:]+]]: memref<?x?xf32>
// CHECK-SAME:        %[[I:[^:]+]]: index, %[[J:[^:]+]]: index
// CHECK-NOT:   vector.gather
// CHECK-NOT:   affine.linearize_index
// CHECK-NOT:   affine.delinearize_index
// CHECK:       arith.addi %[[J]],
// CHECK:       vector.load %[[BUF]][%[[I]], %{{.+}}] : memref<?x?xf32>, vector<1xf32>

// -----

// A static-shape memref with an explicit strided<[N, 1]> layout whose strides
// match the row-major contiguous sequence should also take the contiguous
// path via `isStaticShapeAndContiguousRowMajor`.

func.func @gather_strided_contiguous_2d(
    %buffer: memref<10x20xf32, strided<[20, 1]>>,
    %idx: vector<4xindex>, %mask: vector<4xi1>, %pass: vector<4xf32>,
    %i: index, %j: index) -> vector<4xf32> {
  %r = vector.gather %buffer[%i, %j] [%idx], %mask, %pass
     : memref<10x20xf32, strided<[20, 1]>>, vector<4xindex>,
       vector<4xi1>, vector<4xf32> into vector<4xf32>
  return %r : vector<4xf32>
}

// CHECK-LABEL:   func.func @gather_strided_contiguous_2d(
// CHECK-SAME:        %[[BUF:[^:]+]]: memref<10x20xf32, strided<[20, 1]>>
// CHECK-SAME:        %[[I:[^:]+]]: index, %[[J:[^:]+]]: index
// CHECK-NOT:   vector.gather
// CHECK-NOT:   affine.linearize_index
// CHECK-NOT:   affine.delinearize_index
// CHECK:       arith.addi %[[J]],
// CHECK:       vector.load %[[BUF]][%[[I]], %{{.+}}] : memref<10x20xf32, strided<[20, 1]>>, vector<1xf32>

// -----

// Tensor base falls through to the upstream pattern, which lowers each lane
// to a `tensor.extract`. The IREE-local pattern does not match (memref-only)
// and must not interfere.

func.func @gather_tensor_base_2d(%buffer: tensor<10x20xf32>,
                                 %idx: vector<4xindex>,
                                 %mask: vector<4xi1>,
                                 %pass: vector<4xf32>,
                                 %i: index, %j: index) -> vector<4xf32> {
  %r = vector.gather %buffer[%i, %j] [%idx], %mask, %pass
     : tensor<10x20xf32>, vector<4xindex>, vector<4xi1>, vector<4xf32>
       into vector<4xf32>
  return %r : vector<4xf32>
}

// CHECK-LABEL:   func.func @gather_tensor_base_2d(
// CHECK-SAME:        %[[BUF:[^:]+]]: tensor<10x20xf32>
// CHECK-NOT:   vector.gather
// CHECK:       tensor.extract %[[BUF]]

// -----

func.func @lower_gather_nontrivial_leading_dims(
    %src: tensor<4x16xf32>, %idx: vector<8xindex>) -> vector<8xf32> {
  %pad = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %out = iree_vector_ext.transfer_gather %src[%c2, %c0]
    [%idx : vector<8xindex>], %pad <{
      indexing_maps = [affine_map<(d0)[s0] -> (0, s0)>,
                       affine_map<(d0)[s0] -> (d0)>]
    }> : tensor<4x16xf32>, vector<8xf32>
  return %out : vector<8xf32>
}

// CHECK-LABEL: func.func @lower_gather_nontrivial_leading_dims
// CHECK-COUNT-8: tensor.extract
// CHECK-NOT: vector.gather
// CHECK-NOT: iree_vector_ext.transfer_gather
// CHECK: return

// -----

func.func @lower_scatter_memref(
    %src: vector<8xf32>, %dest: memref<4x16xf32>,
    %idx: vector<8xindex>) {
  %c0 = arith.constant 0 : index
  iree_vector_ext.transfer_scatter %src into %dest[%c0, %c0]
    [%idx : vector<8xindex>] <{
      indexing_maps = [affine_map<(d0)[s0] -> (0, s0)>,
                       affine_map<(d0)[s0] -> (d0)>]
    }> : vector<8xf32>, memref<4x16xf32>
  return
}
// CHECK-LABEL: @lower_scatter_memref
// CHECK-DAG:   %[[MASK:.+]] = arith.constant dense<true> : vector<8xi1>
// CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
// CHECK:       vector.scatter
// CHECK-NOT:   iree_vector_ext.transfer_scatter

// -----

// A split reduction of a sum of squares gives a contraction with a unit
// reduction dimension. It becomes one vector multiply and add, not one scalar
// multiply-add per lane.

func.func @unit_reduction_contract(%a: vector<1x32xf32>, %acc: vector<32xf32>) -> vector<32xf32> {
  %r = vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>], iterator_types = ["reduction", "parallel"], kind = #vector.kind<add>} %a, %a, %acc : vector<1x32xf32>, vector<1x32xf32> into vector<32xf32>
  return %r : vector<32xf32>
}

// CHECK-LABEL: func.func @unit_reduction_contract(
//  CHECK-SAME:     %[[A:.+]]: vector<1x32xf32>, %[[ACC:.+]]: vector<32xf32>)
//       CHECK:   %[[LHS:.+]] = vector.shape_cast %[[A]] : vector<1x32xf32> to vector<32xf32>
//       CHECK:   %[[RHS:.+]] = vector.shape_cast %[[A]] : vector<1x32xf32> to vector<32xf32>
//       CHECK:   %[[MUL:.+]] = arith.mulf %[[LHS]], %[[RHS]] fastmath<contract> : vector<32xf32>
//       CHECK:   %[[ADD:.+]] = arith.addf %[[MUL]], %[[ACC]] fastmath<contract> : vector<32xf32>
//       CHECK:   return %[[ADD]]

// -----

// Masked, as for the last tile of a reduction: the lanes outside the mask keep
// the accumulator.

func.func @masked_unit_reduction_contract(%a: vector<1x32xf32>, %b: vector<1x32xf32>, %acc: vector<32xf32>, %n: index) -> vector<32xf32> {
  %c1 = arith.constant 1 : index
  %mask = vector.create_mask %c1, %n : vector<1x32xi1>
  %r = vector.mask %mask { vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>], iterator_types = ["reduction", "parallel"], kind = #vector.kind<add>} %a, %b, %acc : vector<1x32xf32>, vector<1x32xf32> into vector<32xf32> } : vector<1x32xi1> -> vector<32xf32>
  return %r : vector<32xf32>
}

// CHECK-LABEL: func.func @masked_unit_reduction_contract(
//  CHECK-SAME:     %[[ACC:[a-z0-9]+]]: vector<32xf32>, %[[N:.+]]: index)
//   CHECK-NOT:   vector.contract
//       CHECK:   %[[ADD:.+]] = arith.addf %{{.+}}, %[[ACC]] fastmath<contract> : vector<32xf32>
//       CHECK:   %[[SEL:.+]] = arith.select %{{.+}}, %[[ADD]], %[[ACC]] : vector<32xi1>, vector<32xf32>
//       CHECK:   return %[[SEL]]

// -----

// A masked reduction becomes a select of the identity into the masked-off
// lanes and an unmasked reduction, which keeps its fast-math flags.

func.func @masked_reduction(%v: vector<32xf32>, %acc: f32, %n: index) -> f32 {
  %mask = vector.create_mask %n : vector<32xi1>
  %r = vector.mask %mask { vector.reduction <add>, %v, %acc fastmath<reassoc> : vector<32xf32> into f32 } : vector<32xi1> -> f32
  return %r : f32
}

// CHECK-LABEL: func.func @masked_reduction(
//  CHECK-SAME:     %[[V:.+]]: vector<32xf32>, %[[ACC:.+]]: f32, %[[N:.+]]: index)
//   CHECK-DAG:   %[[ZERO:.+]] = arith.constant dense<-0.000000e+00> : vector<32xf32>
//   CHECK-DAG:   %[[MASK:.+]] = vector.create_mask %[[N]] : vector<32xi1>
//       CHECK:   %[[SEL:.+]] = arith.select %[[MASK]], %[[V]], %[[ZERO]] : vector<32xi1>, vector<32xf32>
//       CHECK:   %[[RED:.+]] = vector.reduction <add>, %[[SEL]], %[[ACC]] fastmath<reassoc> : vector<32xf32> into f32
//       CHECK:   return %[[RED]]

// -----

func.func @masked_max_reduction(%v: vector<64xf16>, %n: index) -> f16 {
  %mask = vector.create_mask %n : vector<64xi1>
  %r = vector.mask %mask { vector.reduction <maximumf>, %v : vector<64xf16> into f16 } : vector<64xi1> -> f16
  return %r : f16
}

// CHECK-LABEL: func.func @masked_max_reduction(
//       CHECK:   %[[NEGINF:.+]] = arith.constant dense<0xFC00> : vector<64xf16>
//       CHECK:   %[[SEL:.+]] = arith.select %{{.+}}, %{{.+}}, %[[NEGINF]] : vector<64xi1>, vector<64xf16>
//       CHECK:   vector.reduction <maximumf>, %[[SEL]] : vector<64xf16> into f16

// -----

// The padding must not be a value the kept fast-math flags rule out: NaN under
// `nnan`, infinity under `ninf`.
func.func @masked_maxnum_reduction_flags(%v: vector<32xf32>, %acc: f32, %n: index) -> (f32, f32, f32, f32) {
  %mask = vector.create_mask %n : vector<32xi1>
  %0 = vector.mask %mask { vector.reduction <maxnumf>, %v, %acc : vector<32xf32> into f32 } : vector<32xi1> -> f32
  %1 = vector.mask %mask { vector.reduction <maxnumf>, %v, %acc fastmath<nnan> : vector<32xf32> into f32 } : vector<32xi1> -> f32
  %2 = vector.mask %mask { vector.reduction <maxnumf>, %v, %acc fastmath<nnan,ninf> : vector<32xf32> into f32 } : vector<32xi1> -> f32
  %3 = vector.mask %mask { vector.reduction <maximumf>, %v, %acc fastmath<ninf> : vector<32xf32> into f32 } : vector<32xi1> -> f32
  return %0, %1, %2, %3 : f32, f32, f32, f32
}

// CHECK-LABEL: func.func @masked_maxnum_reduction_flags(
//   CHECK-DAG:   %[[NAN:.+]] = arith.constant dense<0xFFC00000> : vector<32xf32>
//   CHECK-DAG:   %[[NEGINF:.+]] = arith.constant dense<0xFF800000> : vector<32xf32>
//   CHECK-DAG:   %[[LOWEST:.+]] = arith.constant dense<-3.40282347E+38> : vector<32xf32>
//       CHECK:   %[[S0:.+]] = arith.select %{{.+}}, %{{.+}}, %[[NAN]]
//       CHECK:   vector.reduction <maxnumf>, %[[S0]], %{{.+}} : vector<32xf32> into f32
//       CHECK:   %[[S1:.+]] = arith.select %{{.+}}, %{{.+}}, %[[NEGINF]]
//       CHECK:   vector.reduction <maxnumf>, %[[S1]], %{{.+}} fastmath<nnan>
//       CHECK:   %[[S2:.+]] = arith.select %{{.+}}, %{{.+}}, %[[LOWEST]]
//       CHECK:   vector.reduction <maxnumf>, %[[S2]], %{{.+}} fastmath<nnan,ninf>
//       CHECK:   %[[S3:.+]] = arith.select %{{.+}}, %{{.+}}, %[[LOWEST]]
//       CHECK:   vector.reduction <maximumf>, %[[S3]], %{{.+}} fastmath<ninf>

// -----

// Integer identities are exact; `index` is left masked because its width
// depends on the target.
func.func @masked_int_reductions(%v: vector<32xi32>, %w: vector<32xindex>, %n: index) -> (i32, index) {
  %mask = vector.create_mask %n : vector<32xi1>
  %0 = vector.mask %mask { vector.reduction <minsi>, %v : vector<32xi32> into i32 } : vector<32xi1> -> i32
  %1 = vector.mask %mask { vector.reduction <minsi>, %w : vector<32xindex> into index } : vector<32xi1> -> index
  return %0, %1 : i32, index
}

// CHECK-LABEL: func.func @masked_int_reductions(
//       CHECK:   %[[MAX:.+]] = arith.constant dense<2147483647> : vector<32xi32>
//       CHECK:   %[[SEL:.+]] = arith.select %{{.+}}, %{{.+}}, %[[MAX]] : vector<32xi1>, vector<32xi32>
//       CHECK:   vector.reduction <minsi>, %[[SEL]] : vector<32xi32> into i32
//       CHECK:   vector.mask %{{.+}} { vector.reduction <minsi>, %{{.+}} : vector<32xindex> into index }
