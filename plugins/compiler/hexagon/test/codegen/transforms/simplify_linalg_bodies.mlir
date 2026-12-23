// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-hexagon-simplify-linalg-bodies))" --split-input-file %s | FileCheck %s

#id = affine_map<(d0, d1) -> (d0, d1)>

// The wrapped index becomes the plain loop index, and the comparison of the two
// loop indices needs no i64.
// CHECK-LABEL: func.func @causal_mask
// CHECK:         %[[I:.+]] = linalg.index 0
// CHECK:         %[[J:.+]] = linalg.index 1
// CHECK-NOT:     i64
// CHECK:         tensor.extract %{{.+}}[%[[J]]]
// CHECK:         arith.cmpi sle, %[[J]], %[[I]] : index
func.func @causal_mask(%mask: tensor<128xi1>, %init: tensor<128x128xi1>) -> tensor<128x128xi1> {
  %c0 = arith.constant 0 : i64
  %c128 = arith.constant 128 : i64
  %0 = linalg.generic {indexing_maps = [#id], iterator_types = ["parallel", "parallel"]} outs(%init : tensor<128x128xi1>) {
  ^bb0(%out: i1):
    %i = linalg.index 0 : index
    %j = linalg.index 1 : index
    %i64 = arith.index_cast %i : index to i64
    %j64 = arith.index_cast %j : index to i64
    %neg = arith.cmpi slt, %j64, %c0 : i64
    %wrapped = arith.addi %j64, %c128 : i64
    %sel = arith.select %neg, %wrapped, %j64 : i64
    %pos = arith.index_cast %sel : i64 to index
    %bit = tensor.extract %mask[%pos] : tensor<128xi1>
    %le = arith.cmpi sle, %j64, %i64 : i64
    %and = arith.andi %le, %bit : i1
    linalg.yield %and : i1
  } -> tensor<128x128xi1>
  return %0 : tensor<128x128xi1>
}

// -----

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>

// The reduction works on the accumulator's type.
// CHECK-LABEL: func.func @all_equal
// CHECK:       ^bb0(%[[IN:.+]]: f32, %[[OUT:.+]]: i8):
// CHECK:         %[[EQ:.+]] = arith.cmpf oeq, %[[IN]]
// CHECK:         %[[WIDE:.+]] = arith.extui %[[EQ]] : i1 to i8
// CHECK:         %[[AND:.+]] = arith.andi %[[WIDE]], %[[OUT]] : i8
// CHECK:         linalg.yield %[[AND]]
func.func @all_equal(%in: tensor<2048x128xf32>, %init: tensor<2048xi8>) -> tensor<2048xi8> {
  %cst = arith.constant 0xFF800000 : f32
  %0 = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%in : tensor<2048x128xf32>) outs(%init : tensor<2048xi8>) {
  ^bb0(%a: f32, %out: i8):
    %acc = arith.trunci %out : i8 to i1
    %eq = arith.cmpf oeq, %a, %cst : f32
    %and = arith.andi %eq, %acc : i1
    %ext = arith.extui %and : i1 to i8
    linalg.yield %ext : i8
  } -> tensor<2048xi8>
  return %0 : tensor<2048xi8>
}

// -----

#id = affine_map<(d0) -> (d0)>

// Not provable, or not the same after the rewrite: a value that may be
// negative, an unsigned comparison, and an `or`, which keeps the upper bits.
// CHECK-LABEL: func.func @unchanged
// CHECK:         arith.cmpi slt, %{{.+}}, %{{.+}} : index
// CHECK:         arith.cmpi ult, %{{.+}}, %{{.+}} : i64
// CHECK:         arith.ori %{{.+}}, %{{.+}} : i1
func.func @unchanged(%in: tensor<8xindex>, %init: tensor<8xi8>) -> tensor<8xi8> {
  %c0 = arith.constant 0 : index
  %0 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]} ins(%in : tensor<8xindex>) outs(%init : tensor<8xi8>) {
  ^bb0(%a: index, %out: i8):
    %i = linalg.index 0 : index
    %neg = arith.cmpi slt, %a, %c0 : index
    %a64 = arith.index_cast %a : index to i64
    %i64 = arith.index_cast %i : index to i64
    %lt = arith.cmpi ult, %a64, %i64 : i64
    %bit = arith.trunci %out : i8 to i1
    %x = arith.xori %neg, %lt : i1
    %or = arith.ori %x, %bit : i1
    %ext = arith.extui %or : i1 to i8
    linalg.yield %ext : i8
  } -> tensor<8xi8>
  return %0 : tensor<8xi8>
}

// -----

#id = affine_map<(d0) -> (d0)>

// The second half of the iteration space has a negative signed i8 value.
// CHECK-LABEL: func.func @narrow_index
// CHECK:         %[[I:.+]] = linalg.index 0
// CHECK:         %[[V:.+]] = arith.index_cast %[[I]] : index to i8
// CHECK:         %[[NEG:.+]] = arith.cmpi slt, %[[V]], %{{.+}} : i8
// CHECK:         linalg.yield %[[NEG]] : i1
func.func @narrow_index(%init: tensor<256xi1>) -> tensor<256xi1> {
  %c0 = arith.constant 0 : i8
  %0 = linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]} outs(%init : tensor<256xi1>) {
  ^bb0(%out: i1):
    %i = linalg.index 0 : index
    %v = arith.index_cast %i : index to i8
    %neg = arith.cmpi slt, %v, %c0 : i8
    linalg.yield %neg : i1
  } -> tensor<256xi1>
  return %0 : tensor<256xi1>
}
