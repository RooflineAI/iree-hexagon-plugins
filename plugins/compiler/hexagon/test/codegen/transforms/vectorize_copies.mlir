// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-hexagon-vectorize-copies))" --split-input-file %s | FileCheck %s

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {native_vector_size = 128 : i64}>

// One 128-byte vector becomes one transfer.
// CHECK-LABEL: func.func @one_vector
// CHECK:         %[[V:.+]] = vector.transfer_read %arg0{{.*}} : memref<1x1x64xf16, strided<[16384, 128, 1], offset: ?>, 1>, vector<1x1x64xf16>
// CHECK:         vector.transfer_write %[[V]], %arg1
// CHECK-NOT:     memref.copy
func.func @one_vector(%src: memref<1x1x64xf16, strided<[16384, 128, 1], offset: ?>, 1>,
                      %dst: memref<1x1x64xf16, strided<[2048, 128, 1], offset: ?>, 1>)
    attributes {hal.executable.target = #target} {
  memref.copy %src, %dst : memref<1x1x64xf16, strided<[16384, 128, 1], offset: ?>, 1> to memref<1x1x64xf16, strided<[2048, 128, 1], offset: ?>, 1>
  return
}

// -----

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {native_vector_size = 128 : i64}>

// Too large, not a whole vector, a strided innermost dimension, dynamic, empty.
// CHECK-LABEL: func.func @other_copies
// CHECK-COUNT-5: memref.copy
// CHECK-NOT:     vector.transfer
func.func @other_copies(%a: memref<5x64xf16>, %b: memref<5x64xf16>,
                        %c: memref<24xf16>, %d: memref<24xf16>,
                        %e: memref<64xf16, strided<[2]>>, %f: memref<64xf16>,
                        %g: memref<?xf16>, %h: memref<?xf16>,
                        %i: memref<0x64xf16>, %j: memref<0x64xf16>)
    attributes {hal.executable.target = #target} {
  memref.copy %a, %b : memref<5x64xf16> to memref<5x64xf16>
  memref.copy %c, %d : memref<24xf16> to memref<24xf16>
  memref.copy %e, %f : memref<64xf16, strided<[2]>> to memref<64xf16>
  memref.copy %g, %h : memref<?xf16> to memref<?xf16>
  memref.copy %i, %j : memref<0x64xf16> to memref<0x64xf16>
  return
}
