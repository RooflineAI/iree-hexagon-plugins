// LLVM converts a qf32 value that it spills to IEEE. Where a conversion of the
// program overwrites its own source, it must not convert that register again: it
// holds the IEEE result. patches/llvm-project fixes this in LLVM.
//
// The program is reduced from a random one. What it computes does not matter,
// only that it spills a value between a float op and the op's conversion.

// RUN: iree-opt --iree-hal-serialize-all-executables \
// RUN:   --print-after=handle-qfp-spills-refills %s -o /dev/null 2>&1 | FileCheck %s

// CHECK:     IR Dump After
// CHECK:     renamable $[[V:v[0-9]+]] = V6_vconv_sf_qf32 renamable $[[V]]{{$}}
// CHECK-NOT: $[[V]] = V6_vconv_sf_qf32 killed renamable $[[V]]{{$}}
// CHECK:     PS_jmpret

#executable_target_embedded_elf_hexagon = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

hal.executable public @test {
  hal.executable.variant public @embedded_elf_hexagon target(#executable_target_embedded_elf_hexagon) {
    builtin.module attributes {llvm.data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", llvm.target_triple = "hexagon-unknown-unknown-elf"} {
      llvm.func @export(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr, %arg3: !llvm.ptr, %arg4: !llvm.ptr, %arg5: vector<64xf16>, %arg6: vector<64xf16>, %arg7: vector<64xf16>, %arg8: vector<64xf16>, %arg9: vector<64xf16>, %arg10: vector<64xf32>, %arg11: vector<64xi32>, %arg12: vector<64xf16>, %arg13: vector<64xf32>, %arg14: vector<64xf32>, %arg15: vector<64xf32>, %arg16: !llvm.ptr, %arg17: !llvm.ptr, %arg18: !llvm.ptr, %arg19: !llvm.ptr, %arg20: !llvm.ptr, %arg21: vector<64xf16>, %arg22: vector<64xf16>, %arg23: vector<64xf16>) {
        %0 = llvm.mlir.constant(dense<0.000000e+00> : vector<64xf32>) : vector<64xf32>
        %1 = llvm.mlir.constant(dense<2139095040> : vector<64xi32>) : vector<64xi32>
        %2 = llvm.mlir.constant(dense<-2147483648> : vector<64xi32>) : vector<64xi32>
        %3 = llvm.mlir.constant(0 : i32) : i32
        %4 = llvm.mlir.constant(dense<0> : vector<64xi32>) : vector<64xi32>
        %5 = llvm.mlir.constant(dense<1.000000e+00> : vector<64xf32>) : vector<64xf32>
        %6 = llvm.mlir.constant(dense<0.000000e+00> : vector<64xf16>) : vector<64xf16>
        %7 = llvm.mlir.constant(dense<1> : vector<64xi32>) : vector<64xi32>
        %8 = llvm.mlir.constant(dense<0x7F800000> : vector<64xf32>) : vector<64xf32>
        %9 = llvm.mlir.constant(128 : i64) : i64
        %10 = llvm.load %arg0 <alignment = 128> : !llvm.ptr -> vector<64xf16>
        %11 = llvm.fmul %arg14, %0 : vector<64xf32>
        %12 = llvm.fpext %arg7 : vector<64xf16> to vector<64xf32>
        %13 = llvm.intr.fabs(%12) : (vector<64xf32>) -> vector<64xf32>
        %14 = llvm.bitcast %13 : vector<64xf32> to vector<64xi32>
        %15 = llvm.icmp "eq" %14, %1 : vector<64xi32>
        %16 = llvm.bitcast %arg13 : vector<64xf32> to vector<64xi32>
        %17 = llvm.and %16, %2 : vector<64xi32>
        %18 = llvm.icmp "eq" %14, %4 : vector<64xi32>
        %19 = llvm.intr.copysign(%5, %12) : (vector<64xf32>, vector<64xf32>) -> vector<64xf32>
        %20 = llvm.bitcast %17 : vector<64xi32> to vector<64xf32>
        %21 = llvm.fadd %11, %0 : vector<64xf32>
        %22 = llvm.select %15, %20, %21 : vector<64xi1>, vector<64xf32>
        %23 = llvm.select %18, %19, %22 : vector<64xi1>, vector<64xf32>
        %24 = llvm.fmul %23, %0 : vector<64xf32>
        %25 = llvm.fptrunc %24 : vector<64xf32> to vector<64xf16>
        %26 = llvm.load %arg1 <alignment = 128> : !llvm.ptr -> vector<64xf16>
        %27 = llvm.fmul %26, %arg7 : vector<64xf16>
        %28 = llvm.fadd %arg7, %6 : vector<64xf16>
        %29 = llvm.fadd %10, %28 : vector<64xf16>
        %30 = llvm.fpext %arg5 : vector<64xf16> to vector<64xf32>
        %31 = llvm.sub %7, %arg11 : vector<64xi32>
        %32 = llvm.bitcast %31 : vector<64xi32> to vector<64xf32>
        %33 = llvm.fmul %32, %0 : vector<64xf32>
        %34 = llvm.fcmp "oeq" %arg10, %8 : vector<64xf32>
        %35 = llvm.fadd %33, %30 : vector<64xf32>
        %36 = llvm.select %34, %0, %35 : vector<64xi1>, vector<64xf32>
        %37 = llvm.fpext %arg8 : vector<64xf16> to vector<64xf32>
        %38 = llvm.fmul %36, %37 : vector<64xf32>
        %39 = llvm.fptrunc %38 : vector<64xf32> to vector<64xf16>
        %40 = llvm.fpext %arg9 : vector<64xf16> to vector<64xf32>
        %41 = llvm.bitcast %40 : vector<64xf32> to vector<64xi32>
        %42 = llvm.and %41, %2 : vector<64xi32>
        %43 = llvm.fcmp "oeq" %arg15, %0 : vector<64xf32>
        %44 = llvm.bitcast %42 : vector<64xi32> to vector<64xf32>
        %45 = llvm.fadd %arg13, %arg14 : vector<64xf32>
        %46 = llvm.select %43, %44, %45 : vector<64xi1>, vector<64xf32>
        %47 = llvm.fptrunc %46 : vector<64xf32> to vector<64xf16>
        llvm.store %6, %arg1 <alignment = 128> : vector<64xf16>, !llvm.ptr
        %48 = llvm.getelementptr %arg1[%9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %6, %48 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.store %29, %arg4 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.store %arg5, %arg0 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.store %39, %arg18 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.store %25, %arg17 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.store %arg23, %arg16 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.store %arg21, %arg1 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.store %47, %arg2 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.store %27, %arg20 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.store %arg22, %arg3 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.store %arg6, %arg19 <alignment = 128> : vector<64xf16>, !llvm.ptr
        llvm.return
      }
    }
  }
}
