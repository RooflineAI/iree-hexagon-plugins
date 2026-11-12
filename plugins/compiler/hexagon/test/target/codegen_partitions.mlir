// A module compiled as partitions, in parallel, links into one library: the
// query function is exported, and a local helper that every partition calls
// is a hidden global of it.

// RUN: rm -rf %t
// RUN: mkdir %t
// RUN: iree-opt \
// RUN:   --iree-hexagon-codegen-partitions=4 \
// RUN:   --iree-hal-serialize-all-executables='dump-intermediates-path=%t dump-binaries-path=%t' \
// RUN:   %s
// RUN: ls %t | FileCheck %s --check-prefix=OBJECTS
// RUN: readelf -sW %t/module_test_embedded_elf_hexagon.so | FileCheck %s
// RUN: readelf --dyn-syms -W %t/module_test_embedded_elf_hexagon.so | FileCheck %s --check-prefix=DYNAMIC

// OBJECTS-DAG: module_test_embedded_elf_hexagon_0.o
// OBJECTS-DAG: module_test_embedded_elf_hexagon_3.o

// CHECK-DAG: FUNC    GLOBAL DEFAULT    {{.}} hexagon_executable_library_query
// CHECK-DAG: FUNC    {{.*}} first
// CHECK-DAG: FUNC    {{.*}} second
// CHECK-DAG: FUNC    {{.*}} third
// CHECK-DAG: FUNC    {{.*}} helper

// DYNAMIC: hexagon_executable_library_query
// DYNAMIC-NOT: helper

#executable_target_embedded_elf_hexagon = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

hal.executable public @test {
  hal.executable.variant public @embedded_elf_hexagon target(#executable_target_embedded_elf_hexagon) {
    builtin.module attributes {llvm.data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", llvm.target_triple = "hexagon-unknown-unknown-elf"} {
      llvm.func internal @helper(%arg0: i32) -> i32 attributes {no_inline} {
        %0 = llvm.mul %arg0, %arg0 : i32
        llvm.return %0 : i32
      }
      llvm.func @first(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(1 : i32) : i32
        %1 = llvm.call @helper(%0) : (i32) -> i32
        llvm.return %1 : i32
      }
      llvm.func @second(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(2 : i32) : i32
        %1 = llvm.call @helper(%0) : (i32) -> i32
        llvm.return %1 : i32
      }
      llvm.func @third(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(3 : i32) : i32
        %1 = llvm.call @helper(%0) : (i32) -> i32
        llvm.return %1 : i32
      }
    }
  }
}
