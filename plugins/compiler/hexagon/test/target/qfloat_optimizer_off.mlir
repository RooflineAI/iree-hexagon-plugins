// LLVM's qfloat optimizer is off by default: it feeds one op's qfloat result to
// the next, and LLVM miscompiles such a value if a loop carries it to a spill.

// RUN: rm -rf %t && mkdir -p %t/off %t/on
// RUN: iree-opt --iree-hal-serialize-all-executables='dump-binaries-path=%t/off' \
// RUN:   %s -o /dev/null
// RUN: cat %t/off/*.s | FileCheck %s --check-prefix=OFF

// RUN: iree-opt --iree-hal-serialize-all-executables='dump-binaries-path=%t/on' \
// RUN:   --disable-qfp-opt=false %s -o /dev/null
// RUN: cat %t/on/*.s | FileCheck %s --check-prefix=ON

// OFF-LABEL: export:
//       OFF:   v{{[0-9]+}}.qf32 = vmpy(v{{[0-9]+}}.sf,v{{[0-9]+}}.sf)
//   OFF-NOT:   vadd(v{{[0-9]+}}.qf32
//       OFF:   jumpr r31

//  ON-LABEL: export:
//        ON:   vadd(v{{[0-9]+}}.qf32

#executable_target_embedded_elf_hexagon = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "+hvxv79,+hvx-length128b", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>

hal.executable public @test {
  hal.executable.variant public @embedded_elf_hexagon target(#executable_target_embedded_elf_hexagon) {
    builtin.module attributes {llvm.data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", llvm.target_triple = "hexagon-unknown-unknown-elf"} {
      llvm.func @export(%x: !llvm.ptr, %y: !llvm.ptr, %out: !llvm.ptr) -> i32 {
        %a = llvm.load %x <alignment = 128> : !llvm.ptr -> vector<32xf32>
        %b = llvm.load %y <alignment = 128> : !llvm.ptr -> vector<32xf32>
        %product = llvm.fmul %a, %b : vector<32xf32>
        %sum = llvm.fadd %product, %a : vector<32xf32>
        llvm.store %sum, %out <alignment = 128> : vector<32xf32>, !llvm.ptr
        %zero = llvm.mlir.constant(0 : i32) : i32
        llvm.return %zero : i32
      }
    }
  }
}
