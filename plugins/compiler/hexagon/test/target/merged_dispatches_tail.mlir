// RUN: iree-opt --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1})" %s 2>&1 | FileCheck %s

// Tests that a level the backend refuses beside a group's memory takes the
// group's tail that it fits beside: @mid's 1 MiB a worker and @small fit six
// workers, and so do @small and @wide's 5 MiB of shared VTCM, but not all
// three (3 workers). @small leaves @mid, alone and not merged, for @wide's
// group, as SigLIP's norm2 and fc1 leave attention's group for fc2.
// CHECK: cut at VTCM for fewer workers than a call alone ×1
// CHECK: remark: merged dispatch tc_mk0: 2 calls, shared VTCM 5242880, 2048 bytes a worker: 6 of 6 workers

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @ex0 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @small ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c6 = arith.constant 6 : index
      hal.return %c6, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048>}
    builtin.module {
      llvm.func @small(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

hal.executable private @ex1 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @mid ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c6 = arith.constant 6 : index
      hal.return %c6, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 1048576, shared_vtcm_bytes = 0, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = true, persistent_slot_bytes = 0, constant_prepare = false>}
    builtin.module {
      llvm.func @mid(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

hal.executable private @ex2 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @wide ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c6 = arith.constant 6 : index
      hal.return %c6, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048, shared_vtcm_bytes = 5242880>}
    builtin.module {
      llvm.func @wide(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

// CHECK-LABEL: util.func public @main
util.func public @main() -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c256 = arith.constant 256 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c256} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%t as %b: !stream.resource<transient>{%c256}) {
    // CHECK: stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@mid
    // CHECK-NOT: stream.cmd.dispatch @ex
    // CHECK: stream.cmd.dispatch @tc_megakernel::@embedded_elf_hexagon::@tc_mk0
    // CHECK-NOT: stream.cmd.dispatch @ex
    stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@mid {
      rw %b[%c0 for %c64] : !stream.resource<transient>{%c256}
    }
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@small {
      rw %b[%c0 for %c64] : !stream.resource<transient>{%c256}
    }
    stream.cmd.dispatch @ex2::@embedded_elf_hexagon::@wide {
      rw %b[%c0 for %c64] : !stream.resource<transient>{%c256}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c256} => !stream.timepoint
  util.return %d : !stream.timepoint
}
