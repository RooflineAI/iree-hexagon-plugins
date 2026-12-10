// RUN: iree-opt --iree-hal-megakernel-resident-split-min-kib=1024 --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=6 resident=true})" %s 2>&1 | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=6 resident=true})" %s 2>&1 | FileCheck %s --check-prefix=CONTROL
// RUN: iree-opt --iree-hal-megakernel-resident-split-min-kib=4096 --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=6 resident=true})" %s 2>&1 | FileCheck %s --check-prefix=CONTROL

// Each pair shares a 1 MiB activation. The middle call uses 1,392,640
// bytes per worker, leaving less than 1 MiB free in a combined group.
// Splitting on both sides lets each pair share its activation in VTCM.
// CONTROL: remark: merged 5 dispatches into 1
// CONTROL-NOT: kept transient values resident
// CONTROL: remark: calls of tc_mk0: a,a,c,a,a
// CHECK: remark: merged 4 dispatches into 2
// CHECK: remark: kept transient values resident: 4194304 bytes of bindings
// CHECK: remark: calls of tc_mk0: a,a
// CHECK: remark: calls of tc_mk1: a,a

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @ex0 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @a ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048>}
    builtin.module {
      llvm.func @a(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

hal.executable private @scratch {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @c ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 1392640, shared_vtcm_bytes = 2048>}
    builtin.module {
      llvm.func @c(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

util.func public @main(%ext: !stream.resource<external>) -> !stream.timepoint {
  %offset = arith.constant 0 : index
  %length = arith.constant 1048576 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%length} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%t as %b: !stream.resource<transient>{%length}, %ext as %e: !stream.resource<external>{%length}) {
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@a {
      ro %e[%offset for %length] : !stream.resource<external>{%length},
      wo %b[%offset for %length] : !stream.resource<transient>{%length}
    }
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@a {
      ro %b[%offset for %length] : !stream.resource<transient>{%length},
      wo %e[%offset for %length] : !stream.resource<external>{%length}
    }
    stream.cmd.dispatch @scratch::@embedded_elf_hexagon::@c {
      ro %e[%offset for %length] : !stream.resource<external>{%length},
      wo %e[%offset for %length] : !stream.resource<external>{%length}
    }
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@a {
      ro %e[%offset for %length] : !stream.resource<external>{%length},
      wo %b[%offset for %length] : !stream.resource<transient>{%length}
    }
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@a {
      ro %b[%offset for %length] : !stream.resource<transient>{%length},
      wo %e[%offset for %length] : !stream.resource<external>{%length}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%length} => !stream.timepoint
  util.return %d : !stream.timepoint
}
