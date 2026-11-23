// RUN: iree-opt --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1})" %s 2>&1 | FileCheck %s

// Tests that Hexagon's dispatches merge as HexagonTargetBackend says: the two
// dispatches before a direct HMX one become one dispatch whose workgroups are
// theirs end to end (3 + 4, a constant the host's command buffer can be
// recorded once with), the external resource's length a push constant, its
// resources the largest VTCM slice of theirs; the direct HMX dispatch cuts the
// region and stays as it is. A workgroup of the second op waits until the
// runtime counted the first op's 3 returned, then calls the private copy of
// the dispatch function.

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @ex0 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @d0 ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      hal.return %c3, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 1536>}
    builtin.module {
      llvm.func internal @entry_0() -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
      llvm.func @d0(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.call @entry_0() : () -> i32
        llvm.return %0 : i32
      }
    }
  }
}
hal.executable private @ex1 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @d1 ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      hal.return %c2, %c2, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 65536>}
    builtin.module {
      llvm.func internal @entry_0() -> i32 {
        %0 = llvm.mlir.constant(1 : i32) : i32
        llvm.return %0 : i32
      }
      llvm.func @d1(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.call @entry_0() : () -> i32
        llvm.return %0 : i32
      }
    }
  }
}
hal.executable private @ex2 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @d2 ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = true, threads = 1, vtcm_bytes = 2048, shared_vtcm_bytes = 0, ordered_workgroups = false>}
    builtin.module {
      llvm.func @d2(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

// CHECK: remark: merged 2 dispatches into 1; cut at direct HMX ×1
// The calls a profile times, by the dispatches they were.
// CHECK: remark: calls of tc_mk0: d0,d1

// CHECK-LABEL: hal.executable private @tc_megakernel
// CHECK:         hal.executable.variant public @embedded_elf_hexagon target(#{{.+}}) attributes {hexagon.native_runtime_linking}
// CHECK:           hal.executable.export public @tc_mk0 ordinal(0)
// CHECK:             attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 65536>}
// CHECK:           builtin.module
// CHECK:             llvm.func @hexagon_runtime_returned_wait(!llvm.ptr, i32) attributes {hal.import.static}
// The two executables' entry_0 are two functions.
// CHECK:             llvm.func internal @entry_0()
// CHECK:             llvm.func internal @d0({{.+}}) -> i32 attributes {no_inline, sym_visibility = "private"}
// CHECK:             llvm.func internal @[[ENTRY1:entry_0.+]]()
// CHECK:             llvm.func internal @d1({{.+}}) -> i32 attributes {no_inline, sym_visibility = "private"}
// CHECK-NEXT:          llvm.call @[[ENTRY1]]()
// CHECK:             llvm.func @tc_mk0(
// CHECK:               llvm.call @d0(
// CHECK:               llvm.call @hexagon_runtime_returned_wait(
// CHECK:               llvm.call @d1(
// CHECK-NOT:   hal.executable private @ex0
// CHECK-NOT:   hal.executable private @ex1
// CHECK:       hal.executable private @ex2

// CHECK-LABEL: util.func public @main
util.func public @main(%arg0: !stream.resource<external>, %size: index) -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c128} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%arg0 as %a: !stream.resource<external>{%size}, %t as %b: !stream.resource<transient>{%c128}) {
    // CHECK: stream.cmd.dispatch @tc_megakernel::@embedded_elf_hexagon::@tc_mk0[%c7](%{{.+}} : i32) {
    // CHECK-NEXT:   ro %{{.+}}[%c0{{.*}} for %{{.+}}] : !stream.resource<external>
    // CHECK-NEXT:   rw %{{.+}}[%c0{{.*}} for %c128] : !stream.resource<transient>{%c128}
    // CHECK-NEXT: }
    // CHECK-NEXT: stream.cmd.dispatch @ex2::@embedded_elf_hexagon::@d2
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@d0 {
      ro %a[%c0 for %size] : !stream.resource<external>{%size},
      wo %b[%c0 for %c64] : !stream.resource<transient>{%c128}
    }
    stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@d1 {
      ro %b[%c0 for %c64] : !stream.resource<transient>{%c128},
      wo %b[%c64 for %c64] : !stream.resource<transient>{%c128}
    }
    stream.cmd.dispatch @ex2::@embedded_elf_hexagon::@d2 {
      ro %b[%c64 for %c64] : !stream.resource<transient>{%c128},
      wo %b[%c0 for %c64] : !stream.resource<transient>{%c128}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c128} => !stream.timepoint
  util.return %d : !stream.timepoint
}
