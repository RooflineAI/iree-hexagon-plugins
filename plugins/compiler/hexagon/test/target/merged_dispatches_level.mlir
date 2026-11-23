// RUN: iree-opt --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1})" %s 2>&1 | FileCheck %s

// Tests that a merged dispatch's prepare names the level of each workgroup
// above the first (hexagon_runtime_workgroup_level: its level's first
// workgroup, which is also the returned workgroups it waits for, and its end),
// whether or not its call prepares anything, so that a worker waiting for a
// level with nothing prepared claims no other workgroup of that level until
// past the wait. @q prepares nothing and holds workgroups 3 to 5, after @p's
// 3; @p, at level 0, names none.

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @ex0 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @p ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      hal.return %c3, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 8192, shared_vtcm_bytes = 0, ordered_workgroups = false, persistent_vtcm_bytes = 4096, pipelined_workgroups = true>}
    builtin.module {
      llvm.func @p(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}
hal.executable private @ex1 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @q ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      hal.return %c2, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 6144, shared_vtcm_bytes = 0, ordered_workgroups = false>}
    builtin.module {
      llvm.func @q(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}
// CHECK-LABEL: hal.executable private @tc_megakernel
// CHECK:             llvm.func @hexagon_runtime_workgroup_level(!llvm.ptr, i32, i32) attributes {hal.import.static}
// CHECK:             llvm.func @tc_mk0(
// @p, level 0.
// CHECK:             ^bb1:
// CHECK-NEXT:          llvm.trunc
// CHECK-NEXT:          llvm.cond_br %[[PREPARING:.+]], ^[[P_PREP:bb[0-9]+]], ^[[P_EXEC:bb[0-9]+]]
// @q, level 1: from @p's 3 workgroups.
// CHECK:             ^bb2:
// CHECK-NEXT:          %[[Q_FIRST:.+]] = llvm.trunc
// CHECK-NEXT:          llvm.cond_br %[[PREPARING]], ^[[Q_PREP:bb[0-9]+]], ^[[Q_EXEC:bb[0-9]+]]
// CHECK:             ^[[P_PREP]]:
// CHECK-NOT:           llvm.call @hexagon_runtime_workgroup_level
// CHECK:               llvm.call @hexagon_runtime_workgroup_prepare_now(
// CHECK:             ^[[Q_PREP]]:
// CHECK-NEXT:          %[[Q_END:.+]] = llvm.trunc
// CHECK-NEXT:          llvm.call @hexagon_runtime_workgroup_level(%{{.+}}, %[[Q_FIRST]], %[[Q_END]])
// CHECK-NEXT:          %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT:          llvm.return %[[ZERO]]
// CHECK-NEXT:        ^[[Q_EXEC]]:
// CHECK-NEXT:          llvm.call @hexagon_runtime_returned_wait(%{{.+}}, %[[Q_FIRST]])

// CHECK-LABEL: util.func public @main
util.func public @main() -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c64} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%t as %b: !stream.resource<transient>{%c64}) {
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@p {
      rw %b[%c0 for %c64] : !stream.resource<transient>{%c64}
    }
    stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@q {
      rw %b[%c0 for %c64] : !stream.resource<transient>{%c64}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c64} => !stream.timepoint
  util.return %d : !stream.timepoint
}
