// RUN: iree-opt --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1})" %s 2>&1 | FileCheck %s

// Tests that ordered dispatches with shared VTCM merge: @a and @b run
// concurrently (level 0) with 4 KiB of shared VTCM each, side by side at 0
// and 4096 of the merged dispatch's; @c (level 1) takes 8 KiB from 0 again,
// once the runtime counted @a's and @b's 6 workgroups returned. Each call's
// waits count from its first workgroup (0, 3, 6), and each workgroup counts
// itself once it returned.

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @ex0 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @a ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      hal.return %c3, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048, shared_vtcm_bytes = 4096, ordered_workgroups = true>}
    builtin.module {
      llvm.func @a(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}
hal.executable private @ex1 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @b ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      hal.return %c3, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048, shared_vtcm_bytes = 4096, ordered_workgroups = true>}
    builtin.module {
      llvm.func @b(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}
hal.executable private @ex2 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @c ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      hal.return %c2, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 4096, shared_vtcm_bytes = 8192, ordered_workgroups = true>}
    builtin.module {
      llvm.func @c(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

// CHECK: remark: merged 3 dispatches into 1
// CHECK: remark: merged dispatch tc_mk0: 3 calls, shared VTCM 8192, 4096 bytes a worker: 6 of 6 workers

// CHECK-LABEL: hal.executable private @tc_megakernel
// CHECK:           hal.executable.export public @tc_mk0
// CHECK:             attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 4096, shared_vtcm_bytes = 8192, ordered_workgroups = true>}
// CHECK:             llvm.func @tc_mk0(
// @a: its range at 0, its waits from 0; profiled, its time is call 0's.
// CHECK:               %[[A_NOW:[0-9]+]] = llvm.call @hexagon_runtime_zone_begin()
// CHECK-NEXT:          llvm.br ^[[A_TIMED:bb[0-9]+]](%[[A_NOW]] : i64)
// CHECK-NEXT:        ^[[A_TIMED]](%[[A_START:[0-9]+]]: i64):
// CHECK:               llvm.call @hexagon_runtime_vtcm_view(%{{.+}}, %[[VIEW:[0-9]+]], %[[A0:[0-9]+]], %[[A4:[0-9]+]], %{{[0-9]+}}) :
// CHECK:               llvm.call @hexagon_runtime_workgroup_rebase(
// CHECK-NEXT:          llvm.call @a(
// CHECK-NEXT:          llvm.cond_br %{{.+}}, ^[[A_END:bb[0-9]+]], ^[[A_COUNT:bb[0-9]+]]
// CHECK-NEXT:        ^[[A_END]]:
// CHECK-NEXT:          %[[A_CALL:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_call_end(%[[A_CALL]], %[[A_START]])
// CHECK-NEXT:          llvm.br ^[[A_COUNT]]
// CHECK-NEXT:        ^[[A_COUNT]]:
// CHECK-NEXT:          llvm.call @hexagon_runtime_returned_add(%{{.+}})
// @b: its range at 4096, its waits from 3.
// CHECK:               %[[B0:.+]] = llvm.mlir.constant(4096 : i32) : i32
// CHECK-NEXT:          %[[B4:.+]] = llvm.mlir.constant(4096 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_vtcm_view(%{{.+}}, %[[VIEW]], %[[B0]], %[[B4]], %{{[0-9]+}}) :
// CHECK:               llvm.call @hexagon_runtime_workgroup_rebase(
// CHECK-NEXT:          llvm.call @b(
// CHECK-NEXT:          llvm.cond_br %{{.+}}, ^[[B_END:bb[0-9]+]], ^[[B_COUNT:bb[0-9]+]]
// CHECK-NEXT:        ^[[B_END]]:
// CHECK-NEXT:          %[[B_CALL:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_call_end(%[[B_CALL]], %{{.+}})
// CHECK-NEXT:          llvm.br ^[[B_COUNT]]
// CHECK-NEXT:        ^[[B_COUNT]]:
// CHECK-NEXT:          llvm.call @hexagon_runtime_returned_add(%{{.+}})
// @c: once 6 workgroups returned, its range at 0 again.
// CHECK:               llvm.call @hexagon_runtime_returned_wait(%{{.+}})
// CHECK:               %[[C0:[0-9]+]] = llvm.mlir.constant(0 : i32) : i32{{[[:space:]]+}}%[[C8:[0-9]+]] = llvm.mlir.constant(8192 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_vtcm_view(%{{.+}}, %[[VIEW]], %[[C0]], %[[C8]], %{{[0-9]+}}) :
// CHECK:               llvm.call @hexagon_runtime_workgroup_rebase(
// CHECK-NEXT:          llvm.call @c(
// CHECK-NEXT:          llvm.cond_br %{{.+}}, ^[[C_END:bb[0-9]+]], ^[[C_COUNT:bb[0-9]+]]
// CHECK-NEXT:        ^[[C_END]]:
// CHECK-NEXT:          %[[C_CALL:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_call_end(%[[C_CALL]], %{{.+}})
// CHECK-NEXT:          llvm.br ^[[C_COUNT]]
// CHECK-NEXT:        ^[[C_COUNT]]:
// CHECK-NEXT:          llvm.call @hexagon_runtime_returned_add(%{{.+}})

// CHECK-LABEL: util.func public @main
util.func public @main() -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c128} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%t as %b: !stream.resource<transient>{%c128}) {
    // CHECK-NOT: stream.cmd.fill
    // CHECK: stream.cmd.dispatch @tc_megakernel::@embedded_elf_hexagon::@tc_mk0[%c8] {
    // CHECK-NEXT:   rw %{{.+}}[%c0{{.*}} for %c128] : !stream.resource<transient>{%c128}
    // CHECK-NEXT: }
    stream.cmd.concurrent {
      stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@a {
        rw %b[%c0 for %c64] : !stream.resource<transient>{%c128}
      }
      stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@b {
        rw %b[%c64 for %c64] : !stream.resource<transient>{%c128}
      }
    }
    stream.cmd.dispatch @ex2::@embedded_elf_hexagon::@c {
      rw %b[%c0 for %c128] : !stream.resource<transient>{%c128}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c128} => !stream.timepoint
  util.return %d : !stream.timepoint
}
