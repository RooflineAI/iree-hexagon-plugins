// RUN: iree-opt --iree-hexagon-megakernel-resident-min-kib=0 --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1 resident=true})" %s 2>&1 | FileCheck %s

// Tests that a call whose shared VTCM stages a value as it is (staged_binding)
// takes it on the value kept resident: @a writes the transient's [2048,
// 6144), which @b alone reads through its binding 0 and copies whole into its
// 4096 bytes of shared VTCM. The value lives in @a's and @b's levels, so the
// window starts past @a's 4096 bytes of shared VTCM, the value at 2048 in it,
// 2 KiB-aligned, and @b's view of its shared VTCM is the value, at 6144. @c's
// level, past the value's, takes 8192 bytes from 0 again, over it. The
// merged dispatch's shared VTCM is the window's end, 10240. @b's first
// workgroup only stages the value (staging_workgroups = 1): in place, it
// returns at once, @b unrun, and @b's second waits for @a's one and it, 2
// returned.
// CHECK: remark: calls with their shared memory on a value kept resident: 1
// CHECK: remark: kept transient values resident: 8192 bytes of bindings
// CHECK: remark: merged dispatch tc_mk0: 3 calls, shared VTCM 8192, 2048 bytes a worker: 6 of 6 workers, 6144 bytes of values resident from 4096, 1 calls' shared VTCM on them

// CHECK-LABEL: hal.executable private @tc_megakernel
// CHECK:           attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048, shared_vtcm_bytes = 10240>}
// CHECK:             llvm.func @tc_mk0(
// @a: its output resident past the window's start at 4096, its shared VTCM
// at 0.
// CHECK:               %[[WINDOW:.+]] = llvm.mlir.constant(4096 : i32) : i32
// CHECK-NEXT:          %[[RESIDENT:.+]] = llvm.mlir.constant(6144 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_vtcm_shared(%arg2, %[[WINDOW]], %[[RESIDENT]])
// CHECK:               %[[A_BYTES:.+]] = llvm.mlir.constant(4096 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_vtcm_view(%arg2, %{{.+}}, %{{.+}}, %[[A_BYTES]], %{{.+}})
// CHECK:               llvm.call @a(
// @b's workgroup 0 returns unrun; its other waits for @a's and it, 2.
// CHECK:               %[[EARLY:.+]] = llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT:          %[[PLUS:.+]] = llvm.add %[[START:.+]], %[[EARLY]] : i64
// CHECK-NEXT:          %[[TWO:.+]] = llvm.trunc %[[PLUS]] : i64 to i32
// CHECK-NEXT:          %[[LOCAL:.+]] = llvm.sub %{{.+}}, %[[START]] : i64
// CHECK-NEXT:          %[[ONE:.+]] = llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT:          %[[STAGING:.+]] = llvm.icmp "ult" %[[LOCAL]], %[[ONE]] : i64
// CHECK-NEXT:          llvm.cond_br %[[STAGING]], ^[[SKIPPED:bb[0-9]+]], ^[[RUNS:bb[0-9]+]]
// CHECK:               llvm.call @hexagon_runtime_vtcm_view(%arg2, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}})
// CHECK:               llvm.call @c(
// CHECK:             ^[[SKIPPED]]:
// CHECK-NEXT:          llvm.call @hexagon_runtime_returned_add(%arg2)
// CHECK-NEXT:          %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT:          llvm.return %[[ZERO]] : i32
// CHECK:             ^[[RUNS]]:
// CHECK-NEXT:          llvm.call @hexagon_runtime_returned_wait(%arg2, %[[TWO]])
// @b: its shared VTCM on the value, at the window's 4096 and the value's 2048.
// CHECK:               llvm.call @hexagon_runtime_vtcm_shared(%arg2, %{{.+}}, %{{.+}})
// CHECK:               %[[ON:.+]] = llvm.mlir.constant(6144 : i32) : i32
// CHECK-NEXT:          %[[B_BYTES:.+]] = llvm.mlir.constant(4096 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_vtcm_view(%arg2, %{{.+}}, %[[ON]], %[[B_BYTES]], %{{.+}})
// CHECK:               llvm.call @b(
// CHECK-NOT:           llvm.call @b(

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
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048, shared_vtcm_bytes = 4096, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = false, persistent_slot_bytes = 0, constant_prepare = false, staged_binding = -1>}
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
      %c2 = arith.constant 2 : index
      hal.return %c2, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048, shared_vtcm_bytes = 4096, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = false, persistent_slot_bytes = 0, constant_prepare = false, staged_binding = 0, staging_workgroups = 1>}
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
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048, shared_vtcm_bytes = 8192, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = false, persistent_slot_bytes = 0, constant_prepare = false, staged_binding = -1>}
    builtin.module {
      llvm.func @c(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

// CHECK-LABEL: util.func public @main
util.func public @main(%ext: !stream.resource<external>) -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c2048 = arith.constant 2048 : index
  %c4096 = arith.constant 4096 : index
  %c8192 = arith.constant 8192 : index
  %c16384 = arith.constant 16384 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c16384} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%t as %b: !stream.resource<transient>{%c16384}, %ext as %e: !stream.resource<external>{%c4096}) {
    // CHECK: stream.cmd.dispatch @tc_megakernel::@embedded_elf_hexagon::@tc_mk0[%c4]
    // CHECK: stream.cmd.copy
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@a {
      ro %e[%c0 for %c4096] : !stream.resource<external>{%c4096},
      wo %b[%c2048 for %c4096] : !stream.resource<transient>{%c16384}
    }
    stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@b {
      ro %b[%c2048 for %c4096] : !stream.resource<transient>{%c16384},
      wo %e[%c0 for %c4096] : !stream.resource<external>{%c4096}
    }
    stream.cmd.dispatch @ex2::@embedded_elf_hexagon::@c {
      ro %e[%c0 for %c4096] : !stream.resource<external>{%c4096},
      wo %b[%c8192 for %c4096] : !stream.resource<transient>{%c16384}
    }
    stream.cmd.copy %b[%c8192], %e[%c0], %c4096 : !stream.resource<transient>{%c16384} -> !stream.resource<external>{%c4096}
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c16384} => !stream.timepoint
  util.return %d : !stream.timepoint
}
