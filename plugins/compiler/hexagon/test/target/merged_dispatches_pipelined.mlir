// RUN: iree-opt --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1})" %s 2>&1 | FileCheck %s

// Tests that pipelined dispatches merge: the merged dispatch is pipelined, and
// each worker's slice holds an area of slots before the most any call
// allocates (@q's 6144). The area holds the largest pool (@r's 8192) and any
// two calls' slots apart: @r's slot takes 6144 of its pool, @p's, unknown, all
// 4096 of its own, so 10240. In slot 1 a call's pool ends where the area
// ends: its view moves it by the slot times 6144 (@p) or 2048 (@r). A
// pipelined call's workgroup prepares ahead only if the runtime lets it
// (prepare_now: its call, its level's first workgroup, or 0 for @r, whose
// prepare reads only constants), else in its execute, past its level's wait
// (prepare_late, then prepared empties the partition for the execute). @q
// prepares nothing and keeps the partition.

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
hal.executable private @ex2 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @r ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      hal.return %c2, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 10240, shared_vtcm_bytes = 0, ordered_workgroups = false, persistent_vtcm_bytes = 8192, pipelined_workgroups = true, persistent_slot_bytes = 6144, constant_prepare = true>}
    builtin.module {
      llvm.func @r(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

// CHECK: remark: merged 3 dispatches into 1
// CHECK: remark: merged dispatch tc_mk0: 3 calls, shared VTCM 0, 16384 bytes a worker: 6 of 6 workers, pipelined

// CHECK-LABEL: hal.executable private @tc_megakernel
// CHECK:           hal.executable.export public @tc_mk0
// CHECK:             attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 16384, persistent_vtcm_bytes = 10240, pipelined_workgroups = true>}
// CHECK:             llvm.func @tc_mk0(
// CHECK:               %[[STAGE:.+]] = llvm.call @hexagon_runtime_workgroup_stage(%{{.+}})
// CHECK:               %[[PHASE:.+]] = llvm.and %[[STAGE]]
// CHECK:               %[[PREPARING:.+]] = llvm.icmp "eq" %[[PHASE]]
// CHECK:               %[[SLOT:.+]] = llvm.lshr %[[STAGE]]
// @p (level 0): call 0, its level from workgroup 0.
// CHECK:             ^bb1:
// CHECK:               llvm.cond_br %[[PREPARING]], ^[[P_PREP:.+]], ^[[P_EXEC:.+]]
// @q prepares nothing.
// CHECK:             ^bb2:
// CHECK:               llvm.cond_br %[[PREPARING]], ^[[Q_PREP:.+]], ^[[Q_EXEC:.+]]
// @r (level 1): call 2, its level from workgroup 5.
// CHECK:             ^bb3:
// CHECK:               llvm.cond_br %[[PREPARING]], ^[[R_PREP:.+]], ^[[R_EXEC:.+]]
// CHECK:             ^[[P_PREP]]:
// CHECK:               %[[P_KEY:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_workgroup_prepare_now(%{{.+}}, %[[P_KEY]], %{{.+}})
// CHECK:             ^[[P_EXEC]]:
// CHECK-NOT:           llvm.call @hexagon_runtime_returned_wait
// CHECK:               %[[P_NOW:[0-9]+]] = llvm.call @hexagon_runtime_zone_begin()
// CHECK-NEXT:          llvm.br ^[[P_TIMED:bb[0-9]+]](%[[P_NOW]] : i64)
// CHECK-NEXT:        ^[[P_TIMED]](%[[P_START:[0-9]+]]: i64):
// CHECK:               %[[P_MOVE:.+]] = llvm.mlir.constant(6144 : i32) : i32
// CHECK-NEXT:          %[[P_POOL:.+]] = llvm.mul %[[SLOT]], %[[P_MOVE]]
// CHECK:               llvm.call @hexagon_runtime_vtcm_view(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[P_POOL]])
// CHECK:               llvm.call @hexagon_runtime_workgroup_prepare_late(%{{.+}})
// CHECK:               llvm.call @p(
// CHECK-NEXT:          llvm.return
// CHECK:               llvm.call @p(
// CHECK:               llvm.call @hexagon_runtime_workgroup_prepared(
// CHECK:               llvm.call @p(
// CHECK-NEXT:          llvm.cond_br %{{.+}}, ^[[P_END:bb[0-9]+]], ^[[P_COUNT:bb[0-9]+]]
// CHECK-NEXT:        ^[[P_END]]:
// CHECK-NEXT:          %[[P_CALL:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_call_end(%[[P_CALL]], %[[P_START]])
// CHECK-NEXT:          llvm.br ^[[P_COUNT]]
// CHECK-NEXT:        ^[[P_COUNT]]:
// CHECK-NEXT:          llvm.call @hexagon_runtime_returned_add(%{{.+}})
// CHECK:             ^[[Q_PREP]]:
// CHECK-NEXT:          %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT:          llvm.return %[[ZERO]]
// CHECK:             ^[[Q_EXEC]]:
// CHECK-NOT:           llvm.call @hexagon_runtime_workgroup_prepare
// CHECK-NOT:           llvm.call @hexagon_runtime_vtcm_view
// CHECK:               llvm.call @q(
// CHECK-NEXT:          llvm.cond_br %{{.+}}, ^[[Q_END:bb[0-9]+]], ^[[Q_COUNT:bb[0-9]+]]
// CHECK-NEXT:        ^[[Q_END]]:
// CHECK-NEXT:          %[[Q_CALL:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_call_end(%[[Q_CALL]], %{{.+}})
// CHECK-NEXT:          llvm.br ^[[Q_COUNT]]
// CHECK-NEXT:        ^[[Q_COUNT]]:
// CHECK-NEXT:          llvm.call @hexagon_runtime_returned_add(%{{.+}})
// CHECK:             ^[[R_PREP]]:
// CHECK:               %[[R_FROM:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT:          %[[R_KEY:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_workgroup_prepare_now(%{{.+}}, %[[R_KEY]], %[[R_FROM]])
// CHECK:             ^[[R_EXEC]]:
// CHECK-NEXT:          llvm.call @hexagon_runtime_returned_wait(
// CHECK:               %[[R_MOVE:.+]] = llvm.mlir.constant(2048 : i32) : i32
// CHECK-NEXT:          %[[R_POOL:.+]] = llvm.mul %[[SLOT]], %[[R_MOVE]]
// CHECK:               llvm.call @hexagon_runtime_vtcm_view(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[R_POOL]])
// CHECK:               llvm.call @hexagon_runtime_workgroup_prepare_late(%{{.+}})
// CHECK:               llvm.call @r(
// CHECK:               llvm.call @hexagon_runtime_workgroup_prepared(
// CHECK:               llvm.call @r(
// CHECK-NEXT:          llvm.cond_br %{{.+}}, ^[[R_END:bb[0-9]+]], ^[[R_COUNT:bb[0-9]+]]
// CHECK-NEXT:        ^[[R_END]]:
// CHECK-NEXT:          %[[R_CALL:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT:          llvm.call @hexagon_runtime_call_end(%[[R_CALL]], %{{.+}})
// CHECK-NEXT:          llvm.br ^[[R_COUNT]]
// CHECK-NEXT:        ^[[R_COUNT]]:
// CHECK-NEXT:          llvm.call @hexagon_runtime_returned_add(%{{.+}})

// CHECK-LABEL: util.func public @main
util.func public @main() -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c128} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%t as %b: !stream.resource<transient>{%c128}) {
    // CHECK: stream.cmd.dispatch @tc_megakernel::@embedded_elf_hexagon::@tc_mk0[%c7] {
    stream.cmd.concurrent {
      stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@p {
        rw %b[%c0 for %c64] : !stream.resource<transient>{%c128}
      }
      stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@q {
        rw %b[%c64 for %c64] : !stream.resource<transient>{%c128}
      }
    }
    stream.cmd.dispatch @ex2::@embedded_elf_hexagon::@r {
      rw %b[%c0 for %c128] : !stream.resource<transient>{%c128}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c128} => !stream.timepoint
  util.return %d : !stream.timepoint
}
