// RUN: iree-opt --iree-hexagon-megakernel-resident-min-kib=0 --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1 resident=true})" %s 2>&1 | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1 resident=true})" %s 2>&1 | FileCheck %s --check-prefix=SMALL

// Tests that a transient value only the merged dispatch writes and reads
// lives in shared VTCM: @a writes the transient's [0, 64), which @b alone
// reads, so both bindings point into the resident bytes past the calls'
// shared ranges (none here), 2048 of them; each call asks for them. @b's
// [64, 128) stays in the transient: the copy after the group reads it. By
// default a value smaller than 64 KiB stays in the transient, where L2 holds
// it (SMALL).
// SMALL: remark: merged 2 dispatches into 1
// SMALL-NOT: remark: kept transient values resident
// SMALL-NOT: llvm.call @hexagon_runtime_vtcm_shared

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
hal.executable private @ex1 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @b ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048>}
    builtin.module {
      llvm.func @b(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

// CHECK: remark: merged 2 dispatches into 1; cut at stream.cmd.copy ×1
// CHECK: remark: kept transient values resident: 128 bytes of bindings
// CHECK: remark: merged dispatch tc_mk0: 2 calls, shared VTCM 2048, 2048 bytes a worker: 6 of 6 workers, 2048 bytes of values resident from 0

// CHECK-LABEL: hal.executable private @tc_megakernel
// CHECK:           attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048, shared_vtcm_bytes = 2048>}
// CHECK:             llvm.func @tc_mk0(
// @a: its input from its binding, its output resident at 0.
// CHECK:               %[[A_RESIDENT:.+]] = llvm.call @hexagon_runtime_vtcm_shared(%arg2, %{{.+}}, %{{.+}})
// CHECK:               %[[A_IN:.+]] = llvm.load %{{.+}} : !llvm.ptr -> !llvm.ptr
// CHECK:               llvm.getelementptr %[[A_IN]][%{{.+}}] : (!llvm.ptr, i32) -> !llvm.ptr, i8
// CHECK:               llvm.getelementptr %[[A_RESIDENT]][%{{.+}}] : (!llvm.ptr, i32) -> !llvm.ptr, i8
// CHECK:               llvm.call @a(
// @b: its input resident at 0, its output from its binding.
// CHECK:               %[[B_RESIDENT:.+]] = llvm.call @hexagon_runtime_vtcm_shared(%arg2, %{{.+}}, %{{.+}})
// CHECK:               llvm.getelementptr %[[B_RESIDENT]][%{{.+}}] : (!llvm.ptr, i32) -> !llvm.ptr, i8
// CHECK:               %[[B_OUT:.+]] = llvm.load %{{.+}} : !llvm.ptr -> !llvm.ptr
// CHECK:               llvm.getelementptr %[[B_OUT]][%{{.+}}] : (!llvm.ptr, i32) -> !llvm.ptr, i8
// CHECK:               llvm.call @b(

// CHECK-LABEL: util.func public @main
util.func public @main(%ext: !stream.resource<external>) -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c128} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%t as %b: !stream.resource<transient>{%c128}, %ext as %e: !stream.resource<external>{%c64}) {
    // CHECK: stream.cmd.dispatch @tc_megakernel::@embedded_elf_hexagon::@tc_mk0[%c2]
    // CHECK: stream.cmd.copy
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@a {
      ro %e[%c0 for %c64] : !stream.resource<external>{%c64},
      wo %b[%c0 for %c64] : !stream.resource<transient>{%c128}
    }
    stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@b {
      ro %b[%c0 for %c64] : !stream.resource<transient>{%c128},
      wo %b[%c64 for %c64] : !stream.resource<transient>{%c128}
    }
    stream.cmd.copy %b[%c64], %e[%c0], %c64 : !stream.resource<transient>{%c128} -> !stream.resource<external>{%c64}
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c128} => !stream.timepoint
  util.return %d : !stream.timepoint
}
