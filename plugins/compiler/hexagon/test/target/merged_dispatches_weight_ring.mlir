// RUN: iree-opt --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1})" %s 2>&1 | FileCheck %s

// Tests that pipelined constant-prepare dispatches with `input_slot_bytes`
// stream their immutable weights through a master-owned VTCM ring, moving
// `input_slot_bytes` out of each worker's private slice and emitting
// `hexagon_runtime_ring_acquire` / `hexagon_runtime_ring_release` calls.
// CHECK: remark: merged 2 dispatches into 1
// CHECK: remark: merged dispatch tc_mk0: 2 calls, shared VTCM {{[0-9]+}}, 131072 bytes a worker: 6 of 6 workers, pipelined, weight ring {{[0-9]+}} bytes from {{[0-9]+}}

// CHECK-LABEL: hal.executable private @tc_megakernel
// CHECK:         iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 131072, shared_vtcm_bytes = {{[0-9]+}}, pipelined_workgroups = true, ring_vtcm_offset = {{[0-9]+}}, ring_vtcm_bytes = {{[0-9]+}}>
// CHECK:         llvm.func @tc_mk0(
// CHECK:           llvm.call @hexagon_runtime_ring_acquire(
// CHECK:           llvm.call @ring_mm(
// CHECK:           llvm.call @hexagon_runtime_ring_release(

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @ex0 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @ring_mm ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c12 = arith.constant 12 : index
      hal.return %c12, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 655360, shared_vtcm_bytes = 65536, ordered_workgroups = false, persistent_vtcm_bytes = 524288, pipelined_workgroups = true, persistent_slot_bytes = 262144, constant_prepare = true, staged_binding = -1, staging_workgroups = 0, input_slot_bytes = 262144, ring_release_hmx_count = 2>}
    builtin.module {
      llvm.func @ring_mm(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

hal.executable private @ex1 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @norm ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c6 = arith.constant 6 : index
      hal.return %c6, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 4096>}
    builtin.module {
      llvm.func @norm(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

util.func public @main(%ext: !stream.resource<external>) -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c256 = arith.constant 256 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c256} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%t as %b: !stream.resource<transient>{%c256}, %ext as %e: !stream.resource<external>{%c256}) {
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@ring_mm {
      ro %e[%c0 for %c256] : !stream.resource<external>{%c256},
      wo %b[%c0 for %c256] : !stream.resource<transient>{%c256}
    }
    stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@norm {
      ro %b[%c0 for %c256] : !stream.resource<transient>{%c256},
      wo %e[%c0 for %c256] : !stream.resource<external>{%c256}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c256} => !stream.timepoint
  util.return %d : !stream.timepoint
}
