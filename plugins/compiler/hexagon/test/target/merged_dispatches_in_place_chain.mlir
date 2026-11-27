// RUN: iree-opt --iree-hexagon-megakernel-resident-min-kib=0 --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1 resident=true})" %s 2>&1 | FileCheck %s

// Tests that values kept resident are taken again while one joins: as
// SigLIP's norm2 -> fc1 -> fc2, @n writes A (1 MiB), which @f1 stages whole
// into its 1 MiB of shared VTCM, and @f1 writes C (4 MiB), which @f2 stages
// whole. Six workers' 512 KiB slices leave 5 MiB. C, the most traffic, is
// tried first: from A's start, beside @f1's shared VTCM, it ends past the
// 4 MiB left. A then fits, @f1 in place on it, which frees @f1's shared VTCM:
// tried again, C fits too, @f2 in place on it, both 5 MiB from A's start.
// CHECK: remark: calls with their shared memory on a value kept resident: 2
// CHECK: remark: kept transient values resident: 10485760 bytes of bindings
// CHECK: remark: merged dispatch tc_mk0: 3 calls, {{.*}} 5242880 bytes of values resident from {{[0-9]+}}, 2 calls' shared VTCM on them

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @ex0 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @n ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 524288, shared_vtcm_bytes = 0, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = false, persistent_slot_bytes = 0, constant_prepare = false, staged_binding = -1>}
    builtin.module {
      llvm.func @n(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}
hal.executable private @ex1 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @f1 ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      hal.return %c2, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 524288, shared_vtcm_bytes = 1048576, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = false, persistent_slot_bytes = 0, constant_prepare = false, staged_binding = 0, staging_workgroups = 1>}
    builtin.module {
      llvm.func @f1(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}
hal.executable private @ex2 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @f2 ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      hal.return %c2, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 524288, shared_vtcm_bytes = 4194304, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = false, persistent_slot_bytes = 0, constant_prepare = false, staged_binding = 0, staging_workgroups = 1>}
    builtin.module {
      llvm.func @f2(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

// CHECK-LABEL: util.func public @main
util.func public @main(%ext: !stream.resource<external>) -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c1M = arith.constant 1048576 : index
  %c2M = arith.constant 2097152 : index
  %c4M = arith.constant 4194304 : index
  %c8M = arith.constant 8388608 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c8M} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%t as %b: !stream.resource<transient>{%c8M}, %ext as %e: !stream.resource<external>{%c1M}) {
    // CHECK: stream.cmd.dispatch @tc_megakernel::@embedded_elf_hexagon::@tc_mk0
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@n {
      ro %e[%c0 for %c1M] : !stream.resource<external>{%c1M},
      wo %b[%c1M for %c1M] : !stream.resource<transient>{%c8M}
    }
    stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@f1 {
      ro %b[%c1M for %c1M] : !stream.resource<transient>{%c8M},
      wo %b[%c2M for %c4M] : !stream.resource<transient>{%c8M}
    }
    stream.cmd.dispatch @ex2::@embedded_elf_hexagon::@f2 {
      ro %b[%c2M for %c4M] : !stream.resource<transient>{%c8M},
      wo %e[%c0 for %c1M] : !stream.resource<external>{%c1M}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c8M} => !stream.timepoint
  util.return %d : !stream.timepoint
}
