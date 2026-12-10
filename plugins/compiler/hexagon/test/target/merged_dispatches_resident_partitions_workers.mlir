// RUN: iree-opt --iree-hal-megakernel-resident-split-min-kib=64 --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=6 resident=true})" %s 2>&1 | FileCheck %s

// @shared_scratch uses 1 MiB per worker, which can overlap idle private
// slices while the weight ring is active. Dropping @ring from a group with
// both scratch calls would require 6 MiB shared plus 1 MiB per worker in
// the 8 MiB pool. Recheck that cut and keep both groups at six workers.
// CHECK: remark: calls of tc_mk0: ring,private_scratch
// CHECK: remark: merged dispatch tc_mk0: {{.*}}6 of 6 workers
// CHECK: remark: calls of tc_mk1: shared_scratch,copy,copy
// CHECK: remark: merged dispatch tc_mk1: {{.*}}6 of 6 workers, 1048576 bytes of values resident

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @kernels {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @ring ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 655360, shared_vtcm_bytes = 65536, ordered_workgroups = false, persistent_vtcm_bytes = 524288, pipelined_workgroups = true, persistent_slot_bytes = 262144, constant_prepare = true, staged_binding = -1, staging_workgroups = 0, input_slot_bytes = 262144, ring_release_hmx_count = 2>}
    hal.executable.export public @private_scratch ordinal(1) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 1048576, shared_vtcm_bytes = 2048>}
    hal.executable.export public @shared_scratch ordinal(2) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 1048576>}
    hal.executable.export public @copy ordinal(3) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048>}
    builtin.module {
      llvm.func @ring(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
      llvm.func @private_scratch(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
      llvm.func @shared_scratch(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
      llvm.func @copy(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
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
    stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@ring {
      ro %e[%offset for %length] : !stream.resource<external>{%length},
      wo %e[%offset for %length] : !stream.resource<external>{%length}
    }
    stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@private_scratch {
      ro %e[%offset for %length] : !stream.resource<external>{%length},
      wo %e[%offset for %length] : !stream.resource<external>{%length}
    }
    stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@shared_scratch {
      ro %e[%offset for %length] : !stream.resource<external>{%length},
      wo %e[%offset for %length] : !stream.resource<external>{%length}
    }
    stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@copy {
      ro %e[%offset for %length] : !stream.resource<external>{%length},
      wo %b[%offset for %length] : !stream.resource<transient>{%length}
    }
    stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@copy {
      ro %b[%offset for %length] : !stream.resource<transient>{%length},
      wo %e[%offset for %length] : !stream.resource<external>{%length}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%length} => !stream.timepoint
  util.return %d : !stream.timepoint
}
