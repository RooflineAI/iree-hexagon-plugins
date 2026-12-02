// RUN: iree-opt --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1})" %s 2>&1 | FileCheck %s

// Tests that a non-pipelined large-scratch call (zero persistent VTCM) shares
// the merged dispatch's shared VTCM region across level barriers instead of
// forcing a per-worker VTCM cut: @big_scratch (1 MiB/worker), @small, and
// @wide (5 MiB shared VTCM) all merge into one 6-worker dispatch.
// CHECK: remark: merged 3 dispatches into 1
// CHECK-NOT: cut at VTCM for fewer workers than a call alone
// CHECK: remark: merged dispatch tc_mk0: 3 calls, shared VTCM 6291456, 2048 bytes a worker: 6 of 6 workers

// CHECK-LABEL: util.func public @main
// CHECK:         stream.cmd.dispatch @tc_megakernel::@embedded_elf_hexagon::@tc_mk0
// CHECK-NOT:     stream.cmd.dispatch @ex

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @ex0 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @small ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c6 = arith.constant 6 : index
      hal.return %c6, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048>}
    builtin.module {
      llvm.func @small(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

hal.executable private @ex1 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @big_scratch ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c6 = arith.constant 6 : index
      hal.return %c6, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 1048576>}
    builtin.module {
      llvm.func @big_scratch(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

hal.executable private @ex2 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @wide ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c6 = arith.constant 6 : index
      hal.return %c6, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048, shared_vtcm_bytes = 5242880>}
    builtin.module {
      llvm.func @wide(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

util.func public @main() -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c256 = arith.constant 256 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c256} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%t as %b: !stream.resource<transient>{%c256}) {
    stream.cmd.dispatch @ex1::@embedded_elf_hexagon::@big_scratch {
      rw %b[%c0 for %c64] : !stream.resource<transient>{%c256}
    }
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@small {
      rw %b[%c0 for %c64] : !stream.resource<transient>{%c256}
    }
    stream.cmd.dispatch @ex2::@embedded_elf_hexagon::@wide {
      rw %b[%c0 for %c64] : !stream.resource<transient>{%c256}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c256} => !stream.timepoint
  util.return %d : !stream.timepoint
}
