// RUN: iree-opt --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=6 resident=true})" %s 2>&1 | FileCheck %s --implicit-check-not="kept transient values resident"

// A transient captured by an execute can still be observed elsewhere. Its
// last write must remain visible to the caller, a second capture of the
// same allocation, or a later iteration using an enclosing allocation.
// CHECK-COUNT-3: remark: merged 2 dispatches into 1

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @kernels {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @copy ordinal(0) layout(#layout) count(%device: !hal.device, %count: index) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %count, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 2048>}
    builtin.module {
      llvm.func @copy(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

util.func public @escape(%input: !stream.resource<external>) -> !stream.resource<transient> {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %size = arith.constant 1048576 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%size} => !stream.timepoint
  %fence = stream.cmd.execute await(%tp) => with(%t as %a: !stream.resource<transient>{%size}, %input as %ext: !stream.resource<external>{%size}) {
    stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@copy[%one] {
      ro %ext[%zero for %size] : !stream.resource<external>{%size},
      wo %a[%zero for %size] : !stream.resource<transient>{%size}
    }
    stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@copy[%one] {
      ro %ext[%zero for %size] : !stream.resource<external>{%size},
      wo %a[%zero for %size] : !stream.resource<transient>{%size}
    }
  } => !stream.timepoint
  %value = stream.timepoint.await %fence => %t : !stream.resource<transient>{%size}
  util.return %value : !stream.resource<transient>
}

util.func public @alias(%input: !stream.resource<external>) -> !stream.timepoint {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %size = arith.constant 1048576 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%size} => !stream.timepoint
  %fence = stream.cmd.execute await(%tp) => with(%t as %a: !stream.resource<transient>{%size}, %t as %other: !stream.resource<transient>{%size}, %input as %ext: !stream.resource<external>{%size}) {
    stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@copy[%one] {
      ro %ext[%zero for %size] : !stream.resource<external>{%size},
      wo %a[%zero for %size] : !stream.resource<transient>{%size}
    }
    stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@copy[%one] {
      ro %other[%zero for %size] : !stream.resource<transient>{%size},
      wo %ext[%zero for %size] : !stream.resource<external>{%size}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%fence) => %t : !stream.resource<transient>{%size} => !stream.timepoint
  util.return %d : !stream.timepoint
}

util.func public @loop(%input: !stream.resource<external>, %count: index) -> !stream.timepoint {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %size = arith.constant 1048576 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%size} => !stream.timepoint
  %done = scf.for %i = %zero to %count step %one iter_args(%ready = %tp) -> (!stream.timepoint) {
    %fence = stream.cmd.execute await(%ready) => with(%t as %a: !stream.resource<transient>{%size}, %input as %ext: !stream.resource<external>{%size}) {
      // The first iteration only initializes the allocation. Later iterations
      // run the reader before the writer, carrying the result across executes.
      stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@copy[%i] {
        ro %a[%zero for %size] : !stream.resource<transient>{%size},
        wo %ext[%zero for %size] : !stream.resource<external>{%size}
      }
      stream.cmd.dispatch @kernels::@embedded_elf_hexagon::@copy[%one] {
        ro %ext[%zero for %size] : !stream.resource<external>{%size},
        wo %a[%zero for %size] : !stream.resource<transient>{%size}
      }
    } => !stream.timepoint
    scf.yield %fence : !stream.timepoint
  }
  %d = stream.resource.dealloca await(%done) => %t : !stream.resource<transient>{%size} => !stream.timepoint
  util.return %d : !stream.timepoint
}
