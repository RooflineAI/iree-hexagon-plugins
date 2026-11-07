// RUN: iree-opt --iree-hexagon-megakernel-constant-mib=1 --pass-pipeline="builtin.module(iree-hal-merge-execution-regions{workers=1})" %s 2>&1 | FileCheck %s

// Tests that a merged dispatch binds at most
// --iree-hexagon-megakernel-constant-mib of constants: the runtime pages a
// large model's weights through its residency budget and holds all of a
// dispatch's at once. Each dispatch reads half a MiB of a constant of its
// own: the first two fit 1 MiB together, the third cuts.

#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>
#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {}>

hal.executable private @ex0 {
  hal.executable.variant public @embedded_elf_hexagon target(#target) attributes {hexagon.native_runtime_linking} {
    hal.executable.export public @d0 ordinal(0) layout(#layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      hal.return %c3, %c1, %c1 : index, index, index
    } <workgroup_size = [1 : index, 1 : index, 1 : index]> attributes {iree_hexagon.dispatch_resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 1536>}
    builtin.module {
      llvm.func @d0(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
        %0 = llvm.mlir.constant(0 : i32) : i32
        llvm.return %0 : i32
      }
    }
  }
}

// CHECK: remark: merged 3 dispatches into 2; cut at constant bytes ×1

// CHECK-LABEL: util.func public @main
util.func public @main(%w0: !stream.resource<constant>, %w1: !stream.resource<constant>, %w2: !stream.resource<constant>) -> !stream.timepoint {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c192 = arith.constant 192 : index
  %half = arith.constant 524288 : index
  %t, %tp = stream.resource.alloca uninitialized : !stream.resource<transient>{%c192} => !stream.timepoint
  %r = stream.cmd.execute await(%tp) => with(%w0 as %a0: !stream.resource<constant>{%half}, %w1 as %a1: !stream.resource<constant>{%half}, %w2 as %a2: !stream.resource<constant>{%half}, %t as %b: !stream.resource<transient>{%c192}) {
    // CHECK: stream.cmd.dispatch @tc_megakernel::@embedded_elf_hexagon::@tc_mk0[%c6] {
    // CHECK-NEXT:   ro %[[A0:.+]][{{.+}}] : !stream.resource<constant>
    // CHECK-NEXT:   rw %[[B:.+]][{{.+}}] : !stream.resource<transient>
    // CHECK-NEXT:   ro %[[A1:.+]][{{.+}}] : !stream.resource<constant>
    // CHECK-NEXT: {{^ *}}}{{$}}
    // CHECK-NEXT: stream.cmd.dispatch @tc_megakernel::@embedded_elf_hexagon::@tc_mk1[%{{.+}}] {
    // CHECK-NEXT:   ro %[[A2:.+]][{{.+}}] : !stream.resource<constant>
    // CHECK-NEXT:   rw %[[B]][{{.+}}] : !stream.resource<transient>
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@d0 {
      ro %a0[%c0 for %half] : !stream.resource<constant>{%half},
      wo %b[%c0 for %c64] : !stream.resource<transient>{%c192}
    }
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@d0 {
      ro %a1[%c0 for %half] : !stream.resource<constant>{%half},
      wo %b[%c64 for %c64] : !stream.resource<transient>{%c192}
    }
    stream.cmd.dispatch @ex0::@embedded_elf_hexagon::@d0 {
      ro %a2[%c0 for %half] : !stream.resource<constant>{%half},
      wo %b[%c128 for %c64] : !stream.resource<transient>{%c192}
    }
  } => !stream.timepoint
  %d = stream.resource.dealloca await(%r) => %t : !stream.resource<transient>{%c192} => !stream.timepoint
  util.return %d : !stream.timepoint
}
