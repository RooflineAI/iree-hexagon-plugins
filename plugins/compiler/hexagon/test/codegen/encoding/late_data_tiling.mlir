// RUN: iree-opt --pass-pipeline='builtin.module(iree-stream-specialize-encodings)' %s | FileCheck %s

// Data tiling after dispatch creation keeps every layout: only early data
// tiling packs weights for HMX.
// CHECK-DAG: #[[$IDENTITY:.+]] = #iree_encoding.testing<layouts = [#iree_encoding.identity]>
// CHECK-LABEL: util.func public @identity
// CHECK: stream.tensor.empty {{.+}} : tensor<?x0xf16, #[[$IDENTITY]]>

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {target_triple = "hexagon-unknown-unknown-elf", iree.encoding.resolver = #iree_hexagon.encoding_resolver<>}>
#device = #hal.device.target<"hexagon", [#target]> : !hal.device
#encoding = #iree_encoding.testing<>
util.global private @device = #device
util.func public @identity(%rows: index, %size: index) {
  %0 = stream.tensor.empty on(#hal.device.affinity<@device>) : tensor<?x0xf16, #encoding>{%rows} in !stream.resource<*>{%size}
  util.return
}
