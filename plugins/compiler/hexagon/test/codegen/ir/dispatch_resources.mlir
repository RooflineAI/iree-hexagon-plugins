// RUN: iree-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK: #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 4096>
func.func @roundtrip() attributes {resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = 4096>} {
  return
}

// -----

// expected-error @+1 {{vtcm_bytes must be nonnegative, got -1}}
func.func @negative_vtcm() attributes {resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 1, vtcm_bytes = -1>} {
  return
}

// -----

// expected-error @+1 {{threads must be at least 1, got 0}}
func.func @zero_threads() attributes {resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = false, threads = 0, vtcm_bytes = 0>} {
  return
}

// -----

// CHECK: #iree_hexagon.dispatch_resources<hvx = true, hmx = true, threads = 1, vtcm_bytes = 0, shared_vtcm_bytes = 4096, staged_binding = 1>
// Optional fields parse only in full order.
func.func @staged() attributes {resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = true, threads = 1, vtcm_bytes = 0, shared_vtcm_bytes = 4096, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = false, persistent_slot_bytes = 0, constant_prepare = false, staged_binding = 1>} {
  return
}

// -----

// expected-error @+1 {{staged_binding needs shared_vtcm_bytes}}
func.func @staged_without_shared() attributes {resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = true, threads = 1, vtcm_bytes = 0, shared_vtcm_bytes = 0, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = false, persistent_slot_bytes = 0, constant_prepare = false, staged_binding = 0>} {
  return
}

// -----

// CHECK: #iree_hexagon.dispatch_resources<hvx = true, hmx = true, threads = 1, vtcm_bytes = 0, shared_vtcm_bytes = 4096, staged_binding = 1, staging_workgroups = 11>
func.func @staging() attributes {resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = true, threads = 1, vtcm_bytes = 0, shared_vtcm_bytes = 4096, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = false, persistent_slot_bytes = 0, constant_prepare = false, staged_binding = 1, staging_workgroups = 11>} {
  return
}

// -----

// expected-error @+1 {{staging_workgroups needs staged_binding}}
func.func @staging_without_staged() attributes {resources = #iree_hexagon.dispatch_resources<hvx = true, hmx = true, threads = 1, vtcm_bytes = 0, shared_vtcm_bytes = 4096, ordered_workgroups = false, persistent_vtcm_bytes = 0, pipelined_workgroups = false, persistent_slot_bytes = 0, constant_prepare = false, staged_binding = -1, staging_workgroups = 2>} {
  return
}
