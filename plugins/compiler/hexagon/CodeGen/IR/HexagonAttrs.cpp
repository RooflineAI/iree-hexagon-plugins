// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "hexagon/CodeGen/IR/HexagonDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cstdint>

#include "hexagon/CodeGen/IR/HexagonEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "hexagon/CodeGen/IR/HexagonAttrs.cpp.inc"

using namespace mlir;

namespace mlir::iree_compiler::IREE::Hexagon {

static HexagonPipelineBuilder &getHexagonPipelineBuilderStorage() {
  static HexagonPipelineBuilder builder = nullptr;
  return builder;
}

void registerHexagonPipelineBuilder(HexagonPipelineBuilder builder) {
  [[maybe_unused]] static bool registered = false;
  assert(!registered && "Hexagon pipeline builder registered more than once");
  registered = true;
  getHexagonPipelineBuilderStorage() = builder;
}

LogicalResult
PipelineAttr::buildPipeline(OpPassManager &pm,
                            const CodegenPipelineOptions *options) const {
  HexagonPipelineBuilder builder = getHexagonPipelineBuilderStorage();
  assert(builder && "no Hexagon pipeline builder registered; ensure "
                    "registerHexagonCodeGenPasses() was called");
  return builder(*this, pm, options);
}

LogicalResult DispatchResourcesAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, bool hvx, bool hmx,
    int64_t threads, int64_t vtcmBytes, int64_t sharedVtcmBytes,
    bool orderedWorkgroups, int64_t persistentVtcmBytes,
    bool pipelinedWorkgroups, int64_t persistentSlotBytes, bool constantPrepare,
    int64_t stagedBinding, int64_t stagingWorkgroups) {
  if (threads < 1)
    return emitError() << "threads must be at least 1, got " << threads;
  if (sharedVtcmBytes < 0 || sharedVtcmBytes > UINT32_MAX - 2047)
    return emitError() << "shared_vtcm_bytes must fit the DSP address space";
  if (orderedWorkgroups && threads != 1)
    return emitError() << "ordered_workgroups requires threads = 1";
  if (vtcmBytes < 0)
    return emitError() << "vtcm_bytes must be nonnegative, got " << vtcmBytes;
  if (persistentVtcmBytes < 0 || persistentVtcmBytes > UINT32_MAX - 2047 ||
      persistentVtcmBytes > vtcmBytes)
    return emitError() << "persistent_vtcm_bytes must fit within vtcm_bytes";
  if (pipelinedWorkgroups && (threads != 1 || hmx))
    return emitError()
           << "pipelined_workgroups requires threads = 1 and hmx = false";
  if (persistentSlotBytes < 0 || persistentSlotBytes > persistentVtcmBytes)
    return emitError()
           << "persistent_slot_bytes must fit within persistent_vtcm_bytes";
  if (constantPrepare && !pipelinedWorkgroups)
    return emitError() << "constant_prepare requires pipelined_workgroups";
  if (stagedBinding < -1 || (stagedBinding >= 0 && !sharedVtcmBytes))
    return emitError() << "staged_binding needs shared_vtcm_bytes";
  if (stagingWorkgroups < 0 || (stagingWorkgroups && stagedBinding < 0))
    return emitError() << "staging_workgroups needs staged_binding";

  return success();
}

} // namespace mlir::iree_compiler::IREE::Hexagon

void mlir::iree_compiler::IREE::Hexagon::IREEHexagonDialect::
    registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "hexagon/CodeGen/IR/HexagonAttrs.cpp.inc"
      >();
}
