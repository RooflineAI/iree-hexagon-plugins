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
    int64_t stagedBinding, int64_t stagingWorkgroups, int64_t inputSlotBytes,
    int64_t ringReleaseHmxCount, int64_t ringLeadingProducers,
    int64_t ringVtcmOffset, int64_t ringVtcmBytes) {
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
  if (inputSlotBytes < 0 || inputSlotBytes > persistentVtcmBytes / 2)
    return emitError()
           << "input_slot_bytes must fit twice within persistent_vtcm_bytes";
  if (ringReleaseHmxCount < 0)
    return emitError() << "ring_release_hmx_count must be nonnegative";
  if (ringLeadingProducers < -1)
    return emitError() << "ring_leading_producers must be at least -1";
  if (ringVtcmOffset < 0 || ringVtcmBytes < 0 ||
      (ringVtcmBytes &&
       ((ringVtcmOffset & 2047) || (ringVtcmBytes & 2047) ||
        ringVtcmOffset > sharedVtcmBytes ||
        ringVtcmBytes > sharedVtcmBytes - ringVtcmOffset)))
    return emitError()
           << "ring_vtcm_offset/bytes must be 2 KiB aligned inside "
              "shared_vtcm_bytes";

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
