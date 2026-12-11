// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/CodeGen/Conversion/HexagonRuntimeLinking.h"

#include "hexagon/Conversion/DMAToLLVM/DMAExternalFnNames.h"
#include "hexagon/Conversion/HexKLToLLVM/HexKLExternalFnNames.h"
#include "hexagon/Conversion/HexagonMemToLLVM/HexagonMemExternalFnNames.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"

namespace mlir::iree_compiler::hexagon::codegen {

std::optional<RuntimeExecution> getRuntimeExecution(llvm::StringRef name) {
  return llvm::StringSwitch<std::optional<RuntimeExecution>>(name)
      .Cases({kVtcmPersistentFnName, kVtcmInputFnName, kWorkgroupStageFnName,
              kWorkgroupDmaSaveFnName, kWorkgroupDmaAwaitFnName},
             RuntimeExecution::Scalar)
      .Cases({kVtcmSharedFnName, kWorkgroupWaitFnName, kWorkgroupPublishFnName},
             RuntimeExecution::Scalar)
      .Cases({kWorkgroupRebaseFnName, kReturnedAddFnName, kReturnedWaitFnName,
              kVtcmViewFnName, kWorkgroupLevelFnName,
              kWorkgroupPrepareNowFnName, kWorkgroupPrepareLateFnName,
              kWorkgroupPreparedFnName, kCallEndFnName, kRingIsMasterFnName,
              kRingSkipFnName, kRingAllocFnName, kRingAcquireFnName,
              kRingReleaseFnName},
             RuntimeExecution::Scalar)
      .Cases({"hexagon_runtime_dma_start", "hexagon_runtime_dma_wait",
              "hexagon_runtime_ring_dma_start", "hexagon_runtime_dma2d_start",
              "hexagon_runtime_dma2d_start_counted",
              "hexagon_runtime_dma_finish"},
             RuntimeExecution::Scalar)
      // A copy in VTCM it makes now, by HVX (rt/dma.h).
      .Case("hexagon_runtime_dma2d_start_now", RuntimeExecution::HVX)
      .Cases({"hexagon_runtime_profiler_zone_begin",
              "hexagon_runtime_profiler_zone_end", "hexagon_runtime_zone_begin",
              "hexagon_runtime_zone_end"},
             RuntimeExecution::Scalar)
      .Cases({"hexagon_runtime_hmx_matmul_grid_f16",
              "hexagon_runtime_hmx_matmul_pairs_grid_f16",
              "hexagon_runtime_hmx_matmul_grid_a16",
              "hexagon_runtime_hmx_await"},
             RuntimeExecution::Scalar)
      .Cases({"iree_hexagon_hmx_pack_f16",
              "iree_hexagon_hmx_pack_transposed_f16",
              "iree_hexagon_hmx_pack_strided_f16"},
             RuntimeExecution::HVX)
      .Cases({"iree_hexagon_hmx_unpack_acc_f16_to_f32",
              "iree_hexagon_hmx_unpack_acc_f16_to_f16",
              "iree_hexagon_hmx_unpack_store_f16_to_f32"},
             RuntimeExecution::HVX)
      .Cases({"hexagon_runtime_hmx_setup_read_f16",
              "hexagon_runtime_memref_copy",
              "hexagon_runtime_hmx_matmul_grid_f16_start",
              "hexagon_runtime_hmx_matmul_grid_a16_start"},
             RuntimeExecution::HVX)
      .Cases({"iree_hexagon_hmx_acc_setup_read_f16",
              "iree_hexagon_hmx_acc_clear_f16", "iree_hexagon_hmx_mma_f16",
              "iree_hexagon_hmx_acc_read_f16"},
             RuntimeExecution::HMX)
      .Cases({"iree_hexagon_hmx_matmul_grid_f16",
              "iree_hexagon_hmx_matmul_pairs_grid_f16",
              "iree_hexagon_hmx_matmul_grid_a16"},
             RuntimeExecution::HMX)
      .Default(std::nullopt);
}

const llvm::StringSet<> &getHexagonRuntimeSymbolNames() {
  static const llvm::StringSet<> names = [] {
    llvm::StringSet<> set;
    set.insert(mlir::hexagon::getDMAStartFnName());
    set.insert("hexagon_runtime_ring_dma_start");
    set.insert(mlir::hexagon::getDMA2DStartFnName());
    set.insert("hexagon_runtime_dma2d_start_counted");
    set.insert("hexagon_runtime_dma2d_start_now");
    set.insert("hexagon_runtime_dma_finish");
    set.insert(mlir::hexagon::getDMAWaitFnName());
    for (bool isCroutonType : {false, true}) {
      set.insert(mlir::hexagonmem::getAllocFnName(isCroutonType));
      set.insert(mlir::hexagonmem::getDeallocFnName(isCroutonType));
    }
    set.insert(mlir::hexagonmem::getCopyFnName());
    set.insert(kVtcmAllocFnName);
    set.insert(kVtcmSharedFnName);
    set.insert(kVtcmPersistentFnName);
    set.insert(kVtcmInputFnName);
    set.insert(kWorkgroupStageFnName);
    set.insert(kWorkgroupDmaSaveFnName);
    set.insert(kWorkgroupDmaAwaitFnName);
    set.insert(kWorkgroupWaitFnName);
    set.insert(kWorkgroupPublishFnName);
    set.insert(kWorkgroupRebaseFnName);
    set.insert(kReturnedAddFnName);
    set.insert(kCallEndFnName);
    set.insert(kReturnedWaitFnName);
    set.insert(kVtcmViewFnName);
    set.insert(kWorkgroupLevelFnName);
    set.insert(kWorkgroupPrepareNowFnName);
    set.insert(kWorkgroupPrepareLateFnName);
    set.insert(kWorkgroupPreparedFnName);
    set.insert(kRingIsMasterFnName);
    set.insert(kRingSkipFnName);
    set.insert(kRingAllocFnName);
    set.insert(kRingAcquireFnName);
    set.insert(kRingReleaseFnName);
    // Threads inside a VTCM tile. The skel links hexagon-mlir's MLIR async
    // runtime, whose token, reference counting and error functions the
    // generated code calls directly. Group creation, thread launch and the
    // await are renamed to the skel's hexagon_runtime_thread_* wrappers of it
    // (see getNativeRuntimeHelperNameMap), and the coroutine frames use the
    // skel's frame allocator.
    for (llvm::StringRef name :
         {"mlirAsyncRuntimeAddRef", "mlirAsyncRuntimeDropRef",
          "mlirAsyncRuntimeCreateToken", "mlirAsyncRuntimeEmplaceToken",
          "mlirAsyncRuntimeIsTokenError", "mlirAsyncRuntimeAwaitToken",
          "mlirAsyncRuntimeAddTokenToGroup", "mlirAsyncRuntimeIsGroupError"})
      set.insert(name);
    set.insert(kCoroAllocFnName);
    set.insert(kCoroFreeFnName);
    set.insert("hexagon_runtime_profiler_zone_begin");
    set.insert("hexagon_runtime_profiler_zone_end");
    set.insert("hexagon_runtime_zone_begin");
    set.insert("hexagon_runtime_zone_end");
    set.insert("hexagon_runtime_hmx_setup_read_f16");
    set.insert("hexagon_runtime_hmx_matmul_grid_f16");
    set.insert("hexagon_runtime_hmx_matmul_grid_f16_start");
    set.insert("hexagon_runtime_hmx_matmul_grid_a16");
    set.insert("hexagon_runtime_hmx_matmul_grid_a16_start");
    set.insert("hexagon_runtime_hmx_await");
    set.insert("hexagon_runtime_hmx_matmul_pairs_grid_f16");
    set.insert("iree_hexagon_hmx_pack_f16");
    set.insert("iree_hexagon_hmx_pack_transposed_f16");
    set.insert("iree_hexagon_hmx_unpack_acc_f16_to_f32");
    set.insert("iree_hexagon_hmx_unpack_acc_f16_to_f16");
    set.insert("iree_hexagon_hmx_unpack_store_f16_to_f32");
    set.insert("iree_hexagon_hmx_acc_setup_read_f16");
    set.insert("iree_hexagon_hmx_acc_clear_f16");
    set.insert("iree_hexagon_hmx_mma_f16");
    set.insert("iree_hexagon_hmx_acc_read_f16");
    set.insert("iree_hexagon_hmx_matmul_grid_f16");
    set.insert("iree_hexagon_hmx_matmul_pairs_grid_f16");
    set.insert("iree_hexagon_hmx_matmul_grid_a16");
    set.insert("iree_hexagon_hmx_pack_strided_f16");
    return set;
  }();
  return names;
}

const llvm::StringSet<> &getHexKLSymbolNames() {
  static const llvm::StringSet<> names = [] {
    llvm::StringSet<> set;
    set.insert(mlir::hexkl::getMatmulMicroFnName());
    set.insert(kHexKLMatmulScratchBytesFnName);
    set.insert(kHexKLMatmulWithScratchFnName);
    set.insert(mlir::hexkl::getHmxConfigSizeFnName());
    set.insert(mlir::hexkl::getHmxSetupAccReadF16FnName());
    set.insert(mlir::hexkl::getHmxAccClearF16FnName());
    set.insert(mlir::hexkl::getHmxAccReadF16FnName());
    set.insert(mlir::hexkl::getHmxCopySubmatrixToF16FnName());
    set.insert(mlir::hexkl::getHmxRmToAhF16FnName());
    set.insert(mlir::hexkl::getHmxRmToWhF16FnName());
    set.insert(mlir::hexkl::getHmxMmF16FnName());
    set.insert(mlir::hexkl::getHmxAhToRmF16FnName());
    set.insert(mlir::hexkl::getHmxCopyF16ToF32SubmatrixFnName());
    return set;
  }();
  return names;
}

namespace {

const llvm::StringMap<llvm::StringLiteral> &getNativeRuntimeHelperNameMap() {
  static const llvm::StringMap<llvm::StringLiteral> names = [] {
    llvm::StringMap<llvm::StringLiteral> map;
    map.insert({"memrefCopy", "hexagon_runtime_memref_copy"});
    // The in-dispatch threads: the runtime decides how the thread tasks of a
    // dispatch are scheduled (hexagon/dsp/rt/async_runtime.h).
    map.insert(
        {"mlirAsyncRuntimeCreateGroup", "hexagon_runtime_thread_group_create"});
    map.insert({"mlirAsyncRuntimeExecute", "hexagon_runtime_thread_execute"});
    map.insert({"mlirAsyncRuntimeAwaitAllInGroup",
                "hexagon_runtime_thread_await_all"});
    return map;
  }();
  return names;
}

} // namespace

const llvm::StringSet<> &getNativeRuntimeHelperAliasNames() {
  static const llvm::StringSet<> names = [] {
    llvm::StringSet<> set;
    for (const auto &entry : getNativeRuntimeHelperNameMap()) {
      set.insert(entry.getKey());
    }
    return set;
  }();
  return names;
}

const llvm::StringSet<> &getCanonicalNativeRuntimeHelperNames() {
  static const llvm::StringSet<> names = [] {
    llvm::StringSet<> set;
    for (const auto &entry : getNativeRuntimeHelperNameMap()) {
      set.insert(entry.getValue());
    }
    return set;
  }();
  return names;
}

llvm::StringRef getNativeRuntimeLinkedSymbolName(llvm::StringRef symbolName) {
  if (const auto it = getNativeRuntimeHelperNameMap().find(symbolName);
      it != getNativeRuntimeHelperNameMap().end()) {
    return it->second;
  }
  return symbolName;
}

void markNativeRuntimeLinkingVariant(Operation *op) {
  if (!op)
    return;
  if (auto variantOp = op->getParentOfType<
                       mlir::iree_compiler::IREE::HAL::ExecutableVariantOp>()) {
    variantOp->setAttr(kNativeRuntimeLinkVariantAttrName,
                       UnitAttr::get(op->getContext()));
  }
}

LogicalResult renameAndTagNativeRuntimeLinkedFunc(ModuleOp moduleOp,
                                                  LLVM::LLVMFuncOp funcOp) {
  if (!funcOp || !funcOp.isExternal())
    return success();

  auto symName = funcOp.getSymNameAttr();
  if (!symName || !isNativeRuntimeLinkCandidate(symName.getValue()))
    return success();

  llvm::StringRef linkedName =
      getNativeRuntimeLinkedSymbolName(symName.getValue());
  if (linkedName != symName.getValue()) {
    auto linkedNameAttr = StringAttr::get(moduleOp.getContext(), linkedName);
    if (failed(SymbolTable::replaceAllSymbolUses(funcOp, linkedNameAttr,
                                                 moduleOp.getOperation()))) {
      return funcOp.emitOpError()
             << "failed to rewrite symbol uses for native runtime-linked "
                "helper '"
             << symName.getValue() << "'";
    }
    funcOp.setSymName(linkedName);
  }

  funcOp->setAttr("hal.import.static", UnitAttr::get(moduleOp.getContext()));
  markNativeRuntimeLinkingVariant(moduleOp);
  return success();
}

LogicalResult validateHexagonExternalCalls(ModuleOp moduleOp) {
  WalkResult result = moduleOp.walk([&](LLVM::CallOp callOp) -> WalkResult {
    auto symbol = dyn_cast<SymbolRefAttr>(callOp.getCallableForCallee());
    if (!symbol) {
      return WalkResult::advance();
    }

    auto calleeOp =
        SymbolTable::lookupNearestSymbolFrom<LLVM::LLVMFuncOp>(callOp, symbol);
    if (!calleeOp) {
      callOp.emitOpError()
          << "references external symbol '" << symbol
          << "' without a declaration; the Hexagon plugins do not currently "
             "support generic dynamic external calls";
      return WalkResult::interrupt();
    }
    if (!calleeOp.isExternal()) {
      return WalkResult::advance();
    }
    if (calleeOp->hasAttr("hal.import.static")) {
      return WalkResult::advance();
    }

    callOp.emitOpError()
        << "calls unsupported external function '" << calleeOp.getSymName()
        << "'; the Hexagon plugins do not currently support generic dynamic "
           "or bitcode external calls; provide the function through static "
           "or native DSP runtime linking and mark it with "
           "'hal.import.static'";
    return WalkResult::interrupt();
  });
  return result.wasInterrupted() ? failure() : success();
}

} // namespace mlir::iree_compiler::hexagon::codegen
