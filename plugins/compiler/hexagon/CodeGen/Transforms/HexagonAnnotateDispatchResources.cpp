// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Measures the hardware resources of each dispatch on the final IR before LLVM
// conversion and records them on its hal.executable.export.

#include "hexagon/CodeGen/Conversion/HexagonRuntimeLinking.h"
#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "hexagon/CodeGen/IR/HexagonDialect.h"
#include "hexagon/CodeGen/IR/HexagonOps.h"
#include "hexagon/CodeGen/Passes.h"
#include "hexagon/Common/Common.h"
#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "hexagon/dsp/rt/vtcm_allocation.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <optional>

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONANNOTATEDISPATCHRESOURCESPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

using IREE::Hexagon::DispatchResourcesAttr;

/// The VTCM partition's allocation granularities
/// (hexagon/dsp/rt/vtcm_allocation.h).
constexpr int64_t kVTCMPoolMinimumBytes = HEXAGON_DSP_VTCM_MIN_ALLOCATION_BYTES;
constexpr int64_t kVTCMLargeAlignment = HEXAGON_DSP_VTCM_LARGE_ALIGNMENT;

/// Bytes of a statically shaped memref, or std::nullopt if it is dynamic.
std::optional<int64_t> getStaticSizeInBytes(MemRefType type,
                                            const DataLayout &dataLayout) {
  if (!type.hasStaticShape())
    return std::nullopt;
  return type.getNumElements() *
         static_cast<int64_t>(
             dataLayout.getTypeSize(type.getElementType()).getFixedValue());
}

/// VTCM bytes the dispatch's VTCM partition takes for an allocation of `bytes`
/// aligned to `alignment` (hexagon_rt_vtcm_partition_alloc): the size rounded
/// up to the granularity of its end of the partition, plus the padding that
/// the alignment may need on top of that granularity.
int64_t getPartitionAllocBytes(int64_t bytes, uint64_t alignment) {
  int64_t effectiveAlignment =
      std::max<int64_t>(llvm::PowerOf2Ceil(alignment), kVTCMPoolMinimumBytes);
  int64_t granularity = effectiveAlignment >= kVTCMLargeAlignment
                            ? kVTCMLargeAlignment
                            : kVTCMPoolMinimumBytes;
  return static_cast<int64_t>(llvm::alignTo(bytes, granularity)) +
         effectiveAlignment - granularity;
}

/// Alignment the LLVM conversion requests for a `memref.alloc` of `type`
/// without an explicit alignment: as in MemRefToLLVM, the element size for
/// non-scalar elements.
uint64_t getDefaultAllocAlignment(MemRefType type,
                                  const DataLayout &dataLayout) {
  if (type.getElementType().isSignlessIntOrIndexOrFloat())
    return 0;
  return dataLayout.getTypeSize(type.getElementType()).getFixedValue();
}

/// VTCM bytes `memref.alloc` takes. It lowers to an allocation from the
/// dispatch's VTCM partition.
std::optional<int64_t> getAllocVTCMBytes(memref::AllocOp op,
                                         const DataLayout &dataLayout) {
  MemRefType type = op.getType();
  std::optional<int64_t> bytes = getStaticSizeInBytes(type, dataLayout);
  if (!bytes)
    return std::nullopt;
  uint64_t alignment =
      op.getAlignment().value_or(getDefaultAllocAlignment(type, dataLayout));
  return getPartitionAllocBytes(*bytes, alignment);
}

/// VTCM bytes `hexagonmem.alloc` takes. In VTCM it lowers to an allocation
/// from the dispatch's VTCM partition. Outside VTCM, HexagonMemToLLVM rewrites
/// it to a `memref.alloc` without its alignment.
std::optional<int64_t> getAllocVTCMBytes(hexagonmem::AllocOp op,
                                         const DataLayout &dataLayout) {
  auto type = cast<MemRefType>(op.getBuffer().getType());
  std::optional<int64_t> bytes = getStaticSizeInBytes(type, dataLayout);
  if (!bytes)
    return std::nullopt;
  uint64_t alignment =
      type.getMemorySpaceAsInt() == ::mlir::hexagon::VTCM_ADDRESS_SPACE
          ? op.getAlignment()
          : getDefaultAllocAlignment(type, dataLayout);
  return getPartitionAllocBytes(*bytes, alignment);
}

/// Whether `op` allocates on the heap, which the runtime serves from VTCM.
/// Stack allocations use a different resource.
bool allocatesHeapMemory(Operation *op) {
  auto effects = dyn_cast<MemoryEffectOpInterface>(op);
  if (!effects)
    return false;
  SmallVector<MemoryEffects::EffectInstance> instances;
  effects.getEffects(instances);
  return llvm::any_of(instances, [](const MemoryEffects::EffectInstance &e) {
    // AutomaticAllocationScopeResource (the stack) is a subresource of
    // DefaultResource, so it has to be excluded explicitly.
    return isa<MemoryEffects::Allocate>(e.getEffect()) &&
           isa<SideEffects::DefaultResource>(e.getResource()) &&
           !isa<SideEffects::AutomaticAllocationScopeResource>(e.getResource());
  });
}

bool isHmxOp(Operation *op) {
  return isa<IREE::Hexagon::HmxMatmulOp, IREE::Hexagon::HmxPackOp,
             IREE::Hexagon::HmxUnpackOp, IREE::Hexagon::HmxAccZeroOp,
             IREE::Hexagon::HmxAccSetupReadOp, IREE::Hexagon::HmxMmaOp,
             IREE::Hexagon::HmxAccReadOp>(op);
}

bool hasVectorValue(Operation *op) {
  auto isVector = [](Type type) { return isa<VectorType>(type); };
  return llvm::any_of(op->getOperandTypes(), isVector) ||
         llvm::any_of(op->getResultTypes(), isVector);
}

/// Whether `block` is part of a control-flow cycle within its region.
bool isInCFGCycle(Block *block) {
  llvm::SmallPtrSet<Block *, 8> visited;
  SmallVector<Block *> worklist(block->getSuccessors());
  while (!worklist.empty()) {
    Block *current = worklist.pop_back_val();
    if (current == block)
      return true;
    if (visited.insert(current).second)
      llvm::append_range(worklist, current->getSuccessors());
  }
  return false;
}

/// Whether `op` may execute repeatedly within one call of `funcOp`: it is
/// nested in a loop op or in a control-flow cycle, the form loops take after
/// SCF-to-CF conversion.
bool isInLoop(Operation *op, FunctionOpInterface funcOp) {
  for (Block *block = op->getBlock(); block;) {
    if (isInCFGCycle(block))
      return true;
    Operation *parent = block->getParentOp();
    if (!parent || parent == funcOp)
      return false;
    if (isa<LoopLikeOpInterface>(parent))
      return true;
    block = parent->getBlock();
  }
  return false;
}

/// The resources one dispatch uses, accumulated over the entry point and the
/// functions it calls.
struct DispatchResources {
  bool hvx = false;
  bool hmx = false;
  /// Maximum number of tasks submitted to async worker threads.
  int64_t threads = 1;
  /// Set when the tasks in flight cannot be bounded; the dispatch then
  /// declares `DispatchResourcesAttr::kUnboundedThreads`.
  bool threadsUnbounded = false;
  int64_t vtcmBytes = 0;
  int64_t sharedVtcmBytes = 0;
  bool orderedWorkgroups = false;
  bool pipelinedWorkgroups = false;
  int64_t persistentVtcmBytes = 0;
  int64_t persistentSlotBytes = 0;
  int64_t inputSlotBytes = 0;
  int64_t ringReleaseHmxCount = 0;
  int64_t ringLeadingProducers = -1;
  /// Whether every pipelined entry's prepare reads only constants; unset
  /// without one.
  std::optional<bool> constantPrepare;
  /// Set when the VTCM use cannot be bounded; the dispatch then declares
  /// `DispatchResourcesAttr::kUnboundedVTCMBytes`.
  bool vtcmUnbounded = false;
  /// [binding, bytes] of each copy of a binding as it is into the shared VTCM
  /// (codegen's `hexagon.staged_binding` on the copy's runtime call), and the
  /// dispatch's first workgroups that only copy, as codegen counted them.
  llvm::SmallSetVector<std::pair<int64_t, int64_t>, 1> stagedBindings;
  int64_t stagingWorkgroups = 0;
  /// Functions lowered to LLVM whose calls take VTCM.
  llvm::SmallPtrSet<Operation *, 4> vtcmCallees;
};

/// Accumulates the resources `funcOp` and its callees defined in the module
/// use into `resources`. Each allocation is counted once, so the sum bounds the
/// peak only if no allocation sits in a loop. HoistStaticallyBoundAllocations
/// moves them out before this pass, so one that remains in a loop is an error.
LogicalResult collectResources(FunctionOpInterface funcOp, SymbolTable &symbols,
                               const DataLayout &dataLayout,
                               llvm::SmallPtrSetImpl<Operation *> &visited,
                               DispatchResources &resources) {
  if (!visited.insert(funcOp).second || funcOp.isExternal())
    return success();
  // A pipelined entry's slots and its prepare, as its codegen recorded them.
  if (auto slot = funcOp->getAttrOfType<IntegerAttr>(
          "hexagon.persistent_slot_bytes")) {
    resources.persistentSlotBytes =
        std::max(resources.persistentSlotBytes, slot.getInt());
    resources.constantPrepare = resources.constantPrepare.value_or(true) &&
                                funcOp->hasAttr("hexagon.constant_prepare");
  }
  if (auto input = funcOp->getAttrOfType<IntegerAttr>(
          "hexagon.input_slot_bytes")) {
    resources.inputSlotBytes =
        std::max(resources.inputSlotBytes, input.getInt());
  }
  if (auto rel = funcOp->getAttrOfType<IntegerAttr>(
          "hexagon.ring_release_hmx_count")) {
    resources.ringReleaseHmxCount = rel.getInt();
  }
  if (auto lead = funcOp->getAttrOfType<IntegerAttr>(
          "hexagon.ring_leading_producers")) {
    resources.ringLeadingProducers = lead.getInt();
  }
  WalkResult walkResult = funcOp.walk([&](Operation *op) {
    if (isHmxOp(op)) {
      resources.hmx = true;
      resources.hvx = true; // HMX function uses HVX
    }
    if (hasVectorValue(op))
      resources.hvx = true;
    // After async-to-async-runtime, a thread launch is a set of async.runtime
    // ops plus a call of the outlined coroutine. HexagonFormAsyncThreads puts
    // the tasks of one thread loop in a group of constant size and awaits it
    // before the next loop, so the largest group bounds the tasks in flight.
    if (auto groupOp = dyn_cast<async::RuntimeCreateGroupOp>(op)) {
      APInt size;
      if (matchPattern(groupOp.getSize(), m_ConstantInt(&size)))
        resources.threads = std::max(resources.threads, size.getSExtValue());
      else
        resources.threadsUnbounded = true;
    } else if (isa<async::ExecuteOp>(op)) {
      // A task that is not in a group of known size.
      resources.threadsUnbounded = true;
    }

    if (auto callOp = dyn_cast<func::CallOp>(op)) {
      auto callee = symbols.lookup<FunctionOpInterface>(callOp.getCallee());
      if (callee && failed(collectResources(callee, symbols, dataLayout,
                                            visited, resources)))
        return WalkResult::interrupt();
      return WalkResult::advance();
    }
    // Follow lowered functions as well as func calls. Their runtime imports
    // have target ABI resource contracts; an unknown call stays conservative.
    if (auto callOp = dyn_cast<LLVM::CallOp>(op)) {
      std::optional<StringRef> name = callOp.getCallee();
      if (auto staged = callOp->getAttrOfType<DenseI64ArrayAttr>(
              "hexagon.staged_binding");
          staged && (staged.size() == 2 || staged.size() == 3)) {
        resources.stagedBindings.insert({staged[0], staged[1]});
        if (staged.size() == 3)
          resources.stagingWorkgroups = staged[2];
      }
      if (name == kWorkgroupWaitFnName || name == kWorkgroupPublishFnName) {
        resources.orderedWorkgroups = true;
        return WalkResult::advance();
      }
      if (name == kWorkgroupStageFnName || name == kWorkgroupDmaSaveFnName ||
          name == kWorkgroupDmaAwaitFnName) {
        resources.pipelinedWorkgroups = true;
        return WalkResult::advance();
      }
      if (name == kVtcmSharedFnName || name == kVtcmPersistentFnName) {
        APInt offset, bytes;
        if (callOp.getNumOperands() != 3 ||
            !matchPattern(callOp.getOperand(1), m_ConstantInt(&offset)) ||
            !matchPattern(callOp.getOperand(2), m_ConstantInt(&bytes)) ||
            offset.isNegative() || bytes.isNegative() ||
            offset.getLimitedValue() > UINT32_MAX - 2047 ||
            bytes.getLimitedValue() >
                UINT32_MAX - 2047 - offset.getLimitedValue() ||
            offset.getZExtValue() % 128) {
          op->emitError(
              "shared VTCM needs constant, nonnegative bounds fitting "
              "the DSP address space and a 128-byte aligned offset");
          return WalkResult::interrupt();
        }
        int64_t &fixedBytes = name == kVtcmSharedFnName
                                  ? resources.sharedVtcmBytes
                                  : resources.persistentVtcmBytes;
        fixedBytes = std::max<int64_t>(fixedBytes, offset.getZExtValue() +
                                                       bytes.getZExtValue());
        return WalkResult::advance();
      }
      if (name == kVtcmInputFnName) {
        APInt scratchEnd, bytes;
        if (callOp.getNumOperands() != 3 ||
            !matchPattern(callOp.getOperand(1), m_ConstantInt(&scratchEnd)) ||
            !matchPattern(callOp.getOperand(2), m_ConstantInt(&bytes)) ||
            scratchEnd.isNegative() || bytes.isNegative() ||
            scratchEnd.getLimitedValue() > UINT32_MAX - 2047 ||
            bytes.getLimitedValue() >
                (UINT32_MAX - 2047 - scratchEnd.getLimitedValue()) / 2 ||
            scratchEnd.getZExtValue() % 128) {
          op->emitError(
              "input VTCM needs constant, nonnegative bounds fitting "
              "the DSP address space and a 128-byte aligned offset");
          return WalkResult::interrupt();
        }
        int64_t aligned = llvm::alignTo<2048>(bytes.getZExtValue());
        resources.inputSlotBytes = std::max<int64_t>(resources.inputSlotBytes,
                                                     aligned);
        resources.persistentVtcmBytes = std::max<int64_t>(
            resources.persistentVtcmBytes,
            scratchEnd.getZExtValue() + 2 * aligned);
        return WalkResult::advance();
      }
      if (name == kVtcmAllocFnName) {
        APInt bytes, alignment;
        if (callOp.getNumOperands() != 3 ||
            !matchPattern(callOp.getOperand(1), m_ConstantInt(&bytes)) ||
            !matchPattern(callOp.getOperand(2), m_ConstantInt(&alignment)) ||
            isInLoop(op, funcOp)) {
          op->emitWarning("cannot bound the VTCM this allocation takes; the "
                          "dispatch declares all of VTCM");
          resources.vtcmUnbounded = true;
        } else {
          resources.vtcmBytes += getPartitionAllocBytes(
              bytes.getSExtValue(), alignment.getZExtValue());
        }
        return WalkResult::advance();
      }
      auto callee = name ? symbols.lookup<LLVM::LLVMFuncOp>(*name) : nullptr;
      if (callee && !callee.isExternal()) {
        // Each call takes the callee's VTCM anew, which counts once: for one
        // call outside loops. A recursive callee is not seen to repeat; the
        // runtime aborts if it takes more than declared.
        bool repeated = visited.contains(callee);
        int64_t vtcmBefore = resources.vtcmBytes;
        bool unboundedBefore = resources.vtcmUnbounded;
        if (failed(collectResources(callee, symbols, dataLayout, visited,
                                    resources)))
          return WalkResult::interrupt();
        if (resources.vtcmBytes != vtcmBefore ||
            resources.vtcmUnbounded != unboundedBefore)
          resources.vtcmCallees.insert(callee);
        if ((repeated || isInLoop(op, funcOp)) &&
            resources.vtcmCallees.contains(callee)) {
          op->emitWarning("cannot bound the VTCM this call takes; the "
                          "dispatch declares all of VTCM");
          resources.vtcmUnbounded = true;
        }
      } else if (auto execution =
                     name ? getRuntimeExecution(*name) : std::nullopt) {
        resources.hvx |= *execution != RuntimeExecution::Scalar;
        resources.hmx |= *execution == RuntimeExecution::HMX;
      } else if (op->hasAttr("hal.executable.objects")) {
        // A ukernel linked into the dispatch computes on the calling thread's
        // HVX context; it allocates no VTCM and starts no threads.
        resources.hvx = true;
      } else {
        resources.hmx = resources.hvx = true;
        resources.threadsUnbounded = resources.vtcmUnbounded = true;
      }
      return WalkResult::advance();
    }

    if (!allocatesHeapMemory(op))
      return WalkResult::advance();
    if (isInLoop(op, funcOp)) {
      op->emitError("VTCM allocation inside a loop; it should have been "
                    "hoisted out of the loop");
      return WalkResult::interrupt();
    }
    std::optional<int64_t> bytes =
        llvm::TypeSwitch<Operation *, std::optional<int64_t>>(op)
            .Case<memref::AllocOp, hexagonmem::AllocOp>([&](auto allocOp) {
              return getAllocVTCMBytes(allocOp, dataLayout);
            })
            .Default([](Operation *) { return std::nullopt; });
    if (!bytes) {
      op->emitWarning("cannot bound the VTCM this allocation takes; the "
                      "dispatch declares all of VTCM");
      resources.vtcmUnbounded = true;
      return WalkResult::advance();
    }
    resources.vtcmBytes += *bytes;
    return WalkResult::advance();
  });
  return failure(walkResult.wasInterrupted());
}

struct HexagonAnnotateDispatchResourcesPass
    : impl::HexagonAnnotateDispatchResourcesPassBase<
          HexagonAnnotateDispatchResourcesPass> {
  void runOnOperation() override {
    IREE::HAL::ExecutableVariantOp variantOp = getOperation();
    ModuleOp innerModule = variantOp.getInnerModule();
    if (!innerModule)
      return;

    SymbolTable innerSymbols(innerModule);
    DataLayout dataLayout(innerModule);
    for (auto exportOp : variantOp.getExportOps()) {
      auto funcOp =
          innerSymbols.lookup<FunctionOpInterface>(exportOp.getSymName());
      if (!funcOp)
        continue;

      DispatchResources resources;
      llvm::SmallPtrSet<Operation *, 4> visited;
      if (failed(collectResources(funcOp, innerSymbols, dataLayout, visited,
                                  resources)))
        return signalPassFailure();

      int64_t threads = resources.threadsUnbounded
                            ? DispatchResourcesAttr::kUnboundedThreads
                            : resources.threads;
      int64_t vtcmBytes =
          resources.vtcmUnbounded
              ? DispatchResourcesAttr::kUnboundedVTCMBytes
              : resources.vtcmBytes +
                    llvm::alignTo(resources.persistentVtcmBytes, 2048);
      if ((resources.orderedWorkgroups || resources.pipelinedWorkgroups) &&
          threads != 1) {
        funcOp.emitError("workgroup waits cannot run on nested async threads");
        return signalPassFailure();
      }
      if (resources.pipelinedWorkgroups && resources.hmx) {
        funcOp.emitError(
            "pipelined workgroups cannot execute HMX on the worker");
        return signalPassFailure();
      }
      // One binding staged into all of the shared VTCM.
      int64_t stagedBinding = -1, stagingWorkgroups = 0;
      if (resources.stagedBindings.size() == 1 &&
          resources.stagedBindings[0].second == resources.sharedVtcmBytes) {
        stagedBinding = resources.stagedBindings[0].first;
        stagingWorkgroups = resources.stagingWorkgroups;
      }
      exportOp->setAttr(
          DispatchResourcesAttr::getAttrName(),
          DispatchResourcesAttr::get(
              &getContext(), resources.hvx, resources.hmx, threads, vtcmBytes,
              resources.sharedVtcmBytes, resources.orderedWorkgroups,
              resources.persistentVtcmBytes, resources.pipelinedWorkgroups,
              resources.persistentSlotBytes,
              resources.pipelinedWorkgroups &&
                  resources.constantPrepare.value_or(false),
              stagedBinding, stagingWorkgroups, resources.inputSlotBytes,
              resources.ringReleaseHmxCount, resources.ringLeadingProducers,
              /*ringVtcmOffset=*/0, /*ringVtcmBytes=*/0));
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::hexagon::codegen
