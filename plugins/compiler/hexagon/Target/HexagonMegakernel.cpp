// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Hexagon's side of IREE's MergeExecutionRegionsPass (TargetBackend::
// emitMergedDispatch, --iree-hal-megakernel-workers): a merged dispatch is one
// ordered dispatch whose workgroups are its calls' workgroups end to end, which
// the DSP's worker team claims in order. A workgroup finds its call by a binary
// search, waits until every workgroup before its call's level has published
// (Stream's order, hexagon_runtime_workgroup_wait), and calls the dispatch
// function as the runtime would: the call's dispatch state, its own workgroup
// ID, and the processor, VTCM partition and profiler context the runtime gave
// the merged workgroup. The dispatch functions stay calls, so the merged build
// runs the same machine code.
//
// A call can't wait for workgroups of its own (ordered), nor keep VTCM across
// workgroups (pipelined, persistent or shared VTCM), nor run off the team
// (direct HMX, threads): those dispatches cut the group.

#include "hexagon/Target/HexagonMegakernel.h"

#include "hexagon/CodeGen/Conversion/HexagonDispatchABI.h"
#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir::iree_compiler::hexagon::target {
namespace {

using hexagon::codegen::HexagonDispatchABI;
using IREE::Hexagon::DispatchResourcesAttr;
using Call = IREE::HAL::MegakernelCall;

constexpr StringLiteral kWait = "hexagon_runtime_workgroup_wait";

DispatchResourcesAttr resourcesOf(IREE::HAL::ExecutableExportOp exportOp) {
  return exportOp->getAttrOfType<DispatchResourcesAttr>(
      DispatchResourcesAttr::getAttrName());
}

} // namespace

std::string refuseMergedCall(IREE::HAL::ExecutableExportOp exportOp) {
  DispatchResourcesAttr r = resourcesOf(exportOp);
  if (!r) {
    return "a dispatch of unmeasured resources";
  }
  if (r.getHmx()) {
    return "direct HMX";
  }
  if (r.getThreads() != 1) {
    return "threads";
  }
  if (r.getOrderedWorkgroups()) {
    return "ordered workgroups";
  }
  if (r.getPipelinedWorkgroups()) {
    return "pipelined workgroups";
  }
  if (r.getPersistentVtcmBytes() || r.getSharedVtcmBytes()) {
    return "persistent or shared VTCM";
  }
  if (r.getVtcmBytes() == DispatchResourcesAttr::kUnboundedVTCMBytes) {
    return "unbounded VTCM";
  }
  return "";
}

LogicalResult emitMergedDispatch(IREE::HAL::ExecutableExportOp mergedOp,
                                 OpBuilder &moduleBuilder,
                                 ArrayRef<Call> calls) {
  MLIRContext *ctx = moduleBuilder.getContext();
  Location loc = mergedOp.getLoc();
  StringRef name = mergedOp.getSymName();
  auto ptr = LLVM::LLVMPointerType::get(ctx);
  Type i8 = moduleBuilder.getI8Type(), i16 = moduleBuilder.getI16Type(),
       i32 = moduleBuilder.getI32Type(), i64 = moduleBuilder.getI64Type();
  auto module =
      cast<ModuleOp>(moduleBuilder.getInsertionBlock()->getParentOp());
  auto wait = module.lookupSymbol<LLVM::LLVMFuncOp>(kWait);
  if (!wait) {
    OpBuilder at = OpBuilder::atBlockBegin(module.getBody());
    wait = LLVM::LLVMFuncOp::create(
        at, loc, kWait,
        LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx), {i32}));
    wait->setAttr("hal.import.static", at.getUnitAttr());
  }
  auto fn = LLVM::LLVMFuncOp::create(
      moduleBuilder, loc, name,
      LLVM::LLVMFunctionType::get(i32, HexagonDispatchABI::getInputTypes(ctx)));
  Block *entry = fn.addEntryBlock(moduleBuilder);
  Value env = entry->getArgument(0), ds = entry->getArgument(1),
        ws = entry->getArgument(2);
  OpBuilder b = OpBuilder::atBlockEnd(entry);
  auto c = [&](int64_t v, Type t) -> Value {
    return LLVM::ConstantOp::create(b, loc, t, b.getIntegerAttr(t, v));
  };
  auto dsType = HexagonDispatchABI::getDispatchStateType(ctx);
  auto wsType = HexagonDispatchABI::getWorkgroupStateType(ctx);
  auto field = [&](Type type, Value base, int32_t i) -> Value {
    return LLVM::GEPOp::create(b, loc, ptr, type, base,
                               ArrayRef<LLVM::GEPArg>{0, i});
  };
  auto at = [&](Type element, Value base, Value i) -> Value {
    return LLVM::GEPOp::create(b, loc, ptr, element, base, ValueRange{i});
  };
  auto load = [&](Type t, Value p) -> Value {
    return LLVM::LoadOp::create(b, loc, t, p);
  };
  auto store = [&](Value v, Value p) { LLVM::StoreOp::create(b, loc, v, p); };
  auto cmp = [&](LLVM::ICmpPredicate p, Value x, Value y) -> Value {
    return LLVM::ICmpOp::create(b, loc, p, x, y);
  };

  // What the runtime gave the merged dispatch and its workgroup.
  Value consts = load(ptr, field(dsType, ds, 7));
  Value ptrs = load(ptr, field(dsType, ds, 8));
  Value profiler = load(ptr, field(dsType, ds, 10));
  Value ticket =
      LLVM::ZExtOp::create(b, loc, i64, load(i32, field(wsType, ws, 0)));
  Value processor = load(i32, field(wsType, ws, 3));
  Value partition = load(ptr, field(wsType, ws, 4));
  // A value of the merged dispatch, as i64.
  auto value = [&](const IREE::HAL::MegakernelValue &v) -> Value {
    if (v.constant) {
      return c(*v.constant, i64);
    }
    Value p = at(i32, consts, c(v.pushed, i32));
    return LLVM::ZExtOp::create(b, loc, i64, load(i32, p));
  };
  // One call's state at a time: it lives while the call runs.
  size_t constants = 1, bindings = 1;
  for (const Call &call : calls) {
    constants = std::max(constants, call.constants.size());
    bindings = std::max(bindings, call.bindings.size());
  }
  auto stack = [&](Type element, int64_t n) -> Value {
    return LLVM::AllocaOp::create(b, loc, ptr, element, c(n, i32),
                                  /*alignment=*/16);
  };
  Value state = stack(dsType, 1), group = stack(wsType, 1);
  Value constantsArray = stack(i32, constants);
  Value pointersArray = stack(ptr, bindings);
  Value lengthsArray = stack(i32, bindings);

  // Each call's workgroups, and where its level starts.
  struct Step {
    Value start, end, x, y, z;
  };
  SmallVector<Step> steps;
  SmallVector<Value> levelStart;
  Value start = c(0, i64);
  for (const Call &call : calls) {
    SmallVector<Value> workload = llvm::map_to_vector(call.workload, value);
    FailureOr<SmallVector<Value>> xyz =
        IREE::HAL::megakernelWorkgroupCounts(b, loc, call.exportOp, workload);
    if (failed(xyz)) {
      return IREE::HAL::ExecutableExportOp(call.exportOp)
          .emitError("a workgroup count the merge can't lower");
    }
    Value x = (*xyz)[0], y = (*xyz)[1], z = (*xyz)[2];
    if (int64_t(levelStart.size()) <= call.level) {
      levelStart.resize(call.level + 1, start);
    }
    Value end = LLVM::AddOp::create(
        b, loc, start,
        LLVM::MulOp::create(b, loc, LLVM::MulOp::create(b, loc, x, y), z));
    steps.push_back({start, end, x, y, z});
    start = end;
  }

  // The ticket's call: a binary search over their ends.
  SmallVector<Block *> stepBlocks;
  for (size_t k = 0; k < steps.size(); ++k) {
    stepBlocks.push_back(new Block());
    fn.getBody().push_back(stepBlocks.back());
  }
  std::function<void(size_t, size_t)> search = [&](size_t lo, size_t hi) {
    if (lo == hi) {
      LLVM::BrOp::create(b, loc, stepBlocks[lo]);
      return;
    }
    size_t mid = (lo + hi) / 2;
    Block *left = new Block(), *right = new Block();
    fn.getBody().push_back(left);
    fn.getBody().push_back(right);
    LLVM::CondBrOp::create(
        b, loc, cmp(LLVM::ICmpPredicate::ult, ticket, steps[mid].end), left,
        right);
    b.setInsertionPointToEnd(left);
    search(lo, mid);
    b.setInsertionPointToEnd(right);
    search(mid + 1, hi);
  };
  search(0, steps.size() - 1);

  for (auto [k, call] : llvm::enumerate(calls)) {
    const Step &s = steps[k];
    b.setInsertionPointToEnd(stepBlocks[k]);
    // Stream's order: every workgroup before this level has published.
    if (call.level > 0) {
      Value first = levelStart[call.level];
      Block *waiting = new Block(), *ready = new Block();
      fn.getBody().push_back(waiting);
      fn.getBody().push_back(ready);
      LLVM::CondBrOp::create(b, loc,
                             cmp(LLVM::ICmpPredicate::ne, first, c(0, i64)),
                             waiting, ready);
      b.setInsertionPointToEnd(waiting);
      Value last = LLVM::SubOp::create(b, loc, first, c(1, i64));
      LLVM::CallOp::create(
          b, loc, wait, ValueRange{LLVM::TruncOp::create(b, loc, i32, last)});
      LLVM::BrOp::create(b, loc, ready);
      b.setInsertionPointToEnd(ready);
    }
    // The call's workgroup, x fastest.
    Value tile = LLVM::SubOp::create(b, loc, ticket, s.start);
    Value rest = LLVM::UDivOp::create(b, loc, tile, s.x);
    Value x = LLVM::URemOp::create(b, loc, tile, s.x);
    Value y = LLVM::URemOp::create(b, loc, rest, s.y);
    Value z = LLVM::UDivOp::create(b, loc, rest, s.y);

    std::array<int64_t, 3> size = {1, 1, 1};
    if (auto attr =
            IREE::HAL::ExecutableExportOp(call.exportOp).getWorkgroupSize()) {
      for (auto [i, v] : llvm::enumerate(attr->getAsRange<IntegerAttr>())) {
        size[i] = v.getInt();
      }
    }
    auto trunc = [&](Value v, Type t) -> Value {
      return LLVM::TruncOp::create(b, loc, t, v);
    };
    store(c(size[0], i32), field(dsType, state, 0));
    store(c(size[1], i32), field(dsType, state, 1));
    store(c(size[2], i16), field(dsType, state, 2));
    store(trunc(s.x, i32), field(dsType, state, 3));
    store(trunc(s.y, i32), field(dsType, state, 4));
    store(trunc(s.z, i16), field(dsType, state, 5));
    store(c(call.bindings.size(), i8), field(dsType, state, 6));
    store(constantsArray, field(dsType, state, 7));
    store(pointersArray, field(dsType, state, 8));
    store(lengthsArray, field(dsType, state, 9));
    store(profiler, field(dsType, state, 10));
    for (auto [i, v] : llvm::enumerate(call.constants)) {
      store(trunc(value(v), i32), at(i32, constantsArray, c(i, i32)));
    }
    for (auto [i, bd] : llvm::enumerate(call.bindings)) {
      Value base = load(ptr, at(ptr, ptrs, c(bd.resource, i32)));
      store(at(i8, base, trunc(value(bd.offset), i32)),
            at(ptr, pointersArray, c(i, i32)));
      store(trunc(value(bd.length), i32), at(i32, lengthsArray, c(i, i32)));
    }
    store(trunc(x, i32), field(wsType, group, 0));
    store(trunc(y, i32), field(wsType, group, 1));
    store(trunc(z, i16), field(wsType, group, 2));
    store(processor, field(wsType, group, 3));
    store(partition, field(wsType, group, 4));
    // Called from here alone, as compiled on its own; private, since the
    // dispatch itself may still define the name where it isn't merged.
    LLVM::LLVMFuncOp func = call.func;
    func.setNoInline(true);
    func.setLinkage(LLVM::Linkage::Internal);
    SymbolTable::setSymbolVisibility(func, SymbolTable::Visibility::Private);
    Value result =
        LLVM::CallOp::create(b, loc, call.func, ValueRange{env, state, group})
            .getResult();
    LLVM::ReturnOp::create(b, loc, result);
  }

  // Its resources: the calls' units, the largest VTCM slice, ordered.
  bool hvx = false;
  int64_t vtcm = 0;
  for (const Call &call : calls) {
    DispatchResourcesAttr r = resourcesOf(call.exportOp);
    hvx |= r.getHvx();
    vtcm = std::max(vtcm, r.getVtcmBytes());
  }
  mergedOp->setAttr(DispatchResourcesAttr::getAttrName(),
                    DispatchResourcesAttr::get(
                        ctx, hvx, /*hmx=*/false, /*threads=*/1, vtcm,
                        /*shared_vtcm_bytes=*/0, /*ordered_workgroups=*/true,
                        /*persistent_vtcm_bytes=*/0,
                        /*pipelined_workgroups=*/false));
  return success();
}

} // namespace mlir::iree_compiler::hexagon::target
