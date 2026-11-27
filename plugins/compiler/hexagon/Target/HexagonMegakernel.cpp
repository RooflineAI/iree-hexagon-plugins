// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Hexagon's side of IREE's MergeExecutionRegionsPass (TargetBackend::
// emitMergedDispatch, --iree-hal-megakernel-workers): a merged dispatch is one
// dispatch whose workgroups are its calls' workgroups end to end, which the
// DSP's worker team claims in order. A workgroup finds its call by a binary
// search, waits until every workgroup before its call's level has returned
// (Stream's order: the runtime counts the merged dispatch's returned
// workgroups, hexagon_runtime_returned_wait), calls the dispatch function as
// the runtime would, then counts itself (hexagon_runtime_returned_add). The
// call gets its dispatch state, its own workgroup ID, and the processor, VTCM
// partition and profiler context the runtime gave the merged workgroup. The
// dispatch functions stay calls, so the merged build runs the same machine
// code. What a call keeps across its workgroups, it keeps in the merged one:
// - its waits for its own earlier workgroups (ordered) count from its first
//   workgroup (hexagon_runtime_workgroup_rebase); a workgroup that publishes
//   early still holds the next level back until it returns;
// - its shared VTCM is a range of the merged dispatch's, through a view of
//   the partition (hexagon_runtime_vtcm_view): the calls of one level take
//   disjoint ranges, and a later level, which starts once they returned,
//   takes them again;
// - its pipelined workgroups (prepare, then execute, with the next one's
//   prepare in between) stay pipelined: with any such call the merged
//   dispatch is pipelined, and each worker's slice starts with an area of
//   persistent slots (mergedPersistent). Its prepare names a workgroup's
//   level (hexagon_runtime_workgroup_level), so that a worker whose
//   workgroup waits for its level, with nothing prepared, claims no other
//   workgroup of that level until the wait is over, and leaves a short
//   call's other workgroups to the workers that can run them alongside. A
//   call's slot 0 takes the area's
//   first bytes; in slot 1 its pool ends where the area ends, through its
//   view (hexagon_runtime_vtcm_view), so that one call's slot 0 and another's
//   slot 1 never meet. A workgroup prepares ahead once its level may start,
//   or at once if its prepare reads only constants (constant_prepare): the
//   next call's weights load while the calls ahead of it run
//   (hexagon_runtime_workgroup_prepare_now); else it prepares in its
//   execute, past its level's wait (_prepare_late). It counts as returned
//   once its output DMA landed. A call in place returns its first
//   workgroups, which only stage its value onto itself (staging_workgroups),
//   at once and unrun, so that its workers go on to the workgroups whose
//   weights load while the calls ahead run; every wait for that level
//   counts them too.
// A profiled dispatch times each call: a workgroup's execute, from past its
// level's wait until its call returns, adds to its worker's call
// (hexagon_runtime_call_end), which the runtime records as a merged call of
// the dispatch. Unprofiled, a workgroup only tests the profiler context.
// A transient value only the merged dispatch writes and reads (the binding's
// `resident`) lives in shared VTCM past the calls' shared ranges, in what
// the workers leave free (mergedResidentBytes): its bindings point there.
//
// A call can't keep VTCM a worker owns across workgroups outside such slots
// (persistent VTCM), nor run off the team (direct HMX, threads): those
// dispatches cut the group. So does a call that would leave the group fewer
// workers than any of its calls has alone (refuseMergedLevels).

#include "hexagon/Target/HexagonMegakernel.h"

#include "hexagon/CodeGen/Conversion/HexagonDispatchABI.h"
#include "hexagon/CodeGen/Conversion/HexagonRuntimeLinking.h"
#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::iree_compiler::hexagon::target {
namespace {

using hexagon::codegen::HexagonDispatchABI;
using IREE::Hexagon::DispatchResourcesAttr;
using Call = IREE::HAL::MegakernelCall;

// rt/worker_team.h.
constexpr int64_t kWorkers = 6;
// rt/vtcm_partition.h's HEXAGON_RT_VTCM_VIEW_BYTES.
constexpr int64_t kViewBytes = 64;
// shortcut: the OnePlus 13's v79 VTCM pool, as iree-v2's
// --roof-hexagon-vtcm-bytes; read it from the target once the target carries it.
constexpr int64_t kVtcmPoolBytes = 8 << 20;

DispatchResourcesAttr resourcesOf(IREE::HAL::ExecutableExportOp exportOp) {
  return exportOp->getAttrOfType<DispatchResourcesAttr>(
      DispatchResourcesAttr::getAttrName());
}

// How many workers the pool holds slices of |own| bytes for beside |shared|.
int64_t workersFor(int64_t own, int64_t shared) {
  int64_t left = std::max<int64_t>(kVtcmPoolBytes - shared, 0);
  return own ? std::min(kWorkers, left / own) : kWorkers;
}

// A worker's slice: its persistent slots first, the bytes it allocates
// after them (HexagonAnnotateDispatchResources).
int64_t persistentOf(DispatchResourcesAttr r) {
  return llvm::alignTo(r.getPersistentVtcmBytes(), 2048);
}
int64_t scratchOf(DispatchResourcesAttr r) {
  return llvm::alignTo(r.getVtcmBytes(), 2048) - persistentOf(r);
}

// What each of a call's two slots takes of its pool, the first bytes or the
// last (pipeline_workgroups' persistent_slot_bytes): all of it if unknown.
int64_t slotOf(DispatchResourcesAttr r) {
  int64_t bytes = r.getPersistentSlotBytes();
  return bytes ? int64_t(llvm::alignTo(bytes, 2048)) : persistentOf(r);
}

// The merged area of persistent slots: the largest pool, and room for any
// two calls' slots, one call's slot 0 from the start and another's slot 1 up
// to the end. Calls of one dispatch share its layout, which keeps its slots
// apart in its own pool.
template <typename Exports>
int64_t mergedPersistent(const Exports &exports) {
  int64_t pool = 0, first = 0, second = 0;
  llvm::SmallPtrSet<Operation *, 8> seen;
  for (IREE::HAL::ExecutableExportOp exportOp : exports) {
    DispatchResourcesAttr r = resourcesOf(exportOp);
    if (!r.getPipelinedWorkgroups() || !seen.insert(exportOp.getOperation()).second) {
      continue;
    }
    pool = std::max(pool, persistentOf(r));
    int64_t slot = slotOf(r);
    second = std::max(second, std::min(first, slot));
    first = std::max(first, slot);
  }
  return std::max(pool, first + second);
}

// The merged slice: the slots' area, then the most any call allocates.
template <typename Exports>
int64_t mergedSlice(const Exports &exports) {
  int64_t scratch = 0;
  for (IREE::HAL::ExecutableExportOp exportOp : exports) {
    scratch = std::max(scratch, scratchOf(resourcesOf(exportOp)));
  }
  return mergedPersistent(exports) + scratch;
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
  if (r.getPersistentVtcmBytes() && !r.getPipelinedWorkgroups()) {
    return "persistent VTCM";
  }
  if (r.getVtcmBytes() == DispatchResourcesAttr::kUnboundedVTCMBytes) {
    return "unbounded VTCM";
  }
  return "";
}

namespace {
// What a merged dispatch of |levels| takes: its slice, its shared bytes (its
// widest level's, without the calls |inPlace| flags), the widest of the
// levels |live| flags (all if empty), and the most workers a call has alone.
struct Fit {
  int64_t slice = 0, shared = 0, liveShared = 0, alone = 0;
};
Fit fitOf(ArrayRef<SmallVector<IREE::HAL::ExecutableExportOp>> levels,
          ArrayRef<SmallVector<bool>> inPlace = {},
          ArrayRef<bool> live = {}) {
  Fit f;
  SmallVector<IREE::HAL::ExecutableExportOp> all;
  for (auto [l, level] : llvm::enumerate(levels)) {
    int64_t width = 0;
    for (auto [i, exportOp] : llvm::enumerate(level)) {
      DispatchResourcesAttr r = resourcesOf(exportOp);
      int64_t o = llvm::alignTo(r.getVtcmBytes(), 2048);
      int64_t s = llvm::alignTo(r.getSharedVtcmBytes(), 2048);
      if (l >= inPlace.size() || !inPlace[l][i]) {
        width += s;
      }
      f.alone = std::max(f.alone, workersFor(o, s));
      all.push_back(exportOp);
    }
    f.shared = std::max(f.shared, width);
    if (l >= live.size() || live[l]) {
      f.liveShared = std::max(f.liveShared, width);
    }
  }
  f.slice = mergedSlice(all);
  return f;
}
} // namespace

std::string refuseMergedLevels(
    ArrayRef<SmallVector<IREE::HAL::ExecutableExportOp>> levels) {
  // The runtime runs a dispatch on as many workers as the pool holds its
  // slices beside its shared bytes (dsp/command_buffer.c). A merged
  // dispatch's slice is mergedSlice's and its shared bytes its widest
  // level's, so it must hold as many workers as each call would alone.
  Fit f = fitOf(levels);
  if (workersFor(f.slice, f.shared) < f.alone) {
    return "VTCM for fewer workers than a call alone";
  }
  return "";
}

std::optional<int64_t> mergedResidentBytes(
    ArrayRef<SmallVector<IREE::HAL::ExecutableExportOp>> levels,
    ArrayRef<SmallVector<bool>> inPlace, ArrayRef<bool> live) {
  // The values go past the live levels' shared VTCM; the other levels' may
  // run over them.
  Fit f = fitOf(levels, inPlace, live);
  int64_t left = kVtcmPoolBytes - f.liveShared - f.alone * f.slice;
  return llvm::alignDown(std::max<int64_t>(left, 0), 2048);
}

// HMX reads a call's shared tiles at 2 KiB boundaries, so its shared VTCM
// starts on one.
std::optional<IREE::HAL::MegakernelStaging>
mergedStagedBinding(IREE::HAL::ExecutableExportOp exportOp) {
  DispatchResourcesAttr r = resourcesOf(exportOp);
  if (!r || r.getStagedBinding() < 0) {
    return std::nullopt;
  }
  return IREE::HAL::MegakernelStaging{r.getStagedBinding(),
                                      r.getSharedVtcmBytes(), 2048};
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
  auto import = [&](StringRef fnName, ArrayRef<Type> args,
                    Type result = {}) {
    if (auto f = module.lookupSymbol<LLVM::LLVMFuncOp>(fnName)) {
      return f;
    }
    OpBuilder at = OpBuilder::atBlockBegin(module.getBody());
    auto f = LLVM::LLVMFuncOp::create(
        at, loc, fnName,
        LLVM::LLVMFunctionType::get(
            result ? result : LLVM::LLVMVoidType::get(ctx), args));
    f->setAttr("hal.import.static", at.getUnitAttr());
    return f;
  };
  // The workgroup runtime calls take the merged workgroup's state, whose
  // partition names its worker; a call's view of it keeps the worker.
  auto rebase = import(codegen::kWorkgroupRebaseFnName, {ptr, i32});
  auto counted = import(codegen::kReturnedAddFnName, {ptr});
  auto reached = import(codegen::kReturnedWaitFnName, {ptr, i32});
  auto view = import(codegen::kVtcmViewFnName, {ptr, ptr, i32, i32, i32});
  auto clock = import(codegen::kZoneBeginFnName, {}, i64);
  auto timed = import(codegen::kCallEndFnName, {i32, i64});
  bool pipelined = llvm::any_of(calls, [](const Call &call) {
    return resourcesOf(call.exportOp).getPipelinedWorkgroups();
  });
  SmallVector<IREE::HAL::ExecutableExportOp> exports;
  for (const Call &call : calls) {
    exports.push_back(call.exportOp);
  }
  int64_t persistent = mergedPersistent(exports);
  // How far a pipelined call's pool moves in slot 1: to the area's end.
  auto moved = [&](DispatchResourcesAttr r) -> int64_t {
    return r.getPipelinedWorkgroups() ? persistent - persistentOf(r) : 0;
  };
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
  // Only a profiled dispatch times its calls: unprofiled, a workgroup pays a
  // branch, not the runtime's calls.
  Value profiled = cmp(LLVM::ICmpPredicate::ne, profiler,
                       LLVM::ZeroOp::create(b, loc, ptr));
  Value ticket =
      LLVM::ZExtOp::create(b, loc, i64, load(i32, field(wsType, ws, 0)));
  Value processor = load(i32, field(wsType, ws, 3));
  Value partition = load(ptr, field(wsType, ws, 4));
  // A pipelined dispatch's workgroup runs twice: to prepare, then to execute,
  // both in one of two slots.
  Value preparing, slot;
  if (pipelined) {
    auto stage = import(codegen::kWorkgroupStageFnName, {ptr}, i32);
    Value now = LLVM::CallOp::create(b, loc, stage, ValueRange{ws}).getResult();
    Value phase = LLVM::AndOp::create(b, loc, now, c(1, i32));
    preparing = cmp(LLVM::ICmpPredicate::eq, phase, c(0, i32));
    slot = LLVM::LShrOp::create(b, loc, now, c(1, i32));
  }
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
  // A call in place: the value its shared VTCM stages is resident, at an
  // offset its tiles' alignment divides (mergedStagedBinding), so its shared
  // VTCM is that value, which the merge sized the window for.
  auto stagedOn = [&](const Call &call) -> std::optional<int64_t> {
    std::optional<IREE::HAL::MegakernelStaging> staged =
        mergedStagedBinding(call.exportOp);
    if (!staged || staged->binding >= int64_t(call.bindings.size())) {
      return std::nullopt;
    }
    const Call::Binding &bd = call.bindings[staged->binding];
    if (!bd.resident || *bd.length.constant != staged->bytes ||
        *bd.resident % staged->alignment) {
      return std::nullopt;
    }
    return *bd.resident;
  };
  // Each call's shared VTCM: the calls of a level side by side, every level
  // from the start again; the values kept resident past the levels they are
  // live in (`window`), and a call in place on its value.
  SmallVector<int64_t> sharedAt;
  int64_t shared = 0, window = 0;
  int64_t inPlace = 0;
  {
    DenseMap<int64_t, int64_t> levelEnd;
    for (const Call &call : calls) {
      int64_t &end = levelEnd[call.level];
      sharedAt.push_back(end);
      if (stagedOn(call)) {
        ++inPlace;
        continue;
      }
      end += llvm::alignTo(resourcesOf(call.exportOp).getSharedVtcmBytes(),
                           2048);
      shared = std::max(shared, end);
      if (call.residentLive) {
        window = std::max(window, end);
      }
    }
    for (auto [k, call] : llvm::enumerate(calls)) {
      if (std::optional<int64_t> on = stagedOn(call)) {
        sharedAt[k] = window + *on;
      }
    }
  }
  bool views = llvm::any_of(calls, [&](const Call &call) {
    DispatchResourcesAttr r = resourcesOf(call.exportOp);
    return r.getSharedVtcmBytes() || moved(r) > 0;
  });
  Value viewSlot = views ? stack(i8, kViewBytes) : Value();
  // The values kept resident, past the calls' shared ranges.
  int64_t resident = 0;
  for (const Call &call : calls) {
    for (const Call::Binding &bd : call.bindings) {
      if (bd.resident) {
        resident = std::max(resident, *bd.resident + *bd.length.constant);
      }
    }
  }
  resident = llvm::alignTo(resident, 2048);
  auto residentAt =
      resident ? import(codegen::kVtcmSharedFnName, {ptr, i32, i32}, ptr)
               : LLVM::LLVMFuncOp();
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
  Value total = start;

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

  auto trunc = [&](Value v, Type t) -> Value {
    return LLVM::TruncOp::create(b, loc, t, v);
  };
  auto block = [&]() {
    Block *added = new Block();
    fn.getBody().push_back(added);
    return added;
  };
  // A block right after the one being built, so a call's code stays in one
  // run of blocks.
  auto next = [&]() {
    Block *added = new Block();
    fn.getBody().getBlocks().insertAfter(
        Region::iterator(b.getInsertionBlock()), added);
    return added;
  };
  auto ret = [&](Value v) { LLVM::ReturnOp::create(b, loc, v); };
  auto when = [&](Value condition, Block *then, Block *otherwise) {
    LLVM::CondBrOp::create(b, loc, condition, then, otherwise);
  };
  LLVM::LLVMFuncOp level, prepareNow, prepareLate, prepared;
  if (pipelined) {
    level = import(codegen::kWorkgroupLevelFnName, {ptr, i32, i32});
    prepareNow =
        import(codegen::kWorkgroupPrepareNowFnName, {ptr, i32, i32}, i32);
    prepareLate = import(codegen::kWorkgroupPrepareLateFnName, {ptr}, i32);
    prepared = import(codegen::kWorkgroupPreparedFnName, {ptr});
  }

  // A call in place's staging workgroups copy its value onto itself: they
  // wait for nothing, and may return before the calls ahead of them, so a
  // wait for their level waits for them as well.
  SmallVector<int64_t> early(calls.size(), 0), earlyAt(levelStart.size(), 0);
  for (auto [k, call] : llvm::enumerate(calls)) {
    if (call.level > 0 && stagedOn(call)) {
      early[k] = resourcesOf(call.exportOp).getStagingWorkgroups();
      earlyAt[call.level] += early[k];
    }
  }

  for (auto [k, call] : llvm::enumerate(calls)) {
    const Step &s = steps[k];
    DispatchResourcesAttr r = resourcesOf(call.exportOp);
    b.setInsertionPointToEnd(stepBlocks[k]);
    Value first = trunc(levelStart[call.level], i32);
    Value waitFor =
        earlyAt[call.level]
            ? trunc(LLVM::AddOp::create(b, loc, levelStart[call.level],
                                        c(earlyAt[call.level], i64)),
                    i32)
            : first;

    // The call's state, as the runtime would give its workgroup.
    auto setUp = [&]() {
      // The call's workgroup, x fastest.
      Value tile = LLVM::SubOp::create(b, loc, ticket, s.start);
      Value rest = LLVM::UDivOp::create(b, loc, tile, s.x);
      Value x = LLVM::URemOp::create(b, loc, tile, s.x);
      Value y = LLVM::URemOp::create(b, loc, rest, s.y);
      Value z = LLVM::UDivOp::create(b, loc, rest, s.y);

      std::array<int64_t, 3> size = {1, 1, 1};
      if (auto attr = IREE::HAL::ExecutableExportOp(call.exportOp)
                          .getWorkgroupSize()) {
        for (auto [i, v] : llvm::enumerate(attr->getAsRange<IntegerAttr>())) {
          size[i] = v.getInt();
        }
      }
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
      // Asked for by the calls that keep a value there alone.
      Value residentBase;
      if (llvm::any_of(call.bindings, [](const Call::Binding &bd) {
            return bd.resident.has_value();
          })) {
        residentBase = LLVM::CallOp::create(b, loc, residentAt,
                                            ValueRange{ws, c(window, i32),
                                                       c(resident, i32)})
                           .getResult();
      }
      for (auto [i, bd] : llvm::enumerate(call.bindings)) {
        Value pointer =
            bd.resident
                ? at(i8, residentBase, c(*bd.resident, i32))
                : at(i8, load(ptr, at(ptr, ptrs, c(bd.resource, i32))),
                     trunc(value(bd.offset), i32));
        store(pointer, at(ptr, pointersArray, c(i, i32)));
        store(trunc(value(bd.length), i32), at(i32, lengthsArray, c(i, i32)));
      }
      store(trunc(x, i32), field(wsType, group, 0));
      store(trunc(y, i32), field(wsType, group, 1));
      store(trunc(z, i16), field(wsType, group, 2));
      store(processor, field(wsType, group, 3));
      Value callPartition = partition;
      int64_t bytes = r.getSharedVtcmBytes(), distance = moved(r);
      if (bytes || distance) {
        Value pool = distance ? LLVM::MulOp::create(b, loc, slot,
                                                     c(distance, i32))
                              : c(0, i32);
        LLVM::CallOp::create(b, loc, view,
                             ValueRange{ws, viewSlot, c(sharedAt[k], i32),
                                        c(llvm::alignTo(bytes, 2048), i32),
                                        pool});
        callPartition = viewSlot;
      }
      store(callPartition, field(wsType, group, 4));
      if (r.getOrderedWorkgroups()) {
        LLVM::CallOp::create(b, loc, rebase,
                             ValueRange{ws, trunc(s.start, i32)});
      }
    };
    // Called from here alone, as compiled on its own; private, since the
    // dispatch itself may still define the name where it isn't merged.
    LLVM::LLVMFuncOp func = call.func;
    func.setNoInline(true);
    func.setLinkage(LLVM::Linkage::Internal);
    SymbolTable::setSymbolVisibility(func, SymbolTable::Visibility::Private);
    auto run = [&]() -> Value {
      return LLVM::CallOp::create(b, loc, func, ValueRange{env, state, group})
          .getResult();
    };

    // A staging workgroup of a call in place would copy the value onto
    // itself: it prepares nothing and returns at once, unset up and unrun,
    // so that its worker goes on to the call's workgroups that load weights.
    if (call.level > 0 && early[k]) {
      Block *skipped = block(), *runs = block();
      Value local = LLVM::SubOp::create(b, loc, ticket, s.start);
      when(cmp(LLVM::ICmpPredicate::ult, local, c(early[k], i64)), skipped,
           runs);
      b.setInsertionPointToEnd(skipped);
      if (pipelined) {
        Block *prepare = block(), *execute = block();
        when(preparing, prepare, execute);
        b.setInsertionPointToEnd(prepare);
        ret(c(0, i32));
        b.setInsertionPointToEnd(execute);
      }
      LLVM::CallOp::create(b, loc, counted, ValueRange{ws});
      ret(c(0, i32));
      b.setInsertionPointToEnd(runs);
    }

    if (pipelined) {
      Block *prepare = block(), *execute = block();
      when(preparing, prepare, execute);
      b.setInsertionPointToEnd(prepare);
      if (call.level > 0) {
        Value end = call.level + 1 < int64_t(levelStart.size())
                        ? levelStart[call.level + 1]
                        : total;
        LLVM::CallOp::create(b, loc, level,
                             ValueRange{ws, first, trunc(end, i32)});
      }
      if (!r.getPipelinedWorkgroups()) {
        // Nothing to prepare.
        ret(c(0, i32));
      } else {
        // A prepare of constants needn't wait for the calls ahead of it.
        Value from = r.getConstantPrepare() ? c(0, i32) : waitFor;
        Value now = LLVM::CallOp::create(b, loc, prepareNow,
                                         ValueRange{ws, c(k, i32), from})
                        .getResult();
        Block *early = block(), *later = block();
        when(cmp(LLVM::ICmpPredicate::ne, now, c(0, i32)), early, later);
        b.setInsertionPointToEnd(later);
        ret(c(0, i32));
        b.setInsertionPointToEnd(early);
        setUp();
        ret(run());
      }
      b.setInsertionPointToEnd(execute);
    }
    // Stream's order: every workgroup before this level has returned. A
    // workgroup returns only past its own level's wait, so the count reaches
    // the level's first workgroup only once every one before it returned.
    if (call.level > 0) {
      LLVM::CallOp::create(b, loc, reached, ValueRange{ws, waitFor});
    }
    // The call's time, past its level's wait: a profile's merged call.
    Block *timedFrom = next(), *clocked = next();
    Value started = timedFrom->addArgument(i64, loc);
    LLVM::CondBrOp::create(b, loc, profiled, clocked, ValueRange{}, timedFrom,
                           ValueRange{c(0, i64)});
    b.setInsertionPointToEnd(clocked);
    LLVM::BrOp::create(
        b, loc,
        ValueRange{LLVM::CallOp::create(b, loc, clock, ValueRange{}).getResult()},
        timedFrom);
    b.setInsertionPointToEnd(timedFrom);
    setUp();
    if (r.getPipelinedWorkgroups()) {
      // Left to prepare here: prepare, then execute on an empty partition.
      Value late =
          LLVM::CallOp::create(b, loc, prepareLate, ValueRange{ws}).getResult();
      Block *now = block(), *ready = block(), *failed = block(),
            *executes = block();
      when(cmp(LLVM::ICmpPredicate::ne, late, c(0, i32)), now, executes);
      b.setInsertionPointToEnd(now);
      Value error = run();
      when(cmp(LLVM::ICmpPredicate::eq, error, c(0, i32)), ready, failed);
      b.setInsertionPointToEnd(failed);
      ret(error);
      b.setInsertionPointToEnd(ready);
      LLVM::CallOp::create(b, loc, prepared, ValueRange{group});
      LLVM::BrOp::create(b, loc, executes);
      b.setInsertionPointToEnd(executes);
    }
    Value result = run();
    Block *counting = next(), *ending = next();
    when(profiled, ending, counting);
    b.setInsertionPointToEnd(ending);
    LLVM::CallOp::create(b, loc, timed, ValueRange{c(k, i32), started});
    LLVM::BrOp::create(b, loc, ValueRange{}, counting);
    b.setInsertionPointToEnd(counting);
    LLVM::CallOp::create(b, loc, counted, ValueRange{ws});
    ret(result);
  }

  // Its resources: the calls' units, mergedSlice's VTCM a worker with the
  // slots' area, the calls' shared ranges, ordered and pipelined if a call
  // is.
  bool hvx = false, ordered = false;
  for (const Call &call : calls) {
    DispatchResourcesAttr r = resourcesOf(call.exportOp);
    hvx |= r.getHvx();
    ordered |= r.getOrderedWorkgroups();
  }
  int64_t own = mergedSlice(exports);
  // The levels past the values' live ones may run over them.
  int64_t sharedBytes = std::max(shared, resident ? window + resident : 0);
  mergedOp->setAttr(DispatchResourcesAttr::getAttrName(),
                    DispatchResourcesAttr::get(
                        ctx, hvx, /*hmx=*/false, /*threads=*/1, own,
                        sharedBytes, ordered, persistent, pipelined,
                        /*persistentSlotBytes=*/0, /*constantPrepare=*/false,
                        /*stagedBinding=*/-1, /*stagingWorkgroups=*/0));
  int64_t workers = workersFor(own, sharedBytes);
  InFlightDiagnostic remark = emitRemark(mergedOp.getLoc())
      << "merged dispatch " << name << ": " << calls.size()
      << " calls, shared VTCM " << shared << ", " << own
      << " bytes a worker: " << workers << " of " << kWorkers << " workers"
      << (pipelined ? ", pipelined" : "");
  if (resident) {
    remark << ", " << resident << " bytes of values resident from "
           << window;
  }
  if (inPlace) {
    remark << ", " << inPlace << " calls' shared VTCM on them";
  }
  return success();
}

} // namespace mlir::iree_compiler::hexagon::target
