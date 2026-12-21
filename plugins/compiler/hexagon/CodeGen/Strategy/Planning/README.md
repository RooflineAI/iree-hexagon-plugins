# Hexagon dispatch planner

This directory contains the implementation behind `initHexagonLaunchConfig`.
It analyzes a dispatch, selects a lowering strategy, prepares MLIR attributes,
and applies them after the plan has been verified.

The public facade is [`KernelDispatch.cpp`](../KernelDispatch.cpp).

## Planning flow

[`DispatchPlanner.cpp`](DispatchPlanner.cpp) is the orchestrator.
The expected flow is:

| Phase | Input | Output | Scope | Implementation |
| --- | --- | --- | --- | --- |
| Preflight | Entry point and `PlanningOptions` | `PlanningContext`, or an early default/no-op result | Dispatch | [`DispatchPlanner.cpp`](DispatchPlanner.cpp) |
| 1. Analyze dispatch | Compute operations | `DispatchShape` containing the root and local/global dimension relationships | Dispatch | [`DispatchAnalysis.cpp`](DispatchAnalysis.cpp) |
| 2. Select strategy | Dispatch shape and target/options | `DispatchStrategy` with pipeline choice and root-owned tiling | Dispatch/root | [`StrategySelection.cpp`](StrategySelection.cpp), [`Strategies/`](Strategies/) |
| 3. Resolve pipeline contract | Selected pipeline | `PipelineContract` describing downstream pipeline semantics | Pipeline | [`PipelineContract.cpp`](PipelineContract.cpp) |
| 4. Plan VTCM | Strategy, dispatch shape, contract, and options | Finalized strategy with an optional root `VTCMPlan` and reconciled cache tiles | Dispatch/root | [`VTCMPlanning.cpp`](VTCMPlanning.cpp) |
| 5. Select compute tiles | Finalized strategy, contract, and one non-root `OpShape` | Optional independent `OpComputeTilePlan` | Per non-root operation | [`ComputeTileSelection.cpp`](ComputeTileSelection.cpp) |
| 6. Propagate root tile bounds | Complete `DispatchPlan` and contract | Non-root tiles bounded by the root's fusion tile | Dispatch | [`RootTilePropagation.cpp`](RootTilePropagation.cpp) |
| 7. Verify | Complete `DispatchPlan` and contract | Success or a diagnostic | Dispatch | [`PlanVerification.cpp`](PlanVerification.cpp) |
| 8. Encode | Verified plan | Typed `EncodedDispatchPlan` attributes | Dispatch/per operation | [`PlanEncoding.cpp`](PlanEncoding.cpp) |
| 9. Apply | Encoded plan | Mutated IR | Dispatch | [`PlanEncoding.cpp`](PlanEncoding.cpp) |

Phases 1–8 are read-only with respect to the IR. Applying the encoded plan is
the only planner step allowed to mutate it.

## Main contracts

The shared data structures live in
[`DispatchPlanTypes.h`](DispatchPlanTypes.h):

- `DispatchShape` records the selected root, stable operation ordinals, and
  dimension relationships.
- `DispatchStrategy` owns the pipeline choice and `RootTilingPlan`.
- `OpComputeTilePlan` contains one tile decision per local dimension of a non-root
  operation.
- `DispatchPlan` combines the root strategy with the selected non-root plans.

`PipelineContract` is the boundary between planning and lowering. It records
expectations from the different lowering pipelines for the output from strategy selection.
Together with the verification phase, they consist of a way of making the implicit
contract between the heuristic selection and the lowering pipelines explicit.
Nevertheless, they must be manually kept in sync and might require frequent updates.
This is a compromise aimed at making the logic simpler to understand.

The central ownership rules are:

1. Distribution, cache, HMX, root compute tiling, and VTCM belong only to
   `RootTilingPlan`.
2. Non-root compute tiles are selected independently from each operation's own
   shape, then bounded by the root's fusion tile where the two overlap.
   Unlike in LLVMCPU, the root's plan is never rewritten by a non-root preference.
3. A tile becomes Common, Reduction, or Inner only during encoding, using its
   iterator type and whether its global dimension is present in the root.
4. Verification and encoding must complete before any attribute is attached.

## Strategy selection

Strategies are tried in the order declared by
[`getStrategyCandidates`](StrategySelection.cpp).

Each candidate returns one of three results:

- a strategy when it matches;
- `nullopt` when the next candidate should be tried;
- diagnosed failure when it matched but could not construct a valid plan.

The registry contains only specialized candidates. Dispatches with no compute
root and analyzed roots for which no candidate matches use the Hexagon-owned
Default lowering pipeline.

Each operation-family file owns both its root strategy and its non-root
compute-tile policy. Ordinary, HMX, and unsupported contractions share
[`Strategies/ContractionStrategy.cpp`](Strategies/ContractionStrategy.cpp).
Reusable cross-family primitives are in
[`Strategies/StrategySupport.cpp`](Strategies/StrategySupport.cpp).

*Expected future direction*:
There is currently no separate operation-analysis phase. It can be introduced
when a strategy consumes a concrete reusable result, such as an estimated
register footprint per dimension or the expected vectorized dimension.
This was skipped during the initial implementation, but the expectation
is to implement some sort of greedy algorithm that uses a query on each op
to estimate the number of expected registers to be held live.
It should then combine this information together with the expected live ops at
any given moment in the dispatch in order to make better tiling decisions and
avoid register spills or tiles growing excessively and slowing down (or crashing) compilation.

## VTCM planning

VTCM planning runs after strategy selection and pipeline-contract resolution,
but before non-root compute tiles are selected. The strategy has already
chosen its ordinary root distribution, cache, and compute tiles at this point.
[`planVTCMTiling`](VTCMPlanning.cpp) may add a root-only `VTCMPlan`. When it
does, it clears the root cache tile, because VTCM staging replaces cache tiling.
It never mutates IR.

The pipeline contract determines how VTCM availability is handled:

- `Unsupported` pipelines skip VTCM planning.
- `Optional` pipelines attempt VTCM planning, but retain their ordinary
  strategy when the root is not a tensor-semantics Linalg operation or no VTCM
  tile the tiling pass can realize fits.
- `Required` pipelines diagnose the same conditions instead of falling back.
  HMX uses this contract because its lowering requires VTCM.

`hexagon::determineTileSizes` is responsible for the VTCM layout policy within
the tile budget set by `--iree-hexagon-vtcm-tile-budget-bytes` (default 2 MiB, from hexagon-MLIR), with one restriction: `HexagonVTCMTilingPass` tiles only parallel loops
and stages every reduction dimension whole, so a plan is only valid if it keeps
the reductions at their full extent. The planner first keeps the unrestricted
search's result if it already does, then reruns the search over the parallel
dimensions only. A root whose reductions do not fit in VTCM even then, or whose
reduction extent is dynamic (staged whole at runtime, so unbounded), gets no
VTCM plan. Tiling a reduction through VTCM would need per-chunk staging inside
the pass, which does not exist yet.

## Dimensions that are not a multiple of the vector width

A vector tile that divides its dimension needs no remainder, so strategies
usually take the largest divisor of the extent that fits the vector width
(`chooseStaticTilingFactor`). For extents such as 52, 81 or 1000 that divisor
(26, 27, 25) is not a whole number of HVX registers. LLVM handles such vectors
poorly on Hexagon: f16/f32 conversions of them become one library call per
element, the Hexagon math expansions only apply to whole registers, and the
unrolled code spills.

### What other IREE backends do

- LLVMCPU (`getVectorPreProcStrategy`) masks on targets with cheap masking
  (x86, RISC-V, SVE) and peels otherwise. It also peels instead of masking
  when an op may have undefined behaviour in masked-off lanes
  (`mayHaveUndefinedBehaviorInMasking`: division and remainder).
- LLVMGPU pads the operands to a multiple of the tile (`GPUPadConvs`,
  `GPUPadOperands`, `GPUApplyPaddingLevel`), because its convolution and
  matmul lowerings need exact shapes.
- Neither widens the vectors in codegen or relies on LLVM to legalize odd
  widths.

### What Hexagon does

**Generic reductions vectorized along their innermost reduction** (the
MultiTilingExpert softmax-like and full reductions) take a tile of whole
registers that need not divide the extent. The register is measured at the
widest element type of the body, so an f16 row computed in f32 takes 32 lanes.
The generic strategy already requests peeling, so the remainder is peeled off
and the vectorizer, which runs with masking on, masks it. This is masking as
in LLVMCPU, with peeling to keep the main loop unmasked. It applies only when
all of these hold, and the divisor tile is kept otherwise:

1. The vectorizer can mask the reduction: each reduced result has a single
   combiner of a known kind. Otherwise the reduction stays scalar whatever
   its tile, and a larger tile would only change the tiles of the producers
   bounded by it (see root tile propagation).
2. The body has no division or remainder, the same list as LLVMCPU. Masked-off
   lanes hold padding, which such ops could divide by.
3. Every lane has at most 32 bits. HVX has no native 64-bit lanes, so a body
   with 64-bit index arithmetic has no meaningful register quantum. Taking 16
   lanes for it gave softmaxes with such masks more conversion calls and
   larger stack frames.
4. The extent is larger than one register. A smaller extent is a single
   partial register either way.

The masked remainder needs three lowering changes, without which it is
scalarized again:

- `HexagonVirtualVectorLowering` lowers a masked `vector.reduction` to a select
  of the identity and a plain reduction. The LLVM conversion would otherwise
  emit an `llvm.vp.reduce`, which has no fast-math flags and is expanded one
  lane at a time. The identity follows LLVM's `getReductionIdentity`, because
  the plain reduction keeps the original fast-math flags: -0.0 for float
  addition, and no NaN under `nnan` or infinity under `ninf`.
- It lowers a contraction whose reduction dimensions all have size 1, as a
  split sum of products produces, to a vector multiply and add. Upstream does
  that only under the `ParallelArith` lowering.
- The LLVM conversion gets the flag that lets float reductions be
  reassociated, as in LLVMCPU, so the final horizontal reduction is a tree of
  vector adds. This applies to every float `vector.reduction` in the backend,
  not only to masked ones.

**Memory.** LLVM lowers an HVX masked load to a full-register unaligned load
and a select, so the masked remainder reads up to the end of its 128-byte
register. Masked stores are predicated and write only the active lanes. An
unmasked partial vector, such as 32 f16 elements, is already loaded with a
full 128-byte load today, so this does not add a new kind of access. The
runtime pads every device buffer for such accesses: `mem_alloc.c` rounds each
allocation up to a multiple of 128 bytes and adds another 128, so a register
loaded from inside a buffer stays mapped. Tiles staged in VTCM are read from
one mapped VTCM region. Constants embedded in the executable have not been
checked.

**Convolutions** were planned to be padded like `GPUPadConvs`, because the
vectorizer cannot mask a convolution. That is deferred. Convolutions reach
codegen as `linalg.generic` ops, and `ConvTileAndDecomposeExpert` tiles no
reduction dimension, so they are neither decomposed nor vectorized; only their
fused consumers are. Padding a scalar convolution from 25 to 32 output
columns would add work, not remove it. Padding becomes useful once
convolutions are vectorized.

**Not covered.** Innermost parallel dimensions already take `min(extent,
width)` tiles that need not divide the extent, peeled. Dynamic extents keep
the divisor rule. Reductions the vectorizer cannot match stay scalar.

## Root tile propagation (work in progress)

[`RootTilePropagation.cpp`](RootTilePropagation.cpp) bounds every
non-root tile by the root's, for pipelines that anchor
Common tiling on the root — the case where a fused operation computes the root's
tile rather than its own. `RootFusionBounds` decides which root tile applies: a
parallel tile bounds every fused operation, a reduction tile bounds only the
producers of the root's input operands, and a dimension absent from the root is
not bounded (that is what `VectorInnerParallel` expresses). An operation a
later pass can still refine keeps the largest divisor of that bound; one that
cannot is matched to it exactly. Verification re-checks all three conditions
independently, in order to avoid implicit assumptions from the lowering pipelines
being broken.

Influence only ever flows away from the root:
unlike LLVMCPU, a non-root preference never rewrites the root's plan,
and conflicts are resolved by shrinking the non-root operation.
This version is only an initial implementation that will be
revisited in the future.

## Decision tracing

[`DecisionTrace`](DecisionTrace.h) records analysis, selection, rejection,
adjustment, verification, and encoding decisions using stable operation
ordinals. In a `dbg` or `opt_dbg` build, enable it with:

```text
--debug-only=iree-hexagon-dispatch-planning
```

The selected HMX tile includes a byte breakdown for staged operands, packed
inputs, read-out and config. To print just this estimate in any build, use
`--iree-hexagon-report-hmx-vtcm`. The final resource annotation counts the
lowered allocations, including allocator rounding.

The trace uses LLVM debug logging and is therefore unavailable in `opt` builds.

Currently, decisions are simple enough, but the logic is expected to grow enough
to make this difficult to handle. Therefore, this decision tracing is currently
introduced with the objective of making this pass more understandable in the future.

## Other future improvements (TODO)

In its current state, Hexagon Strategy selection is aiming at having different tile sizes on the same tiling-level.
This is currently being translated into two different nested loops through Hexagon's tiling passes.
This is required because different hardware units will dictate different tile sizes and it may therefore not be possible to tile them all together.
Nevertheless, a cleaner approach to this would represent this through different tiling levels.
That would requires considerable work of modularizing/rewriting the Hexagon tiling passes and is open work.

This is currently a huge pass combining a considerable amount of logic from multiple files and creating intermediate structures parallel to the IR.
This contradicts MLIR conventions and could be reworked in the future to be split into multiple passes, writing temporary stuff to the IR so that it may more easily be checked and unit tested.
