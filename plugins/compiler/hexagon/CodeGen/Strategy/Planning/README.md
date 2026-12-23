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

One search, [`selectVTCMTileSizes`](VTCMTileSearch.h), picks the VTCM tile of
every root, HMX matmul or not. It costs each candidate tile with the staging
model in [`VTCMStaging.h`](VTCMStaging.h): which DDR <-> VTCM transfers the
tile creates in the loop nest the lowering builds, whether each is a DMA, and
how many buffers each takes. For an HMX matmul, [`HmxStaging.h`](HmxStaging.h)
adjusts the staged operands to how the HMX pipeline lowers them, adds the
packed input grids, read-out and config buffers, and chooses where each input
is packed.

`HexagonVTCMTilingPass` fuses the whole dispatch into the root's tile loop and
stages every slice in it, so the model counts every op of the dispatch: a slice
of a dispatch input is loaded, a result stored to the dispatch is written back,
and every other init is a scratch buffer. The scratch buffer of a row
reduction's accumulator is an overestimate unless the reduction is split across
threads: otherwise the sums accumulate in the fill's buffer or in registers. The
model has no threads, so it always counts it. It tiles only parallel loops and
stages every reduction whole; a root whose reductions do not fit, or whose
reduction extent has no upper bound, gets no VTCM plan.

Candidates: a static loop takes the divisors of its extent, the innermost one
in whole vectors; a dynamic loop takes powers of two up to its upper bound. An
HMX M or N loop takes multiples of the HMX tile, with a partial last tile if
none divides its extent; tiles below the HMX tile, which HMX pads, are tried
only when nothing else fits.

The model follows the loop nest the lowering builds from a tile:

- A tile loop with a partial last tile is peeled when the pipeline peels
  (`HexagonPeelPass`, in `MultiTilingExpert` with loop peeling): the full tiles
  get static slices, and the remainder loop its own buffers. Otherwise the
  slices of that loop are dynamic.
- `HexagonPipelineVTCMTransfers` double-buffers a loop with constant bounds and
  at least two iterations when every copy in it is a single DMA. The second
  buffer counts against the budget.
- Another copy is a DMA if its types prove that its DDR side can be copied as
  rows (`classifyCopyToDMA`): `hexmem-cpy-to-dma` issues one 2-D DMA per slab
  of the two innermost dimensions, so a `[4, 16, 4096]` tile of a
  `[16, 1024, 4096]` tensor takes 4 descriptors. The rest are counted as
  scalar copies on the DSP. `hexmem-cpy-to-dma` may still lower some of them
  after a run-time check, which the model does not count on.

The search keeps the tiles within `--iree-hexagon-vtcm-tile-budget-bytes`
(default 4 MiB). Only when none fits does it accept tiles up to twice the
budget, never more than `--iree-hexagon-vtcm-capacity-bytes`. Among them, it
prefers the lowest estimated copy time, then fewer tiles, then (for HMX) the
widest N tile and the fewest general packs. The copy-time model charges each
DMA a fixed cost per descriptor plus its bytes at DMA bandwidth, and each
scalar copy a cost per row plus its bytes at about 1/35 of that bandwidth. It
leaves out compute, overlap and threads. Its constants, what it leaves out and
how to refit it are documented in [`VTCMTileSearch.cpp`](VTCMTileSearch.cpp).
A selected tile with copies that cannot be DMAs gets a warning.

`--iree-hexagon-report-vtcm-plan` prints, for each root, the selected tile,
every buffer the estimate counts, the estimated copy time and the estimated
VTCM bytes. The lit tests
`test/codegen/pipelines/hexagon_staged_vtcm_accounting.mlir` and
`test/codegen/pipelines/hexagon_hmx_vtcm_accounting.mlir` keep the estimate
equal to what codegen allocates.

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

To print only the VTCM plan in any build, use
`--iree-hexagon-report-vtcm-plan` (see [VTCM planning](#vtcm-planning)).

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
