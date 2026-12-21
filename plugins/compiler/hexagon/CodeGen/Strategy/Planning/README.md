# Hexagon dispatch planner

[`initHexagonLaunchConfig`](../KernelDispatch.cpp) selects a lowering pipeline
and tile sizes for one dispatch. The planner builds and verifies a
[`DispatchPlan`](DispatchPlanTypes.h) before attaching translation information
to the entry point and lowering configurations to the compute operations.

## Planning flow

[`configureDispatch`](DispatchPlanner.cpp) leaves an entry point with existing
translation information alone. Otherwise it expects unconfigured compute
operations in a single block. The planner selects `Default` for
empty or multi-block bodies and for dispatches without compute operations
or an identifiable root.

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

Only the apply step mutates the IR. A failed verification or encoding leaves
the dispatch unconfigured.

## Strategy selection

[`StrategySelection.cpp`](StrategySelection.cpp) tries the entries in
`candidates` in order. A candidate returns a strategy to stop the search,
`nullopt` to try the next entry, or a diagnosed failure to stop planning.
If no candidate matches, the planner selects `Default`.

Each operation family defines its root strategy and non-root compute tile
policy together in [`Strategies/`](Strategies/). For example,
[`ContractionStrategy.cpp`](Strategies/ContractionStrategy.cpp) handles HMX,
ordinary contractions and the fallback for unsupported contractions.
[`StrategySupport.cpp`](Strategies/StrategySupport.cpp) contains shared
helpers for vector widths, divisors and loop bounds.

## Main contracts

[`DispatchShape`](DispatchPlanTypes.h) maps each operation's local loop
dimensions to global dimensions shared across the dispatch. The root owns
distribution, cache, HMX, VTCM and its own compute tiles. Each non-root
operation can have a separate `OpComputeTilePlan`. Its preferences never
change the root's tiles.

[`PipelineContract.cpp`](PipelineContract.cpp) records which operations a
pipeline tiles, which vector sizes it consumes and whether it supports peeling
and VTCM. When changing a [lowering pipeline](../../Pipelines/LoweringPipelines.cpp),
check its contract and [verification rules](PlanVerification.cpp) together.
A configured tile must have a downstream consumer.

[`PlanEncoding.cpp`](PlanEncoding.cpp) enforces two constraints that matter
when reading a lowering configuration.

- Each compute dimension belongs to exactly one vector level. Reduction
  iterators use `vector_reduction`. Parallel iterators use
  `vector_common_parallel` if their global dimension occurs in the root and
  `vector_inner_parallel` otherwise. Overlapping nonzero entries prevent
  `getVectorSizes()` from merging the levels.
- Pipelines that locate the root by its distribution level require exactly
  one such level. An all-zero distribution tile still identifies the root.

## VTCM planning

[`planVTCMTiling`](VTCMPlanning.cpp) considers only tensor-semantics Linalg
roots. A successful VTCM plan replaces cache tiling and clears the root cache
tile. `MultiTilingExpert` keeps its ordinary tiles if staging is unavailable.
`HmxMatmulExpert` requires a valid VTCM plan and reports a failure if it
cannot build one. Pipelines without VTCM support skip this step.

The generic staging pass tiles parallel loops and stages each reduction in
full. A dynamic reduction therefore needs a known upper bound. If the first
tile search would split a reduction, the planner retries using only parallel
dimensions where available. Reducing the vector width leaves the VTCM
footprint unchanged because the pass stages the whole reduction.

The [budget options](../../Pipelines/TranslationPipeline.cpp) govern two
searches. Double buffering halves the generic staging budget
(`--iree-hexagon-vtcm-tile-budget-bytes`). The HMX search accounts for
second buffers directly in `--iree-hexagon-hmx-vtcm-tile-budget-bytes`.
If the HMX search finds no candidate, the generic search can supply a tile
that must still satisfy the HMX layout constraints.

## Dimensions that are not a multiple of the vector width

For a row of 52 `f16` inputs summed in `f32`, a 128-byte HVX register holds
32 accumulator lanes. [`GenericStrategy.cpp`](Strategies/GenericStrategy.cpp)
chooses 32 lanes. Peeling separates the first 32 elements from the remaining
20. The vectorizer masks the 12 inactive lanes of the second vector. This
keeps the main loop unmasked and lets both tiles use native-width arithmetic.

### Choosing a reduction tile

When the innermost iterator is a reduction, the generic strategy assigns
the vector width to that dimension, including for a full reduction with no
parallel iterators. The result type sets the preferred width. Wide
intermediate values and gathers can cap it.

`getRegisterLanes` computes how many lanes fit in one
register at the widest integer or floating-point type among the operands
and body results, counting at least eight bits per lane.

For a positive static extent, `chooseReductionVectorTile` applies these rules
in order.

| Condition | Tile choice |
| --- | --- |
| A lane exceeds 32 bits or the capped width is shorter than one register | Largest divisor within the cap |
| The extent fills an integral number of registers | Largest divisor within the cap that also fills whole registers |
| The extent is shorter than a register, a reduced result lacks a single recognized combiner, or the body contains division or remainder | Largest divisor within the cap |
| Otherwise | Round the extent up to a register boundary and limit it to the capped width |

Dynamic extents use the capped width directly. The static divisor checks
do not protect a dynamic tail. Masking the reduction only discards results.
An integer division or remainder in the body still needs a defined, nonzero
divisor in every lane that executes.

An innermost parallel dimension uses the preferred width capped by its
static extent when known.
[Convolution distribution](Strategies/ConvolutionStrategy.cpp) uses exact
divisors for static parallel dimensions and leaves reduction dimensions
untiled.

### Lowering and memory access

[`HexagonVirtualVectorLowering`](../../Transforms/HexagonVirtualVectorLowering.cpp)
replaces inactive lanes of supported one-dimensional masked reductions with
the combiner's identity. The resulting reduction retains its accumulator
and fast-math flags. Floating-point addition uses `-0.0` to preserve signed
zero. Min and max identities must respect `nnan` and `ninf`. The rewrite
leaves `index` reductions masked because the target determines their width.

A [split reduction](../../Transforms/HexagonSplitReduction.cpp) of a sum of
products can produce a `vector.contract` with unit reduction dimensions.
When both inputs match the accumulator's parallel dimensions and element
type, `HexagonVirtualVectorLowering` can replace the contraction with a
vector multiply and add. Masked-off lanes retain the accumulator.

`--iree-hexagon-reassociate-fp-reductions` controls both floating-point
reduction splitting and permission to reassociate horizontal reductions
during LLVM conversion. This option affects the entire backend. A change
can alter rounding and generated code even when tile sizes stay the same.

An HVX masked load can read a full 128-byte register before selecting the
active lanes. The entire read must be mapped. The
[device allocator](../../../../../runtime/hexagon/mem_alloc.c) rounds
each allocation up to a multiple of 128 bytes and adds another 128 bytes.
For other storage, including VTCM and embedded constants, check the mapped
range independently.

See the [tile selection tests](../../../test/codegen/strategy/hexagon_strategy_generic.mlir)
and [mask and contraction tests](../../../test/codegen/transforms/virtual_vector_lowering.mlir).

## Root tile propagation

When a pipeline tiles common parallel dimensions at the root, a fused
operation computes a slice determined by the root's tile.
[`RootFusionBounds`](RootTilePropagation.cpp) determines which bound applies
to a shared dimension.

- A root parallel tile bounds all fused operations sharing that dimension.
- A root reduction tile bounds only producers reachable through the root's
  input operands. Destination operands and consumers do not inherit that bound.
- A dimension absent from the root has no root bound.

For a nonzero bound and a nonzero configured size, an operation that
`HexagonTileToVectorSize` can tile further takes the largest divisor of the
bound within its preferred width. Otherwise the size must equal the bound.
For example, the pass skips `linalg.fill`, so a fused fill must cover the
entire slice. A zero size leaves vector shape inference to the tiled IR.
[Verification](PlanVerification.cpp) checks these constraints independently.

## Decision tracing

In a `dbg` or `opt_dbg` build, use
`--debug-only=iree-hexagon-dispatch-planning` to follow a decision from
analysis through encoding. [`DecisionTrace`](DecisionTrace.cpp) uses stable
operation ordinals to identify the same operation across stages.

In any build, `--iree-hexagon-report-hmx-vtcm` prints the selected HMX tile
and its estimated storage costs. The final resource annotation counts the
lowered allocations, including allocator rounding.
