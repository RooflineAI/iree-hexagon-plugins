# Transforms

Hexagon passes between strategy selection and LLVM conversion. Ordering is in
[LoweringPipelines.cpp](../Pipelines/LoweringPipelines.cpp); pass contracts are
in [Passes.td](../Passes.td).

## Copies of LLVMCPU passes

These are copies of `Codegen/LLVMCPU/LLVMCPU<Name>.cpp` at IREE `a45adeaa61`,
made to remove CodeGen's dependency on the LLVMCPU backend. Their behaviour,
and the reasons for it, come from upstream.

| file | difference from upstream |
|---|---|
| `HexagonAssignConstantOrdinals.cpp` | none |
| `HexagonCheckIRBeforeLLVMConversion.cpp` | scalable (vscale) allocation bounds and their option removed |
| `HexagonEmitVectorizationRemarks.cpp` | none |
| `HexagonLinkExecutables.cpp` | none |
| `HexagonPeel.cpp` | none |
| `HexagonTile.cpp` | scalable tile sizes removed; Hexagon tiling levels (adds `hmx`) |
| `HexagonTileAndFuseProducerConsumer.cpp` | scalable tile sizes removed; Hexagon tiling levels (adds `hmx`) |
| `HexagonTileToVectorSize.cpp` | fixed-width config interface |
| `HexagonSplitReduction.cpp` | fixed sizes; absent or unusable split size skips |
| `HexagonSynchronizeSymbolVisibility.cpp` | none |
| `HexagonVectorShapeCastLowering.cpp` | none |
| `HexagonVerifyVectorSizeLegality.cpp` | native-vector budget is a pass option, set by `--iree-hexagon-max-allowed-number-of-native-vectors` |
| `HexagonVectorTransposeLowering.cpp` | AVX2 patterns and option removed; AVX-512 16x16 shuffle network removed |
| `HexagonVirtualVectorLowering.cpp` | ARM/RVV/AArch64 policies and ARM i8mm option removed |

The other passes here (HMX, VTCM, DMA, profiler, dispatch resources) were
written for Hexagon.

## Dispatch resources

`HexagonAnnotateDispatchResources.cpp` runs on the variant between the
pre-conversion passes and LLVM conversion (see
[TranslationPipeline.cpp](../Pipelines/TranslationPipeline.cpp)). There, every
allocation and HMX op is final and still visible as such. It records HVX/HMX
use and a VTCM bound on each `hal.executable.export`. The VTCM bound is the
sum of all heap allocations, each at the size the runtime allocates for it,
because `malloc` is served from the VTCM pool too. If the pool rounding in
`plugins/runtime/hexagon/dsp/rt/vtcm_pool.cpp` or hexagon-mlir's
`VTCMAllocation` changes, the pass has to follow.

## Vector math

LLVM has no HVX lowering for a vector `floor`, `ceil`, `trunc`, `roundeven`,
`fma` or `fdiv`, and runs them lane by lane. That is slow, and with more scalar
lanes than registers it also needs a large stack frame.
`HexagonExpandVectorMath.cpp` expands them into ops HVX has. It runs on both
sides of `iree-codegen-math-transform`: before it to take `exp`, after it for
the ops its other polynomial approximations are built from.

| op | f32 expansion | max error (ulp) | with high precision |
|---|---|---|---|
| `floor`, `ceil`, `trunc`, `roundeven` | integer ops on the bits | exact | same |
| `fdiv` | reciprocal by Newton steps | 1.9 | 1.3 |
| `exp` | degree 5 polynomial in qfloat | 2.3 | 1.2 |
| `fma` | multiply and add | two roundings | same |

The errors were measured on a v79 device over random inputs, for results in the
normal range. `--iree-hexagon-high-precision-vector-math` spends more
instructions on `exp` and, for operands and results between about 2^-102 and
2^126, on `fdiv`. It needs v79.

- f16 `fdiv`, `exp` and `fma` go through f32. `fdiv` and `exp` stay within 0.52
  ulp, so the option does not change them.
- `fdiv` is exact for a divisor that is a power of two, but not for every exact
  quotient: `floor(a / b)` can be one too low when `b` divides `a`. f16 `fdiv`
  may lose the sign of a zero.
- `exp` flushes results below the normal range to zero.
- Vectors of less than half an HVX register stay on the scalar core, where the
  expansions would only add ops.

## Unused ukernel handling

`HexagonTileAndFuseProducerConsumer.cpp` still treats
`iree_codegen.ukernel.generic` ops as tiling anchors, as LLVMCPU does, and
`test/codegen/transforms/tile*.mlir` keep the matching upstream cases. Nothing
in the Hexagon pipelines creates these ops, because the Hexagon pipelines never
used the LLVMCPU ukernel lowering passes. This handling may be reworked or
removed in the future. The HMX runtime kernels in
`plugins/runtime/hexagon/dsp/ukernel/hmx` are not affected. They are not IREE
ukernels: HMX lowering calls them as `hal.import.static` runtime functions.

## Shape-cast and transpose lowering

`HexagonVectorShapeCastLowering.cpp` and `HexagonVectorTransposeLowering.cpp`
only apply upstream MLIR pattern sets. Neither pass encodes Hexagon policy yet;
they are where Hexagon-specific lowerings of these ops belong.

Transposes become a single 1D `vector.shuffle`, which leaves the whole
permutation to LLVM's HVX shuffle selection. If profiling shows the generic
shuffle lowers poorly, HVX transpose networks built on `vshuff`/`vdeal` would go
in this pass, sized for HVX registers. Currently, HMX's 32x32 tile layouts are
produced by the HMX conversion, not by `vector.transpose`.

Shape casts use the upstream lowering unchanged. Hexagon-specific cancellations,
or reshapes that stay within HVX register boundaries, could also be considered
to improve performance.
