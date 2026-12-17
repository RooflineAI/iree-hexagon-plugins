# LLVM patches

Applied to the `third-party/llvm-project` working tree by
[`apply_submodule_patches.sh`](../../build_tools/apply_submodule_patches.sh).

| Patch | Category | Reason |
| --- | --- | --- |
| [hexagon_qfp_spill_conversions.patch](hexagon_qfp_spill_conversions.patch) | Wrong results | `HexagonPostRAHandleQFP` converts HVX qfloat values around spills and refills, and got two cases wrong: it restored a qf32 operand of a subtraction as qf16, and it converted a register again after a conversion had already overwritten it. The results are silently wrong, often an infinity or a NaN. Random programs show both on a v79 device. Adds a test for each, `qfp-refill-sub-width.mir` and `qfp-self-overwriting-convert.mir`. **Upstream it.** |

A third case is not fixed: a qfloat value that reaches its spill through a
loop's phi is stored unconverted. The plugin avoids it by turning LLVM's qfloat
optimizer off (`disableQFloatOptimizer` in
[`HexagonLLVMTarget.cpp`](../../plugins/compiler/hexagon/Target/HexagonLLVMTarget.cpp)).
That alone is not enough: the two cases above also occur without the optimizer.

The plugin's lit suite covers the second case in
[`target/qfloat_spills.mlir`](../../plugins/compiler/hexagon/test/target/qfloat_spills.mlir).
