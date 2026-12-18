# LLVM patches

Applied to the `third-party/llvm-project` working tree by
[`apply_submodule_patches.sh`](../../build_tools/apply_submodule_patches.sh).

| Patch | Category | Reason |
| --- | --- | --- |
| [hexagon_qfp_spill_conversions.patch](hexagon_qfp_spill_conversions.patch) | Wrong results | `HexagonPostRAHandleQFP` converts HVX qfloat values around spills and refills, and got two cases wrong: it restored a qf32 operand of a subtraction as qf16, and it converted a register again after a conversion had already overwritten it, including one half of a register pair. The results are silently wrong, often an infinity or a NaN. Random programs show both on a v79 device. Tests: `qfp-refill-sub-width.mir` for the first case; `qfp-self-overwriting-convert.mir` and `qfp-self-overwriting-convert-spill.ll`, which starts from IR, for the second. Upstream issues: [#254191](https://github.com/llvm/llvm-project/issues/254191), [#254192](https://github.com/llvm/llvm-project/issues/254192). |

A third case is not fixed: a qfloat value that reaches its spill through a
loop's phi is stored unconverted
([#254193](https://github.com/llvm/llvm-project/issues/254193)). The plugin
avoids it by turning LLVM's qfloat optimizer off (`disableQFloatOptimizer` in
[`HexagonLLVMTarget.cpp`](../../plugins/compiler/hexagon/Target/HexagonLLVMTarget.cpp)).
That alone is not enough: the two cases above also occur without the optimizer.
