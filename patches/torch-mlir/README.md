# torch-mlir patches

Applied to the `third-party/torch-mlir` working tree by
[`apply_submodule_patches.sh`](../../build_tools/apply_submodule_patches.sh).
Bazel and CMake both build IREE's torch input conversion from that checkout.

| Patch | Category | Reason |
| --- | --- | --- |
| [native_layer_norm_acc_type.patch](native_layer_norm_acc_type.patch) | Wrong results | `DecomposeAtenNativeLayerNormOp` computed mean, variance and normalization in the input dtype. PyTorch's f16/bf16 kernels accumulate in f32 and round once. In f16 the sum behind `mean(x)` overflows (a 1024-wide row of values around 100 sums to ~100k > 65504), so the whole row became NaN; Qwen3-VL's vision tower was 100% (relative L2) off. The patch computes in `getDefaultAccType` (f32 for f16/bf16) and rounds once at the end, as `DecomposeAtenInstanceNormOp` already does. f32 inputs decompose as before. Updates `native_layer_norm_mixed_dtypes` in `decompose-complex-ops.mlir`. **Upstream it.** |
| [index_tensor_bool_mask.patch](index_tensor_bool_mask.patch) | Compile failure | `x[mask]` with a bool mask (e.g. Qwen3-VL's deepstack `h[visual_pos_masks, :] += x`). The `index_put` decomposition expands a bool mask into integer indices through `aten.nonzero` (#4702), but `DecomposeAtenIndexTensorOp` passed the mask to `index.Tensor_hacked_twin` as if it held indices, which failed with `arith.cmpi` on `i1` vs `i64`. The patch moves the expansion into a helper shared by both patterns. For `index.Tensor`, a rank-k mask first flattens the k input dimensions it covers, so it becomes one index tensor: k index tensors of the same dynamic length are "overlapping dynamic dims", which TorchToLinalg rejects. Adds two tests to `decompose-complex-ops.mlir`. **Upstream it.** |

`decompose-complex-ops.mlir` cannot run here (no `torch-mlir-opt` target); it
passes with `iree-opt --split-input-file
--pass-pipeline='builtin.module(func.func(torch-decompose-complex-ops))'`
piped into `FileCheck`. The plugin's lit suite covers both patches in
[`dependencies/torch-mlir/torch_decompose_complex_ops.mlir`](../../plugins/compiler/hexagon/test/dependencies/torch-mlir/torch_decompose_complex_ops.mlir).
