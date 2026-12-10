# IREE patches

These patches integrate the compiler/runtime plugins and allow IREE to build
as a dependency of this repository. Most address embedding and API exposure.

| Patch | Category | Reason |
| --- | --- | --- |
| [iree_refine_blocking_reshapes.patch](iree_refine_blocking_reshapes.patch) | Upstream fix ([iree-org/iree#25394](https://github.com/iree-org/iree/pull/25394), `f8f2156`) | Refine compatible static collapse/expand pairs so elementwise consumers can fuse with their producers, including the f16 cast on packed projections. Includes bounded index remainder folding and the upstream reshape propagation switch. Drop after the IREE pin includes the change. |
| [iree_extensions_embedded_paths.patch](iree_extensions_embedded_paths.patch) | Shared dependency integration | Configure LLVM and torch-mlir in IREE's extension from injected sources, enable the Hexagon backend and point StableHLO at the shared top-level checkout. Works with the ownership patch below. |
| [iree_hal_constant_descriptor_flag.patch](iree_hal_constant_descriptor_flag.patch) | Hexagon codegen support | Add a `Constant` descriptor flag for bindings that every dispatch site binds to an immutable global and only reads, so DMA reads of them may bypass the DSP data cache. |
| [iree_hexagon_arch_recognition.patch](iree_hexagon_arch_recognition.patch) | Hexagon platform support | Add Hexagon architecture recognition to CMake and runtime target-platform definitions so DSP builds are accepted. |
| [iree_hexagon_upstream_driver_unregistered.patch](iree_hexagon_upstream_driver_unregistered.patch) | Hexagon platform support | While upstreaming is in progress: drop upstream's registration of IREE's experimental Hexagon HAL driver, so ours is used instead. Both use the `register_fn` `iree_hal_hexagon_driver_module_register`, and IREE's Bazel extension rejects the duplicate even when the upstream driver is disabled. |
| [iree_isa_genrule_location.patch](iree_isa_genrule_location.patch) | Embedded Bazel build fix | Use action-relative `location` paths for VM ISA generator inputs instead of runfiles-relative `rootpath` paths. |
| [iree_llvm_project_extension_owned.patch](iree_llvm_project_extension_owned.patch) | Shared dependency integration | Import configured LLVM/torch-mlir repositories from the extension instead of creating module-private copies; IREE and the plugin then link against the same instance. |
| [iree_tokenizer_normalizer_bounds.patch](iree_tokenizer_normalizer_bounds.patch) | Upstream backport | Tokenizer normalizers no longer read past their input on malformed or split UTF-8. Backport of [iree-org/iree#25455](https://github.com/iree-org/iree/pull/25455); drop once it is in the pinned IREE. |
| [iree_tokenizer_sequence_double_free.patch](iree_tokenizer_sequence_double_free.patch) | Upstream backport | Fix double frees when loading a tokenizer fails (Sequence normalizer/decoder, Split segmenter). Backport of [iree-org/iree#25457](https://github.com/iree-org/iree/pull/25457); drop once it is in the pinned IREE. Depends on the normalizer bounds patch above (shared context in `normalizer/sequence*`), so its filename must sort after it. |
