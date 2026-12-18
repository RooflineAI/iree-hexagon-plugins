# IREE patches

These patches integrate the compiler/runtime plugins and allow IREE to build
as a dependency of this repository. Most address embedding and API exposure.

| Patch | Category | Reason |
| --- | --- | --- |
| [iree_bazel_coverage_for_lit_tests.patch](iree_bazel_coverage_for_lit_tests.patch) | Embedded Bazel build fix | Let `bazel coverage` collect coverage from the tools a lit test runs: `native_test` gets the coverage attributes `cc_test` has, and lit tools and `SharedImpl` pass on their instrumented files. |
| [iree_hal_constant_descriptor_flag.patch](iree_hal_constant_descriptor_flag.patch) | Hexagon codegen support | Add a `Constant` descriptor flag for bindings that every dispatch site binds to an immutable global and only reads, so DMA reads of them may bypass the DSP data cache. |
| [iree_hexagon_arch_recognition.patch](iree_hexagon_arch_recognition.patch) | Hexagon platform support | Add Hexagon architecture recognition to CMake and runtime target-platform definitions so DSP builds are accepted. |
| [iree_hexagon_upstream_driver_unregistered.patch](iree_hexagon_upstream_driver_unregistered.patch) | Hexagon platform support | While upstreaming is in progress: drop upstream's registration of IREE's experimental Hexagon HAL driver, so ours is used instead. Both use the `register_fn` `iree_hal_hexagon_driver_module_register`, and IREE's Bazel extension rejects the duplicate even when the upstream driver is disabled. |
| [iree_isa_genrule_location.patch](iree_isa_genrule_location.patch) | Embedded Bazel build fix | Use action-relative `location` paths for VM ISA generator inputs instead of runfiles-relative `rootpath` paths. |
