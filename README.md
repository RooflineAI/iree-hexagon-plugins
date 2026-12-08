# IREE Hexagon Plugin

[![build](https://github.com/RooflineAI/iree-hexagon-plugins/actions/workflows/build.yml/badge.svg?branch=main&event=push)](https://github.com/RooflineAI/iree-hexagon-plugins/actions/workflows/build.yml?query=branch%3Amain+event%3Apush)

[![The status of the important models on main](https://raw.githubusercontent.com/RooflineAI/iree-hexagon-plugins/ci-status/models.svg)](https://github.com/RooflineAI/iree-hexagon-plugins/tree/ci-status)

The status of the important models in the latest CI run on main: whether they
compile, run on the phone and match the reference (see `marks` in
[integration_tests/README.md](integration_tests/README.md#marks)).

This repo contains experimental IREE compiler and runtime plugins for targeting
the Qualcomm Hexagon NPU. It serves as a temporary staging area for the
prototype code that is intended to be upstreamed into the experimental folder
of the main IREE repo `https://github.com/iree-org/iree/`.

## Submodules

The `third-party/iree` submodule needs a handful of patches applied to its
working tree for the Bazel build to work (see `patches/iree/` - one `.patch`
file per topic/issue). They address current limitations of upstream IREE being
used as a submodule (those need to be fixed upstream).

`third-party/hexagon-mlir` is pinned to the commit tagged
`iree-hexagon-integrate-YYYYMMDD` of
[iree-org/hexagon-mlir](https://github.com/iree-org/hexagon-mlir). Ir mirrors upstream
[qualcomm/hexagon-mlir](https://github.com/qualcomm/hexagon-mlir) and add the changes this repo needs on top of it. The fork's `main` is not used, similar to
the scheme IREE uses for its LLVM fork

After cloning, initialize the required submodules and apply the patches used by
the Bazel build with:

```sh
build_tools/update_submodules.py
```

Run the helper again after a submodule pin changes. It is safe to re-run when
the submodules and patches are already up to date. IREE's nested LLVM,
StableHLO, and torch-mlir paths are linked to this repository's matching
top-level submodules so that both Bazel and CMake share the same source
checkouts.

## Dependencies

### Runtime

The runtime build needs Android NDK 28.2.13676358 to be installed:

```sh
NDK_VERSION=r28c
NDK_FOLDER=28.2.13676358
NDK_ZIP="android-ndk-${NDK_VERSION}-linux.zip"
NDK_SHA256="dfb20d396df28ca02a8c708314b814a4d961dc9074f9a161932746f815aa552f"
wget https://dl.google.com/android/repository/${NDK_ZIP} -O /tmp/ndk.zip
echo "${NDK_SHA256} /tmp/ndk.zip" | sha256sum -c -
sudo unzip -q /tmp/ndk.zip -d /opt
sudo mkdir -p /opt/android-sdk/ndk
sudo mv "/opt/android-ndk-${NDK_VERSION}" "/opt/android-sdk/ndk/${NDK_FOLDER}"
```

## Configuring

This is the same configuration that `build_tools/bazel/build_and_package.sh`
writes. The hermetic clang toolchain (`mlinux`) needs no system compiler, and
the rpath lets the host tools find `libIREECompiler.so` in a `lib/` directory
next to their `bin/` directory. `--incompatible_strict_action_env` runs actions
with a fixed `PATH` instead of the shell's, so a changed environment does not
invalidate the build cache.

```sh
cat - >configured.bazelrc << 'EOF'
build --config=generic_clang
build --config=mlinux
build --linkopt=-Wl,-rpath,$ORIGIN/../lib
build --incompatible_strict_action_env
EOF
```

## Building with Bazel

### Compiler

The compiler part is built for the host:

```sh
bazel build @iree//tools:iree-compile
```

`iree-compile` is linked dynamically against `libIREECompiler.so`. With the
configuration above it finds the library through the rpath once it is packaged
(see below), and within the checkout through Bazel's own runfiles paths.

### Packaging

`build_tools/bazel/build_and_package.sh` builds everything and collects the
results in `build-artifacts-bazel/`. The host tools (`iree-compile`, `iree-opt`,
`ld.lld`, ...) and `libIREECompiler.so` are packaged as
`hexagon_compiler_x86_64_linux.zip`, with the tools in `bin/` and the library in
`lib/`. The tools locate the library through the rpath `$ORIGIN/../lib`, which
the script sets, so the unpacked directory can be moved anywhere. The runtime
ZIP files are placed next to it. The device-tools ZIP (`limit_lifetime`) used by
the integration tests is not part of that directory, which is what gets
released: it is collected in `test-tools-bazel/`. Staging directories are
created in the git-ignored `tmp/` directory of the checkout.

### Runtime

The runtime is built for Android on AArch64 plus Hexagon and is packaged as a
ZIP file for deployment to the Android device:

```sh
bazel build //plugins/runtime/hexagon:hexagon_runtime_aarch64_android
```

A variant including tracing can be built using:

```sh
bazel build //plugins/runtime/hexagon:hexagon_runtime_aarch64_android_tracy
```

### Development tooling

Generate a compilation database for clangd and other C/C++ tooling with:

```sh
bazel run //:refresh_compile_commands
```

Install and run the formatting and linting hooks with:

```sh
uv tool install pre-commit
uvx pre-commit install
uvx pre-commit run --all-files --show-diff-on-failure
```

## Building with Cmake and Ninja

Compiling using cmake and ninja need multiple steps to build the host tools,
because some come from LLVM directly and some from IREE repo. Building the
runtime needs to happen as a cross-build to Android arm64 plus a cross-build
of the DSP side parts to Hexagon. The following script contains the commands
to build the host tools from compilation and the runtime:

```sh
export ANDROID_NDK_HOME="/opt/android-sdk/ndk/${NDK_FOLDER}"
build_tools/cmake/build_and_package.sh
```

The results are placed in `build-artifacts-cmake/`, using the same layout as
the Bazel packaging above: `hexagon_compiler_x86_64_linux.zip` with `bin/`
and `lib/`, plus the runtime ZIP files. The device-tools ZIP is placed in
`test-tools-cmake/`.

### All in a One

There is also a script that performs all steps required after just having cloned
the repo:

```sh
build_tools/cmake/all_in_one.sh
```

## Examples

[`examples/`](examples/) walks through compiling a small matmul and an attention layer
for Hexagon and running them on an android device with Hexagon.
