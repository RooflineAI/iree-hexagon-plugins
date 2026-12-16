#!/bin/bash
# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Builds IREE compiler and related tools for host and IREE runtime for
# Android arm64, including Hexagon parts for Hexagon runtime.
#
# Usage: build_tools/cmake/build_and_package.sh [output-dir]
#
# Requires: a Ninja + a clang-19 toolchain on PATH, ANDROID_NDK_HOME set to
# the NDK described in README.md, and network access (the Hexagon SDK and
# HexKL are downloaded below).

set -xeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IREE_SRC="${REPO_ROOT}/third-party/iree"
LLVM_SRC="${REPO_ROOT}/third-party/llvm-project"
BUILD_ROOT="${REPO_ROOT}/build"
mkdir -p "${BUILD_ROOT}"
# Zip staging directories live in tmp/ in the worktree (git-ignored), not in /tmp.
STAGING_ROOT="${REPO_ROOT}/tmp"
mkdir -p "${STAGING_ROOT}"
OUT_DIR="$(realpath "${1:-${REPO_ROOT}/build-artifacts-cmake}")"
mkdir -p "${OUT_DIR}"
# Test helpers (limit_lifetime, iree-dump-replay) that are not part of the packages in
# OUT_DIR, uploaded as a separate CI artifact.
TEST_OUT_DIR="$(realpath "${2:-${REPO_ROOT}/test-tools-cmake}")"

export PATH="/usr/lib/llvm-19/bin:$PATH"

export IREE_HEXAGON_PLUGINS_ROOT="${REPO_ROOT}"

# --- Hexagon SDK: fetch and extract ----------------------------------------
export HEXAGON_SDK_ROOT="${BUILD_ROOT}/hexagon-sdk"
if [[ ! -d "${HEXAGON_SDK_ROOT}" ]]; then
  _hexagon_sdk_url="https://github.com/snapdragon-toolchain/hexagon-sdk/releases/download/v6.4.0.2/hexagon-sdk-v6.4.0.2-amd64-lnx.tar.xz"
  _hexagon_sdk_sha256="b4a57a774795cf12da19a777a5d306e970905bf9758a4c4765e5e4593428ae0b"
  _hexagon_sdk_tmp="${STAGING_ROOT}/hexagon-sdk-download"
  rm -rf "${_hexagon_sdk_tmp}"
  mkdir -p "${_hexagon_sdk_tmp}"
  curl -sL "${_hexagon_sdk_url}" -o "${_hexagon_sdk_tmp}/sdk.tar.xz"
  echo "${_hexagon_sdk_sha256}  ${_hexagon_sdk_tmp}/sdk.tar.xz" | sha256sum -c -
  mkdir -p "${_hexagon_sdk_tmp}/extracted"
  # The archive has a single top-level "6.4.0.2/" directory; strip it so
  # HEXAGON_SDK_ROOT ends up pointing directly at the SDK contents.
  tar -xf "${_hexagon_sdk_tmp}/sdk.tar.xz" -C "${_hexagon_sdk_tmp}/extracted" --strip-components=1
  mv "${_hexagon_sdk_tmp}/extracted" "${HEXAGON_SDK_ROOT}"
  rm -rf "${_hexagon_sdk_tmp}"
fi

# --- HexKL: fetch and extract -----------------------------------------------
export HEXKL_ROOT="${BUILD_ROOT}/hexkl"
if [[ ! -d "${HEXKL_ROOT}" ]]; then
  _hexkl_outer_zip="Hexagon_KL.Core.1.0.0.Linux-Any.zip"
  _hexkl_inner_zip="hexkl-1.0.0-beta1-6.4.0.0.zip"
  _hexkl_inner_zip_sha256="409add79ec895e8eb8062e3fc2bb9d74d548e5288fde729cc5d3376f0437dfd9"
  _hexkl_tmp="${STAGING_ROOT}/hexkl-download"
  rm -rf "${_hexkl_tmp}"
  mkdir -p "${_hexkl_tmp}"
  curl -sL "https://softwarecenter.qualcomm.com/api/download/software/tools/Hexagon_KL/Linux/1.0.0/${_hexkl_outer_zip}" \
    -o "${_hexkl_tmp}/outer.zip"
  mkdir -p "${_hexkl_tmp}/extracted"
  unzip -q "${_hexkl_tmp}/outer.zip" -d "${_hexkl_tmp}/extracted"
  if [[ -f "${_hexkl_tmp}/extracted/${_hexkl_inner_zip}" ]]; then
    _hexkl_inner_zip_path="${_hexkl_tmp}/extracted/${_hexkl_inner_zip}"
  else
    _hexkl_inner_zip_path="${_hexkl_tmp}/extracted/Hexagon_KL.Core.1.0.0.Linux-Any/${_hexkl_inner_zip}"
  fi
  echo "${_hexkl_inner_zip_sha256}  ${_hexkl_inner_zip_path}" | sha256sum -c -
  unzip -q "${_hexkl_inner_zip_path}" -d "${_hexkl_tmp}/extracted"
  if [[ ! -d "${_hexkl_tmp}/extracted/hexkl_addon" \
        && -d "${_hexkl_tmp}/extracted/hexkl-1.0.0-beta1-6.4.0.0/hexkl_addon" ]]; then
    # Relative target, so the link stays valid when the directory is moved.
    ln -s "hexkl-1.0.0-beta1-6.4.0.0/hexkl_addon" \
      "${_hexkl_tmp}/extracted/hexkl_addon"
  fi
  mv "${_hexkl_tmp}/extracted" "${HEXKL_ROOT}"
  rm -rf "${_hexkl_tmp}"
fi

# --- Compiler settings ------------------------------------------------------
CC=/usr/lib/llvm-19/bin/clang
CXX=/usr/lib/llvm-19/bin/clang++

COMMON_FLAGS=(
  -G Ninja
  -DIREE_CMAKE_PLUGIN_PATHS="${REPO_ROOT}/plugins"
)

HOST_COMPILER_FLAGS=(
  -DCMAKE_C_COMPILER="$CC"
  -DCMAKE_CXX_COMPILER="$CXX"
)

# --- lld (its own, unrelated LLVM CMake build) -----------------------------
cmake -S "${LLVM_SRC}/llvm" -B "${BUILD_ROOT}/llvm" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS=lld \
  -DCMAKE_C_COMPILER="$CC" \
  -DCMAKE_CXX_COMPILER="$CXX"
cmake --build "${BUILD_ROOT}/llvm" --target lld -- -k 0

# --- Host compiler package: bin/ and lib/ staging directory, zipped below. --
# The tools find libIREECompiler.so through the rpath $ORIGIN/../lib.
COMPILER_PKG_NAME=hexagon_compiler_x86_64_linux
COMPILER_PKG_DIR="${STAGING_ROOT}/${COMPILER_PKG_NAME}"
rm -rf "${COMPILER_PKG_DIR}"
mkdir -p "${COMPILER_PKG_DIR}/bin" "${COMPILER_PKG_DIR}/lib"
cp "${BUILD_ROOT}/llvm/bin/ld.lld" "${COMPILER_PKG_DIR}/bin/"

# --- host tree: iree-compile, iree-opt, ... (+ the Hexagon compiler plugin)
# Explicitly turn on the Hexagon LLVM backend (off by default).
# IREE's nested LLVM, StableHLO, and torch-mlir paths are symlinks to this
# repo's matching top-level submodules, so git still reports those nested
# gitlinks as uninitialized even though their sources are available.
cmake -S "${IREE_SRC}" -B "${BUILD_ROOT}/host" \
  "${COMMON_FLAGS[@]}" \
  "${HOST_COMPILER_FLAGS[@]}" \
  -DLLVM_TARGETS_TO_BUILD=Hexagon \
  -DIREE_BUILD_COMPILER=ON \
  -DIREE_BUILD_TESTS=ON \
  -DIREE_ERROR_ON_MISSING_SUBMODULES=OFF \
  -DIREE_LINK_COMPILER_SHARED_LIBRARY=ON \
  '-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,'"'"'$ORIGIN/../lib'"'"
cmake --build "${BUILD_ROOT}/host" --target \
  iree-compile iree-opt iree-dump-module iree-dump-parameters iree-encode-parameters \
  iree_hexagon_plugins_plugins_compiler_hexagon_CodeGen_IR_HmxKernelContractsTest \
  iree_hexagon_plugins_tools_iree-run-vlm \
  iree_hexagon_plugins_plugins_runtime_hexagon_test_{bindings,command_buffer,cmd_{barrier,copy,dispatch,fill}}_serialize_test \
  -- -k 0
HOST_BIN_DIR="${BUILD_ROOT}/host/tools"
for TOOL in iree-compile iree-opt iree-dump-module iree-dump-parameters iree-encode-parameters; do
  cp "${HOST_BIN_DIR}/${TOOL}" "${COMPILER_PKG_DIR}/bin/"
done
# This repo's iree-run-vlm, for the integration tests: preprocesses a VLM's
# images for the reference.
mapfile -t HOST_IREE_RUN_VLM < <(find "${BUILD_ROOT}/host" -type f -name iree-run-vlm -path '*/tools/*')
if (( ${#HOST_IREE_RUN_VLM[@]} != 1 )); then
  echo "expected exactly one host iree-run-vlm, found: ${HOST_IREE_RUN_VLM[*]:-none}" >&2
  exit 1
fi
cp "${HOST_IREE_RUN_VLM[0]}" "${COMPILER_PKG_DIR}/bin/"
mapfile -t COMPILER_LIBS < <(find "${BUILD_ROOT}/host" -name libIREECompiler.so)
if (( ${#COMPILER_LIBS[@]} != 1 )); then
  echo "expected exactly one libIREECompiler.so, found: ${COMPILER_LIBS[*]:-none}" >&2
  exit 1
fi
cp "${COMPILER_LIBS[0]}" "${COMPILER_PKG_DIR}/lib/"
# Fail loudly if a tool would not find the library after unpacking.
for TOOL in "${COMPILER_PKG_DIR}"/bin/iree-compile "${COMPILER_PKG_DIR}"/bin/iree-opt; do
  readelf -d "${TOOL}" | grep -E 'Library (run)?path' | grep -qF '$ORIGIN/../lib' \
    || { echo "${TOOL} lacks the \$ORIGIN/../lib rpath" >&2; exit 1; }
done
(cd "${COMPILER_PKG_DIR}" && zip -r "${OUT_DIR}/${COMPILER_PKG_NAME}.zip" bin lib)
rm -rf "${COMPILER_PKG_DIR}"

# --- Hexagon-DSP tree: the DSP-side skeleton .so ---------------------------
build_tree() {
  local build_dir="$1"
  local tracy="$2"
  local target="$3"
  local extra_flags=("${@:4}")
  if [[ "${tracy}" == "1" ]]; then
    extra_flags+=(-DIREE_ENABLE_RUNTIME_TRACING=ON -DIREE_TRACING_PROVIDER=tracy)
  fi
  cmake -S "${IREE_SRC}" -B "${build_dir}" \
    "${COMMON_FLAGS[@]}" \
    "${extra_flags[@]}"
  cmake --build "${build_dir}" --target "${target}" -- -k 0
}
build_dsp_tree() {
  local build_dir="$1"
  local tracy="$2"
  # The toolchain sets CMAKE_SHARED_LINKER_FLAGS_INIT, which only seeds a new
  # cache. Clear its derived cache entry so existing build trees also pick up
  # toolchain changes instead of retaining stale global runtime libraries.
  build_tree "$build_dir" "$tracy" \
    iree_hexagon_plugins_plugins_runtime_hexagon_dsp_hexagon_dsp_skel \
    -U CMAKE_SHARED_LINKER_FLAGS \
    -DCMAKE_TOOLCHAIN_FILE="${REPO_ROOT}/cmake/HexagonToolchain.cmake" \
    -DIREE_BUILD_COMPILER=OFF \
    -DIREE_BUILD_TESTS=ON \
    -DIREE_BUILD_SAMPLES=OFF
  # Simulator tests are host-side CTest commands over shared modules built by
  # this DSP cross-build. Build all registered modules before invoking CTest;
  # they are TESTONLY and therefore not part of the default target.
  cmake --build "${build_dir}" --target iree_hexagon_sim_test_modules -- -k 0
  ctest --test-dir "${build_dir}" --output-on-failure -L test-type=hexagon-sim
}
build_dsp_tree "${BUILD_ROOT}/dsp" 0
build_dsp_tree "${BUILD_ROOT}/dsp-tracy" 1
DSP_SKEL_SO="${BUILD_ROOT}/dsp/runtime/plugins/iree_hexagon_plugins/plugins/runtime/hexagon/dsp/libhexagon_dsp_skel.so"
DSP_SKEL_SO_TRACY="${BUILD_ROOT}/dsp-tracy/runtime/plugins/iree_hexagon_plugins/plugins/runtime/hexagon/dsp/libhexagon_dsp_skel.so"
ls -l "$DSP_SKEL_SO" "$DSP_SKEL_SO_TRACY"

# --- Android tree(s): the ARM side of the Hexagon HAL driver ---------------
build_android_tree() {
  local build_dir="$1"
  local tracy="$2"
  # Build the default `all` target rather than naming iree-run-module/
  # iree-benchmark-module/limit_lifetime explicitly, for the same
  # name-mangling reason as the DSP tree above (limit_lifetime is one of our
  # own plugin targets); IREE_BUILD_COMPILER=OFF and IREE_BUILD_TESTS=OFF
  # already keep this configure's `all` scoped to just the runtime tools and
  # the Hexagon HAL driver / device tools.
  build_tree "$build_dir" "$tracy" \
    all \
    -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-28 \
    -DIREE_HOST_BIN_DIR="${HOST_BIN_DIR}" \
    -DIREE_BUILD_COMPILER=OFF \
    -DIREE_BUILD_TESTS=OFF \
    -DIREE_BUILD_SAMPLES=OFF \
    -DIREE_HEXAGON_ANDROID_BUILD=ON \
    -DIREE_EXTERNAL_HAL_DRIVERS=hexagon_plugins
}
build_android_tree "${BUILD_ROOT}/android" 0
build_android_tree "${BUILD_ROOT}/android-tracy" 1

# --- Android tracy-capture and tracy-csvexport, for the Tracy runtime package
# (see build_tools/cmake/tracy_tools/CMakeLists.txt) --------------------------
TRACY_TOOLS_BUILD_DIR="${BUILD_ROOT}/android-tracy-tools"
cmake -S "${REPO_ROOT}/build_tools/cmake/tracy_tools" -B "${TRACY_TOOLS_BUILD_DIR}" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28
cmake --build "${TRACY_TOOLS_BUILD_DIR}" --target tracy-capture tracy-csvexport -- -k 0

# --- Package the same zip layout as plugins/runtime/hexagon/BUILD.bazel's
# pkg_files/pkg_zip and integration_tests/device/tools/BUILD.bazel's --------
LIBCXX_SHARED="$(find "${ANDROID_NDK_HOME}/toolchains/llvm/prebuilt" \
  -path '*aarch64-linux-android/libc++_shared.so' | head -n1)"

package_zip() {
  local zip_path="$1"; shift
  local staging
  staging="${STAGING_ROOT}/$(basename "${zip_path}" .zip)"
  rm -rf "${staging}"
  mkdir -p "${staging}"
  while [[ $# -gt 0 ]]; do
    local dest="$1" src="$2"; shift 2
    mkdir -p "${staging}/$(dirname "${dest}")"
    cp "${src}" "${staging}/${dest}"
  done
  (cd "${staging}" && zip -r "${zip_path}" .)
  rm -rf "${staging}"
}

# This repo's own tools/ (iree-run-llm, iree-run-vlm), built as part of the
# `all` target.
PLUGIN_TOOLS_DIR=runtime/plugins/iree_hexagon_plugins/tools

package_zip "${OUT_DIR}/hexagon_runtime_aarch64_android.zip" \
  "bin/iree-run-module" "${BUILD_ROOT}/android/tools/iree-run-module" \
  "bin/iree-benchmark-module" "${BUILD_ROOT}/android/tools/iree-benchmark-module" \
  "bin/iree-run-replay" "${BUILD_ROOT}/android/tools/iree-run-replay" \
  "bin/iree-benchmark-replay" "${BUILD_ROOT}/android/tools/iree-benchmark-replay" \
  "bin/iree-run-llm" "${BUILD_ROOT}/android/${PLUGIN_TOOLS_DIR}/iree-run-llm" \
  "bin/iree-run-vlm" "${BUILD_ROOT}/android/${PLUGIN_TOOLS_DIR}/iree-run-vlm" \
  "lib/libc++_shared.so" "${LIBCXX_SHARED}" \
  "lib/hexagon/libhexagon_dsp_skel.so" "${DSP_SKEL_SO}"

package_zip "${OUT_DIR}/hexagon_runtime_aarch64_android_tracy.zip" \
  "bin/iree-run-module" "${BUILD_ROOT}/android-tracy/tools/iree-run-module" \
  "bin/iree-benchmark-module" "${BUILD_ROOT}/android-tracy/tools/iree-benchmark-module" \
  "bin/iree-run-replay" "${BUILD_ROOT}/android-tracy/tools/iree-run-replay" \
  "bin/iree-benchmark-replay" "${BUILD_ROOT}/android-tracy/tools/iree-benchmark-replay" \
  "bin/iree-run-llm" "${BUILD_ROOT}/android-tracy/${PLUGIN_TOOLS_DIR}/iree-run-llm" \
  "bin/iree-run-vlm" "${BUILD_ROOT}/android-tracy/${PLUGIN_TOOLS_DIR}/iree-run-vlm" \
  "lib/libc++_shared.so" "${LIBCXX_SHARED}" \
  "lib/hexagon/libhexagon_dsp_skel.so" "${DSP_SKEL_SO_TRACY}" \
  "bin/tracy-capture" "${TRACY_TOOLS_BUILD_DIR}/tracy-capture" \
  "bin/tracy-csvexport" "${TRACY_TOOLS_BUILD_DIR}/tracy-csvexport"

mkdir -p "${TEST_OUT_DIR}"
package_zip "${TEST_OUT_DIR}/device_tools_aarch64_android.zip" \
  "bin/limit_lifetime" "$(find "${BUILD_ROOT}/android" -name limit_lifetime -type f | head -n1)" \
  "bin/iree-dump-replay" "${BUILD_ROOT}/android/tools/iree-dump-replay"

# --- Licenses and git revision ----------------------------------------------
cp "${IREE_SRC}/LICENSE" "${OUT_DIR}/LICENSE.txt"
cp "${HEXKL_ROOT}/hexkl_addon/LICENSE.txt" "${OUT_DIR}/HEXKL_LICENSE.txt"
git -C "${REPO_ROOT}" rev-list -1 HEAD >"${OUT_DIR}/git-hash.txt"

# --- Unit Tests - not including integration tests, which need a device
ctest --test-dir "${BUILD_ROOT}/host" --output-on-failure -R iree_hexagon_plugins
