# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shared helpers for submodule initialization.

IREE vendors its own copies of llvm-project, stablehlo, and torch-mlir. This
repo supersedes all three with its own top-level third-party/ copies:

  - llvm-raw and torch-mlir-raw are created in MODULE.bazel from
    third-party/{llvm-project,torch-mlir} and fed to IREE's module extension
    via inject_repo().
  - stablehlo is repointed at third-party/stablehlo by the IREE fork's
    "Configure LLVM, torch-mlir and StableHLO from injected sources" commit.

IREE's *other* submodules (googletest, flatcc, benchmark, spirv_cross,
vulkan_headers, webgpu-headers, tracy, musl, hip-build-deps,
hsa-runtime-headers) are still resolved out of IREE's own checkout, so those do
need to be initialized.
"""

import re
import subprocess
from pathlib import Path

SM_EXCLUDE_PATTERN = re.compile(r"third_party/(llvm-project|torch-mlir|stablehlo)")


def iree_submodule_paths(iree_dir: Path) -> list[str]:
    """List paths of IREE's submodules, minus the excluded three.

    Read from IREE's .gitmodules rather than `git submodule status`, which
    refuses to run once the excluded three are symlinks (git >= 2.50), i.e. on
    every run after the first. None of the remaining submodules has nested
    submodules of its own.

    `git config --get-regexp` lines look like "submodule.<name>.path <path>".
    """
    result = subprocess.run(
        ["git", "config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$"],
        cwd=iree_dir,
        check=True,
        text=True,
        capture_output=True,
    )
    paths = []
    for line in result.stdout.splitlines():
        path = line.split(maxsplit=1)[1]
        if SM_EXCLUDE_PATTERN.search(path):
            continue
        paths.append(path)
    return paths
