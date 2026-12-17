# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Runtime coverage profiles on the device (--coverage-dir).

The coverage runtime package
(`//plugins/runtime/hexagon:hexagon_runtime_aarch64_android_coverage`) writes
its profiles into one directory on the device: `dsp.profraw` from the DSP skel
and `arm-<pid>.profraw` from each ARM process (see
plugins/runtime/hexagon/coverage.bzl). Each test starts with that directory
deleted and ends by pulling it, so every test gets its own profiles. A release
runtime writes nothing, and its tests run as usual.
"""

from __future__ import annotations

import shlex
from pathlib import Path

from integration_tests.device import adb

# Keep in sync with DEVICE_COVERAGE_DIR in plugins/runtime/hexagon/coverage.bzl.
DEVICE_DIR = "/data/local/tmp/hexagon_coverage"


def clear() -> None:
    """Delete the profiles, so the next test starts from nothing."""
    adb.shell(f"rm -rf {shlex.quote(DEVICE_DIR)}")


def pull(local_dir: Path) -> bool:
    """Copy the profiles into local_dir. Returns False if there are none, e.g.
    after a test on a runtime without coverage."""
    exit_code, listing = adb.shell_exit_code(
        f"ls {shlex.quote(DEVICE_DIR)}/*.profraw 2>/dev/null"
    )
    if exit_code != 0 or not listing.strip():
        return False
    local_dir.mkdir(parents=True, exist_ok=True)
    adb.pull([f"{DEVICE_DIR}/."], local_dir)
    return True
