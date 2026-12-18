# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""LLVM coverage instrumentation of the Hexagon runtime.

Enabled by --//plugins/runtime/hexagon:coverage, e.g. through
:hexagon_runtime_aarch64_android_coverage. The instrumented code writes its
profiles into DEVICE_COVERAGE_DIR on the device:
  dsp.profraw       the DSP skel, appended whenever the host unloads an
                    executable (see dsp/coverage.h)
  arm-<pid>.profraw each ARM process using the driver, when it exits
"""

# Keep in sync with integration_tests/device/coverage.py.
DEVICE_COVERAGE_DIR = "/data/local/tmp/hexagon_coverage"

_ENABLED = Label("//plugins/runtime/hexagon:coverage_enabled")

def _coverage_copts(profile):
    return select({
        _ENABLED: [
            "-fprofile-instr-generate=%s/%s" % (DEVICE_COVERAGE_DIR, profile),
            "-fcoverage-mapping",
        ],
        "//conditions:default": [],
    })

# Compile flags of the DSP sources (skel and the libraries linked into it).
DSP_COVERAGE_COPTS = _coverage_copts("dsp.profraw")

# Compile and link flags of the ARM side: the driver and the //tools frontends
# (iree-run-llm, iree-run-vlm). The link flag pulls the NDK's profile runtime
# into every binary the driver is linked into.
ARM_COVERAGE_COPTS = _coverage_copts("arm-%p.profraw")
ARM_COVERAGE_LINKOPTS = select({
    _ENABLED: ["-fprofile-instr-generate"],
    "//conditions:default": [],
})
