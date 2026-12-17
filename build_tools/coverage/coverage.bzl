# Copyright 2026 RooflineAI GmbH
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Link flags for `bazel coverage` of code that runs on the host."""

# Under `bazel coverage`, links the LLVM profile runtime into every binary that
# links a library with these linkopts. .bazelrc instruments the code but sets
# no link flag, because a global one would also reach Hexagon links, and the
# Hexagon SDK has no shared profile runtime. Use only in libraries that are
# never built for Hexagon: `bazel coverage` turns this on in every
# configuration, Hexagon included.
HOST_COVERAGE_LINKOPTS = select({
    Label("//build_tools/coverage:collect_code_coverage"): ["-fprofile-instr-generate"],
    "//conditions:default": [],
})
