# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Builds the image toolchain/hexagon_trampolines/run_sdk_tool runs the Linux-only
Hexagon SDK tools in on macOS.

Image builds write Apple container's state outside Bazel's sandbox, so they
happen here, at fetch time; run_sdk_tool only starts and execs containers. The
repository's "image" file holds the image tag (empty off macOS). It is an input
of every Hexagon SDK action, so a new image changes their action keys.
"""

def _hexagon_sdk_container_impl(repository_ctx):
    tag = ""
    if repository_ctx.os.name.startswith("mac"):
        containerfile = repository_ctx.path(repository_ctx.attr.containerfile)
        repository_ctx.watch(containerfile)
        container = repository_ctx.which("container")
        if not container:
            fail("The Hexagon SDK needs Apple container on macOS: " +
                 "brew install container && container system start")
        digest = repository_ctx.execute(["shasum", "-a", "256", str(containerfile)])
        if digest.return_code:
            fail("shasum failed: " + digest.stderr)
        tag = "hexagon-sdk-tools:" + digest.stdout[:12]
        if repository_ctx.execute([container, "image", "inspect", tag]).return_code:
            build = repository_ctx.execute(
                [container, "build", "--arch", "amd64", "-t", tag, "-f", str(containerfile), str(containerfile.dirname)],
                timeout = 1800,
                quiet = False,
            )
            if build.return_code:
                fail("container build of %s failed (is `container system start` running?)" % tag)
    repository_ctx.file("image", tag)
    repository_ctx.file("BUILD.bazel", 'exports_files(["image"], visibility = ["//visibility:public"])\n')

hexagon_sdk_container = repository_rule(
    implementation = _hexagon_sdk_container_impl,
    attrs = {
        "containerfile": attr.label(allow_single_file = True, mandatory = True),
    },
    local = True,
)
