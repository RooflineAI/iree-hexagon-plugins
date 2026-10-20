# Copyright 2026 RooflineAI GmbH
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""RooflineAI's iree-v2 Hexagon extensions, or a stand-in for them.

`--repo_env=IREE_V2_HEXAGON=<iree-v2>/hexagon` links the real directory in.
Without it this stub registers no compiler plugin, so the default build does
not depend on iree-v2.
"""

def _roof_hexagon_impl(repository_ctx):
    source = repository_ctx.getenv("IREE_V2_HEXAGON")
    if source:
        repository_ctx.watch_tree(source)
        for entry in repository_ctx.path(source).readdir():
            repository_ctx.symlink(entry, entry.basename)
        return
    repository_ctx.file("REPO.bazel", "")
    repository_ctx.file("compiler/BUILD.bazel", """
cc_library(
    name = "registration",
    srcs = ["registration.c"],
    alwayslink = True,
    visibility = ["//visibility:public"],
)
""")
    repository_ctx.file(
        "compiler/registration.c",
        "#include <stdbool.h>\n" +
        "bool iree_register_compiler_plugin_roof_hexagon(void *registrar) {\n" +
        "  (void)registrar;\n  return true;\n}\n",
    )

roof_hexagon = repository_rule(implementation = _roof_hexagon_impl)
