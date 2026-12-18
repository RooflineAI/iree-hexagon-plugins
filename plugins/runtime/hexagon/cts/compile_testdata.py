#!/usr/bin/env python3
# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compiles the HAL CTS executables for Hexagon.

Compiles every <name>.mlir in a directory to <name>.bin with the given
iree-compile, the packaged one in CI, so that the test binaries can read
them from disk (see testdata.cc). The CTS zip carries the sources in
cts/testdata/, the directory the test binaries look in by default:

    compile_testdata.py --iree-compile .../bin/iree-compile \\
        --lld .../bin/ld.lld cts/testdata
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# The target device of the integration tests, see
# integration_tests/stages/compiling.py.
HEXAGON_FLAGS: tuple[str, ...] = (
    "--iree-hal-target-device=hexagon",
    "--iree-hexagon-v=79",
    "--iree-hexagon-features=+hvxv79,+hvx-length128b",
)


def compile_testdata(
    iree_compile: Path,
    src_dir: Path,
    out_dir: Path | None = None,
    lld: Path | None = None,
) -> list[Path]:
    """Compiles src_dir/*.mlir to out_dir/*.bin, returns the outputs."""
    out_dir = out_dir or src_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = sorted(src_dir.glob("*.mlir"))
    if not sources:
        raise FileNotFoundError(f"no *.mlir in {src_dir}")
    linker_flags = [f"--iree-hexagon-linker-path={lld}"] if lld else []
    outputs = []
    for src in sources:
        out = out_dir / f"{src.stem}.bin"
        subprocess.run(
            [
                str(iree_compile),
                "--compile-mode=hal-executable",
                "--mlir-print-op-on-diagnostic=false",
                *HEXAGON_FLAGS,
                *linker_flags,
                str(src),
                "-o",
                str(out),
            ],
            check=True,
        )
        outputs.append(out)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iree-compile", type=Path, required=True)
    parser.add_argument(
        "--lld",
        type=Path,
        help="ld.lld for the Hexagon linker; searched on PATH if omitted",
    )
    parser.add_argument(
        "--out-dir", type=Path, help="where to write <name>.bin; default: src_dir"
    )
    parser.add_argument("src_dir", type=Path, help="directory with the *.mlir")
    args = parser.parse_args()
    try:
        outputs = compile_testdata(
            args.iree_compile, args.src_dir, args.out_dir, args.lld
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for out in outputs:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
