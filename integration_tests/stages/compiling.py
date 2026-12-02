# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The Hexagon compilation configurations exercised by these tests."""

from __future__ import annotations

import dataclasses
import subprocess
from pathlib import Path

BASE_FLAGS: tuple[str, ...] = (
    "--iree-hal-target-device=hexagon",
    "--iree-input-type=auto",
    "--iree-hexagon-v=79",
    "--iree-hexagon-features=+hvxv79,+hvx-length128b",
    "--iree-opt-data-tiling=false",
    "--iree-stream-resource-min-offset-alignment=128",
    "--iree-stream-resource-max-allocation-size=1073741824",
    "--iree-dispatch-creation-max-dispatch-binding-size=3221225472",  # 3GiB
)


@dataclasses.dataclass(frozen=True)
class CompileCase:
    name: str
    extra_flags: tuple[str, ...] = ()

    def flags(self, model_flags: tuple[str, ...] = ()) -> list[str]:
        return [*BASE_FLAGS, *self.extra_flags, *model_flags]


COMPILE_CASES: tuple[CompileCase, ...] = (
    CompileCase(
        name="hexagon-vtcm-hmx",
        extra_flags=(
            "--iree-hexagon-enable-vtcm-tiling=true",
            "--iree-hexagon-enable-hmx-matmul=true",
            # Prepack matmul weights into the HMX tile layout on the host
            # (the Hexagon encoding resolver, attached only with HMX). Data
            # tiling is set up in global optimization so that constant
            # evaluation and the parameter encoder see the encodings; the
            # dispatch-creation path would pack embedded weights at module load
            # on the DSP. --iree-opt-data-tiling stays false: it overrides both.
            "--iree-global-opt-data-tiling=true",
            "--iree-dispatch-creation-data-tiling=false",
        ),
    ),
)

COMPILE_CASES_BY_NAME = {case.name: case for case in COMPILE_CASES}
COMPILE_CASE_NAMES = tuple(COMPILE_CASES_BY_NAME)

# Every model exercises these Hexagon configurations unless its manifest
# deliberately narrows the matrix.
DEFAULT_COMPILE_CASE_NAMES = ("hexagon-vtcm-hmx",)


# Where a model's weights go. `embedded` keeps them in the vmfb. `external`
# keeps them out of the IR from the import on and encodes them into a parameter
# archive (.irpa) that the vmfb loads at runtime (see `stages/encoding.py`), so
# a large model's weights can stay on the device across runs while only a small
# vmfb is pushed each time.
WEIGHTS_MODES = ("embedded", "external")
DEFAULT_WEIGHTS_MODES = ("embedded",)


class CompilationError(RuntimeError):
    """Raised when iree-compile fails. Carries the log, for reason matching."""

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log


def linker_flags(linker: Path) -> list[str]:
    """Point both linkers at `linker` instead of letting them search PATH."""
    return [
        f"--iree-hexagon-linker-path={linker}",
        f"--iree-llvmcpu-embedded-linker-path={linker}",
    ]


def compile_model(
    iree_compile: Path,
    model_mlir: Path,
    output_vmfb: Path,
    compile_case: CompileCase,
    log_file: Path | None = None,
    linker: Path | None = None,
    model_flags: tuple[str, ...] = (),
    extra_flags: tuple[str, ...] = (),
) -> Path:
    """Compile `model_mlir` for Hexagon, returning the vmfb path.

    `extra_flags` come last, e.g. `encoding.encoder_output_flags`.
    """
    output_vmfb.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        str(iree_compile),
        str(model_mlir),
        "-o",
        str(output_vmfb),
        *compile_case.flags(model_flags),
        *(linker_flags(linker) if linker is not None else []),
        *extra_flags,
    ]
    result = subprocess.run(argv, capture_output=True, text=True)
    log = result.stdout + result.stderr
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(log)
    if result.returncode != 0:
        detail = f"see {log_file}" if log_file is not None else log[-4000:]
        raise CompilationError(
            f"iree-compile failed with exit code {result.returncode} for "
            f"{model_mlir} (case '{compile_case.name}'): {detail}",
            log=log,
        )
    if not output_vmfb.exists():
        raise CompilationError(
            f"iree-compile reported success but produced no {output_vmfb}", log=log
        )
    return output_vmfb
