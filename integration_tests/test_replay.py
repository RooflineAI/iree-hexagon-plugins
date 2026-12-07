# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""HAL replay on the device: record a model's run, then replay the recording.

The model runs once under iree-benchmark-module with --device_replay_output,
which records every HAL call into a capture. Its outputs are checked against
the reference, as in test_models.py.

iree-dump-replay then has to find the dispatches in the capture, and
iree-run-replay (with the default and the caching allocator) and
iree-benchmark-replay have to execute it. Replay does not read results back,
so this checks that the replay runs, not what it computes.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterator
from pathlib import Path

import pytest

from integration_tests.device.deploy import Deployment, Deployments
from integration_tests.modeltree.spec import ModelSpec, load_model_spec
from integration_tests.stages.artifacts import ImportedModel
from integration_tests.stages.checking import check_output_files
from integration_tests.stages.compiling import COMPILE_CASES_BY_NAME, compile_model
from integration_tests.stages.importing import import_model
from integration_tests.stages.running import (
    device_script,
    run_module_on_device,
    run_script_on_device,
)

_MODELS = Path(__file__).parent / "models"
# hard code the micro attention model
_MODEL = "micro/attention-4x1024x128-f16"
_COMPILE_CASE = "hexagon-vtcm-hmx"

# Not a model test: the model filters select model tests only, so don't spend
# device time on this one when any of them is given.
pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        "config.getoption('--model') or config.getoption('--compile-case') "
        "or config.getoption('--run-case')",
        reason="--model, --compile-case or --run-case selects model tests only",
    ),
]
_CAPTURE = "capture.ireereplay"
_TIMEOUT = 300.0


# does not use the prefetcher, since a small model is hardcoded
@pytest.fixture(scope="module")
def model_and_vmfb(
    iree_compile: Path,
    lld: Path | None,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[ModelSpec, ImportedModel, Path]]:
    """The model imported and compiled on the host."""
    spec = load_model_spec(_MODELS / _MODEL, _MODELS)
    work_dir = tmp_path_factory.mktemp("replay")
    imported = import_model(spec, work_dir / "import")
    vmfb = compile_model(
        iree_compile=iree_compile,
        model_mlir=imported.model_mlir,
        output_vmfb=work_dir / "model.vmfb",
        compile_case=COMPILE_CASES_BY_NAME[_COMPILE_CASE],
        log_file=work_dir / "iree-compile.log",
        linker=lld,
        model_flags=spec.extra_compile_flags,
    )
    yield spec, imported, vmfb


def _run_tool(deployment: Deployment, remote_dir: str, argv: list[str]) -> str:
    """Run `argv` in `remote_dir` on the device as the model runs do, failing
    the test if it fails. Returns its output."""
    script = device_script(
        deployment, remote_dir, shlex.join([deployment.limit_lifetime, *argv])
    )
    exit_code, log, logcat = run_script_on_device(script, _TIMEOUT)
    if exit_code != 0:
        pytest.fail(
            f"{' '.join(argv)} exited {exit_code} in {remote_dir}:\n{log}\n"
            f"logcat (adsprpc):\n{logcat}",
            pytrace=False,
        )
    return log


def test_record_and_replay(
    model_and_vmfb: tuple[ModelSpec, ImportedModel, Path],
    deployments: Deployments,
    tmp_path: Path,
) -> None:
    spec, imported, vmfb = model_and_vmfb
    deployment = deployments.plain
    assert len(imported.calls) == 1
    call = imported.calls[0]

    # check capturing replay
    result = run_module_on_device(
        deployment=deployment,
        case_dir_name=f"replay_{spec.name.replace('/', '_')}_{_COMPILE_CASE}",
        module_vmfb=vmfb,
        calls=imported.calls,
        local_output_dir=tmp_path,
        extra_flags=(f"--device_replay_output={_CAPTURE}",),
        timeout=_TIMEOUT,
    )
    print(result.log)
    assert result.exit_code == 0, result.describe()
    check_output_files(
        reference_files=call.output_files,
        actual_files=[tmp_path / name for name in call.output_names],
        atol=spec.tolerances.atol,
        rtol=spec.tolerances.rtol,
        max_relative_l2_percent=spec.tolerances.relative_l2_percent,
    )
    remote_dir = result.remote_dir

    # check iree-dump-replay works
    dump_output = _run_tool(deployment, remote_dir, [deployment.dump_replay, _CAPTURE])
    assert re.search(r"^\s*records: .* unsupported=0$", dump_output, re.MULTILINE), (
        dump_output
    )
    assert re.search(r"^\s*strict_replay_supported: yes$", dump_output, re.MULTILINE), (
        dump_output
    )
    # The executable's functions, with their names, as function_count and
    # function_info reported them while recording.
    function_counts = [
        int(count) for count in re.findall(r" metadata_functions=(\d+)", dump_output)
    ]
    # check at least 1 function and that all functions have metadata
    assert function_counts and all(function_counts), dump_output
    # check at least 1 dispatch function s found
    dispatches = dump_output.count(" op=command_buffer.dispatch(")
    assert dispatches > 0, dump_output
    print(f"capture: {function_counts} functions, {dispatches} dispatches")

    # check run and benchmark replay
    replay = [deployment.run_replay, "--device=hexagon", _CAPTURE]
    _run_tool(deployment, remote_dir, replay)
    _run_tool(deployment, remote_dir, [*replay, "--device_allocator=caching"])
    print(
        _run_tool(
            deployment,
            remote_dir,
            [
                deployment.benchmark_replay,
                "--device=hexagon",
                "--device_allocator=caching",
                "--benchmark_min_time=3x",
                _CAPTURE,
            ],
        )
    )
    # no further checks, replay does not give us output to check,
    # so we can only check that it can run successfully
