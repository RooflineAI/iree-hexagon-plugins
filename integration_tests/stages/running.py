# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Running a compiled module on a device with iree-benchmark-module, or an LLM's
token generation with iree-run-llm."""

from __future__ import annotations

import json
import posixpath
import re
import shlex
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from integration_tests import timeline
from integration_tests.device import adb
from integration_tests.device.adb import AdbError
from integration_tests.device.deploy import Deployment
from integration_tests.stages.artifacts import (
    GenerationReference,
    ModuleCall,
    ParameterArchive,
)


@dataclass(frozen=True)
class RunCase:
    """A runtime configuration: extra flags for iree-benchmark-module."""

    name: str
    flags: tuple[str, ...] = ()
    # Run with the Tracy runtime and capture a profile, exported as CSV.
    profile: bool = False
    # Run iree-benchmark-module under bionic's malloc debug, see _DEBUG_MALLOC_OPTIONS.
    debug_malloc: bool = False


_SEQUENTIAL_FLAGS = ("--hexagon_max_concurrent_dispatches=1",)

RUN_CASES: tuple[RunCase, ...] = (
    # The runtime default: as many concurrent dispatches as HVX contexts.
    RunCase(name="parallel"),
    RunCase(name="sequential", flags=_SEQUENTIAL_FLAGS),
    RunCase(name="parallel-profile", profile=True),
    RunCase(name="sequential-profile", flags=_SEQUENTIAL_FLAGS, profile=True),
    RunCase(name="parallel-debug-malloc", debug_malloc=True),
    RunCase(name="sequential-debug-malloc", flags=_SEQUENTIAL_FLAGS, debug_malloc=True),
    RunCase(name="parallel-profile-debug-malloc", profile=True, debug_malloc=True),
    RunCase(
        name="sequential-profile-debug-malloc",
        flags=_SEQUENTIAL_FLAGS,
        profile=True,
        debug_malloc=True,
    ),
)

# Bionic's malloc debug: abort on a free/realloc of a pointer that is not a live
# allocation. It refuses any single allocation above 2^31 - 1 bytes with a
# silent ENOMEM (PointerInfoType::MaxSize() in libc/malloc_debug/PointerData.h),
# and iree-benchmark-module reads the whole module into one, so a model whose .vmfb
# is 2 GiB or larger crashes under it. Only for smaller models.
_DEBUG_MALLOC_OPTIONS = "verify_pointers abort_on_error"

RUN_CASES_BY_NAME = {case.name: case for case in RUN_CASES}
RUN_CASE_NAMES = tuple(RUN_CASES_BY_NAME)

# Every model runs with the runtime defaults unless its manifest asks for more.
DEFAULT_RUN_CASE_NAMES = ("parallel",)


@dataclass
class RunModuleResult:
    remote_dir: str
    exit_code: int
    log: str
    logcat: str
    output_files: list[Path] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    # Only set for a profiled run.
    profile_csv: Path | None = None
    # Why the profile could not be captured or exported, if it could not.
    profile_error: str | None = None

    def describe(self) -> str:
        return (
            f"iree-benchmark-module exited {self.exit_code} in {self.remote_dir}\n"
            f"--- stdout/stderr ---\n{self.log}\n"
            f"--- logcat (adsprpc) ---\n{self.logcat}"
        )


def _filter_logcat_lines(logcat: str) -> str:
    """
    Filter lines from logcat.
    Remove lines that clutter the log, appear often and don't bring information
    useful for debugging.
    """
    lines = logcat.split("\n")
    remove_patterns = (
        ": adsp_process_group_mem_map",
        ": adsp_process_group_mem_unmap",
        ": fastrpc_invoke_fd_mmap_create: ",
        ": fastrpc_invoke_fd_mmap_destroy ",
        ": fastrpc_invoke_fd_mmap_get for fd ",
        ": fastrpc_invoke_fd_mmap_put for fd ",
        ": fastrpc_invoke_static_map_fd_alloc: ",
        ": fastrpc_invoke_static_map_fd_free ",
        ": no matching pending jobs, collect would deadlock",
    )
    lines = [
        line
        for line in lines
        if not any(rem_pat in line for rem_pat in remove_patterns)
    ]
    return "\n".join(lines)


class ParameterMismatchError(RuntimeError):
    """A parameter archive arrived on the device with a different sha256."""


def push_parameters(
    parameters: ParameterArchive,
    remote_path: str,
    timeout: float,
    timings: dict[str, float] | None = None,
) -> None:
    """Make `remote_path` on the device a copy of `parameters`.

    `remote_path` is named after the archive's sha256 (see `push_module`), so
    an existing file there is the archive:
    it is touched, to keep it from the phone's cleanup, and used as is.
    Otherwise the archive is pushed to a temporary name, its sha256 is checked
    on the device, and it is renamed into place, so `remote_path` only ever
    holds a complete, verified archive, even with another execution of the
    suite pushing the same archive at the same time. Archives no run uses any
    more are left to the phone's cleanup, which deletes files by age.

    `timeout` bounds the transfer and the checksum. With `timings`, the
    durations of the check, the transfer and the verification are added to it.
    """
    if timings is None:
        timings = {}
    remote_dir = posixpath.dirname(remote_path)
    quoted_path = shlex.quote(remote_path)
    check_start = time.time()
    present = (
        adb.shell(
            f"mkdir -p {shlex.quote(remote_dir)}; "
            f"if [ -f {quoted_path} ]; then touch {quoted_path}; echo kept; fi"
        ).strip()
        == "kept"
    )
    timings["check_parameters"] = time.time() - check_start
    if present:
        return

    temporary_path = f"{remote_path}.tmp.{uuid.uuid4().hex[:12]}"
    temporary = shlex.quote(temporary_path)
    try:
        push_start = time.time()
        adb.push([parameters.path], temporary_path, timeout=timeout)
        timings["push_parameters"] = time.time() - push_start

        verify_start = time.time()
        actual = adb.shell(f"sha256sum {temporary}", timeout=timeout).split()[0]
        if actual != parameters.sha256:
            raise ParameterMismatchError(
                f"{parameters.path} arrived on the device with sha256 {actual}, "
                f"expected {parameters.sha256}"
            )
    except BaseException:
        # Whatever went wrong (a mismatch, a timeout, a lost connection), do
        # not leave a partial copy of up to several GB on the phone. Best
        # effort: the device may be what failed.
        try:
            adb.shell(f"rm -f {temporary}")
        except (AdbError, subprocess.SubprocessError):
            pass
        raise
    # adb push gives the file the host file's modification time: touch it
    # before the rename (which keeps the time), so that the phone's cleanup
    # never sees the archive at `remote_path` as unused.
    adb.shell(f"touch {temporary}; mv {temporary} {quoted_path}")
    timings["verify_parameters"] = time.time() - verify_start


def push_module(
    module_vmfb: Path,
    remote_module: str,
    parameters: ParameterArchive | None,
    parameters_dir: str,
    timeout: float,
    setup: str = "",
    timings: dict[str, float] | None = None,
) -> list[str]:
    """Put a built module, and the weights it loads, on the device.

    `module_vmfb` is pushed to `remote_module`. A module compiled with external
    weights also needs `parameters`: the archive is kept across runs in
    `parameters_dir` under its sha256, and only pushed if it is not there yet
    (see `push_parameters`). Returns the flags that make the module load it,
    none for embedded weights.

    `setup` is a shell script run first. `timeout` bounds each transfer. With
    `timings`, the durations of the steps are added to it, and `push_module`
    for all of them together.
    """
    if timings is None:
        timings = {}
    start = time.time()
    if setup:
        adb.shell(setup)
    push_vmfb_start = time.time()
    adb.push([module_vmfb], remote_module, timeout=timeout)
    timings["push_vmfb"] = time.time() - push_vmfb_start
    flags: list[str] = []
    if parameters is not None:
        remote_path = f"{parameters_dir}/{parameters.sha256}.irpa"
        push_parameters(parameters, remote_path, timeout, timings)
        flags = [f"--parameters={parameters.scope}={remote_path}"]
    timings["push_module"] = time.time() - start
    return flags


def _push_case(
    deployment: Deployment,
    case_dir_name: str,
    module_vmfb: Path,
    parameters: ParameterArchive | None,
    timeout: float,
    timings: dict[str, float],
) -> tuple[str, list[str]]:
    """Make a fresh case directory on the device holding `module_vmfb` as
    module.vmfb, see `push_module`. Returns the directory and the flags that
    load `parameters`.
    """
    remote_dir = deployment.case_dir(case_dir_name)
    flags = push_module(
        module_vmfb=module_vmfb,
        remote_module=f"{remote_dir}/module.vmfb",
        parameters=parameters,
        parameters_dir=deployment.parameters_dir,
        timeout=timeout,
        setup=f"rm -rf {remote_dir}; mkdir -p {remote_dir}",
        timings=timings,
    )
    return remote_dir, flags


def _run_module_argv(
    deployment: Deployment, call: ModuleCall, extra_flags: tuple[str, ...]
) -> list[str]:
    """The iree-run-module command line for `call`, run in the case directory."""
    argv = [
        deployment.limit_lifetime,
        deployment.benchmark_module,
        "--module=module.vmfb",
        "--module_mode=mmap",
        f"--function={call.function}",
        "--device=hexagon",
        # ony needed for iree-benchmark module:
        "--enable_output_processing",
        "--benchmark_min_time=1x",
        "--benchmark_repetitions=1",
        "--benchmark_format=json",
    ]
    argv += [f"--input=@{path.name}" for path in call.input_files]
    argv += [f"--output=@{name}" for name in call.output_names]
    return argv + list(extra_flags)


def run_module_on_device(
    deployment: Deployment,
    case_dir_name: str,
    module_vmfb: Path,
    calls: list[ModuleCall],
    local_output_dir: Path,
    extra_flags: tuple[str, ...] = (),
    timeout: float = 900.0,
    tracy_port: int | None = None,
    debug_malloc: bool = False,
    parameters: ParameterArchive | None = None,
) -> RunModuleResult:
    """Push a module plus its inputs, run it on the DSP, and pull the outputs.

    Each of `calls` runs in its own iree-run-module, in order, in the same adb
    round trip. A call runs only if the previous one exited successfully. Their
    outputs are not compared here; that is up to the caller.

    `timeout` bounds both the module push and the run.

    With `parameters`, the module was compiled with external weights: the
    archive is kept on the device (see `push_parameters`) and the module loads
    it from there.

    With `debug_malloc`, iree-benchmark-module runs under bionic's malloc debug, see
    `_DEBUG_MALLOC_OPTIONS`.

    With `tracy_port`, the deployment must hold the Tracy runtime, and `calls`
    must be a single call.
    The port is then used on device to connect `tracy-capture` to `iree-module-run`.
    It is not used on the host.

    The command runs under `limit_lifetime`, so that when `timeout` fires and
    Python SIGKILLs the adb client, the on-device process group is killed too.
    Without it a timed-out run leaves iree-benchmark-module alive holding the DSP, and
    every subsequent test fails for an unrelated reason.
    """
    if not calls:
        raise ValueError("expected at least one call")
    if tracy_port is not None and len(calls) != 1:
        # FIXME: this would need one tracy-capture per call.
        raise ValueError(f"profiling supports one call, got {len(calls)}")
    timings: dict[str, float] = {}

    push_total_start = time.time()
    with timeline.span(timeline.PHONE, "push", case_dir_name):
        # A module with embedded weights can take a while to push, so the push
        # gets the same budget as the run.
        remote_dir, parameter_flags = _push_case(
            deployment, case_dir_name, module_vmfb, parameters, timeout, timings
        )
        push_files = [path for call in calls for path in call.input_files]
        if push_files:
            adb.push(push_files, remote_dir + "/")
    timings["push_total"] = time.time() - push_total_start

    # adbd runs with oom_score_adj -1000 and its children inherit that, so when
    # memory runs out Android kills system_server, which kills the device instead of the
    # run. Set it to 1000 so the run is killed first. Raising it works without root.
    # DSP_LIBRARY_PATH is where the DSP side looks for the skel and for the
    # FARF mask file; see examples/running.md.
    script = (
        "echo 1000 > /proc/self/oom_score_adj && "
        f"cd {remote_dir} && export DSP_LIBRARY_PATH={deployment.dsp_library_path} && "
    )
    # Set for the run only, not for the Tracy tools of a profiled run.
    env = (
        f"LIBC_DEBUG_MALLOC_OPTIONS={shlex.quote(_DEBUG_MALLOC_OPTIONS)} "
        if debug_malloc
        else ""
    )
    run_commands = [
        env
        + shlex.join(
            _run_module_argv(deployment, call, (*parameter_flags, *extra_flags))
        )
        for call in calls
    ]
    if tracy_port is None:
        script += " && ".join(run_commands)
    else:
        # FIXME tracy runs are only supported with one function so far
        script += _capture_script(deployment, run_commands[0], tracy_port)

    local_output_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.time()
    with timeline.span(timeline.PHONE, "run", case_dir_name):
        exit_code, stdout, stderr = adb.shell_exit_code_split(
            _with_logcat(script), timeout=timeout
        )
    host_run = time.time() - run_start
    stdout, marker, logcat = stdout.partition(_LOGCAT_MARKER + "\n")
    if not marker:
        # The shell ended before the dump, e.g. killed: fetch it separately.
        logcat = _dump_logcat()
    log = stdout + stderr
    invocation = _invocation_time(log, host_run)
    if invocation is None:
        # No usable device time, e.g. the run never started: keep the host
        # time under its own name, so it is not compared with device times.
        timings["run_host"] = host_run
    else:
        # One invocation of the function, without loading the module.
        timings["run"] = invocation
        # The rest: the adb round trip, clearing and dumping logcat, starting
        # the process, opening the DSP session and loading the module.
        timings["adb_setup"] = host_run - invocation
    pulled: list[Path] = []
    pull_start = time.time()
    for name in (name for call in calls for name in call.output_names):
        remote_output = f"{remote_dir}/{name}"
        local_output = local_output_dir / name
        # Outputs are pulled one at a time and a miss is tolerated: when the run
        # failed there may be no output at all, and the exit code plus the log
        # are the useful diagnostics, not a pull error on top of them.
        try:
            adb.pull([remote_output], local_output_dir)
        except AdbError:
            continue
        pulled.append(local_output)
    timings["pull"] = time.time() - pull_start

    profile_csv = profile_error = None
    if tracy_port is not None:
        pull_profile_start = time.time()
        profile_error = _pull_profile(remote_dir, local_output_dir)
        timings["pull_profile"] = time.time() - pull_profile_start
        if profile_error is None:
            profile_csv = local_output_dir / _PROFILE_CSV
    return RunModuleResult(
        remote_dir=remote_dir,
        exit_code=exit_code,
        log=log,
        logcat=_filter_logcat_lines(logcat),
        output_files=pulled,
        timings=timings,
        profile_csv=profile_csv,
        profile_error=profile_error,
    )


@dataclass
class RunLlmResult:
    remote_dir: str
    exit_code: int
    log: str
    logcat: str
    # As iree-run-llm printed them, one per prompt it got to.
    prompt_ids: tuple[tuple[int, ...], ...] = ()
    tokens: tuple[tuple[int, ...], ...] = ()
    # One per prompt, pulled from the device; None where iree-run-llm wrote
    # none.
    prefill_logits_files: tuple[Path | None, ...] = ()
    # For a VLM, the vision function's results, one per reference file;
    # pulled from the device, missing when iree-run-llm wrote none.
    vision_output_files: tuple[Path, ...] = ()
    # For an audio model, the audio function's results, one per reference
    # file; likewise.
    audio_output_files: tuple[Path, ...] = ()
    timings: dict[str, float] = field(default_factory=dict)

    def describe(self) -> str:
        return (
            f"iree-run-llm exited {self.exit_code} in {self.remote_dir}\n"
            f"--- stdout/stderr ---\n{self.log}\n"
            f"--- logcat (adsprpc) ---\n{self.logcat}"
        )


# What iree-run-llm --print_token_ids prints, on stderr. Not anchored to the
# start of a line: the generated text before it, on stdout, need not end in a
# newline.
_PROMPT_IDS = re.compile(r"prompt token ids:([0-9, ]*)")
_GENERATED_IDS = re.compile(r"generated token ids:([0-9, ]*)")
# iree-run-llm's own times, from its stats on stderr, one per prompt.
_VISION_MS = re.compile(r"^vision: +([0-9.]+) ms", re.MULTILINE)
_LOG_MEL_MS = re.compile(r"^log-mel: +([0-9.]+) ms", re.MULTILINE)
_AUDIO_MS = re.compile(r"^audio: +([0-9.]+) ms", re.MULTILINE)
_PREFILL_MS = re.compile(r"^prefill: ([0-9.]+) ms", re.MULTILINE)
_DECODE_MS_PER_TOKEN = re.compile(r"^decode: .*\(([0-9.]+) ms/token", re.MULTILINE)
# Where iree-run-vlm writes a VLM's vision function results:
# --vision_output_prefix, then `{}` the result's index (one image).
_VISION_OUTPUT_PREFIX = "vision_output"
_VISION_OUTPUT = _VISION_OUTPUT_PREFIX + "0_{}.npy"
# Likewise iree-run-audio-llm an audio model's audio function results (one clip).
_AUDIO_OUTPUT_PREFIX = "audio_output"
_AUDIO_OUTPUT = _AUDIO_OUTPUT_PREFIX + "0_{}.npy"


def _prefill_logits_name(turn: int) -> str:
    """Where iree-run-llm writes prefill's logits of prompt `turn` (from 1), in
    the case directory."""
    return f"generation_prefill_logits_{turn}.npy"


def _parse_ids(pattern: re.Pattern[str], log: str) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(int(token) for token in ids.replace(" ", "").split(",") if token)
        for ids in pattern.findall(log)
    )


def timing_name(name: str, turn: int) -> str:
    """The name of iree-run-llm's time `name` (prefill or decode_per_token) of
    prompt `turn` (from 1): the first prompt's is `name`, a later one's
    `name_turn<N>`."""
    return name if turn == 1 else f"{name}_turn{turn}"


def run_llm_on_device(
    deployment: Deployment,
    case_dir_name: str,
    module_vmfb: Path,
    generation: GenerationReference,
    local_output_dir: Path,
    extra_flags: tuple[str, ...] = (),
    timeout: float = 900.0,
    parameters: ParameterArchive | None = None,
) -> RunLlmResult:
    """Push a module exported from a `KvCacheLM` and generate tokens with it
    with iree-run-llm on the device.

    Pushes the module as `run_module_on_device` does, plus the tokenizer and
    the prompts, generates greedily from each prompt in turn without stopping
    at stop tokens, and parses the prompt and generated token ids of each from
    the log. Prefill's logits of each prompt are pulled to `local_output_dir`.
    For a VLM, iree-run-vlm runs instead, with the files
    tools/vlm_chat.py wrote: it preprocesses the image, runs the module's
    vision function on it, and passes its results to prefill; they are also
    written out and pulled there. For an audio model, likewise iree-run-audio-llm
    (tools/audio_llm_chat.py) with a WAV clip: it computes the clip's log-mel
    features and runs the module's audio function on them.

    `timeout` bounds both the module push and the run, which runs under
    `limit_lifetime`, see `run_module_on_device`. `parameters` is as there.
    """
    timings: dict[str, float] = {}
    push_total_start = time.time()
    with timeline.span(timeline.PHONE, "push", case_dir_name):
        remote_dir, parameter_flags = _push_case(
            deployment, case_dir_name, module_vmfb, parameters, timeout, timings
        )
        adb.push(
            [
                generation.tokenizer_json,
                *(turn.prompt_file for turn in generation.turns),
            ],
            remote_dir + "/",
        )
        vision = next((turn.vision for turn in generation.turns if turn.vision), None)
        if vision is not None:
            config = vision.config_dir
            adb.push(
                [
                    config / "chat_template.txt",
                    config / "vlm.flags",
                    vision.image_file,
                ],
                remote_dir + "/",
            )
        audio = next((turn.audio for turn in generation.turns if turn.audio), None)
        if audio is not None:
            config = audio.config_dir
            adb.push(
                [
                    config / "chat_template.txt",
                    config / "audio_llm.flags",
                    audio.clip_file,
                ],
                remote_dir + "/",
            )
    runner = deployment.run_llm
    runner_flags = []
    vision_outputs: list[str] = []
    if vision is not None:
        vision_outputs = [
            _VISION_OUTPUT.format(index) for index in range(len(vision.reference_files))
        ]
        runner = deployment.run_vlm
        runner_flags = [
            "--flagfile=vlm.flags",
            f"--vision_function={vision.function}",
            f"--vision_output_prefix={_VISION_OUTPUT_PREFIX}",
        ]
    audio_outputs: list[str] = []
    if audio is not None:
        audio_outputs = [
            _AUDIO_OUTPUT.format(index) for index in range(len(audio.reference_files))
        ]
        runner = deployment.run_audio_llm
        runner_flags = [
            "--flagfile=audio_llm.flags",
            f"--audio_function={audio.function}",
            f"--audio_output_prefix={_AUDIO_OUTPUT_PREFIX}",
        ]
    timings["push_total"] = time.time() - push_total_start

    argv = [
        deployment.limit_lifetime,
        runner,
        "--module=module.vmfb",
        *runner_flags,
        "--module_mode=mmap",
        "--device=hexagon",
        f"--tokenizer={generation.tokenizer_json.name}",
        # All apply to the prompt after them.
        *(
            flag
            for index, turn in enumerate(generation.turns, start=1)
            for flag in (
                f"--max_new_tokens={turn.max_new_tokens}",
                f"--prefill_logits_output={_prefill_logits_name(index)}",
                *((f"--image={turn.vision.image_file.name}",) if turn.vision else ()),
                *((f"--audio={turn.audio.clip_file.name}",) if turn.audio else ()),
                f"--prompt_file={turn.prompt_file.name}",
            )
        ),
        f"--max_seq_len={generation.max_seq_len}",
        f"--block_seq_stride={generation.block_seq_stride}",
        f"--min_prefill_blocks={generation.min_prefill_blocks}",
        f"--pad_token_id={generation.pad_token_id}",
        "--ignore_eos",
        "--print_token_ids",
        *parameter_flags,
        *extra_flags,
    ]
    # See run_module_on_device for oom_score_adj and DSP_LIBRARY_PATH.
    script = (
        "echo 1000 > /proc/self/oom_score_adj && "
        f"cd {remote_dir} && export DSP_LIBRARY_PATH={deployment.dsp_library_path} && "
        + shlex.join(argv)
    )
    run_start = time.time()
    with timeline.span(timeline.PHONE, "run", case_dir_name):
        exit_code, stdout, stderr = adb.shell_exit_code_split(
            _with_logcat(script), timeout=timeout
        )
    timings["generate"] = time.time() - run_start
    stdout, marker, logcat = stdout.partition(_LOGCAT_MARKER + "\n")
    if not marker:
        # The shell ended before the dump, e.g. killed: fetch it separately.
        logcat = _dump_logcat()
    log = stdout + stderr
    local_output_dir.mkdir(parents=True, exist_ok=True)
    names = [_prefill_logits_name(turn) for turn in range(1, len(generation.turns) + 1)]
    for name in names:
        # A remnant of an earlier run must not pass for this run's logits.
        (local_output_dir / name).unlink(missing_ok=True)
    vision_output_files = tuple(local_output_dir / name for name in vision_outputs)
    audio_output_files = tuple(local_output_dir / name for name in audio_outputs)
    for file in (*vision_output_files, *audio_output_files):
        file.unlink(missing_ok=True)
    pull_start = time.time()
    try:
        adb.pull([f"{remote_dir}/{name}" for name in names], local_output_dir)
    except AdbError:
        # As in run_module_on_device: a failed run's exit code and log matter,
        # not a pull error on top of them. adb still pulls the files that
        # exist, e.g. those of the prompts before a failing one. The missing
        # files will cause an accuracy failure later.
        pass
    for name in (*vision_outputs, *audio_outputs):
        try:
            adb.pull([f"{remote_dir}/{name}"], local_output_dir)
        except AdbError:
            pass  # reported as missing by the check
    timings["pull_logits"] = time.time() - pull_start
    prefill_logits_files = [
        path if path.exists() else None
        for path in (local_output_dir / name for name in names)
    ]
    for name, pattern in (
        ("vision", _VISION_MS),
        ("log_mel", _LOG_MEL_MS),
        ("audio", _AUDIO_MS),
        ("prefill", _PREFILL_MS),
        ("decode_per_token", _DECODE_MS_PER_TOKEN),
    ):
        for turn, value in enumerate(pattern.findall(log), start=1):
            timings[timing_name(name, turn)] = float(value) / 1e3
    return RunLlmResult(
        remote_dir=remote_dir,
        exit_code=exit_code,
        log=log,
        logcat=_filter_logcat_lines(logcat),
        prompt_ids=_parse_ids(_PROMPT_IDS, log),
        tokens=_parse_ids(_GENERATED_IDS, log),
        prefill_logits_files=tuple(prefill_logits_files),
        vision_output_files=vision_output_files,
        audio_output_files=audio_output_files,
        timings=timings,
    )


# Separates the run's stdout from the logcat dump that follows it in the same
# adb shell (see run_module_on_device).
_LOGCAT_MARKER = "--- end of run; logcat (adsprpc) follows ---"
# Dumps the log buffer collected since it was last cleared.
# adsprpc carries the DSP side. The host side of FastRPC logs under the
# process name; its errors give the code the host got back from an RPC.
_LOGCAT_DUMP = (
    "logcat -d -s adsprpc iree-benchmark-module:E iree-run-module:E iree-run-llm:E "
    "iree-run-vlm:E iree-run-audio-llm:E"
)


def _dump_logcat() -> str:
    """`_LOGCAT_DUMP` in its own adb shell, for when `_with_logcat` did not get
    to it."""
    try:
        _, logcat, _ = adb.shell_exit_code_split(_LOGCAT_DUMP, timeout=30.0)
    # A missing log must not mask the real failure.
    except (AdbError, subprocess.TimeoutExpired) as err:
        return f"<could not read logcat: {err}>"
    return logcat


def _with_logcat(script: str) -> str:
    """`script` between clearing and dumping logcat, in one adb shell, saving
    the two adb round trips of separate logcat calls. The subshell keeps an
    `exit` in `script` from skipping the dumpthe shell exits with the script's exit code."""
    return (
        f"logcat -c; ( {script} ); exit_code=$?; "
        f"echo {shlex.quote(_LOGCAT_MARKER)}; {_LOGCAT_DUMP}; exit $exit_code"
    )


# Files the on-device capture and export leave in the case directory.
_PROFILE_TRACE = "profile.tracy"
_PROFILE_CSV = "profile.csv"
_CAPTURE_LOG = "capture.log"
_CSVEXPORT_LOG = "csvexport.log"
# "<tracy-capture exit code> <tracy-csvexport exit code>", the latter "-" when
# it did not run.
_PROFILE_EXIT_CODES = "profile.exit_codes"


def _capture_script(deployment: Deployment, run_command: str, port: int) -> str:
    """The shell script running `run_command` while tracy-capture records it, and
    tracy-csvexport exporting the recording.

    tracy-capture starts first and keeps retrying to connect until
    iree-benchmark-module listens. TRACY_NO_EXIT keeps iree-benchmark-module alive until the
    capture has all data, so after a successful run the capture finishes on its
    own. A failed run may never have listened, so then the capture is stopped.
    Everything runs under `limit_lifetime`, so a timeout kills it all.
    The script exits with the exit code of the run.

    The export keeps the GPU zones only (`-g`): the DSP zones are Tracy GPU
    zones, one GPU context per DSP thread. The export has no column for the
    context, so the threads are merged.
    """
    capture_argv = [
        deployment.limit_lifetime,
        deployment.tracy_capture,
        "-o",
        _PROFILE_TRACE,
        "-f",
        "-p",
        str(port),
    ]
    csvexport_argv = [
        deployment.limit_lifetime,
        deployment.tracy_csvexport,
        "-g",
        _PROFILE_TRACE,
    ]
    # The braces keep the `&` from sending the commands before it, which the
    # caller chains with `&&`, to the background too.
    return f"""{{
    {shlex.join(capture_argv)} > {_CAPTURE_LOG} 2>&1 &
    capture_pid=$!
    TRACY_NO_EXIT=1 TRACY_PORT={port} {run_command}
    run_exit_code=$?
    if [ $run_exit_code -ne 0 ]; then
      kill $capture_pid
    fi
    wait $capture_pid
    capture_exit_code=$?
    csvexport_exit_code=-
    if [ $capture_exit_code -eq 0 ]; then
      {shlex.join(csvexport_argv)} > {_PROFILE_CSV} 2> {_CSVEXPORT_LOG}
      csvexport_exit_code=$?
    fi
    echo $capture_exit_code $csvexport_exit_code > {_PROFILE_EXIT_CODES}
    exit $run_exit_code
    }}"""


_SECONDS_PER_TIME_UNIT = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}


def _invocation_time(log: str, host_run: float) -> float | None:
    """The time of the invocation in seconds from the JSON report of
    iree-benchmark-module in `log`, rounded to the millisecond, or None if
    there is no plausible one: none, negative or longer than the host measured
    around the whole run.
    """
    start = log.find("{")
    if start < 0:
        return None
    try:
        report, _ = json.JSONDecoder().raw_decode(log, start)
        (benchmark,) = report["benchmarks"]
        invocation = round(
            benchmark["real_time"] * _SECONDS_PER_TIME_UNIT[benchmark["time_unit"]], 3
        )
    except (ValueError, KeyError, TypeError):
        return None
    if not 0 <= invocation <= host_run:
        return None
    return invocation


def _pull_profile(remote_dir: str, local_output_dir: Path) -> str | None:
    """Pull the CSV the on-device export wrote, returning why there is none, if
    there is none.
    """
    status, exit_codes = adb.shell_exit_code(f"cat {remote_dir}/{_PROFILE_EXIT_CODES}")
    if status != 0:
        return f"the profiling left no exit codes:\n{exit_codes}"
    capture_exit_code, csvexport_exit_code = exit_codes.split()
    if capture_exit_code != "0":
        # tracy-capture redraws its progress line with carriage returns.
        log = _device_log(remote_dir, _CAPTURE_LOG).replace("\r", "\n")
        return f"tracy-capture exited {capture_exit_code}:\n{log}"
    if csvexport_exit_code != "0":
        log = _device_log(remote_dir, _CSVEXPORT_LOG)
        return f"tracy-csvexport exited {csvexport_exit_code}:\n{log}"
    try:
        adb.pull([f"{remote_dir}/{_PROFILE_CSV}"], local_output_dir)
    except AdbError as err:
        return f"could not pull the CSV tracy-csvexport wrote:\n{err}"
    return None


def _device_log(remote_dir: str, name: str) -> str:
    """A log left in `remote_dir`, for an error message."""
    _, log = adb.shell_exit_code(f"cat {remote_dir}/{name}")
    return log
