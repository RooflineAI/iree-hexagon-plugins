# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compare the run times of a test session against the latest main runs.

Reads the pytest output of `pytest integration_tests/ -v -rA`. A test that runs
a module with iree-benchmark-module has one time, `run`, under its id. A test
that generates tokens with iree-run-llm has more, each compared on its own as
`<id>:<name>`: `prefill` and `decode_per_token` of its first prompt, and
`prefill_turn2` and `decode_per_token_turn2` of a second (see
`_GENERATION_TIMES`).
The recent runs are the same job of the latest completed main runs, read from
their GitHub logs with `gh`. The average of a case's run times in them is the
baseline it is compared against; their min-max spread is shown next to it.
The thresholds to be used are set as cmd line arguments.
Exits 1 when a case is slower than the fail threshold, 0 otherwise.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import json
import os
import re
import statistics
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from tabulate import tabulate

from integration_tests.stages.running import RUN_CASES

# GitHub prefixes every line of a job log with "<time> ", and `gh run view
# --log` with "<job>\t<step>\t<time> "; the API's log starts with a BOM.
_GITHUB_PREFIX = re.compile(r"^﻿?(?:[^\t]*\t[^\t]*\t)?\d{4}-\d\d-\d\dT\S+Z ")
_SECTION = re.compile(r"^=+ (.+?) =+$")
_TEST_HEADER = re.compile(r"^_+ test_model_on_device\[(.+)\] _+$")
# Printed by test_models.py under "timings:".
_RUN_TIME = re.compile(r"^  run: ([0-9.]+)s$")
# Printed by test_models.py under "generation timings:", one per line.
_TIME = re.compile(r"^  (\w+): ([0-9.]+)s$")
# The generation timings that are compared: iree-run-llm's own times of prefill
# and of one decode step, of the first prompt and of the second, which
# continues the sequence: prefill at a start position, and decode over a longer
# history. Not `generate`, the host's wall clock around the whole run, which
# includes the adb round trip and loading the module.
_GENERATION_TIMES = (
    "prefill",
    "decode_per_token",
    "prefill_turn2",
    "decode_per_token_turn2",
)
# The outcomes of test_model_on_device: `-v` prints each test's as it
# finishes, in the first section; -rA's short summary repeats them, except that
# it only counts the skipped tests, by reason. A test that fails in teardown
# has two, e.g. PASSED and ERROR.
OUTCOMES = ("PASSED", "FAILED", "ERROR", "SKIPPED", "XFAIL", "XPASS")
_PROGRESS = re.compile(
    rf"^\S+::test_model_on_device\[(.+)\] ({'|'.join(OUTCOMES)})(?: |$)"
)
_SUMMARY = re.compile(
    rf"^({'|'.join(OUTCOMES)}) \S+::test_model_on_device\[(.+?)\](?: - .*)?$"
)


def _is_timed(case_id: str) -> bool:
    """Whether the run time of a test id is comparable: Tracy and malloc debug might distort it."""
    # Longest name first: "parallel-profile" also ends with "-profile".
    for run_case in sorted(RUN_CASES, key=lambda case: len(case.name), reverse=True):
        if case_id.endswith(f"-{run_case.name}"):
            return not (run_case.profile or run_case.debug_malloc)
    return False


class LogParseError(ValueError):
    """The log is not the output of a single pytest session."""


def parse_outcomes(text: str) -> dict[str, set[str]]:
    """By test id, the outcomes of test_model_on_device in pytest's `-v -rA`
    output (see OUTCOMES). A test the log does not name, e.g. because the
    session died before it, is missing."""
    section = None
    outcomes: dict[str, set[str]] = {}
    for raw_line in text.splitlines():
        line = _GITHUB_PREFIX.sub("", raw_line, count=1).rstrip()
        if match := _SECTION.match(line):
            section = match.group(1)
        elif section == "test session starts" and (match := _PROGRESS.match(line)):
            outcomes.setdefault(match.group(1), set()).add(match.group(2))
        elif section == "short test summary info" and (match := _SUMMARY.match(line)):
            outcomes.setdefault(match.group(2), set()).add(match.group(1))
    return outcomes


def parse_log(text: str) -> dict[str, float]:
    """The run times in seconds of the passed, timed tests in pytest's `-rA`
    output, by test id, and by `<test id>:<name>` for a generation time.

    A failed test prints its timings too, in FAILURES; only the PASSES section
    is read, and a test only counts when the short summary says PASSED.

    Raises LogParseError when a test id has a second run time, e.g. because
    the log holds more than one session, and when timed tests passed but none
    has a run time: then the output format changed under this parser.
    """
    section = None
    case_id = None
    in_timings = False
    in_generation_timings = False
    # By test id, the times found for it, under their keys.
    times: dict[str, dict[str, float]] = {}

    def add(key: str, seconds: float) -> None:
        assert case_id is not None
        case_times = times.setdefault(case_id, {})
        if key in case_times:
            raise LogParseError(f"second run time for {key}")
        case_times[key] = seconds

    for raw_line in text.splitlines():
        line = _GITHUB_PREFIX.sub("", raw_line, count=1).rstrip()
        if match := _SECTION.match(line):
            section = match.group(1)
            case_id = None
            continue
        if section == "PASSES":
            if match := _TEST_HEADER.match(line):
                case_id = match.group(1)
                in_timings = in_generation_timings = False
            elif line == "timings:":
                in_timings = case_id is not None
            elif line == "generation timings:":
                in_generation_timings = case_id is not None
            elif in_timings and (match := _RUN_TIME.match(line)):
                add(case_id, float(match.group(1)))
                in_timings = False
            elif in_generation_timings:
                if match := _TIME.match(line):
                    if match.group(1) in _GENERATION_TIMES:
                        add(f"{case_id}:{match.group(1)}", float(match.group(2)))
                else:
                    in_generation_timings = False
    passed = {
        case for case, outcomes in parse_outcomes(text).items() if "PASSED" in outcomes
    }
    timed = {case for case in passed if _is_timed(case)}
    run_times = {
        key: seconds for case in timed for key, seconds in times.get(case, {}).items()
    }
    if timed and not run_times:
        raise LogParseError(
            "no run time found for any passed test; did the 'timings:' or "
            "'generation timings:' output of test_models.py change?"
        )
    return run_times


def _parse_file(path: Path) -> dict[str, float]:
    try:
        return parse_log(path.read_text(errors="replace"))
    except LogParseError as err:
        raise LogParseError(f"{path}: {err}") from err


@dataclasses.dataclass(frozen=True)
class CIRun:
    # The GitHub run id, or the log file it was read from.
    label: str
    run_times: dict[str, float]


def _gh_api(endpoint: str, *args: str) -> str:
    """One GitHub REST request"""
    # using gh run view sends several requests, of which we are only interested in one
    return subprocess.run(
        ["gh", "api", f"repos/{{owner}}/{{repo}}/actions/{endpoint}", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def fetch_recent_runs(
    job: str, workflow: str, branch: str, count: int, runs_searched: int
) -> list[CIRun]:
    """fetch `job` in the latest `count` completed push runs of `branch` that have
    run times, newest first and parses their log. Only the latest `runs_searched` runs are looked
    at.

    The run executing this is still in progress, so it is never among them.
    """
    print(f"Fetching up to {runs_searched} runs of {job} on {branch} from GitHub")
    # fetch latest runs for branch
    runs = json.loads(
        _gh_api(
            f"workflows/{workflow}/runs?branch={branch}&event=push"
            f"&status=completed&per_page={runs_searched}"
        )
    )["workflow_runs"]
    recent_runs = []
    for run in runs:
        run_id = str(run["id"])
        # fetch jobs of the run
        jobs = json.loads(_gh_api(f"runs/{run_id}/jobs?per_page=100"))["jobs"]
        # look up the job id. There is only 1 job with matching name. Jobs of
        # the reusable ci.yml are named "<caller job> / <job>"; older runs
        # name them plainly.
        job_ids = [
            entry["id"]
            for entry in jobs
            if entry["name"] == job or entry["name"].endswith(f" / {job}")
        ]
        if not job_ids:
            # e.g. a startup_failure run has no jobs
            continue
        if len(job_ids) > 1:
            raise LookupError(
                f"{branch} run {run_id} has {len(job_ids)} jobs named {job}"
            )
        (job_id,) = job_ids
        try:
            # and fetch the logs
            # The log holds the colour codes of the output.
            log = _gh_api(f"jobs/{job_id}/logs", "--allow-escape-sequences")
        except subprocess.CalledProcessError:
            # Skipped jobs and expired logs have nothing to download.
            continue
        try:
            run_times = parse_log(log)
        except LogParseError as err:
            raise LogParseError(f"{branch} run {run_id}: {err}") from err
        if run_times:
            recent_runs.append(CIRun(run_id, run_times))
        if len(recent_runs) == count:
            break
    return recent_runs


def read_recent_runs_from_files(paths: Sequence[Path], count: int) -> list[CIRun]:
    """The logs at `paths`, newest first, as recent runs; the ones without run
    times are skipped, like in `fetch_recent_runs`."""
    recent_runs = [CIRun(str(path), _parse_file(path)) for path in paths[:count]]
    return [run for run in recent_runs if run.run_times]


@dataclasses.dataclass(frozen=True)
class Thresholds:
    warn_percent: float
    fail_percent: float
    min_delta_s: float  # everything change below is considered noise


class Verdict(enum.StrEnum):
    FAIL = "FAIL"
    WARN = "WARN"
    OK = "ok"
    FASTER = "faster"
    NEW = "new"
    # Timed in the recent runs but not in this session: removed, renamed,
    # failed or no longer comparable.
    MISSING = "MISSING"


@dataclasses.dataclass(frozen=True)
class Row:
    case_id: str
    # None for a case this session has no time for.
    current: float | None
    # The average over the recent runs that have the case; None for a case
    # none of them has.
    baseline: float | None
    # Min and max over the recent runs that have the case.
    spread: tuple[float, float] | None
    verdict: Verdict

    @property
    def percent(self) -> float | None:
        # A baseline of 0 is an invocation below the millisecond resolution.
        if not self.baseline or self.current is None:
            return None
        return 100.0 * (self.current - self.baseline) / self.baseline


def _verdict(
    current: float | None, baseline: float | None, thresholds: Thresholds
) -> Verdict:
    if current is None:
        return Verdict.MISSING
    if baseline is None:
        return Verdict.NEW
    delta = current - baseline
    if abs(delta) < thresholds.min_delta_s:
        return Verdict.OK
    if baseline == 0:
        return Verdict.FAIL if delta > 0 else Verdict.OK
    percent = 100.0 * delta / baseline
    if percent >= thresholds.fail_percent:
        return Verdict.FAIL
    if percent >= thresholds.warn_percent:
        return Verdict.WARN
    if percent <= -thresholds.warn_percent:
        return Verdict.FASTER
    return Verdict.OK


# build comparison table
def compare(
    current: dict[str, float],
    recent_runs: Sequence[CIRun],
    thresholds: Thresholds,
) -> list[Row]:
    """Each case against the average of its times in `recent_runs`, which also
    give the usual spread."""
    recent_cases = set().union(*(run.run_times.keys() for run in recent_runs))
    rows = []
    for case_id in sorted(current.keys() | recent_cases):
        history = [
            run.run_times[case_id] for run in recent_runs if case_id in run.run_times
        ]
        seconds = current.get(case_id)
        baseline = statistics.fmean(history) if history else None
        rows.append(
            Row(
                case_id=case_id,
                current=seconds,
                baseline=baseline,
                spread=(min(history), max(history)) if history else None,
                verdict=_verdict(seconds, baseline, thresholds),
            )
        )
    return rows


_TABLE_HEADER = ("case", "baseline", "spread", "current", "change", "verdict")
_TABLE_ALIGN = ("left", "right", "right", "right", "right", "left")


def _format_table(rows: Sequence[Row], recent_runs: Sequence[CIRun]) -> str:
    """A plain-text table with aligned columns, for the terminal and log."""
    cells = [
        (
            row.case_id,
            "-" if row.baseline is None else f"{row.baseline:.3f}s",
            "-" if row.spread is None else f"{row.spread[0]:.3f}-{row.spread[1]:.3f}s",
            "-" if row.current is None else f"{row.current:.3f}s",
            "-" if row.percent is None else f"{row.percent:+.1f}%",
            str(row.verdict),
        )
        for row in rows
    ]
    title = (
        f"Performance against the average of the last {len(recent_runs)} main "
        f"run(s), {', '.join(run.label for run in recent_runs)}: a plain case "
        "is one invocation, timed on the device by iree-benchmark-module; "
        ":prefill and :decode_per_token, and the same with _turn2 of the "
        "second prompt, are iree-run-llm's own times"
    )
    # The cells are formatted already; tabulate must not reparse them.
    table = tabulate(cells, _TABLE_HEADER, colalign=_TABLE_ALIGN, disable_numparse=True)
    return f"{title}\n\n{table}\n"


def _annotate(rows: Sequence[Row]) -> None:
    """GitHub annotations for the rows that changed or are missing."""
    for row in rows:
        if row.verdict is Verdict.MISSING:
            print(
                f"::notice title=performance case missing::{row.case_id}: timed in "
                f"the recent main runs (average {row.baseline:.3f}s), but not "
                "in this run (removed, renamed or failed?)"
            )
        elif row.verdict in (Verdict.FAIL, Verdict.WARN):
            level = "error" if row.verdict is Verdict.FAIL else "warning"
            print(
                f"::{level} title=performance regression::{row.case_id}: "
                f"{row.baseline:.3f}s -> {row.current:.3f}s ({row.percent:+.1f}%)"
            )
        elif row.verdict is Verdict.FASTER:
            print(
                f"::notice title=performance improvement::{row.case_id}: "
                f"{row.baseline:.3f}s -> {row.current:.3f}s ({row.percent:+.1f}%)"
            )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--current", type=Path, required=True, help="pytest output of this session"
    )
    parser.add_argument(
        "--baseline-log",
        type=Path,
        action="append",
        default=[],
        help="pytest output or GitHub job log to compare against (repeatable): "
        "their average is the baseline, they give the spread;"
        " skips fetching main runs with gh",
    )
    parser.add_argument(
        "--job",
        default=os.environ.get("GITHUB_JOB"),
        help="job to compare against (test-bazel or test-cmake) (default: $GITHUB_JOB) ",
    )
    parser.add_argument("--workflow", default="build.yml")
    parser.add_argument("--branch", default="main")
    parser.add_argument(
        "--num-recent-runs",
        type=int,
        required=True,
        help="how many main runs give the baseline (their average) and the spread",
    )
    parser.add_argument(
        "--max-runs-searched",
        type=int,
        required=True,
        help="how many runs to look through for --num-recent-runs to find completed runs",
    )
    parser.add_argument("--warn-percent", type=float, required=True)
    parser.add_argument("--fail-percent", type=float, required=True)
    parser.add_argument(
        "--min-delta-s",
        type=float,
        required=True,
        help="a case is only flagged when it is slower by both the percentage "
        "and this many seconds",
    )
    args = parser.parse_args(argv)
    if not args.baseline_log and args.job is None:
        parser.error("--job (or $GITHUB_JOB) is required to fetch main runs")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        current = _parse_file(args.current)
        if not current:
            print(
                f"::warn title=performance check::{args.current}: no timed test found"
            )
            return 0
        if args.baseline_log:
            recent_runs = read_recent_runs_from_files(
                args.baseline_log, args.num_recent_runs
            )
        else:
            recent_runs = fetch_recent_runs(
                args.job,
                args.workflow,
                args.branch,
                args.num_recent_runs,
                args.max_runs_searched,
            )
    except (LogParseError, LookupError) as err:
        print(f"::error title=performance check::{err}")
        return 1
    except subprocess.CalledProcessError as err:
        print(f"::error title=performance check::gh failed: {err.stderr.strip()}")
        return 1
    if not recent_runs:
        print(
            f"::error title=performance check::no {args.branch} run with run times found"
        )
        return 1

    thresholds = Thresholds(
        warn_percent=args.warn_percent,
        fail_percent=args.fail_percent,
        min_delta_s=args.min_delta_s,
    )
    rows = compare(current, recent_runs, thresholds)
    print(_format_table(rows, recent_runs))
    _annotate(rows)
    return 1 if any(row.verdict is Verdict.FAIL for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
