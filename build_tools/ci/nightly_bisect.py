#!/usr/bin/env python3
# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Find the first commit that broke a failed nightly run, with git bisect.

The nightly (.github/workflows/nightly.yml) tests main HEAD. When a test job
fails, one `git bisect run` between the last good commit and HEAD finds the
first commit at which anything that failed in the nightly fails: a failed test,
or a case slower than the performance check's fail threshold. nightly_act.py
then restores main to the commit before it. Which commit broke which test is
not worked out: main is reset to the last good commit either way.

Subcommands:

  run    In CI (the bisect job in nightly.yml), on a runner that can build and
         reach the phone. Reruns the failures with the nightly's own build
         first, to tell flaky failures from real ones, then bisects the real
         ones and writes bisect-result.json.
  check  One bisect step, called by `git bisect run` on the commit checked
         out: builds it and runs what failed. Exits 0 when everything passes,
         1 when something fails, and 128 (git bisect stops) when the build
         fails or times out, or a test gives no outcome, e.g. because the phone
         went away. Every commit built in its own PR, so either points at the
         runner or the build setup, not at the commit; the bisect then ends
         with the range it narrowed down so far.
  step   Runs the given tests once with the given build, without building,
         to try out a step locally.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path

# `run` copies this script out of the repository, since `git bisect` checks
# out commits that may not have it, and points the copy back with this.
REPO_ROOT = Path(
    os.environ.get("NIGHTLY_BISECT_REPO") or Path(__file__).resolve().parents[2]
)
# For integration_tests.perf_compare, of the commit checked out.
sys.path.insert(0, str(REPO_ROOT))

SYSTEMS = ("bazel", "cmake")
# The trailer nightly_act.py writes into the commit that restores main. That
# commit's tree is one that passed, so a later bisect starts from it.
RESTORE_TRAILER = "Nightly-Restore"
# The test that runs a model on the device; the performance cases are its ids.
MODEL_TEST = "integration_tests/test_models.py::test_model_on_device"
# pytest -rA short summary lines.
_OUTCOME = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS) (\S+)(?: - .*)?$")
_PR_IN_SUBJECT = re.compile(r"\(#(\d+)\)$")
# Exit codes of `check`, as `git bisect run` reads them.
GOOD, BAD, STOP = 0, 1, 128


@dataclasses.dataclass(frozen=True, order=True)
class Item:
    """One thing that failed in the nightly: a test, or a performance case."""

    kind: str  # "test" (a pytest node id) or "perf" (a perf_compare case id)
    id: str

    @property
    def node_id(self) -> str:
        """The pytest node id that runs this item."""
        if self.kind == "test":
            return self.id
        # A case id is the test id, plus ":<time>" for a generation time.
        return f"{MODEL_TEST}[{self.id.split(':', 1)[0]}]"

    def to_json(self) -> dict[str, str]:
        return dataclasses.asdict(self)

    @staticmethod
    def from_json(data: dict[str, str]) -> Item:
        return Item(data["kind"], data["id"])


# --- git and GitHub ----------------------------------------------------------


def git(*args: str, cwd: Path = REPO_ROOT) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def gh_api(endpoint: str) -> object:
    """One GitHub REST GET, as parsed JSON."""
    out = subprocess.run(
        ["gh", "api", f"repos/{{owner}}/{{repo}}/{endpoint}"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out)


def find_good(bad: str) -> str:
    """The last commit known to pass: the one the latest release was built
    from (a release needs a fully green nightly), or a later commit that
    restored main to a tree that passed."""
    good = gh_api("releases/latest")["target_commitish"]  # type: ignore[index]
    git("cat-file", "-e", f"{good}^{{commit}}")
    restores = git(
        "log",
        "--first-parent",
        "--format=%H",
        f"--grep=^{RESTORE_TRAILER}: ",
        f"{good}..{bad}",
    ).split()
    return restores[0] if restores else good


def commit_info(sha: str) -> dict[str, object]:
    """What nightly_act.py needs about a commit: its PR, title and author."""
    subject = git("log", "-1", "--format=%s", sha)
    body = git("log", "-1", "--format=%B", sha)
    pr = None
    author = None
    try:
        merged = [p for p in gh_api(f"commits/{sha}/pulls") if p.get("merged_at")]  # type: ignore[union-attr]
        if merged:
            pr = merged[0]["number"]
            author = merged[0]["user"]["login"]
    except subprocess.CalledProcessError:
        pass
    if pr is None and (match := _PR_IN_SUBJECT.search(subject)):
        pr = int(match.group(1))
    return {
        "sha": sha,
        "subject": subject,
        "pr": pr,
        "author": author,
        "restore": f"\n{RESTORE_TRAILER}: " in f"\n{body}",
    }


def git_bisect(
    good: str,
    bad: str,
    command: Sequence[str],
    cwd: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
) -> list[str]:
    """Runs `git bisect run command` between `good` and `bad` on the first
    parents, and returns the commits that may be the first bad one, oldest
    first: one, unless commits next to it were skipped, or the bisect was
    stopped. Leaves the checkout where it was."""
    git("bisect", "start", "--first-parent", bad, good, cwd=cwd)
    try:
        subprocess.run(["git", "bisect", "run", *command], cwd=cwd, env=env)
        first_bad = git("rev-parse", "refs/bisect/bad", cwd=cwd)
        goods = set(
            git(
                "for-each-ref", "--format=%(objectname)", "refs/bisect/good-*", cwd=cwd
            ).split()
        )
    finally:
        git("bisect", "reset", cwd=cwd)
    commits = git(
        "rev-list", "--first-parent", "--reverse", f"{good}..{bad}", cwd=cwd
    ).split()
    end = commits.index(first_bad)
    start = max(
        (i + 1 for i, sha in enumerate(commits[:end]) if sha in goods), default=0
    )
    return commits[start : end + 1]


# --- pytest output -----------------------------------------------------------


def parse_outcomes(text: str) -> dict[str, str]:
    """The outcome of each test in pytest's `-rA` short summary, by node id."""
    outcomes = {}
    for line in text.splitlines():
        if match := _OUTCOME.match(line.rstrip()):
            outcomes[match.group(2)] = match.group(1)
    return outcomes


def failed_items(system: str, log_dir: Path) -> tuple[list[Item], list[str]]:
    """The failed tests and slow performance cases of one test job, from the
    pytest-output.log and perf-fails.json it uploaded, and the failures that
    can't be bisected (a test file that failed to import)."""
    items: list[Item] = []
    unbisectable: list[str] = []
    log = log_dir / "pytest-output.log"
    if not log.is_file():
        return [], []
    for node, outcome in parse_outcomes(log.read_text(errors="replace")).items():
        if outcome not in ("FAILED", "ERROR"):
            continue
        if "::" in node:
            items.append(Item("test", node))
        else:
            # A file that failed to import: there is no test to rerun.
            unbisectable.append(f"test-{system}: {outcome} {node}")
    perf_fails = log_dir / "perf-fails.json"
    if perf_fails.is_file():
        items += [Item("perf", case) for case in json.loads(perf_fails.read_text())]
    return sorted(set(items)), unbisectable


def nightly_failures(logs_in: Path) -> tuple[str | None, list[Item], list[str]]:
    """The build system whose test job failed, what failed in it and what
    cannot be bisected, from the test-<system>-output artifacts in `logs_in`.
    test-cmake only runs after test-bazel passed, so at most one has
    failures."""
    for system in SYSTEMS:
        items, unbisectable = failed_items(system, logs_in / f"test-{system}-output")
        if items or unbisectable:
            return system, items, unbisectable
    return (
        None,
        [],
        [
            "the nightly failed, but no test or performance case did "
            "(a test job that failed before running pytest, e.g. without the phone?)"
        ],
    )


def slower_than_threshold(current: float, baseline: float, thresholds: dict) -> bool:
    """perf_compare's FAIL verdict. Kept here, since `check` runs with the
    perf_compare.py of an older commit, which may not have the same API."""
    delta = current - baseline
    if abs(delta) < thresholds["min_delta_s"]:
        return False
    if baseline == 0:
        return delta > 0
    return 100.0 * delta / baseline >= thresholds["fail_percent"]


# --- running tests -----------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Build:
    """The artifacts of one build, laid out as the test jobs use them."""

    build_artifacts: Path
    test_tools: Path

    @property
    def compiler(self) -> Path:
        return self.build_artifacts / "hexagon_compiler_x86_64_linux"

    def unpack(self) -> None:
        """Unpacks the compiler zip, replacing an earlier step's copy."""
        shutil.rmtree(self.compiler, ignore_errors=True)
        with zipfile.ZipFile(self.compiler.with_suffix(".zip")) as archive:
            archive.extractall(self.compiler)
        # zipfile drops the executable bits.
        for tool in (self.compiler / "bin").iterdir():
            tool.chmod(0o755)

    def pytest_args(self) -> list[str]:
        """The tool flags of the test jobs' "Integration tests" step."""
        bin_dir = self.compiler / "bin"
        return [
            f"--iree-compile={bin_dir / 'iree-compile'}",
            f"--iree-encode-parameters={bin_dir / 'iree-encode-parameters'}",
            f"--iree-run-vlm={bin_dir / 'iree-run-vlm'}",
            f"--runtime-zip={self.build_artifacts / 'hexagon_runtime_aarch64_android.zip'}",
            "--runtime-zip-tracy="
            f"{self.build_artifacts / 'hexagon_runtime_aarch64_android_tracy.zip'}",
            f"--device-tools-zip={self.test_tools / 'device_tools_aarch64_android.zip'}",
            f"--lld={bin_dir / 'ld.lld'}",
        ]


class InfraError(RuntimeError):
    """A run that did not produce an outcome for every test, e.g. because
    the phone went away."""


@dataclasses.dataclass
class Runner:
    """Runs items on the checked-out commit, with its own tests."""

    python: Path
    logs: Path
    # By perf case id, the baseline it is compared against.
    baselines: dict[str, float] = dataclasses.field(default_factory=dict)
    thresholds: dict[str, float] = dataclasses.field(default_factory=dict)

    def run(self, build: Build, items: Sequence[Item], label: str) -> dict[Item, bool]:
        """Whether each item passes. A test that does not exist at this
        commit passes: it cannot have been broken yet."""
        sha = git("rev-parse", "HEAD")
        build.unpack()
        nodes = sorted({item.node_id for item in items})
        existing = self._collect(build, nodes)
        outcomes: dict[str, str] = {}
        text = ""
        if existing:
            # As the test jobs do: a full disk fails the tests.
            clean = REPO_ROOT / "integration_tests/device/tools/clean_phone.sh"
            if clean.is_file():
                subprocess.run([str(clean)], check=False)
            proc = subprocess.run(
                [
                    str(self.python),
                    "-m",
                    "pytest",
                    *existing,
                    "-v",
                    "-rA",
                    *build.pytest_args(),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            text = proc.stdout + proc.stderr
            log_path = self.logs / f"{label}-{sha[:10]}.log"
            log_path.write_text(text)
            outcomes = parse_outcomes(text)
            missing = [node for node in existing if node not in outcomes]
            if missing:
                raise InfraError(f"{sha}: no outcome for {missing}, see {log_path}")
        print(
            f"{label} {sha[:10]}: "
            + ", ".join(f"{node}={outcomes.get(node, 'absent')}" for node in nodes)
        )
        run_times = (
            self._run_times(text) if any(i.kind == "perf" for i in items) else {}
        )
        return {
            item: self._passes(item, outcomes.get(item.node_id), run_times)
            for item in items
        }

    def _collect(self, build: Build, nodes: list[str]) -> list[str]:
        files = sorted({node.split("::", 1)[0] for node in nodes})
        files = [f for f in files if (REPO_ROOT / f).is_file()]
        if not files:
            return []
        proc = subprocess.run(
            [
                str(self.python),
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                *files,
                *build.pytest_args(),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        collected = set(proc.stdout.split())
        return [node for node in nodes if node in collected]

    def _run_times(self, text: str) -> dict[str, float]:
        from integration_tests import perf_compare

        try:
            return perf_compare.parse_log(text)
        except perf_compare.LogParseError:
            return {}

    def _passes(
        self, item: Item, outcome: str | None, run_times: dict[str, float]
    ) -> bool:
        if outcome is None:
            return True  # absent at this commit
        if outcome in ("FAILED", "ERROR"):
            return False
        if item.kind == "test" or outcome == "SKIPPED":
            return True
        if item.id not in run_times:
            return False
        baseline = self.baselines.get(item.id)
        return baseline is None or not slower_than_threshold(
            run_times[item.id], baseline, self.thresholds
        )


def build_checkout(system: str, log: Path, timeout_s: float) -> Build | None:
    """Builds the checked-out commit as the CI build job does; None if that
    fails or takes longer than `timeout_s`."""
    if system == "bazel":
        commands = [
            ["build_tools/update_submodules.py"],
            ["build_tools/bazel/build_and_package.sh"],
        ]
    else:
        # Updates the submodules itself.
        commands = [["build_tools/cmake/all_in_one.sh"]]
    deadline = time.monotonic() + timeout_s
    with log.open("w") as out:
        for command in commands:
            try:
                subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=max(1.0, deadline - time.monotonic()),
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as err:
                print(f"build failed, see {log}: {err}")
                return None
    return Build(
        REPO_ROOT / f"build-artifacts-{system}", REPO_ROOT / f"test-tools-{system}"
    )


# --- subcommands -------------------------------------------------------------


def download_nightly_build(system: str, run_id: str, dest: Path) -> Build | None:
    build = Build(dest / f"build-artifacts-{system}", dest / f"test-tools-{system}")
    for name, path in (
        (f"build-artifacts-{system}", build.build_artifacts),
        (f"test-tools-{system}", build.test_tools),
    ):
        proc = subprocess.run(
            ["gh", "run", "download", run_id, "-n", name, "-D", str(path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            print(f"no artifact {name}: {proc.stderr.strip()}")
            return None
    return build


def run(args: argparse.Namespace) -> int:
    args.work = args.work.resolve()
    args.logs = args.logs.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    args.logs.mkdir(parents=True, exist_ok=True)
    bad = git("rev-parse", args.bad)
    result: dict[str, object] = {
        "run_url": args.run_url,
        "good": None,
        "bad": bad,
        "commits": [],
        "first_bad": None,
        "candidates": [],
        "broken": [],
        "flaky": [],
        "unbisectable": [],
        # Why the bisect stopped before narrowing it down to one commit.
        "stopped": None,
    }

    def finish() -> int:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0

    system, items, result["unbisectable"] = nightly_failures(args.logs_in)
    if args.system:
        system = args.system
    if system is None or not items:
        return finish()
    args.system = system

    runner = Runner(python=args.python.resolve(), logs=args.logs)
    perf_items = [item for item in items if item.kind == "perf"]
    if perf_items:
        from integration_tests import perf_compare

        recent = perf_compare.fetch_recent_runs(
            f"test-{system}",
            "nightly.yml",
            "main",
            args.num_recent_runs,
            args.max_runs_searched,
        )
        rows = perf_compare.compare({}, recent, perf_compare.Thresholds(0, 0, 0))
        wanted = {item.id for item in perf_items}
        runner.baselines = {
            row.case_id: row.baseline
            for row in rows
            if row.case_id in wanted and row.baseline is not None
        }
        runner.thresholds = {
            "fail_percent": args.fail_percent,
            "min_delta_s": args.min_delta_s,
        }

    # Flaky check: rerun with the nightly's own build before bisecting.
    head = (
        download_nightly_build(args.system, args.run_id, args.work / "head")
        if args.run_id
        else None
    )
    real = items
    if head is None:
        print("::warning::no build of HEAD to rerun the failures; bisecting all")
    else:
        try:
            rerun = runner.run(head, items, "rerun")
            real = [item for item in items if not rerun[item]]
            result["flaky"] = [item.to_json() for item in items if rerun[item]]
        except InfraError as err:
            print(f"::warning::rerun on HEAD failed, bisecting all: {err}")
    if not real:
        return finish()

    good = git("rev-parse", args.good) if args.good else find_good(bad)
    result["good"] = good
    commits = git("rev-list", "--first-parent", "--reverse", f"{good}..{bad}").split()
    if not commits:
        result["unbisectable"] += [
            f"{item.id}: fails on {bad[:10]}, the last commit known to pass"
            for item in real
        ]
        return finish()
    result["commits"] = [commit_info(sha) for sha in commits]

    state = args.work / "state.json"
    state.write_text(
        json.dumps(
            {
                "system": args.system,
                "items": [item.to_json() for item in real],
                "python": str(runner.python),
                "logs": str(args.logs),
                "results": str(args.work / "results"),
                "build_timeout_s": args.build_timeout_min * 60,
                "baselines": runner.baselines,
                "thresholds": runner.thresholds,
            }
        )
    )
    script = args.work / "nightly_bisect.py"
    shutil.copy(__file__, script)
    candidates = git_bisect(
        good,
        bad,
        [sys.executable, str(script), "check", "--state", str(state)],
        env={**os.environ, "NIGHTLY_BISECT_REPO": str(REPO_ROOT)},
    )
    result["candidates"] = candidates
    result["first_bad"] = candidates[0]
    stopped = args.work / "results" / "stopped.txt"
    if stopped.is_file():
        result["stopped"] = stopped.read_text().strip()
    # What failed at the first bad commit, if the bisect tested it.
    tested = args.work / "results" / f"{candidates[-1]}.json"
    broken = (
        json.loads(tested.read_text())
        if tested.is_file()
        else [item.to_json() for item in real]
    )
    result["broken"] = broken
    return finish()


def check(args: argparse.Namespace) -> int:
    state = json.loads(args.state.read_text())
    sha = git("rev-parse", "HEAD")
    logs = Path(state["logs"])
    build = build_checkout(
        state["system"], logs / f"build-{sha[:10]}.log", state["build_timeout_s"]
    )
    results_dir = Path(state["results"])
    results_dir.mkdir(parents=True, exist_ok=True)

    def stop(reason: str) -> int:
        print(f"::error::{reason}")
        (results_dir / "stopped.txt").write_text(reason + "\n")
        return STOP

    if build is None:
        return stop(f"the build of {sha[:10]} failed or timed out")
    runner = Runner(
        python=Path(state["python"]),
        logs=logs,
        baselines=state["baselines"],
        thresholds=state["thresholds"],
    )
    items = [Item.from_json(item) for item in state["items"]]
    try:
        results = runner.run(build, items, "step")
    except InfraError as err:
        return stop(f"a test of {sha[:10]} gave no outcome ({err})")
    failed = [item.to_json() for item in items if not results[item]]
    (results_dir / f"{sha}.json").write_text(json.dumps(failed))
    return BAD if failed else GOOD


def step(args: argparse.Namespace) -> int:
    args.logs.mkdir(parents=True, exist_ok=True)
    runner = Runner(python=args.python.resolve(), logs=args.logs)
    build = Build(args.build_artifacts.resolve(), args.test_tools.resolve())
    results = runner.run(build, [Item("test", node) for node in args.node], "step")
    for item, passed in results.items():
        print(f"{'PASS' if passed else 'FAIL'} {item.id}")
    return GOOD if all(results.values()) else BAD


# --- command line ------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--python",
        type=Path,
        default=REPO_ROOT / ".venv/bin/python",
        help="the Python with the integration tests' packages",
    )
    common.add_argument(
        "--logs",
        type=Path,
        default=Path("bisect-logs"),
        help="for the output of each build and test run",
    )

    r = sub.add_parser("run", parents=[common], help="rerun, then bisect (in CI)")
    r.add_argument(
        "--system",
        choices=SYSTEMS,
        help="the build whose test job failed (default: the one whose "
        "test-<system>-output has failures)",
    )
    r.add_argument(
        "--logs-in",
        type=Path,
        required=True,
        help="directory holding the test-<system>-output artifact",
    )
    r.add_argument("--bad", default="HEAD", help="the commit the nightly tested")
    r.add_argument(
        "--good",
        help="the last good commit (default: the latest "
        "release's commit, or a later restore of main)",
    )
    r.add_argument("--work", type=Path, default=Path("bisect-work"))
    r.add_argument(
        "--run-id",
        default=os.environ.get("GITHUB_RUN_ID"),
        help="the nightly run, for its build of HEAD",
    )
    r.add_argument(
        "--run-url",
        default="{}/{}/actions/runs/{}".format(
            os.environ.get("GITHUB_SERVER_URL", "https://github.com"),
            os.environ.get("GITHUB_REPOSITORY", ""),
            os.environ.get("GITHUB_RUN_ID", ""),
        ),
    )
    r.add_argument("--out", type=Path, default=Path("bisect-result.json"))
    r.add_argument("--build-timeout-min", type=float, default=60)
    # Keep in sync with the "Performance check" step in ci.yml.
    r.add_argument("--num-recent-runs", type=int, default=5)
    r.add_argument("--max-runs-searched", type=int, default=10)
    r.add_argument("--fail-percent", type=float, default=10)
    r.add_argument("--min-delta-s", type=float, default=0.005)
    r.set_defaults(func=run)

    c = sub.add_parser("check", help="one bisect step (called by git bisect run)")
    c.add_argument("--state", type=Path, required=True)
    c.set_defaults(func=check)

    s = sub.add_parser("step", parents=[common], help="run tests once, locally")
    s.add_argument("--build-artifacts", type=Path, required=True)
    s.add_argument("--test-tools", type=Path, required=True)
    s.add_argument(
        "--node",
        action="append",
        required=True,
        help="pytest node id to run (repeatable)",
    )
    s.set_defaults(func=step)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
