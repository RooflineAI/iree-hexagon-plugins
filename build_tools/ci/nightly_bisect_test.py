# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Host tests of nightly_bisect.py: .venv/bin/pytest build_tools/ci/"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from nightly_bisect import (
    MODEL_TEST,
    Item,
    failed_items,
    git_bisect,
    nightly_failures,
    parse_outcomes,
    slower_than_threshold,
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def history(tmp_path: Path) -> tuple[Path, list[str]]:
    """Commits 0..10 on main; each writes its number into `n`."""
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "-b", "main", str(repo))
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@invalid")
    shas = []
    for i in range(11):
        (repo / "n").write_text(f"{i}\n")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", f"commit {i}")
        shas.append(_git(repo, "rev-parse", "HEAD"))
    return repo, shas


def _check(
    first_bad: int, skip: tuple[int, ...] = (), abort: int | None = None
) -> list[str]:
    """A `git bisect run` command over the number in `n`: bad from
    `first_bad` on, 125 (skip) for `skip`, 128 (stop) for `abort`."""
    script = (
        "n=$(cat n); "
        + "".join(f'[ "$n" = {s} ] && exit 125; ' for s in skip)
        + (f'[ "$n" = {abort} ] && exit 128; ' if abort is not None else "")
        + f'[ "$n" -lt {first_bad} ]'
    )
    return ["sh", "-c", script]


@pytest.mark.parametrize("first_bad", [1, 2, 5, 9, 10])
def test_git_bisect_finds_the_first_bad_commit(history, first_bad: int) -> None:
    repo, shas = history
    assert git_bisect(shas[0], shas[10], _check(first_bad), cwd=repo) == [
        shas[first_bad]
    ]
    # The checkout is back where it was.
    assert _git(repo, "rev-parse", "HEAD") == shas[10]


def test_git_bisect_with_skipped_commits_returns_the_candidates(history) -> None:
    repo, shas = history
    candidates = git_bisect(shas[0], shas[10], _check(6, skip=(5,)), cwd=repo)
    assert candidates == [shas[5], shas[6]]


def test_git_bisect_stopped_returns_what_it_narrowed_down(history) -> None:
    repo, shas = history
    candidates = git_bisect(shas[0], shas[10], _check(3, abort=5), cwd=repo)
    # Stopped at its first step: everything after the good commit is suspect.
    assert candidates == shas[1:]


def test_slower_than_threshold() -> None:
    thresholds = {"fail_percent": 10, "min_delta_s": 0.005}
    assert slower_than_threshold(1.2, 1.0, thresholds)
    assert not slower_than_threshold(1.05, 1.0, thresholds)
    # Below the noise floor, whatever the percentage.
    assert not slower_than_threshold(0.004, 0.001, thresholds)
    assert slower_than_threshold(0.01, 0.0, thresholds)


def test_perf_item_runs_its_test() -> None:
    item = Item("perf", "google/gemma-3-270m-it-generate:decode_per_token")
    assert item.node_id == f"{MODEL_TEST}[google/gemma-3-270m-it-generate]"
    test = Item("test", f"{MODEL_TEST}[micro/a-run]")
    assert test.node_id == test.id


_LOG = f"""\
============================= test session starts ==============================
{MODEL_TEST}[micro/a-run] PASSED
=========================== short test summary info ============================
PASSED {MODEL_TEST}[micro/a-run]
FAILED {MODEL_TEST}[micro/b-run] - AssertionError: output mismatch
ERROR {MODEL_TEST}[micro/c-run-external] - AdbError: device offline
SKIPPED [1] integration_tests/conftest.py:12: model.yaml skip
ERROR integration_tests/test_kv_cache.py - ImportError: no module
================== 1 failed, 1 passed, 2 errors in 3.21s =======================
"""


def test_parse_outcomes() -> None:
    outcomes = parse_outcomes(_LOG)
    assert outcomes[f"{MODEL_TEST}[micro/a-run]"] == "PASSED"
    assert outcomes[f"{MODEL_TEST}[micro/b-run]"] == "FAILED"
    assert outcomes[f"{MODEL_TEST}[micro/c-run-external]"] == "ERROR"


def test_failed_items(tmp_path: Path) -> None:
    (tmp_path / "pytest-output.log").write_text(_LOG)
    (tmp_path / "perf-fails.json").write_text(json.dumps(["micro/a-run"]))
    items, unbisectable = failed_items("bazel", tmp_path)
    assert items == sorted(
        [
            Item("test", f"{MODEL_TEST}[micro/b-run]"),
            Item("test", f"{MODEL_TEST}[micro/c-run-external]"),
            Item("perf", "micro/a-run"),
        ]
    )
    assert unbisectable == ["test-bazel: ERROR integration_tests/test_kv_cache.py"]


def test_failed_items_without_output(tmp_path: Path) -> None:
    assert failed_items("cmake", tmp_path) == ([], [])


def test_nightly_failures_finds_the_failed_job(tmp_path: Path) -> None:
    passed = f"=== short test summary info ===\nPASSED {MODEL_TEST}[micro/a-run]\n"
    (tmp_path / "test-bazel-output").mkdir()
    (tmp_path / "test-bazel-output/pytest-output.log").write_text(passed)
    (tmp_path / "test-cmake-output").mkdir()
    (tmp_path / "test-cmake-output/pytest-output.log").write_text(_LOG)
    system, items, _ = nightly_failures(tmp_path)
    assert system == "cmake"
    assert Item("test", f"{MODEL_TEST}[micro/b-run]") in items


def test_nightly_failures_without_failed_tests(tmp_path: Path) -> None:
    system, items, unbisectable = nightly_failures(tmp_path)
    assert (system, items) == (None, [])
    assert "no test or performance case did" in unbisectable[0]
