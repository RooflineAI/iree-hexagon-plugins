# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Host tests of `model_status.py` and the outcome parser it shares with
`perf_compare.py`. No device; marked smoke, so CI runs them on every PR."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from integration_tests import model_status
from integration_tests.modeltree import discover
from integration_tests.perf_compare import parse_outcomes

pytestmark = pytest.mark.smoke

_REPO = Path(__file__).resolve().parents[1]
_TEST = "integration_tests/test_models.py::test_model_on_device"

# The shape of `pytest -v -rA` output as GitHub's job log holds it: a
# timestamp before every line. "b" is skipped, which the summary only counts;
# "d" fails in teardown after passing; "e" never ran.
_LOG = "\n".join(
    f"2026-12-08T10:53:44.0865404Z {line}"
    for line in (
        "=================== test session starts ===================",
        "collecting ... collected 4 items",
        f"{_TEST}[a-hexagon-vtcm-hmx-parallel] PASSED [ 25%]",
        f"{_TEST}[b-hexagon-vtcm-hmx-parallel] SKIPPED [ 50%]",
        f"{_TEST}[c-hexagon-vtcm-hmx-parallel] XFAIL [ 75%]",
        f"{_TEST}[d-hexagon-vtcm-hmx-parallel] PASSED [100%]",
        f"{_TEST}[d-hexagon-vtcm-hmx-parallel] ERROR [100%]",
        "========================= PASSES ==========================",
        f"{_TEST}[a-hexagon-vtcm-hmx-parallel] FAILED in captured output",
        "================= short test summary info =================",
        f"PASSED {_TEST}[a-hexagon-vtcm-hmx-parallel]",
        "SKIPPED [1] integration_tests/test_models.py: model.yaml skip: why",
        f"XFAIL {_TEST}[c-hexagon-vtcm-hmx-parallel] - COMPILE_FAILURE: x [y]",
        f"PASSED {_TEST}[d-hexagon-vtcm-hmx-parallel]",
        f"ERROR {_TEST}[d-hexagon-vtcm-hmx-parallel] - teardown",
        "========= 2 passed, 1 skipped, 1 xfailed, 1 error =========",
    )
)


def _ids(*models: str) -> list[str]:
    return [f"{model}-hexagon-vtcm-hmx-parallel" for model in models]


def test_parse_outcomes() -> None:
    assert parse_outcomes(_LOG) == {
        "a-hexagon-vtcm-hmx-parallel": {"PASSED"},
        "b-hexagon-vtcm-hmx-parallel": {"SKIPPED"},
        "c-hexagon-vtcm-hmx-parallel": {"XFAIL"},
        "d-hexagon-vtcm-hmx-parallel": {"PASSED", "ERROR"},
    }


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        (("a",), "passing"),
        (("b",), "skipped"),
        (("c",), "known failure"),
        (("d",), "failing"),
        (("e",), "not run"),
        # A model's status is the worst of its tests'.
        (("a", "c"), "known failure"),
        (("a", "d"), "failing"),
        (("a", "e"), "passing"),
    ],
)
def test_model_status(models: tuple[str, ...], expected: str) -> None:
    assert model_status.model_status(_ids(*models), parse_outcomes(_LOG)) == {
        "status": expected,
        "tests": {
            test_id: sorted(parse_outcomes(_LOG).get(test_id, ()))
            for test_id in _ids(*models)
        },
    }


def _job(job: str, **statuses: str) -> dict[str, object]:
    return {
        "job": job,
        "models": {
            f"org/{name}": {"status": status, "tests": {}}
            for name, status in statuses.items()
        },
    }


def test_merge_takes_the_worst_job_with_a_result() -> None:
    merged = model_status.merge(
        [
            _job("test-cmake", a="passing", b="failing", c="not run"),
            _job("test-bazel", a="passing", b="passing", c="passing"),
        ]
    )
    assert {name: entry["status"] for name, entry in merged.items()} == {
        "org/a": "passing",
        "org/b": "failing",
        "org/c": "passing",
    }
    assert merged["org/b"]["jobs"] == {"test-bazel": "passing", "test-cmake": "failing"}


def test_render(tmp_path: Path) -> None:
    jobs = [_job("test-bazel", a="passing", b="known failure")]
    model_status.render(
        jobs, tmp_path, run_url="https://run", commit="0123456789abcdef", date="today"
    )
    for svg in ("models.svg", "badges/org/a.svg", "badges/org/b.svg"):
        root = ET.fromstring((tmp_path / svg).read_text())
        assert root.tag == "{http://www.w3.org/2000/svg}svg"
    title = ET.fromstring((tmp_path / "models.svg").read_text()).find(
        "{http://www.w3.org/2000/svg}title"
    )
    assert title.text == "org/a: passing; org/b: known failure"
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["models"]["org/b"] == {
        "jobs": {"test-bazel": "known failure"},
        "status": "known failure",
    }
    readme = (tmp_path / "README.md").read_text()
    assert "| org/a | ![passing](badges/org/a.svg) | passing |" in readme


def test_render_without_results(tmp_path: Path) -> None:
    model_status.main(
        ["render", "--input-dir", str(tmp_path / "missing"), "--output", str(tmp_path)]
    )
    title = ET.fromstring((tmp_path / "models.svg").read_text()).find(
        "{http://www.w3.org/2000/svg}title"
    )
    assert title.text == "models: not run"


def test_collect_reads_the_marked_models(tmp_path: Path) -> None:
    marked = [spec for spec in discover.load_all() if "badge" in spec.marks]
    assert marked, "no model.yaml carries the mark badge"
    log = tmp_path / "pytest-output.log"
    test_id = marked[0].device_test_ids()[0]
    log.write_text(f"=== test session starts ===\n{_TEST}[{test_id}] PASSED [ 1%]\n")
    models = model_status.collect(log, "test-bazel")["models"]
    assert list(models) == [spec.name for spec in marked]
    assert models[marked[0].name]["status"] == "passing"


def test_render_needs_only_the_standard_library() -> None:
    """The job that renders has no venv: importing the module must not import
    the test suite's dependencies."""
    code = (
        "import sys, integration_tests.model_status; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "('yaml', 'dacite', 'tabulate', 'torch', 'pytest') "
        "or m.startswith('integration_tests.')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "['integration_tests.model_status']"
