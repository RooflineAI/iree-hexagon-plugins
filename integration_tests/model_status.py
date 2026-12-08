# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The status of the important models in a CI run, as badges.

The important models carry the mark `badge` in their model.yaml. Two steps,
because only the first needs the test environment:

  collect  in a test job, after the tests: reads the pytest output of
           `pytest integration_tests/ -v -rA` and writes the status of each
           important model as JSON.
  render   in build.yml's model-status job, on main: turns the JSON of the
           test job (CI uses test-bazel's alone) into the badges (one SVG per model, and models.svg with
           all of them), status.json and a README.md, which that job publishes
           on the branch ci-status.

A model's status is the worst of its tests' (see STATUSES). Given several
jobs, render merges them the same way, so a model passes only when it passes
in every job that ran it. This module imports only the standard library at the top: the job that
renders has no venv, so collect imports the test suite's modules itself.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

BADGE_MARK = "badge"


@dataclasses.dataclass(frozen=True)
class Status:
    name: str
    color: str


# Worst first. "not run" is last: a model counts as not run only when no test
# (or job) has a result for it.
FAILING = Status("failing", "#e05d44")
# Red like FAILING: an expected failure is still a failure at a glance; the
# label tells the two apart.
KNOWN_FAILURE = Status("known failure", "#e05d44")
SKIPPED = Status("skipped", "#9f9f9f")
PASSING = Status("passing", "#4c1")
NOT_RUN = Status("not run", "#9f9f9f")
STATUSES = (FAILING, KNOWN_FAILURE, SKIPPED, PASSING, NOT_RUN)
_BY_NAME = {status.name: status for status in STATUSES}

# pytest's outcomes (perf_compare.OUTCOMES) as statuses. An XFAIL is a
# recorded expected_outcome that the log confirmed. test_models.py calls
# pytest.xfail only after the failure, so there is no XPASS; one would mean
# that a recorded failure is stale.
_OUTCOME_STATUS = {
    "FAILED": FAILING,
    "ERROR": FAILING,
    "XPASS": FAILING,
    "XFAIL": KNOWN_FAILURE,
    "SKIPPED": SKIPPED,
    "PASSED": PASSING,
}


def worst(statuses: Iterable[Status]) -> Status:
    """The first of `statuses` in STATUSES' order; NOT_RUN for none."""
    return min(statuses, key=STATUSES.index, default=NOT_RUN)


def model_status(
    test_ids: Sequence[str], outcomes: Mapping[str, Iterable[str]]
) -> dict[str, object]:
    """The status of a model with the tests `test_ids`, from the outcomes of
    perf_compare.parse_outcomes, and the outcomes of each test."""
    tests = {test_id: sorted(outcomes.get(test_id, ())) for test_id in test_ids}
    status = worst(
        _OUTCOME_STATUS[outcome] for found in tests.values() for outcome in found
    )
    return {"status": status.name, "tests": tests}


def collect(log: Path, job: str) -> dict[str, object]:
    """The status of each model marked `badge`, in the pytest output `log`."""
    # Only here: render must not need the test suite's dependencies.
    from integration_tests.modeltree import discover
    from integration_tests.perf_compare import parse_outcomes

    outcomes = parse_outcomes(log.read_text(errors="replace"))
    models = {
        spec.name: model_status(spec.device_test_ids(), outcomes)
        for spec in discover.load_all()
        if BADGE_MARK in spec.marks
    }
    return {"job": job, "models": models}


# Badge geometry, after the flat badges of shields.io: Verdana 11 px, white
# text with a 1 px shadow, 5 px padding. Text widths are estimates; textLength
# stretches the text to them, so a badge looks the same without Verdana.
_HEIGHT = 20
_PAD = 5
_LABEL_COLOR = "#555"
_FONT = "Verdana,Geneva,DejaVu Sans,sans-serif"
_NARROW = dict.fromkeys("ijlI|!.,:;'", 3.6) | dict.fromkeys("frt()[] -/", 4.6)
_WIDE = dict.fromkeys("mwMW", 10.5) | dict.fromkeys("ABCDEGHKNOQRUVXYZ", 7.6)


def text_width(text: str) -> float:
    """Estimated width in px of `text` in Verdana 11 px."""
    return sum(_NARROW.get(char, _WIDE.get(char, 6.8)) for char in text)


def _text(x: float, y: float, width: float, text: str, anchor: str = "middle") -> str:
    """Text with a shadow, `width` wide, anchored at `x`."""
    common = (
        f'text-anchor="{anchor}" font-size="11" textLength="{width:.1f}" '
        'lengthAdjust="spacingAndGlyphs"'
    )
    text = escape(text)
    return (
        f'<text x="{x:.1f}" y="{y + 1:.1f}" fill="#010101" fill-opacity=".3" '
        f"{common}>{text}</text>"
        f'<text x="{x:.1f}" y="{y:.1f}" fill="#fff" {common}>{text}</text>'
    )


def _row(
    y: float,
    label: str,
    status: Status,
    label_w: float,
    status_w: float,
    left_align: bool = False,
) -> str:
    """One badge at height `y`: `label` on grey, the status on its color."""
    left = label_w + 2 * _PAD
    right = status_w + 2 * _PAD
    baseline = y + 14
    label_text = (
        _text(_PAD, baseline, text_width(label), label, anchor="start")
        if left_align
        else _text(left / 2, baseline, text_width(label), label)
    )
    return (
        f'<rect y="{y}" width="{left:.1f}" height="{_HEIGHT}" fill="{_LABEL_COLOR}"/>'
        f'<rect x="{left:.1f}" y="{y}" width="{right:.1f}" height="{_HEIGHT}" '
        f'fill="{status.color}"/>'
        + label_text
        + _text(left + right / 2, baseline, text_width(status.name), status.name)
    )


def _svg(width: float, height: float, title: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.1f}" '
        f'height="{height}" role="img" aria-label="{escape(title)}">'
        f"<title>{escape(title)}</title>"
        f'<g font-family="{_FONT}">{body}</g></svg>\n'
    )


def badge_svg(label: str, status: Status) -> str:
    """A flat badge: `label` | status."""
    label_w, status_w = text_width(label), text_width(status.name)
    width = label_w + status_w + 4 * _PAD
    title = f"{label}: {status.name}"
    return _svg(width, _HEIGHT, title, _row(0, label, status, label_w, status_w))


def table_svg(rows: Sequence[tuple[str, Status]], footer: str) -> str:
    """One badge per row, the columns aligned, with `footer` below in grey."""
    label_w = max((text_width(label) for label, _ in rows), default=0.0)
    status_w = max((text_width(status.name) for _, status in rows), default=0.0)
    width = max(label_w + status_w + 4 * _PAD, text_width(footer) * 10 / 11)
    pitch = _HEIGHT + 2
    body = "".join(
        _row(index * pitch, label, status, label_w, status_w, left_align=True)
        for index, (label, status) in enumerate(rows)
    )
    footer_y = len(rows) * pitch + 12
    body += (
        f'<text x="0" y="{footer_y}" fill="#777" font-size="10">{escape(footer)}</text>'
    )
    title = "; ".join(f"{label}: {status.name}" for label, status in rows)
    return _svg(width, footer_y + 4, title or footer, body)


def merge(jobs: Sequence[Mapping[str, object]]) -> dict[str, dict[str, object]]:
    """By model, its status over all `jobs` (collect's output) and each job's."""
    merged: dict[str, dict[str, object]] = {}
    for job in sorted(jobs, key=lambda job: job["job"]):
        for name, result in job["models"].items():
            entry = merged.setdefault(name, {"jobs": {}})
            entry["jobs"][job["job"]] = result["status"]
    for entry in merged.values():
        entry["status"] = worst(_BY_NAME[s] for s in entry["jobs"].values()).name
    return merged


def render(
    jobs: Sequence[Mapping[str, object]],
    output: Path,
    *,
    run_url: str,
    commit: str,
    date: str,
) -> dict[str, dict[str, object]]:
    """Write the badges, status.json and README.md of `jobs` to `output`."""
    models = merge(jobs)
    footer = ", ".join(part for part in (f"main {commit[:10]}".strip(), date) if part)
    rows = [(name, _BY_NAME[entry["status"]]) for name, entry in models.items()]
    if not rows:
        # No test job left a status: the build or the device setup failed.
        rows = [("models", NOT_RUN)]
    output.mkdir(parents=True, exist_ok=True)
    (output / "models.svg").write_text(table_svg(rows, footer))
    for name, entry in models.items():
        path = output / "badges" / f"{name}.svg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(badge_svg(name, _BY_NAME[entry["status"]]))
    status = {"run": run_url, "commit": commit, "date": date, "models": models}
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    job_names = sorted({job for entry in models.values() for job in entry["jobs"]})
    lines = [
        "# Model status on main",
        "",
        f"The important models (mark `{BADGE_MARK}` in their model.yaml) in "
        f"[this run]({run_url}) of commit `{commit}`, {date}. Written by CI; "
        "every main run replaces this branch with a single commit.",
        "",
        "| model | status | " + " | ".join(job_names) + " |",
        "|---|---|" + "---|" * len(job_names),
    ]
    for name, entry in models.items():
        jobs_cells = " | ".join(
            entry["jobs"].get(job, NOT_RUN.name) for job in job_names
        )
        lines.append(
            f"| {name} | ![{entry['status']}](badges/{name}.svg) | {jobs_cells} |"
        )
    (output / "README.md").write_text("\n".join(lines) + "\n")
    return models


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    collect_parser = commands.add_parser("collect", help="in a test job")
    collect_parser.add_argument("--log", type=Path, required=True)
    collect_parser.add_argument("--job", required=True, help="e.g. test-bazel")
    collect_parser.add_argument("--output", type=Path, required=True)
    render_parser = commands.add_parser("render", help="from collect's JSON")
    render_parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="searched for collect's JSON files; may be missing",
    )
    render_parser.add_argument("--output", type=Path, required=True)
    render_parser.add_argument("--run-url", default="")
    render_parser.add_argument("--commit", default="")
    render_parser.add_argument(
        "--date",
        default=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "collect":
        result = collect(args.log, args.job)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        for name, entry in result["models"].items():
            print(f"{name}: {entry['status']}")
        return 0
    paths = sorted(args.input_dir.rglob("*.json")) if args.input_dir.exists() else []
    jobs = [json.loads(path.read_text()) for path in paths]
    models = render(
        jobs, args.output, run_url=args.run_url, commit=args.commit, date=args.date
    )
    for name, entry in models.items():
        print(f"{name}: {entry['status']} {entry['jobs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
