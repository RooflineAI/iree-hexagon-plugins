# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""What the host and the phone spend a session's time on.

Every span is timed on the host: the host lane is the prefetcher's worker
(import, compile, encode), the phone lane the adb calls that push a test's
files and run it. At the end of the session the spans become a Mermaid gantt
chart in the GitHub job summary, with one row per lane.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import threading
import time
from collections.abc import Generator

HOST = "Host"
PHONE = "Phone"
# Mermaid gantt has four task styles (no tag, active, done, crit), colored to
# match a square emoji, which the legend uses. Import and push share one: they
# are on different lanes.
_KINDS = {
    "import": ("", "🟦"),
    "compile": ("done", "🟩"),
    "encode": ("active", "🟧"),
    "push": ("", "🟦"),
    "run": ("crit", "🟪"),
}
# A bar is labeled with its number when the number likely fits inside it.
# Mermaid lays the chart out at the page's width, unknown here, so assume a
# typical job summary: its time axis spans the width less 150 px of padding,
# and a digit of its 11 px font is about 7 px wide.
_ASSUMED_AXIS_PX = 1200 - 150
_DIGIT_PX = 7
_CONFIG = {
    "theme": "base",
    "themeVariables": {
        "taskBkgColor": "#55acee",
        "taskBorderColor": "#55acee",
        "activeTaskBkgColor": "#f4900c",
        "activeTaskBorderColor": "#f4900c",
        "doneTaskBkgColor": "#78b159",
        "doneTaskBorderColor": "#78b159",
        "critBkgColor": "#aa8ed6",
        "critBorderColor": "#aa8ed6",
    },
    # compact: the spans of a lane share one row, as they never overlap.
    "gantt": {"displayMode": "compact"},
}


@dataclasses.dataclass(frozen=True)
class Span:
    lane: str
    kind: str
    name: str
    start: float
    end: float


_lock = threading.Lock()
_spans: list[Span] = []


@contextlib.contextmanager
def span(lane: str, kind: str, name: str) -> Generator[None, None, None]:
    """Records the time the body takes, also when it raises."""
    start = time.time()
    try:
        yield
    finally:
        end = time.time()
        with _lock:
            _spans.append(Span(lane, kind, name, start, end))


def spans() -> list[Span]:
    with _lock:
        return list(_spans)


def _subjects(recorded: list[Span]) -> dict[Span, str]:
    """The model each span belongs to. Host spans are named after the model
    (with the compile case after a space); phone spans after the test case's
    directory, which starts with the model's name, `/` replaced by `_`."""
    models = {s.name.split(" ")[0] for s in recorded if s.lane == HOST}
    prefixes = sorted(models, key=len, reverse=True)

    def subject(s: Span) -> str:
        if s.lane == HOST:
            return s.name.split(" ")[0]
        return next(
            (m for m in prefixes if s.name.startswith(m.replace("/", "_") + "_")),
            s.name,
        )

    return {s: subject(s) for s in recorded}


def summary_markdown(recorded: list[Span]) -> str:
    """A Mermaid gantt chart of `recorded` (one row per lane), a legend with
    the total time per kind, and a table of what the bars' numbers are."""
    lines = [
        "### Integration test timeline",
        "",
        "```mermaid",
        f"%%{{init: {json.dumps(_CONFIG)}}}%%",
        "gantt",
        # x: milliseconds since the epoch (X takes whole seconds only).
        "    dateFormat x",
        "    axisFormat %H:%M:%S",
        "    todayMarker off",
    ]
    # Each model gets a number, the same on both lanes, so a model's chain
    # (import, compile, push, run) can be followed across them; the table
    # below explains the numbers. A number is shown on the bars wide enough
    # for it: labels of short bars land next to them and overlap.
    subjects = _subjects(recorded)
    numbers: dict[str, int] = {}
    for s in sorted(recorded, key=lambda s: s.start):
        numbers.setdefault(subjects[s], len(numbers) + 1)
    wall = (
        max(s.end for s in recorded) - min(s.start for s in recorded)
        if recorded
        else 0.0
    )
    for lane in (HOST, PHONE):
        lines.append(f"    section {lane}")
        for s in sorted((s for s in recorded if s.lane == lane), key=lambda s: s.start):
            # A bar needs a name; Mermaid's entity for a space shows none.
            number = str(numbers[subjects[s]])
            bar_px = (s.end - s.start) / wall * _ASSUMED_AXIS_PX if wall else 0.0
            labeled = bar_px >= len(number) * _DIGIT_PX + 4
            name = number if labeled else "#nbsp;"
            # convert to milliseconds, round to int as only int numbers are supported
            start, end = round(s.start * 1000), round(s.end * 1000)
            tag = _KINDS.get(s.kind, ("", ""))[0]
            lines.append(f"    {name} :{tag + ', ' if tag else ''}{start}, {end}")
    # end of plot
    lines += ["```", ""]
    if not recorded:
        return "\n".join(lines)

    legend = " · ".join(
        f"{emoji} {kind} {sum(s.end - s.start for s in recorded if s.kind == kind) / 60:.1f} min"
        for kind, (_, emoji) in _KINDS.items()
    )
    # summary tables
    lines += [f"{legend} · wall {wall / 60:.1f} min", ""]
    lines += ["<details><summary>What the bars are</summary>", ""]
    kinds = [k for k in _KINDS if any(s.kind == k for s in recorded)]
    lines += [
        "| # | model | " + " | ".join(f"{k} (s)" for k in kinds) + " |",
        "|---:|---|" + "---:|" * len(kinds),
    ]
    for subject, number in numbers.items():
        seconds = [
            sum(
                s.end - s.start
                for s in recorded
                if s.kind == k and subjects[s] == subject
            )
            for k in kinds
        ]
        cells = " | ".join(f"{x:.1f}" if x else "" for x in seconds)
        lines.append(f"| {number} | {subject} | {cells} |")
    lines.append("")
    lines += ["</details>", ""]
    return "\n".join(lines)
