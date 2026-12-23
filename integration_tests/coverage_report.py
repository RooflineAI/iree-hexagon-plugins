# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Coverage report of the Hexagon runtime from the integration tests' profiles.

pytest writes it at the end of a session with --coverage-dir=DIR, into
DIR/report/ (see conftest.py).

Reports two sides separately:
  dsp  the DSP skel, dsp/rt and the HMX ukernels
  arm  the ARM driver and the iree-run-llm/vlm frontends in tools/
Writes <side>/html/index.html for each, the per-file and per-line coverage of
all tests together. Each test's own profiles stay in DIR/<test>/.

llvm-cov can only read profiles together with the binaries that wrote them, so
pytest copies the runtime package it ran with to DIR/runtime.zip, and the
report reads the binaries from there.

Needs no Bazel, so it also runs on a machine that only runs the tests: it uses
the Android NDK's llvm-profdata and llvm-cov and reads the sources from this
checkout. Code from other repositories isn't reported (see IGNORE_REGEX).
pytest's --llvm-profdata and --llvm-cov replace the NDK's tools.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Where pytest puts the runtime package and the report within --coverage-dir.
RUNTIME_ZIP_NAME = "runtime.zip"
REPORT_DIR_NAME = "report"
# Code left out of the reports:
# - generated sources (FastRPC stub and skeleton)
# - the coverage build's glue
# - code from other repositories, under external/: i
#   SDK and IREE headers, and the stb_image decoder
IGNORE_REGEX = (
    r"(^|/)bazel-out/|(^|/)plugins/runtime/hexagon/dsp/coverage\.c$"
    r"|(^|/)external/"
)
# The coverage kinds shown in summaries.
KINDS = ("lines", "functions", "branches")


class CoverageReportError(Exception):
    pass


@dataclass
class Side:
    name: str
    profile_glob: str  # within a test's profile directory
    objects: list[Path]  # binaries with the coverage mapping


@dataclass
class Tools:
    profdata: Path
    cov: Path


@dataclass
class Total:
    """Coverage of one side over all tests."""

    side: str
    tests: int
    html: Path
    totals: dict  # llvm-cov export's "totals": lines, functions, branches, ...

    def cell(self, kind: str) -> str:
        entry = self.totals[kind]
        return f"{entry['percent']:.1f}% ({entry['covered']}/{entry['count']})"

    def line(self) -> str:
        return f"{self.side}: " + ", ".join(
            f"{kind} {self.cell(kind)}" for kind in KINDS
        )


def summary_markdown(totals: list[Total]) -> str:
    """The totals as a Markdown table, e.g. for a GitHub job summary."""
    rows = [
        "### Runtime coverage",
        "",
        "| Side | Tests | Lines | Functions | Branches |",
        "| --- | --- | --- | --- | --- |",
    ]
    for total in totals:
        cells = " | ".join(total.cell(kind) for kind in KINDS)
        rows.append(f"| {total.side} | {total.tests} | {cells} |")
    return "\n".join(rows) + "\n\n"


def _run(*args: object) -> str:
    result = subprocess.run(
        [str(a) for a in args], capture_output=True, text=True, cwd=REPO_ROOT
    )
    if result.returncode != 0:
        raise CoverageReportError(
            f"{' '.join(str(a) for a in args[:2])} failed:\n{result.stderr}"
        )
    return result.stdout


# Where the build looks for the NDK. Keep in sync with android_ndk_detect in
# MODULE.bazel.
NDK_DIRS = (
    Path("/opt/android-sdk/ndk/28.2.13676358"),
    Path("/usr/local/lib/android/sdk/ndk/28.2.13676358"),
)


def _ndk_tools() -> Tools:
    """llvm-profdata and llvm-cov of the Android NDK the runtime was built with.
    They read the DSP side's profiles too: llvm-cov works for any target, and
    the Hexagon tools are LLVM 19 like NDK 28. Takes $ANDROID_NDK_HOME if the
    build's NDK isn't installed. An NDK whose profile format differs makes
    llvm-profdata fail with an error about the version."""
    candidates = list(NDK_DIRS)
    if os.environ.get("ANDROID_NDK_HOME"):
        candidates.append(Path(os.environ["ANDROID_NDK_HOME"]))
    for ndk in candidates:
        bin_dir = ndk / "toolchains/llvm/prebuilt/linux-x86_64/bin"
        if (bin_dir / "llvm-cov").exists():
            return Tools(profdata=bin_dir / "llvm-profdata", cov=bin_dir / "llvm-cov")
    raise CoverageReportError(
        "Android NDK not found in "
        + ", ".join(str(d) for d in candidates)
        + "; set ANDROID_NDK_HOME"
    )


def _report(side: Side, tools: Tools, tests: list[Path], out: Path) -> Total | None:
    profiles = [p for test in tests for p in sorted(test.glob(side.profile_glob))]
    if not profiles:
        return None
    side_dir = out / side.name
    side_dir.mkdir(parents=True)
    profdata = side_dir / f"{side.name}.profdata"
    _run(tools.profdata, "merge", "-sparse", *profiles, "-o", profdata)
    cov_args = [
        f"-instr-profile={profdata}",
        # The binaries name their sources relative to the build's root.
        f"-compilation-dir={REPO_ROOT}",
        f"-ignore-filename-regex={IGNORE_REGEX}",
        side.objects[0],
        *[f"-object={o}" for o in side.objects[1:]],
    ]
    _run(
        tools.cov, "show", "-format=html", f"-output-dir={side_dir / 'html'}", *cov_args
    )
    summary = json.loads(_run(tools.cov, "export", "-summary-only", *cov_args))
    return Total(
        side=side.name,
        tests=sum(1 for test in tests if any(test.glob(side.profile_glob))),
        html=side_dir / "html" / "index.html",
        totals=summary["data"][0]["totals"],
    )


def generate(coverage_dir: Path, tools: Tools | None = None) -> list[Total]:
    """Write the report of the profiles in coverage_dir
    to coverage_dir/report/, replacing an earlier one.
    Uses the NDK's llvm-profdata and llvm-cov unless tools is given."""
    runtime_zip = coverage_dir / RUNTIME_ZIP_NAME
    if not runtime_zip.exists():
        raise CoverageReportError(
            f"{runtime_zip} is missing; pytest --coverage-dir writes it"
        )
    tests = sorted(
        d for d in coverage_dir.iterdir() if d.is_dir() and any(d.glob("*.profraw"))
    )
    if not tests:
        raise CoverageReportError(f"no test profiles in {coverage_dir}")

    if tools is None:
        tools = _ndk_tools()

    out = coverage_dir / REPORT_DIR_NAME
    shutil.rmtree(out, ignore_errors=True)

    totals = []
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(runtime_zip) as package:
            package.extractall(tmp)
        package_dir = Path(tmp)
        sides = [
            Side(
                name="dsp",
                profile_glob="dsp.profraw",
                objects=[package_dir / "lib/hexagon/libhexagon_dsp_skel.so"],
            ),
            Side(
                name="arm",
                profile_glob="arm-*.profraw",
                # Every binary the driver is linked into: iree-run-module and
                # the others, and the tools.
                objects=sorted((package_dir / "bin").glob("iree-*")),
            ),
        ]
        for side in sides:
            total = _report(side, tools, tests, out)
            if total is not None:
                totals.append(total)
    return totals
