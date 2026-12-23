# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Each reduced entry compiles every executable its parent compiles.

One test per full model covered by a reduced entry, e.g.
`test_dispatch_set[HuggingFaceTB/SmolLM2-135M-reduced]`. It takes both
models' compiles from the prefetcher, which dumps every compile's
executables, and fails if the reduced entry lacks any of the parent's
(`tools/compare_dispatches.py`). In a run with both models' device tests it
reuses their imports and compiles, and runs between them.
No device is needed, but it compiles the full parent, so it is not in the
smoke set: the nightly runs it, or `pytest -m dispatch_set`.
"""

from __future__ import annotations

import pytest

from integration_tests.modeltree import discover
from integration_tests.modeltree.spec import ModelSpec, load_model_source
from integration_tests.prefetch import Prefetcher
from integration_tests.tools.compare_dispatches import Comparison, read_executables


def _pairs(specs: dict[str, ModelSpec]) -> list[tuple[ModelSpec, ModelSpec]]:
    """Pair each reduced entry with its parent and any additional full models."""
    pairs = []
    for spec in specs.values():
        if "reduced" not in spec.marks:
            continue
        source = load_model_source(spec)
        for full in (source.PARENT, *getattr(source, "ALSO_COVERS", ())):
            pairs.append((specs[full], spec))
    return pairs


@pytest.mark.host
def test_generation_smoke_coverage() -> None:
    """Every active generation entry has a runnable smoke and dispatch pair."""
    specs = {spec.name: spec for spec in discover.load_all()}
    full = {
        s.name
        for s in specs.values()
        if s.generation and s.skip is None and "reduced" not in s.marks
    }
    covered = {
        parent.name
        for parent, reduced in _pairs(specs)
        if reduced.generation and reduced.skip is None
    }
    assert not full - covered, (
        f"Missing reduced generation coverage: {sorted(full - covered)}"
    )


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "compiles" not in metafunc.fixturenames:
        return
    run_skipped = metafunc.config.getoption("--run-skipped")
    params = []
    specs = {spec.name: spec for spec in discover.load_all()}
    named = set(metafunc.config.getoption("--model") or ())
    for parent, reduced in _pairs(specs):
        if named and not named & {parent.name, reduced.name}:
            continue
        skip = [s for s in (parent, reduced) if s.skip is not None]
        marks = [pytest.mark.models(parent.name, reduced.name)]
        if skip and not run_skipped:
            marks.append(pytest.mark.skip(reason=f"{skip[0].name}: model.yaml skip"))
        # The prefetcher counts this test as a user of both compiles, and
        # conftest's _next_to_their_models runs it right before the reduced
        # entry's tests, so the parent's compile can be deleted soon. The two
        # models are close in test order: the tree is sorted by path and the
        # reduced entry is named `<parent>-reduced`, so at most the parent's other
        # siblings (e.g. `-kv-cache`) come in between.
        # Both need to be in the same weights mode (usually external).
        weights = parent.weights[0]
        compiles = ((parent, weights), (reduced, weights))
        case = reduced.name
        if case != f"{parent.name}-reduced":
            case += f"-covers-{parent.name}"
        params.append(pytest.param(compiles, marks=marks, id=case))
    metafunc.parametrize("compiles", params)


@pytest.mark.dispatch_set
def test_dispatch_set(
    compiles: tuple[tuple[ModelSpec, str], tuple[ModelSpec, str]],
    prefetcher: Prefetcher,
    release_compile: None,
) -> None:
    (parent, weights), (reduced, _) = compiles
    comparison = Comparison(
        parent.name,
        reduced.name,
        read_executables(prefetcher.compiled(parent, weights).executables),
        read_executables(prefetcher.compiled(reduced, weights).executables),
    )
    assert not comparison.missing, (
        f"{reduced.name} lacks executables of {parent.name}:\n{comparison}"
    )
