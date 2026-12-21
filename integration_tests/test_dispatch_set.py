# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Each reduced entry compiles every executable its parent compiles.

One test per entry whose `model.py` sets `PARENT`, e.g.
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

pytestmark = pytest.mark.dispatch_set


def _parent_of(spec: ModelSpec) -> str | None:
    """The `PARENT` a reduced entry's `model.py` names, if any."""
    return getattr(load_model_source(spec), "PARENT", None)


def _pairs(config: pytest.Config) -> list[tuple[ModelSpec, ModelSpec]]:
    """(parent, reduced entry) for every entry that sets `PARENT`.

    With `--model`, only the pairs that one of the named entries is part of.
    """
    specs = {spec.name: spec for spec in discover.load_all()}
    named = set(config.getoption("--model") or ())
    pairs = []
    for spec in specs.values():
        parent = _parent_of(spec)
        if parent is None:
            continue
        if named and not named & {parent, spec.name}:
            continue
        pairs.append((specs[parent], spec))
    return pairs


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "compiles" not in metafunc.fixturenames:
        return
    run_skipped = metafunc.config.getoption("--run-skipped")
    params = []
    for parent, reduced in _pairs(metafunc.config):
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
        params.append(pytest.param(compiles, marks=marks, id=reduced.name))
    metafunc.parametrize("compiles", params)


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
