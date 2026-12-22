# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Host tests of the generation check (stages/checking.py), no device needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from integration_tests.modeltree.spec import Tolerances
from integration_tests.stages.artifacts import GeneratedTokenInfo, GenerationTurn
from integration_tests.stages.checking import AccuracyError, _check_generation_turn

# FIXME(#196): Use the host marker once it implies smoke.
pytestmark = pytest.mark.smoke

_IMAGE = 7
_PROMPT = (1, 2, _IMAGE, _IMAGE, _IMAGE, 3, 4)


def _turn(tmp_path: Path) -> GenerationTurn:
    rng = np.random.default_rng(0)
    # [1, padded length, vocab]
    logits = rng.normal(size=(1, 8, 16)).astype(np.float32)
    np.save(tmp_path / "reference.npy", logits)
    np.save(tmp_path / "actual.npy", logits)
    return GenerationTurn(
        prompt_file=tmp_path / "prompt.txt",
        max_new_tokens=1,
        prompt_ids=_PROMPT,
        prefill_length=len(_PROMPT),
        generated=(GeneratedTokenInfo(selected_id=5, runner_up_id=6, margin=1.0),),
        prefill_logits_file=tmp_path / "reference.npy",
        image_token_id=_IMAGE,
    )


_TEXT = Tolerances(atol=0.001, rtol=0.001, relative_l2_percent=0.1)
_IMAGE_LIMITS = Tolerances(atol=0.5, rtol=0.0, relative_l2_percent=10.0)


def _change(path: Path, row: int, delta: float) -> None:
    logits = np.load(path)
    logits[:, row] += delta
    np.save(path, logits)


def test_default_checks_every_real_position(tmp_path: Path) -> None:
    turn = _turn(tmp_path)
    actual = tmp_path / "actual.npy"
    _change(actual, 2, 0.05)
    with pytest.raises(AccuracyError, match="7 prefilled positions"):
        _check_generation_turn(turn, _PROMPT, (5,), actual, _TEXT)


def test_separate_bounds_only_apply_to_image_rows(tmp_path: Path) -> None:
    turn = _turn(tmp_path)
    actual = tmp_path / "actual.npy"
    _change(actual, 7, np.nan)  # Padding.
    _change(actual, 2, 0.05)
    _check_generation_turn(turn, _PROMPT, (5,), actual, _TEXT, _IMAGE_LIMITS)
    _change(actual, 5, 0.05)
    with pytest.raises(AccuracyError, match="4 text positions"):
        _check_generation_turn(turn, _PROMPT, (5,), actual, _TEXT, _IMAGE_LIMITS)


@pytest.mark.parametrize("delta,reason", [(0.4, "exceeds"), (1.0, "allclose")])
def test_image_rows_have_both_checks(tmp_path: Path, delta: float, reason: str) -> None:
    turn = _turn(tmp_path)
    actual = tmp_path / "actual.npy"
    _change(actual, 3, delta)
    with pytest.raises(AccuracyError, match=f"3 image positions.*{reason}"):
        _check_generation_turn(turn, _PROMPT, (5,), actual, _TEXT, _IMAGE_LIMITS)


def test_matching_infinities_fail(tmp_path: Path) -> None:
    turn = _turn(tmp_path)
    actual = tmp_path / "actual.npy"
    for path in (turn.prefill_logits_file, actual):
        _change(path, 3, np.inf)
    with pytest.raises(AccuracyError, match="non-finite"):
        _check_generation_turn(turn, _PROMPT, (5,), actual, _TEXT, _IMAGE_LIMITS)
