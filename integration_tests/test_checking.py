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

from integration_tests.stages.artifacts import GeneratedTokenInfo, GenerationTurn
from integration_tests.stages.checking import AccuracyError, _check_generation_turn

_IMAGE = 7
_PROMPT = (1, 2, _IMAGE, _IMAGE, _IMAGE, 3, 4)


def _turn(tmp_path: Path, image_token_id: int | None) -> GenerationTurn:
    rng = np.random.default_rng(0)
    # [1, padded length, vocab]
    logits = rng.normal(size=(1, 8, 16)).astype(np.float32)
    np.save(tmp_path / "reference.npy", logits)
    # The device's logits: off at the image tokens only.
    actual = logits.copy()
    actual[:, 2:5] += 10.0
    np.save(tmp_path / "actual.npy", actual)
    return GenerationTurn(
        prompt_file=tmp_path / "prompt.txt",
        max_new_tokens=1,
        prompt_ids=_PROMPT,
        prefill_length=len(_PROMPT),
        generated=(GeneratedTokenInfo(selected_id=5, runner_up_id=6, margin=1.0),),
        prefill_logits_file=tmp_path / "reference.npy",
        image_token_id=image_token_id,
    )


def test_prefill_logits_skip_image_tokens(tmp_path: Path) -> None:
    turn = _turn(tmp_path, _IMAGE)
    _check_generation_turn(
        turn, _PROMPT, (5,), tmp_path / "actual.npy", 1e-3, 1e-3, 0.1
    )


def test_prefill_logits_without_image_token_check_every_position(
    tmp_path: Path,
) -> None:
    turn = _turn(tmp_path, None)
    with pytest.raises(AccuracyError, match="7 prefilled positions"):
        _check_generation_turn(
            turn, _PROMPT, (5,), tmp_path / "actual.npy", 1e-3, 1e-3, 0.1
        )
