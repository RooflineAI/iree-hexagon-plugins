# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""`mrope_positions` against transformers' `get_rope_index`, on the host.

`mrope_positions` is the closed form the exported prefill computes; the
reference is the Python loop it replaces. No weights: `get_rope_index` only
reads the config and calls a stateless helper.

Marked smoke, so the suite's smoke run (`pytest integration_tests/ -m smoke`,
also CI's on every PR) includes it; it needs no device and takes seconds.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch
from transformers import Qwen3VLConfig
from transformers.models.qwen3_vl import modeling_qwen3_vl as mq

from integration_tests.models.Qwen.qwen3_vl import mrope_positions

_IMAGE_TOKEN = 7
_TEXT_TOKEN = 3


def _reference(
    input_ids: torch.Tensor, merged_grid: tuple[int, int] | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """`Qwen3VLModel.get_rope_index` for batch 1 and at most one image."""
    model = types.SimpleNamespace(config=Qwen3VLConfig())
    model.get_vision_position_ids = types.MethodType(
        mq.Qwen3VLModel.get_vision_position_ids, model
    )
    merge = model.config.vision_config.spatial_merge_size
    grid = None
    if merged_grid is not None:
        h, w = merged_grid
        grid = torch.tensor([[1, h * merge, w * merge]])
    return mq.Qwen3VLModel.get_rope_index(
        model,
        input_ids,
        (input_ids == _IMAGE_TOKEN).long(),
        image_grid_thw=grid,
    )


def _prompt(length: int, image_start: int | None, h: int, w: int) -> torch.Tensor:
    ids = torch.full((1, length), _TEXT_TOKEN, dtype=torch.int64)
    if image_start is not None:
        ids[0, image_start : image_start + h * w] = _IMAGE_TOKEN
    return ids


@pytest.mark.smoke
@pytest.mark.parametrize(
    "length, image_start, h, w",
    [
        pytest.param(10, None, 1, 1, id="no-image"),
        pytest.param(20, 0, 4, 4, id="image-first"),
        pytest.param(30, 5, 2, 3, id="wide-image-middle"),
        pytest.param(30, 5, 3, 2, id="tall-image-middle"),
        pytest.param(21, 5, 4, 4, id="image-last"),
        # As the suite's prompt: an 8x8 image, then text and padding.
        pytest.param(96, 15, 8, 8, id="suite-prompt-padded"),
        pytest.param(40, 3, 1, 1, id="one-token-image"),
    ],
)
def test_mrope_positions_matches_get_rope_index(
    length: int, image_start: int | None, h: int, w: int
) -> None:
    input_ids = _prompt(length, image_start, h, w)
    grid = None if image_start is None else (h, w)
    expected_positions, expected_delta = _reference(input_ids, grid)

    positions, delta = mrope_positions(input_ids, _IMAGE_TOKEN, torch.tensor([h, w]))

    torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
    # get_rope_index's delta is per batch row, [batch, 1].
    torch.testing.assert_close(
        delta, expected_delta.reshape(1).to(delta.dtype), rtol=0, atol=0
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", *sys.argv[1:]]))
