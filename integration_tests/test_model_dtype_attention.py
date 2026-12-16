# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Host tests of `model_dtype_attention` (`stages/importing.py`), the
decomposition of scaled_dot_product_attention the import uses."""

from __future__ import annotations

import pytest
import torch

from integration_tests.stages import importing


def _qkv(length: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return tuple(
        torch.randn(1, 4, length, 16, generator=generator).to(torch.float16)
        for _ in range(3)
    )


def test_query_blocks_give_the_same_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query, key, value = _qkv(64)
    whole = importing.model_dtype_attention(query, key, value)
    # Scores [4, 64, 64] in f32 are 64 KiB: a 16 KiB limit gives 4 blocks.
    monkeypatch.setattr(importing, "_MAX_SCORES_BYTES", 16 * 1024)
    assert importing._query_blocks(query, key, None, False) == 4
    blocked = importing.model_dtype_attention(query, key, value)
    torch.testing.assert_close(blocked, whole, rtol=0.0, atol=0.0)
    assert blocked.stride() == whole.stride()


def test_masked_and_causal_attention_are_not_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query, key, _ = _qkv(64)
    monkeypatch.setattr(importing, "_MAX_SCORES_BYTES", 16 * 1024)
    mask = torch.ones(64, 64, dtype=torch.bool)
    assert importing._query_blocks(query, key, mask, False) == 1
    assert importing._query_blocks(query, key, None, True) == 1


def test_unmasked_attention_matches_torch() -> None:
    query, key, value = _qkv(64)
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.float(), key.float(), value.float()
    )
    actual = importing.model_dtype_attention(query, key, value)
    torch.testing.assert_close(actual.float(), expected, rtol=1e-2, atol=1e-2)
