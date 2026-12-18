# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Host tests of the float32 activations in `stages/importing.py`.

The import decomposes SiLU and GELU of float16 and bfloat16 models into
float32 formulas, so that the device computes them at the precision torch's
own CPU kernels, and so the reference, use. These tests check that the
formulas agree with those kernels.
"""

from __future__ import annotations

import pytest
import torch

from integration_tests.stages.importing import (
    DEFAULT_DECOMPOSITIONS,
    build_decomposition_table,
    f32_gelu,
    f32_silu,
)

pytestmark = pytest.mark.host

_aten = torch.ops.aten


def _inputs(dtype: torch.dtype) -> torch.Tensor:
    # Includes the range where float16 sigmoid(x) is subnormal (x < -9.7).
    return torch.linspace(-20.0, 20.0, 4001).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_f32_silu_matches_torch(dtype: torch.dtype) -> None:
    x = _inputs(dtype)
    # torch's kernel computes x / (1 + exp(-x)) in float32, a different
    # operation order; allow one rounding step of the narrow type.
    torch.testing.assert_close(f32_silu(x), torch.nn.functional.silu(x))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_f32_gelu_matches_torch(dtype: torch.dtype, approximate: str) -> None:
    x = _inputs(dtype)
    expected = torch.nn.functional.gelu(x, approximate=approximate)
    actual = f32_gelu(x, approximate)
    assert actual.dtype == dtype
    # torch's kernel evaluates the same formula in float32 with its own
    # operation order; allow one rounding step of the narrow type.
    torch.testing.assert_close(actual, expected)


def test_activations_keep_float32_inputs() -> None:
    x = _inputs(torch.float32)
    torch.testing.assert_close(f32_silu(x), torch.nn.functional.silu(x))
    torch.testing.assert_close(
        f32_gelu(x, "tanh"), torch.nn.functional.gelu(x, approximate="tanh")
    )


def test_decomposition_table_uses_float32_activations() -> None:
    table = build_decomposition_table(DEFAULT_DECOMPOSITIONS)
    assert table[_aten.silu.default] is f32_silu
    assert table[_aten.gelu.default] is f32_gelu
