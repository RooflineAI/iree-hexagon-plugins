# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the SigLIP speedups independently of the adapted eager reference."""

import pytest
import torch

from integration_tests.models.google.gemma3_vlm import _pad_mlp, _PatchLinear

# FIXME(#196): Use the host marker once it implies smoke.
pytestmark = pytest.mark.smoke


@torch.no_grad()
def test_patch_projection_matches_strided_convolution():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        conv = torch.nn.Conv2d(3, 32, kernel_size=14, stride=14)
        image = torch.randn(1, 3, 28, 42)
    torch.testing.assert_close(_PatchLinear(conv)(image), conv(image))


@torch.no_grad()
def test_zero_padding_preserves_mlp():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        mlp = torch.nn.Sequential()
        mlp.add_module("fc1", torch.nn.Linear(32, 4304))
        mlp.add_module("act", torch.nn.GELU(approximate="tanh"))
        mlp.add_module("fc2", torch.nn.Linear(4304, 32))
        inputs = torch.randn(1, 4, 32)
        expected = mlp(inputs)
        _pad_mlp(mlp)
    assert mlp.fc1.out_features == mlp.fc2.in_features == 4352
    torch.testing.assert_close(mlp(inputs), expected)
