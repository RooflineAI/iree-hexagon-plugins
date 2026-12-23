# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the fixed-size Gemma 4 vision adapter against Transformers."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

from integration_tests.models.google.gemma4_vlm import _ImageFeatures


# FIXME(#196): Use the host marker once it implies smoke.
@pytest.mark.smoke
@torch.no_grad()
def test_unpadded_vision_matches_transformers():
    # The eager and compiled integration paths share the adapter. Use a small
    # upstream tower here to check patch order, positions and pooling separately.
    config = Gemma4VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        position_embedding_size=24,
        standardize=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        tower = Gemma4VisionModel(config).eval()
        tower.std_bias.normal_()
        tower.std_scale.normal_()
        tower.patch_embedder.position_embedding_table.normal_()
        image = torch.rand(1, 3, 384, 384)
    backbone = SimpleNamespace(vision_tower=tower, embed_vision=torch.nn.Identity())
    adapter = _ImageFeatures(SimpleNamespace(model=backbone), side=384)

    # Extract patches independently in raster order, channels last.
    p = config.patch_size
    patches = image.unfold(2, p, p).unfold(3, p, p)
    pixels = patches.permute(0, 2, 3, 4, 5, 1).reshape(1, -1, 3 * p * p)
    positions = torch.tensor([[(x, y) for y in range(24) for x in range(24)]])
    expected = tower(pixel_values=pixels, pixel_position_ids=positions)
    torch.testing.assert_close(adapter(image).pooler_output, expected.last_hidden_state)
