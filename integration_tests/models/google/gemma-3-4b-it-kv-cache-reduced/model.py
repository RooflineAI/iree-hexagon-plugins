# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gemma 3 generation with two SigLIP blocks and both attention types.

The first two vision blocks cover patch input, the block boundary and
projection. Keep both decoder transitions and the original final sliding
layer for a clear token margin after the image prompt.
"""

from pathlib import Path

import torch

from integration_tests.models.layer_subset import (
    keep_kv_cache_layers,
    keep_layers,
    load_parent,
)

PARENT = "google/gemma-3-4b-it-kv-cache"


def get_model() -> torch.nn.Module:
    lm = load_parent(PARENT).get_model()
    tower = lm.encoder.tower.vision_tower
    vision = getattr(tower, "vision_model", tower)
    keep_layers(vision, "encoder.layers", [0, 1], config=vision.config)
    return keep_kv_cache_layers(lm, "layers", [0, 1, 5, 33])


def get_hf_model() -> tuple[str, str]:
    return load_parent(PARENT).get_hf_model()


def get_tokenizer_json() -> Path:
    return load_parent(PARENT).get_tokenizer_json()
