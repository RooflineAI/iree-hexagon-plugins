# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gemma 4 image and text generation with both cached and shared KV layers.

Two identical vision blocks keep the patch input, block boundary and
final pooling path at the full image resolution.
"""

from pathlib import Path

import torch

from integration_tests.models.google.gemma4_reduced import reduce_decoder
from integration_tests.models.layer_subset import (
    keep_layers,
    load_parent,
    rebuild_kv_cache,
)

PARENT = "google/gemma-4-E2B-vlm-kv-cache"


def get_model() -> torch.nn.Module:
    lm = load_parent(PARENT).get_model()
    keep_layers(lm.encoder.tower.vision_tower, "encoder.layers", [0, 1])
    reduce_decoder(lm.model)
    rebuild_kv_cache(lm)
    return lm


def get_hf_model() -> tuple[str, str]:
    return load_parent(PARENT).get_hf_model()


def get_tokenizer_json() -> Path:
    return load_parent(PARENT).get_tokenizer_json()
