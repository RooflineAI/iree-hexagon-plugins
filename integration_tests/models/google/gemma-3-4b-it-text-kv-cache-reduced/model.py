# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gemma 3 text generation with sliding, sliding, full and sliding attention.

These four layers keep all three transitions in the repeating sequence of
five sliding layers followed by a full-attention layer.
"""

from pathlib import Path

import torch

from integration_tests.models.layer_subset import keep_kv_cache_layers, load_parent

PARENT = "google/gemma-3-4b-it-text-kv-cache"


def get_model() -> torch.nn.Module:
    lm = load_parent(PARENT).get_model()
    return keep_kv_cache_layers(lm, "model.language_model.layers", [0, 1, 5, 6])


def get_tokenizer_json() -> Path:
    return load_parent(PARENT).get_tokenizer_json()
