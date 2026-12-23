# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen/Qwen3-4B-kv-cache with only its first two decoder layers.

Its 36 layers are all alike (full attention, no sliding window). Layer 0 reads
the embeddings and layer 1 feeds the final norm, so two layers have every
executable the full model has (test_dispatch_set.py checks it). The KV cache
is built again for the two kept layers.
"""

from pathlib import Path

import torch

from integration_tests.models.layer_subset import keep_kv_cache_layers, load_parent

PARENT = "Qwen/Qwen3-4B-kv-cache"
ALSO_COVERS = ("Qwen/Qwen3-4B-Thinking-2507-kv-cache",)


def get_model() -> torch.nn.Module:
    return keep_kv_cache_layers(load_parent(PARENT).get_model(), "model.layers", [0, 1])


def get_tokenizer_json() -> Path:
    """The parent's tokenizer, for the `generation` check."""
    return load_parent(PARENT).get_tokenizer_json()
