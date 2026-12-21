# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""google/gemma-3-1b-it-kv-cache with four of its 26 layers.

The layers are five sliding-window layers, then one full-attention layer,
repeated. Layers 0, 1, 5 and 6 are sliding, sliding, full, sliding: the first
layer (after the embeddings), a sliding layer after a sliding one, the full
layer after a sliding one, and a sliding layer after the full one. The last
layer of the full model is sliding too. That is every kind of layer and every
boundary between kinds, so every executable of the full model
(test_dispatch_set.py checks it). The KV cache is built again for the kept
layers; the inputs stay the same.
"""

from pathlib import Path

import torch

from integration_tests.models.layer_subset import keep_kv_cache_layers, load_parent

PARENT = "google/gemma-3-1b-it-kv-cache"


def get_model() -> torch.nn.Module:
    return keep_kv_cache_layers(
        load_parent(PARENT).get_model(), "model.layers", [0, 1, 5, 6]
    )


def get_tokenizer_json() -> Path:
    """The parent's tokenizer, for the `generation` check."""
    return load_parent(PARENT).get_tokenizer_json()
