# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""HuggingFaceTB/SmolLM2-135M-kv-cache with only its first three decoder layers.

Its 30 layers are all alike. Layer 0 reads the embeddings and the last kept
layer feeds the final norm. Two layers are not enough: in decode, the rope
elementwise executable gets its output offset as a push constant only when
the layers write it at different offsets, which takes a third layer
(test_dispatch_set.py checks it). The KV cache is built again for the kept
layers.
"""

from pathlib import Path

import torch

from integration_tests.models.layer_subset import keep_kv_cache_layers, load_parent

PARENT = "HuggingFaceTB/SmolLM2-135M-kv-cache"


def get_model() -> torch.nn.Module:
    return keep_kv_cache_layers(
        load_parent(PARENT).get_model(), "model.layers", [0, 1, 2]
    )


def get_tokenizer_json() -> Path:
    """The parent's tokenizer, for the `generation` check."""
    return load_parent(PARENT).get_tokenizer_json()
