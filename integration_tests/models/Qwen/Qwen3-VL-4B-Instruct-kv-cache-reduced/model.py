# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen3-VL-4B-Instruct (image + text generation) with four vision blocks and
four decoder layers.

The vision encoder keeps its first four of 24 blocks, the first three feeding
the three deepstack mergers, as in
Qwen/Qwen3-VL-4B-Instruct-vision-encoder-patched-reduced. The language model
keeps its first four of 36 layers: its deepstack features are added after
layers 0, 1 and 2, so those and one layer after them are kept, as in
Qwen/Qwen3-VL-4B-Instruct-reduced. The functions and their inputs stay the
same (test_dispatch_set.py checks the executables).
"""

import torch

from integration_tests.models.layer_subset import keep_kv_cache_layers, load_parent

PARENT = "Qwen/Qwen3-VL-4B-Instruct-kv-cache"

_BLOCKS = [0, 1, 2, 3]
_LAYERS = [0, 1, 2, 3]


def get_model() -> torch.nn.Module:
    lm = load_parent(PARENT).get_model()
    # The deepstack mergers stay on the first three kept blocks.
    visual = lm.encoder.tower
    count = len(visual.deepstack_visual_indexes)
    visual.blocks = torch.nn.ModuleList(visual.blocks[index] for index in _BLOCKS)
    visual.deepstack_visual_indexes = list(range(count))
    visual.config.deepstack_visual_indexes = list(range(count))
    visual.config.depth = len(_BLOCKS)
    return keep_kv_cache_layers(lm, "layers", _LAYERS)


def get_hf_model() -> tuple[str, str]:
    return load_parent(PARENT).get_hf_model()


def get_tokenizer_json():
    return load_parent(PARENT).get_tokenizer_json()
