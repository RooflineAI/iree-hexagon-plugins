# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen3-VL-4B-Instruct's vision encoder with its first four of 24 blocks.

The blocks are all alike. The deepstack features come out of three of them
(blocks 5, 11 and 17 in the full encoder), each through its own merger. Here
the first three kept blocks feed the three mergers and the fourth feeds the
final merger, so a block feeding a deepstack merger and the next block, the
first block after the patch embedding, and the last block are all there
(test_dispatch_set.py checks the executables). The outputs stay the four
tensors of the parent.
"""

import torch

from integration_tests.models.layer_subset import load_parent

PARENT = "Qwen/Qwen3-VL-4B-Instruct-vision-encoder-patched"


def reduce_vision_blocks(visual: torch.nn.Module, blocks: list[int]) -> None:
    """Keep the vision blocks `blocks`, and the deepstack mergers on the first
    len(deepstack_visual_indexes) of them."""
    count = len(visual.deepstack_visual_indexes)
    visual.blocks = torch.nn.ModuleList(visual.blocks[index] for index in blocks)
    visual.deepstack_visual_indexes = list(range(count))
    visual.config.deepstack_visual_indexes = list(range(count))
    visual.config.depth = len(blocks)


def get_model() -> torch.nn.Module:
    model = load_parent(PARENT).get_model()
    reduce_vision_blocks(model.visual.tower, [0, 1, 2, 3])
    return model
