# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen3-VL-4B-Instruct's language model with its first four decoder layers.

Its 36 layers are all alike. The deepstack features are added after layers 0, 1
and 2, so layers 0 to 2 keep the three adds, layer 0 reads the embeddings, and
layer 3 is a layer after an add and feeds the final norm. The inputs (the
image embeddings and the three deepstack features) stay the same
(test_dispatch_set.py checks the executables).
"""

import torch

from integration_tests.models.layer_subset import keep_layers, load_parent

PARENT = "Qwen/Qwen3-VL-4B-Instruct"


def get_model() -> torch.nn.Module:
    return keep_layers(
        load_parent(PARENT).get_model(),
        "model.model.language_model.layers",
        [0, 1, 2, 3],
    )
