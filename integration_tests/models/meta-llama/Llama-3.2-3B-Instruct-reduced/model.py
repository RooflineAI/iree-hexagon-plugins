# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""meta-llama/Llama-3.2-3B-Instruct with only its first two decoder layers.

Its 28 layers are all alike. Layer 0 reads the embeddings and layer 1 feeds the
final norm, so two layers have every executable the full model has
(test_dispatch_set.py checks it).
"""

import torch

from integration_tests.models.layer_subset import keep_layers, load_parent

PARENT = "meta-llama/Llama-3.2-3B-Instruct"


def get_model() -> torch.nn.Module:
    return keep_layers(load_parent(PARENT).get_model(), "model.layers", [0, 1])
