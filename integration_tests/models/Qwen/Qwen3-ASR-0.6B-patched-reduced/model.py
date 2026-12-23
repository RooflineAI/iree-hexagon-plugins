# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen3-ASR-0.6B with the first two layers of its audio encoder and of its LM.

The encoder has 18 layers and the LM 28, each stack of layers that are all
alike (full attention). In each, layer 0 reads the embeddings (or the conv
output) and layer 1 feeds the final norm, so two layers have every executable
the full model has (test_dispatch_set.py checks it).
"""

import torch

from integration_tests.models.layer_subset import keep_layers, load_parent

PARENT = "Qwen/Qwen3-ASR-0.6B-patched"


def get_model() -> torch.nn.Module:
    wrapper = load_parent(PARENT).get_model()
    asr = wrapper.model.model
    keep_layers(asr.audio_tower, "layers", [0, 1])
    keep_layers(asr.language_model, "layers", [0, 1])
    return wrapper
