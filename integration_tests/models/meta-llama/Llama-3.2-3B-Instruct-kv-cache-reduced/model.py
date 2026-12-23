# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Llama 3.2 3B generation with the first, interior and final decoder roles."""

from pathlib import Path

import torch

from integration_tests.models.layer_subset import keep_kv_cache_layers, load_parent

PARENT = "meta-llama/Llama-3.2-3B-Instruct-kv-cache"


def get_model() -> torch.nn.Module:
    lm = load_parent(PARENT).get_model()
    return keep_kv_cache_layers(lm, "model.layers", [0, 1, 2])


def get_tokenizer_json() -> Path:
    return load_parent(PARENT).get_tokenizer_json()
