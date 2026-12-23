# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gemma 4 text generation with both cached and shared KV layers."""

from pathlib import Path

import torch

from integration_tests.models.google.gemma4_reduced import reduce_decoder
from integration_tests.models.layer_subset import load_parent, rebuild_kv_cache

PARENT = "google/gemma-4-E2B-kv-cache"


def get_model() -> torch.nn.Module:
    lm = load_parent(PARENT).get_model()
    reduce_decoder(lm.model.model.language_model)
    rebuild_kv_cache(lm)
    return lm


def get_tokenizer_json() -> Path:
    return load_parent(PARENT).get_tokenizer_json()
