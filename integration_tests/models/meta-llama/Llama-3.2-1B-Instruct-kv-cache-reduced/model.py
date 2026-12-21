# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""meta-llama/Llama-3.2-1B-Instruct-kv-cache with only its first three decoder layers.

Its 16 layers are all alike. Layer 0 reads the embeddings and the last kept
layer feeds the final norm. A third layer is kept because the decode rope
dispatch (elementwise_32x64_f16) writes to a different offset in layer 0 than
in the others. With two layers it has one offset, which the compiler folds, so
the full model's executable is missing; with three it takes the offset as a
constant, as in the full model (test_dispatch_set.py checks it).
"""

from pathlib import Path

import torch

from integration_tests.models.layer_subset import keep_kv_cache_layers, load_parent

PARENT = "meta-llama/Llama-3.2-1B-Instruct-kv-cache"


def get_model() -> torch.nn.Module:
    return keep_kv_cache_layers(
        load_parent(PARENT).get_model(), "model.layers", [0, 1, 2]
    )


def get_tokenizer_json() -> Path:
    """The parent's tokenizer, for the `generation` check."""
    return load_parent(PARENT).get_tokenizer_json()
