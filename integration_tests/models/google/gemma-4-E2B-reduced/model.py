# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""google/gemma-4-E2B with ten of its 35 language-model layers.

The layers are four sliding-window layers, then one full-attention layer, then
the same again, and so on (layers 0 to 14 have their own KV; layers 15 to 34
are KV-shared, read the KV of layer 13 (sliding) or 14 (full), and have a
double-wide MLP). The last layer is a full-attention one.

Layers 0, 1, 4, 5, 14, 15, 16, 19, 20 and 34 are, in order: sliding (the first
layer, after the embeddings), sliding after sliding, full after sliding,
sliding after full, full, shared sliding after full, shared sliding after
shared sliding, shared full after shared sliding, shared sliding after shared
full, and shared full after shared sliding (the last layer, before the final
norm). That is every kind of layer, with and without KV sharing, and every
boundary between two kinds, so every executable of the full model
(test_dispatch_set.py checks it). The parent exports only the text path, so
the vision and audio towers are not in the graph; the inputs stay the same.
"""

import torch

from integration_tests.models.layer_subset import keep_layers, load_parent

PARENT = "google/gemma-4-E2B"

_KEEP = [0, 1, 4, 5, 14, 15, 16, 19, 20, 34]


def get_model() -> torch.nn.Module:
    wrapper = load_parent(PARENT).get_model()
    text_model = wrapper.model.model.language_model
    num_layers = text_model.config.num_hidden_layers
    first_shared = num_layers - text_model.config.num_kv_shared_layers
    keep_layers(wrapper, "model.model.language_model.layers", _KEEP)

    # The layers worked out whether they share KV from their index when they
    # were built. Do it again for the new positions: the kept layers from
    # original index 15 on are the shared ones.
    config = text_model.config
    num_shared = sum(index >= first_shared for index in _KEEP)
    config.num_kv_shared_layers = num_shared
    new_first_shared = len(_KEEP) - num_shared
    previous = config.layer_types[:new_first_shared]
    for index, layer in enumerate(text_model.layers):
        attention = layer.self_attn
        attention.is_kv_shared_layer = index >= new_first_shared
        attention.store_full_length_kv = (
            not attention.is_kv_shared_layer
            and index
            == len(previous) - 1 - previous[::-1].index(config.layer_types[index])
        )

    # The per-layer inputs have one block per layer of the full model. Compute
    # them for all 35 layers, as the full model does (the graph then has the
    # same executables), and give each kept layer the block of its original
    # index. The loop in the text model hands layer i the i-th block, so the
    # layers take theirs from here instead.
    original_get = text_model.get_per_layer_inputs
    original_project = text_model.project_per_layer_inputs
    per_layer_inputs = {}

    def with_all_layers(function):
        def call(*args):
            config.num_hidden_layers = num_layers
            try:
                return function(*args)
            finally:
                config.num_hidden_layers = len(_KEEP)

        return call

    def project(*args):
        per_layer_inputs["all"] = with_all_layers(original_project)(*args)
        return per_layer_inputs["all"]

    text_model.get_per_layer_inputs = with_all_layers(original_get)
    text_model.project_per_layer_inputs = project

    def take_block(layer, original_index):
        forward = layer.forward

        def call(hidden_states, _per_layer_input, *args, **kwargs):
            block = per_layer_inputs["all"][:, :, original_index, :]
            return forward(hidden_states, block, *args, **kwargs)

        layer.forward = call

    for layer, original_index in zip(text_model.layers, _KEEP):
        take_block(layer, original_index)
    return wrapper
