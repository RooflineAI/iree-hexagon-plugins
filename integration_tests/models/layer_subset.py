# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Cut a model down to a subset of its layers, keeping their weights.

- `load_parent(name)`: the `model.py` of another tree entry, loaded by path.
- `keep_layers(model, layers, indices)`: keeps only the layers `indices` of
  the `ModuleList` at `layers`, renumbers their `layer_idx` and updates the
  config.
- `keep_kv_cache_layers(lm, layers, indices)`: the same for a `KvCacheLM`,
  whose KV cache is then built again with one buffer pair per kept layer
  (same context size).

The reduced entries (`<name>-reduced`) use these; see the README, "Reduced entries".
"""

from __future__ import annotations

from collections.abc import Sequence
from types import ModuleType
from typing import Any

import torch

from integration_tests.modeltree.discover import MODELS_DIR
from integration_tests.modeltree.spec import load_model_source, load_model_spec

# Config fields with one entry per decoder layer. keep_layers keeps the
# entries of the kept layers.
_PER_LAYER_FIELDS = ("layer_types",)


def load_parent(name: str) -> ModuleType:
    """The `model.py` of the tree entry.
    Loaded by path, because the entry directories are not Python package
    names.
    """
    return load_model_source(load_model_spec(MODELS_DIR / name, MODELS_DIR))


def keep_layers(
    model: torch.nn.Module,
    layers: str,
    indices: Sequence[int],
    config: Any | None = None,
) -> torch.nn.Module:
    """Keep only the layers `indices` of the `ModuleList` at `layers`.

    `layers` is the list's path in `model`, e.g. "model.layers". `indices`
    must be strictly increasing. The kept layers are renumbered 0..k-1: every
    submodule's `layer_idx`, which HF models use to pick a layer's KV cache.
    `config` (default: the config of the module that holds the list) gets the
    new `num_hidden_layers`, and the kept entries of `layer_types`.

    Attributes a layer computed from its index when it was built (e.g.
    gemma-4's KV sharing) are left alone; the reduced entry's `model.py` handles
    those. Returns `model`, changed in place.
    """
    owner_path, _, name = layers.rpartition(".")
    owner = model.get_submodule(owner_path)
    old = getattr(owner, name)
    if not isinstance(old, torch.nn.ModuleList):
        raise TypeError(f"{layers} is a {type(old).__name__}, not a ModuleList")
    if not indices or any(b <= a for a, b in zip(indices, indices[1:])):
        raise ValueError(f"layer indices must be strictly increasing: {indices}")
    if indices[0] < 0 or indices[-1] >= len(old):
        raise IndexError(f"layer indices {indices} out of range for {len(old)} layers")

    config = owner.config if config is None else config
    if config.num_hidden_layers != len(old):
        raise ValueError(
            f"config.num_hidden_layers is {config.num_hidden_layers}, but "
            f"{layers} has {len(old)} layers"
        )

    kept = torch.nn.ModuleList(old[index] for index in indices)
    for new_index, layer in enumerate(kept):
        for module in layer.modules():
            if hasattr(module, "layer_idx"):
                module.layer_idx = new_index
    # update in-place
    setattr(owner, name, kept)

    for field in _PER_LAYER_FIELDS:
        values = getattr(config, field, None)
        if values is None:
            continue
        if len(values) != len(old):
            raise ValueError(
                f"config.{field} has {len(values)} entries for {len(old)} layers"
            )
        # update in-place
        setattr(config, field, [values[index] for index in indices])
    # update in-place
    config.num_hidden_layers = len(indices)
    return model


def keep_kv_cache_layers(
    lm: torch.nn.Module, layers: str, indices: Sequence[int]
) -> torch.nn.Module:
    """`keep_layers` for a `KvCacheLM`: `layers` is the path in `lm.model`.

    The KV cache has one buffer per layer, sized when the `KvCacheLM` was
    built, so it is built again only for the kept layers.
    """
    # Imported here: it registers attention functions with transformers.
    from integration_tests.models.kv_cache.llm import KvCacheLM, SliceUpdateKvCache

    if not isinstance(lm, KvCacheLM):
        raise TypeError(f"expected a KvCacheLM, got a {type(lm).__name__}")
    keep_layers(lm.model, layers, indices)
    context_size = lm.kv_cache.k_0.shape[2]
    lm.kv_cache = SliceUpdateKvCache(
        lm.model.config.get_text_config(), context_size, lm.model.dtype
    )
    return lm
