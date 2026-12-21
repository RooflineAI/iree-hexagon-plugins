# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""google/gemma-3-4b-it with four of the language model's 34 layers.

The layers are five sliding-window layers, then one full-attention layer,
repeated (the last four are sliding). Layers 0, 1, 5 and 6 are sliding,
sliding, full, sliding: the first layer (after the embeddings), a sliding layer
after a sliding one, the full layer after a sliding one, and a sliding layer
after the full one. The last layer of the full model is sliding too. That is
every kind of layer and every boundary between kinds, so every executable of
the full model (test_dispatch_set.py checks it). The parent exports only the
text path, so the vision tower is not in the module's graph; the inputs stay
the same.
"""

import torch

from integration_tests.models.layer_subset import keep_layers, load_parent

PARENT = "google/gemma-3-4b-it"


def get_model() -> torch.nn.Module:
    return keep_layers(
        load_parent(PARENT).get_model(),
        "model.model.language_model.layers",
        [0, 1, 5, 6],
    )
