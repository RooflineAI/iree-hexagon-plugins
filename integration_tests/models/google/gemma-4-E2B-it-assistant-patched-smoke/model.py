# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""google/gemma-4-E2B-it-assistant-patched with three of its four layers.

The drafter's layers are sliding, sliding, sliding, full. Layers 0, 2 and 3
keep the first layer, a sliding layer after a sliding one, and the full layer
after a sliding one, which is every executable of the full drafter
(test_dispatch_set.py checks it). All its layers read the backbone's KV
(`shared_kv_states`), so the inputs stay the same.
"""

import torch

from integration_tests.models.layer_subset import keep_layers, load_parent

PARENT = "google/gemma-4-E2B-it-assistant-patched"


def get_model() -> torch.nn.Module:
    drafter = load_parent(PARENT).get_model()
    keep_layers(drafter, "model.model.layers", [0, 2, 3])
    # Every layer reads the backbone's KV, as before.
    drafter.model.model.config.num_kv_shared_layers = 3
    return drafter
