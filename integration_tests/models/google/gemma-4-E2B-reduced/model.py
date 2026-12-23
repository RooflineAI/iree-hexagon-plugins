# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gemma 4 text prefill with the same decoder subset as generation."""

import torch

from integration_tests.models.google.gemma4_reduced import reduce_decoder
from integration_tests.models.layer_subset import load_parent

PARENT = "google/gemma-4-E2B"


def get_model() -> torch.nn.Module:
    wrapper = load_parent(PARENT).get_model()
    reduce_decoder(wrapper.model.model.language_model)
    return wrapper
