# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen/Qwen3-0.6B-int8 with only the first two of its 28 layers, all alike."""

import torch
from transformers import AutoModelForCausalLM

from integration_tests.models.quantization import quantize_int8

_MODEL_ID = "Qwen/Qwen3-0.6B"
_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def get_model() -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        _MODEL_ID,
        revision=_REVISION,
        # No KV cache: one static prefill.
        use_cache=False,
        dtype=torch.float16,
        # sdpa keeps attention in a form the decomposition list handles.
        attn_implementation="sdpa",
    )
    # from_pretrained leaves some buffers in f32; the export has to see a
    # uniformly f16 module or the reference and the compiled module disagree on
    # dtypes.
    model.to(dtype=torch.float16)
    model.model.layers = model.model.layers[:2]
    model.config.num_hidden_layers = 2
    model.config.layer_types = model.config.layer_types[:2]
    return quantize_int8(model)
