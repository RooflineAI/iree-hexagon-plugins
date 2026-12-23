# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen/Qwen3-8B-int8 with only the first two of its 36 layers, all alike."""

import torch
from transformers import AutoModelForCausalLM

from integration_tests.models.quantization import quantize_int8

_MODEL_ID = "Qwen/Qwen3-8B"
_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def get_model() -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        _MODEL_ID,
        revision=_REVISION,
        # The weights of the other layers are not loaded.
        num_hidden_layers=2,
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
    return quantize_int8(model)
