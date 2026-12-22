# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gemma 4 E2B multi-token-prediction drafter, one draft step.

The drafter is not a standalone LM: it consumes the backbone's hidden state
(concatenated with the last token's embedding, 2 * 1536 wide) and the
backbone's last-layer KV for each attention type. model.yaml feeds those as
seeded normals: q_len 1 over kv_len 128. Output is the drafter's logits.
"""

import torch
from transformers import AutoModelForCausalLM

_MODEL_ID = "google/gemma-4-E2B-it-assistant"
_REVISION = "2d874ef7d29f9a30599a1e4b3c1cbc9595f005df"


class _Drafter(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, inputs_embeds, full_k, full_v, swa_k, swa_v, position_ids):
        return self.model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            shared_kv_states={
                "full_attention": (full_k, full_v),
                "sliding_attention": (swa_k, swa_v),
            },
        ).logits


def get_model() -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        _MODEL_ID,
        revision=_REVISION,
        dtype=torch.float16,
        attn_implementation="sdpa",
    )
    model.to(dtype=torch.float16)
    return _Drafter(model)
