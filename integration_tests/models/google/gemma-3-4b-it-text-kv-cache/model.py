# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gemma 3 4B's language model exported for token generation, text only.

KvCacheLM (models/kv_cache/llm.py) around the multimodal model, which the text
prompts never send an image to. The residual stream is carried divided by
_RESIDUAL_SCALE, as in google/gemma-3-4b-it/model.py, because in f16 it
would overflow (peak |x| about 101k in f32). RMSNorm largely cancels the scale
on each read. Its fixed epsilon is effectively 64 times larger at this scale.
"""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

from integration_tests.models.kv_cache.llm import KvCacheLM

_MODEL_ID = "google/gemma-3-4b-it"
_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"

# See google/gemma-3-4b-it/model.py.
_RESIDUAL_SCALE = 8.0


class _ResidualRMSNorm(Gemma3RMSNorm):
    # Gemma3RMSNorm.forward, with the output scaled into the residual's range.
    def forward(self, x):
        output = self._norm(x.float()) * (1.0 + self.weight.float())
        return (output / _RESIDUAL_SCALE).type_as(x)


def get_model() -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        _MODEL_ID,
        revision=_REVISION,
        dtype=torch.float16,
    )
    # from_pretrained leaves some buffers in f32; the export has to see a
    # uniformly f16 module or the reference and the compiled module disagree on
    # dtypes.
    model.to(dtype=torch.float16)
    # KvCacheLM passes a cache to every call; this makes the config say so.
    # (The multimodal model's constructor takes no use_cache argument.)
    model.config.get_text_config().use_cache = True
    text_model = model.model.language_model
    text_model.embed_tokens.embed_scale /= _RESIDUAL_SCALE
    for layer in text_model.layers:
        layer.post_attention_layernorm.__class__ = _ResidualRMSNorm
        layer.post_feedforward_layernorm.__class__ = _ResidualRMSNorm
    return KvCacheLM(model, max_seq_len=128, block_seq_stride=32)


def get_tokenizer_json() -> Path:
    """The model's tokenizer, for the `generation` check."""
    return Path(hf_hub_download(_MODEL_ID, "tokenizer.json", revision=_REVISION))
