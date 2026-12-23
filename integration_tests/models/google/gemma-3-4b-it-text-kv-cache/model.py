# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gemma 3 4B's language model exported for token generation, text only."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

from integration_tests.models.google.gemma3 import scale_residual
from integration_tests.models.kv_cache.llm import KvCacheLM

_MODEL_ID = "google/gemma-3-4b-it"
_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"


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
    scale_residual(model.model.language_model)
    return KvCacheLM(model, max_seq_len=128, block_seq_stride=32)


def get_tokenizer_json() -> Path:
    """The model's tokenizer, for the `generation` check."""
    return Path(hf_hub_download(_MODEL_ID, "tokenizer.json", revision=_REVISION))
