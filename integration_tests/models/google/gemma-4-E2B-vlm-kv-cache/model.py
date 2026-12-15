# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""gemma-4-E2B exported for image + text token generation.

One module, a `Gemma4KvCacheLM` (models/google/gemma4_vlm.py): `vision` runs
the vision encoder on one 384x384 image, `prefill` takes its 64 embeddings,
and `decode` continues from the KV cache.
"""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import Gemma4ForConditionalGeneration

from integration_tests.models.google.gemma4_vlm import Gemma4KvCacheLM, vision_encoder

_MODEL_ID = "google/gemma-4-E2B"
_REVISION = "433813a669639fd7eaa83155828e9000ed357d53"
# The smallest image Gemma4ImageProcessor makes (a square image within its
# smallest soft-token budget, 70): 24x24 patches, pooled 3x3 into 64 tokens.
_SIDE = 384


def get_model() -> torch.nn.Module:
    model = Gemma4ForConditionalGeneration.from_pretrained(
        _MODEL_ID,
        revision=_REVISION,
        dtype=torch.float16,
        attn_implementation="sdpa",
    )
    # from_pretrained leaves some buffers in f32.
    model.to(dtype=torch.float16)
    # KvCacheLM passes a cache to every call; this makes the config say so.
    # (The multimodal model's constructor takes no use_cache argument.)
    model.config.get_text_config().use_cache = True
    # A prompt of 64 image tokens and a few words pads to 96; 256 leaves room
    # for the generated tokens, below the sliding window (512).
    return Gemma4KvCacheLM(
        model,
        vision_encoder(model, _SIDE),
        max_seq_len=256,
        block_seq_stride=32,
    )


def get_hf_model() -> tuple[str, str]:
    """The HF model id and revision whose files are iree-run-vlm's --hf_dir
    (see integration_tests/tools/vlm_chat.py)."""
    return _MODEL_ID, _REVISION


def get_tokenizer_json() -> Path:
    """The model's tokenizer, for the `generation` check."""
    return Path(hf_hub_download(_MODEL_ID, "tokenizer.json", revision=_REVISION))
