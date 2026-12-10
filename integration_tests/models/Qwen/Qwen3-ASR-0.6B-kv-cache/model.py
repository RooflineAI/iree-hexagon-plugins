# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen3-ASR-0.6B exported for speech + text token generation.

One module, a `Qwen3ASRKvCacheLM` (models/qwen3_asr.py): `audio` runs the
audio encoder on the log-mel features of one 4 s clip, `prefill` takes its
embeddings, and `decode` continues from the KV cache.

Uses Qwen/Qwen3-ASR-0.6B-hf, the transformers-native conversion of
Qwen/Qwen3-ASR-0.6B (the original is in `qwen-asr` package format).
"""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import Qwen3ASRForConditionalGeneration

from integration_tests.models.qwen3_asr import Qwen3ASRKvCacheLM

_MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"
_REVISION = "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c"
# The encoder entry's clip length in mel frames (10 ms each): 4 s, one
# attention window. Must match --audio_frames in audio_llm.flags.
_FRAMES = 400


def get_model() -> torch.nn.Module:
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        _MODEL_ID, revision=_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    )
    model.to(dtype=torch.float16)
    # KvCacheLM passes a cache to every call; this makes the config say so.
    model.config.get_text_config().use_cache = True
    # A 4 s clip is 52 audio tokens of the ~70-token prompt; 256 leaves room
    # for longer transcripts.
    return Qwen3ASRKvCacheLM(model, _FRAMES, max_seq_len=256, block_seq_stride=32)


def get_hf_model() -> tuple[str, str]:
    """The HF model id and revision whose files are iree-run-audio-llm's --hf_dir
    (see integration_tests/tools/audio_llm_chat.py)."""
    return _MODEL_ID, _REVISION


def get_tokenizer_json() -> Path:
    """The model's tokenizer, for the `generation` check."""
    return Path(hf_hub_download(_MODEL_ID, "tokenizer.json", revision=_REVISION))
