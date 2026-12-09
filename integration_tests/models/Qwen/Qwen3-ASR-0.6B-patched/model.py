# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen3-ASR-0.6B: audio encoder + LM, one prefill over a fixed 4 s clip.

Uses Qwen/Qwen3-ASR-0.6B-hf, the transformers-native conversion of
Qwen/Qwen3-ASR-0.6B (the original is in `qwen-asr` package format).

The prompt (a transcription request, language forced to English, with one
audio placeholder per encoder output frame) is built once by the model's own
processor and baked in, because the suite's input generators cannot place
audio tokens. The test inputs are the log-mel features [1, 128, 400] and their
all-valid mask [1, 400].

Instance-level patches, all bit-identical in eager torch on this clip:
  * the encoder's, for an all-valid 400-frame clip (models/qwen3_asr.py's
    `static_encoder`);
  * the audio-placeholder count check is dropped (data-dependent, and the
    processor guarantees it).
"""

import types

import numpy as np
import torch
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

from integration_tests.models.qwen3_asr import static_encoder

_MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"
_REVISION = "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c"
_SAMPLE_RATE = 16000
_SECONDS = 4
_FRAMES = 400  # mel frames for _SECONDS of audio; must match model.yaml


class _Transcribe(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, input_ids: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("input_ids", input_ids, persistent=False)

    def forward(self, input_features: torch.Tensor, input_features_mask: torch.Tensor):
        return self.model(
            input_ids=self.input_ids,
            attention_mask=torch.ones_like(self.input_ids),
            input_features=input_features,
            input_features_mask=input_features_mask,
            use_cache=False,
        ).logits


def get_model() -> torch.nn.Module:
    processor = AutoProcessor.from_pretrained(_MODEL_ID, revision=_REVISION)
    prompt = processor.apply_transcription_request(
        audio=np.zeros(_SECONDS * _SAMPLE_RATE, dtype=np.float32), language="English"
    )
    if prompt["input_features"].shape[-1] != _FRAMES:
        raise ValueError(
            f"expected {_FRAMES} mel frames, got {prompt['input_features'].shape}"
        )

    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        _MODEL_ID, revision=_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    )
    model.to(dtype=torch.float16)
    static_encoder(model.model.audio_tower, _FRAMES)
    model.model.get_placeholder_mask = types.MethodType(
        lambda self, input_ids, inputs_embeds, audio_features: (
            (input_ids == self.config.audio_token_id)
            .unsqueeze(-1)
            .expand_as(inputs_embeds)
        ),
        model.model,
    )
    return _Transcribe(model, prompt["input_ids"].to(torch.int64))
