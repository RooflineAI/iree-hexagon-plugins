# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import types
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

from integration_tests.models.kv_cache.llm import KvCacheLM

_MODEL_ID = "microsoft/Phi-4-mini-instruct"
_REVISION = "cfbefacb99257ffa30c83adab238a50856ac3083"


def _sliced_mlp_forward(self, hidden_states):
    # Phi3MLP.forward, with the fused gate_up_proj output split by two slices
    # instead of .chunk(2, dim=-1), which iree-compile fails on; see
    # microsoft/Phi-4-mini-instruct/model.py.
    up_states = self.gate_up_proj(hidden_states)
    half = up_states.shape[-1] // 2
    gate, up_states = up_states[..., :half], up_states[..., half:]
    return self.down_proj(up_states * self.activation_fn(gate))


def get_model() -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        _MODEL_ID,
        revision=_REVISION,
        # KvCacheLM passes a cache to every call; this makes the config say so.
        use_cache=True,
        dtype=torch.float16,
    )
    # from_pretrained leaves some buffers in f32; the export has to see a
    # uniformly f16 module or the reference and the compiled module disagree on
    # dtypes.
    model.to(dtype=torch.float16)
    # longrope picks its short or long frequencies from the largest position
    # (a data-dependent branch torch.export cannot trace). Every position here
    # is below max_seq_len (128), far below original_max_position_embeddings
    # (4096), so it would always pick the short ones, which the module already
    # holds from init; see microsoft/Phi-4-mini-instruct/model.py.
    model.model.rotary_emb.rope_type = "default"
    for layer in model.model.layers:
        layer.mlp.forward = types.MethodType(_sliced_mlp_forward, layer.mlp)
    return KvCacheLM(model, max_seq_len=128, block_seq_stride=32)


def get_tokenizer_json() -> Path:
    """The model's tokenizer, for the `generation` check."""
    return Path(hf_hub_download(_MODEL_ID, "tokenizer.json", revision=_REVISION))
