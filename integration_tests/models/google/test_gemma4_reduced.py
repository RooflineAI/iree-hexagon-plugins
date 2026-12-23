# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check cache allocation and sharing with a small Gemma 4 decoder."""

import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

from integration_tests.models.google.gemma4_reduced import reduce_decoder
from integration_tests.models.kv_cache.llm import KvCacheLM
from integration_tests.models.layer_subset import rebuild_kv_cache


@pytest.mark.host
@torch.no_grad()
def test_reduced_cache_matches_attention_layers():
    # Keep the E2B layer pattern with small weights. Full attention moves
    # from layer 4 to layer 2, which must now receive the wider cache.
    config = Gemma4TextConfig(
        vocab_size=32,
        vocab_size_per_layer_input=32,
        hidden_size=32,
        hidden_size_per_layer_input=8,
        intermediate_size=64,
        num_hidden_layers=35,
        num_kv_shared_layers=20,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        layer_types=(["sliding_attention"] * 4 + ["full_attention"]) * 7,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        lm = KvCacheLM(
            Gemma4ForCausalLM(config).eval(), max_seq_len=128, block_seq_stride=32
        )
    reduce_decoder(lm.model.model)
    rebuild_kv_cache(lm)
    assert config.num_kv_shared_layers == 5
    assert len(list(lm.kv_cache.buffers())) == 10
    for i, width in enumerate([16, 16, 32, 16, 32]):
        for key in ("k", "v"):
            assert getattr(lm.kv_cache, f"{key}_{i}").shape == (1, 1, 160, width)

    # Decode must see the same history as prefill over the entire sequence.
    tokens = torch.tensor([[2, 5, 6, 7]])
    full = lm.model(input_ids=tokens, use_cache=False).logits
    lm._prefill_logits(tokens[:, :-1], 3, torch.tensor([2]))
    decoded = lm._decode_logits(tokens[:, -1:], 4)
    torch.testing.assert_close(decoded, full[:, -1:])
