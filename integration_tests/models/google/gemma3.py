# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Keep the Gemma 3 4B residual stream in range for f16 inference."""

import torch
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

# On the one-shot input the f32 residual peaks around 101k. In f16 it
# overflows at layer 28 (maximum 65504), making every logit NaN. Dividing by
# eight leaves room for larger activations without rounding normal f16 results.
RESIDUAL_SCALE = 8.0


class _ResidualRMSNorm(Gemma3RMSNorm):
    # Gemma3RMSNorm.forward, with the output scaled into the residual's range.
    def forward(self, x):
        output = self._norm(x.float()) * (1.0 + self.weight.float())
        return (output / RESIDUAL_SCALE).type_as(x)


def scale_residual(language_model: torch.nn.Module) -> None:
    """Carry the residual stream divided by `RESIDUAL_SCALE`.

    RMSNorm largely cancels the scale on each read. Its fixed epsilon is
    effectively 64 times larger when the input is divided by eight. Scale
    the embedding and both post-norms once, when loading the model. Callers
    that replace token embeddings must scale the replacements by the same factor.
    """
    language_model.embed_tokens.embed_scale /= RESIDUAL_SCALE
    for layer in language_model.layers:
        layer.post_attention_layernorm.__class__ = _ResidualRMSNorm
        layer.post_feedforward_layernorm.__class__ = _ResidualRMSNorm
