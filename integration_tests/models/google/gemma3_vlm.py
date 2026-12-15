# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gemma 3 as a `KvCacheVLM` (see models/kv_cache/vlm.py): vision, prefill and decode.

* `vision_encoder`: `Gemma3Model.get_image_features` on one image,
  `pixel_values` in (Gemma3ImageProcessor's, prepared by iree-run-vlm's
  preprocessing), its 256 image embeddings out.
* `Gemma3KvCacheLM`: the language model, whose `prefill` takes them.
  Positions are plain 1-D, the image tokens counted like text. Unlike text,
  the image tokens attend to each other bidirectionally in prefill, as
  `Gemma3Model` does with `token_type_ids`.

The residual stream outgrows f16, so it is carried scaled down (see
`scale_residual`).
"""

from __future__ import annotations

from typing import Any

import torch
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

from integration_tests.models.kv_cache.vlm import KvCacheVLM, VisionEncoder

# The residual stream of gemma-3-4b-it peaks at 101k (|x|, f32, last layer,
# measured 2026-11-05 on a text prompt), above f16's 65504: the f16 forward
# goes inf at layer 28 and every logit is NaN. The f32 peak / 8 = 12.7k leaves
# 5x headroom; a power of two keeps the rescale exact in f16.
RESIDUAL_SCALE = 8.0


class _ResidualRMSNorm(Gemma3RMSNorm):
    # Gemma3RMSNorm.forward, with the output scaled into the residual's range.
    def forward(self, x):
        output = self._norm(x.float()) * (1.0 + self.weight.float())
        return (output / RESIDUAL_SCALE).type_as(x)


def scale_residual(language_model: torch.nn.Module) -> None:
    """Carry the residual stream divided by `RESIDUAL_SCALE`.

    Every read of the residual goes through an RMSNorm, which is
    scale-invariant, so only what writes into it changes: the embedding scale
    and the two post-norms of each layer. The image embeddings, which replace
    token embeddings, are divided by it in `vision_encoder`.
    """
    language_model.embed_tokens.embed_scale /= RESIDUAL_SCALE
    for layer in language_model.layers:
        layer.post_attention_layernorm.__class__ = _ResidualRMSNorm
        layer.post_feedforward_layernorm.__class__ = _ResidualRMSNorm


class _ImageFeatures(torch.nn.Module):
    # Gemma3Model.get_image_features as a module, for VisionEncoder, with the
    # embeddings as prefill takes them: [tokens, hidden], in the scaled
    # residual's range.
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.vision_tower = model.model.vision_tower
        self.projector = model.model.multi_modal_projector

    def forward(self, pixel_values: torch.Tensor, return_dict: bool = True) -> Any:
        out = self.vision_tower(pixel_values=pixel_values, return_dict=True)
        out.pooler_output = self.projector(out.last_hidden_state)[0] / RESIDUAL_SCALE
        return out


def vision_encoder(model: torch.nn.Module) -> VisionEncoder:
    """The vision tower and projector on one image of the encoder's size."""
    return VisionEncoder(_ImageFeatures(model), {}, outputs=["pooler_output"])


class Gemma3KvCacheLM(KvCacheVLM):
    """Gemma 3's language model, with the image embeddings as prefill input.

    * `prefill(input_ids, cache_position, input_length, image_embeds)`: the
      i-th image token of the prompt takes the i-th row of `image_embeds`.
      Text attends causally; image tokens also attend to every other image
      token of the prompt.
    * `decode(input_ids, cache_position)`: text only.
    * `vision(pixel_values)`: `encoder` (a `vision_encoder`) on one image.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        encoder: VisionEncoder,
        max_seq_len: int,
        block_seq_stride: int,
    ) -> None:
        scale_residual(model.model.language_model)
        super().__init__(
            model.model.language_model,
            model.lm_head,
            encoder,
            int(model.config.image_token_id),
            max_seq_len,
            block_seq_stride,
        )

    def _prefill_mask(
        self,
        input_ids: torch.Tensor,
        kv_length: int | torch.SymInt,
        input_length: torch.Tensor,
    ) -> torch.Tensor:
        # KvCacheLM's causal mask, plus image query to image key. Keys are
        # relative to the prompt's start, as there; the cached ones before it
        # (negative) hold no image.
        mask = super()._prefill_mask(input_ids, kv_length, input_length)
        is_image = input_ids[0] == self.image_token_id
        seq_len = input_ids.shape[-1]
        keys = torch.arange(seq_len - kv_length, seq_len)
        key_is_image = (keys >= 0) & is_image[keys.clamp(min=0)]
        both = is_image[:, None] & key_is_image[None, :]
        return mask.masked_fill(both[None, None], 0)

    def example_prefill_inputs(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, dict[int, Any]]]:
        # 256 tokens, one 896x896 image.
        return self.example_image_features(["image_embeds"], tokens=256)

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        input_length: torch.Tensor,
        image_embeds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._prefill(input_ids, cache_position, input_length, image_embeds)
