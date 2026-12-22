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

    RMSNorm largely cancels the scale on each read. Its fixed epsilon is
    effectively 64 times larger when the input is divided by eight. Scale
    writes at the embedding and both post-norms. Image embeddings, which replace
    token embeddings, are divided by it in `vision_encoder`.
    """
    language_model.embed_tokens.embed_scale /= RESIDUAL_SCALE
    for layer in language_model.layers:
        layer.post_attention_layernorm.__class__ = _ResidualRMSNorm
        layer.post_feedforward_layernorm.__class__ = _ResidualRMSNorm


class _PatchLinear(torch.nn.Module):
    # SigLIP's patch embedding, Conv2d(C, D, kernel=p, stride=p), as patches
    # times a [D, C*p*p] matrix, with the conv's [N, D, H/p, W/p] output.
    # The original stride-14 convolution compiles, but increases vision time
    # from 170 s to 213 s on the test image. Different f16 accumulation
    # orders can change the embeddings. Check against the original in f32.
    def __init__(self, conv: torch.nn.Conv2d) -> None:
        super().__init__()
        self.patch_size = conv.kernel_size[0]
        self.weight = torch.nn.Parameter(
            conv.weight.detach().flatten(1), requires_grad=False
        )
        self.bias = torch.nn.Parameter(conv.bias.detach(), requires_grad=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        n, c, h, w = pixel_values.shape
        p = self.patch_size
        rows, cols = h // p, w // p
        patches = (
            pixel_values.reshape(n, c, rows, p, cols, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(n, rows * cols, c * p * p)
        )
        out = torch.nn.functional.linear(patches, self.weight, self.bias)
        return out.transpose(1, 2).reshape(n, -1, rows, cols)


def _pad_mlp(mlp: torch.nn.Module, multiple: int = 128) -> None:
    # Pads the MLP's intermediate size with zero units: gelu(0) = 0 and fc2
    # gets zero weights there. SigLIP's original width of 4304 compiles
    # but is poorly aligned for the device matmuls. Padding to 4352 cuts
    # vision time from 193 s to 170 s with identical device embeddings on
    # the test image.
    fc1, fc2 = mlp.fc1, mlp.fc2
    size = fc1.out_features
    padded = size + (-size % multiple)
    if padded == size:
        return
    new_fc1 = torch.nn.Linear(fc1.in_features, padded, dtype=fc1.weight.dtype)
    new_fc2 = torch.nn.Linear(padded, fc2.out_features, dtype=fc2.weight.dtype)
    with torch.no_grad():
        new_fc1.weight.zero_()
        new_fc1.bias.zero_()
        new_fc2.weight.zero_()
        new_fc1.weight[:size] = fc1.weight
        new_fc1.bias[:size] = fc1.bias
        new_fc2.weight[:, :size] = fc2.weight
        new_fc2.bias.copy_(fc2.bias)
    mlp.fc1, mlp.fc2 = new_fc1, new_fc2


def _speed_up_vision_tower(vision_tower: torch.nn.Module) -> None:
    """Use faster, mathematically equivalent SigLIP operations."""
    vision = getattr(vision_tower, "vision_model", vision_tower)
    embeddings = vision.embeddings
    embeddings.patch_embedding = _PatchLinear(embeddings.patch_embedding)
    for layer in vision.encoder.layers:
        _pad_mlp(layer.mlp)


class _ImageFeatures(torch.nn.Module):
    # Gemma3Model.get_image_features as a module, for VisionEncoder, with the
    # embeddings as prefill takes them: [tokens, hidden], in the scaled
    # residual's range.
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.vision_tower = model.model.vision_tower
        self.projector = model.model.multi_modal_projector
        _speed_up_vision_tower(self.vision_tower)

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
