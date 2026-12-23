# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gemma 4 as a `KvCacheVLM` (see models/kv_cache/vlm.py): vision, prefill and decode.

* `vision_encoder`: the vision tower and its embedder
  (`Gemma4Model.get_image_features`) on one `side` x `side` image, its
  `(side / 48)^2` image embeddings out. It takes the image as iree-run-vlm
  preprocesses it, [1, 3, side, side] (NCHW, rescaled to [0, 1]), and cuts it
  into 16x16 patches itself, as Gemma4ImageProcessor does: iree-run-vlm has
  no layout for Gemma 4's patches.
* `Gemma4KvCacheLM`: the language model, whose `prefill` takes them.

The tower takes variable-size images, padded, with patch positions and a
pooling the processor and the tower compute, and strips the padding with
boolean indexing, which does not export. For one image size without padding
those are constants, computed here once: the patch positions and the pooling
matrix are buffers. The numerics are the tower's own, op for op.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPooling

from integration_tests.models.kv_cache.vlm import KvCacheVLM, VisionEncoder


def patch_positions(side: int, patch_size: int) -> torch.Tensor:
    """The (x, y) patch positions of one unpadded `side` x `side` image,
    [patches, 2], row-major, as Gemma4ImageProcessor computes them."""
    grid = side // patch_size
    y, x = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    return torch.stack([x, y], dim=-1).reshape(grid * grid, 2)


def to_patches(image: torch.Tensor, patch_size: int) -> torch.Tensor:
    """[1, C, H, W] to [patches, patch_size * patch_size * C], row-major
    patches of (row, column, channel) pixels, as Gemma4ImageProcessor's
    `convert_image_to_patches`."""
    _, channels, height, width = image.shape
    rows, cols = height // patch_size, width // patch_size
    patches = image[0].reshape(channels, rows, patch_size, cols, patch_size)
    return patches.permute(1, 3, 2, 4, 0).reshape(rows * cols, -1)


class _ImageFeatures(torch.nn.Module):
    # Gemma4Model.get_image_features for one unpadded image, as a module for
    # VisionEncoder: pixel_values [1, 3, side, side] in, the image embeddings
    # [tokens, text hidden] out, as `pooler_output`.
    def __init__(self, model: torch.nn.Module, side: int) -> None:
        super().__init__()
        self.vision_tower = model.model.vision_tower
        self.embed_vision = model.model.embed_vision
        config = self.vision_tower.config
        self.patch_size = config.patch_size
        multiple = config.patch_size * config.pooling_kernel_size
        if side % multiple:
            raise ValueError(f"the image side {side} is not a multiple of {multiple}")
        positions = patch_positions(side, config.patch_size)
        num_patches = positions.shape[0]
        self.num_tokens = num_patches // config.pooling_kernel_size**2
        # Gemma4VisionPooler._avg_pool_by_positions, for these positions:
        # token t averages the k x k patches of its kernel window.
        k = config.pooling_kernel_size
        grid = side // config.patch_size
        kernel = torch.div(positions, k, rounding_mode="floor")
        kernel = kernel[:, 0] + (grid // k) * kernel[:, 1]
        pool = F.one_hot(kernel, self.num_tokens).float().T / k**2
        self.register_buffer("positions", positions[None], persistent=False)
        self.register_buffer("pool", pool, persistent=False)
        self.register_buffer(
            "no_padding",
            torch.zeros(1, num_patches, dtype=torch.bool),
            persistent=False,
        )

    def forward(
        self, pixel_values: torch.Tensor, return_dict: bool = True
    ) -> BaseModelOutputWithPooling:
        tower = self.vision_tower
        positions = self.positions
        patches = to_patches(pixel_values, self.patch_size)
        # Gemma4VisionModel.forward without padding: every patch is valid,
        # so the encoder needs no attention mask.
        embeds = tower.patch_embedder(patches[None], positions, self.no_padding)
        hidden = tower.encoder(
            inputs_embeds=embeds, attention_mask=None, pixel_position_ids=positions
        ).last_hidden_state
        # Gemma4VisionPooler: average, then scale by sqrt(hidden) in f32.
        pooled = (self.pool @ hidden[0].float()).to(hidden.dtype)
        pooled = pooled.float() * tower.pooler.root_hidden_size
        if tower.config.standardize:
            pooled = (pooled - tower.std_bias.float()) * tower.std_scale.float()
        pooled = pooled.to(hidden.dtype)
        return BaseModelOutputWithPooling(
            last_hidden_state=pooled, pooler_output=self.embed_vision(pooled)
        )


def vision_encoder(model: torch.nn.Module, side: int) -> VisionEncoder:
    """The vision tower and its embedder on one `side` x `side` image:
    `pixel_values [1, 3, side, side]` in, the image embeddings
    `[(side / 48)^2, hidden]` out."""
    return VisionEncoder(_ImageFeatures(model, side), {}, outputs=["pooler_output"])


class _SoftcappedHead(torch.nn.Module):
    # lm_head with Gemma4ForConditionalGeneration's final logit softcapping,
    # which the text model leaves to it.
    def __init__(self, lm_head: torch.nn.Module, softcap: float | None) -> None:
        super().__init__()
        self.lm_head = lm_head
        self.softcap = softcap

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden)
        if self.softcap is None:
            return logits
        return torch.tanh(logits / self.softcap) * self.softcap


class Gemma4KvCacheLM(KvCacheVLM):
    """Gemma 4's language model, with the image embeddings as prefill input.

    * `prefill(input_ids, cache_position, input_length, image_embeds)`: the
      i-th image token of the prompt takes the i-th row of `image_embeds`.
      Attention is causal for text and image tokens alike: google/gemma-4-E2B
      has no bidirectional image attention (use_bidirectional_attention).
    * `decode(input_ids, cache_position)`: text only.
    * `vision(pixel_values)`: `encoder` (a `vision_encoder`) on one image.

    The per-layer embeddings, which Gemma 4 looks up from the token ids, are
    passed to the text model with its `inputs_embeds`, looked up as
    Gemma4Model does: an image token's as the pad token's.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        encoder: VisionEncoder,
        max_seq_len: int,
        block_seq_stride: int,
    ) -> None:
        text_config = model.config.get_text_config()
        if text_config.use_bidirectional_attention == "vision":
            raise NotImplementedError("bidirectional attention of image tokens")
        super().__init__(
            model.model.language_model,
            _SoftcappedHead(model.lm_head, text_config.final_logit_softcapping),
            encoder,
            int(model.config.image_token_id),
            max_seq_len,
            block_seq_stride,
        )
        self.pad_token_id = int(text_config.pad_token_id)

    def _token_kwargs(self, input_ids: torch.Tensor) -> dict[str, Any]:
        ids = torch.where(
            input_ids == self.image_token_id, self.pad_token_id, input_ids
        )
        return {"per_layer_inputs": self.model.get_per_layer_inputs(ids, None)}

    def example_prefill_inputs(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, dict[int, Any]]]:
        # 64 tokens, one 384x384 image.
        return self.example_image_features(["image_embeds"], tokens=64)

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        input_length: torch.Tensor,
        image_embeds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._prefill(input_ids, cache_position, input_length, image_embeds)
