# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen3-VL as a `KvCacheVLM` (see models/kv_cache/vlm.py): vision, prefill and decode.

* `vision_encoder`: the vision tower on one image size, `pixel_values` in
  (Qwen2VLImageProcessor's, prepared by iree-run-vlm's preprocessing),
  the four tensors the language model consumes out, plus the merged image
  grid.
* `Qwen3VLKvCacheLM`: the language model, whose `prefill` takes the
  encoder's outputs. It is not tied to one image size: the number of image
  tokens is dynamic and the M-RoPE positions are computed in the graph from
  the grid.
"""

from __future__ import annotations

from typing import Any

import torch

from integration_tests.models.kv_cache.vlm import KvCacheVLM, VisionEncoder


def vision_encoder(visual: torch.nn.Module, side: int) -> VisionEncoder:
    """The vision tower on one `side` x `side` image.

    Outputs the merged image embeddings, the three deepstack features (each
    [tokens, hidden]) and the merged grid `[h, w]` (i64; tokens = h * w),
    which `Qwen3VLKvCacheLM.prefill` takes in this order.
    """
    config = visual.config
    merged_patch = config.patch_size * config.spatial_merge_size
    if side % merged_patch:
        raise ValueError(f"the image side {side} is not a multiple of {merged_patch}")
    patches = side // config.patch_size
    merged = side // merged_patch
    return VisionEncoder(
        visual,
        {"grid_thw": torch.tensor([[1, patches, patches]])},
        outputs=["pooler_output", "deepstack_features"],
        extra_outputs=(torch.tensor([merged, merged]),),
    )


def mrope_positions(
    input_ids: torch.Tensor,
    image_token_id: int,
    image_grid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3-VL's 3-D (t, h, w) positions of a prompt with at most one image.

    `get_rope_index` in closed form, for batch 1 and one image with merged
    grid `image_grid = [h, w]`, whose h * w tokens are contiguous in
    `input_ids`, starting at `s`:

      * text before the image: (i, i, i)
      * image token k:         (s, s + k // w, s + k % w)
      * text after the image:  i - h * w + max(h, w), on all three axes

    so decode continues at its cache position plus
    `rope_delta = max(h, w) - h * w`. Without an image token in the prompt,
    every position is (i, i, i) and the delta is 0. Elementwise ops only, so
    the prompt length and the image size can both be dynamic. Everything
    derives from tensors: arithmetic between a tensor and a symbolic size
    (e.g. the number of image embeddings) imports as an invalid
    `torch.aten.sub.Tensor` with a `!torch.int` operand.

    Returns `position_ids [3, 1, P]` and `rope_delta [1]`.
    """
    is_image = input_ids[0] == image_token_id
    index = torch.arange(input_ids.shape[-1])
    has_image = is_image.any()
    # argmax returns the first maximal index: where the image starts.
    start = torch.argmax(is_image.to(torch.int32))
    h, w = image_grid[0], image_grid[1]
    num_image_tokens = h * w
    delta = torch.maximum(h, w) - num_image_tokens
    after = has_image & (index >= start + num_image_tokens)
    text = torch.where(after, index + delta, index)
    k = (index - start).clamp(min=0)
    t_axis = torch.where(is_image, start, text)
    h_axis = torch.where(is_image, start + k // w, text)
    w_axis = torch.where(is_image, start + k % w, text)
    position_ids = torch.stack([t_axis, h_axis, w_axis])[:, None, :]
    rope_delta = torch.where(has_image, delta, torch.zeros_like(delta))
    return position_ids, rope_delta.reshape(1)


class Qwen3VLKvCacheLM(KvCacheVLM):
    """Qwen3-VL's language model, with the image features as prefill inputs.

    * `prefill(input_ids, cache_position, input_length, image_embeds,
      deepstack0, deepstack1, deepstack2, image_grid)`: the deepstack
      features are added after the first three decoder layers, and the
      M-RoPE positions come from `mrope_positions`, whose `rope_delta`
      prefill keeps in module state.
    * `decode(input_ids, cache_position)`: at the cache position plus
      `rope_delta` on all three axes.
    * `vision(pixel_values)`: `encoder` (a `vision_encoder`) on one image.
    """

    # rope_delta is module state too: prefill writes it, decode reads it.
    state_prefixes = (*KvCacheVLM.state_prefixes, "rope_delta")

    def __init__(
        self,
        model: torch.nn.Module,
        encoder: VisionEncoder,
        max_seq_len: int,
        block_seq_stride: int,
    ) -> None:
        super().__init__(
            model.model.language_model,
            model.lm_head,
            encoder,
            int(model.config.image_token_id),
            max_seq_len,
            block_seq_stride,
        )
        self.register_buffer("rope_delta", torch.zeros(1, dtype=torch.int64))

    def _prefill_positions(
        self, input_ids: torch.Tensor, image_features: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        position_ids, rope_delta = mrope_positions(
            input_ids, self.image_token_id, image_features[-1]
        )
        # Not copy_: iree-turbine materializes a module global only where a
        # function reads the buffer, and a store to one prefill never reads
        # fails to import ("Cannot store value to unmapped global"). This reads
        # it, and is exact for an integer.
        self.rope_delta.mul_(0).add_(rope_delta)
        return position_ids

    def _decode_positions(self, kv_length: int | torch.SymInt) -> torch.Tensor:
        position = torch.arange(kv_length - 1, kv_length) + self.rope_delta
        return position.view(1, 1, 1).expand(3, 1, 1)

    def _image_kwargs(
        self, is_image: torch.Tensor, image_features: tuple[torch.Tensor, ...]
    ) -> dict[str, Any]:
        _, deepstack0, deepstack1, deepstack2, _ = image_features
        return {
            "visual_pos_masks": is_image,
            "deepstack_visual_embeds": [deepstack0, deepstack1, deepstack2],
        }

    def example_prefill_inputs(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, dict[int, Any]]]:
        # 64 tokens, a 256x256 image.
        features, shapes = self.example_image_features(
            ["image_embeds", "deepstack0", "deepstack1", "deepstack2"], tokens=64
        )
        return (*features, torch.tensor([8, 8])), {**shapes, "image_grid": {}}

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        input_length: torch.Tensor,
        image_embeds: torch.Tensor,
        deepstack0: torch.Tensor,
        deepstack1: torch.Tensor,
        deepstack2: torch.Tensor,
        image_grid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._prefill(
            input_ids,
            cache_position,
            input_length,
            image_embeds,
            deepstack0,
            deepstack1,
            deepstack2,
            image_grid,
        )

    def reset_cache(self) -> None:
        super().reset_cache()
        self.rope_delta.zero_()
