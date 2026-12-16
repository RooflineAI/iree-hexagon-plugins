# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""A VLM as one module with three functions: vision, prefill and decode.

The whole multimodal forward does not export as one graph (transformers
derives its shapes from the image through Python code), so the vision encoder
and the language model are separate functions of one module, a `KvCacheVLM`:

  * `vision(pixel_values) -> image_features`: the encoder on one image, as
    iree-run-vlm preprocesses it (with the entry's vlm.flags, see
    tools/vlm_chat.py). Its outputs are what `prefill` takes after
    `input_length`; the first is the image embeddings, one row per image
    token.
  * `prefill(input_ids, cache_position, input_length, *image_features)`: as
    `KvCacheLM.prefill`, with the image embeddings in place of the prompt's
    image tokens.
  * `decode(input_ids, cache_position)`: as `KvCacheLM.decode`, text only.

iree-run-vlm preprocesses an image and runs `vision` on it on the device
before prefill (with `--prefill_image_function=prefill` for this export). The
suite exports all three (see `stages/importing.py`) and checks them together
against `generate_greedy`.

A model adds what is its own through the hooks below: its position ids, the
extra language model arguments the image features feed (e.g. Qwen3-VL's
deepstack), and the example features of the export. It also spells out
`prefill`'s arguments, because torch.export takes the names of the dynamic
shapes from the signature and cannot export a `*image_features` one.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers.exporters.utils import precompute_export_inputs

from integration_tests.models.kv_cache.llm import KvCacheLM


class VisionEncoder(torch.nn.Module):
    """A transformers vision tower on images of one size.

    `size_inputs` describe that size as the tower takes it (e.g. Qwen-VL's
    `grid_thw`). The tower derives further inputs from them (cu_seqlens,
    position ids, interpolation indices, ...) with data-dependent shapes,
    which do not export; for one size they are constants, which
    transformers' export input preparers compute once, here.

    `forward(pixel_values)` returns the tower's output fields `outputs`, in
    order and flattened (a list field gives one tensor per element), then
    `extra_outputs`, constants the language model takes with them.
    """

    def __init__(
        self,
        tower: torch.nn.Module,
        size_inputs: dict[str, torch.Tensor],
        outputs: list[str],
        extra_outputs: tuple[torch.Tensor, ...] = (),
    ) -> None:
        super().__init__()
        self.tower = tower
        inputs: dict[str, Any] = dict(size_inputs)
        precompute_export_inputs(tower, inputs)
        self.input_names = []
        for name, value in inputs.items():
            if isinstance(value, torch.Tensor):
                self.register_buffer(name, value, persistent=False)
                self.input_names.append(name)
        self.outputs = outputs
        self.extra_names = []
        for index, value in enumerate(extra_outputs):
            self.register_buffer(f"extra_output{index}", value, persistent=False)
            self.extra_names.append(f"extra_output{index}")

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        inputs = {name: getattr(self, name) for name in self.input_names}
        out = self.tower(pixel_values, **inputs, return_dict=True)
        tensors: list[torch.Tensor] = []
        for name in self.outputs:
            value = getattr(out, name)
            tensors.extend(value if isinstance(value, (list, tuple)) else [value])
        # Copies, so that the export returns values rather than buffers.
        return (*tensors, *(getattr(self, name) + 0 for name in self.extra_names))


class KvCacheVLM(KvCacheLM):
    """A language model with a vision encoder, its KV cache in module state.

    `language_model` is the text model (without `lm_head`), as `KvCacheLM`
    takes it; `encoder` maps an image to the image features `prefill` takes.
    """

    def __init__(
        self,
        language_model: torch.nn.Module,
        lm_head: torch.nn.Module,
        encoder: torch.nn.Module,
        image_token_id: int,
        max_seq_len: int,
        block_seq_stride: int,
    ) -> None:
        # KvCacheLM sets the text model's attention implementation and builds
        # the cache from its config; the encoder keeps its own.
        super().__init__(language_model, max_seq_len, block_seq_stride)
        self.lm_head = lm_head
        # The suite checks the prompt's image token count against this.
        self.image_token_id = image_token_id
        self.hidden_size = int(self.config.hidden_size)
        # A submodule: its weights are part of the module, for `vision`.
        self.encoder = encoder

    # Hooks.

    def _prefill_positions(
        self, input_ids: torch.Tensor, image_features: tuple[torch.Tensor, ...]
    ) -> torch.Tensor | None:
        """Prefill's position ids; None for the language model's default."""
        return None

    def _decode_positions(self, kv_length: int | torch.SymInt) -> torch.Tensor | None:
        """Decode's position ids, at `kv_length - 1`; None for the language
        model's default."""
        return None

    def _image_kwargs(
        self, is_image: torch.Tensor, image_features: tuple[torch.Tensor, ...]
    ) -> dict[str, Any]:
        """Further language model arguments of prefill, from the image
        features after the embeddings and the image token mask [batch, P]."""
        return {}

    def _token_kwargs(self, input_ids: torch.Tensor) -> dict[str, Any]:
        """Further language model arguments of prefill and decode, from the
        token ids (e.g. Gemma 4's per-layer embeddings, which a model fed
        `inputs_embeds` cannot look up itself)."""
        return {}

    # The shared parts.

    def _run(
        self,
        inputs_embeds: torch.Tensor,
        kv_length: int | torch.SymInt,
        mask: Any,
        position_ids: torch.Tensor | None,
        **kwargs: Any,
    ) -> torch.Tensor:
        # As KvCacheLM._logits.
        self.kv_cache.past_seen_tokens = kv_length - inputs_embeds.shape[1]
        out = self.model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=mask,
            position_ids=position_ids,
            past_key_values=self.kv_cache,
            use_cache=True,
            **kwargs,
        )
        return self.lm_head(out.last_hidden_state)

    def _prefill_logits(
        self,
        input_ids: torch.Tensor,
        kv_length: int | torch.SymInt,
        input_length: torch.Tensor,
        *image_features: torch.Tensor,
    ) -> torch.Tensor:
        image_embeds = image_features[0]
        embeds = self.model.get_input_embeddings()(input_ids)
        is_image = input_ids == self.image_token_id
        # The i-th image token takes the i-th embedding, as transformers' VLMs
        # do. The prompt must have one image token per embedding.
        embeds = embeds.masked_scatter(
            is_image[..., None].expand_as(embeds), image_embeds.to(embeds.dtype)
        )
        mask = self._prefill_mask(input_ids, kv_length, input_length)
        return self._run(
            embeds,
            kv_length,
            mask,
            self._prefill_positions(input_ids, image_features),
            **self._image_kwargs(is_image, image_features),
            **self._token_kwargs(input_ids),
        )

    def _decode_logits(
        self, input_ids: torch.Tensor, kv_length: int | torch.SymInt
    ) -> torch.Tensor:
        embeds = self.model.get_input_embeddings()(input_ids)
        mask = torch.zeros((input_ids.shape[0], 1, 1, 1), dtype=self.model.dtype)
        return self._run(
            embeds,
            kv_length,
            mask,
            self._decode_positions(kv_length),
            **self._token_kwargs(input_ids),
        )

    def _prefill(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        input_length: torch.Tensor,
        *image_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`prefill` for the subclass's spelled-out signature."""
        logits = self._prefill_logits(
            input_ids, cache_position.shape[-1], input_length, *image_features
        )
        next_token = torch.argmax(logits[0, input_length])[None, None]
        return next_token, logits

    def example_image_features(
        self, names: list[str], tokens: int
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, dict[int, Any]]]:
        """Example [tokens, hidden] features named `names`, and their dynamic
        shapes: any number of image tokens up to max_seq_len exports."""
        dim = torch.export.Dim("image_tokens", min=2, max=self.max_seq_len)
        # One tensor per argument: torch.export treats example inputs that
        # alias each other as one value, so passing the same tensor several
        # times makes every feature argument read the same (the last) input.
        args = tuple(
            torch.zeros(tokens, self.hidden_size, dtype=self.model.dtype) for _ in names
        )
        return args, {name: {0: dim} for name in names}

    @torch.no_grad()
    def vision(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The encoder's outputs for one image: what `prefill` takes after
        `input_length`."""
        return tuple(self.encoder(pixel_values))
