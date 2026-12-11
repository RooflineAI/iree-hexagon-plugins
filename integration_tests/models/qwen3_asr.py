# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen3-ASR as a `KvCacheVLM` (see vlm.py), with audio in place of an image.

* `static_encoder`: patches the audio tower for one all-valid clip length, so
  that it exports (see below).
* `AudioEncoder`: the patched tower and the projector on one clip length,
  log-mel features [1, 128, frames] in, audio embeddings [tokens, hidden] out.
* `Qwen3ASRKvCacheLM`: the language model, whose `prefill` takes the audio
  embeddings in place of the prompt's audio placeholder tokens, and whose
  `audio` function runs the encoder. The language model is a plain Qwen3:
  default positions, no further prefill arguments.

The encoder patches, all bit-identical in eager torch on an all-valid clip:
  * the window bookkeeping (cu_seqlens, valid post-CNN positions) is computed
    once from an all-valid mask of the clip length and frozen - torch.export
    cannot trace it, it depends on mask values;
  * the attention skips the `split` into windows when there is one window: the
    export of that split produces a torch.aten.unflatten.int that segfaults
    torch-mlir's ConvertAtenUnflattenIntOp on every target.
A clip shorter than the clip length is zero-padded to it; the padding is
encoded as silence rather than masked out.
"""

from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn.functional as F
from transformers.models.qwen3_asr import modeling_qwen3_asr as mq

from integration_tests.models.vlm import KvCacheVLM


def audio_tokens(encoder: torch.nn.Module, frames: int) -> int:
    """The number of audio embeddings of a clip of `frames` mel frames."""
    return int(
        mq._get_feat_extract_output_lengths(torch.tensor(frames), encoder.n_window)
    )


def static_encoder(encoder: torch.nn.Module, frames: int) -> None:
    """Patches the `Qwen3ASREncoder` `encoder` for clips of `frames` all-valid
    mel frames, a multiple of `2 * n_window`; its mask argument is ignored."""
    mask = torch.ones(1, frames, dtype=torch.long)
    chunk_len = encoder.n_window * 2
    num_chunks = frames // chunk_len
    chunk_lengths = mask.view(1, num_chunks, chunk_len).sum(-1).reshape(-1)
    cu = mq.get_audio_cu_seqlens(
        chunk_lengths, mask.sum(-1), encoder.n_window_infer, encoder.n_window
    )
    split_lengths = (cu[1:] - cu[:-1]).tolist()

    def attention_forward(self, hidden_states, cu_seqlens, max_seqlen=None, **kwargs):
        seq_length, _ = hidden_states.size()
        q, k, v = (
            proj(hidden_states)
            .reshape(seq_length, self.num_heads, -1)
            .transpose(0, 1)
            .unsqueeze(0)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        if len(split_lengths) == 1:
            out = F.scaled_dot_product_attention(q, k, v, scale=self.scaling)
        else:
            out = torch.cat(
                [
                    F.scaled_dot_product_attention(qq, kk, vv, scale=self.scaling)
                    for qq, kk, vv in zip(
                        *(t.split(split_lengths, 2) for t in (q, k, v))
                    )
                ],
                dim=2,
            )
        return self.out_proj(out.transpose(1, 2).reshape(seq_length, -1).contiguous())

    def encoder_forward(self, input_features, input_features_mask, **kwargs):
        bsz, mels, _ = input_features.shape
        x = (
            input_features.view(bsz, mels, num_chunks, chunk_len)
            .permute(0, 2, 1, 3)
            .reshape(bsz * num_chunks, 1, mels, chunk_len)
        )
        x = F.gelu(self.conv2d1(x))
        x = F.gelu(self.conv2d2(x))
        x = F.gelu(self.conv2d3(x))
        chunks, channels, freq, steps = x.size()
        x = self.conv_out(
            x.permute(0, 3, 1, 2).contiguous().view(chunks, steps, channels * freq)
        )
        x = x + self.positional_embedding.positional_embedding[:steps].to(x.dtype)
        # A full mask keeps every post-CNN position, in order.
        h = x.reshape(-1, x.shape[-1])
        for layer in self.layers:
            h = layer(h, None, max_seqlen=None)[0]
        return mq.BaseModelOutputWithPooling(last_hidden_state=self.ln_post(h))

    encoder.forward = types.MethodType(encoder_forward, encoder)
    for layer in encoder.layers:
        layer.self_attn.forward = types.MethodType(attention_forward, layer.self_attn)


class AudioEncoder(torch.nn.Module):
    """The audio tower, patched by `static_encoder` for clips of `frames`
    frames, and the projector into the language model's embedding space, as
    `Qwen3ASRModel.get_audio_features`.

    `forward(input_features [1, 128, frames]) -> (audio_embeds [tokens,
    hidden],)`.
    """

    def __init__(
        self, tower: torch.nn.Module, projector: torch.nn.Module, frames: int
    ) -> None:
        super().__init__()
        static_encoder(tower, frames)
        self.tower = tower
        self.projector = projector
        self.frames = frames
        self.tokens = audio_tokens(tower, frames)

    def forward(self, input_features: torch.Tensor) -> tuple[torch.Tensor]:
        hidden = self.tower(input_features, None).last_hidden_state
        return (self.projector(hidden),)


class Qwen3ASRKvCacheLM(KvCacheVLM):
    """Qwen3-ASR's language model, with the audio embeddings as a prefill
    input.

    * `audio(input_features) -> audio_embeds`: `encoder` (an `AudioEncoder`)
      on one clip.
    * `prefill(input_ids, cache_position, input_length, audio_embeds)`: the
      i-th `<|audio_pad|>` token of the prompt takes the i-th embedding.
    * `decode(input_ids, cache_position)`: text only.

    `KvCacheVLM.image_token_id` holds the audio placeholder token.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        frames: int,
        max_seq_len: int,
        block_seq_stride: int,
    ) -> None:
        encoder = AudioEncoder(
            model.model.audio_tower, model.model.multi_modal_projector, frames
        )
        super().__init__(
            model.model.language_model,
            model.lm_head,
            encoder,
            int(model.config.audio_token_id),
            max_seq_len,
            block_seq_stride,
        )

    def example_prefill_inputs(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, dict[int, Any]]]:
        return self.example_image_features(["audio_embeds"], self.encoder.tokens)

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        input_length: torch.Tensor,
        audio_embeds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._prefill(input_ids, cache_position, input_length, audio_embeds)

    @torch.no_grad()
    def audio(self, input_features: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The encoder's outputs for one clip: what `prefill` takes after
        `input_length`."""
        return tuple(self.encoder(input_features))
