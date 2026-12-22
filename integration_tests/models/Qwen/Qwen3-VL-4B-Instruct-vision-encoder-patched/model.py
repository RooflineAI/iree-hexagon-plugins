# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qwen3-VL-4B-Instruct's vision encoder, one 256x256 image.

The other half of Qwen/Qwen3-VL-4B-Instruct, whose entry runs only the
language model. Image in, the four tensors the language model consumes out:
the merged image embeddings and the three deepstack features, each [64, 2560].

Use the same vision tower as the generation test. The fixed grid lets the
exporter precompute positions and interpolation weights that Transformers
otherwise derives from tensor values. This standalone test also exercises
the image processor's patch layout inside the graph.
"""

import torch
from transformers import Qwen3VLForConditionalGeneration

from integration_tests.models.Qwen.qwen3_vl import vision_encoder

_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
_SIDE = 256  # pixels; a multiple of patch_size * merge_size, so the processor would not resize it
# preprocessor_config.json of the pinned revision.
_PATCH, _MERGE, _TEMPORAL, _MEAN, _STD = 16, 2, 2, 0.5, 0.5


class _VisionEncoder(torch.nn.Module):
    def __init__(self, visual: torch.nn.Module) -> None:
        super().__init__()
        self.visual = vision_encoder(visual, _SIDE)

    def forward(self, image: torch.Tensor):
        # image: [1, 3, H, W] in 0..1. The image processor's rescale is the
        # suite's /255; normalize and patchify follow
        # Qwen2VLImageProcessorPil.patchify: (gh, gw, mh, mw, C, t, ph, pw).
        x = (image[0] - _MEAN) / _STD
        c, g = x.shape[0], _SIDE // _PATCH
        x = x.reshape(c, g // _MERGE, _MERGE, _PATCH, g // _MERGE, _MERGE, _PATCH)
        x = x.permute(1, 4, 2, 5, 0, 3, 6).unsqueeze(5)
        x = x.expand(-1, -1, -1, -1, -1, _TEMPORAL, -1, -1)
        pixel_values = x.reshape(g * g, c * _TEMPORAL * _PATCH * _PATCH)
        # Only the KV-cache prefill consumes the final grid output.
        return self.visual(pixel_values)[:-1]


def get_model() -> torch.nn.Module:
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        _MODEL_ID,
        revision=_REVISION,
        dtype=torch.float16,
        attn_implementation="sdpa",
    )
    model.to(dtype=torch.float16)
    return _VisionEncoder(model.model.visual)
