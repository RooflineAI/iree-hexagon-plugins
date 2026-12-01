# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""What a VLM needs before iree-run-llm: an image and a prompt in, the
vision encoder's input and the prompt out.

This is model knowledge (image size and layout, chat template, how many
placeholder tokens one image takes), so it lives here, next to the model
code, and not in iree-run-llm. The suite's import and
integration_tests/tools/preprocess_vlm.py use the same processor, so the
reference and the device see the same pixels and prompt.
"""

from __future__ import annotations

from typing import Literal, Protocol, get_args

import numpy as np
from PIL import Image

# How a non-square image becomes the encoder's square: `stretch` resizes it
# to the square, distorting its aspect ratio; `pad` resizes it to fit and
# pads the short side, centred, with mid-grey (0 after the encoders' 0.5/0.5
# normalization).
Fit = Literal["stretch", "pad"]
FITS: tuple[Fit, ...] = get_args(Fit)
_PAD_COLOR = (128, 128, 128)


class VlmProcessor(Protocol):
    def chat_prompt(self, prompt: str) -> str:
        """The chat template for one image and the user's `prompt`, with the
        image placeholder as the template writes it."""
        ...

    def pixel_values(self, image: Image.Image) -> np.ndarray:
        """`image` as the vision encoder takes it."""
        ...

    def process(self, image: Image.Image, prompt: str) -> tuple[str, np.ndarray]:
        """`prompt` with its image placeholder expanded as the language model
        takes it, and `pixel_values(image)`."""
        ...


def fit_square(image: Image.Image, side: int, fit: Fit) -> Image.Image:
    """`image` as RGB, `side` x `side`, resized with bicubic resampling (as
    the HF image processors do); an image of that size already is unchanged."""
    image = image.convert("RGB")
    if image.size == (side, side):
        return image
    if fit == "stretch":
        return image.resize((side, side), Image.Resampling.BICUBIC)
    if fit != "pad":
        raise ValueError(f"unknown fit {fit!r}, expected one of {FITS}")
    width, height = image.size
    scale = side / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    canvas = Image.new("RGB", (side, side), _PAD_COLOR)
    canvas.paste(
        image.resize(size, Image.Resampling.BICUBIC),
        ((side - size[0]) // 2, (side - size[1]) // 2),
    )
    return canvas


class Qwen3VLProcessor:
    """Qwen3-VL with a fixed-size encoder (see qwen3_vl.vision_encoder).

    The image is fitted to `side` x `side`, unlike HF's processor, which keeps
    roughly the image's own size and aspect ratio. HF's image processor then
    rescales, normalizes and patchifies it, as for the real model: the encoder
    takes its `pixel_values`, [tokens * 4, 1536] in f16.
    """

    IMAGE_PAD = "<|image_pad|>"

    def __init__(
        self, side: int, model_id: str, revision: str, fit: Fit = "stretch"
    ) -> None:
        # The PIL backend: the default one needs torchvision.
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
            Qwen2VLImageProcessorPil,
        )

        self.image_processor = Qwen2VLImageProcessorPil.from_pretrained(
            model_id, revision=revision
        )
        # One image token per merged patch.
        self.image_factor = (
            self.image_processor.patch_size * self.image_processor.merge_size
        )
        if side % self.image_factor:
            raise ValueError(f"side {side} is not a multiple of {self.image_factor}")
        self.side = side
        self.fit = fit

    @property
    def num_image_tokens(self) -> int:
        return (self.side // self.image_factor) ** 2

    def chat_prompt(self, prompt: str) -> str:
        """Qwen3-VL's chat template (ChatML with Qwen-VL's vision markers) for
        one user turn: the image, then `prompt`, no system message, and the
        generation prompt that starts the assistant's answer.

        Checked against (chat_template.json, apply_chat_template with
        add_generation_prompt=True)
        """
        return (
            "<|im_start|>user\n<|vision_start|>"
            f"{self.IMAGE_PAD}<|vision_end|>{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    def pixel_values(self, image: Image.Image) -> np.ndarray:
        fitted = fit_square(image, self.side, self.fit)
        out = self.image_processor(
            images=[fitted], do_resize=False, return_tensors="np"
        )
        return out["pixel_values"].astype(np.float16)

    def process(self, image: Image.Image, prompt: str) -> tuple[str, np.ndarray]:
        if prompt.count(self.IMAGE_PAD) != 1:
            raise ValueError(
                f"the prompt needs exactly one {self.IMAGE_PAD}: {prompt!r}"
            )
        expanded = prompt.replace(
            self.IMAGE_PAD, self.IMAGE_PAD * self.num_image_tokens
        )
        return expanded, self.pixel_values(image)
