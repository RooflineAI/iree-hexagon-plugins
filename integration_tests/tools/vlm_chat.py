# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The files iree-run-vlm needs for a VLM model entry, the pixel values it
gives an image, and the tokens it prefills for a turn.

Next to its model.yaml, a VLM entry commits, written by hand from the
model's HF files (get_hf_model() in its model.py):

  * vlm.flags: all of iree-run-vlm's flags but the tokenizer, so it runs
    without --hf_dir: the image preprocessing, the image token, the stop
    tokens, and for an entry that generates --chat_template and
    --image_prompt. Its last part, after "# Not from the HF files:", holds
    the export's own flags (e.g. a fixed image size).
  * chat_template.txt: the model's chat template in iree-run-vlm's format
    (tools/llm/chat.h). Only for an entry that generates.

`preprocess` runs the host iree-run-vlm on an image with these flags: the
reference uses its pixel values, so the model tests do not test the
preprocessing (tools/test_vlm_preprocessing.py does, --hf_dir included).
`read_entry_vlm_config` reads what the reference needs from them; the test
pushes them to the device from the entry's directory. `build_prompt_ids` is the
Python mirror of what iree-run-vlm does with them for one turn, for the
reference tokens.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The HF files iree-run-vlm reads with --hf_dir, those the model has.
HF_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
)


@dataclass(frozen=True)
class ChatTemplate:
    """A chat template in iree-run-vlm's format (tools/llm/chat.h):
    preamble{turn}separator{begin}prefix{prompt}suffix, with {media} in
    prefix or suffix."""

    preamble: str
    separator: str
    prefix: str
    suffix: str

    @staticmethod
    def parse(text: str) -> ChatTemplate:
        """The template in a chat_template.txt."""
        preamble, turn, rest = text.partition("{turn}")
        separator, begin, rest = rest.partition("{begin}")
        prefix, prompt, suffix = rest.partition("{prompt}")
        if not (turn and begin and prompt):
            raise ValueError(
                f"not a chat template with {{turn}}, {{begin}} and {{prompt}}: {text!r}"
            )
        return ChatTemplate(preamble, separator, prefix, suffix)

    def render(self, prompt: str, first: bool, image_text: str | None) -> str:
        # FIXME: Update in case chat.c or media.c change
        """What iree-run-vlm puts into the model for one turn: `prompt` in
        the template, with `image_text` where the image goes (see
        iree_llm_chat_template_apply)."""
        media = image_text or ""
        prefix, suffix = self.prefix, self.suffix
        if media and "{media}" not in prefix + suffix:
            raise ValueError("the prompt has media, but the template has no {media}")
        prefix = prefix.replace("{media}", media)
        suffix = suffix.replace("{media}", media)
        text = prefix + prompt + suffix
        return (self.preamble if first else self.separator) + text


@dataclass(frozen=True)
class VlmConfig:
    """A VLM entry's committed iree-run-vlm files."""

    # The entry's directory, which holds chat_template.txt and vlm.flags.
    directory: Path
    chat_template: ChatTemplate
    # --image_prompt, with {image_token} for the one image token.
    image_prompt: str
    # --image_token: the image token's text, e.g. <|image_pad|>.
    image_token: str


def _unescape(text: str) -> str:
    """A flagfile value with iree-run-vlm's \\n, \\t and \\\\ escapes
    resolved."""
    escapes = {"n": "\n", "t": "\t", "\\": "\\"}
    out, i = [], 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text) and text[i + 1] in escapes:
            out.append(escapes[text[i + 1]])
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def read_flag(flagfile: Path, name: str) -> str:
    """The value of --`name` in `flagfile`, the last if repeated, escapes
    resolved."""
    values = [
        _unescape(line.partition("=")[2])
        for line in flagfile.read_text().splitlines()
        if line.startswith(f"--{name}=")
    ]
    if not values:
        raise ValueError(f"{flagfile} has no --{name}")
    return values[-1]


def snapshot(model_id: str, revision: str | None = None, files=HF_FILES) -> Path:
    """The local directory of `model_id`'s `files` (no weights)."""
    path = Path(model_id)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(model_id, revision=revision, allow_patterns=list(files))
    )


def _entry_file(spec, name: str) -> Path:
    path = spec.directory / name
    if not path.exists():
        raise FileNotFoundError(f"{spec.name}: no {name}")
    return path


def preprocess(iree_run_vlm: Path, spec, image: Path, output_dir: Path) -> np.ndarray:
    """`image` as the host `iree_run_vlm` preprocesses it with the entry's
    vlm.flags: the vision function's input."""
    prefix = output_dir / f"{image.stem}_pixel_values"
    result = subprocess.run(
        [
            str(iree_run_vlm),
            "--preprocess_only",
            f"--flagfile={_entry_file(spec, 'vlm.flags')}",
            f"--image={image}",
            f"--pixel_values_output_prefix={prefix}",
        ],
        # The flagfile's paths are relative to the entry's directory.
        cwd=spec.directory,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{spec.name}: iree-run-vlm --preprocess_only failed on {image}:\n"
            f"{result.stdout}{result.stderr}"
        )
    return np.load(f"{prefix}0.npy")


def read_entry_vlm_config(spec) -> VlmConfig:
    """A VLM entry's chat_template.txt and vlm.flags."""
    template_file = _entry_file(spec, "chat_template.txt")
    flagfile = _entry_file(spec, "vlm.flags")
    return VlmConfig(
        directory=spec.directory,
        chat_template=ChatTemplate.parse(template_file.read_text()),
        image_prompt=read_flag(flagfile, "image_prompt"),
        image_token=read_flag(flagfile, "image_token"),
    )


def build_prompt_ids(
    encode,
    image_token_text: str,
    template: ChatTemplate,
    image_prompt: str,
    image_token_id: int,
    prompt: str,
    first: bool,
    image_token_count: int | None,
    placeholder: str = "{image_token}",
) -> list[int]:
    """The prompt token IDs iree-run-vlm prefills for one turn: `prompt` in
    `template`, with `image_prompt` holding one image token (`placeholder`),
    tokenized with `encode` (text -> ids, without special tokens, as
    --add_special_tokens=false), then that token repeated
    `image_token_count` times. No image with `image_token_count` None.

    It does not run the vision function: `image_token_count` is the number of
    embeddings it returns. iree-run-audio-llm does the same with its audio token
    (--audio_prompt, placeholder "{audio_token}")."""
    image_text = None
    if image_token_count is not None:
        image_text = image_prompt.replace(placeholder, image_token_text)
    text = template.render(prompt, first, image_text)
    ids = list(encode(text))
    if image_token_count is None:
        return ids
    if ids.count(image_token_id) != 1:
        raise ValueError(f"turn {text!r} holds the image token not once: {ids}")
    at = ids.index(image_token_id)
    return ids[:at] + [image_token_id] * image_token_count + ids[at + 1 :]
