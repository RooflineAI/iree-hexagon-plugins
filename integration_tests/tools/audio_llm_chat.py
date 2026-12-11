# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The files iree-run-audio-llm needs for an audio model entry, the log-mel
features it gives a clip, and the tokens it prefills for a turn.

Next to its model.yaml, an audio model entry commits, as a VLM entry does (see
vlm_chat.py):

  * audio_llm.flags: all of iree-run-audio-llm's flags but the tokenizer, so
    it runs without --hf_dir: the clip length the export takes, the audio
    token, the stop tokens, and for an entry that generates --chat_template
    and --audio_prompt. Its last part, after "# Not from the HF files:",
    holds the export's own flags (e.g. the clip length).
  * chat_template.txt: the model's chat template in iree-run-audio-llm's
    format (tools/llm/chat.h). Only for an entry that generates.

`preprocess` runs the host iree-run-audio-llm on a clip with these flags: the
reference uses its features, so the model tests do not test the log-mel
features (tools/test_audio_llm_preprocessing.py does).
`read_entry_audio_llm_config` reads what the reference needs from them; the
test pushes them to the device from the entry's directory.
vlm_chat.build_prompt_ids, with the audio token and --audio_prompt, is the
Python mirror of what iree-run-audio-llm does with them for one turn.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from integration_tests.tools.vlm_chat import ChatTemplate, read_flag


@dataclass(frozen=True)
class AudioLlmConfig:
    """An audio model entry's committed iree-run-audio-llm files."""

    # The entry's directory, which holds chat_template.txt and audio_llm.flags.
    directory: Path
    chat_template: ChatTemplate
    # --audio_prompt, with {audio_token} for the one audio token.
    audio_prompt: str
    # --audio_token: the audio token's text, e.g. <|audio_pad|>.
    audio_token: str


def _entry_file(spec, name: str) -> Path:
    path = spec.directory / name
    if not path.exists():
        raise FileNotFoundError(
            f"{spec.name}: no {name}; see integration_tests/tools/audio_llm_chat.py"
        )
    return path


def preprocess(
    iree_run_audio_llm: Path, spec, clip: Path, output_dir: Path
) -> np.ndarray:
    """The log-mel features the host `iree_run_audio_llm` computes for `clip` with
    the entry's audio_llm.flags: the audio function's input."""
    prefix = output_dir / f"{clip.stem}_features"
    result = subprocess.run(
        [
            str(iree_run_audio_llm),
            "--preprocess_only",
            f"--flagfile={_entry_file(spec, 'audio_llm.flags')}",
            f"--audio={clip}",
            f"--audio_features_output_prefix={prefix}",
        ],
        # The flagfile's paths are relative to the entry's directory.
        cwd=spec.directory,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{spec.name}: iree-run-audio-llm --preprocess_only failed on {clip}:\n"
            f"{result.stdout}{result.stderr}"
        )
    return np.load(f"{prefix}0.npy")


def read_entry_audio_llm_config(spec) -> AudioLlmConfig:
    """An audio model entry's chat_template.txt and audio_llm.flags."""
    template_file = _entry_file(spec, "chat_template.txt")
    flagfile = _entry_file(spec, "audio_llm.flags")
    return AudioLlmConfig(
        directory=spec.directory,
        chat_template=ChatTemplate.parse(template_file.read_text()),
        audio_prompt=read_flag(flagfile, "audio_prompt"),
        audio_token=read_flag(flagfile, "audio_token"),
    )
