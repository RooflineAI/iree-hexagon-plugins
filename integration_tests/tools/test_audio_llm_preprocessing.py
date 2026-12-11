# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""iree-run-audio-llm's log-mel features against HF's, on the host.

iree-run-audio-llm --preprocess_only, built for the host, with the Qwen3-ASR
entry's committed audio_llm.flags, as the model tests run it, has to give the
features of HF's Qwen3ASRFeatureExtractor to about one f16 ulp: for the
entry's clip, and for clips shorter (zero-padded) and longer (trimmed) than
the export's 4 s.

The binary is //tools:iree-run-audio-llm, built for the host; without it (e.g. no
bazel), the tests are skipped. No device, no weights.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from integration_tests.tools.vlm_chat import snapshot

pytestmark = pytest.mark.smoke

_QWEN_ASR = ("Qwen/Qwen3-ASR-0.6B-hf", "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c")
# The model entry whose committed audio_llm.flags hold our export's flags.
_ENTRY = Path(__file__).resolve().parents[1] / "models/Qwen/Qwen3-ASR-0.6B-kv-cache"
_ENTRY_CLIP = Path(__file__).resolve().parents[1] / "inputs/speech-sleep-function.wav"
_SAMPLE_RATE = 16000
_HOP = 160
# --audio_frames in the entry's audio_llm.flags.
_FRAMES = 400
# The f16 features against HF's float32 ones: about one f16 ulp of their
# values (up to ~1.5).
_ATOL = 2e-3
_MAX_RELATIVE_L2_PERCENT = 0.05


@pytest.fixture(scope="module")
def iree_run_audio_llm() -> Path:
    # Not resolve_bazel_artifact: see test_vlm_preprocessing.py.
    target = "//tools:iree-run-audio-llm"
    if shutil.which("bazel") is None:
        pytest.skip(f"no host iree-run-audio-llm: no bazel to locate {target}")
    query = subprocess.run(
        ["bazel", "info", "bazel-bin"],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    if query.returncode != 0:
        pytest.skip(
            "no host iree-run-audio-llm: 'bazel info bazel-bin' failed:\n"
            f"{query.stderr}"
        )
    path = Path(query.stdout.strip()) / "tools" / "iree-run-audio-llm"
    if not path.exists():
        pytest.skip(f"no host iree-run-audio-llm: run 'bazel build {target}' first")
    return path


def _write_pcm16(path: Path, samples: np.ndarray) -> None:
    pcm = np.clip(np.round(samples * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(_SAMPLE_RATE)
        file.writeframes(pcm.tobytes())


def _read_pcm16(path: Path) -> np.ndarray:
    """As iree-run-audio-llm reads it: scaled by 1/32768."""
    with wave.open(str(path)) as file:
        assert (file.getnchannels(), file.getsampwidth(), file.getframerate()) == (
            1,
            2,
            _SAMPLE_RATE,
        )
        data = file.readframes(file.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def _synthetic_clip(seconds: float) -> np.ndarray:
    """A chirp with noise, so that every mel bin has something in it."""
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * _SAMPLE_RATE)) / _SAMPLE_RATE
    chirp = np.sin(2 * np.pi * (100 + 900 * t) * t)
    return (0.4 * chirp + 0.05 * rng.standard_normal(t.size)).astype(np.float32)


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directory = tmp_path_factory.mktemp("clips")
    paths = {"entry": _ENTRY_CLIP}
    for name, seconds in (("short_2.5s", 2.5), ("long_5.3s", 5.3)):
        paths[name] = directory / f"{name}.wav"
        _write_pcm16(paths[name], _synthetic_clip(seconds))
    return paths


def _hf_features(clip: Path) -> np.ndarray:
    """Qwen3ASRFeatureExtractor's features of `clip`, zero-padded or trimmed
    to the export's length first, as iree-run-audio-llm does."""
    from transformers import AutoFeatureExtractor

    samples = _FRAMES * _HOP
    waveform = _read_pcm16(clip)[:samples]
    waveform = np.pad(waveform, (0, samples - waveform.size))
    extractor = AutoFeatureExtractor.from_pretrained(
        snapshot(*_QWEN_ASR, files=("processor_config.json",))
    )
    return np.asarray(extractor._torch_extract_fbank_features(waveform[None, :]))


@pytest.mark.parametrize("name", ["entry", "short_2.5s", "long_5.3s"])
def test_log_mel_matches_hf(
    iree_run_audio_llm: Path, clips: dict[str, Path], tmp_path: Path, name: str
) -> None:
    prefix = tmp_path / "features"
    subprocess.run(
        [
            str(iree_run_audio_llm),
            "--preprocess_only",
            f"--flagfile={_ENTRY / 'audio_llm.flags'}",
            f"--audio={clips[name]}",
            f"--audio_features_output_prefix={prefix}",
        ],
        cwd=_ENTRY,
        check=True,
        capture_output=True,
    )
    ours = np.load(f"{prefix}0.npy")
    reference = _hf_features(clips[name])
    assert ours.dtype == np.float16
    assert ours.shape == reference.shape == (1, 128, _FRAMES)
    ours = ours.astype(np.float32)
    np.testing.assert_allclose(ours, reference, rtol=0, atol=_ATOL)
    relative_l2 = 100 * np.linalg.norm(ours - reference) / np.linalg.norm(reference)
    assert relative_l2 < _MAX_RELATIVE_L2_PERCENT
