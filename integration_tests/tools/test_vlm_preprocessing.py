# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""iree-run-vlm's preprocessing against HF's and PIL's, on the host.

* iree-run-vlm --preprocess_only, built for the host, has to give the pixel
  values of HF's PIL-backend image processors exactly, from the HF JSON
  alone (--hf_dir: Qwen's smart_resize, Gemma 3's stretch) and with our
  Qwen3-VL export's committed vlm.flags alone (fixed-size fit and pad, in
  f16), as the model tests run it, for images of several modes and sizes.
* --hf_dir with the export's own flags has to give the same preprocessing as
  the Qwen3-VL entry's committed vlm.flags (dev_tools/vlm_config.py wrote them
  from it): the model tests run without --hf_dir.
* Its resize alone has to give PIL's Image.resize values exactly, bicubic and
  bilinear, downscaling and upscaling; this needs no HF files.

The binary is //tools:iree-run-vlm, built for the host; without it (e.g. no
bazel), the preprocessing tests are skipped. No device, no weights.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from integration_tests.tools.vlm_chat import snapshot

pytestmark = pytest.mark.smoke

_QWEN = ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203")
# The model entry whose committed vlm.flags hold our export's flags.
_QWEN_EXPORT = (
    Path(__file__).resolve().parents[1] / "models/Qwen/Qwen3-VL-2B-Instruct-kv-cache"
)
_GEMMA = ("google/gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767")

# name, PIL mode, width, height
_IMAGES = [
    ("rgb_640x360", "RGB", 640, 360),
    ("rgba_300x500", "RGBA", 300, 500),
    ("gray_123x77", "L", 123, 77),
    ("palette_1000x700", "P", 1000, 700),
    ("tiny_20x9", "RGB", 20, 9),
]


@pytest.fixture(scope="module")
def iree_run_vlm() -> Path:
    # Not resolve_bazel_artifact: `bazel cquery` lists the binary in every
    # configuration it was built in, the Android one of
    # //integration_tests:device_test_deps too. bazel-bin holds the top-level,
    # host configuration's.
    target = "//tools:iree-run-vlm"
    if shutil.which("bazel") is None:
        pytest.skip(f"no host iree-run-vlm: no bazel to locate {target}")
    query = subprocess.run(
        ["bazel", "info", "bazel-bin"],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    if query.returncode != 0:
        pytest.skip(
            f"no host iree-run-vlm: 'bazel info bazel-bin' failed:\n{query.stderr}"
        )
    path = Path(query.stdout.strip()) / "tools" / "iree-run-vlm"
    if not path.exists():
        pytest.skip(f"no host iree-run-vlm: run 'bazel build {target}' first")
    return path


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directory = tmp_path_factory.mktemp("images")
    rng = np.random.default_rng(0)
    paths = {}
    for name, mode, width, height in _IMAGES:
        pixels = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
        # Gradients, so that resampling has something to do besides noise.
        y, x = np.mgrid[0:height, 0:width]
        pixels[..., 0] = x * 255 // max(width - 1, 1)
        pixels[..., 1] = y * 255 // max(height - 1, 1)
        image = Image.fromarray(pixels, "RGBA")
        if mode == "P":
            image = image.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE)
        else:
            image = image.convert(mode)
        paths[name] = directory / f"{name}.png"
        image.save(paths[name])
    return paths


def _preprocess(
    binary: Path, hf_dir: Path | None, image: Path, flags: list[str]
) -> np.ndarray:
    prefix = image.with_name(image.stem + "_pixels")
    subprocess.run(
        [
            str(binary),
            "--preprocess_only",
            *((f"--hf_dir={hf_dir}",) if hf_dir else ()),
            f"--image={image}",
            f"--pixel_values_output_prefix={prefix}",
            *flags,
        ],
        check=True,
        capture_output=True,
    )
    return np.load(f"{prefix}0.npy")


@pytest.mark.parametrize("name", [name for name, *_ in _IMAGES])
def test_qwen_smart_resize_matches_hf(
    iree_run_vlm: Path, images: dict[str, Path], name: str
) -> None:
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
        Qwen2VLImageProcessorPil,
    )

    if name.startswith("tiny"):
        pytest.skip("HF's smart_resize rejects images under 32 pixels a side")
    hf_dir = snapshot(*_QWEN)
    with Image.open(images[name]) as image:
        reference = Qwen2VLImageProcessorPil.from_pretrained(hf_dir)(
            images=image.convert("RGB"), return_tensors="np"
        )["pixel_values"]
    ours = _preprocess(iree_run_vlm, hf_dir, images[name], [])
    np.testing.assert_array_equal(ours, np.asarray(reference, np.float32))


@pytest.mark.parametrize("name", [name for name, *_ in _IMAGES])
def test_gemma3_stretch_matches_hf(
    iree_run_vlm: Path, images: dict[str, Path], name: str
) -> None:
    from transformers.models.gemma3.image_processing_pil_gemma3 import (
        Gemma3ImageProcessorPil,
    )

    hf_dir = snapshot(*_GEMMA)
    with Image.open(images[name]) as image:
        reference = Gemma3ImageProcessorPil.from_pretrained(hf_dir)(
            images=image.convert("RGB"), return_tensors="np"
        )["pixel_values"]
    ours = _preprocess(iree_run_vlm, hf_dir, images[name], [])
    np.testing.assert_array_equal(ours, np.asarray(reference, np.float32))


@pytest.mark.parametrize("name", [name for name, *_ in _IMAGES])
def test_qwen_export_preprocessing_matches_hf(
    iree_run_vlm: Path, images: dict[str, Path], name: str
) -> None:
    """With the committed vlm.flags of our fixed-size Qwen3-VL export alone
    (fit into 256x256, pad with mid-grey, f16): PIL's fit and pad, then HF's
    processor without its own resize."""
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
        Qwen2VLImageProcessorPil,
    )

    side, pad_color = 256, (128, 128, 128)
    flagfile = _QWEN_EXPORT / "vlm.flags"
    lines = flagfile.read_text().splitlines()
    assert "--image_size=256" in lines and "--image_pad_color=128,128,128" in lines
    hf_dir = snapshot(*_QWEN)
    with Image.open(images[name]) as image:
        image = image.convert("RGB")
        width, height = image.size
        scale = side / max(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        fitted = Image.new("RGB", (side, side), pad_color)
        fitted.paste(
            image.resize(size, Image.Resampling.BICUBIC),
            ((side - size[0]) // 2, (side - size[1]) // 2),
        )
    reference = Qwen2VLImageProcessorPil.from_pretrained(hf_dir)(
        images=[fitted], do_resize=False, return_tensors="np"
    )["pixel_values"].astype(np.float16)
    ours = _preprocess(iree_run_vlm, None, images[name], [f"--flagfile={flagfile}"])
    assert ours.dtype == reference.dtype
    np.testing.assert_array_equal(ours, reference)


def _effective_image_flags(binary: Path, image: Path, flags: list[str]) -> list[str]:
    """--print_config's --image_* values, without where each came from."""
    result = subprocess.run(
        [
            str(binary),
            "--preprocess_only",
            "--print_config",
            *flags,
            f"--image={image}",
            f"--pixel_values_output_prefix={image.with_name('config_pixels')}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return [
        line.partition("  # ")[0]
        for line in result.stderr.splitlines()
        if line.startswith("--image_")
    ]


def test_hf_dir_matches_committed_flags(
    iree_run_vlm: Path, images: dict[str, Path]
) -> None:
    """--hf_dir with the Qwen3-VL entry's hand-written flags (after "# Not
    generated:") gives the same preprocessing as its committed vlm.flags
    alone."""
    flagfile = _QWEN_EXPORT / "vlm.flags"
    lines = flagfile.read_text().splitlines()
    kept = lines[lines.index("# Not generated:") + 1 :]
    image = images["rgb_640x360"]
    from_hf = _effective_image_flags(
        iree_run_vlm,
        image,
        [
            f"--hf_dir={snapshot(*_QWEN)}",
            *(line for line in kept if line.startswith("--")),
        ],
    )
    committed = _effective_image_flags(iree_run_vlm, image, [f"--flagfile={flagfile}"])
    assert from_hf == committed


@pytest.mark.parametrize("resample", ["bicubic", "bilinear"])
@pytest.mark.parametrize("size", [(224, 224), (448, 336)], ids=["224x224", "448x336"])
@pytest.mark.parametrize("name", [name for name, *_ in _IMAGES])
def test_resize_matches_pil(
    iree_run_vlm: Path,
    images: dict[str, Path],
    name: str,
    size: tuple[int, int],
    resample: str,
) -> None:
    """The resize alone (llm/image.c) against PIL's Image.resize: the 8-bit
    values exactly, downscaling and upscaling. Needs no HF files."""
    width, height = size
    prefix = images[name].with_name(f"{images[name].stem}_{resample}_{width}x{height}")
    subprocess.run(
        [
            str(iree_run_vlm),
            "--preprocess_only",
            f"--image={images[name]}",
            "--image_resize=stretch",
            f"--image_size={width}x{height}",
            f"--image_resample={resample}",
            # No rescale or normalization: the resized 8-bit values as they are.
            "--image_rescale_factor=0",
            "--image_mean=",
            "--image_layout=nchw",
            "--image_dtype=f32",
            f"--pixel_values_output_prefix={prefix}",
        ],
        check=True,
        capture_output=True,
    )
    ours = np.load(f"{prefix}0.npy")[0].transpose(1, 2, 0)
    filters = {
        "bicubic": Image.Resampling.BICUBIC,
        "bilinear": Image.Resampling.BILINEAR,
    }
    with Image.open(images[name]) as image:
        reference = np.asarray(
            image.convert("RGB").resize(size, filters[resample]), np.float32
        )
    np.testing.assert_array_equal(ours, reference)
