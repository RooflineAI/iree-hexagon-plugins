# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Importing a model from the tree to MLIR, plus its reference outputs.

  * torch program -> torch-dialect MLIR: `torch.export.export`, a
    `run_decompositions` with the table built below, then
    `iree.turbine.aot.export`.
  * torch-dialect MLIR -> IREE input: This repo's iree-compile registers
    the `input_torch` plugin (see
    `build_tools/bazel/default_compiler_plugins.bzl`), so
    `--iree-input-type=auto` does it as part of the compile.

With `externalize`, the weights stay out of the MLIR: iree-turbine names them
as parameters of scope `encoding.IMPORT_SCOPE` and they are written to
`weights.irpa` beside it (see `stages/encoding.py` for what becomes of them).

The exported entry point is named `main`, which is iree-turbine's default.
A model that `get_model()` returns as a `KvCacheLM` (`models/kv_cache/llm.py`) is
exported as two functions instead, `prefill` and `decode`. It needs a
`generation` block in its model.yaml: instead of a reference per function, the
import records the model's tokenizer, and the prefill logits and tokens an
eager greedy loop generates from the prompts, for iree-run-llm on the device to
reproduce.

Precision. The references come from torch running the model eagerly in its own
dtype. For a float16 or bfloat16 tensor, torch's CPU kernels compute some ops
in float32 and round the result once; the device computes what the MLIR says,
in the dtype the MLIR says. Where the difference fails accuracy checks, the
decomposition table below writes the op out with its float32 part explicit, so
the MLIR asks the device for the same precision the reference had:

  * attention (`model_dtype_attention`): QK^T and the value matmul in the
    model dtype, scores, mask and softmax in float32;
  * SiLU (`f32_silu`) and GELU (`f32_gelu`): in float32, rounded once to the
    model dtype. In float16 the sigmoid inside SiLU of x < -9.7 is below the
    smallest normal float16 (6.1e-5), and the device flushes it to zero.

Everything else runs in the model dtype. The device numbers behind each
choice are in the docstrings of these functions.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from iree.turbine import aot
from iree.turbine.aot import current_aot_decompositions
from torch._decomp import get_decompositions
from torch._export.utils import (
    _collect_all_valid_cia_ops_for_aten_namespace,
    _get_decomp_for_cia,
)

from integration_tests.models.kv_cache.llm import KvCacheLM
from integration_tests.modeltree.spec import (
    GenerationTurnSpec,
    InputSpec,
    ModelSpec,
    load_model_source,
)
from integration_tests.stages.artifacts import (
    GenerationReference,
    GenerationTurn,
    ImportedModel,
    ModuleCall,
    VisionFunction,
)
from integration_tests.stages.encoding import IMPORT_SCOPE
from integration_tests.tools.vlm_chat import (
    VlmConfig,
    build_prompt_ids,
    preprocess,
    read_entry_vlm_config,
)

_aten = torch.ops.aten

MODEL_MLIR_NAME = "model.mlirbc"
WEIGHTS_ARCHIVE_NAME = "weights.irpa"

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
    "bool": torch.bool,
}

# Ops that must be decomposed before the importer sees them, because torch-mlir
# either cannot lower them or lowers them badly.
DEFAULT_DECOMPOSITIONS = [
    _aten.conv1d,
    _aten.conv1d.default,
    _aten.conv2d,
    _aten.conv2d.default,
    _aten.conv3d,
    _aten.conv3d.default,
    # hardtanh likewise gets decomposed to a clamp.
    _aten.hardtanh,
    _aten.hardtanh.default,
    # Since torch 2.6 linear is no longer decomposed automatically, and
    # torch-mlir's own decomposition turns it into a batch_matmul with batch
    # size 1 rather than a matmul.
    _aten.linear.default,
    _aten.matmul.default,
    # Not aten.split / split_with_sizes: torch-mlir lowers them to slices, also
    # with data-dependent sizes, which torch's own decomposition turns into
    # aten.as_strided that torch-mlir cannot convert.
    _aten.concat.default,
    # Attention: the math form rather than the fused CPU kernels, which have
    # no torch-mlir lowering. scaled_dot_product_attention itself decomposes
    # to model_dtype_attention (see build_decomposition_table).
    _aten.scaled_dot_product_attention.default,
    _aten._scaled_dot_product_attention_math.default,
    _aten._scaled_dot_product_flash_attention_for_cpu.default,
    _aten._safe_softmax,
    # Activations in float32 for float16 and bfloat16 models, see f32_silu,
    # f32_gelu and "Precision" at the top of this file.
    _aten.silu.default,
    _aten.gelu.default,
    # Attention masks are built from a boolean new_ones ANDed with the causal
    # mask. Left alone, new_ones imports as a torch.vtensor.literal of
    # tensor<i1> and __and__ as torch.aten.__and__.Tensor, neither of which
    # torch-to-iree can legalize.
    _aten.new_ones,
    _aten.new_ones.default,
    # The boolean AND the mask is built with. CompositeImplicitAutograd, so it
    # only decomposes through the synthesis in build_decomposition_table below -
    # torch's own tables have no entry for it.
    _aten.__and__.Tensor,
    _aten._weight_norm.default,
    _aten._weight_norm_interface,
    _aten.diff.default,
    _aten.gru,
    _aten.lstm,
    _aten.multiply.Tensor,
    _aten.norm_except_dim.default,
    _aten.upsample_bicubic2d,
    _aten.upsample_bilinear2d,
    _aten.upsample_nearest2d,
]

# Recorded in the manifest beside every import, so that "which decompositions
# produced this MLIR" is answerable after the fact.
DECOMPOSITION_NAMES = tuple(sorted(str(op) for op in DEFAULT_DECOMPOSITIONS))


def manifest(spec: ModelSpec, externalize: bool = False) -> dict[str, Any]:
    """Everything that determined this MLIR, for the record."""
    return {
        "model": spec.name,
        "weights": "external" if externalize else "embedded",
        "dtype": spec.dtype,
        "inputs": [dataclasses.asdict(entry) for entry in spec.inputs],
        "decompositions": list(DECOMPOSITION_NAMES),
        "versions": _tool_versions(),
    }


def _tool_versions() -> dict[str, str]:
    """Versions of everything between the model definition and the MLIR."""
    versions: dict[str, str] = {}
    for distribution in ("torch", "transformers", "iree-turbine"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "absent"
    return versions


_NARROW_FLOATS = (torch.float16, torch.bfloat16)


def f32_silu(x: torch.Tensor) -> torch.Tensor:
    """`silu`, x * sigmoid(x), computed in float32 for a float16 or bfloat16
    input and rounded once, as torch's CPU kernel does.

    Computed in float16 on the device, sigmoid(x) for x < -9.7 is below the
    smallest normal float16 (6.1e-5) and is flushed to zero, so SiLU returns 0
    where it should be about -1e-4 to -3e-3. An LLM's MLP has thousands of
    such gates per token, and the down projection amplifies the lost
    contributions. Measured on the device: Qwen3-4B-Thinking-2507's prefill
    logits went from 1.27% to 0.24% relative L2 off the reference,
    Qwen3-4B's from 0.23% to 0.13%, with no slower prefill or decode.
    """
    if x.dtype not in _NARROW_FLOATS:
        return x * torch.sigmoid(x)
    wide = x.float()
    return (wide * torch.sigmoid(wide)).to(x.dtype)


def f32_gelu(x: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    """`gelu`, with the erf or tanh formula, computed in float32 for a float16
    or bfloat16 input and rounded once, as torch's CPU kernel does.

    The same reason as `f32_silu`: the float16 formula loses the small
    negative tail (1 + erf or 1 + tanh of a large negative input). Measured on
    the device: gemma-3-4b-it's vision encoder (GELU-tanh) went from 1.11% to
    0.96% relative L2 off the reference. Which part of the formula loses the
    precision on the device was not isolated.
    """
    if approximate not in ("none", "tanh"):
        raise ValueError(f"unsupported: approximate={approximate!r}")
    wide = x.float() if x.dtype in _NARROW_FLOATS else x
    if approximate == "tanh":
        inner = math.sqrt(2.0 / math.pi) * (wide + 0.044715 * wide * wide * wide)
        out = 0.5 * wide * (1.0 + torch.tanh(inner))
    else:
        out = 0.5 * wide * (1.0 + torch.erf(wide * (1.0 / math.sqrt(2.0))))
    return out.to(x.dtype)


# The largest f32 scores [heads, L, S] one unmasked attention materializes.
_MAX_SCORES_BYTES = 256 * 1024 * 1024


def _query_blocks(
    query: torch.Tensor,
    key: torch.Tensor,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
) -> int:
    """How many blocks of queries an attention is split into, so that each
    block's f32 scores fit `_MAX_SCORES_BYTES`. 1 for masked or causal
    attention, and for shapes that are not static or do not divide evenly.

    gemma-3-4b-it's SigLIP encoder has scores [16, 4096, 4096], 1 GiB, which
    the device cannot always map next to the rest of the VLM (the mapping
    failed in 3 of 4 runs). The split changes the memory, not the result:
    softmax is per query row, so each block is an attention of its own over
    the same keys and values.
    """
    if attn_mask is not None or is_causal:
        return 1
    shape = (*query.shape[:-1], key.shape[-2])
    if not all(isinstance(dim, int) for dim in shape):
        return 1
    scores_bytes = math.prod(shape) * 4
    blocks = 1
    length = query.shape[-2]
    while scores_bytes // blocks > _MAX_SCORES_BYTES and length % (blocks * 2) == 0:
        blocks *= 2
    return blocks


def model_dtype_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """`scaled_dot_product_attention` with both matmuls in the input dtype.

    torch's own decomposition, `_scaled_dot_product_attention_math`, upcasts
    f16 inputs to f32 on CPU, so the whole attention, the [heads, L, S] scores
    included, runs and is stored in f32. Here, as in
    kv_cache.grouped_query_attention, the query is scaled in its own dtype
    before the QK^T matmul, so the f16 scores never exist unscaled; mask and
    softmax run in f32, and the softmax weights go back to the input dtype for
    the value matmul. It is not numerically equal to the math kernel.
    """
    if dropout_p != 0.0:
        raise ValueError(f"unsupported: dropout_p={dropout_p}")
    if enable_gqa:
        groups = query.shape[-3] // key.shape[-3]
        key = key.repeat_interleave(groups, dim=-3)
        value = value.repeat_interleave(groups, dim=-3)
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    blocks = _query_blocks(query, key, attn_mask, is_causal)
    if blocks > 1:
        # Each block of queries is a separate attention with the same keys;
        # the softmax is per query row, so the result is the same.
        out = torch.cat(
            [
                model_dtype_attention(q, key, value, scale=scale)
                for q in torch.chunk(query, blocks, dim=-2)
            ],
            dim=-2,
        )
        return _sdpa_strides(out)
    scores = torch.matmul(query * scale, key.transpose(-2, -1)).float()
    if is_causal:
        causal = torch.ones(
            query.shape[-2], key.shape[-2], dtype=torch.bool, device=query.device
        ).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask.float()
    if attn_mask is None and not is_causal:
        # No row can be fully masked, so the plain softmax is the same. The
        # safe one adds a reduction over all the scores, [heads, L, S], to
        # find such rows: for a vision encoder's long unmasked attention it
        # costs more on the device than both matmuls together.
        weights = torch.softmax(scores, -1).to(query.dtype)
    else:
        # As the math kernel: a fully masked row gives zeros, not NaN.
        weights = _aten._safe_softmax(scores, -1).to(query.dtype)
    return _sdpa_strides(torch.matmul(weights, value))


def _sdpa_strides(out: torch.Tensor) -> torch.Tensor:
    """`out` with the strides the op had before decomposition, as torch's own
    scaled_dot_product_flash_attention_for_cpu decomposition keeps them: model
    code views the output after a transpose (e.g. SigLIP's reshape to
    [B, L, H * E]), which is only valid for these strides."""
    if out.dim() != 4:
        return out
    return out.permute(2, 0, 1, 3).contiguous().permute(1, 2, 0, 3)


def build_decomposition_table(ops: list[Any]) -> dict[Any, Any]:
    """A decomposition table that actually covers `ops`.

    Three sources, because none alone is enough:

      * iree-turbine's own default table, which is what `aot.export` would have
        applied on its own.
      * `get_decompositions(ops)` for ops with a registered decomposition
        (`aten.new_ones`, `aten._safe_softmax`);
      * `_get_decomp_for_cia(op)` for CompositeImplicitAutograd ops, which have
        no registry entry but do have an implementation the exporter can be told
        to inline (`aten.conv2d.default`, `aten.__and__.Tensor`).

    `aten.scaled_dot_product_attention` is the exception: it decomposes to
    `model_dtype_attention`, not torch's f32 math kernel. `aten.silu` and
    `aten.gelu` too: they decompose to `f32_silu` and `f32_gelu`. See
    "Precision" at the top of this file.
    """
    table = dict(current_aot_decompositions())
    table.update(get_decompositions(ops))
    cia_ops = _collect_all_valid_cia_ops_for_aten_namespace()
    for op in ops:
        if op in cia_ops:
            table[op] = _get_decomp_for_cia(op)
    if _aten.scaled_dot_product_attention.default in ops:
        table[_aten.scaled_dot_product_attention.default] = model_dtype_attention
    if _aten.silu.default in ops:
        table[_aten.silu.default] = f32_silu
    if _aten.gelu.default in ops:
        table[_aten.gelu.default] = f32_gelu
    return table


# Attention ops the exporter can emit instead of scaled_dot_product_attention.
# Their decompositions are torch's f32 math kernel, so they would silently
# bypass model_dtype_attention.
_F32_ATTENTION_OPS = (
    _aten._scaled_dot_product_attention_math.default,
    _aten._scaled_dot_product_flash_attention_for_cpu.default,
)


def check_attention_ops(program: torch.export.ExportedProgram) -> None:
    """Fails if `program`, before decomposition, has attention that would not
    go through `model_dtype_attention`."""
    found = sorted(
        {str(n.target) for n in program.graph.nodes if n.target in _F32_ATTENTION_OPS}
    )
    if found:
        raise RuntimeError(
            f"exported graph has {found}, which decompose to torch's f32 math "
            "attention instead of model_dtype_attention"
        )


def load_model(spec: ModelSpec) -> torch.nn.Module:
    """Call `get_model()` from the spec's `model.py`."""
    source = spec.model_source
    module = load_model_source(spec)
    if not hasattr(module, "get_model"):
        raise ImportError(f"{source} does not define get_model()")
    model = module.get_model()
    model.eval()
    return model


def _resolve_high(input_spec: InputSpec, model: torch.nn.Module) -> int:
    """The exclusive upper bound for an integral generator."""
    if input_spec.high is not None:
        return input_spec.high
    vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
    if vocab_size is None:
        raise ValueError(
            f"input dtype {input_spec.dtype} needs an upper bound: either set "
            "'high' in model.yaml or use a model whose config has vocab_size"
        )
    return int(vocab_size)


def _load_image(spec: ModelSpec, input_spec: InputSpec) -> torch.Tensor:
    """Decode a PNG (path relative to model.yaml) into the spec's NCHW shape, scaled 0..1.

    RGB, HWC->NCHW, uint8/255 - with no ImageNet mean/std normalization.
    It is what their resnet-50 test asserts a label against, so keeping
    it identical keeps the two results comparable. It also means the image
    has to already be the right size; no resizing happens here.
    """
    from PIL import Image

    assert input_spec.image is not None
    path = spec.directory / input_spec.image
    if not path.exists():
        raise FileNotFoundError(f"{spec.name}: no such image {path}")
    array = np.array(Image.open(path).convert("RGB"))
    array = np.expand_dims(array.transpose([2, 0, 1]), axis=0)
    tensor = torch.from_numpy(array.astype(np.float32) / 255.0)
    if tuple(tensor.shape) != tuple(input_spec.shape):
        raise ValueError(
            f"{spec.name}: {path.name} decodes to {tuple(tensor.shape)}, but the "
            f"spec says {tuple(input_spec.shape)}. Resize the image; this "
            "importer deliberately does not."
        )
    return tensor.to(_TORCH_DTYPES[input_spec.dtype])


def _need_iree_run_vlm(spec: ModelSpec, iree_run_vlm: Path | None) -> Path:
    if iree_run_vlm is None:
        raise ValueError(
            f"{spec.name}: an image input needs the host iree-run-vlm, which "
            "preprocesses it"
        )
    return iree_run_vlm


def label_map(model: torch.nn.Module) -> dict[int, str] | None:
    """The model's own id -> label mapping, if it has one."""
    id2label = getattr(getattr(model, "config", None), "id2label", None)
    if not id2label:
        return None
    return {int(key): str(value) for key, value in id2label.items()}


def generate_inputs(
    spec: ModelSpec, model: torch.nn.Module
) -> tuple[torch.Tensor, ...]:
    """Build the input tensors the spec describes, deterministically."""
    tensors = []
    for input_spec in spec.inputs:
        dtype = _TORCH_DTYPES[input_spec.dtype]
        INTEGRAL = ("int64", "int32", "bool")
        generator = torch.Generator().manual_seed(input_spec.seed)
        if input_spec.generator == "image":
            tensor = _load_image(spec, input_spec)
        elif input_spec.generator == "zeros":
            tensor = torch.zeros(input_spec.shape, dtype=dtype)
        elif input_spec.generator == "ones":
            tensor = torch.ones(input_spec.shape, dtype=dtype)
        elif input_spec.generator == "normal":
            if input_spec.dtype in INTEGRAL:
                raise ValueError(
                    f"{spec.name}: unexpected input generator {input_spec.generator!r} "
                    f"for dtype {input_spec.dtype!r}"
                )
            tensor = torch.randn(
                input_spec.shape, generator=generator, dtype=torch.float32
            ).to(dtype)
        elif input_spec.generator == "uniform":
            if input_spec.dtype in INTEGRAL:
                high = 2 if dtype is torch.bool else _resolve_high(input_spec, model)
                tensor = torch.randint(
                    input_spec.low, high, input_spec.shape, generator=generator
                ).to(dtype)
            else:
                raise ValueError(
                    f"{spec.name}: unexpected input generator {input_spec.generator!r} "
                    f"for dtype {input_spec.dtype!r}"
                )
        else:
            raise ValueError(
                f"{spec.name}: unknown input generator {input_spec.generator!r} "
                f"for dtype {input_spec.dtype!r}; known: "
                f"normal, uniform, ones, zeros, image"
            )

        tensors.append(tensor)

    return tuple(tensors)


def _externalize_weights(model: torch.nn.Module, output_dir: Path) -> Path:
    """Keep the model's weights out of the MLIR and write them to an archive.

    Call it right before the export: from here on iree-turbine names every
    weight (parameters and persistent buffers, as in the state dict) in the IR
    instead of embedding it. A `KvCacheLM`'s state (`state_prefixes`, e.g. the
    cache buffers) is not weights, so it stays in the IR. A tensor shared under
    several names (tied embeddings) is stored once, under its first name.
    """
    state_prefixes = model.state_prefixes if isinstance(model, KvCacheLM) else ()
    builder = aot.ParameterArchiveBuilder()
    seen: set[int] = set()
    for name, tensor in model.state_dict(keep_vars=True).items():
        if name.startswith(state_prefixes):
            continue
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        aot.ExternalTensorTrait(external_scope=IMPORT_SCOPE, external_name=name).set(
            tensor
        )
        builder.add_tensor(name, tensor)
    archive = output_dir / WEIGHTS_ARCHIVE_NAME
    builder.save(archive)
    return archive


def _as_tensor_tuple(outputs: Any) -> tuple[torch.Tensor, ...]:
    if hasattr(outputs, "items"):  # transformers ModelOutput
        outputs = tuple(value for _, value in outputs.items())
    elif not isinstance(outputs, (tuple, list)):
        outputs = (outputs,)
    for output in outputs:
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"model returned a non-tensor output: {type(output)}")
    return tuple(outputs)


def import_model(
    spec: ModelSpec,
    output_dir: Path,
    decompositions: list[Any] | None = None,
    externalize: bool = False,
    iree_run_vlm: Path | None = None,
) -> ImportedModel:
    """Export the spec's model to MLIR and record its inputs and eager outputs.

    Writes `model.mlirbc`, `input{N}.npy` and `output{N}.npy` into
    `output_dir`, and with `externalize` the weights to `weights.irpa`.
    The outputs come from running the model eagerly in torch on the same
    inputs. A VLM's images are preprocessed with the host `iree_run_vlm`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(spec)
    inputs = generate_inputs(spec, model)
    if isinstance(model, KvCacheLM):
        return _import_kv_cache(
            spec, output_dir, model, inputs, decompositions, externalize, iree_run_vlm
        )
    if spec.generation:
        raise ValueError(
            f"{spec.name}: 'generation' needs a get_model() that returns a "
            f"KvCacheLM, not a {type(model).__name__}"
        )

    # The eager reference is taken before the export, because aot.export can
    # mutate the module.
    with torch.no_grad():
        outputs = _as_tensor_tuple(model(*inputs))
    output_files = []
    for index, tensor in enumerate(outputs):
        output_file = output_dir / f"output{index}.npy"
        np.save(output_file, tensor.detach().cpu().numpy())
        output_files.append(output_file)

    input_files = []
    for index, tensor in enumerate(inputs):
        input_file = output_dir / f"input{index}.npy"
        np.save(input_file, tensor.detach().cpu().numpy())
        input_files.append(input_file)

    weights_archive = _externalize_weights(model, output_dir) if externalize else None
    ops = decompositions if decompositions is not None else DEFAULT_DECOMPOSITIONS
    # Non-strict:
    # The strict export traces with Dynamo, which errors out on Python if the graph
    # would not capture faithfully (globals, side effects, non-torch calls),
    # holds another copy of the weights while it runs (duplicating memory
    # usage). The non-strict export runs the Python as is and bakes plain Python
    # values (config numbers, shape arithmetic) into the graph unchecked. If an
    # error happens, a bug will still happen and the verification against the
    # eager reference will show a mismatch (or compilation will fail). In order
    # to limit memory usage in the CI and when executing integration tests, we
    # use a non-strict export, which should be acceptable in these previously
    # manually tested models.
    exported_program = torch.export.export(model, args=inputs, strict=False)
    check_attention_ops(exported_program)
    exported_program = exported_program.run_decompositions(
        build_decomposition_table(ops)
    )
    # aot.export takes the decomposed program from here; iree-turbine still
    # applies its own default table on top, which is where the batch-norm and
    # _to_copy decompositions a conv net needs come from.
    exported = aot.export(exported_program)

    model_mlir = output_dir / MODEL_MLIR_NAME
    exported.save_mlir(model_mlir)

    labels = label_map(model)
    if labels is not None:
        # Recorded so the semantic check can name a class without importing
        # torch or re-downloading the model config.
        (output_dir / "labels.json").write_text(json.dumps(labels, indent=2))

    (output_dir / "import.json").write_text(
        json.dumps(
            {
                **manifest(spec, externalize),
                "model_mlir_bytes": model_mlir.stat().st_size,
            },
            indent=2,
            default=str,
        )
    )

    return ImportedModel(
        model_mlir=model_mlir,
        calls=[ModuleCall("main", input_files, output_files)],
        labels_file=(output_dir / "labels.json") if labels is not None else None,
        weights_archive=weights_archive,
    )


def _import_kv_cache(
    spec: ModelSpec,
    output_dir: Path,
    model: KvCacheLM,
    inputs: tuple[torch.Tensor, ...],
    decompositions: list[Any] | None,
    externalize: bool,
    iree_run_vlm: Path | None,
) -> ImportedModel:
    """Export `prefill` and `decode`, and a VLM's `vision`, as functions of
    one module.

    `inputs`, a prompt, only give the example arguments of the export. The
    cache becomes module state, initially zero. The functions are not checked
    one by one but together, by iree-run-llm against the generation reference.
    """
    if not spec.generation:
        raise ValueError(
            f"{spec.name}: a KvCacheLM needs a 'generation' block, which is how "
            "its prefill and decode are checked"
        )
    (prompt,) = inputs
    length = prompt.shape[-1]
    block = torch.export.Dim(
        "block_dim",
        min=_MIN_PREFILL_BLOCKS,
        max=model.max_seq_len // model.block_seq_stride,
    )
    seq_len = torch.export.Dim("seq_len", min=1, max=model.max_seq_len)
    # prefill's cache_position: its own dim, as prefill runs at any position,
    # and at least as long as input_ids.
    kv_len = torch.export.Dim(
        "kv_len",
        min=_MIN_PREFILL_BLOCKS * model.block_seq_stride,
        max=model.max_seq_len,
    )
    # The example prefill continues a sequence of one token, so that the
    # example lengths of input_ids and cache_position differ: equal sizes
    # would make the export give both one symbol.
    # Whatever prefill takes after input_length, e.g. a VLM's image features.
    extra_args, extra_shapes = model.example_prefill_inputs()
    prefill_args = (
        prompt,
        torch.arange(length + 1),
        torch.tensor([length - 1]),
        *extra_args,
    )
    prefill_shapes = {
        "input_ids": {1: model.block_seq_stride * block},
        "cache_position": {0: kv_len},
        "input_length": {},
        **extra_shapes,
    }
    decode_shapes = {"input_ids": {}, "cache_position": {0: seq_len}}

    # The prompt's last token, decoded right after it.
    decode_args = (prompt[:, -1:], torch.arange(length + 1))
    # The eager reference is taken before the export, which can mutate the
    # module.
    generation = _generation_reference(spec, output_dir, model, iree_run_vlm)
    functions = {
        "prefill": (prefill_args, prefill_shapes),
        "decode": (decode_args, decode_shapes),
    }
    vision = next((t.vision for t in generation.turns if t.vision), None)
    if vision is not None:
        # The encoder takes one fixed image size: the image's own shape.
        image = torch.from_numpy(np.load(vision.input_file))
        functions[_VISION_FUNCTION] = ((image,), ({},))

    weights_archive = _externalize_weights(model, output_dir) if externalize else None
    builder = aot.FxProgramsBuilder(model)
    for name, (args, dynamic_shapes) in functions.items():
        # Non-strict: dynamo cannot trace through transformers' model code.
        builder.export_program(
            getattr(type(model), name),
            name=name,
            args=args,
            dynamic_shapes=dynamic_shapes,
            strict=False,
        )
    # export_program applies only iree-turbine's default table; apply the
    # suite's, as the single-function import does.
    ops = decompositions if decompositions is not None else DEFAULT_DECOMPOSITIONS
    table = build_decomposition_table(ops)
    for program in builder.programs.values():
        check_attention_ops(program.target)
        program.target = program.target.run_decompositions(table)
    exported = aot.export(builder, import_symbolic_shape_expressions=True)

    model_mlir = output_dir / MODEL_MLIR_NAME
    exported.save_mlir(model_mlir)
    (output_dir / "import.json").write_text(
        json.dumps(
            {
                **manifest(spec, externalize),
                "functions": list(functions),
                "model_mlir_bytes": model_mlir.stat().st_size,
            },
            indent=2,
            default=str,
        )
    )
    return ImportedModel(
        model_mlir=model_mlir,
        calls=[],
        generation=generation,
        weights_archive=weights_archive,
    )


# iree-run-llm's defaults for padding the prompt: at least two blocks, padded
# with token 0. Passed to it explicitly, so that the two cannot drift apart.
# The export's prefill accepts no fewer blocks.
_MIN_PREFILL_BLOCKS = 2
_PAD_TOKEN_ID = 0


class NearTieError(ValueError):
    """The reference generation has a near-tie: the prompt is unsuitable."""


def _generation_reference(
    spec: ModelSpec, output_dir: Path, model: KvCacheLM, iree_run_vlm: Path | None
) -> GenerationReference:
    """The files iree-run-llm needs, and the tokens it has to generate.

    The prompts are tokenized with the HuggingFace `tokenizers` library from
    the same tokenizer.json the device gets, so the device's prompt tokens
    check its own tokenizer too: the first with the tokenizer's special
    tokens, the later ones without, as iree-run-llm does. The reference is
    `KvCacheLM.generate_greedy`: the exported functions run eagerly, padded as
    on the device, all prompts in turn on one cache. Turn N's prompt goes to
    prompt_N.txt, its prefill logits to generation_prefill_logits_N.npy.

    Raises `NearTieError` if at some step the reference's most likely token
    leads the runner-up by less than the prompt's `min_margin`: a rounding
    difference on the device could tip it, and the tokens after it could not be
    compared. The reference is written to generation_reference.json first.
    """
    from tokenizers import Tokenizer

    generation = spec.generation
    module = load_model_source(spec)
    if not hasattr(module, "get_tokenizer_json"):
        raise ImportError(
            f"{spec.model_source} does not define get_tokenizer_json(), which "
            "'generation' needs"
        )
    tokenizer_json = output_dir / "tokenizer.json"
    tokenizer_json.write_bytes(Path(module.get_tokenizer_json()).read_bytes())
    tokenizer = Tokenizer.from_file(str(tokenizer_json))

    prompts = []
    # Per turn: the prompt as the runner gets it, and a VLM's vision
    # function for a prompt with an image.
    texts: list[str] = []
    visions: list[VisionFunction | None] = []
    # What prefill takes after input_length; the spec allows an image only in
    # a generation of one prompt.
    prefill_inputs: tuple[torch.Tensor, ...] = ()
    # A generation with an image runs on iree-run-vlm, which puts every
    # prompt into the model's chat template (see tools/vlm_chat.py).
    vlm_config = None
    if any(turn_spec.image is not None for turn_spec in generation):
        vlm_config = read_entry_vlm_config(spec)
    for turn, turn_spec in enumerate(generation, start=1):
        text = turn_spec.prompt
        vision = None
        image_token_count = None
        if turn_spec.image is not None:
            assert vlm_config is not None
            prefill_inputs, vision = _image_inputs(
                spec,
                turn_spec,
                output_dir,
                model,
                vlm_config,
                _need_iree_run_vlm(spec, iree_run_vlm),
            )
            image_token_count = prefill_inputs[0].shape[-2]
        if vlm_config is not None:
            prompt_ids = _vlm_prompt_ids(
                tokenizer, vlm_config, text, turn == 1, image_token_count
            )
        else:
            prompt_ids = tokenizer.encode(text, add_special_tokens=turn == 1).ids
        if not prompt_ids:
            raise ValueError(
                f"{spec.name}: prompt {turn} {turn_spec.prompt!r} has no tokens"
            )
        image_token_id = getattr(model, "image_token_id", None)
        if vision is not None and image_token_id is not None:
            # The graph does not check this: a mismatch repeats or skips image
            # embeddings silently.
            image_tokens = prompt_ids.count(image_token_id)
            if image_tokens != image_token_count:
                raise ValueError(
                    f"{spec.name}: prompt {turn} has {image_tokens} image tokens, "
                    f"but the image has {image_token_count} embeddings"
                )
        prompts.append((prompt_ids, turn_spec.max_new_tokens))
        texts.append(text)
        visions.append(vision)
    try:
        results = model.generate_greedy(
            prompts,
            min_prefill_blocks=_MIN_PREFILL_BLOCKS,
            pad_token_id=_PAD_TOKEN_ID,
            prefill_inputs=prefill_inputs,
        )
    except ValueError as err:
        raise ValueError(
            f"{spec.name}: the prompts do not fit in max_seq_len; shorten them "
            f"or their max_new_tokens: {err}"
        ) from err

    turns = []
    for turn, (
        turn_spec,
        (prompt_ids, max_new_tokens),
        (generated, logits),
    ) in enumerate(zip(generation, prompts, results, strict=True), start=1):
        prompt_file = output_dir / f"prompt_{turn}.txt"
        prompt_file.write_text(texts[turn - 1])
        prefill_logits_file = output_dir / f"generation_prefill_logits_{turn}.npy"
        np.save(prefill_logits_file, logits.detach().cpu().numpy())
        turns.append(
            GenerationTurn(
                prompt_file=prompt_file,
                max_new_tokens=max_new_tokens,
                prompt_ids=tuple(prompt_ids),
                prefill_length=len(prompt_ids) + (turn > 1),
                generated=tuple(generated),
                prefill_logits_file=prefill_logits_file,
                vision=visions[turn - 1],
                image_token_id=(
                    getattr(model, "image_token_id", None)
                    if visions[turn - 1] is not None
                    else None
                ),
            )
        )
    reference = GenerationReference(
        tokenizer_json=tokenizer_json,
        max_seq_len=model.max_seq_len,
        block_seq_stride=model.block_seq_stride,
        min_prefill_blocks=_MIN_PREFILL_BLOCKS,
        pad_token_id=_PAD_TOKEN_ID,
        turns=tuple(turns),
    )
    (output_dir / "generation_reference.json").write_text(
        json.dumps(dataclasses.asdict(reference), default=str, indent=2)
    )
    for turn, (turn_spec, reference_turn) in enumerate(
        zip(generation, reference.turns, strict=True), start=1
    ):
        min_margin = turn_spec.min_margin
        for step, info in enumerate(reference_turn.generated):
            if info.margin >= min_margin:
                continue
            shorten = (
                f" or set its max_new_tokens to at most {step}" if step > 0 else ""
            )
            raise NearTieError(
                f"{spec.name}: near-tie in the reference generation, please "
                f"change prompt {turn}{shorten}. At step {step}, token "
                f"{info.selected_id} ({tokenizer.decode([info.selected_id])!r}) "
                f"leads token {info.runner_up_id} "
                f"({tokenizer.decode([info.runner_up_id])!r}) by "
                f"{info.margin:.3f}, less than "
                f"min_margin={min_margin:g}. The margins are in "
                f"{output_dir / 'generation_reference.json'}."
            )
    return reference


# The exported vision encoder function of a VLM.
_VISION_FUNCTION = "vision"


def _vlm_prompt_ids(
    tokenizer,
    config: VlmConfig,
    prompt: str,
    first: bool,
    image_token_count: int | None,
) -> list[int]:
    """The tokens iree-run-vlm prefills for `prompt` with `config`'s flags:
    in the chat template, with an image of `image_token_count` embeddings if
    not None."""
    image_token_id = tokenizer.token_to_id(config.image_token)
    if image_token_id is None:
        raise ValueError(f"--image_token={config.image_token} is not in the tokenizer")
    return build_prompt_ids(
        lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
        config.image_token,
        config.chat_template,
        config.image_prompt,
        image_token_id,
        prompt,
        first,
        image_token_count,
    )


def _image_inputs(
    spec: ModelSpec,
    turn_spec: GenerationTurnSpec,
    output_dir: Path,
    model: KvCacheLM,
    vlm_config: VlmConfig,
    iree_run_vlm: Path,
) -> tuple[tuple[torch.Tensor, ...], VisionFunction]:
    """A VLM prompt's image: the image features prefill takes, for the
    reference, and the module's vision function that computes them on the
    device, with the features as its reference outputs.

    The pixel values are what the host `iree_run_vlm` preprocesses the image
    to with the entry's flags, the same preprocessing the device runs (see
    tools/vlm_chat.py). The features come from the model's
    `vision` function run eagerly, so they are what the exported one computes
    on the same pixels.
    """
    assert turn_spec.image is not None
    if not hasattr(model, _VISION_FUNCTION):
        raise TypeError(
            f"{spec.name}: a prompt's 'image' needs a model with "
            f"{_VISION_FUNCTION}() (a KvCacheVLM, models/kv_cache/vlm.py), which "
            f"{type(model).__name__} has not"
        )
    image_path = spec.directory / turn_spec.image
    if not image_path.exists():
        raise FileNotFoundError(f"{spec.name}: no such image {image_path}")
    # pre-process with iree-run-vlm
    pixels = preprocess(iree_run_vlm, spec, image_path, output_dir)
    image_file = output_dir / "image.npy"
    np.save(image_file, pixels)
    features = getattr(model, _VISION_FUNCTION)(torch.from_numpy(pixels))
    reference_files = []
    for index, tensor in enumerate(features):
        file = output_dir / f"vision_reference{index}.npy"
        np.save(file, tensor.detach().cpu().numpy())
        reference_files.append(file)
    vision = VisionFunction(
        input_file=image_file,
        function=_VISION_FUNCTION,
        image_file=image_path.resolve(),
        config_dir=vlm_config.directory,
        reference_files=tuple(reference_files),
    )
    return features, vision
