# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Numeric comparison of a device output against a reference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from integration_tests.modeltree.spec import GenerationTurnSpec, Tolerances
from integration_tests.stages.artifacts import GenerationReference, GenerationTurn


class AccuracyError(AssertionError):
    pass


@dataclass(frozen=True)
class Comparison:
    name: str
    relative_l2_percent: float
    max_abs_diff: float
    elementwise_close: bool
    report: str


def _top_offenders(reference: np.ndarray, actual: np.ndarray, count: int) -> str:
    diff = np.abs(actual - reference)
    if diff.size == 0:
        return ""
    flat = np.argsort(diff, axis=None)[::-1][:count]
    lines = []
    for flat_index in flat:
        index = np.unravel_index(flat_index, diff.shape)
        lines.append(
            f"    {tuple(int(i) for i in index)}: "
            f"reference={reference[index]:.6g} actual={actual[index]:.6g} "
            f"absdiff={diff[index]:.6g}"
        )
    return "\n".join(lines)


def compare_arrays(
    name: str,
    reference: np.ndarray,
    actual: np.ndarray,
    atol: float,
    rtol: float,
    top_k: int = 5,
) -> Comparison:
    if reference.shape != actual.shape:
        raise AccuracyError(
            f"{name}: shape mismatch, reference {reference.shape} vs actual "
            f"{actual.shape}"
        )
    # Compared in float64 so that the metrics themselves cannot overflow or
    # lose precision for f16 outputs.
    ref = reference.astype(np.float64)
    act = actual.astype(np.float64)
    ref_norm = float(np.linalg.norm(ref))
    error_norm = float(np.linalg.norm(act - ref))
    relative = (error_norm / ref_norm * 100.0) if ref_norm > 0 else 100.0
    max_abs = float(np.abs(act - ref).max())
    close = bool(np.allclose(act, ref, atol=atol, rtol=rtol, equal_nan=False))
    report = (
        f"{name}: relative L2 error {relative:.4f}%, max abs diff {max_abs:.6g}, "
        f"allclose(atol={atol:g}, rtol={rtol:g}) = {close}"
    )
    if not close:
        offenders = _top_offenders(ref, act, top_k)
        if offenders:
            report += f"\n  worst {top_k} elements:\n{offenders}"
    return Comparison(
        name=name,
        relative_l2_percent=relative,
        max_abs_diff=max_abs,
        elementwise_close=close,
        report=report,
    )


def _failure(
    comparison: Comparison,
    atol: float,
    rtol: float,
    max_relative_l2_percent: float | None,
) -> str | None:
    """Why `comparison` fails, or None if it passes."""
    if not comparison.elementwise_close:
        return comparison.report
    if (
        max_relative_l2_percent is not None
        and comparison.relative_l2_percent > max_relative_l2_percent
    ):
        # Only reported separately when the element-wise check passed;
        # otherwise it would be the same failure counted twice.
        return (
            f"{comparison.name}: relative L2 error "
            f"{comparison.relative_l2_percent:.4f}% exceeds the "
            f"{max_relative_l2_percent:g}% threshold, although every element "
            f"is within atol={atol:g}/rtol={rtol:g}"
        )
    return None


def check_output_files(
    reference_files: list[Path],
    actual_files: list[Path],
    atol: float,
    rtol: float,
    max_relative_l2_percent: float | None = None,
) -> None:
    """Compare every reference/actual pair, reporting all failures at once."""
    if len(reference_files) != len(actual_files):
        raise AccuracyError(
            f"expected {len(reference_files)} outputs, got {len(actual_files)}"
        )
    failures = []
    for reference_file, actual_file in zip(reference_files, actual_files):
        if not actual_file.exists():
            failures.append(f"{actual_file.name}: missing - the run produced no output")
            continue
        reference = np.load(reference_file)
        # Integer outputs (e.g. token ids) are labels, not measurements: a
        # tolerance would accept a wrong one, so they must match exactly.
        exact = np.issubdtype(reference.dtype, np.integer) or reference.dtype == bool
        comparison = compare_arrays(
            actual_file.name,
            reference,
            np.load(actual_file),
            atol=0.0 if exact else atol,
            rtol=0.0 if exact else rtol,
        )
        print(comparison.report)
        failure = _failure(comparison, atol, rtol, max_relative_l2_percent)
        if failure is not None:
            failures.append(failure)
    if failures:
        raise AccuracyError(
            f"{len(failures)} of {len(reference_files)} outputs failed the "
            "accuracy check:\n" + "\n".join(failures)
        )


def check_predicted_label(
    output_file: Path,
    labels: dict[int, str] | None,
    expected_label: str,
) -> None:
    """Assert the device's argmax class is `expected_label`."""
    if labels is None:
        raise AccuracyError(
            "a semantic_check needs the model's config.id2label, and this "
            "import recorded none"
        )
    logits = np.load(output_file).astype(np.float64).reshape(-1)
    order = np.argsort(logits)[::-1]
    top, runner_up = int(order[0]), int(order[1]) if logits.size > 1 else None
    predicted = labels.get(top, f"<no label for class {top}>")
    margin = float(logits[top] - logits[runner_up]) if runner_up is not None else None
    print(
        f"{output_file.name}: predicted {predicted!r} (class {top})"
        + (
            f", runner-up {labels.get(runner_up, runner_up)!r} at a margin of "
            f"{margin:.4g}"
            if runner_up is not None
            else ""
        )
    )
    if predicted != expected_label:
        raise AccuracyError(
            f"{output_file.name}: expected the device to predict "
            f"{expected_label!r}, got {predicted!r} (class {top})"
        )


def check_generation(
    reference: GenerationReference,
    prompt_ids: Sequence[tuple[int, ...]],
    tokens: Sequence[tuple[int, ...]],
    prefill_logits_files: Sequence[Path | None],
    tolerances: Tolerances,
    turn_specs: Sequence[GenerationTurnSpec],
) -> None:
    """Assert iree-run-llm tokenized the prompts and generated as the
    reference, for each prompt in turn.

    The prompts' token ids must match exactly: they check the device's
    tokenizer. Prefill's logits must match within the tolerances, as the
    outputs of a plain run do, at the positions prefill ran on; the padding's
    are never used. The generated tokens must match exactly: the import made
    sure the reference has no near-tie that rounding could tip (see each
    prompt's `min_margin` in the spec). All `max_new_tokens` tokens must be
    there, as stop tokens are ignored.
    """
    count = len(reference.turns)
    if len(prompt_ids) < count or len(tokens) < count:
        raise AccuracyError(
            f"iree-run-llm printed the prompt and generated token ids of "
            f"{min(len(prompt_ids), len(tokens))} of the {count} prompts; see "
            "its log"
        )
    if len(prefill_logits_files) < count:
        raise AccuracyError(
            f"iree-run-llm wrote prefill logits of {len(prefill_logits_files)} "
            f"of the {count} prompts; see its log"
        )
    for index, (turn, spec) in enumerate(zip(reference.turns, turn_specs, strict=True)):
        where = f"prompt {index + 1}: " if count > 1 else ""
        try:
            _check_generation_turn(
                turn,
                prompt_ids[index],
                tokens[index],
                prefill_logits_files[index],
                tolerances,
                spec.image_logit_tolerances,
            )
        except AccuracyError as err:
            raise AccuracyError(f"{where}{err}") from err
        print(f"generation: {where}all {len(tokens[index])} tokens match the reference")


def _check_generation_turn(
    reference: GenerationTurn,
    prompt_ids: tuple[int, ...],
    tokens: tuple[int, ...],
    prefill_logits_file: Path | None,
    tolerances: Tolerances,
    image_logit_tolerances: Tolerances | None = None,
) -> None:
    """`check_generation` of one prompt."""
    if prompt_ids != reference.prompt_ids:
        raise AccuracyError(
            "the prompt's token ids differ from the reference tokenizer's:\n"
            f"  device:    {list(prompt_ids)}\n"
            f"  reference: {list(reference.prompt_ids)}"
        )
    if prefill_logits_file is None:
        raise AccuracyError("iree-run-llm wrote no prefill logits; see its log")
    expected_logits = np.load(reference.prefill_logits_file)
    actual_logits = np.load(prefill_logits_file)
    if actual_logits.shape != expected_logits.shape:
        raise AccuracyError(
            f"prefill logits: shape mismatch, reference {expected_logits.shape} "
            f"vs actual {actual_logits.shape}"
        )
    length = reference.prefill_length
    expected_logits = expected_logits[:, :length]
    actual_logits = actual_logits[:, :length]
    if not np.isfinite(expected_logits).all() or not np.isfinite(actual_logits).all():
        raise AccuracyError("non-finite prefill logits at a real prompt position")

    def check(rows: slice | np.ndarray, label: str, bounds: Tolerances) -> None:
        comparison = compare_arrays(
            f"prefill logits of {label}",
            expected_logits[:, rows],
            actual_logits[:, rows],
            atol=bounds.atol,
            rtol=bounds.rtol,
        )
        print(comparison.report)
        failure = _failure(
            comparison, bounds.atol, bounds.rtol, bounds.relative_l2_percent
        )
        if failure is not None:
            raise AccuracyError(failure)

    if image_logit_tolerances is None:
        check(slice(None), f"the {length} prefilled positions", tolerances)
    else:
        if reference.image_token_id is None:
            raise AccuracyError("image logit check requires an image token id")
        # A continuation also prefills the preceding turn's last generated token.
        image = np.zeros(length, dtype=bool)
        image[-len(prompt_ids) :] = np.asarray(prompt_ids) == reference.image_token_id
        if not image.any() or image.all():
            raise AccuracyError("expected both image and text positions in prefill")
        check(~image, f"{(~image).sum()} text positions", tolerances)
        check(image, f"{image.sum()} image positions", image_logit_tolerances)

    if len(tokens) != len(reference.tokens):
        raise AccuracyError(
            f"generated {len(tokens)} tokens, the reference "
            f"{len(reference.tokens)}:\n"
            f"  device:    {list(tokens)}\n"
            f"  reference: {list(reference.tokens)}"
        )
    for step, (actual, expected) in enumerate(zip(tokens, reference.generated)):
        if actual != expected.selected_id:
            raise AccuracyError(
                f"generated tokens differ from the reference: token {step} is "
                f"{actual}, the reference's {expected.selected_id}, whose logit "
                f"leads the runner-up's ({expected.runner_up_id}) by "
                f"{expected.margin:.3f}\n"
                f"  device:    {list(tokens)}\n"
                f"  reference: {list(reference.tokens)}"
            )
