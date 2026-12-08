# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Known failures as data, checked against the evidence."""

from __future__ import annotations

import dataclasses
import enum


class Status(enum.StrEnum):
    """Where a model's test ended up."""

    PASSED = "PASSED"
    COMPILE_FAILURE = "COMPILE_FAILURE"
    RUNTIME_FAILURE = "RUNTIME_FAILURE"
    ACCURACY_FAILURE = "ACCURACY_FAILURE"
    # The profile could not be captured or exported.
    CAPTURE_PROFILE_FAILURE = "CAPTURE_PROFILE_FAILURE"
    # A profile check failed.
    PROFILE_FAILURE = "PROFILE_FAILURE"


class Mismatch(enum.StrEnum):
    """The ways a run can disagree with what the model said would happen."""

    UNEXPECTED_PASS = "unexpected_pass"
    DIFFERENT_ERROR_TYPE = "different_error_type"
    REASON_NOT_FOUND = "reason_not_found"


@dataclasses.dataclass(frozen=True)
class ExpectedOutcome:
    """The `expected_outcome` of a `model.yaml`."""

    status: Status
    reason: str
    comment: str | None = None

    def __post_init__(self) -> None:
        if self.status is Status.PASSED:
            raise ValueError(
                "expected_outcome: PASSED is not an expected *outcome*; "
                "remove the entry"
            )
        # An entry with no reason is rejected at load time rather than at run time.
        if not self.reason.strip():
            raise ValueError(
                "expected_outcome: 'reason' is required and must be a "
                "substring of the log the failure produces"
            )
        object.__setattr__(self, "reason", self.reason.strip())


@dataclasses.dataclass(frozen=True)
class Outcome:
    """What actually happened, plus the log that proves it."""

    status: Status
    log: str

    @property
    def passed(self) -> bool:
        return self.status is Status.PASSED


@dataclasses.dataclass(frozen=True)
class MismatchReport:
    kind: Mismatch
    message: str


def check_outcome(expected: ExpectedOutcome, actual: Outcome) -> MismatchReport | None:
    """None if `actual` is the failure `expected` describes, else why not."""
    if actual.passed:
        return MismatchReport(
            Mismatch.UNEXPECTED_PASS,
            f"recorded as {expected.status} ({expected.reason!r}) but it "
            "passed. If that is a fix, delete the expected_outcome from "
            "model.yaml.",
        )
    if actual.status is not expected.status:
        return MismatchReport(
            Mismatch.DIFFERENT_ERROR_TYPE,
            f"recorded as {expected.status} but it failed as {actual.status}. "
            f"Log:\n{_tail(actual.log)}",
        )
    if expected.reason not in actual.log:
        return MismatchReport(
            Mismatch.REASON_NOT_FOUND,
            f"failed as {actual.status}, as recorded, but for a different "
            f"reason: {expected.reason!r} does not appear in the log. Either the "
            "cause changed or the recorded reason is stale. "
            f"Log:\n{_tail(actual.log)}",
        )
    return None


def _tail(log: str, limit: int = 4000) -> str:
    """The end of a log, which is where compiler diagnostics put the point."""
    return log if len(log) <= limit else "...\n" + log[-limit:]
