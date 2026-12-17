#!/usr/bin/env python3
# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Act on the result of nightly_bisect.py: keep main working.

When the bisect found the first bad commit X, main is restored to the tree of
X's parent, the last commit known to pass. This reverts X and everything merged
after it, since a later change may depend on X. Then, for each reverted PR:

- a comment on it, saying what broke and who broke it,
- a reland PR with its change on top of the restored main, assigned to its
  author: a draft for a PR that broke something, ready for review otherwise.

Flaky failures and failures that could not be bisected are reported in an open
GitHub issue labelled nightly-failure; they revert nothing.

With --dry-run, every change to GitHub (push, PR, comment, issue) is printed
instead of made. Local git objects and throwaway worktrees are still created,
so conflicts in the relands show up.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nightly_bisect import REPO_ROOT, RESTORE_TRAILER, commit_info  # noqa: E402

ISSUE_LABEL = "nightly-failure"


@dataclasses.dataclass
class Actions:
    """Runs commands; the ones that change GitHub only print with dry_run."""

    dry_run: bool
    remote: str = "origin"
    repo: Path = REPO_ROOT

    def read(self, *cmd: str, cwd: Path | None = None, check: bool = True) -> str:
        return subprocess.run(
            cmd, cwd=cwd or self.repo, check=check, capture_output=True, text=True
        ).stdout.strip()

    def succeeds(self, *cmd: str, cwd: Path | None = None) -> bool:
        return (
            subprocess.run(cmd, cwd=cwd or self.repo, capture_output=True).returncode
            == 0
        )

    def write(
        self,
        *cmd: str,
        cwd: Path | None = None,
        dry_output: str = "",
        check: bool = True,
    ) -> str:
        if self.dry_run:
            print(f"[dry-run] {shlex.join(cmd)}")
            return dry_output
        return self.read(*cmd, cwd=cwd, check=check)


def _short(sha: str) -> str:
    return sha[:10]


def _pr_ref(info: dict) -> str:
    return f"#{info['pr']}" if info.get("pr") else _short(info["sha"])


def _describe(item: dict) -> str:
    if item["kind"] == "perf":
        return f"- `{item['id']}`: slower than the performance check's fail threshold"
    return f"- `{item['id']}`"


@dataclasses.dataclass
class Plan:
    """What to do, worked out from the bisect result and the current main."""

    good: str  # the parent of the first bad commit, whose tree is restored
    main: str  # the main this restores on top of
    reverted: list[dict]  # commit infos, oldest first


def make_plan(result: dict, main: str, actions: Actions) -> Plan:
    first_bad = result["first_bad"]
    good = actions.read("git", "rev-parse", f"{first_bad}^1")
    infos = {c["sha"]: c for c in result["commits"]}
    reverted = []
    for sha in actions.read(
        "git", "rev-list", "--first-parent", "--reverse", f"{good}..{main}"
    ).split():
        # Commits merged after the nightly started are not in the result.
        reverted.append(infos.get(sha) or commit_info(sha))
    return Plan(good, main, reverted)


def restore_message(plan: Plan, result: dict) -> str:
    refs = [_pr_ref(c) for c in plan.reverted if not c.get("restore")]
    if len(refs) > 1:
        listed = ", ".join(refs[:-1]) + f" and {refs[-1]}"
    else:
        listed = refs[0] if refs else "main"
    lines = [
        f"Revert {listed}: nightly failure",
        "",
        f"The nightly run {result['run_url']} found main broken from "
        f"{_short(result['first_bad'])} on. This restores the tree of "
        f"{_short(plan.good)}, the last commit known to pass, which reverts:",
        "",
    ]
    lines += [f"- {_short(c['sha'])} {c['subject']}" for c in plan.reverted]
    lines += [
        "",
        "Each reverted PR has a comment saying why, and a reland PR.",
        "",
        f"{RESTORE_TRAILER}: {plan.good}",
    ]
    return "\n".join(lines) + "\n"


def culprit_comment(
    info: dict, items: list[dict], restore: str, reland: str | None, result: dict
) -> str:
    lines = [
        f"The nightly run {result['run_url']} found that this PR broke:",
        "",
        *[_describe(item) for item in items],
        "",
        f"To keep main working, {restore} restored main to the commit before "
        "this PR, which also reverts every PR merged after it.",
    ]
    lines += ["", _reland_line(reland, draft=True), "", _logs_line(result)]
    return "\n".join(lines) + "\n"


def range_comment(
    candidates: list[dict],
    items: list[dict],
    restore: str,
    reland: str | None,
    result: dict,
) -> str:
    refs = ", ".join(_pr_ref(c) for c in candidates)
    lines = [
        f"The nightly run {result['run_url']} found that one of {refs} broke:",
        "",
        *[_describe(item) for item in items],
        "",
        f"The bisect stopped before narrowing it down further: "
        f"{result.get('stopped') or 'see its log'}. To keep main working, {restore} restored main "
        "to the commit before the first of them, which also reverts every PR "
        "merged after it.",
        "",
        _reland_line(reland, draft=True),
        "",
        _logs_line(result),
    ]
    return "\n".join(lines) + "\n"


def innocent_comment(
    first_bad: dict, restore: str, reland: str | None, result: dict
) -> str:
    lines = [
        f"{restore} reverted this PR because it was merged after "
        f"{_pr_ref(first_bad)}, which broke main (see the nightly run "
        f"{result['run_url']}). Nothing in this PR is known to be broken.",
        "",
        _reland_line(reland, draft=False, after=_pr_ref(first_bad)),
    ]
    return "\n".join(lines) + "\n"


def _reland_line(reland: str | None, draft: bool, after: str = "the broken PR") -> str:
    if reland is None:
        return (
            "There is no reland PR: this change does not apply on its own "
            f"without the reverted PRs before it. Reland it after {after}."
        )
    if draft:
        return (
            f"Reland: {reland} (a draft; fix the failures above, then mark it ready)."
        )
    return f"Reland: {reland}."


def _logs_line(result: dict) -> str:
    return (
        "The pytest output of each bisect step is in the `bisect-logs` "
        f"artifact of {result['run_url']}."
    )


def open_reland(
    info: dict, base: str, draft: bool, reason: str, actions: Actions
) -> str | None:
    """A PR with the change of `info`'s commit on top of `base`; None if it
    does not apply there."""
    if not info.get("pr"):
        return None
    branch = f"reland/pr-{info['pr']}"
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "reland"
        actions.read("git", "worktree", "add", "--detach", str(tree), base)
        try:
            if not actions.succeeds("git", "cherry-pick", "-x", info["sha"], cwd=tree):
                actions.read("git", "cherry-pick", "--abort", cwd=tree, check=False)
                return None
            head = actions.read("git", "rev-parse", "HEAD", cwd=tree)
        finally:
            actions.read("git", "worktree", "remove", "--force", str(tree), check=False)
    actions.write(
        "git", "push", "--force", actions.remote, f"{head}:refs/heads/{branch}"
    )
    title = f"Reland: {info['subject']}"
    body = f"Relands #{info['pr']}. {reason}\n"
    cmd = [
        "gh",
        "pr",
        "create",
        "--base",
        "main",
        "--head",
        branch,
        "--title",
        title,
        "--body",
        body,
    ]
    if draft:
        cmd.append("--draft")
    # Fails when a reland PR for the branch is open already, from an earlier
    # nightly; the push above updated it.
    url = actions.write(*cmd, dry_output=f"<reland of #{info['pr']}>", check=False)
    if not url:
        url = actions.read("gh", "pr", "view", branch, "--json", "url", "--jq", ".url")
    if info.get("author"):
        # Fails for an author who is not a collaborator; the PR stays.
        actions.write(
            "gh", "pr", "edit", url, "--add-assignee", info["author"], check=False
        )
    return url


def report_issue(result: dict, actions: Actions) -> None:
    """Flaky and unbisectable failures, as a comment on the open
    nightly-failure issue (or a new one)."""
    flaky = result["flaky"]
    if not flaky and not result["unbisectable"]:
        return
    lines = [f"Nightly run {result['run_url']} on {_short(result['bad'])}:", ""]
    if flaky:
        lines += ["Failed in the nightly, passed when rerun (flaky):", ""]
        lines += [_describe(item) for item in flaky] + [""]
    if result["unbisectable"]:
        lines += ["Failed, but could not be bisected:", ""]
        lines += [f"- {entry}" for entry in result["unbisectable"]] + [""]
    body = "\n".join(lines)
    number = actions.read(
        "gh",
        "issue",
        "list",
        "--label",
        ISSUE_LABEL,
        "--state",
        "open",
        "--json",
        "number",
        "--jq",
        ".[0].number",
        check=False,
    )
    if number:
        actions.write("gh", "issue", "comment", number, "--body", body)
    else:
        actions.write(
            "gh",
            "label",
            "create",
            ISSUE_LABEL,
            "--force",
            "--description",
            "Failures of the nightly CI run",
        )
        actions.write(
            "gh",
            "issue",
            "create",
            "--title",
            "Nightly CI failures",
            "--label",
            ISSUE_LABEL,
            "--body",
            body,
        )


def act(result: dict, actions: Actions, branch: str = "main") -> int:
    report_issue(result, actions)
    if not result["first_bad"]:
        print("No commit to revert.")
        return 0
    actions.read("git", "fetch", actions.remote, branch)
    main = actions.read("git", "rev-parse", "FETCH_HEAD")
    if not actions.succeeds(
        "git", "merge-base", "--is-ancestor", result["first_bad"], main
    ):
        print(f"::error::{result['first_bad']} is not on {branch} any more")
        return 1
    plan = make_plan(result, main, actions)
    tree = actions.read("git", "rev-parse", f"{plan.good}^{{tree}}")
    if actions.read("git", "rev-parse", f"{main}^{{tree}}") == tree:
        print(f"{branch} already has the tree of {plan.good}.")
        return 0
    restore_sha = actions.read(
        "git", "commit-tree", tree, "-p", main, "-m", restore_message(plan, result)
    )
    # Fails if main moved since the fetch; the next nightly then tries again.
    actions.write("git", "push", actions.remote, f"{restore_sha}:refs/heads/{branch}")
    restore = _short(restore_sha)

    infos = {c["sha"]: c for c in plan.reverted}
    first_bad = infos[result["first_bad"]]
    candidates = [infos[sha] for sha in result["candidates"]]
    for info in plan.reverted:
        if info.get("restore") or not info.get("pr"):
            continue
        broke = info in candidates
        reason = (
            f"{restore} reverted it because the nightly run {result['run_url']} "
            + (
                "found it (or a PR near it) broke main."
                if broke
                else f"found main broken by {_pr_ref(first_bad)}, merged before it."
            )
        )
        reland = open_reland(
            info, restore_sha, draft=broke, reason=reason, actions=actions
        )
        if broke and len(candidates) == 1:
            body = culprit_comment(info, result["broken"], restore, reland, result)
        elif broke:
            body = range_comment(candidates, result["broken"], restore, reland, result)
        else:
            body = innocent_comment(first_bad, restore, reland, result)
        actions.write("gh", "pr", "comment", str(info["pr"]), "--body", body)
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--result",
        type=Path,
        required=True,
        help="bisect-result.json from nightly_bisect.py run",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the changes to GitHub instead of making them",
    )
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--branch", default="main")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = json.loads(args.result.read_text())
    return act(result, Actions(dry_run=args.dry_run, remote=args.remote), args.branch)


if __name__ == "__main__":
    sys.exit(main())
