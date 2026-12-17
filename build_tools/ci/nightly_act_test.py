# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Host tests of nightly_act.py, in dry-run mode on a throwaway repository
with a local "origin": .venv/bin/pytest build_tools/ci/"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from nightly_act import RESTORE_TRAILER, Actions, act

RUN_URL = "https://github.com/org/repo/actions/runs/1"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, list[str]]:
    """main with five squash-merged PRs #1..#5, pushed to a bare origin. PR #4
    edits the file PR #3 added, so it does not apply without #3."""
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    work = tmp_path / "work"
    _git(tmp_path, "init", "-b", "main", str(work))
    _git(work, "config", "user.name", "Test")
    _git(work, "config", "user.email", "test@invalid")
    _git(work, "remote", "add", "origin", str(origin))
    (work / "base.txt").write_text("base\n")
    _git(work, "add", ".")
    _git(work, "commit", "-m", "base")
    shas = [_git(work, "rev-parse", "HEAD")]
    for pr in range(1, 6):
        if pr == 4:
            (work / "pr3.txt").write_text("changed by 4\n")
        else:
            (work / f"pr{pr}.txt").write_text(f"{pr}\n")
        _git(work, "add", ".")
        _git(work, "commit", "-m", f"Change {pr} (#{pr})")
        shas.append(_git(work, "rev-parse", "HEAD"))
    _git(work, "push", "origin", "main")
    return work, shas


def _info(shas: list[str], i: int) -> dict:
    return {
        "sha": shas[i],
        "subject": f"Change {i} (#{i})",
        "pr": i,
        "author": f"dev{i}",
        "restore": False,
    }


def _result(shas: list[str], candidates: list[str], flaky: list[dict] = ()) -> dict:
    return {
        "run_url": RUN_URL,
        "good": shas[0],
        "bad": shas[5],
        "commits": [_info(shas, i) for i in range(1, 6)],
        "first_bad": candidates[0] if candidates else None,
        "candidates": candidates,
        "broken": [_item("t[a]")] if candidates else [],
        "flaky": list(flaky),
        "unbisectable": [],
    }


def _item(test: str) -> dict:
    return {"kind": "test", "id": test}


def _comments(out: str) -> dict[str, str]:
    """The PR comments printed by a dry run, by PR number."""
    comments = {}
    for line in out.split("[dry-run] ")[1:]:
        if line.startswith("gh pr comment "):
            number = line.split()[3]
            comments[number] = line
    return comments


def test_restores_main_before_the_culprit(repo, capsys) -> None:
    work, shas = repo
    result = _result(shas, [shas[3]])
    assert act(result, Actions(dry_run=True, repo=work)) == 0
    out = capsys.readouterr().out

    # The restore commit: the tree of #2, on top of main, with the trailer.
    push = next(
        line
        for line in out.splitlines()
        if line.startswith("[dry-run] git push origin ") and "refs/heads/main" in line
    )
    restore = push.split()[-1].split(":")[0]
    assert _git(work, "rev-parse", f"{restore}^{{tree}}") == _git(
        work, "rev-parse", f"{shas[2]}^{{tree}}"
    )
    assert _git(work, "rev-parse", f"{restore}^") == shas[5]
    message = _git(work, "log", "-1", "--format=%B", restore)
    assert message.startswith("Revert #3, #4 and #5: nightly failure")
    assert f"{RESTORE_TRAILER}: {shas[2]}" in message

    comments = _comments(out)
    assert set(comments) == {"3", "4", "5"}
    assert "found that this PR broke" in comments["3"] and "t[a]" in comments["3"]
    assert "because it was merged after #3" in comments["5"]
    # #4 depends on #3: no reland for it.
    assert "There is no reland PR" in comments["4"]
    assert "Reland: <reland of #5>." in comments["5"]
    # The culprit's reland is a draft, the others are not.
    creates = [cmd for cmd in out.split("[dry-run] ") if cmd.startswith("gh pr create")]
    assert len(creates) == 2
    assert "reland/pr-3" in creates[0] and "--draft" in creates[0]
    assert "reland/pr-5" in creates[1] and "--draft" not in creates[1]
    assert "gh pr edit '<reland of #3>' --add-assignee dev3" in out


def test_unresolved_range_reverts_from_its_first_candidate(repo, capsys) -> None:
    work, shas = repo
    result = _result(shas, [shas[2], shas[3]])
    result["stopped"] = "the build of 1234567890 failed or timed out"
    assert act(result, Actions(dry_run=True, repo=work)) == 0
    comments = _comments(capsys.readouterr().out)
    assert set(comments) == {"2", "3", "4", "5"}
    assert "one of #2, #3 broke" in comments["2"]
    assert "one of #2, #3 broke" in comments["3"]
    assert "stopped before narrowing it down further: the build of" in comments["2"]
    assert "merged after #2" in comments["4"]


def test_nothing_to_revert(repo, capsys) -> None:
    work, shas = repo
    result = _result(shas, [])
    assert act(result, Actions(dry_run=True, repo=work)) == 0
    assert "[dry-run]" not in capsys.readouterr().out


def test_flaky_failures_are_reported_in_an_issue(repo, capsys, monkeypatch) -> None:
    work, shas = repo
    result = _result(shas, [], flaky=[_item("t[a]")])
    # No open nightly-failure issue yet.
    monkeypatch.setattr(Actions, "read", lambda self, *cmd, **kw: "")
    assert act(result, Actions(dry_run=True, repo=work)) == 0
    out = capsys.readouterr().out
    assert "gh issue create --title 'Nightly CI failures'" in out
    assert "passed when rerun (flaky)" in out
    assert "git push" not in out
