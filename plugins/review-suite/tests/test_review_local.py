from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import review_plan
import review_suite_local

from review_suite_local import (
    build_local_review_request,
    build_base_instructions,
    build_deep_instructions,
    load_custom_instructions,
)


@pytest.fixture(autouse=True)
def default_effective_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        review_suite_local,
        "effective_base_ref",
        lambda review_cwd, base: {"base": base, "requested_base": base},
    )
    monkeypatch.setattr(
        review_suite_local,
        "merge_base",
        lambda review_cwd, base, right_ref="HEAD": "merge-base-sha",
    )
    monkeypatch.setattr(
        review_suite_local, "current_head", lambda review_cwd: "head-sha"
    )
    monkeypatch.setattr(
        review_suite_local, "ensure_clean_git_worktree", lambda *args, **kwargs: None
    )


def test_load_custom_instructions_rejects_conflicting_sources() -> None:
    with pytest.raises(ValueError):
        load_custom_instructions(
            instructions="focus on correctness", instructions_file="instructions.txt"
        )


@pytest.mark.parametrize(
    ("instructions", "file_body"),
    [
        ("   ", None),
        (None, " \n\t "),
    ],
)
def test_load_custom_instructions_rejects_empty_content(
    tmp_path: Path,
    instructions: str | None,
    file_body: str | None,
) -> None:
    instructions_file = None
    if file_body is not None:
        path = tmp_path / "instructions.txt"
        path.write_text(file_body, encoding="utf-8")
        instructions_file = str(path)

    with pytest.raises(ValueError):
        load_custom_instructions(
            instructions=instructions, instructions_file=instructions_file
        )


def test_build_local_review_request_passes_commit_and_custom_instructions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        raise AssertionError(args)

    monkeypatch.setattr(review_suite_local.subprocess, "run", fake_run)

    custom = "check the selected path"
    request = build_local_review_request(
        review_cwd=tmp_path,
        base="main",
        commit_values=["abc123"],
        instruction_builder=build_base_instructions,
        custom_instructions=custom,
    )

    assert calls == []
    assert request.review_scope["commit"] == "abc123"
    assert "base" not in request.review_scope
    assert request.review_scope["commit"] in request.prompt
    assert custom in request.prompt


@pytest.mark.parametrize("length", [12, 40])
def test_build_local_review_request_linear_commit_range_uses_native_base(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    length: int,
) -> None:
    base, head = "a" * 40, "b" * 40
    monkeypatch.setattr(
        review_suite_local,
        "validated_linear_review_range",
        lambda review_cwd, start, end, label: {
            "start": start,
            "end": end,
            "resolved_start": base,
            "resolved_end": head,
            "head": head,
        },
    )

    request = build_local_review_request(
        review_cwd=tmp_path,
        base="main",
        commit_values=[base[:length], head[:length]],
        instruction_builder=build_base_instructions,
        custom_instructions=None,
    )

    assert request.review_scope["base"] == base[:length]
    assert request.review_scope["commit"] == base[:length]
    assert request.review_scope["commit_end"] == head[:length]
    assert request.review_scope["reviewed_head"] == head
    assert f"{base[:7]}..{head[:7]}" in request.prompt
    assert base[:length] not in request.prompt and head[:length] not in request.prompt


def test_build_local_review_request_rejects_non_linear_commit_range(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def reject_range(*args, **kwargs):
        raise ValueError(
            "native commit-range review requires the range start to be an ancestor of the range end"
        )

    monkeypatch.setattr(
        review_suite_local, "validated_linear_review_range", reject_range
    )

    with pytest.raises(ValueError):
        build_local_review_request(
            review_cwd=tmp_path,
            base="main",
            commit_values=["abc123", "def456"],
            instruction_builder=build_base_instructions,
            custom_instructions=None,
        )


def test_build_local_review_request_uses_effective_upstream_base(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []

    monkeypatch.setattr(
        review_suite_local,
        "effective_base_ref",
        lambda review_cwd, base: {
            "base": "origin/main",
            "requested_base": "main",
            "base_upstream": "origin/main",
            "requested_base_head": "old-main",
            "effective_base_head": "new-main",
            "base_ref_stale": True,
        },
    )

    def fake_run(args, **kwargs):
        calls.append(list(args))
        if args[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
        raise AssertionError(args)

    monkeypatch.setattr(review_suite_local.subprocess, "run", fake_run)
    monkeypatch.setattr(
        review_suite_local,
        "merge_base",
        lambda review_cwd, base, right_ref="HEAD": "upstream-merge-base",
    )

    request = build_local_review_request(
        review_cwd=tmp_path,
        base="main",
        commit_values=None,
        instruction_builder=build_deep_instructions,
        custom_instructions=None,
    )

    assert request.review_scope["base"] == "origin/main"
    assert request.review_scope["requested_base"] == "main"
    assert request.review_scope["base_upstream"] == "origin/main"
    assert request.review_scope["base_ref_stale"] is True


def test_build_local_review_request_pr_base_with_custom_instructions_stays_native(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        if args[:2] == ["git", "diff"]:
            if "--quiet" in args:
                return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
            return subprocess.CompletedProcess(
                args, 0, stdout="diff --git a/x b/x\n", stderr=""
            )
        raise AssertionError(args)

    monkeypatch.setattr(review_suite_local.subprocess, "run", fake_run)

    custom = "check the selected path"
    request = build_local_review_request(
        review_cwd=tmp_path,
        base="main",
        commit_values=None,
        instruction_builder=build_deep_instructions,
        custom_instructions=custom,
    )

    assert calls == [["git", "diff", "--quiet", "merge-base-sha..HEAD"]]
    assert request.review_scope["base"] == "main"
    assert request.review_scope["merge_base"] == "merge-base-sha"
    assert request.review_scope["reviewed_head"] == "head-sha"
    assert custom in request.prompt


def test_build_local_review_request_blank_custom_instructions_still_requires_clean_worktree(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    clean_checks: list[Path] = []

    def fake_run(args, **kwargs):
        if args[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
        raise AssertionError(args)

    monkeypatch.setattr(review_suite_local.subprocess, "run", fake_run)
    monkeypatch.setattr(
        review_suite_local,
        "ensure_clean_git_worktree",
        lambda review_cwd: clean_checks.append(review_cwd),
    )

    build_local_review_request(
        review_cwd=tmp_path,
        base="main",
        commit_values=None,
        instruction_builder=build_deep_instructions,
        custom_instructions="",
    )

    assert clean_checks == [tmp_path]


def test_build_local_review_request_pr_base_with_empty_committed_diff_reports_dirty_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        if args[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        raise AssertionError(args)

    monkeypatch.setattr(review_suite_local.subprocess, "run", fake_run)
    monkeypatch.setattr(
        review_suite_local,
        "merge_base",
        lambda review_cwd, base, right_ref="HEAD": "head-sha",
    )
    monkeypatch.setattr(
        review_suite_local, "has_worktree_changes", lambda review_cwd: True
    )

    with pytest.raises(ValueError):
        build_local_review_request(
            review_cwd=tmp_path,
            base="main",
            commit_values=None,
            instruction_builder=build_deep_instructions,
            custom_instructions="Stay focused on correctness only.",
        )

    assert calls[0] == ["git", "diff", "--quiet", "head-sha..HEAD"]


def test_build_local_review_request_native_pr_base_with_empty_committed_diff_reports_dirty_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake_run(args, **kwargs):
        if args[:2] == ["git", "merge-base"]:
            return subprocess.CompletedProcess(args, 0, stdout="head-sha\n", stderr="")
        if args[:3] == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(args, 0, stdout="head-sha\n", stderr="")
        if args[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        raise AssertionError(args)

    monkeypatch.setattr(review_suite_local.subprocess, "run", fake_run)
    monkeypatch.setattr(
        review_suite_local, "has_worktree_changes", lambda review_cwd: True
    )

    with pytest.raises(ValueError):
        build_local_review_request(
            review_cwd=tmp_path,
            base="main",
            commit_values=None,
            instruction_builder=build_deep_instructions,
            custom_instructions=None,
        )


def test_build_local_review_request_pr_base_without_custom_instructions_requires_clean_worktree(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        if args[:2] == ["git", "merge-base"]:
            return subprocess.CompletedProcess(
                args, 0, stdout="merge-base-sha\n", stderr=""
            )
        if args[:3] == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(args, 0, stdout="head-sha\n", stderr="")
        if args[:2] == ["git", "diff"]:
            if "--quiet" in args:
                return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
            return subprocess.CompletedProcess(
                args, 0, stdout="diff --git a/app.py b/app.py\n", stderr=""
            )
        raise AssertionError(args)

    monkeypatch.setattr(review_suite_local.subprocess, "run", fake_run)
    monkeypatch.setattr(
        review_suite_local,
        "ensure_clean_git_worktree",
        lambda review_cwd: (_ for _ in ()).throw(
            ValueError("review-suite requires a clean worktree.")
        ),
    )

    with pytest.raises(ValueError):
        build_local_review_request(
            review_cwd=tmp_path,
            base="main",
            commit_values=None,
            instruction_builder=build_deep_instructions,
            custom_instructions=None,
        )


def test_review_plan_input_file_prefers_current_repo_when_file_is_not_in_repo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plan = tmp_path / "plan.md"
    repo = tmp_path / "repo"
    plan.write_text("Plan", encoding="utf-8")

    def fake_resolve_repo_root(value: object) -> Path:
        if value == plan.parent:
            raise ValueError("not a repo")
        if value is None:
            return repo
        raise AssertionError(value)

    monkeypatch.setattr(review_plan, "resolve_repo_root", fake_resolve_repo_root)
    args = review_plan.build_parser().parse_args(["--input-file", str(plan)])

    assert review_plan.resolve_review_root(args) == repo


def test_review_plan_cd_keeps_raw_path_for_repo_resolver(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    captured: dict[str, object] = {}

    def fake_resolve_repo_root(value: object) -> Path:
        captured["value"] = value
        return repo

    monkeypatch.setattr(review_plan, "resolve_repo_root", fake_resolve_repo_root)
    args = review_plan.build_parser().parse_args(
        ["--cd", "/mnt/c/Code/sample-repo", "--input-text", "Plan"]
    )

    assert review_plan.resolve_review_root(args) == repo
    assert captured["value"] == "/mnt/c/Code/sample-repo"


def test_review_plan_forwards_skip_git_repo_check(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan = tmp_path / "plan.md"
    plan_text = "Move the retry into the queue worker."
    plan.write_text(plan_text, encoding="utf-8")
    captured: dict[str, object] = {}

    monkeypatch.setattr(review_plan, "resolve_repo_root", lambda value: tmp_path)
    monkeypatch.setattr(
        review_plan,
        "lens_model_config",
        lambda name: SimpleNamespace(
            model="gpt-5.5", reasoning_effort="medium", service_tier=None
        ),
    )

    def fake_run_codex(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "returncode": 0,
            "session_id": None,
            "elapsed_seconds": 0.0,
            "final_message": "No findings.",
        }

    monkeypatch.setattr(review_plan, "run_codex", fake_run_codex)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review_plan.py",
            "--skip-git-repo-check",
            "--input-file",
            str(plan),
        ],
    )

    assert review_plan.main() == 0
    assert captured["skip_git_repo_check"] is True
    assert plan_text in captured["prompt"]
    assert "status: ok" in capsys.readouterr().out


def test_review_plan_skip_git_repo_check_uses_requested_directory_directly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    requested = tmp_path / "not-a-repo"
    args = review_plan.build_parser().parse_args(
        ["--skip-git-repo-check", "--cd", str(requested), "--input-text", "Plan"]
    )

    def fail_resolve_repo_root(value: object) -> Path:
        raise AssertionError(value)

    monkeypatch.setattr(review_plan, "resolve_repo_root", fail_resolve_repo_root)

    assert review_plan.resolve_review_root(args) == requested.resolve(strict=False)


def test_review_plan_skip_git_repo_check_uses_cd_path_normalization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    captured: dict[str, object] = {}
    args = review_plan.build_parser().parse_args(
        [
            "--skip-git-repo-check",
            "--cd",
            "/mnt/c/Code/sample-repo",
            "--input-text",
            "Plan",
        ]
    )

    def fake_resolve_cd_path(value: object) -> Path:
        captured["value"] = value
        return repo

    def fail_resolve_repo_root(value: object) -> Path:
        raise AssertionError(value)

    monkeypatch.setattr(review_plan, "resolve_cd_path", fake_resolve_cd_path)
    monkeypatch.setattr(review_plan, "resolve_repo_root", fail_resolve_repo_root)

    assert review_plan.resolve_review_root(args) == repo
    assert captured["value"] == "/mnt/c/Code/sample-repo"


def test_review_plan_skip_git_repo_check_uses_current_directory_without_cd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    args = review_plan.build_parser().parse_args(
        ["--skip-git-repo-check", "--input-text", "Plan"]
    )

    def fail_resolve_repo_root(value: object) -> Path:
        raise AssertionError(value)

    monkeypatch.setattr(review_plan, "resolve_repo_root", fail_resolve_repo_root)

    assert review_plan.resolve_review_root(args) == tmp_path.resolve(strict=False)
