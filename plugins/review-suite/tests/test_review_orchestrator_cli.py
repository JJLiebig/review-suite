from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import review_orchestrator as review
import review_suite_arena
import review_suite_local
from review_suite_core import orchestrator_runner, orchestrator_store, review_branch_status
from review_suite_core.patch_identity import acceptance
from review_suite_local import write_round


pytestmark = pytest.mark.orchestrator_cli


_GIT_ENV = os.environ | {
    "GIT_AUTHOR_EMAIL": "codex@example.invalid",
    "GIT_AUTHOR_NAME": "Codex",
    "GIT_COMMITTER_EMAIL": "codex@example.invalid",
    "GIT_COMMITTER_NAME": "Codex",
    "GIT_TERMINAL_PROMPT": "0",
}


@pytest.fixture(autouse=True)
def _isolate_default_state_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(review, "default_state_dir", lambda **_kwargs: tmp_path / "default-state")


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        env=_GIT_ENV,
    )
    if proc.returncode != 0:
        raise AssertionError(
            proc.stderr or proc.stdout or f"git {' '.join(args)} failed"
        )
    return proc.stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir()
    _git(repo, "init", "-b", "main")


def _commit_file(repo: Path, relative_path: str, content: str, message: str) -> str:
    path = repo / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    _git(repo, "add", relative_path)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _amend_file(repo: Path, relative_path: str, content: str) -> str:
    path = repo / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    _git(repo, "add", relative_path)
    _git(repo, "commit", "--amend", "--no-edit")
    return _git(repo, "rev-parse", "HEAD")


def _run_review(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> tuple[int, dict[str, object]]:
    emitted: list[dict[str, object]] = []
    monkeypatch.setattr(review, "emit_toon", lambda payload: emitted.append(payload))
    monkeypatch.setattr(
        sys, "argv", ["review.py", *_without_state_dir_args(monkeypatch, args)]
    )

    output: list[str] = []
    write_text = review.write_text

    def capture(text, **kwargs):
        output.append(str(text))
        write_text(text, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(review, "write_text", capture)
        exit_code = review.main()
    if exit_code == 0 and not emitted:
        state_dir = Path(review.default_state_dir())
        if match := re.search(r"^review: (rvw_[a-z0-9]+)$", "\n".join(output), re.MULTILINE):
            public_id = match[1]
        elif "--id" in args:
            public_id = args[args.index("--id") + 1]
        elif match := re.search(r"--id (rvw_[a-z0-9]+)", "\n".join(output)):
            public_id = match[1]
        else:
            # Accepted output only prints the short commit SHA.
            (path,) = orchestrator_store.cycles_dir(state_dir).glob("*.json")
            public_id = json.loads(path.read_text(encoding="utf-8"))["public_id"]
        review._show_status(orchestrator_store.load_cycle_by_public_id(state_dir, public_id), state_dir=state_dir)

    assert len(emitted) == 1
    return exit_code, emitted[0]


def _prepare_review_step(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> str:
    """Arrange an intermediate checkpoint for recovery and continuation tests."""
    parsed = review.build_parser().parse_args(_without_state_dir_args(monkeypatch, args))
    state_dir = Path(review.default_state_dir())
    state = review._create_or_resume_cycle(args=parsed, state_dir=state_dir)
    state = review._advance_without_decision(state, state_dir=state_dir)
    return review.save_cycle(state_dir, state)["public_id"]


def test_main_emits_structured_runtime_error_for_artifact_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    def fail_artifact_cleanup(_args: object) -> int:
        raise OSError("review artifact cleanup incomplete")

    monkeypatch.setattr(review, "default_state_dir", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(review, "cmd_branch_status", fail_artifact_cleanup)
    monkeypatch.setattr(sys, "argv", ["review.py", "--status"])

    assert review.main() == 1
    output = capsys.readouterr()
    assert "status: error" in output.out
    assert "review artifact cleanup incomplete" in output.out
    assert "Traceback" not in output.err


def _without_state_dir_args(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> list[str]:
    cleaned: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--state-dir":
            if index + 1 >= len(args):
                raise AssertionError("--state-dir test fixture is missing a value")
            state_dir = Path(args[index + 1]).resolve(strict=False)
            monkeypatch.setattr(
                review, "default_state_dir", lambda state_dir=state_dir, **_kwargs: state_dir
            )
            index += 2
            continue
        cleaned.append(arg)
        index += 1
    return cleaned


def _review_discovery_config(config: dict[str, object]) -> dict[str, object]:
    return config


def _mock_receipts(kwargs, round_id, *, output="No findings.", findings=()):
    review_scope = kwargs["review_scope"]
    round_dir = kwargs["state_dir"] / "orchestrator" / "review-rounds"
    info = {
        "round_id": round_id,
        "round_state_dir": str(round_dir),
        "reviewed_head": review_scope["reviewed_head"],
    }
    if started := kwargs.get("on_round_started"):
        started(info)
    run = {
        "slot": "alpha", "status": "completed", "review_status": "completed",
        "reviewer_output": output, "summary": output, "ref": f"rollout://{round_id}/alpha",
        "submissions": {"file": list(findings)}, "session_id": f"{round_id}-alpha",
        "model": kwargs["model"], "reasoning_effort": kwargs["reasoning_effort"],
    }
    write_round(round_dir, {
        **info, "status": "completed", "receipt_backed": True, "review_scope": review_scope,
        "task_class": kwargs["task_class"], "runs": [run],
    })
    return {**info, "status": "completed", "runs": [run]}


def _stub_review(
    monkeypatch: pytest.MonkeyPatch, *round_ids: str, output: str = "No findings."
) -> list[dict[str, object]]:
    return _stub_receipt_review(monkeypatch, round_ids=round_ids, output=output)


def _stub_receipt_review(
    monkeypatch: pytest.MonkeyPatch,
    *commands: str,
    round_ids: tuple[str, ...] = (),
    output="No findings.",
) -> list[dict[str, object]]:
    load_config = review.load_config
    monkeypatch.setattr(
        review, "load_config",
        lambda state_dir: _review_discovery_config(deepcopy(load_config(state_dir))),
    )
    calls = []

    def fake_run(**kwargs):
        index = len(calls)
        calls.append(dict(kwargs))
        round_id = round_ids[index] if index < len(round_ids) else f"phase_review-round-{index + 1}"
        findings = []
        if commands and commands[min(index, len(commands) - 1)] == "findings":
            findings = [{"severity": "P1", "line": 1, "path": "app.txt", "text": "Concrete regression."}]
        return _mock_receipts(kwargs, round_id, output=output, findings=findings)

    monkeypatch.setattr(orchestrator_runner, "run_review_step", fake_run)
    return calls


def _use_compact_base_profile(
    monkeypatch: pytest.MonkeyPatch, state_dir: Path, *, include_deep: bool = False
) -> dict[str, object]:
    config = _review_discovery_config(deepcopy(review.load_config(state_dir)))
    profiles = config["orchestrator"]["profiles"]["stable"]
    profiles["base"]["steps"] = [
        {
            "name": "broad-discovery",
            "count": 1,
            "model_ref": "signoff_base_model",
        },
        *(step for step in profiles["base"]["steps"] if step["name"] != "final-signoff"),
    ]
    if include_deep:
        profiles["deep"]["steps"] = [
            {
                "name": "broad-discovery",
                "count": 1,
                "model_ref": "signoff_base_model",
            },
            profiles["deep"]["steps"][0],
            {
                "name": "deep-discovery",
                "count": 1,
                "model_ref": "signoff_base_model",
            },
            next(step for step in profiles["deep"]["steps"] if step["name"] == "deep-signoff"),
        ]
    monkeypatch.setattr(review, "load_config", lambda state_dir: config)
    return config


def _use_single_step_base_profile(
    monkeypatch: pytest.MonkeyPatch, state_dir: Path
) -> None:
    config = deepcopy(review.load_config(state_dir))
    base = config["orchestrator"]["profiles"]["stable"]["base"]
    base["steps"] = [
        {
            "name": "base-signoff",
            "count": 2,
            "model_ref": "signoff_base_model",
            "rerun_on_findings": True,
        }
    ]
    monkeypatch.setattr(review, "load_config", lambda state_dir: config)


def _cycle_payload(state_dir: Path, public_id: str) -> dict[str, object]:
    index = json.loads(
        (state_dir / "orchestrator" / "index.json").read_text(encoding="utf-8")
    )
    cycle_key = index["ids"][public_id]
    return json.loads(
        (state_dir / "orchestrator" / "cycles" / f"{cycle_key}.json").read_text(
            encoding="utf-8"
        )
    )


def _write_cycle_payload(
    state_dir: Path, public_id: str, payload: dict[str, object]
) -> None:
    index = json.loads(
        (state_dir / "orchestrator" / "index.json").read_text(encoding="utf-8")
    )
    cycle_key = index["ids"][public_id]
    (state_dir / "orchestrator" / "cycles" / f"{cycle_key}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_profile_resolution_serializes_configured_arena_pool(tmp_path: Path) -> None:
    config = review.load_config(tmp_path / "state")
    config["arena"]["enabled"] = True
    config["orchestrator"]["stable_defaults"]["base_arena_loops"] = 1
    resolution = review.resolve_orchestrator_profile(
        config, mode="base", selection="stable"
    )

    state = review._apply_profile_resolution({"selection": {}}, resolution)

    arena_step = state["review_plan"]["steps"][0]
    assert arena_step["name"] == "arena-base-review"
    assert arena_step["rating_pool_id"] == "arena-phase-gpt-5.6-v1"
    assert arena_step["reporting_pool"] is True
    assert len(arena_step["variant_groups"]) == 13
    assert arena_step["variant_ids"] == config["arena"]["pools"]["arena_base"]["variant_ids"]


def _enable_arena(state_dir: Path) -> None:
    state_dir.mkdir(parents=True)
    (state_dir / "settings.toml").write_text(
        "[arena]\nenabled = true\n"
        "[orchestrator.stable_defaults]\nbase_arena_loops = 1\n",
        encoding="utf-8",
    )


@pytest.mark.windows_cli
def test_repo_no_arena_preference_handles_spaces_and_can_be_cleared(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo with spaces"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _enable_arena(state_dir)

    _, configured = _run_review(monkeypatch, ["--set-no-arena", "--cd", str(repo)])
    assert configured["arena"] == "disabled"
    assert (
        _git(
            repo,
            "config",
            "--local",
            "--type=bool",
            "--get",
            review.REPO_NO_ARENA_CONFIG,
        )
        == "true"
    )

    review_calls = _stub_review(monkeypatch)
    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--skip-deslop",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    state = _cycle_payload(state_dir, str(created["review"]))
    assert all(step["kind"] != "arena" for step in state["review_plan"]["steps"])
    assert [call["step_name"] for call in review_calls] == ["base-signoff", "final-signoff"]

    _, cleared = _run_review(monkeypatch, ["--clear-no-arena", "--cd", str(repo)])
    assert cleared["arena"] == "global-default"
    assert not review._repo_has_no_arena(repo)

    _, restarted = _run_review(
        monkeypatch,
        [
            "--id",
            str(created["review"]),
            "--restart-mode",
            "deep",
            "--reason",
            "exercise cleared Arena preference",
        ],
    )
    successor = _cycle_payload(state_dir, str(restarted["review"]))
    assert any(step["kind"] == "arena" for step in successor["review_plan"]["steps"])


def test_no_arena_skips_arena_for_one_cycle_without_setting_repo_preference(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _enable_arena(state_dir)
    review_calls = _stub_review(monkeypatch)

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--skip-deslop",
            "--no-arena",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )

    state = _cycle_payload(state_dir, str(created["review"]))
    assert all(step["kind"] != "arena" for step in state["review_plan"]["steps"])
    assert state["arena_disabled"] == "cli"
    assert [call["step_name"] for call in review_calls] == ["base-signoff", "final-signoff"]
    assert not review._repo_has_no_arena(repo)


def test_model_override_prefixes_provider_model_and_defaults_reasoning(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    # Pin unsupported efforts to exercise provider fallback independently of shipped policy.
    (state_dir / "settings.toml").write_text(
        '[base]\nreasoning = "medium"\n[deep]\nreasoning = "xhigh"\n',
        encoding="utf-8",
    )
    config = review.load_config(state_dir)
    override = review._requested_model_override(
        argparse.Namespace(model="opencode-go/deepseek-v4.1-flash", reasoning=None)
    )

    assert override == {"model": "opencode::opencode-go/deepseek-v4.1-flash"}

    resolved = review._config_with_model_override(config, override)
    defaults = resolved["orchestrator"]["stable_defaults"]
    assert (
        defaults["signoff_base_model"]
        == "opencode::opencode-go/deepseek-v4.1-flash-high"
    )
    assert (
        defaults["signoff_deep_model"]
        == "opencode::opencode-go/deepseek-v4.1-flash-high"
    )
    assert resolved["base"]["model"] == "opencode::opencode-go/deepseek-v4.1-flash"


def test_model_override_drops_opencode_service_tier(tmp_path: Path) -> None:
    config = review.load_config(tmp_path / "state")
    config["orchestrator"]["stable_defaults"]["signoff_base_model"] = (
        "gpt-6-astra-medium-fast"
    )

    resolved = review._config_with_model_override(
        config,
        {"model": "opencode::opencode-go/glm-5.3-flash"},
    )

    defaults = resolved["orchestrator"]["stable_defaults"]
    assert (
        defaults["signoff_base_model"] == "opencode::opencode-go/glm-5.3-flash-high"
    )
    fast_step = review.resolve_orchestrator_profile(
        resolved, mode="fast", selection="stable"
    ).steps[0]
    assert fast_step.service_tier is None

    codex_resolved = review._config_with_model_override(
        config, {"model": "gpt-6-astra"}
    )
    codex_step = review.resolve_orchestrator_profile(
        codex_resolved, mode="fast", selection="stable"
    ).steps[0]
    assert codex_step.service_tier == "fast"


def test_opencode_model_override_accepts_supported_reasoning(tmp_path: Path) -> None:
    config = review.load_config(tmp_path / "state")

    resolved = review._config_with_model_override(
        config,
        {"model": "opencode::opencode-go/glm-5.3-flash", "reasoning": "max"},
    )

    defaults = resolved["orchestrator"]["stable_defaults"]
    assert defaults["signoff_base_model"] == "opencode::opencode-go/glm-5.3-flash-max"


def test_opencode_model_override_rejects_unsupported_reasoning(tmp_path: Path) -> None:
    config = review.load_config(tmp_path / "state")

    with pytest.raises(ValueError, match="unsupported for opencode-go/glm-5.3-flash"):
        review._config_with_model_override(
            config,
            {"model": "opencode::opencode-go/glm-5.3-flash", "reasoning": "medium"},
        )


def test_model_override_accepts_codex_model_and_reasoning_only(tmp_path: Path) -> None:
    assert review._requested_model_override(
        argparse.Namespace(model="gpt-6-astra", reasoning=None)
    ) == {"model": "gpt-6-astra"}
    assert review._requested_model_override(
        argparse.Namespace(model=None, reasoning="high")
    ) == {"reasoning": "high"}

    config = review.load_config(tmp_path / "state")
    config["orchestrator"]["stable_defaults"].update(
        {
            "signoff_base_model": "gpt-6-sol-medium",
            "signoff_deep_model": "gpt-6-astra-xhigh",
        }
    )
    resolved = review._config_with_model_override(config, {"reasoning": "high"})
    defaults = resolved["orchestrator"]["stable_defaults"]
    assert defaults["signoff_base_model"] == "gpt-6-sol-high"
    assert defaults["signoff_deep_model"] == "gpt-6-astra-high"
    assert defaults["final_signoff_model"] == "gpt-6.3-astra-high"


def test_requested_model_override_rejects_malformed_opencode() -> None:
    with pytest.raises(ValueError, match="provider/model"):
        review._requested_model_override(
            argparse.Namespace(model="opencode::foo", reasoning=None)
        )
    with pytest.raises(ValueError, match="provider/model"):
        review._requested_model_override(
            argparse.Namespace(model="opencode-go/", reasoning=None)
        )


def test_model_override_persists_into_fast_cycle_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/model-override")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "fast",
            "--model",
            "opencode-go/deepseek-v4.1-flash",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )

    state = _cycle_payload(state_dir, str(created["review"]))
    assert state["model_override"] == {
        "model": "opencode::opencode-go/deepseek-v4.1-flash"
    }
    step = state["review_plan"]["steps"][0]
    assert step["name"] == "base-signoff"
    assert step["model"] == "opencode::opencode-go/deepseek-v4.1-flash"
    assert step["reasoning_effort"] == "high"
    assert step["service_tier"] is None


def test_fast_reasoning_override_does_not_validate_unused_final_signoff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_review(monkeypatch)
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "settings.toml").write_text(
        '[jobs.final_signoff]\nmodel = "opencode::opencode-go/deepseek-v4.1-flash"\n'
        'reasoning = "high"\n',
        encoding="utf-8",
    )
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/fast-reasoning")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    code, created = _run_review(
        monkeypatch, [
            "--mode", "fast", "--reasoning", "medium",
            "--cd", str(repo), "--base", "main", "--state-dir", str(state_dir),
        ]
    )
    assert code == 0
    steps = _cycle_payload(state_dir, str(created["review"]))["review_plan"]["steps"]
    assert [(step["name"], step["reasoning_effort"]) for step in steps] == [
        ("base-signoff", "medium"),
    ]


def test_model_override_survives_restart_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_review(monkeypatch, "fast-round-1", "deep-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "settings.toml").write_text(
        '[deep]\nreasoning = "xhigh"\n', encoding="utf-8"
    )
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/model-restart")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "fast",
            "--model",
            "opencode-go/deepseek-v4.1-flash",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    old_id = str(created["review"])
    _run_review(monkeypatch, ["--id", old_id, "--state-dir", str(state_dir)])

    _, restarted = _run_review(
        monkeypatch,
        [
            "--id",
            old_id,
            "--restart-mode",
            "deep",
            "--reason",
            "test",
            "--state-dir",
            str(state_dir),
        ],
    )

    new_state = _cycle_payload(state_dir, str(restarted["review"]))
    assert new_state["model_override"] == {
        "model": "opencode::opencode-go/deepseek-v4.1-flash"
    }
    steps = {step["name"]: step for step in new_state["review_plan"]["steps"]}
    assert steps["deep-signoff"]["model"] == "opencode::opencode-go/deepseek-v4.1-flash"
    assert steps["deep-signoff"]["reasoning_effort"] == "high"
    assert steps["final-signoff"]["model"] == "opencode::opencode-go/deepseek-v4.1-flash"
    assert steps["final-signoff"]["reasoning_effort"] == "high"


@pytest.mark.parametrize(
    ("lane", "task_class", "step_name", "effort", "intro"),
    [
        ("review_base", "base_review", "base-signoff", "xhigh", "Perform a base review"),
        ("review_deep", "deep_review", "deep-signoff", "medium", "Perform a deep review"),
    ],
)
def test_orchestrator_review_helper_records_stage_category_without_predecision_anchor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    lane: str,
    task_class: str,
    step_name: str,
    effort: str,
    intro: str,
) -> None:
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/orchestrator-review")
    head = _commit_file(repo, "app.txt", "feature\n", "feature")
    captured: dict[str, object] = {}
    anchor_calls: list[dict[str, object]] = []
    banner_calls: list[dict[str, object]] = []
    refresh_calls: list[dict[str, object]] = []
    completion_events: list[str] = []

    def fake_run_round(
        *,
        round_payload: dict[str, object],
        roster: dict[str, object],
        state_dir: Path,
        review_cwd: Path,
        prompt: str,
        review_scope: dict[str, object],
        sqlite_path: Path,
        progress_interval_seconds: int,
        allow_unsafe_windows_wsl_fallback: bool,
    ) -> dict[str, object]:
        captured["prompt"] = prompt
        captured["review_scope"] = dict(review_scope)
        captured["round_payload"] = dict(round_payload)
        return {
            **round_payload,
            "status": "completed",
            "review_scope": dict(review_scope),
            "runs": [
                {
                    "slot": "alpha",
                    "review_status": "completed",
                    "status_summary": "No findings.",
                    "grade_blocked": False,
                    "grade_block_reason": None,
                    "reviewer_output": "No findings.",
                    "reviewer_output_ref": "rollout://alpha",
                }
            ],
        }

    monkeypatch.setattr(review_suite_arena, "run_round", fake_run_round)
    monkeypatch.setattr(
        review_suite_arena,
        "_print_round_banner",
        lambda **kwargs: banner_calls.append(kwargs),
    )
    monkeypatch.setattr(
        review_suite_arena,
        "_print_findings",
        lambda result: completion_events.append("findings") or False,
    )
    monkeypatch.setattr(
        review_suite_arena,
        "record_review_anchor",
        lambda **kwargs: anchor_calls.append(kwargs),
    )
    monkeypatch.setattr(
        review_suite_arena,
        "apply_review_cost_delta_best_effort",
        lambda **kwargs: (
            completion_events.append("cost") or refresh_calls.append(kwargs) or True
        ),
    )

    result = review_suite_arena.run_orchestrator_review_step(
        lane=lane,
        task_class=task_class,
        step_name=step_name,
        reviewer_count=1,
        model="gpt-5.5",
        reasoning_effort=effort,
        service_tier="flex",
        review_cwd=repo,
        state_dir=state_dir,
        sqlite_path=tmp_path / "state.sqlite",
        review_scope={"base": "main"},
        task_id="feature/orchestrator-review",
        progress_interval_seconds=1,
        allow_unsafe_windows_wsl_fallback=False,
        step_position=1,
        step_total=2,
    )

    prompt = str(captured["prompt"])
    assert prompt.strip()
    assert intro in prompt
    assert "`main`" not in prompt
    assert "smallest repair that restores the contract" not in prompt
    assert "=== BEGIN DIFF ===" not in prompt
    assert "manual_prompt_mode" not in dict(captured["review_scope"])
    assert dict(captured["round_payload"])["runs"][0]["service_tier"] == "flex"
    assert dict(captured["round_payload"])["task_class"] == task_class
    assert dict(captured["round_payload"])["public_task"] == lane
    assert result["reviewed_head"] == head
    assert result["output_refs"] == ["rollout://alpha"]
    assert banner_calls == [
        {"task_name": f"review 1/2 {task_class.replace('_', ' ')}", "round_id": result["round_id"]}
    ]
    assert anchor_calls == []
    assert len(refresh_calls) == 1
    assert refresh_calls[0]["state_dir"] == state_dir
    assert refresh_calls[0]["review_cwd"] == repo
    assert refresh_calls[0]["record"]["status"] == "completed"
    assert completion_events == ["findings", "cost"]


def test_orchestrator_arena_helper_uses_deep_prompt_for_deep_review(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/orchestrator-arena-pr")
    head = _commit_file(repo, "app.txt", "feature\n", "feature")
    captured: dict[str, object] = {}
    select_calls: list[dict[str, object]] = []
    anchor_calls: list[dict[str, object]] = []

    def fake_select_pair(**kwargs: object) -> dict[str, object]:
        select_calls.append(dict(kwargs))
        return {
            "round_id": "arena-pr-round-1",
            "task_class": kwargs["task_class"],
            "status": "sampled",
            "runs": [
                {
                    "slot": "alpha",
                    "variant_id": "alpha-model",
                    "model": "gpt-5.5",
                    "reasoning_effort": "xhigh",
                }
            ],
        }

    def fake_run_round(
        *,
        round_payload: dict[str, object],
        roster: dict[str, object],
        state_dir: Path,
        review_cwd: Path,
        prompt: str,
        review_scope: dict[str, object],
        sqlite_path: Path,
        progress_interval_seconds: int,
        allow_unsafe_windows_wsl_fallback: bool,
    ) -> dict[str, object]:
        captured["prompt"] = prompt
        captured["review_scope"] = dict(review_scope)
        captured["round_payload"] = dict(round_payload)
        return {
            **round_payload,
            "status": "completed",
            "review_scope": dict(review_scope),
            "runs": [
                {
                    "slot": "alpha",
                    "variant_id": "alpha-model",
                    "review_status": "completed",
                    "status_summary": "No findings.",
                    "grade_blocked": False,
                    "grade_block_reason": None,
                    "reviewer_output": "No findings.",
                    "reviewer_output_ref": "rollout://alpha",
                }
            ],
        }

    monkeypatch.setattr(
        review_suite_arena,
        "_validate_benchmarked_review_runtime",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        review_suite_arena, "load_roster", lambda path, **kwargs: {"settings": {}, "variants": []}
    )
    monkeypatch.setattr(review_suite_arena, "load_operational_state", lambda path: {})
    monkeypatch.setattr(review_suite_arena, "select_pair", fake_select_pair)
    monkeypatch.setattr(review_suite_arena, "run_round", fake_run_round)
    monkeypatch.setattr(
        review_suite_arena, "_print_round_banner", lambda **kwargs: None
    )
    monkeypatch.setattr(review_suite_arena, "_print_findings", lambda result: False)
    monkeypatch.setattr(
        review_suite_arena,
        "record_review_anchor",
        lambda **kwargs: anchor_calls.append(kwargs),
    )
    monkeypatch.setattr(
        review_suite_arena,
        "apply_review_cost_delta_best_effort",
        lambda **kwargs: True,
    )

    result = review_suite_arena.run_orchestrated_arena_round(
        lane="review_deep",
        task_class="deep_review",
        step_name="arena-deep-review",
        rating_pool_id="arena-deep-gpt-5.6-v1",
        variant_groups=[["a", "b", "c", "d"]],
        variant_ids=["a", "b", "c", "d", "e"],
        review_cwd=repo,
        state_dir=state_dir,
        sqlite_path=tmp_path / "state.sqlite",
        review_scope={"base": "main"},
        task_id="feature/orchestrator-arena-pr",
        progress_interval_seconds=1,
        allow_unsafe_windows_wsl_fallback=False,
        step_position=3,
        step_total=4,
    )

    prompt = str(captured["prompt"])
    assert "Perform a deep review" in prompt
    assert "Perform a base review of this implementation slice" not in prompt
    assert "manual_prompt_mode" not in dict(captured["review_scope"])
    assert dict(captured["round_payload"])["task_class"] == "deep_review"
    assert (
        dict(captured["round_payload"])["task_id_hint"]
        == "feature/orchestrator-arena-pr"
    )
    assert "Perform a deep review of this branch diff" in str(
        dict(captured["round_payload"])["requested_prompt"]
    )
    assert dict(captured["round_payload"])["review_scope"] == dict(
        captured["review_scope"]
    )
    assert dict(captured["round_payload"])["review_cwd"] == str(repo)
    assert dict(captured["round_payload"])["progress_interval_seconds"] == 1
    assert select_calls[0]["task_class"] == "deep_review"
    assert select_calls[0]["rating_pool_id"] == "arena-deep-gpt-5.6-v1"
    assert select_calls[0]["variant_groups"] == [["a", "b", "c", "d"]]
    assert select_calls[0]["variant_ids"] == ["a", "b", "c", "d", "e"]
    assert result["lane"] == "review_deep"
    assert result["reviewed_head"] == head
    assert result["arena_round"] is True
    assert result["grading_required"] is True
    assert result["needs_grade"] is True
    assert result["graded"] is False
    assert anchor_calls == []


def test_decision_action_surfaces_arena_grade_command(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    round_state_dir = state_dir / "orchestrator" / "review-rounds"
    state = {
        "public_id": "rvw_example",
        "stage": "decision-pending",
        "pending_action": {
            "kind": "decision",
            "round_id": "arena-round-1",
            "lane": "review_deep",
        },
        "identity": {"branch": "feature/arena"},
        "schema_version": review.ORCHESTRATOR_STATE_SCHEMA_VERSION,
        "rounds": [
            {
                "round_id": "arena-round-1",
                "lane": "review_deep",
                "grading_required": True,
                "arena_round": True,
                "status": "completed",
                "task_id_hint": "feature/arena",
                "round_state_dir": str(round_state_dir),
            }
        ],
    }
    write_round(
        round_state_dir,
        {
            "round_id": "arena-round-1",
            "arena_round": True,
            "status": "completed",
            "task_id_hint": "feature/arena",
            "rating_pool_id": "arena-deep-gpt-5.6-v1",
            "runs": [
                {"slot": "alpha", "review_status": "completed", "grade_blocked": False}
            ],
        },
    )

    action = review._action_payload(state, state_dir=state_dir)

    assert action is not None
    assert "review_suite_arena.py grade" in str(action["cmd"])
    assert "--round-id arena-round-1" in str(action["cmd"])
    assert "--task-id feature/arena" in str(action["cmd"])
    assert "--rating-pool-id arena-deep-gpt-5.6-v1" in str(action["cmd"])
    assert str(action["cmd"]).count("--rank") == 2
    assert "--basis BASIS" in str(action["cmd"])
    assert "--state-dir" in str(action["cmd"])
    assert str(round_state_dir) in str(action["cmd"])
    assert "--id rvw_example" in str(action["next"])
    assert "alt" not in action


def test_arena_recovery_action_surfaces_single_reroll(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    state = {
        "public_id": "rvw_example",
        "stage": "retry-requested",
        "pending_action": {
            "kind": "arena-blocked",
            "round_id": "arena-round-1",
            "lane": "review_deep",
            "step_index": 0,
            "step": "arena-discovery",
        },
        "identity": {"cwd": str(repo), "base": "main", "branch": "feature/arena"},
        "schema_version": review.ORCHESTRATOR_STATE_SCHEMA_VERSION,
        "rounds": [
            {
                "round_id": "arena-round-1",
                "lane": "review_deep",
                "grading_required": True,
                "arena_round": True,
                "status": "completed",
                "runs": [{"slot": "alpha", "blocked": True}],
            }
        ],
    }

    action = review._action_payload(state, state_dir=tmp_path / "state")

    assert action is not None
    assert "review.py" in str(action["cmd"])
    assert "--id rvw_example" in str(action["cmd"])
    assert "review_suite_arena.py" not in str(action)
    backend = review._arena_recovery_backend_argv(state, state_dir=tmp_path / "state")
    assert backend is not None
    assert "reroll-slot" in backend
    assert "--round-id" in backend
    assert "arena-round-1" in backend
    assert "--slot" in backend
    assert "alpha" in backend


def test_arena_recovery_action_rerolls_one_blocked_slot_at_a_time(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    state = {
        "public_id": "rvw_example",
        "stage": "retry-requested",
        "pending_action": {
            "kind": "arena-blocked",
            "round_id": "arena-round-1",
            "lane": "review_base",
        },
        "identity": {"cwd": str(repo), "base": "main", "branch": "feature/arena"},
        "schema_version": review.ORCHESTRATOR_STATE_SCHEMA_VERSION,
        "rounds": [
            {
                "round_id": "arena-round-1",
                "lane": "review_base",
                "grading_required": False,
                "arena_round": True,
                "status": "completed",
                "runs": [
                    {"slot": "bravo", "blocked": True},
                    {"slot": "charlie", "blocked": True},
                ],
            }
        ],
    }

    action = review._action_payload(state, state_dir=tmp_path / "state")

    assert action is not None
    assert "review.py" in str(action["cmd"])
    assert "--id rvw_example" in str(action["cmd"])
    assert "review_suite_arena.py" not in str(action)
    backend = review._arena_recovery_backend_argv(state, state_dir=tmp_path / "state")
    assert backend is not None
    assert "reroll-slot" in backend
    assert "bravo" in backend
    assert "dismiss-round" not in backend


def test_arena_recovery_action_advances_after_dismissed_blocked_round(
    tmp_path: Path,
) -> None:
    state = {
        "public_id": "rvw_example",
        "stage": "retry-requested",
        "pending_action": {
            "kind": "arena-blocked",
            "round_id": "arena-round-1",
            "lane": "review_base",
        },
        "identity": {"branch": "feature/arena"},
        "schema_version": review.ORCHESTRATOR_STATE_SCHEMA_VERSION,
        "rounds": [
            {
                "round_id": "arena-round-1",
                "lane": "review_base",
                "grading_required": False,
                "arena_round": True,
                "status": "dismissed",
                "runs": [{"slot": "charlie", "blocked": True}],
            }
        ],
    }

    action = review._action_payload(state, state_dir=tmp_path / "state")

    assert action is not None
    assert "--id rvw_example" in str(action["cmd"])
    assert "reroll-slot" not in str(action)
    assert "dismiss-round" not in str(action)
    assert (
        review._arena_recovery_backend_argv(state, state_dir=tmp_path / "state") is None
    )


def test_arena_recovery_action_surfaces_run_for_sampled_replacement(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    state = {
        "public_id": "rvw_example",
        "stage": "retry-requested",
        "pending_action": {
            "kind": "arena-blocked",
            "round_id": "arena-round-2",
            "lane": "review_deep",
            "step_index": 0,
            "step": "arena-discovery",
        },
        "identity": {"cwd": str(repo), "base": "main", "branch": "feature/arena"},
        "schema_version": review.ORCHESTRATOR_STATE_SCHEMA_VERSION,
        "rounds": [
            {
                "round_id": "arena-round-2",
                "lane": "review_deep",
                "grading_required": True,
                "arena_round": True,
                "status": "sampled",
                "runs": [{"slot": "alpha"}],
            }
        ],
    }

    action = review._action_payload(state, state_dir=tmp_path / "state")

    assert action is not None
    assert "review.py" in str(action["cmd"])
    assert "--id rvw_example" in str(action["cmd"])
    assert "review_suite_arena.py" not in str(action)
    backend = review._arena_recovery_backend_argv(state, state_dir=tmp_path / "state")
    assert backend is not None
    assert "run-round" in backend
    assert "arena-round-2" in backend


def test_arena_recovery_backend_runs_internal_action(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    state = {
        "public_id": "rvw_example",
        "stage": "retry-requested",
        "pending_action": {
            "kind": "arena-blocked",
            "round_id": "arena-round-2",
            "lane": "review_deep",
        },
        "identity": {"cwd": str(repo), "base": "main", "branch": "feature/arena"},
        "rounds": [
            {
                "round_id": "arena-round-2",
                "lane": "review_deep",
                "grading_required": True,
                "arena_round": True,
                "status": "sampled",
                "runs": [{"slot": "alpha"}],
            }
        ],
    }
    calls: list[list[str]] = []

    def fake_run(
        command: list[str], check: bool, **kwargs: object
    ) -> subprocess.CompletedProcess:
        assert check is False
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        calls.append(command)
        return subprocess.CompletedProcess(
            command, 0, stdout="child toon\n", stderr="child progress\n"
        )

    monkeypatch.setattr(review.subprocess, "run", fake_run)

    assert (
        review._run_arena_recovery_backend_once(state, state_dir=tmp_path / "state")
        is True
    )
    captured = capsys.readouterr()
    assert "child toon" not in captured.out
    assert "child progress" in captured.err
    assert calls
    assert "review_suite_arena.py" in calls[0][1]
    assert "run-round" in calls[0]


def test_arena_recovery_action_surfaces_resume_for_running_replacement(
    tmp_path: Path,
) -> None:
    state = {
        "public_id": "rvw_example",
        "stage": "retry-requested",
        "pending_action": {
            "kind": "arena-blocked",
            "round_id": "arena-round-2",
            "lane": "review_deep",
            "step_index": 0,
            "step": "arena-discovery",
        },
        "identity": {"branch": "feature/arena"},
        "runtime": {"allow_unsafe_windows_wsl_fallback": True},
        "schema_version": review.ORCHESTRATOR_STATE_SCHEMA_VERSION,
        "rounds": [
            {
                "round_id": "arena-round-2",
                "lane": "review_deep",
                "grading_required": True,
                "arena_round": True,
                "status": "running",
                "round_state_dir": str(tmp_path / "round-state"),
                "runs": [{"slot": "alpha"}],
            }
        ],
    }

    action = review._action_payload(state, state_dir=tmp_path / "state")

    assert action is not None
    assert "review.py" in str(action["cmd"])
    assert "--id rvw_example" in str(action["cmd"])
    assert "review_suite_arena.py" not in str(action)
    backend = review._arena_recovery_backend_argv(state, state_dir=tmp_path / "state")
    assert backend is not None
    assert "resume-round" in backend
    assert "arena-round-2" in backend
    assert "--wsl" not in backend


def test_start_binds_head_when_building_request(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_file(repo, "app.py", "value = 1\n", "base")
    _git(repo, "checkout", "-b", "feature")
    _commit_file(repo, "app.py", "value = 2\n", "feature")
    build_request = review_suite_arena._orchestrator_review_request

    def commit_before_request(**kwargs):
        _commit_file(repo, "app.py", "value = 3\n", "concurrent commit")
        return build_request(**kwargs)

    launch_heads = []

    def capture_launch(**kwargs):
        launch_heads.append(kwargs["review_scope"]["reviewed_head"])
        raise ValueError("Test stopped before reviewer launch")

    monkeypatch.setattr(review_suite_arena, "_orchestrator_review_request", commit_before_request)
    monkeypatch.setattr(review_suite_local, "_launch_reviewer_process", capture_launch)
    _capture_errors(monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["review.py", "--mode", "fast", "--cd", str(repo), "--base", "main"]
    )

    assert review.main() == 2
    assert launch_heads == [_git(repo, "rev-parse", "HEAD")]


def test_start_rechecks_worktree_at_dispatch(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_file(repo, "app.py", "value = 1\n", "base")
    _git(repo, "checkout", "-b", "feature")
    _commit_file(repo, "app.py", "value = 2\n", "feature")
    write_round = review_suite_arena.write_round

    def edit_during_round_setup(state_dir, payload):
        write_round(state_dir, payload)
        (repo / "app.py").write_text("value = 3\n", encoding="utf-8")

    def unexpected_launch(**kwargs):
        pytest.fail("Reviewer launched after the worktree became dirty")

    monkeypatch.setattr(review_suite_arena, "write_round", edit_during_round_setup)
    monkeypatch.setattr(review_suite_local, "_launch_reviewer_process", unexpected_launch)
    errors = _capture_errors(monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["review.py", "--mode", "fast", "--cd", str(repo), "--base", "main"]
    )

    assert review.main() == 2
    assert "requires a clean worktree" in errors[0]


def test_dirty_start_does_not_create_an_empty_cycle(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_file(repo, "app.py", "value = 1\n", "base")
    _git(repo, "checkout", "-b", "feature")
    _commit_file(repo, "app.py", "value = 2\n", "feature")
    (repo / "app.py").write_text("value = 3\n", encoding="utf-8")
    errors = _capture_errors(monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["review.py", "--mode", "base", "--cd", str(repo), "--base", "main"],
    )

    assert review.main() == 2
    assert "requires a clean worktree" in errors[0]
    assert not list(orchestrator_store.cycles_dir(tmp_path / "default-state").glob("*.json"))


def test_start_observes_head_moved_while_reviewer_runs(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    state_dir = tmp_path / "default-state"
    _init_repo(repo)
    _commit_file(repo, "app.py", "value = 1\n", "base")
    _git(repo, "checkout", "-b", "feature")
    reviewed = _commit_file(repo, "app.py", "value = 2\n", "feature")
    calls = _stub_receipt_review(monkeypatch, "clean")
    complete_review = orchestrator_runner.run_review_step

    def move_checkout(**kwargs):
        result = complete_review(**kwargs)
        _commit_file(repo, "app.py", "value = 3\n", "concurrent edit")
        return result

    monkeypatch.setattr(orchestrator_runner, "run_review_step", move_checkout)
    code, payload = _run_review(
        monkeypatch, ["--mode", "base", "--cd", str(repo), "--base", "main"]
    )
    assert code == 0
    assert [call["step_name"] for call in calls] == ["base-signoff"]
    assert payload["current_head"] == _git(repo, "rev-parse", "HEAD")[:7]
    assert payload["current_head"] != reviewed[:7]
    cycle = _cycle_payload(state_dir, payload["review"])
    assert cycle["rounds"][0]["reviewed_head"] == reviewed
    assert not payload["done"]


def test_new_cycle_defaults_to_base_without_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, created = _run_review(
        monkeypatch,
        [
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )

    state = _cycle_payload(state_dir, str(created["review"]))
    assert state["mode"] == {"requested": "base", "effective": "base"}
    mode_action = next(
        action for action in review.build_parser()._actions if action.dest == "mode"
    )
    assert tuple(mode_action.choices) == ("fast", "base", "deep")


@pytest.mark.parametrize("flag", ["--skip-deslop", "--no-deslop"])
def test_create_with_skip_deslop_runs_review_without_sidecar(
    flag: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/no-deslop")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    exit_code, payload = _run_review(
        monkeypatch,
        [
            "--mode",
            "fast",
            flag,
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    _, resumed = _run_review(
        monkeypatch,
        [
            "--mode",
            "fast",
            flag,
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )

    assert exit_code == 0
    public_id = str(payload["review"])
    assert resumed["review"] == public_id
    assert len(review_calls) == 1
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["skip_deslop"] is True
    assert state["rounds"][0]["round_id"] == "phase_review-round-1"


def test_review_brief_is_frozen_and_public_output_reports_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, created = _run_review(
        monkeypatch,
        [
            "--skip-deslop",
            "--mode",
            "fast",
            "--review-brief",
            "# Goal\n\nKeep it neutral.",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    public_id = str(created["review"])

    assert _cycle_payload(state_dir, public_id)["review_brief"] == (
        "# Goal\n\nKeep it neutral."
    )
    assert created["review_brief"] == "available"

    errors: list[str] = []
    monkeypatch.setattr(
        review,
        "emit_error",
        lambda message, **kwargs: errors.append(str(message)) or 2,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review.py",
            "--skip-deslop",
            "--mode",
            "fast",
            "--review-brief",
            "Changed goal",
            "--cd",
            str(repo),
            "--base",
            "main",
        ],
    )

    assert review.main() == 2
    assert errors[-1] == (
        "review brief is frozen for this cycle; use "
        f"--id {public_id} --restart-brief <MARKDOWN> --reason <WHY> to replace it"
    )

    terminal = _cycle_payload(state_dir, public_id)
    terminal["stage"] = "aborted"
    _write_cycle_payload(state_dir, public_id, terminal)
    errors.clear()
    assert review.main() == 2
    assert "review brief is frozen" in errors[-1]


def test_skip_deslop_does_not_resume_same_head_sidecar_cycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/no-deslop")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, sidecar = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    _, skipped = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--skip-deslop",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )

    assert sidecar["review"] != skipped["review"]
    assert [call["step_name"] for call in review_calls] == [
        "broad-discovery", "base-signoff", "deslop", "broad-discovery", "base-signoff",
    ]
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 2
    assert not _cycle_payload(state_dir, str(sidecar["review"])).get("skip_deslop")
    assert _cycle_payload(state_dir, str(skipped["review"]))["skip_deslop"]


def test_id_auto_records_structured_clean_and_runs_next_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_receipt_review(monkeypatch, "clean", "clean", "clean")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/auto-clean")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    public_id = "rvw_autoclean"
    exit_code, final = _run_review(
        monkeypatch,
        ["--id", public_id, "--mode", "base", "--cd", str(repo), "--base", "main",
         "--state-dir", str(state_dir)],
    )

    assert exit_code == 0
    assert len(review_calls) == 3
    assert final["next_action"] == "validation"
    assert final["Action"]["blocked_by"] == ["full_suite:unknown", "ci:unknown"]
    assert f"reply --id {public_id}" in final["Action"]["cmd"]
    assert "--github" not in final["Action"]["cmd"]
    state = _cycle_payload(state_dir, public_id)
    assert [item["command"] for item in state["rounds"]] == ["clean", "clean", "clean"]
    assert state["validation"]["review_green"] == "passed"


def test_state_dir_flag_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    errors: list[str] = []
    monkeypatch.setattr(
        review, "emit_error", lambda message, **kwargs: errors.append(str(message)) or 2
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["review.py", "--id", "rvw_example", "--state-dir", str(tmp_path / "state")],
    )

    assert review.main() == 2
    assert "unrecognized arguments: --state-dir" in errors[-1]


def test_public_id_allocation_preserves_index_updates_written_before_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_dir = tmp_path / "state"
    existing_key = "orc-aaaaaaaaaaaaaaaa"
    new_key = "orc-bbbbbbbbbbbbbbbb"

    class Lock:
        def __enter__(self) -> None:
            orchestrator_store._write_index(
                state_dir,
                {
                    "schema_version": orchestrator_store.ORCHESTRATOR_INDEX_SCHEMA_VERSION,
                    "ids": {"rvw_aaaaaaaa": existing_key},
                    "cycle_keys": {existing_key: "rvw_aaaaaaaa"},
                },
            )

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(
        orchestrator_store, "orchestrator_store_lock", lambda **kwargs: Lock()
    )

    assert (
        orchestrator_store.public_id_for_cycle_key(state_dir, new_key) == "rvw_bbbbbbbb"
    )
    index = orchestrator_store.load_index(state_dir)
    assert index["ids"] == {
        "rvw_aaaaaaaa": existing_key,
        "rvw_bbbbbbbb": new_key,
    }
    assert index["cycle_keys"] == {
        existing_key: "rvw_aaaaaaaa",
        new_key: "rvw_bbbbbbbb",
    }


def test_id_show_findings_uses_latest_available_review_without_running(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    review_calls = _stub_review(monkeypatch, "phase_review-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/show-findings")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    args = [
        "--mode",
        "base",
        "--cd",
        str(repo),
        "--base",
        "main",
        "--state-dir",
        str(state_dir),
    ]
    _, created = _run_review(monkeypatch, args)
    public_id = str(created["review"])
    _run_review(monkeypatch, args)
    state = _cycle_payload(state_dir, public_id)
    round_id = str(state["rounds"][-1]["round_id"])
    round_state_dir = state_dir / "orchestrator" / "review-rounds"
    state["rounds"][-1]["round_state_dir"] = str(round_state_dir)
    state["rounds"].append(
        {
            "round_id": "empty-later-round",
            "lane": "review_base",
            "round_state_dir": str(round_state_dir),
            "runs": [],
        }
    )
    state["pending_action"] = {
        "kind": "decision",
        "round_id": "empty-later-round",
        "lane": "review_base",
    }
    _write_cycle_payload(state_dir, public_id, state)
    write_round(
        Path(state["rounds"][-1]["round_state_dir"]),
        {
            "round_id": round_id,
            "task_class": "base_review",
            "public_task": "review_base",
            "review_cwd": str(repo),
            "runs": [
                {
                    "slot": "alpha",
                    "review_status": "completed",
                    "reviewer_output": "Alpha recovered finding",
                    "reviewer_output_ref": "rollout://phase_review-round-1/alpha",
                }
            ],
        },
    )
    write_round(
        round_state_dir,
        {
            "round_id": "empty-later-round",
            "task_class": "base_review",
            "status": "completed",
            "runs": [],
        },
    )
    before_calls = len(review_calls)
    monkeypatch.setattr(
        review,
        "emit_toon",
        lambda payload: (_ for _ in ()).throw(AssertionError("should not emit status")),
    )
    monkeypatch.setattr(review, "default_state_dir", lambda **_kwargs: state_dir)
    monkeypatch.setattr(
        sys, "argv", ["review.py", "--id", public_id, "--show-findings"]
    )

    exit_code = review.main()

    captured = capsys.readouterr()
    assert exit_code == 0
    assert f"review: {public_id}" in captured.out
    assert "round_id:" not in captured.out
    assert "lane:" not in captured.out
    assert "task:" not in captured.out
    assert "status:" not in captured.out
    assert "Alpha recovered finding" in captured.out

    assert len(review_calls) == before_calls


def test_id_show_status_reports_cycle_without_advancing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_review(monkeypatch, "phase_review-round-1")


    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/show-status")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "fast",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    public_id = str(created["review"])
    before_state = _cycle_payload(state_dir, public_id)
    before_calls = len(review_calls)
    (repo / "scratch.txt").write_text("dirty\n", encoding="utf-8")

    exit_code, payload = _run_review(
        monkeypatch, ["--id", public_id, "--show-status", "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert payload["review"] == public_id
    assert payload["status"] == "done"
    assert payload["mode"] == "fast"
    assert payload["cwd"] == str(repo)
    assert payload["base"] == "main"
    assert payload["branch"] == "feature/show-status"
    assert payload["head"] == str(dict(before_state["identity"])["head"])[:7]
    assert (
        payload["merge_base"] == str(dict(before_state["identity"])["merge_base"])[:7]
    )
    assert payload["rounds"] == 1
    assert payload["review_brief"] == "unavailable"
    assert payload["design_conformance_context"] == "unavailable"
    assert "worktree" not in payload
    assert payload["current_head"] == before_state["identity"]["head"][:7]
    assert "Action" not in payload
    assert len(review_calls) == before_calls
    assert _cycle_payload(state_dir, public_id) == before_state


@pytest.mark.parametrize(
    ("stage", "ci"), [("decision-pending", "pending"), ("review-green", "pending"),
                      ("review-green", "passed"), ("aborted", "pending")],
)
def test_legacy_review_routes_to_linked_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stage: str,
    ci: str,
) -> None:
    from review_suite_core import review_branch_status

    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    base = _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "switch", "-c", "feature")
    head = _commit_file(repo, "app.txt", "feature\n", "feature")
    state = review.create_cycle(
        cwd=repo, base="main", branch="feature", head=head, merge_base=base,
        requested_mode="base", effective_mode="base", selection="stable",
        effective_selection="stable", review_brief="Check the feature.",
    )
    state.update(schema_version=1, stage=stage)
    del state["comments"]
    state["review_heads"]["last_reviewed_head"] = head
    state["validation"].update(review_green="passed", full_suite="passed", ci=ci)
    state = review.save_cycle(state_dir, state)
    public_id = state["public_id"]
    monkeypatch.setattr(review, "default_state_dir", lambda **_: state_dir)
    monkeypatch.setattr(review_branch_status, "default_state_dir", lambda: state_dir)
    calls = _stub_receipt_review(monkeypatch, "findings")

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["review.py", *args])
        code = review.main()
        output = capsys.readouterr()
        with capsys.disabled():
            print(f"\nreview.py {args!r} (exit {code})\n{output.out}{output.err}", end="")
        return code, output.out

    worker_code, worker = cli("--id", public_id)
    _, by_id = cli("--id", public_id, "--show-status")
    _, recorded = cli("--id", public_id, "--show-status", "--json")
    _, branch = cli("--status", "--cd", str(repo), "--base", "main")
    assert not calls
    if stage == "aborted":
        assert "--restart-brief" not in by_id + worker
        assert json.loads(recorded)["next_action"] == "none"
        assert public_id not in branch
        return
    if ci == "passed":
        assert (worker_code, worker.strip()) == (0, f"done: accepted {head[:7]}")
        assert json.loads(recorded)["accepted_head"] == head
        assert json.loads(recorded)["done"]
        assert "next_action: none" in by_id and "next_action: none" in branch
        _commit_file(repo, "app.txt", "follow-up\n", "new change after acceptance")
        worker_code, worker = cli("--id", public_id)
        assert (worker_code, worker.strip()) == (0, f"done: accepted {head[:7]}")
        _, branch = cli("--status", "--cd", str(repo), "--base", "main")
        assert "--restart-brief" not in branch
        _, recorded = cli("--id", public_id, "--show-status", "--json")
        assert json.loads(recorded)["accepted_head"] == head
        assert json.loads(recorded)["done"]
        return

    command = next(
        (line for line in worker.splitlines() if " --id " in line and "--restart-brief" in line),
        "",
    )
    if stage == "review-green":
        _commit_file(repo, "app.txt", "follow-up\n", "new change while CI is pending")
        scratch = repo / "scratch.txt"
        scratch.write_text("uncommitted\n", encoding="utf-8")
        _, dirty_branch = cli("--status", "--cd", str(repo), "--base", "main")
        scratch.unlink()
        _, clean_branch = cli("--status", "--cd", str(repo), "--base", "main")
        if command:
            _, flags = command.split(" --id ", 1)
            restart = ["--id", *shlex.split(flags)]
        else:
            # Exercise restart on the previous implementation even when its
            # worker output fails to advertise the command.
            restart = ["--id", public_id, "--restart-brief", "MARKDOWN", "--reason", "REASON"]
        restart[restart.index("MARKDOWN")] = state["review_brief"]
        restart[restart.index("REASON")] = "Resume this review after the workflow update."
        code, successor = cli(*restart)
        assert code == 0
        replacement_id = _cycle_payload(state_dir, public_id)["superseded_by"]["review"]
        assert replacement_id != public_id
        _, redirect = cli("--id", public_id, "--show-status")
        assert f"--id {replacement_id}" in redirect
        assert "--restart-brief" not in redirect
        assert f"review: {replacement_id}" in successor
        assert "#1 P1" in successor
        assert "Concrete regression." in successor
        assert f"reply --id {replacement_id}" in successor
        assert "next_action: commit_or_stash" in dirty_branch
        assert "--restart-brief" not in dirty_branch
        assert command and command in clean_branch

    assert worker_code == 0
    assert command and command in by_id and command in branch
    assert json.loads(recorded)["next_action"] == "restart_brief"


@pytest.mark.parametrize(
    ("reviewer_is_live", "expected_runtime"),
    [(True, "active"), (False, "collection_pending")],
)
def test_review_runtime_label(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reviewer_is_live: bool,
    expected_runtime: str,
) -> None:
    monkeypatch.setattr(
        review,
        "_load_output_round_payload",
        lambda *_args, **_kwargs: {"status": "running", "runs": [{"pid": 123}]},
    )
    monkeypatch.setattr(
        review,
        "round_has_live_reviewer_process",
        lambda payload: reviewer_is_live,
    )
    state = {
        "pending_action": {"kind": "collect-review-step", "round_id": "round-1"},
        "rounds": [{"round_id": "round-1"}],
    }

    assert review._review_runtime_label(state, state_dir=tmp_path) == expected_runtime


def test_show_status_requires_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    errors: list[str] = []
    monkeypatch.setattr(
        review, "emit_error", lambda message, **kwargs: errors.append(str(message)) or 2
    )
    monkeypatch.setattr(review, "default_state_dir", lambda **_kwargs: tmp_path / "state")
    monkeypatch.setattr(sys, "argv", ["review.py", "--show-status"])

    assert review.main() == 2
    assert errors[-1] == "--show-status requires --id"


def test_id_collects_running_round_without_spawning_duplicate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_review(
        monkeypatch, "phase_review-round-1", "phase_review-final"
    )
    resume_calls: list[dict[str, object]] = []
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/running-review")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    args = [
        "--mode",
        "base",
        "--cd",
        str(repo),
        "--base",
        "main",
        "--state-dir",
        str(state_dir),
    ]
    public_id = _prepare_review_step(monkeypatch, args)

    state = _cycle_payload(state_dir, public_id)
    round_id = str(state["rounds"][0]["round_id"])
    state["stage"] = "running"
    state["pending_action"] = {
        "kind": "collect-review-step",
        "round_id": round_id,
        "lane": "review_base",
        "step_index": 0,
        "step": "broad-discovery",
        "round_state_dir": "state/orchestrator/review-rounds",
    }
    state["rounds"][0]["status"] = "running"
    _write_cycle_payload(state_dir, public_id, state)

    def fake_resume(**kwargs: object) -> dict[str, object]:
        resume_calls.append(dict(kwargs))
        return _mock_receipts(
            {**kwargs, "review_scope": {"reviewed_head": state["identity"]["head"], "merge_base": state["identity"]["merge_base"]},
             "task_class": "base_review", "model": "gpt-5.5", "reasoning_effort": "medium"},
            round_id,
        )

    monkeypatch.setattr(orchestrator_runner, "resume_review_step", fake_resume)

    exit_code, payload = _run_review(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert payload["review"] == public_id
    assert [call["step_name"] for call in review_calls] == ["base-signoff", "final-signoff"]
    assert len(resume_calls) == 1
    assert resume_calls[0]["round_id"] == round_id
    saved = _cycle_payload(state_dir, public_id)
    assert saved["stage"] == "review-green"
    assert [item["round_id"] for item in saved["rounds"]] == [round_id, "phase_review-final"]
    assert saved["rounds"][0]["output_refs"] == [
        "rollout://phase_review-round-1/alpha"
    ]


@pytest.mark.parametrize("invocation_wsl", [False, True])
def test_restart_brief_supersedes_invalid_cycle_with_fresh_same_mode_ladder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invocation_wsl: bool,
) -> None:
    _use_compact_base_profile(monkeypatch, tmp_path / "state", include_deep=True)
    review_calls = _stub_review(monkeypatch, "old-round", "replacement-round")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/restart-brief")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    old_id = _prepare_review_step(
        monkeypatch,
        [
            "--mode",
            "deep",
            "--review-brief",
            "C:/tmp/brief.md",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    _run_review(
        monkeypatch,
        [
            "reply", "--id", old_id, "[]",
            "--focused-validation",
            "passed",
            "--full-suite",
            "passed",
            "--ci",
            "passed",
            "--state-dir",
            str(state_dir),
        ],
    )
    old_state = _cycle_payload(state_dir, old_id)
    assert old_state["stage"] == "created"
    assert old_state["validation"] == {
        "head": old_state["identity"]["head"],
        "review_green": "unknown",
        "focused": "passed",
        "full_suite": "passed",
        "ci": "passed",
    }
    old_rounds = deepcopy(old_state["rounds"])
    _git(repo, "checkout", "main")
    current_base = _commit_file(repo, "prerequisite.txt", "ready\n", "land prerequisite")
    _git(repo, "checkout", "feature/restart-brief")
    _git(repo, "merge", "--no-edit", "main")
    current_head = _git(repo, "rev-parse", "HEAD")
    replacement_brief = "# Goal\n\nReview the complete contract."

    exit_code, restarted = _run_review(
        monkeypatch,
        [
            "--id",
            old_id,
            "--restart-brief",
            replacement_brief,
            "--reason",
            "the frozen brief was a file path",
            *(["--wsl"] if invocation_wsl else []),
            "--state-dir",
            str(state_dir),
        ],
    )

    new_id = str(restarted["review"])
    assert exit_code == 0
    assert new_id != old_id
    assert len(review_calls) == 2
    assert review_calls[-1]["allow_unsafe_windows_wsl_fallback"] is invocation_wsl
    old_saved = _cycle_payload(state_dir, old_id)
    new_state = _cycle_payload(state_dir, new_id)
    assert old_saved["stage"] == "aborted"
    assert old_saved["review_brief"] == "C:/tmp/brief.md"
    assert old_saved["rounds"] == old_rounds
    assert old_saved["superseded_by"] == {
        "review": new_id,
        "cycle_key": new_state["cycle_key"],
        "mode": "deep",
        "reason": "the frozen brief was a file path",
        "kind": "review-brief-restart",
    }
    assert new_state["review_brief"] == replacement_brief
    assert new_state["mode"] == {"requested": "deep", "effective": "deep"}
    assert new_state["identity"]["head"] == current_head
    assert new_state["identity"]["merge_base"] == current_base
    assert new_state["validation"] == {
        "review_green": "unknown",
        "focused": "unknown",
        "full_suite": "unknown",
        "ci": "unknown",
    }
    assert not new_state.get("skip_deslop")
    assert new_state["comments"]["items"] == []
    assert new_state["convergence"]["accepted_findings_heads"] == []
    assert [item["round_id"] for item in new_state["rounds"]] == ["replacement-round"]
    assert new_state["restart"]["token"] == (
        f"{old_state['cycle_key']}:review-brief-restart"
    )
    assert new_state["restart"]["kind"] == "review-brief-restart"


def _assert_link_rejected(monkeypatch, capsys, argv, message):
    monkeypatch.setattr(sys, "argv", ["review.py", *argv])
    assert review.main() == 2
    assert message in capsys.readouterr().out


@pytest.mark.parametrize("skip_cleanup", [False, True])
def test_fast_review_can_restart_into_deep_without_becoming_a_restart_target(
    skip_cleanup: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    review_calls = _stub_review(monkeypatch, "fast-round-1", "deep-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir, include_deep=True)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/restart-fast")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "fast",
            *(["--skip-deslop"] if skip_cleanup else []),
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    old_id = str(created["review"])

    exit_code, restarted = _run_review(
        monkeypatch,
        [
            "--id",
            old_id,
            "--restart-mode",
            "deep",
            "--reason",
            "fast review needs deeper analysis",
            "--state-dir",
            str(state_dir),
        ],
    )

    new_id = str(restarted["review"])
    assert exit_code == 0
    assert new_id != old_id
    assert len(review_calls) == 2
    assert _cycle_payload(state_dir, old_id)["stage"] == "aborted"
    new_state = _cycle_payload(state_dir, new_id)
    assert new_state["mode"] == {"requested": "deep", "effective": "deep"}
    assert new_state["restart"]["from_mode"] == "fast"
    assert bool(new_state.get("skip_deslop")) is skip_cleanup

    restart_action = next(
        action
        for action in review.build_parser()._actions
        if action.dest == "restart_mode"
    )
    assert tuple(restart_action.choices) == ("base", "deep")


def test_restart_mode_requires_escalation_reason_and_stricter_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    public_id = str(created["review"])

    messages: list[str] = []
    monkeypatch.setattr(
        review,
        "emit_error",
        lambda message, **kwargs: messages.append(str(message)) or 2,
    )

    monkeypatch.setattr(
        sys, "argv", ["review.py", "--id", public_id, "--restart-mode", "deep"]
    )
    assert review.main() == 2
    assert messages[-1] == "--reason is required for --restart-mode"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review.py",
            "--id",
            public_id,
            "--restart-mode",
            "base",
            "--reason",
            "try downgrade",
        ],
    )
    assert review.main() == 2
    assert "--restart-mode must increase strictness" in messages[-1]


@pytest.mark.windows_cli
def test_restart_mode_rejects_dirty_worktree(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    public_id = str(created["review"])
    (repo / "app.txt").write_text("dirty\n", encoding="utf-8")

    messages: list[str] = []
    monkeypatch.setattr(
        review,
        "emit_error",
        lambda message, **kwargs: messages.append(str(message)) or 2,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review.py",
            "--id",
            public_id,
            "--restart-mode",
            "deep",
            "--reason",
            "rerun deeper",
        ],
    )

    assert review.main() == 2
    assert (
        messages[-1]
        == "cannot restart review cycle with a dirty worktree; commit or stash changes, then rerun"
    )
    assert "superseded_by" not in _cycle_payload(state_dir, public_id)
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1


def test_restart_mode_rejects_changed_head(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    public_id = str(created["review"])
    _commit_file(repo, "app.txt", "changed head\n", "change head")

    messages: list[str] = []
    monkeypatch.setattr(
        review,
        "emit_error",
        lambda message, **kwargs: messages.append(str(message)) or 2,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review.py",
            "--id",
            public_id,
            "--restart-mode",
            "deep",
            "--reason",
            "rerun deeper",
        ],
    )

    assert review.main() == 2
    assert (
        messages[-1]
        == "cannot restart review cycle after HEAD changed; start a new review instead"
    )
    assert "superseded_by" not in _cycle_payload(state_dir, public_id)
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1


def test_review_orchestrator_help_hides_internal_selection() -> None:
    help_text = review.build_parser().format_help()

    assert "--mode" in help_text
    assert "--restart-mode" in help_text
    assert "--selection" not in help_text
    assert "--state-dir" not in help_text


def test_review_step_output_is_not_reprinted_by_review_py(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    review_calls: list[dict[str, object]] = []

    def fake_run(**kwargs: object) -> dict[str, object]:
        review_calls.append(dict(kwargs))
        print("Output:\nalpha:\nReviewer body.")
        return _mock_receipts(kwargs, "phase_review-round-1", output="Reviewer body.")

    monkeypatch.setattr(orchestrator_runner, "run_review_step", fake_run)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "switch", "-c", "feature")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    exit_code, payload = _run_review(
        monkeypatch,
        [
            "--skip-deslop",
            "--mode",
            "fast",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "stage" not in payload
    assert captured.out.count("Output:") == 1
    assert "Reviewer body." in captured.out
    assert len(review_calls) == 1


def test_id_rejects_creation_context_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "default-state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    errors: list[tuple[str, dict[str, object]]] = []

    def fake_error(message: str, **kwargs: object) -> int:
        errors.append((message, dict(kwargs)))
        return 2

    monkeypatch.setattr(review, "emit_error", fake_error)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review.py",
            "--id",
            str(created["review"]),
            "--mode",
            "deep",
            "--cd",
            str(repo),
            "--base",
            "main",
        ],
    )

    exit_code = review.main()

    assert exit_code == 2
    assert len(errors) == 1
    message = errors[0][0]
    assert "--id already selects review context" in message
    assert "remove --mode;" in message
    assert "mode base" in message
    assert str(repo.resolve()) in message


def _start_fast_review(
    monkeypatch: pytest.MonkeyPatch, repo: Path, *extra: str
) -> tuple[int, dict[str, object]]:
    return _run_review(
        monkeypatch,
        [*extra, "--mode", "fast", "--skip-deslop", "--cd", str(repo), "--base", "main"],
    )


def _capture_errors(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    errors: list[str] = []
    monkeypatch.setattr(
        review, "emit_error", lambda message, **kwargs: errors.append(str(message)) or 2
    )
    return errors


def test_start_under_caller_id_creates_then_resumes_same_cycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "default-state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    # An automatic cycle for the same head must not be adopted by the caller id.
    _, automatic = _start_fast_review(monkeypatch, repo)
    calls_before = len(review_calls)

    exit_code, created = _start_fast_review(monkeypatch, repo, "--id", "rvw_caller0001")
    _, retried = _start_fast_review(monkeypatch, repo, "--id", "rvw_caller0001")

    assert exit_code == 0
    assert created["review"] == retried["review"] == "rvw_caller0001"
    assert automatic["review"] != "rvw_caller0001"
    assert len(review_calls) == calls_before + 1
    cycle = _cycle_payload(state_dir, "rvw_caller0001")
    assert cycle["public_id"] == "rvw_caller0001"
    assert dict(cycle["mode"])["requested"] == "fast"


@pytest.mark.windows_cli
def test_caller_id_bound_to_another_worktree_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    other = tmp_path / "other"
    for path in (repo, other):
        _init_repo(path)
        _commit_file(path, "app.txt", "base\n", "base")
    _start_fast_review(monkeypatch, repo, "--id", "rvw_caller0001")
    errors = _capture_errors(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        ["review.py", "--id", "rvw_caller0001", "--mode", "fast", "--skip-deslop",
         "--cd", str(other), "--base", "main"],
    )

    assert review.main() == 2
    assert errors == [
        f"review id rvw_caller0001 belongs to {repo.resolve()}, not "
        f"{other.resolve()}; use a new id for this worktree"
    ]


@pytest.mark.parametrize(
    "review_id", ["rvw_short", "rvw_UPPERCASE1", "review_abcdefgh", "rvw_" + "a" * 33]
)
def test_caller_id_shape_is_validated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, review_id: str
) -> None:
    review_calls = _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    errors = _capture_errors(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        ["review.py", "--id", review_id, "--mode", "fast", "--cd", str(repo)],
    )

    assert review.main() == 2
    assert errors == [f"review id {review_id!r} must match rvw_[a-z0-9]{{8,32}}"]
    assert review_calls == []


def test_show_status_json_by_id(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "default-state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/status-json")
    head = _commit_file(repo, "app.txt", "feature\n", "feature")
    _start_fast_review(monkeypatch, repo, "--id", "rvw_caller0001")
    before = _cycle_payload(state_dir, "rvw_caller0001")
    capsys.readouterr()
    monkeypatch.setattr(
        sys, "argv", ["review.py", "--id", "rvw_caller0001", "--show-status", "--json"]
    )

    assert review.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert {
        key: payload[key]
        for key in ("review", "status", "done", "next_action", "mode", "head", "base")
    } == {
        "review": "rvw_caller0001",
        "status": "done",
        "done": True,
        "next_action": "none",
        "mode": "fast",
        "head": head,
        "base": "main",
    }
    assert {"steps", "rounds", "round_history", "review_ladder"} <= set(payload)
    assert payload["base_interaction"]["status"] == "not_required"
    assert "Action" not in payload
    assert "superseded_by" not in payload
    assert "supersedes" not in payload
    assert _cycle_payload(state_dir, "rvw_caller0001") == before

    checkpoint = deepcopy(before)
    checkpoint["stage"] = "convergence_pause"
    checkpoint["convergence"] = {"status": "DECISION_REQUIRED", "reason": "budget"}
    orchestrator_store.cycle_path(state_dir, str(before["cycle_key"])).write_text(
        json.dumps(checkpoint), encoding="utf-8"
    )

    assert review.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["status"], payload["next_action"]) == (
        "convergence_pause",
        "caller_decision",
    )


@pytest.mark.windows_cli
def test_installed_status_reads_moved_cycle_without_running_subprocesses(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    home = tmp_path / "home"
    codex = home / ".codex"
    state_dir = codex / "state" / "review-suite"
    _init_repo(repo)
    base = _commit_file(repo, "app.py", "value = 1\n", "base")
    _git(repo, "checkout", "-b", "feature")
    head = _commit_file(repo, "app.py", "value = 2\n", "reviewed change")
    state = review.create_cycle(
        cwd=repo, base="main", branch="feature", head=head, merge_base=base,
        requested_mode="fast", effective_mode="fast", selection="auto", effective_selection="stable",
    )
    state = review.record_clean_decision(state, round_id="signoff", lane="review_base", reviewed_head=head)
    saved = orchestrator_store.save_cycle(state_dir, state)
    moved = _commit_file(repo, "app.py", "value = 3\n", "unreviewed follow-up")
    assert moved != head

    install = home / ".agents" / "skills" / "review-suite" / "plugins" / "review-suite"
    shutil.copytree(SCRIPT_DIR, install / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(SCRIPT_DIR.parent / ".codex-plugin", install / ".codex-plugin")
    launch_log = tmp_path / "launches.txt"
    (tmp_path / "sitecustomize.py").write_text(
        "import os, sys\n"
        "def log(event):\n"
        "    with open(os.environ['STATUS_LAUNCH_LOG'], 'a', encoding='utf-8') as out:\n"
        "        out.write(event + '\\n')\n"
        "log('python')\n"
        "def audit(event, args):\n"
        "    if event in ('os.exec', 'subprocess.Popen'):\n"
        "        log(event)\n"
        "sys.addaudithook(audit)\n",
        encoding="utf-8",
    )
    # A known id resolves even with the aggregate index unavailable.
    orchestrator_store.index_path(state_dir).unlink()
    argv = [sys.executable, str(install / "scripts" / "review.py"), "--id", saved["public_id"], "--show-status", "--json"]
    env = os.environ | {
        "HOME": str(home), "USERPROFILE": str(home),
        "CODEX_HOME": str(codex), "PYTHONPATH": str(tmp_path),
        "STATUS_LAUNCH_LOG": str(launch_log),
    }
    env.pop("REVIEW_SUITE_STATE_DIR", None)
    result = subprocess.run(
        argv, cwd=tmp_path, env=env,
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    assert launch_log.read_text(encoding="utf-8").splitlines() == ["python"]
    payload = json.loads(result.stdout)
    assert payload["status"] == "done"
    assert payload["done"] is True
    assert payload["next_action"] == "none"
    assert payload["reviewed_head"] == payload["accepted_head"] == payload["current_head"] == head
    assert payload["base_interaction"]["status"] == "not_required"
    assert orchestrator_store.load_cycle_by_key(state_dir, saved["cycle_key"]) == saved
    assert not (home / ".agents" / "state").exists()

    requested_cwd = (
        f"/mnt/{repo.drive[0].lower()}/{repo.relative_to(repo.anchor).as_posix()}"
        if os.name == "nt" else str(repo)
    )
    launch_log.write_text("", encoding="utf-8")
    from_cd = subprocess.run(
        [*argv, "--cd", requested_cwd], cwd=tmp_path, env=env,
        capture_output=True, text=True, encoding="utf-8",
    )
    assert from_cd.returncode == 0, from_cd.stdout + from_cd.stderr
    assert from_cd.stdout == result.stdout
    assert launch_log.read_text(encoding="utf-8").splitlines() == ["python"]


@pytest.mark.parametrize(
    ("args", "expected_out"),
    [
        (["--show-status", "--json"], "json"),
        (["--show-status"], "toon"),
        (["--show-findings"], "toon"),
    ],
)
def test_unknown_id_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    args: list[str],
    expected_out: str,
) -> None:
    review_calls = _stub_review(monkeypatch)
    errors = _capture_errors(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["review.py", "--id", "rvw_missing01", *args])

    assert review.main() == 2
    message = "unknown review cycle id: rvw_missing01"
    if expected_out == "json":
        assert json.loads(capsys.readouterr().out) == {
            "error": message,
            "status": "usage_error",
        }
        assert errors == []
    else:
        assert errors == [message]
    assert review_calls == []


def test_id_rejects_model_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, created = _run_review(
        monkeypatch,
        ["--mode", "fast", "--cd", str(repo), "--base", "main"],
    )
    errors: list[tuple[str, dict[str, object]]] = []

    def fake_error(message: str, **kwargs: object) -> int:
        errors.append((message, dict(kwargs)))
        return 2

    monkeypatch.setattr(review, "emit_error", fake_error)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review.py",
            "--id",
            str(created["review"]),
            "--model",
            "opencode-go/deepseek-v4.1-flash",
        ],
    )

    exit_code = review.main()

    assert exit_code == 2
    assert "remove --model" in errors[0][0]


def test_reject_model_override_on_existing_names_review() -> None:
    with pytest.raises(ValueError, match="frozen plan"):
        review._reject_model_override_on_existing(
            {"model": "gpt-6-astra"}, {"public_id": "rvw_example"}
        )

    review._reject_model_override_on_existing({}, {"public_id": "rvw_example"})


def test_status_rejects_model_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    errors: list[tuple[str, dict[str, object]]] = []

    def fake_error(message: str, **kwargs: object) -> int:
        errors.append((message, dict(kwargs)))
        return 2

    monkeypatch.setattr(review, "emit_error", fake_error)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review.py",
            "--status",
            "--model",
            "opencode-go/deepseek-v4.1-flash",
            "--cd",
            str(repo),
        ],
    )

    exit_code = review.main()

    assert exit_code == 2
    assert "--status cannot be combined" in errors[0][0]


def test_mode_rerun_allows_non_overlapping_merge_base_drift_without_rerunning_deslop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    review_calls = _stub_review(monkeypatch, "phase_review-round-1", output="[P1] Concrete regression.")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "README.md", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/base-drift")
    original_head = _commit_file(repo, "src/app.txt", "feature\n", "feature")

    public_id = _prepare_review_step(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )

    _git(repo, "checkout", "main")
    current_base = _commit_file(repo, "docs/notes.md", "main notes\n", "main moves")
    _git(repo, "checkout", "feature/base-drift")
    _git(repo, "rebase", "main")
    rebased_head = _git(repo, "rev-parse", "HEAD")
    assert rebased_head != original_head

    exit_code, resumed = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )

    assert exit_code == 0
    assert resumed["review"] == public_id
    assert [call["step_name"] for call in review_calls] == [
        "broad-discovery", "base-signoff", "deslop",
    ]
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["identity"]["head"] == rebased_head
    assert state["identity"]["merge_base"] == current_base
    assert state["rounds"][0]["reviewed_head"] == original_head
    assert state["rounds"][-1]["reviewed_head"] == rebased_head



def test_mode_rerun_after_non_equivalent_base_drift_starts_fresh_cycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_review(monkeypatch, "phase_review-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "README.md", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/base-drift-edit")
    _commit_file(repo, "src/app.txt", "feature\n", "feature")

    old_id = _prepare_review_step(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )

    _git(repo, "checkout", "main")
    _commit_file(repo, "docs/notes.md", "main notes\n", "main moves")
    _git(repo, "checkout", "feature/base-drift-edit")
    _git(repo, "rebase", "main")
    edited_head = _amend_file(repo, "src/app.txt", "feature\nedited before review\n")

    exit_code, fresh = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )

    assert exit_code == 0
    assert fresh["review"] != old_id
    state = _cycle_payload(state_dir, str(fresh["review"]))
    assert state["identity"]["head"] == edited_head
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 2


def test_mode_rerun_after_initial_review_commit_reuses_cycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    review_calls = _stub_review(
        monkeypatch, "phase_review-round-1", "phase_review-round-2", output="[P1] Concrete regression."
    )
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/deslop-new-commit")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    old_id = _prepare_review_step(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    new_head = _commit_file(repo, "app.txt", "feature\nnew work\n", "continue feature")

    exit_code, fresh = _run_review(
        monkeypatch,
        [
            "--mode",
            "base",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )

    assert exit_code == 0
    assert fresh["review"] == old_id
    state = _cycle_payload(state_dir, old_id)
    assert state["identity"]["head"] == new_head
    assert [call["step_name"] for call in review_calls] == [
        "broad-discovery", "base-signoff", "deslop",
    ]
    assert state["rounds"][-1]["reviewed_head"] == new_head
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1


@pytest.mark.windows_cli
def test_changed_pr_patch_reuses_id_and_reviews_only_delta(monkeypatch, tmp_path):
    calls = _stub_receipt_review(monkeypatch, "clean", "clean", "clean", "clean",
                                      round_ids=("first", "second", "delta", "delta2"))
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    _init_repo(repo)
    base = _commit_file(repo, "base.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature")
    original = _commit_file(repo, "app.txt", "feature\n", "feature")
    _, opened = _run_review(monkeypatch, ["--mode", "fast", "--cd", str(repo), "--base", "main", "--state-dir", str(state_dir)])
    review_id = opened["review"]
    for _ in range(3):
        _, result = _run_review(monkeypatch, ["--id", review_id])
        if result.get("done"):
            break
    assert result["done"]
    before = len(calls)
    changed = _commit_file(repo, "app.txt", "feature\nnew behavior\n", "change patch")
    _run_review(monkeypatch, ["--id", review_id])
    assert len(calls) == before + 1
    assert calls[-1]["review_scope"]["patch_delta"]["reviewed_head"] == original
    assert calls[-1]["review_scope"]["patch_delta"]["reviewed_base"] == base
    assert calls[-1]["review_scope"]["reviewed_head"] == changed
    state = _cycle_payload(state_dir, review_id)
    assert state["rounds"][0]["reviewed_head"] == original
    for _ in range(3):
        _, result = _run_review(monkeypatch, ["--id", review_id])
        if result.get("done"):
            break
    before = len(calls)
    _git(repo, "branch", "-f", "main", original)
    _run_review(monkeypatch, ["--id", review_id])
    assert _git(repo, "rev-parse", "HEAD") == changed
    assert len(calls) == before + 1
    assert calls[-1]["review_scope"]["patch_delta"]["reviewed_head"] == changed
    for _ in range(3):
        _, result = _run_review(monkeypatch, ["--id", review_id])
        if result.get("done"):
            break
    assert result["done"]
    state = _cycle_payload(state_dir, review_id)
    assert state["review_patch"]["reviewed_base"] == original
    assert state["review_patch_history"]


def _interaction_cycle(tmp_path: Path, *, shared_path: bool = True) -> tuple[Path, Path, str]:
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    _init_repo(repo)
    if not shared_path:
        _commit_file(repo, "other.py", "value = 2\n", "unrelated base file")
    base = _commit_file(
        repo, "app.py", "def a():\n    return 1\n\ndef b():\n    return 2\n", "base"
    )
    _git(repo, "checkout", "-b", "feature/interaction")
    head = _commit_file(
        repo, "app.py", "def a():\n    return 10\n\ndef b():\n    return 2\n", "feature"
    )
    state = review.create_cycle(
        cwd=repo,
        base="main",
        branch="feature/interaction",
        head=head,
        merge_base=base,
        requested_mode="fast",
        effective_mode="fast",
        selection="auto",
        effective_selection="stable",
    )
    state = review.record_clean_decision(
        state, round_id="original", lane="review_base", reviewed_head=head
    )
    state["stage"] = "review-green"
    state["validation"].update(full_suite="passed", ci="passed", head=head)
    state = orchestrator_store.save_cycle(state_dir, state)
    _git(repo, "checkout", "main")
    _commit_file(
        repo,
        "app.py" if shared_path else "other.py",
        "def a():\n    return 1\n\ndef b():\n    return 20\n" if shared_path else "value = 20\n",
        "base changes",
    )
    _git(repo, "checkout", "feature/interaction")
    _git(repo, "rebase", "main")
    return repo, state_dir, state["public_id"]


@pytest.mark.parametrize("move_during_save", [False, True])
def test_worker_completion_persists_equivalent_head(tmp_path, capsys, monkeypatch, move_during_save):
    repo, state_dir, public_id = _interaction_cycle(tmp_path, shared_path=False)
    head = _git(repo, "rev-parse", "HEAD")
    state = _cycle_payload(state_dir, public_id)
    # The last withdrawal has closed the conversation with the original
    # patch receipt and the new head already bound and validated.
    state = review._bind_live_head(state, review._current_cycle_identity_if_compatible(state))
    state["validation"].update(full_suite="passed", ci="passed", head=head)
    state = orchestrator_store.save_cycle(state_dir, state)
    assert not review.recorded_cycle_status(state, state_dir=state_dir)["done"]

    if move_during_save:
        def move_head(*args, **kwargs):
            _commit_file(repo, "app.py", "different patch\n", "change during PR mirror")

        monkeypatch.setattr(review.pr_comment, "sync_pr_comment", move_head)

    review._render_worker(state, state_dir=state_dir)

    output = capsys.readouterr().out.strip()
    if move_during_save:
        assert "done: accepted" not in output
    else:
        assert output == f"done: accepted {head[:7]}"
    saved = _cycle_payload(state_dir, public_id)
    recorded = review.recorded_cycle_status(saved, state_dir=state_dir)
    assert recorded["done"] and recorded["accepted_head"] == head


def test_pending_base_check_offers_continuation_after_rebase_undo(tmp_path, capsys, monkeypatch):
    repo, state_dir, public_id = _interaction_cycle(tmp_path)
    state = _cycle_payload(state_dir, public_id)
    head = _git(repo, "rev-parse", "HEAD")
    accepted = acceptance(state, head)
    state["base_interaction_pending"] = {
        "binding": {"head": head, "base": accepted["accepted_base"], "patch": accepted["patch"]},
        "stage": state["stage"],
        "pending_action": state["pending_action"],
        "review_heads": state["review_heads"],
    }
    orchestrator_store.save_cycle(state_dir, state)
    _git(repo, "reset", "--hard", state["identity"]["head"])
    monkeypatch.setattr(review_branch_status, "default_state_dir", lambda: state_dir)
    monkeypatch.setattr(sys, "argv", ["review.py", "--status", "--cd", str(repo), "--base", "main", "--json"])

    assert review.main() == 0

    status = json.loads(capsys.readouterr().out)
    assert not status["done"]
    assert status["next_action"] == "continue"


def test_equivalent_github_receipt_survives_return_to_original_head(monkeypatch, tmp_path):
    repo, state_dir, public_id = _interaction_cycle(tmp_path)
    state = _cycle_payload(state_dir, public_id)
    original = state["review_heads"]["last_reviewed_head"]
    _git(repo, "reset", "--hard", original)
    _git(repo, "commit", "--allow-empty", "-m", "equivalent GitHub head")
    github_head = _git(repo, "rev-parse", "HEAD")
    state["mode"]["effective"] = "base"
    state = review.record_github_result(state, result="clean", reviewed_head=github_head)
    _write_cycle_payload(state_dir, public_id, state)
    _git(repo, "reset", "--hard", original)
    code, status = _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])
    assert code == 0
    assert status["done"]
    final = _cycle_payload(state_dir, public_id)
    assert final["github_review"]["reviewed_head"] == github_head
    assert final["review_heads"]["last_reviewed_head"] == original


def test_base_interaction_override_reason_and_status(monkeypatch, tmp_path, capsys):
    _, state_dir, public_id = _interaction_cycle(tmp_path)
    args = [
        "--id",
        public_id,
        "--state-dir",
        str(state_dir),
        "--accept-base-interaction",
    ]
    monkeypatch.setattr(
        sys, "argv", ["review.py", *_without_state_dir_args(monkeypatch, args)]
    )
    assert review.main() != 0
    assert "requires --reason" in capsys.readouterr().out
    code, _ = _run_review(monkeypatch, [*args, "--reason", "Owner approved"])
    assert code == 0
    monkeypatch.setattr(
        sys, "argv", ["review.py", "--id", public_id, "--show-status", "--json"]
    )
    assert review.main() == 0
    status = json.loads(capsys.readouterr().out)
    assert status["base_interaction"]["status"] == "overridden"
    assert status["base_interaction"]["check"] is False
    assert status["base_interaction"]["override"]["reason"] == "Owner approved"


def _github_fallback_after_confirmation(
    repo: Path, state_dir: Path, waived_head: str, opening_head: str, final_head: str,
    *, validation_matches: bool,
) -> tuple[str, str]:
    base = _git(repo, "merge-base", "main", final_head)
    branch = _git(repo, "branch", "--show-current")

    def cycle(mode, head):
        return review.create_cycle(
            cwd=repo, base="main", branch=branch, head=head, merge_base=base,
            requested_mode=mode, cycle_token=mode,
        )

    fallback = cycle("deep", opening_head)
    fallback = review.record_clean_decision(
        fallback, round_id="discovery", lane="review_deep", reviewed_head=opening_head,
    )
    round_dir = state_dir / "review-rounds"
    record = fallback["rounds"][0]
    record.update(round_state_dir=str(round_dir), conversation_head=final_head, reviewed_base=base)
    write_round(round_dir, {
        "round_id": "discovery",
        "status": "completed",
        "review_scope": {"reviewed_head": opening_head},
    })
    fallback = review._bind_live_head(fallback, {"head": final_head, "merge_base": base})
    fallback = review._finish_findings(fallback, record)
    assert fallback["rounds"][0]["reviewed_head"] == final_head
    fallback["validation"].update(
        full_suite="passed", ci="passed", head=final_head if validation_matches else waived_head,
    )
    fallback = orchestrator_store.save_cycle(state_dir, fallback)

    source = review.record_clean_decision(
        cycle("fast", waived_head), round_id="source", lane="review_base",
    )
    source = review.record_github_result(
        source, result="waived", note=f"Approved deep fallback {fallback['public_id']}",
        reviewed_head=waived_head,
    )
    source = orchestrator_store.save_cycle(state_dir, source)
    return source["public_id"], fallback["public_id"]


@pytest.mark.parametrize("scenario", ["confirmed", "unrelated-opening", "stale-validation"])
def test_link_github_fallback_after_confirmation(monkeypatch, tmp_path, capsys, scenario):
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.py", "base\n", "base")
    _git(repo, "checkout", "-b", "feature")
    waived = _commit_file(repo, "app.py", "waived\n", "waived")
    unrelated = _amend_file(repo, "app.py", "unrelated\n")
    final = _amend_file(repo, "app.py", "confirmed\n")
    source_id, fallback_id = _github_fallback_after_confirmation(
        repo, state_dir, waived, unrelated if scenario == "unrelated-opening" else waived,
        final, validation_matches=scenario != "stale-validation",
    )
    monkeypatch.setattr(review, "default_state_dir", lambda **_: state_dir)
    monkeypatch.setattr(sys, "argv", [
        "review.py", "--id", source_id, "--cd", str(repo),
        "--link-github-fallback", fallback_id, "--reason", "Approved fallback passed",
    ])
    code = review.main()
    source = _cycle_payload(state_dir, source_id)
    if scenario == "confirmed":
        assert code == 0
        assert "status: linked" in capsys.readouterr().out
        assert source["superseded_by"]["review"] == fallback_id
    else:
        assert code == 2
        assert not source.get("superseded_by")
        error = (
            "the deep fallback must start on the head recorded in the GitHub waiver"
            if scenario == "unrelated-opening"
            else "the final deep review and validation must pass for the current head"
        )
        assert error in capsys.readouterr().out
