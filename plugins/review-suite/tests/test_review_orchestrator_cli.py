from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from copy import deepcopy
from hashlib import blake2s
from pathlib import Path, PureWindowsPath

import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import review_orchestrator as review
import review_suite_arena
import review_suite_local
from review_suite_core import orchestrator_runner, orchestrator_store
from review_suite_core.orchestrator_state import (
    mark_followup_review_pending,
    mark_review_step_pending,
    mark_review_step_running,
)
from review_suite_local import make_round_id, write_round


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

    def unexpected_cleanup(**kwargs: object) -> None:
        raise AssertionError(
            "Test must stub cleanup or create the cycle with --skip-deslop"
        )

    monkeypatch.setattr(
        orchestrator_runner, "run_deslop_subprocess", unexpected_cleanup
    )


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

    exit_code = review.main()

    assert len(emitted) == 1
    return exit_code, emitted[0]


def _run_review_after_cleanup(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> tuple[int, dict[str, object]]:
    result = _run_review(monkeypatch, args)
    if "--deslop-done" in str(result[1].get("Action", {}).get("cmd", "")):
        public_id = str(result[1]["review"])
        _run_review(monkeypatch, ["--id", public_id, "--deslop-done"])
        return _run_review(monkeypatch, ["--id", public_id])
    return result


def _assert_decision_action(action: object) -> dict[str, str]:
    payload = dict(action)  # type: ignore[arg-type]
    assert set(payload) == {"choices", "note"}
    assert payload["note"] == (
        "Classify the reviewer output, then record clean or findings."
    )
    choices = dict(payload["choices"])
    assert set(choices) == {"clean", "findings"}
    return choices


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


def _stub_deslop(monkeypatch: pytest.MonkeyPatch, *returncodes: int) -> list[list[str]]:
    calls: list[list[str]] = []
    codes = list(returncodes) or [0]

    def fake_run(*, command: list[str], cwd: Path) -> subprocess.CompletedProcess:
        calls.append(command)
        index = min(len(calls) - 1, len(codes) - 1)
        verdict = (
            "CONFORMS"
            if any(arg.startswith("--review-brief=") for arg in command)
            else "NOT_APPLICABLE"
        )
        return subprocess.CompletedProcess(
            command,
            codes[index],
            stdout=f"Conformance: {verdict}\nReview decision: clean\n",
            stderr="",
        )

    monkeypatch.setattr(orchestrator_runner, "run_deslop_subprocess", fake_run)
    return calls


def _review_discovery_config(config: dict[str, object]) -> dict[str, object]:
    return config


def _stub_review(
    monkeypatch: pytest.MonkeyPatch, *round_ids: str, output: str = "No findings."
) -> list[dict[str, object]]:
    load_config = review.load_config
    monkeypatch.setattr(
        review,
        "load_config",
        lambda state_dir: _review_discovery_config(deepcopy(load_config(state_dir))),
    )
    calls: list[dict[str, object]] = []
    ids = list(round_ids) or ["phase_review-round-1"]

    def fake_run(**kwargs: object) -> dict[str, object]:
        calls.append(dict(kwargs))
        round_id = ids[min(len(calls) - 1, len(ids) - 1)]
        scope = kwargs.get("review_scope")
        reviewed_head = str(
            scope.get("reviewed_head") if isinstance(scope, dict) else "head-1"
        )
        on_round_started = kwargs.get("on_round_started")
        if callable(on_round_started):
            on_round_started(
                {
                    "round_id": round_id,
                    "round_state_dir": "state/orchestrator/review-rounds",
                    "reviewed_head": reviewed_head,
                }
            )
        return {
            "round_id": round_id,
            "lane": "review_base",
            "kind": "review",
            "status": "completed",
            "blocked": False,
            "reviewed_head": reviewed_head,
            "output_refs": [f"rollout://{round_id}/alpha"],
            "runs": [
                {
                    "slot": "alpha",
                    "status": "completed",
                    "summary": output,
                    "ref": f"rollout://{round_id}/alpha",
                    "blocked": False,
                    "block": None,
                }
            ],
            "round_state_dir": "state/orchestrator/review-rounds",
        }

    monkeypatch.setattr(orchestrator_runner, "run_review_step", fake_run)
    return calls


def _stub_review_with_terminal(
    monkeypatch: pytest.MonkeyPatch,
    *commands: str,
    round_ids: tuple[str, ...] = ("phase_review-round-1", "phase_review-round-2"),
) -> list[dict[str, object]]:
    load_config = review.load_config
    monkeypatch.setattr(
        review,
        "load_config",
        lambda state_dir: _review_discovery_config(deepcopy(load_config(state_dir))),
    )
    calls: list[dict[str, object]] = []
    terminal_commands = list(commands) or ["clean"]

    def fake_run(**kwargs: object) -> dict[str, object]:
        calls.append(dict(kwargs))
        index = len(calls) - 1
        round_id = round_ids[min(index, len(round_ids) - 1)]
        command = terminal_commands[min(index, len(terminal_commands) - 1)]
        scope = kwargs.get("review_scope")
        reviewed_head = str(
            scope.get("reviewed_head") if isinstance(scope, dict) else "head-1"
        )
        output = (
            "No findings.\n\nReview result: clean"
            if command == "clean"
            else "P1: concrete regression.\n\nReview result: findings"
        )
        on_round_started = kwargs.get("on_round_started")
        if callable(on_round_started):
            on_round_started(
                {
                    "round_id": round_id,
                    "round_state_dir": "state/orchestrator/review-rounds",
                    "reviewed_head": reviewed_head,
                }
            )
        return {
            "round_id": round_id,
            "lane": "review_base",
            "kind": "review",
            "status": "completed",
            "blocked": False,
            "reviewed_head": reviewed_head,
            "output_refs": [f"rollout://{round_id}/alpha"],
            "runs": [
                {
                    "slot": "alpha",
                    "status": "completed",
                    "summary": output,
                    "reviewer_output": output,
                    "terminal_command": command,
                    "ref": f"rollout://{round_id}/alpha",
                    "blocked": False,
                    "block": None,
                }
            ],
            "round_state_dir": "state/orchestrator/review-rounds",
        }

    monkeypatch.setattr(orchestrator_runner, "run_review_step", fake_run)
    return calls


def _stub_followup(
    monkeypatch: pytest.MonkeyPatch, *round_ids: str, terminal_command: str | None = None
) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []
    ids = list(round_ids) or ["followup-round-1"]

    def fake_run(**kwargs: object) -> dict[str, object]:
        calls.append(dict(kwargs))
        round_id = ids[min(len(calls) - 1, len(ids) - 1)]
        scope = kwargs.get("review_scope")
        reviewed_head = str(
            scope.get("reviewed_head") if isinstance(scope, dict) else "head-2"
        )
        on_round_started = kwargs.get("on_round_started")
        if callable(on_round_started):
            on_round_started({"round_id": round_id, "reviewed_head": reviewed_head})
        return {
            "round_id": round_id,
            "lane": "review-followup",
            "kind": "followup",
            "status": "completed",
            "blocked": False,
            "reviewed_head": reviewed_head,
            "output_refs": [f"rollout://{round_id}/alpha"],
            "runs": [
                {
                    "slot": "alpha",
                    "status": "completed",
                    "summary": f"Review result: {terminal_command}" if terminal_command else "No findings.",
                    "terminal_command": terminal_command,
                    "ref": f"rollout://{round_id}/alpha",
                    "blocked": False,
                    "block": None,
                }
            ],
            "round_state_dir": "state/orchestrator/review-rounds",
        }

    monkeypatch.setattr(orchestrator_runner, "run_followup_review_step", fake_run)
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
    assert len(review_calls) == 1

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
    assert len(review_calls) == 1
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
    assert defaults["final_signoff_model"] == "gpt-6.2-astra-high"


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
    _stub_deslop(monkeypatch)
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
    _stub_deslop(monkeypatch)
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


def _assert_github_handoff(
    action: object, *, public_id: str, state_dir: Path, blocked_by: list[str]
) -> None:
    assert isinstance(action, dict)
    payload = dict(action)
    assert "kind" not in payload
    assert "lane" not in payload
    assert payload["after"] == "PR create/update"
    assert "github_review" not in payload
    assert "merge_ready" not in payload
    cmd = str(payload["cmd"])
    assert f"--id {public_id}" in cmd
    assert "--github-review" in cmd
    assert "--state-dir" not in cmd
    assert str(state_dir) not in cmd
    assert "--github-force" not in cmd
    for result_cmd in dict(payload["result"]).values():
        result_command = str(result_cmd)
        assert f"--id {public_id}" in result_command
        assert "--state-dir" not in result_command
        assert str(state_dir) not in result_command
    if blocked_by:
        assert payload["blocked_by"] == blocked_by
    else:
        assert "validation_ready" not in payload
        assert "blocked_by" not in payload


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
    assert "smallest repair that restores the contract" in prompt
    assert "=== BEGIN DIFF ===" not in prompt
    assert "manual_prompt_mode" not in dict(captured["review_scope"])
    assert dict(captured["round_payload"])["runs"][0]["service_tier"] == "flex"
    assert dict(captured["round_payload"])["task_class"] == task_class
    assert dict(captured["round_payload"])["public_task"] == lane
    assert result["reviewed_head"] == head
    assert result["output_refs"] == ["rollout://alpha"]
    assert banner_calls == [
        {"task_name": f"review 1/2 {step_name}", "round_id": result["round_id"]}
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
        "deslop": {"tracked": False, "status": "closed"},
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
        "deslop": {"tracked": False, "status": "closed"},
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
        "deslop": {"tracked": False, "status": "closed"},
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
        "deslop": {"tracked": False, "status": "closed"},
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
        "deslop": {"tracked": False, "status": "closed"},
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
        "deslop": {"tracked": False, "status": "closed"},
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


def test_decision_rejects_ungraded_arena_round(tmp_path: Path) -> None:
    state = {
        "public_id": "rvw_example",
        "stage": "decision-pending",
        "pending_action": {
            "kind": "decision",
            "round_id": "arena-round-1",
            "lane": "review_deep",
        },
        "identity": {"branch": "feature/arena"},
        "review_progress": {"next_step_index": 1, "completed_steps": []},
        "rounds": [
            {
                "round_id": "arena-round-1",
                "lane": "review_deep",
                "grading_required": True,
                "arena_round": True,
                "status": "completed",
                "reviewed_head": "head-1",
            }
        ],
    }

    with pytest.raises(ValueError, match="grade the arena round"):
        review._apply_decision(state, "clean", state_dir=tmp_path / "state")


def test_decision_rejects_blocked_review_round(tmp_path: Path) -> None:
    state = {
        "public_id": "rvw_example",
        "stage": "decision-pending",
        "pending_action": {
            "kind": "decision",
            "round_id": "blocked-round-1",
            "lane": "review_base",
        },
        "identity": {"branch": "feature/blocked"},
        "review_progress": {"next_step_index": 1, "completed_steps": []},
        "rounds": [
            {
                "round_id": "blocked-round-1",
                "lane": "review_base",
                "review_blocked": True,
                "status": "completed",
                "reviewed_head": "head-1",
                "runs": [
                    {
                        "slot": "alpha",
                        "review_status": "process_died",
                        "grade_blocked": True,
                    }
                ],
            }
        ],
    }

    with pytest.raises(ValueError, match="blocked review round"):
        review._apply_decision(state, "clean", state_dir=tmp_path / "state")


def test_id_retries_legacy_uninspected_followup_without_resetting_cycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "initial-round")
    followup_calls = _stub_followup(monkeypatch, "retry-round")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.py", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/recovery")
    _commit_file(repo, "app.py", "feature\n", "feature")
    _, created = _run_review(monkeypatch, [
        "--mode", "deep", "--cd", str(repo), "--base", "main", "--state-dir", str(state_dir),
        "--model", "claude::claude-opus-5-5", "--reasoning", "xhigh",
    ])
    public_id = str(created["review"])
    _run_review(monkeypatch, ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)])
    fix_head = _commit_file(repo, "app.py", "fixed\n", "fix")
    state = review.mark_fix_detected(_cycle_payload(state_dir, public_id), head=fix_head)
    state["identity"]["head"] = fix_head
    state = mark_followup_review_pending(
        state, round_id="blocked-followup", reviewed_head=fix_head, source_round_id="initial-round",
    )
    round_dir = state_dir / "orchestrator" / "review-rounds"
    state["rounds"][-1]["round_state_dir"] = str(round_dir)
    state["rounds"][-1]["review_blocked"] = False
    output = (
        "Review blocked: local Git commands failed to launch with `CreateDesktopW failed: 5`, "
        "so the diff could not be inspected. No findings were verified; correctness could not be established, "
        "not a demonstrated defect. Fix resolution and CI status remain unverified."
    )
    legacy_round = {
        "round_id": "blocked-followup", "status": "completed", "runs": [{
            "slot": "alpha", "review_status": "completed", "grade_blocked": False,
            "reviewer_output": output,
        }],
    }
    round_path = round_dir / "rounds" / "blocked-followup.json"
    round_path.parent.mkdir(parents=True, exist_ok=True)
    round_path.write_text(json.dumps(legacy_round), encoding="utf-8")
    original_bytes = round_path.read_bytes()
    _write_cycle_payload(state_dir, public_id, state)
    before = _cycle_payload(state_dir, public_id)

    with pytest.raises(ValueError, match="blocked review round"):
        review._apply_decision(before, "clean", state_dir=state_dir)
    assert review._auto_decision_command(before, state_dir=state_dir) is None
    _, status = _run_review(monkeypatch, ["--id", public_id, "--show-status", "--state-dir", str(state_dir)])
    assert "retry" in str(status["Action"]["note"])
    assert _cycle_payload(state_dir, public_id) == before
    code, resumed = _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])
    assert code == 0
    assert resumed["review"] == public_id
    assert _cycle_payload(state_dir, public_id)["stage"] == "followup-pending"
    assert followup_calls == []
    code, resumed = _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])
    assert code == 0
    after = _cycle_payload(state_dir, public_id)
    assert after["rounds"][:-1] == before["rounds"]
    assert after["decisions"] == before["decisions"]
    assert after["convergence"] == before["convergence"]
    assert after["review_progress"] == before["review_progress"]
    assert after["active_findings"]["round_id"] == "initial-round"
    assert after["pending_action"]["round_id"] == "retry-round"
    assert after["validation"]["review_green"] == "unknown"
    assert round_path.read_bytes() == original_bytes
    assert len(review_calls) == 1
    assert len(followup_calls) == 1
    assert followup_calls[0]["model"] == "claude::claude-opus-5-5"
    assert followup_calls[0]["reasoning_effort"] == "xhigh"


@pytest.mark.windows_cli
def test_create_resume_and_id_reprint_use_one_pending_action(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, git_commands: list[list[str]]
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    review_calls = _stub_review(
        monkeypatch, "phase_review-round-1", "phase_review-round-2"
    )
    repo = tmp_path / "repo"
    state_dir = tmp_path / "default-state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/review-shell")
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
    git_commands.clear()
    exit_code, payload = _run_review(monkeypatch, args)
    assert len(git_commands) <= 15, git_commands
    public_id = str(payload["review"])

    assert exit_code == 0
    assert public_id.startswith("rvw_")
    assert "stage" not in payload
    assert "mode" not in payload
    assert "selection" not in payload
    assert "grading" not in payload
    choices = _assert_decision_action(payload["Action"])
    assert f"--id {public_id}" in choices["clean"]
    assert "--state-dir" not in choices["clean"]
    assert str(state_dir) not in choices["clean"]
    assert "--decision clean" in choices["clean"]
    assert len(deslop_calls) == 0
    assert not (state_dir / "orchestrator" / "state_dirs.json").exists()
    state = _cycle_payload(state_dir, public_id)
    assert state["selection"] == {
        "requested": "auto",
        "effective": "stable",
        "reason": "auto_stable_profile",
    }
    assert "grading" not in state
    assert state["deslop"]["status"] == "tracked"
    assert len(state["rounds"]) == 1
    assert len(review_calls) == 1

    git_commands.clear()
    exit_code, resumed = _run_review(monkeypatch, args)
    assert len(git_commands) <= 7, git_commands
    assert exit_code == 0
    assert resumed["review"] == public_id
    assert "stage" not in resumed
    choices = _assert_decision_action(resumed["Action"])
    assert "--decision clean" in choices["clean"]
    assert "--decision findings" in choices["findings"]
    assert "--state-dir" not in choices["clean"]
    assert "--state-dir" not in choices["findings"]
    assert str(state_dir) not in choices["clean"]
    assert str(state_dir) not in choices["findings"]
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1
    state = _cycle_payload(state_dir, public_id)
    assert len(state["rounds"]) == 1
    assert state["rounds"][0]["round_id"] == "phase_review-round-1"
    assert state["rounds"][0]["lane"] == "review_base"
    assert state["rounds"][0]["review_status"] == "completed"
    assert state["rounds"][0]["output_refs"] == ["rollout://phase_review-round-1/alpha"]
    assert len(review_calls) == 1

    git_commands.clear()
    exit_code, by_id = _run_review(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    assert len(git_commands) <= 5, git_commands
    assert exit_code == 0
    assert by_id["review"] == public_id
    assert by_id["Action"] == resumed["Action"]
    assert len(_cycle_payload(state_dir, public_id)["rounds"]) == 1
    assert len(review_calls) == 1

    exit_code, first_clean = _run_review(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    assert exit_code == 0
    assert first_clean["review"] == public_id
    assert "stage" not in first_clean
    assert f"--id {public_id}" in str(first_clean["Action"]["cmd"])
    assert "--state-dir" not in str(first_clean["Action"]["cmd"])
    assert str(state_dir) not in str(first_clean["Action"]["cmd"])
    assert "--decision" not in str(first_clean["Action"]["cmd"])
    state = _cycle_payload(state_dir, public_id)
    assert state["pending_action"] == {
        "kind": "run-review-step",
        "step_index": 1,
        "step": "base-signoff",
    }
    assert state["review_progress"]["completed_steps"] == [
        {
            "index": 0,
            "name": "broad-discovery",
            "round_id": "phase_review-round-1",
            "lane": "review_base",
            "reviewed_head": state["rounds"][0]["reviewed_head"],
        }
    ]
    assert len(review_calls) == 1

    exit_code, second_step = _run_review(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    assert "--deslop-done" in second_step["Action"]["cmd"]
    _run_review(monkeypatch, ["--id", public_id, "--deslop-done"])
    exit_code, second_step = _run_review(monkeypatch, ["--id", public_id])
    assert exit_code == 0
    assert second_step["review"] == public_id
    assert "stage" not in second_step
    assert "--decision clean" in _assert_decision_action(second_step["Action"])["clean"]
    assert len(review_calls) == 2

    assert review_calls[0]["step_name"] == "broad-discovery"
    assert review_calls[0]["step_position"] == 1
    assert review_calls[0]["step_total"] == 2
    assert review_calls[1]["step_name"] == "base-signoff"
    assert review_calls[1]["step_position"] == 2
    assert review_calls[1]["step_total"] == 2
    state = _cycle_payload(state_dir, public_id)
    assert len(state["rounds"]) == 2
    assert state["rounds"][1]["round_id"] == "phase_review-round-2"

    exit_code, final_clean = _run_review(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    assert exit_code == 0
    assert "stage" not in final_clean
    _, closure = _run_review(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    assert closure["conformance"] == "NOT_APPLICABLE"
    _, final_clean = _run_review(monkeypatch, ["--id", public_id, "--deslop-done"])
    _assert_github_handoff(
        final_clean["Action"],
        public_id=public_id,
        state_dir=state_dir,
        blocked_by=["full_suite:unknown", "ci:unknown"],
    )
    state = _cycle_payload(state_dir, public_id)
    assert state["pending_action"] is None
    assert state["validation"]["review_green"] == "passed"
    assert [
        item["round_id"] for item in state["review_progress"]["completed_steps"]
    ] == [
        "phase_review-round-1",
        "phase_review-round-2",
    ]

    exit_code, pending_validation = _run_review(
        monkeypatch,
        [
            "--id",
            public_id,
            "--focused-validation",
            "passed",
            "--full-suite",
            "pending",
            "--ci",
            "pending",
            "--state-dir",
            str(state_dir),
        ],
    )
    assert exit_code == 0
    assert "stage" not in pending_validation
    _assert_github_handoff(
        pending_validation["Action"],
        public_id=public_id,
        state_dir=state_dir,
        blocked_by=["full_suite:pending", "ci:pending"],
    )
    state = _cycle_payload(state_dir, public_id)
    assert state["validation"]["focused"] == "passed"
    assert state["validation"]["full_suite"] == "pending"
    assert state["validation"]["ci"] == "pending"
    assert len(deslop_calls) == 1
    assert len(review_calls) == 2

    exit_code, validation_ready = _run_review(
        monkeypatch,
        [
            "--id",
            public_id,
            "--full-suite",
            "passed",
            "--ci",
            "waived",
            "--validation-note",
            "CI unavailable for this docs-only change",
            "--state-dir",
            str(state_dir),
        ],
    )
    assert exit_code == 0
    _assert_github_handoff(
        validation_ready["Action"],
        public_id=public_id,
        state_dir=state_dir,
        blocked_by=[],
    )
    state = _cycle_payload(state_dir, public_id)
    assert state["validation"]["full_suite"] == "passed"
    assert state["validation"]["ci"] == "waived"
    assert state["validation"]["note"] == "CI unavailable for this docs-only change"
    assert len(deslop_calls) == 1
    assert len(review_calls) == 2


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


def test_start_observes_head_moved_while_reviewer_runs(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    state_dir = tmp_path / "default-state"
    _init_repo(repo)
    _commit_file(repo, "app.py", "value = 1\n", "base")
    _git(repo, "checkout", "-b", "feature")
    reviewed = _commit_file(repo, "app.py", "value = 2\n", "feature")
    _stub_review_with_terminal(monkeypatch, "clean")
    complete_review = orchestrator_runner.run_review_step

    def move_checkout(**kwargs):
        result = complete_review(**kwargs)
        _commit_file(repo, "app.py", "value = 3\n", "concurrent edit")
        return result

    monkeypatch.setattr(orchestrator_runner, "run_review_step", move_checkout)
    code, payload = _run_review(
        monkeypatch, ["--mode", "fast", "--cd", str(repo), "--base", "main"]
    )
    assert code == 0
    assert payload["current_head"] == _git(repo, "rev-parse", "HEAD")
    assert payload["current_head"] != reviewed
    cycle = _cycle_payload(state_dir, payload["review"])
    assert cycle["rounds"][0]["reviewed_head"] == reviewed
    assert not payload["done"]


def test_new_cycle_defaults_to_base_without_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_deslop(monkeypatch)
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


def test_head_change_waits_for_failed_deslop_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    deslop_calls = _stub_deslop(monkeypatch, 9, 0)
    review_calls = _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/deslop-head-change")
    _commit_file(repo, "app.txt", "feature\n", "feature")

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
    fixed_head = _commit_file(repo, "app.txt", "feature\nfix\n", "fix review")

    _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])

    state = _cycle_payload(state_dir, public_id)
    assert state["deslop"]["status"] == "done"
    assert state["deslop"]["reviewed_head"] == fixed_head
    assert state["review_progress"]["completed_steps"] == []
    assert state["identity"]["head"] == fixed_head
    assert len(deslop_calls) == 2
    assert review_calls == []
    _run_review(monkeypatch, ["--id", public_id, "--deslop-done"])
    _run_review(monkeypatch, ["--id", public_id])
    assert review_calls[0]["review_scope"]["reviewed_head"] == fixed_head


@pytest.mark.parametrize("flag", ["--skip-deslop", "--no-deslop"])
def test_create_with_skip_deslop_runs_review_without_sidecar(
    flag: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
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
    assert len(deslop_calls) == 0
    assert len(review_calls) == 1
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["deslop"] == {"tracked": False, "status": "skipped", "source": "cli"}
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
    deslop_calls = _stub_deslop(monkeypatch)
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
    assert len(deslop_calls) == 0
    assert len(review_calls) == 2
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 2
    assert (
        _cycle_payload(state_dir, str(sidecar["review"]))["deslop"]["status"]
        == "tracked"
    )
    assert _cycle_payload(state_dir, str(skipped["review"]))["deslop"] == {
        "tracked": False,
        "status": "skipped",
        "source": "cli",
    }


def test_id_auto_records_structured_clean_and_runs_next_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_deslop(monkeypatch)
    review_calls = _stub_review_with_terminal(monkeypatch, "clean", "clean")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/auto-clean")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review_after_cleanup(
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
    state = _cycle_payload(state_dir, public_id)
    assert len(review_calls) == 1
    assert state["decisions"][0]["command"] == "clean"
    assert state["pending_action"] == {
        "kind": "run-review-step",
        "step_index": 1,
        "step": "base-signoff",
    }

    exit_code, final = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert len(review_calls) == 2
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _, final = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--deslop-done"]
    )
    _assert_github_handoff(
        final["Action"],
        public_id=public_id,
        state_dir=state_dir,
        blocked_by=["full_suite:unknown", "ci:unknown"],
    )
    state = _cycle_payload(state_dir, public_id)
    assert [item["command"] for item in state["decisions"]] == ["clean", "clean"]
    assert state["validation"]["review_green"] == "passed"


def test_id_classifies_structured_findings_before_fix_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_deslop(monkeypatch)
    review_calls = _stub_review_with_terminal(monkeypatch, "findings", "clean")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/auto-findings")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review_after_cleanup(
        monkeypatch,
        [
            "--mode",
            "base",
            "--review-brief",
            "# Goal\n\nKeep the implementation within the frozen contract.",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    public_id = str(created["review"])
    pending = _cycle_payload(state_dir, public_id)
    assert pending["stage"] == "decision-pending"
    assert pending["active_findings"] is None
    assert review.convergence_summary(pending)["accepted_findings_heads"] == 0

    exit_code, findings = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert "--contract-conflict <dimension>" in findings["Action"]["note"]
    assert "--fixes-validated" in str(findings["Action"]["choices"])
    state = _cycle_payload(state_dir, public_id)
    assert state["decisions"][0]["command"] == "findings"
    assert state["active_findings"]["status"] == "fix-pending"
    assert len(review_calls) == 1

    _commit_file(repo, "app.txt", "fixed\n", "fix findings")
    exit_code, clean = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert "--decision" not in str(clean["Action"]["cmd"])
    assert len(review_calls) == 2
    state = _cycle_payload(state_dir, public_id)
    assert [item["command"] for item in state["decisions"]] == ["findings", "clean"]
    assert state["pending_action"] is None
    assert state["validation"]["review_green"] == "passed"


def test_auto_decision_requires_terminal_command(tmp_path: Path) -> None:
    state = {
        "stage": "decision-pending",
        "pending_action": {
            "kind": "decision",
            "round_id": "round-1",
            "lane": "review_base",
        },
        "rounds": [
            {
                "round_id": "round-1",
                "lane": "review_base",
                "status": "decision-pending",
                "review_status": "completed",
                "runs": [
                    {
                        "slot": "alpha",
                        "status": "completed",
                        "reviewer_output": "Review decision: clean",
                    }
                ],
            }
        ],
    }

    assert review._auto_decision_command(state, state_dir=tmp_path / "state") is None


def test_auto_decision_rejects_blocked_terminal_round(tmp_path: Path) -> None:
    state = {
        "stage": "decision-pending",
        "pending_action": {
            "kind": "decision",
            "round_id": "round-1",
            "lane": "review_base",
        },
        "rounds": [
            {
                "round_id": "round-1",
                "lane": "review_base",
                "status": "decision-pending",
                "review_status": "completed",
                "runs": [
                    {
                        "slot": "alpha",
                        "status": "completed",
                        "terminal_command": "clean",
                        "blocked": True,
                    }
                ],
            }
        ],
    }

    assert review._auto_decision_command(state, state_dir=tmp_path / "state") is None


def test_auto_decision_waits_for_arena_grade(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    round_state_dir = state_dir / "orchestrator" / "review-rounds"
    write_round(
        round_state_dir,
        {
            "round_id": "arena-round-1",
            "status": "completed",
            "arena_round": True,
            "runs": [
                {
                    "slot": "alpha",
                    "review_status": "completed",
                    "terminal_command": "clean",
                    "grade_blocked": False,
                }
            ],
        },
    )
    state = {
        "stage": "decision-pending",
        "pending_action": {
            "kind": "decision",
            "round_id": "arena-round-1",
            "lane": "review_deep",
        },
        "rounds": [
            {
                "round_id": "arena-round-1",
                "lane": "review_deep",
                "status": "decision-pending",
                "review_status": "completed",
                "grading_required": True,
                "arena_round": True,
                "round_state_dir": str(round_state_dir),
            }
        ],
    }

    assert review._auto_decision_command(state, state_dir=state_dir) is None


def test_pending_ungraded_arena_amend_still_records_findings(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    round_state_dir = state_dir / "orchestrator" / "review-rounds"
    write_round(
        round_state_dir,
        {
            "round_id": "arena-round-1",
            "status": "completed",
            "arena_round": True,
            "runs": [
                {
                    "slot": "alpha",
                    "review_status": "completed",
                    "reviewer_output": "P1 finding.",
                    "grade_blocked": False,
                }
            ],
        },
    )
    state = {
        "stage": "decision-pending",
        "pending_action": {
            "kind": "decision",
            "round_id": "arena-round-1",
            "lane": "review_deep",
        },
        "review_heads": {},
        "rounds": [
            {
                "round_id": "arena-round-1",
                "lane": "review_deep",
                "status": "decision-pending",
                "reviewed_head": "head-1",
                "review_status": "completed",
                "grading_required": True,
                "arena_round": True,
                "round_state_dir": str(round_state_dir),
            }
        ],
        "decisions": [],
        "active_findings": None,
    }

    fixed = review._auto_record_pending_decision_fix(
        state, current_head_value="head-2", state_dir=state_dir
    )

    assert fixed["decisions"][0]["command"] == "findings"
    assert fixed["decisions"][0]["reviewed_head"] == "head-1"
    assert fixed["review_heads"]["last_fix_head"] == "head-2"
    assert fixed["decisions"][0]["source"] == "head-change-inference"


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("changed_path", ["tests/test_app.py", "app.py"])
@pytest.mark.parametrize("mode", ["fast", "base"])
def test_changed_head_does_not_turn_completed_clean_output_into_findings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, structured: bool, changed_path: str, mode: str,
) -> None:
    _stub_deslop(monkeypatch)
    calls = _stub_review(monkeypatch, "clean-round", "new-head-round")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.py", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/clean-head-change")
    reviewed = _commit_file(repo, "app.py", "feature\n", "feature")
    _, opened = _run_review_after_cleanup(monkeypatch, ["--mode", mode, "--cd", str(repo), "--base", "main", "--state-dir", str(state_dir)])
    public_id = opened["review"]
    round_state_dir = state_dir / "orchestrator" / "review-rounds"
    write_round(round_state_dir, {
        "round_id": "clean-round", "status": "completed",
        "review_scope": {"reviewed_head": reviewed},
        "runs": [{"review_status": "completed", "reviewer_output": "No findings. The fix is complete.",
                  "terminal_command": "clean" if structured else None}],
    })
    current = _commit_file(repo, changed_path, "changed\n", "change after clean review")
    _, result = _run_review(monkeypatch, ["--id", public_id, "--decision", "clean"])
    saved = _cycle_payload(state_dir, public_id)
    assert not saved["convergence"]["accepted_findings_heads"]
    assert saved["decisions"][-1]["command"] == "clean"
    if changed_path.startswith("tests/"):
        assert len(calls) == 1
        assert saved["review_heads"]["last_reviewed_head"] == current
        if mode == "base":
            assert result["done"] is False
            assert saved["validation"]["ci"] == "unknown"
            _run_review(monkeypatch, ["--id", public_id, "--focused-validation", "passed", "--full-suite", "passed", "--ci", "passed"])
            _, handed_off = _run_review(monkeypatch, ["--id", public_id, "--github-result", "clean"])
            assert handed_off["done"] is True
            assert len(calls) == 1
        else:
            assert result["done"] is True
    else:
        assert result["status"] == "decision_not_pending"
        assert saved["stage"] == "created"
        assert saved["validation"]["review_green"] == "unknown"
        _run_review(monkeypatch, ["--id", public_id])
        assert len(calls) == 2
        assert calls[-1]["review_scope"]["reviewed_head"] == current


def _legacy_clean_followup_checkpoint(tmp_path: Path) -> tuple[Path, Path, dict, dict]:
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    _init_repo(repo)
    base = _commit_file(repo, "app.py", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/recovery")
    first = _commit_file(repo, "app.py", "first\n", "first")
    source_head = _commit_file(repo, "app.py", "second\n", "second")
    state = review.create_cycle(cwd=repo, base="main", branch="feature/recovery", head=source_head,
                                merge_base=base, requested_mode="deep", effective_mode="deep",
                                selection="auto", effective_selection="stable", review_brief="Frozen contract")
    state["review_plan"] = {"steps": [{"kind": "review", "name": f"review-{i}", "lane": "review_base"} for i in range(4)]}
    for index, head in enumerate((base, first)):
        state = review.record_findings_decision(state, round_id=f"prior-{index}", lane="review_base",
                                               reviewed_head=head, reviewed_tree=_git(repo, "rev-parse", f"{head}^{{tree}}"))
        state = review.record_followup_clean(state, round_id=f"prior-clean-{index}", reviewed_head=source_head)
    state = mark_review_step_pending(state, round_id="source", lane="review_base", step_index=2,
                                           step_name="review-2", reviewed_head=source_head)
    state = review.record_findings_decision(state, round_id="source", lane="review_base", reviewed_head=source_head,
                                           reviewed_tree=_git(repo, "rev-parse", f"{source_head}^{{tree}}"))
    state = review.record_convergence_decision(state, decision="CONTINUE")
    reviewed = _commit_file(repo, "app.py", "fixed\n", "fix")
    state = review.mark_fix_detected(state, head=reviewed)
    state = mark_followup_review_pending(state, round_id="clean-followup", reviewed_head=reviewed, source_round_id="source")
    payload = {"round_id": "clean-followup", "status": "completed",
               "review_scope": {"reviewed_head": reviewed, "source_round_id": "source"},
               "runs": [{"review_status": "completed", "reviewer_output": "No findings. The fix is complete."}]}
    write_round(state_dir / "orchestrator" / "review-rounds", payload)
    state = review.record_followup_findings(state, round_id="clean-followup", reviewed_head=reviewed,
                                           reviewed_tree=_git(repo, "rev-parse", f"{reviewed}^{{tree}}"))
    state = review.record_convergence_decision(state, decision="REPLAN")
    head = _commit_file(repo, "tests/test_app.py", "assert True\n", "test-only consolidation")
    state["identity"]["head"] = head
    state["review_heads"]["head"] = head
    state = review.save_cycle(state_dir, state)
    return repo, state_dir, state, payload


@pytest.mark.parametrize("final_step", [False, True])
def test_explicit_clean_correction_retains_history_and_remaining_gates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, final_step: bool,
) -> None:
    _, state_dir, before, _ = _legacy_clean_followup_checkpoint(tmp_path)
    if final_step:
        before["review_plan"]["steps"].pop()
        before["deslop"] = {"status": "closed", "tracked": False,
                            "reviewed_head": before["active_findings"]["reviewed_head"]}
        before = review.save_cycle(state_dir, before)
    args = ["--id", before["public_id"], "--decision", "clean", "--reason",
            "Caller confirms head-change inference; test-only changes preserve behavior and relevant tests passed",
            "--state-dir", str(state_dir)]
    code, result = _run_review(monkeypatch, args)
    assert code == 0
    saved = _cycle_payload(state_dir, before["public_id"])
    _, status = _run_review(monkeypatch, ["--id", before["public_id"], "--show-status"])
    assert status["round_history"][-1]["outcome"] == "clean"
    for key in ("rounds", "decisions", "review_brief", "deslop", "github_review"):
        assert saved.get(key) == before.get(key)
    assert saved["convergence"]["accepted_findings_heads"] == before["convergence"]["accepted_findings_heads"]
    assert saved["convergence"]["decisions"] == before["convergence"]["decisions"]
    assert saved["convergence"]["continue_used"] is True
    assert review.convergence_summary(saved)["accepted_findings_heads"] == 3
    assert saved["active_findings"] is None
    assert saved["stage"] == ("review-green" if final_step else "created")
    assert saved["review_progress"]["next_step_index"] == 3
    assert saved["validation"] == {"focused": "unknown", "full_suite": "unknown", "ci": "unknown",
                                    "review_green": "passed" if final_step else "unknown"}
    correction = saved["decision_corrections"][0]
    assert correction["reason"] == args[5]
    assert correction["head"] == before["identity"]["head"]
    assert correction["reviewed_head"] == before["active_findings"]["reviewed_head"]
    assert len(correction["verdict_digest"]) == 64
    assert result["done"] is False
    assert _run_review(monkeypatch, args)[0] == 0
    assert _cycle_payload(state_dir, before["public_id"]) == saved
    if final_step:
        _run_review(monkeypatch, ["--id", before["public_id"], "--focused-validation", "passed", "--full-suite", "passed", "--ci", "passed"])
        _, handed_off = _run_review(monkeypatch, ["--id", before["public_id"], "--github-result", "clean"])
        final = _cycle_payload(state_dir, before["public_id"])
        assert final["github_review"]["status"] == "clean"
        assert final["github_review"]["reviewed_head"] == before["identity"]["head"]
        assert handed_off["done"] is True


@pytest.mark.parametrize("failure", ["findings", "contradiction", "caller", "production", "branch", "base", "contract", "later-round", "running", "reslice"])
def test_clean_correction_rejects_unproven_or_changed_review(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str,
) -> None:
    repo, state_dir, before, payload = _legacy_clean_followup_checkpoint(tmp_path)
    if failure in {"findings", "contradiction"}:
        payload["runs"][0]["reviewer_output"] = "[P1] Real defect." if failure == "findings" else "No findings.\n[P1] Real defect."
        write_round(state_dir / "orchestrator" / "review-rounds", payload)
    elif failure == "caller":
        before["decisions"][-1]["source"] = "caller"
    elif failure == "production":
        _commit_file(repo, "app.py", "changed behavior\n", "production change")
    elif failure == "branch":
        _git(repo, "checkout", "-b", "different")
    elif failure == "base":
        _git(repo, "branch", "-f", "main", "HEAD")
    elif failure == "contract":
        before["convergence"].update(reason="contract_conflict", conflict="scope")
    elif failure == "later-round":
        before["rounds"].append({"round_id": "later", "lane": "review_base"})
    elif failure == "running":
        write_round(state_dir / "orchestrator" / "review-rounds", {
            "round_id": "live", "review_scope": {"source_round_id": "source"}, "runs": [{"pid": os.getpid()}],
        })
    elif failure == "reslice":
        before["convergence"]["decision"] = "RESLICE"
    before = review.save_cycle(state_dir, before)
    errors = []
    monkeypatch.setattr(review, "emit_error", lambda message, **kwargs: errors.append(str(message)) or 2)
    monkeypatch.setattr(review, "default_state_dir", lambda **_kwargs: state_dir)
    monkeypatch.setattr(sys, "argv", ["review.py", "--id", before["public_id"], "--decision", "clean", "--reason", "Explicit caller attestation"])
    assert review.main() == 2
    assert errors
    assert _cycle_payload(state_dir, before["public_id"]) == before


def _automatic_findings_cycle(
    tmp_path: Path,
    *,
    prior_count: int = 0,
    final_step: bool = False,
    followup: bool = False,
    pending: bool = False,
) -> tuple[Path, Path, dict, dict]:
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    _init_repo(repo)
    base = _commit_file(repo, "app.py", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/disagreement")
    head = _commit_file(repo, "app.py", "feature\n", "feature")
    state = review.create_cycle(
        cwd=repo,
        base="main",
        branch="feature/disagreement",
        head=head,
        merge_base=base,
        requested_mode="deep",
        effective_mode="deep",
        selection="auto",
        effective_selection="stable",
        review_brief="Frozen contract",
    )
    for index in range(prior_count):
        state = review.record_findings_decision(
            state,
            round_id=f"prior-{index}",
            lane="review_base",
            reviewed_head=head,
            reviewed_tree=_git(repo, "rev-parse", f"{head}^{{tree}}"),
        )
        state["decisions"][-1]["source"] = "caller"
        if index == 2:
            state = review.record_convergence_decision(state, decision="CONTINUE")
        head = _commit_file(repo, "app.py", f"fix {index}\n", "fix")
        state["identity"]["head"] = head
        state = review.record_followup_clean(
            state, round_id=f"prior-clean-{index}", reviewed_head=head
        )
    state["review_plan"] = {
        "steps": [
            {"kind": "review", "name": f"signoff-{i}", "lane": "review_base"}
            for i in range(1 if final_step else 2)
        ]
    }
    state = mark_review_step_pending(
        state,
        round_id="automatic",
        lane="review_base",
        step_index=0,
        step_name="signoff-0",
        reviewed_head=head,
    )
    if followup:
        state = review.record_findings_decision(
            state,
            round_id="automatic",
            lane="review_base",
            reviewed_head=head,
            reviewed_tree=_git(repo, "rev-parse", f"{head}^{{tree}}"),
        )
        state["decisions"][-1]["source"] = "caller"
        head = _commit_file(repo, "app.py", "followup fix\n", "fix")
        state["identity"]["head"] = head
        state = review.mark_fix_detected(state, head=head)
        state = mark_followup_review_pending(
            state,
            round_id="automatic-followup",
            reviewed_head=head,
            source_round_id="automatic",
        )
    # A prior clean signoff at this head must not be mistaken for accepted findings.
    state["decisions"].append(
        {
            "round_id": "precision-clean",
            "lane": "review_base",
            "command": "clean",
            "reviewed_head": head,
        }
    )
    round_id = "automatic-followup" if followup else "automatic"
    payload = {
        "round_id": round_id,
        "status": "completed",
        "review_scope": {"reviewed_head": head},
        "runs": [
            {
                "review_status": "completed",
                "reviewer_output": "[P2] Assumes a nonexistent product rule.",
                "terminal_command": "findings",
            },
            {
                "review_status": "completed",
                "reviewer_output": "No findings.",
                "terminal_command": "clean",
            },
        ],
    }
    if followup:
        payload["review_scope"]["source_round_id"] = "automatic"
    write_round(state_dir / "orchestrator" / "review-rounds", payload)
    if not pending:
        # Reproduce findings accepted automatically by older launchers.
        state = review._apply_decision_to_ready_state(state, "findings", state_dir=state_dir)
        state["decisions"][-1]["source"] = "automatic"
    state["deslop"] = {"status": "closed", "tracked": False, "reviewed_head": head}
    state["validation"].update(focused="passed", full_suite="pending", ci="pending")
    state = review.save_cycle(state_dir, state)
    return repo, state_dir, state, payload


@pytest.mark.parametrize("descendant", ["tests/test_fixture.py", "docs/usage.md", "app.py"])
def test_pending_caller_disposition_precedes_automatic_findings_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, descendant: str
) -> None:
    repo, state_dir, before, payload = _automatic_findings_cycle(
        tmp_path, prior_count=2, pending=True
    )
    monkeypatch.setattr(review, "emit_error", lambda message, **kwargs: review.emit_toon({"error": message}) or 2)
    code, _ = _run_review(monkeypatch, ["--id", before["public_id"], "--decision", "clean", "--state-dir", str(state_dir)])
    assert code == 2
    assert _cycle_payload(state_dir, before["public_id"]) == before
    (repo / Path(descendant).parent).mkdir(exist_ok=True)
    head = _commit_file(repo, descendant, "changed\n", "fixture correction")
    monkeypatch.setattr(review, "emit_error", lambda message, **kwargs: review.emit_toon({"error": message}) or 2)
    if descendant != "app.py":
        code, status = _run_review(monkeypatch, ["--id", before["public_id"], "--state-dir", str(state_dir)])
        assert code == 0
        paused = _cycle_payload(state_dir, before["public_id"])
        assert paused["stage"] == "decision-pending"
        assert paused["convergence"] == before["convergence"]
        assert "--reason" in status["Action"]["choices"]["clean"]
    code, _ = _run_review(monkeypatch, [
        "--id", before["public_id"], "--decision", "clean", "--reason",
        "Cited rule does not exist; descendant preserves coverage; owning checks passed",
        "--state-dir", str(state_dir),
    ])
    saved = _cycle_payload(state_dir, before["public_id"])
    if descendant == "app.py":
        assert code == 2
        assert saved == before
        return
    assert code == 0
    assert saved["convergence"] == before["convergence"]
    assert saved["rounds"][-1]["reviewed_head"] == payload["review_scope"]["reviewed_head"]
    assert saved["decisions"][-1]["source"] == "caller"
    assert saved["decisions"][-1]["head"] == head
    assert len(saved["decisions"][-1]["verdict_digest"]) == 64
    assert saved["active_findings"] is None
    assert saved["stage"] == "created"
    assert saved["review_progress"]["next_step_index"] == 1
    assert saved["github_review"] == before["github_review"]
    assert saved["validation"]["ci"] == "unknown"


@pytest.mark.parametrize(
    "prior_count,final_step,legacy,followup",
    [
        (0, False, False, False),
        (2, False, True, False),
        (3, True, True, False),
        (0, True, False, True),
    ],
)
def test_reasoned_caller_disagreement_preserves_audit_budget_and_remaining_gates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    prior_count: int,
    final_step: bool,
    legacy: bool,
    followup: bool,
) -> None:
    _, state_dir, before, payload = _automatic_findings_cycle(
        tmp_path, prior_count=prior_count, final_step=final_step, followup=followup
    )
    assert before["decisions"][-1]["source"] == "automatic"
    if legacy:
        del before["decisions"][-1]["source"]
        before = review.save_cycle(state_dir, before)
    output_path = (
        review.rounds_dir(state_dir / "orchestrator" / "review-rounds")
        / f"{payload['round_id']}.json"
    )
    original_output = output_path.read_bytes()
    args = [
        "--id",
        before["public_id"],
        "--decision",
        "clean",
        "--reason",
        "Caller rejects automatic finding: the cited product rule does not exist",
        "--state-dir",
        str(state_dir),
    ]
    code, result = _run_review(monkeypatch, args)
    assert code == 0
    saved = _cycle_payload(state_dir, before["public_id"])
    for key in (
        "rounds",
        "decisions",
        "review_brief",
        "deslop",
        "github_review",
        "identity",
    ):
        assert saved.get(key) == before.get(key)
    assert (
        saved["convergence"]["accepted_findings_heads"]
        == before["convergence"]["accepted_findings_heads"]
    )
    assert saved["convergence"]["decisions"] == before["convergence"]["decisions"]
    assert (
        saved["convergence"]["continue_used"] == before["convergence"]["continue_used"]
    )
    assert review.convergence_summary(saved)[
        "accepted_findings_heads"
    ] == prior_count + int(followup)
    assert saved["active_findings"] is None
    assert saved["stage"] == ("review-green" if final_step else "created")
    assert saved["review_progress"]["next_step_index"] == 1
    assert saved["validation"] == before["validation"] | {
        "review_green": "passed" if final_step else "unknown"
    }
    disposition = saved["finding_dispositions"][0]
    _, status = _run_review(monkeypatch, ["--id", before["public_id"], "--show-status"])
    assert status["round_history"][-1]["outcome"] == "clean"
    assert disposition["reason"] == args[5]
    assert disposition["original_decision"] == before["decisions"][-1]
    assert disposition["reviewed_head"] == before["identity"]["head"]
    assert len(disposition["verdict_digest"]) == 64
    assert output_path.read_bytes() == original_output
    assert result["done"] is False
    assert _run_review(monkeypatch, args)[0] == 0
    assert _cycle_payload(state_dir, before["public_id"]) == saved
    if final_step:
        _run_review(
            monkeypatch,
            ["--id", before["public_id"], "--full-suite", "passed", "--ci", "passed"],
        )
        _, handed_off = _run_review(
            monkeypatch, ["--id", before["public_id"], "--github-result", "clean"]
        )
        assert handed_off["done"] is True
    if prior_count == 3:
        with pytest.raises(ValueError, match="CONTINUE is available once"):
            saved["convergence"]["status"] = "DECISION_REQUIRED"
            review.record_convergence_decision(saved, decision="CONTINUE")


@pytest.mark.parametrize(
    "failure",
    [
        "head",
        "dirty",
        "branch",
        "base",
        "caller",
        "inference",
        "older-schema",
        "later-round",
        "earlier-findings",
        "same-tree",
        "tree",
        "incomplete",
        "missing-output",
        "unstructured",
        "blocked",
        "running",
        "running-followup",
        "later-followup",
        "ungraded",
        "contract",
        "continue",
        "replan",
        "reslice",
        "no-reason",
    ],
)
def test_caller_disagreement_rejects_stale_uninspected_or_consumed_decisions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: str,
) -> None:
    repo, state_dir, before, payload = _automatic_findings_cycle(
        tmp_path, prior_count=0 if failure == "contract" else 2
    )
    if failure == "head":
        _commit_file(repo, "app.py", "later\n", "later work")
    elif failure == "dirty":
        (repo / "app.py").write_text("dirty\n")
    elif failure == "branch":
        _git(repo, "checkout", "-b", "other")
    elif failure == "base":
        _git(repo, "branch", "-f", "main", "HEAD")
    elif failure in {"caller", "inference"}:
        before["decisions"][-1]["source"] = (
            "caller" if failure == "caller" else "head-change-inference"
        )
    elif failure == "older-schema":
        before["schema_version"] = 0
    elif failure == "later-round":
        before["rounds"].append({"round_id": "later", "lane": "review_base"})
    elif failure == "earlier-findings":
        before["decisions"][-2]["command"] = "findings"
    elif failure == "same-tree":
        before["convergence"]["accepted_findings_heads"][0]["tree"] = before[
            "convergence"
        ]["accepted_findings_heads"][-1]["tree"]
    elif failure == "tree":
        before["convergence"]["accepted_findings_heads"][-1]["tree"] = "different-tree"
    elif failure == "incomplete":
        payload["runs"][0]["review_status"] = "running"
    elif failure == "missing-output":
        payload["runs"][0]["reviewer_output"] = ""
    elif failure == "unstructured":
        del payload["runs"][0]["terminal_command"]
    elif failure == "blocked":
        payload["review_blocked"] = True
    elif failure == "running":
        before["rounds"][0]["runs"] = [{"pid": os.getpid()}]
    elif failure in {"running-followup", "later-followup"}:
        write_round(
            state_dir / "orchestrator" / "review-rounds",
            {
                "round_id": "live",
                "review_scope": {"source_round_id": "automatic"},
                "status": "running" if failure == "running-followup" else "completed",
                "runs": [{"pid": os.getpid()}]
                if failure == "running-followup"
                else payload["runs"],
            },
        )
    elif failure == "ungraded":
        payload.update(grading_required=True, grade_status="pending")
        before["rounds"][-1].update(
            arena_round=True, grading_required=True, needs_grade=True
        )
    elif failure == "contract":
        before = review.record_contract_conflict(before, conflict="scope")
    elif failure in {"continue", "replan", "reslice"}:
        before = review.record_convergence_decision(before, decision=failure.upper())
    write_round(state_dir / "orchestrator" / "review-rounds", payload)
    before = review.save_cycle(state_dir, before)
    errors = []
    monkeypatch.setattr(
        review, "emit_error", lambda message, **kwargs: errors.append(str(message)) or 2
    )
    args = [
        "--id",
        before["public_id"],
        "--decision",
        "clean",
        "--state-dir",
        str(state_dir),
    ]
    if failure != "no-reason":
        args += ["--reason", "Caller rejects automatically classified finding"]
    if failure == "no-reason":
        assert _run_review(monkeypatch, args)[1]["status"] == "decision_not_pending"
    else:
        monkeypatch.setattr(
            sys, "argv", ["review.py", *_without_state_dir_args(monkeypatch, args)]
        )
        assert review.main() == 2
        assert errors
    assert _cycle_payload(state_dir, before["public_id"]) == before


@pytest.mark.windows_cli
def test_wsl_flag_persists_to_orchestrated_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "phase_review-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/wsl-review")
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
        "--wsl",
    ]
    exit_code, payload = _run_review(monkeypatch, args)
    public_id = str(payload["review"])

    assert exit_code == 0
    assert len(deslop_calls) == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["runtime"] == {"allow_unsafe_windows_wsl_fallback": True}

    _run_review(monkeypatch, ["--id", public_id, "--deslop-done"])
    exit_code, _resumed = _run_review(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert review_calls[0]["allow_unsafe_windows_wsl_fallback"] is True

    _run_review(monkeypatch, ["--id", public_id, "--decision", "clean"])
    _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])
    assert "--wsl" in deslop_calls[0]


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


def test_id_show_findings_prefers_open_cleanup_then_latest_review_without_running(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _stub_deslop(monkeypatch)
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
    _, created = _run_review_after_cleanup(monkeypatch, args)
    public_id = str(created["review"])
    _run_review_after_cleanup(monkeypatch, args)
    state = _cycle_payload(state_dir, public_id)
    round_id = str(state["rounds"][0]["round_id"])
    round_state_dir = state_dir / "orchestrator" / "review-rounds"
    state["rounds"][0]["round_state_dir"] = str(round_state_dir)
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
        round_state_dir,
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

    state["deslop"].update(
        tracked=True, status="done", findings="Closure recovered finding"
    )
    _write_cycle_payload(state_dir, public_id, state)
    assert review.main() == 0
    captured = capsys.readouterr()
    assert "Closure recovered finding" in captured.out
    assert "Alpha recovered finding" not in captured.out
    state["deslop"].update(tracked=False, status="closed")
    _write_cycle_payload(state_dir, public_id, state)
    assert review.main() == 0
    captured = capsys.readouterr()
    assert "Alpha recovered finding" in captured.out
    assert "Closure recovered finding" not in captured.out
    assert (
        _cycle_payload(state_dir, public_id)["deslop"]["findings"]
        == "Closure recovered finding"
    )
    assert len(review_calls) == before_calls


def test_id_show_status_reports_cycle_without_advancing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_review(monkeypatch, "phase_review-round-1")

    def fail_deslop(*, command: list[str], cwd: Path) -> subprocess.CompletedProcess:
        raise AssertionError("show-status fixture must not run deslop")

    _stub_deslop(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/show-status")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review_after_cleanup(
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
    monkeypatch.setattr(orchestrator_runner, "run_deslop_subprocess", fail_deslop)
    before_state = _cycle_payload(state_dir, public_id)
    before_calls = len(review_calls)
    (repo / "scratch.txt").write_text("dirty\n", encoding="utf-8")

    exit_code, payload = _run_review(
        monkeypatch, ["--id", public_id, "--show-status", "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert payload["review"] == public_id
    assert payload["status"] == "decision-pending"
    assert payload["mode"] == "fast"
    assert payload["cwd"] == str(repo)
    assert payload["base"] == "main"
    assert payload["branch"] == "feature/show-status"
    assert payload["head"] == str(dict(before_state["identity"])["head"])[:12]
    assert (
        payload["merge_base"] == str(dict(before_state["identity"])["merge_base"])[:12]
    )
    assert payload["rounds"] == 1
    assert payload["deslop"] == "skipped"
    assert payload["review_brief"] == "unavailable"
    assert payload["design_conformance_context"] == "unavailable"
    assert "worktree" not in payload
    assert payload["current_head"] == before_state["identity"]["head"]
    assert payload["Action"] == created["Action"]
    assert len(review_calls) == before_calls
    assert _cycle_payload(state_dir, public_id) == before_state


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
    _stub_deslop(monkeypatch)
    review_calls = _stub_review(
        monkeypatch, "phase_review-round-1", "phase_review-round-duplicate"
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
    _, created = _run_review_after_cleanup(monkeypatch, args)
    public_id = str(created["review"])
    _run_review_after_cleanup(monkeypatch, args)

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
        return {
            "round_id": round_id,
            "lane": "review_base",
            "kind": "review",
            "status": "completed",
            "blocked": False,
            "reviewed_head": state["rounds"][0]["reviewed_head"],
            "output_refs": ["rollout://phase_review-round-1/resumed"],
            "runs": [
                {
                    "slot": "alpha",
                    "status": "completed",
                    "summary": "No findings.",
                    "ref": "rollout://phase_review-round-1/resumed",
                    "blocked": False,
                    "block": None,
                }
            ],
            "round_state_dir": "state/orchestrator/review-rounds",
        }

    monkeypatch.setattr(orchestrator_runner, "resume_review_step", fake_resume)

    exit_code, payload = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert payload["review"] == public_id
    assert len(review_calls) == 1
    assert len(resume_calls) == 1
    assert resume_calls[0]["round_id"] == round_id
    saved = _cycle_payload(state_dir, public_id)
    assert saved["stage"] == "decision-pending"
    assert saved["pending_action"]["kind"] == "decision"
    assert [item["round_id"] for item in saved["rounds"]] == [round_id]
    assert saved["rounds"][0]["output_refs"] == [
        "rollout://phase_review-round-1/resumed"
    ]


def test_restart_mode_supersedes_cycle_and_starts_fresh_deep_ladder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "normal-round-1", "deep-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir, include_deep=True)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/restart-deep")
    _commit_file(repo, "app.txt", "feature\n", "feature")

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
            "--wsl",
        ],
    )
    old_id = str(created["review"])
    _run_review(monkeypatch, ["--id", old_id, "--state-dir", str(state_dir)])

    exit_code, restarted = _run_review(
        monkeypatch,
        [
            "--id",
            old_id,
            "--restart-mode",
            "deep",
            "--reason",
            "review round budget exhausted",
            "--state-dir",
            str(state_dir),
        ],
    )

    new_id = str(restarted["review"])
    assert exit_code == 0
    assert new_id != old_id
    assert f"--id {new_id}" in _assert_decision_action(restarted["Action"])["clean"]
    assert len(review_calls) == 2
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 2

    old_state = _cycle_payload(state_dir, old_id)
    new_state = _cycle_payload(state_dir, new_id)
    assert old_state["stage"] == "aborted"
    assert old_state["recovery"]["status"] == "aborted"
    assert old_state["superseded_by"] == {
        "review": new_id,
        "cycle_key": new_state["cycle_key"],
        "mode": "deep",
        "reason": "review round budget exhausted",
        "kind": "mode-restart",
    }
    assert new_state["mode"] == {"requested": "deep", "effective": "deep"}
    assert new_state["identity"] == old_state["identity"]
    assert new_state["runtime"] == {"allow_unsafe_windows_wsl_fallback": True}
    assert new_state["cycle_key"] != old_state["cycle_key"]
    assert new_state["restart"]["token"] == f"{old_state['cycle_key']}:deep"
    assert new_state["restart"]["supersedes"] == old_id
    assert new_state["restart"]["supersedes_cycle_key"] == old_state["cycle_key"]
    assert new_state["restart"]["from_mode"] == "base"
    for cycle_id, link, target in (
        (old_id, "superseded_by", new_id),
        (new_id, "supersedes", old_id),
    ):
        output: list[str] = []
        monkeypatch.setattr(review, "write_text", output.append)
        monkeypatch.setattr(sys, "argv", [
            "review.py", "--id", cycle_id,
            "--show-status", "--json",
        ])
        assert review.main() == 0
        status = json.loads(output[-1])
        assert status[link] == {"review": target}
        assert status["branch"] == "feature/restart-deep"
        assert "Action" not in status
    assert _cycle_payload(state_dir, old_id) == old_state
    assert _cycle_payload(state_dir, new_id) == new_state
    assert review._is_successor_cycle(new_state) is True
    assert review._successor_needs_locked_resume(new_state) is False
    assert [step["name"] for step in new_state["review_plan"]["steps"]] == [
        "broad-discovery",
        "base-signoff",
        "deep-discovery",
        "deep-signoff",
    ]

    messages: list[str] = []
    monkeypatch.setattr(
        review,
        "emit_error",
        lambda message, **kwargs: messages.append(str(message)) or 2,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["review.py", "--id", old_id, "--new-cycle"],
    )
    assert review.main() == 2
    assert "unrecognized arguments: --new-cycle" in messages[-1]

    old_state_without_redirect = dict(old_state)
    old_state_without_redirect.pop("superseded_by")
    _write_cycle_payload(state_dir, old_id, old_state_without_redirect)
    _, retry = _run_review(
        monkeypatch,
        [
            "--id",
            old_id,
            "--restart-mode",
            "deep",
            "--reason",
            "retry after partial write",
            "--state-dir",
            str(state_dir),
        ],
    )
    assert retry["review"] == new_id
    assert len(deslop_calls) == 0
    assert len(review_calls) == 2

    _, old_reprint = _run_review(
        monkeypatch, ["--id", old_id, "--state-dir", str(state_dir)]
    )
    assert f"--id {new_id}" in str(old_reprint["Action"]["cmd"])
    assert "superseded" in str(old_reprint["Action"]["note"])

    _, deep_review = _run_review(
        monkeypatch, ["--id", new_id, "--state-dir", str(state_dir)]
    )
    assert len(review_calls) == 2
    assert review_calls[1]["step_name"] == "broad-discovery"
    assert review_calls[1]["allow_unsafe_windows_wsl_fallback"] is True
    assert review_calls[1]["step_position"] == 1
    assert review_calls[1]["step_total"] == 4


@pytest.mark.parametrize("invocation_wsl", [False, True])
def test_restart_brief_supersedes_invalid_cycle_with_fresh_same_mode_ladder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invocation_wsl: bool,
) -> None:
    _stub_deslop(monkeypatch)
    _use_compact_base_profile(monkeypatch, tmp_path / "state", include_deep=True)
    review_calls = _stub_review(monkeypatch, "old-round", "replacement-round")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/restart-brief")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review(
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
    old_id = str(created["review"])
    _run_review(
        monkeypatch,
        [
            "--id",
            old_id,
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
    assert old_state["stage"] == "decision-pending"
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
    assert new_state["deslop"] == {"tracked": True, "status": "tracked"}
    assert new_state["decisions"] == []
    assert new_state["convergence"]["accepted_findings_heads"] == []
    assert [item["round_id"] for item in new_state["rounds"]] == ["replacement-round"]
    assert new_state["restart"]["token"] == (
        f"{old_state['cycle_key']}:review-brief-restart"
    )
    assert new_state["restart"]["kind"] == "review-brief-restart"


def test_restart_brief_cannot_reset_accepted_findings(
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
            "--skip-deslop",
            "--mode",
            "fast",
            "--review-brief",
            "Mistaken brief",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    public_id = str(created["review"])
    _run_review(
        monkeypatch,
        [
            "--id",
            public_id,
            "--decision",
            "findings",
            "--state-dir",
            str(state_dir),
        ],
    )
    before = _cycle_payload(state_dir, public_id)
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
            "--id",
            public_id,
            "--restart-brief",
            "Replacement brief",
            "--reason",
            "replace input",
        ],
    )

    assert review.main() == 2
    assert "cannot replace review brief at this checkpoint" in errors[-1]
    assert "--contract-conflict <dimension>" in errors[-1]
    assert _cycle_payload(state_dir, public_id) == before
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1


@pytest.mark.parametrize(
    ("decision", "lineage", "findings_count", "error"),
    [
        ("reslice", "forward", 3, None),
        ("reslice", "forward", 1, None),
        ("reslice", "unchanged", 3, None),
        ("reslice", "rewound-base", 3, "merge-base must descend"),
        ("reslice", "rewritten-head", 3, "head must descend"),
        ("replan", "forward", 4, None),
        ("replan", "rewound-base", 3, "merge-base must descend"),
    ],
)
def test_decided_convergence_brief_restart_requires_compatible_lineage(
    monkeypatch, tmp_path: Path, capsys, decision, lineage, findings_count, error,
) -> None:
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    monkeypatch.setenv("REVIEW_SUITE_STATE_DIR", str(state_dir))
    deslop_calls = _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "base-round", "deep-round", "finding-1", "successor-round")
    followup_calls = _stub_followup(monkeypatch, "finding-2", "finding-3", "finding-4")
    _init_repo(repo)
    initial = _commit_file(repo, "initial.txt", "initial\n", "initial")
    _commit_file(repo, "api.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/reslice")
    _commit_file(repo, "api.txt", "landed split API\n", "independent API change")
    _commit_file(repo, "feature.txt", "feature\n", "feature")
    _, opened = _run_review(monkeypatch, [
        "--mode", "deep", "--no-arena", "--review-brief", "Original scope",
        "--cd", str(repo), "--base", "main", "--state-dir", str(state_dir),
    ])
    old_id = str(opened["review"])
    args = ["--id", old_id]
    _run_review(monkeypatch, [*args, "--decision", "clean"])
    _run_review(monkeypatch, args)
    _run_review(monkeypatch, [*args, "--decision", "clean"])
    _run_review_after_cleanup(monkeypatch, args)
    for index in range(findings_count):
        _run_review(monkeypatch, [*args, "--decision", "findings"])
        if index < findings_count - 1:
            if index == 2:
                _run_review(monkeypatch, [*args, "--convergence-decision", "continue"])
            _commit_file(repo, "feature.txt", f"fix {index}\n", f"fix {index}")
            _run_review_after_cleanup(monkeypatch, args)
    if findings_count == 1:
        _run_review(monkeypatch, [*args, "--contract-conflict", "scope"])
    _run_review(monkeypatch, [*args, "--focused-validation", "passed", "--full-suite", "passed", "--ci", "passed"])
    _, decided = _run_review(monkeypatch, [*args, "--convergence-decision", decision])
    before = _cycle_payload(state_dir, old_id)
    assert before["convergence"]["status"] == "DECIDED"
    assert before["convergence"]["decision"] == decision.upper()
    assert len(before["convergence"]["accepted_findings_heads"]) == findings_count
    assert before["convergence"]["continue_used"] == (findings_count == 4)
    assert before["deslop"]["status"] == "closed"
    assert len(deslop_calls) == 1
    assert len(review_calls) == 3
    assert len(followup_calls) == findings_count - 1

    if lineage == "forward":
        _git(repo, "checkout", "main")
        _commit_file(repo, "api.txt", "landed split API\n", "land split API")
        _git(repo, "checkout", "feature/reslice")
        _git(repo, "merge", "--no-edit", "main")
        _commit_file(repo, "feature.txt", "remaining feature\n", "narrow remaining change")
        assert _git(repo, "diff", "--name-only", "main...HEAD") == "feature.txt"
    elif lineage == "rewound-base":
        _git(repo, "branch", "-f", "main", initial)
    elif lineage == "rewritten-head":
        _git(repo, "reset", "--hard", "main")
        _commit_file(repo, "feature.txt", "replacement\n", "rewrite feature")

    _, recorded = _run_review(monkeypatch, [*args, "--show-status"])
    status_args = ["--status", "--cd", str(repo), "--base", "main"]
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["review.py", *status_args])
    assert review.main() == 0
    branch_status = capsys.readouterr().out
    for show_args in ([*args, "--show-status"], status_args):
        monkeypatch.setattr(sys, "argv", ["review.py", *show_args, "--json"])
        assert review.main() == 0
        status = json.loads(capsys.readouterr().out)
        assert status["status"] == decision
        assert status["next_action"] == "restart_brief"
        assert status["done"] is False
    assert _cycle_payload(state_dir, old_id) == before

    monkeypatch.setattr(review, "emit_error", lambda message, **kwargs: review.emit_toon({"error": message}) or 2)
    restart = [*args, "--restart-brief", "Remaining scope", "--reason", "Caller approved split"]
    exit_code, restarted = _run_review(monkeypatch, restart)
    if error:
        assert exit_code == 2
        assert error in restarted["error"]
        assert _cycle_payload(state_dir, old_id) == before
        assert len(review_calls) == 3
        assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1
    else:
        assert exit_code == 0, restarted
        new_id = str(restarted["review"])
        archived = _cycle_payload(state_dir, old_id)
        successor = _cycle_payload(state_dir, new_id)
        for key in ("identity", "review_brief", "rounds", "decisions", "active_findings", "validation", "convergence", "deslop"):
            assert archived[key] == before[key]
        assert archived["stage"] == "aborted"
        assert archived["superseded_by"]["review"] == new_id
        assert successor["restart"]["supersedes"] == old_id
        assert successor["mode"] == before["mode"]
        assert successor["identity"]["head"] == _git(repo, "rev-parse", "HEAD")
        assert successor["identity"]["merge_base"] == _git(repo, "merge-base", "main", "HEAD")
        assert successor["review_heads"]["merge_base"] == successor["identity"]["merge_base"]
        assert review_calls[-1]["review_scope"]["reviewed_head"] == successor["identity"]["head"]
        assert review_calls[-1]["review_scope"]["merge_base"] == successor["identity"]["merge_base"]
        assert restarted["done"] is False
        assert successor["review_brief"] == "Remaining scope"
        assert successor["validation"] == dict.fromkeys(("review_green", "focused", "full_suite", "ci"), "unknown")
        assert successor["deslop"] == {"tracked": True, "status": "tracked"}
        assert successor["convergence"]["accepted_findings_heads"] == []
        assert successor["decisions"] == []
        assert successor["active_findings"] is None
        assert [item["round_id"] for item in successor["rounds"]] == ["successor-round"]
        assert len(review_calls) == 4
        assert len(deslop_calls) == 1

        code, _ = _run_review(monkeypatch, restart)
        assert code == 2
        assert _cycle_payload(state_dir, old_id) == archived
        assert _cycle_payload(state_dir, new_id) == successor
        assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 2
        _, old_status = _run_review(monkeypatch, [*args, "--show-status"])
        assert f"--id {new_id}" in old_status["Action"]["cmd"]
        assert "--restart-brief" not in old_status["Action"]["cmd"]
        monkeypatch.setattr(sys, "argv", ["review.py", *args, "--show-status", "--json"])
        assert review.main() == 0
        old_status = json.loads(capsys.readouterr().out)
        assert old_status["next_action"] == "none"
        assert old_status["status"] == decision
        assert old_status["superseded_by"] == {"review": new_id}
        assert old_status["done"] is False

    for status in (decided, recorded):
        assert status["next_action"] == "restart_brief"
        assert f"--id {old_id} --restart-brief" in status["Action"]["cmd"]
    assert f"--id {old_id} --restart-brief" in branch_status


@pytest.mark.parametrize(
    "checkpoint",
    [
        "fix",
        "followup",
        pytest.param("abandoned", marks=pytest.mark.windows_cli),
        "conflict",
        "replan",
        "between-steps",
    ],
)
def test_approved_contract_replan_preserves_findings_and_starts_fresh_successor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    checkpoint: str,
) -> None:
    _use_compact_base_profile(monkeypatch, tmp_path / "state", include_deep=True)
    review_calls = _stub_review(monkeypatch, "old-round", "new-round")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/contract-replan")
    _commit_file(repo, "app.txt", "feature\n", "feature")
    _, created = _run_review(
        monkeypatch,
        [
            "--skip-deslop",
            "--mode",
            "deep",
            "--review-brief",
            "Original contract",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    old_id = str(created["review"])
    _run_review(monkeypatch, ["--id", old_id, "--decision", "findings"])
    _git(repo, "checkout", "main")
    current_base = _commit_file(repo, "prerequisite.txt", "ready\n", "land prerequisite")
    _git(repo, "checkout", "feature/contract-replan")
    _git(repo, "merge", "--no-edit", "main")
    head = _commit_file(repo, "app.txt", "approved contract\n", "approved product change")
    before = _cycle_payload(state_dir, old_id)
    if checkpoint in {"conflict", "replan"}:
        before = review.record_contract_conflict(before, conflict="acceptance")
        if checkpoint == "replan":
            before = review.record_convergence_decision(before, decision="REPLAN")
        review.save_cycle(state_dir, before)
    elif checkpoint == "between-steps":
        before = review.record_fixes_validated(before, head=head, note="focused checks passed")
        review.save_cycle(state_dir, before)
        assert before["stage"] == "created"
        assert before["active_findings"] is None
    elif checkpoint in {"followup", "abandoned"}:
        before = review.mark_fix_detected(before, head=head)
        review.save_cycle(state_dir, before)
        assert before["stage"] == "followup-pending"
        if checkpoint == "abandoned":
            child = subprocess.Popen([sys.executable, "-c", "pass"])
            child.wait(timeout=10)
            before["pending_action"]["wrapper_pid"] = child.pid
            review.save_cycle(state_dir, before)
    reason = (
        "User approved changed acceptance; old findings target the obsolete contract"
    )
    restart_argv = [
        "review.py",
        "--id",
        old_id,
        "--restart-brief",
        "Approved contract",
    ]
    argv = [
        *restart_argv,
        "--contract-conflict",
        "acceptance",
        "--reason",
        reason,
    ]
    errors: list[str] = []
    monkeypatch.setattr(
        review, "emit_error", lambda message, **kwargs: errors.append(str(message)) or 2
    )

    monkeypatch.setattr(sys, "argv", argv[:-2])
    assert review.main() == 2
    assert "--reason is required" in errors[-1]
    assert _cycle_payload(state_dir, old_id) == before

    round_state_dir = state_dir / "orchestrator" / "review-rounds"
    if checkpoint == "between-steps":
        monkeypatch.setattr(sys, "argv", [*restart_argv, "--reason", reason])
        assert review.main() == 2
        assert "cannot replace review brief at this checkpoint" in errors[-1]
        assert _cycle_payload(state_dir, old_id) == before

        running_signoff = {"round_id": "old-round", "runs": [{"slot": "alpha", "pid": os.getpid()}]}
        write_round(round_state_dir, running_signoff)
        monkeypatch.setattr(sys, "argv", argv)
        assert review.main() == 2
        assert "cannot replan while a reviewer is running" in errors[-1]
        assert _cycle_payload(state_dir, old_id) == before
        running_signoff["runs"][0]["review_status"] = "completed"
        write_round(round_state_dir, running_signoff)

    # A still-running follow-up is not safely supersedable, even if its wrapper was lost.
    live_round = {
        "round_id": "live-followup",
        "review_scope": {"source_round_id": "old-round"},
        "runs": [{"slot": "alpha", "pid": os.getpid()}],
    }
    write_round(round_state_dir, live_round)
    monkeypatch.setattr(sys, "argv", argv)
    assert review.main() == 2
    assert "follow-up reviewer is running" in errors[-1]
    assert _cycle_payload(state_dir, old_id) == before

    live_round["runs"][0]["review_status"] = "completed"
    write_round(round_state_dir, live_round)
    if checkpoint not in {"replan", "between-steps"}:
        # Plain creation with a new brief cannot abandon pending accepted findings.
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "review.py", "--skip-deslop", "--mode", "deep",
                "--review-brief", "Approved contract", "--cd", str(repo), "--base", "main",
            ],
        )
        assert review.main() == 2
        assert "review brief is frozen" in errors[-1]
        assert _cycle_payload(state_dir, old_id) == before

    exit_code, restarted = _run_review(monkeypatch, argv[1:])
    assert exit_code == 0
    new_id = str(restarted["review"])
    assert new_id != old_id
    old_saved = _cycle_payload(state_dir, old_id)
    new_saved = _cycle_payload(state_dir, new_id)
    for key in ("review_brief", "rounds", "active_findings", "decisions", "validation"):
        assert old_saved[key] == before[key]
    assert (
        old_saved["convergence"]["accepted_findings_heads"]
        == before["convergence"]["accepted_findings_heads"]
    )
    assert old_saved["convergence"]["decision"] == "REPLAN"
    assert old_saved["convergence"]["conflict"] == "acceptance"
    assert old_saved["convergence"]["decisions"] == [
        {"decision": "REPLAN", "reason": "contract_conflict"}
    ]
    assert old_saved["superseded_by"]["review"] == new_id
    assert old_saved["superseded_by"]["reason"] == reason
    assert old_saved["stage"] == "aborted"
    assert new_saved["review_brief"] == "Approved contract"
    assert new_saved["mode"] == before["mode"]
    assert new_saved["identity"]["head"] == _git(repo, "rev-parse", "HEAD")
    assert new_saved["identity"]["merge_base"] == current_base
    assert new_saved["restart"]["supersedes"] == old_id
    assert new_saved["restart"]["kind"] == "contract-replan"
    assert new_saved["validation"] == dict.fromkeys(
        ("review_green", "focused", "full_suite", "ci"), "unknown"
    )
    assert new_saved["convergence"]["accepted_findings_heads"] == []
    assert new_saved["decisions"] == []
    assert len(review_calls) == 2
    if checkpoint == "between-steps":
        with pytest.raises(ValueError, match=f"Continue with {new_id}"):
            review._advance_without_decision(before, state_dir=state_dir)
        assert _cycle_payload(state_dir, old_id) == old_saved


@pytest.fixture
def link_successor_pair(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest):
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    monkeypatch.setattr(review, "default_state_dir", lambda **_kwargs: state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "initial\n", "initial")
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/contract-link")
    head = _commit_file(repo, "feature.txt", "feature\n", "feature")
    context = getattr(request, "param", "branch")
    if context == "detached":
        _git(repo, "checkout", "--detach")
    start = ["--mode", "deep", "--no-arena", "--cd", str(repo), "--base", "main"]
    source = review._create_or_resume_cycle(
        args=review.build_parser().parse_args([*start, "--review-brief", "Original contract"]),
        state_dir=state_dir,
        public_id="rvw_linkfrom",
    )
    step = source["review_plan"]["steps"][0]["name"]
    pending = mark_review_step_pending(
        source, round_id="old-round", lane="review_base", step_index=0,
        step_name=step, reviewed_head=head,
    )
    source = review.save_cycle(state_dir, review.record_findings_decision(
        pending, round_id="old-round", lane="review_base", reviewed_head=head,
    ))
    if context == "advanced-base":
        _git(repo, "checkout", "main")
        _commit_file(repo, "app.txt", "new base\n", "advance base")
        _git(repo, "checkout", "feature/contract-link")
        _git(repo, "merge", "--no-edit", "main")
        head = _git(repo, "rev-parse", "HEAD")
    successor = review._create_or_resume_cycle(
        args=review.build_parser().parse_args([*start, "--review-brief", "Revised contract"]),
        state_dir=state_dir,
        public_id="rvw_linknext",
    )
    successor = review.save_cycle(state_dir, mark_review_step_running(
        successor, round_id="new-round", lane="review_base", step_index=0,
        step_name=step, reviewed_head=head,
    ))
    return repo, state_dir, source, successor, start


def _assert_link_rejected(monkeypatch, capsys, argv, message):
    monkeypatch.setattr(sys, "argv", ["review.py", *argv])
    assert review.main() == 2
    assert message in capsys.readouterr().out


@pytest.mark.parametrize(
    ("checkpoint", "link_successor_pair"),
    [
        ("fix", "branch"),
        ("followup", "branch"),
        ("between-steps", "advanced-base"),
        ("fix", "detached"),
    ],
    indirect=["link_successor_pair"],
)
def test_link_eligible_predecessor_to_running_successor(
    monkeypatch, capsys, link_successor_pair, checkpoint,
) -> None:
    repo, state_dir, source, successor, start = link_successor_pair
    source_id, successor_id = source["public_id"], successor["public_id"]
    head = source["identity"]["head"]
    if checkpoint == "followup":
        source = review.mark_fix_detected(source, head=head)
        source["pending_action"]["wrapper_pid"] = os.getpid()
    elif checkpoint == "between-steps":
        source = review.record_fixes_validated(
            source, head=successor["identity"]["head"], note="Focused checks passed",
        )
    source = review.save_cycle(state_dir, source)
    argv = [
        "--id", source_id, "--link-successor", successor_id,
        "--contract-conflict", "acceptance", "--reason", "Caller approved revised acceptance",
    ]

    if checkpoint == "followup":
        _assert_link_rejected(monkeypatch, capsys, argv, "follow-up wrapper is running")
        assert _cycle_payload(state_dir, source_id) == source
        source["pending_action"].pop("wrapper_pid")
        _write_cycle_payload(state_dir, source_id, source)
    else:
        # A running reviewer can outlive its wrapper.
        followup = checkpoint == "fix"
        round_payload = {
            "round_id": "live-followup" if followup else "old-round",
            "runs": [{"slot": "alpha", "pid": os.getpid()}],
        }
        if followup:
            round_payload["review_scope"] = {"source_round_id": "old-round"}
        round_dir = state_dir / "orchestrator" / "review-rounds"
        write_round(round_dir, round_payload)
        _assert_link_rejected(monkeypatch, capsys, argv, "reviewer is running")
        assert _cycle_payload(state_dir, source_id) == source
        round_payload["runs"][0]["review_status"] = "completed"
        write_round(round_dir, round_payload)

    start_args = review.build_parser().parse_args(start)
    if checkpoint != "between-steps":
        with pytest.raises(ValueError, match="multiple active review cycles"):
            review._create_or_resume_cycle(args=start_args, state_dir=state_dir)
    successor_path = orchestrator_store.cycle_path(state_dir, successor["cycle_key"])
    before = successor_path.stat()
    exit_code, linked = _run_review(monkeypatch, argv)
    assert exit_code == 0
    assert linked["superseded_by"] == {"review": successor_id}
    archived = _cycle_payload(state_dir, source_id)
    for key in ("review_brief", "rounds", "decisions", "active_findings", "validation"):
        assert archived[key] == source[key]
    assert archived["stage"] == "aborted"
    assert archived["convergence"]["decisions"] == [{"decision": "REPLAN", "reason": "contract_conflict"}]
    assert archived["convergence"]["conflict"] == "acceptance"
    assert archived["recovery"]["reason"] == "Caller approved revised acceptance"
    assert review._create_or_resume_cycle(args=start_args, state_dir=state_dir)["public_id"] == successor_id
    assert _cycle_payload(state_dir, successor_id) == successor
    assert successor_path.stat().st_ino == before.st_ino
    assert successor_path.stat().st_mtime_ns == before.st_mtime_ns

    for review_id in (source_id, successor_id):
        monkeypatch.setattr(sys, "argv", ["review.py", "--id", review_id, "--show-status", "--json"])
        assert review.main() == 0
        status = json.loads(capsys.readouterr().out)
        assert status["review"] == review_id
        assert status.get("branch") == source["identity"]["branch"]
        if review_id == source_id:
            assert status["superseded_by"] == {"review": successor_id}
        else:
            assert "superseded_by" not in status

    assert _run_review(monkeypatch, argv)[0] == 0
    _assert_link_rejected(monkeypatch, capsys, [*argv[:5], "scope", *argv[6:]], "without the requested contract replan")
    _assert_link_rejected(monkeypatch, capsys, [*argv[:3], "rvw_another1", *argv[4:]], "different successor")
    assert _cycle_payload(state_dir, source_id) == archived


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("cwd", "/another/checkout", "the same cwd"),
        ("base", "another-base", "the same base"),
        ("branch", "another-branch", "the same branch"),
        ("head", "main", "head must descend"),
        ("merge_base", "main^", "merge-base must descend"),
        ("mode", {"requested": "deep", "effective": "base"}, "the same mode"),
        ("review_brief", "Original contract", "a different review brief"),
        ("stage", "aborted", "is aborted"),
        ("superseded_by", {"review": "rvw_another1"}, "already superseded"),
        ("restart", {"supersedes": "rvw_another1"}, "already linked"),
    ],
)
def test_link_refuses_incompatible_successor(
    monkeypatch, capsys, link_successor_pair, field, value, message,
) -> None:
    repo, state_dir, source, successor, _ = link_successor_pair
    if field in successor["identity"]:
        if field in {"head", "merge_base"}:
            value = _git(repo, "rev-parse", value)
        successor["identity"][field] = value
    else:
        successor[field] = value
    _write_cycle_payload(state_dir, successor["public_id"], successor)
    _assert_link_rejected(monkeypatch, capsys, [
        "--id", source["public_id"], "--link-successor", successor["public_id"],
        "--contract-conflict", "scope", "--reason", "Approved revised scope",
    ], message)
    assert _cycle_payload(state_dir, source["public_id"]) == source


def test_link_refuses_missing_approval_and_ineligible_predecessor(
    monkeypatch, capsys, link_successor_pair,
) -> None:
    _, state_dir, source, successor, _ = link_successor_pair
    args = ["--id", source["public_id"], "--link-successor", successor["public_id"]]
    conflict = ["--contract-conflict", "scope"]
    reason = ["--reason", "Caller approved revised scope"]
    _assert_link_rejected(monkeypatch, capsys, [*args, *reason], "requires --id and --contract-conflict")
    _assert_link_rejected(monkeypatch, capsys, [*args, *conflict], "--reason is required")
    _assert_link_rejected(monkeypatch, capsys, [*args[2:], *conflict, *reason], "requires --id and --contract-conflict")
    _assert_link_rejected(monkeypatch, capsys, [*args[:3], source["public_id"], *conflict, *reason], "a different review id")
    _assert_link_rejected(monkeypatch, capsys, [*args, *conflict, *reason, "--restart-brief", ""], "cannot be combined")
    _assert_link_rejected(monkeypatch, capsys, [*args[:3], "rvw_unknown1", *conflict, *reason], "unknown review cycle id")
    assert _cycle_payload(state_dir, source["public_id"]) == source
    running = review.save_cycle(state_dir, mark_review_step_running(
        source, round_id="later-round", lane="review_base", step_index=1, step_name="base-signoff",
    ))
    _assert_link_rejected(monkeypatch, capsys, [*args, *conflict, *reason], "contract replan requires findings")
    assert _cycle_payload(state_dir, source["public_id"]) == running


def test_link_refuses_a_preexisting_redirect_without_an_approved_contract_replan(
    monkeypatch, capsys, link_successor_pair,
) -> None:
    _, state_dir, _, _, start = link_successor_pair
    source_id = "rvw_olderapp"
    review._create_or_resume_cycle(
        args=review.build_parser().parse_args([*start, "--review-brief", "Mistaken brief"]),
        state_dir=state_dir,
        public_id=source_id,
    )
    monkeypatch.setattr(review, "_resume_reserved_successor", lambda state, **_kwargs: state)
    exit_code, restarted = _run_review(monkeypatch, [
        "--id", source_id, "--restart-brief", "Corrected brief", "--reason", "Fix a mistaken brief",
    ])
    assert exit_code == 0
    archived = _cycle_payload(state_dir, source_id)
    _assert_link_rejected(monkeypatch, capsys, [
        "--id", source_id, "--link-successor", restarted["review"],
        "--contract-conflict", "acceptance", "--reason", "Caller approved revised acceptance",
    ], "without the requested contract replan")
    assert _cycle_payload(state_dir, source_id) == archived


@pytest.fixture
def github_fallback_chain(monkeypatch, tmp_path, request, source_mode):
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    monkeypatch.setattr(review, "default_state_dir", lambda **_kwargs: state_dir)
    _init_repo(repo)
    base = _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/github-fallback")
    head = _commit_file(repo, "feature.txt", "initial\n", "initial")

    def start(public_id, mode, brief):
        args = review.build_parser().parse_args([
            "--mode", mode, "--no-arena", "--skip-deslop", "--cd", str(repo),
            "--base", "main", "--review-brief", brief,
        ])
        return review._create_or_resume_cycle(args=args, state_dir=state_dir, public_id=public_id)

    def finish_local(state):
        steps = state["review_plan"]["steps"]
        for index in range(state["review_progress"]["next_step_index"], len(steps)):
            round_id = f"{state['public_id']}-step-{index}"
            lane = steps[index]["lane"]
            state = mark_review_step_pending(
                state, round_id=round_id, lane=lane, step_index=index, step_name=steps[index]["name"],
            )
            state = review.record_clean_decision(state, round_id=round_id, lane=lane)
        return state

    history = getattr(request, "param", "replanned")
    source = review.save_cycle(state_dir, finish_local(start("rvw_quotaorig", source_mode, "Original scope")))
    reviewed = head
    if history == "equivalent-handoff":
        _git(repo, "commit", "--allow-empty", "-m", "equivalent handoff head")
        head = _git(repo, "rev-parse", "HEAD")
    code, _ = _run_review(monkeypatch, [
        "--id", source["public_id"], "--github-result", "waived",
        "--github-note", "GitHub usage limit. Replaced by deep review rvw_quotadeep.",
    ])
    assert code == 0
    source = _cycle_payload(state_dir, source["public_id"])
    assert source["github_review"]["reviewed_head"] == reviewed
    fallback = start("rvw_quotadeep", "deep", "Original scope")
    if history in {"fixed", "replanned"}:
        fallback = mark_review_step_pending(
            fallback, round_id="fallback-findings", lane="review_deep", step_index=0,
            step_name=fallback["review_plan"]["steps"][0]["name"], reviewed_head=head,
        )
        fallback = review.save_cycle(state_dir, review.record_findings_decision(
            fallback, round_id="fallback-findings", lane="review_deep", reviewed_head=head,
        ))
        if history == "fixed":
            head = _amend_file(repo, "feature.txt", "fixed\n")
            assert _git(repo, "merge-base", reviewed, head) == base
        else:
            head = _commit_file(repo, "feature.txt", "fixed\n", "fix a fallback finding")
    if history == "replanned":
        terminal = start("rvw_quotanext", "deep", "Approved revised scope")
        code, _ = _run_review(monkeypatch, [
            "--id", fallback["public_id"], "--link-successor", terminal["public_id"],
            "--contract-conflict", "scope", "--reason", "Caller approved revised scope",
        ])
        assert code == 0
    elif history == "fixed":
        terminal = review.record_fixes_validated(fallback, head=head, note="Focused checks passed")
        terminal = review._with_current_identity(terminal, head=head, merge_base_head=base)
    else:
        terminal = fallback
    terminal = review.record_github_result(
        finish_local(terminal), result="waived", note="Local deep review replaces unavailable GitHub review.",
    )
    terminal = review.save_cycle(state_dir, review.record_validation_statuses(
        terminal, full_suite="passed", ci="passed",
    ))
    fallback = _cycle_payload(state_dir, fallback["public_id"])
    return repo, state_dir, source, fallback, terminal, head


@pytest.mark.windows_cli
@pytest.mark.parametrize(
    ("source_mode", "github_fallback_chain"),
    [("base", "direct"), ("base", "fixed"), ("base", "equivalent-handoff"), ("base", "replanned"), ("fast", "direct")],
    indirect=["github_fallback_chain"],
)
def test_link_github_fallback_preserves_completed_review_chain(monkeypatch, capsys, github_fallback_chain):
    _, state_dir, source, fallback, terminal, head = github_fallback_chain
    source_id, fallback_id, terminal_id = (cycle["public_id"] for cycle in (source, fallback, terminal))
    args = [
        "--id", source_id, "--link-github-fallback", fallback_id,
        "--reason", "Caller approved the recorded quota fallback",
    ]
    _assert_link_rejected(monkeypatch, capsys, args[:4], "--reason is required")
    _assert_link_rejected(monkeypatch, capsys, [*args, "--contract-conflict", "scope"], "cannot be combined")
    _assert_link_rejected(monkeypatch, capsys, [
        "--id", source_id, "--link-successor", terminal_id,
        "--contract-conflict", "scope", *args[4:],
    ], "contract replan requires findings")
    before_keys = set(orchestrator_store.cycles_dir(state_dir).glob("*.json"))
    code, result = _run_review(monkeypatch, args)
    assert code == 0
    assert result["superseded_by"] == {"review": fallback_id}
    archived = _cycle_payload(state_dir, source_id)
    for field in ("identity", "rounds", "decisions", "convergence", "validation", "github_review"):
        assert archived[field] == source[field]
    assert archived["superseded_by"]["reason"] == args[-1]
    assert _run_review(monkeypatch, args)[0] == 0
    assert _cycle_payload(state_dir, source_id) == archived
    assert _cycle_payload(state_dir, fallback_id) == fallback
    assert _cycle_payload(state_dir, terminal_id) == terminal
    assert set(orchestrator_store.cycles_dir(state_dir).glob("*.json")) == before_keys

    review_id = source_id
    for expected in dict.fromkeys((source_id, fallback_id, terminal_id)):
        assert review_id == expected
        monkeypatch.setattr(sys, "argv", ["review.py", "--id", review_id, "--show-status", "--json"])
        assert review.main() == 0
        status = json.loads(capsys.readouterr().out)
        assert status["review"] == expected
        assert status["branch"] == source["identity"]["branch"]
        review_id = status.get("superseded_by", {}).get("review")
    assert review_id is None
    assert status["mode"] == "deep"
    assert status["done"] is True
    assert status["head"] == status["current_head"] == status["accepted_head"] == head


@pytest.mark.parametrize("source_mode", ["base", "fast"])
@pytest.mark.parametrize(("problem", "message"), [
    ("waiver", "recorded GitHub waiver"),
    ("findings", "with no active findings"),
    ("mode", "deep reviews"),
    ("branch", "the same branch"),
    ("start", "start on the head"),
    ("cycle", "cycle in the GitHub fallback"),
    ("predecessor", "already linked"),
    ("stale", "current head"),
    ("ci", "current head"),
])
def test_link_github_fallback_rejects_unqualified_lineage(
    monkeypatch, capsys, github_fallback_chain, problem, message,
):
    repo, state_dir, source, fallback, terminal, _ = github_fallback_chain
    match problem:
        case "waiver":
            source["github_review"]["note"] = "Replaced by deep review rvw_quotadeepp."
        case "findings":
            source["active_findings"] = {"status": "fix-pending"}
        case "mode":
            fallback["mode"]["effective"] = source["mode"]["effective"]
        case "branch":
            terminal["identity"]["branch"] = "different-branch"
        case "start":
            fallback["rounds"][0]["reviewed_head"] = terminal["identity"]["head"]
        case "cycle":
            fallback["superseded_by"]["review"] = source["public_id"]
        case "predecessor":
            fallback["restart"] = {"supersedes": "rvw_earlier1"}
        case "stale":
            _commit_file(repo, "feature.txt", "changed after signoff\n", "new head")
        case "ci":
            terminal["validation"]["ci"] = "pending"
    for cycle in (source, fallback, terminal):
        _write_cycle_payload(state_dir, cycle["public_id"], cycle)
    _assert_link_rejected(monkeypatch, capsys, [
        "--id", source["public_id"], "--link-github-fallback", fallback["public_id"],
        "--reason", "Caller approved the recorded quota fallback",
    ], message)
    assert _cycle_payload(state_dir, source["public_id"]) == source
    assert _cycle_payload(state_dir, fallback["public_id"]) == fallback
    assert _cycle_payload(state_dir, terminal["public_id"]) == terminal


def test_contract_conflict_and_one_use_continue_are_durable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_review(
        monkeypatch, "fast-round-1", "fast-round-2", "next-plan-round"
    )
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/convergence")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, opened = _run_review_after_cleanup(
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
    public_id = str(opened["review"])
    _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)],
    )

    _, conflict = _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--contract-conflict",
            "scope",
            "--state-dir",
            str(state_dir),
        ],
    )
    assert conflict["convergence"]["reason"] == "contract_conflict"
    assert set(conflict["Action"]["choices"]) == {"CONTINUE", "REPLAN", "RESLICE"}

    _git(repo, "commit", "--allow-empty", "-m", "tree-identical head")
    _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--convergence-decision",
            "continue",
            "--state-dir",
            str(state_dir),
        ],
    )
    continued_state = _cycle_payload(state_dir, public_id)
    assert continued_state["stage"] == "fix-pending"
    assert continued_state["review_heads"]["last_fix_head"] is None
    assert len(review_calls) == 1
    _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--convergence-decision",
            "continue",
            "--state-dir",
            str(state_dir),
        ],
    )
    _commit_file(repo, "app.txt", "feature\nfix\n", "fix")
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _, exhausted = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)],
    )

    assert "CONTINUE" not in exhausted["Action"]["choices"]
    _commit_file(repo, "app.txt", "feature\nfix\nnext\n", "next fix")
    _, redirected = _run_review_after_cleanup(
        monkeypatch,
        [
            "--skip-deslop",
            "--mode",
            "deep",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    assert redirected["review"] == public_id
    _, replanned = _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--convergence-decision",
            "replan",
            "--state-dir",
            str(state_dir),
        ],
    )
    assert replanned["convergence"]["decision"] == "REPLAN"
    state = _cycle_payload(state_dir, public_id)
    assert [item["decision"] for item in state["convergence"]["decisions"]] == [
        "CONTINUE",
        "REPLAN",
    ]
    _, next_plan = _run_review_after_cleanup(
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
    assert next_plan["review"] != public_id
    assert len(review_calls) == 3


@pytest.mark.parametrize(
    ("fix_before_classification", "fourth_decision", "original_brief"),
    [
        (fix_before_classification, fourth_decision, "Original implementation plan")
        for fix_before_classification in (False, True)
        for fourth_decision in ("clean", "findings")
    ] + [(False, "findings", None)],
)
def test_continue_consumes_material_fix_head_at_budget_stop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fix_before_classification: bool,
    fourth_decision: str,
    original_brief: str | None,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    review_calls = _stub_review(
        monkeypatch, "round-1", "round-2", "round-3", "authorized-round", "successor-round", output="[P1] Concrete regression."
    )
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/closure-order")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, opened = _run_review_after_cleanup(
        monkeypatch,
        [
            *(["--review-brief", original_brief] if original_brief else []),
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
    public_id = str(opened["review"])
    for index in (1, 2):
        _run_review_after_cleanup(
            monkeypatch,
            [
                "--id",
                public_id,
                "--decision",
                "findings",
                "--state-dir",
                str(state_dir),
            ],
        )
        _commit_file(
            repo,
            "app.txt",
            "feature\n" + "".join(f"fix-{n}\n" for n in range(1, index + 1)),
            f"fix {index}",
        )
        _run_review_after_cleanup(
            monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
        )

    if fix_before_classification:
        _commit_file(
            repo, "app.txt", "feature\nfix-1\nfix-2\nclosure-fix\n", "closure fix"
        )
    _, breaker = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--state-dir", str(state_dir)]
        + ([] if fix_before_classification else ["--decision", "findings"]),
    )
    assert breaker["convergence"]["reason"] == "budget_exhausted"
    assert len(review_calls) == 3

    authorized_head = (
        _git(repo, "rev-parse", "HEAD")
        if fix_before_classification
        else _commit_file(
            repo, "app.txt", "feature\nfix-1\nfix-2\nclosure-fix\n", "closure fix"
        )
    )
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    blocked_state = _cycle_payload(state_dir, public_id)
    assert blocked_state["convergence"]["status"] == "DECISION_REQUIRED"
    assert len(blocked_state["convergence"]["accepted_findings_heads"]) == 3
    assert blocked_state["review_heads"]["last_fix_head"] != authorized_head
    assert len(review_calls) == 3

    _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--convergence-decision",
            "continue",
            "--state-dir",
            str(state_dir),
        ],
    )
    continued_state = _cycle_payload(state_dir, public_id)
    assert continued_state["review_heads"]["last_fix_head"] == authorized_head
    assert continued_state["convergence"]["continue_pending"] is True
    assert len(review_calls) == 3

    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    assert review_calls[-1]["review_scope"]["reviewed_head"] == authorized_head
    _, classified = _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--decision",
            fourth_decision,
            "--state-dir",
            str(state_dir),
        ],
    )
    if fourth_decision == "findings":
        assert "CONTINUE" not in classified["Action"]["choices"]
        if not fix_before_classification:
            restart = [
                "--id", public_id, "--restart-brief", "Approved amended implementation",
                "--reason", "Approved revised implementation for the remaining valid findings",
            ]
            errors: list[str] = []
            monkeypatch.setattr(
                review, "emit_error", lambda message, **kwargs: errors.append(str(message)) or 2
            )
            before = _cycle_payload(state_dir, public_id)
            # A budget stop alone does not authorize replacing the frozen brief.
            monkeypatch.setattr(sys, "argv", ["review.py", *restart])
            assert review.main() == 2
            assert _cycle_payload(state_dir, public_id) == before
            _run_review_after_cleanup(
                monkeypatch,
                ["--id", public_id, "--convergence-decision", "replan"],
            )
            before = _cycle_payload(state_dir, public_id)
            assert len(before["convergence"]["accepted_findings_heads"]) == 4
            assert before["convergence"]["continue_used"] is True
            assert before["convergence"]["decisions"] == [
                {"decision": "CONTINUE", "reason": "budget_exhausted"},
                {"decision": "REPLAN", "reason": "budget_exhausted"},
            ]
            round_state_dir = state_dir / "orchestrator" / "review-rounds"
            live_round = {
                "round_id": "live-followup",
                "review_scope": {"source_round_id": before["active_findings"]["round_id"]},
                "runs": [{"slot": "alpha", "pid": os.getpid()}],
            }
            write_round(round_state_dir, live_round)
            monkeypatch.setattr(sys, "argv", ["review.py", *restart])
            assert review.main() == 2
            assert "follow-up reviewer is running" in errors[-1]
            assert _cycle_payload(state_dir, public_id) == before
            live_round["runs"][0]["review_status"] = "completed"
            write_round(round_state_dir, live_round)
            _, restarted = _run_review_after_cleanup(monkeypatch, restart)
            new_id = str(restarted["review"])
            old_saved = _cycle_payload(state_dir, public_id)
            successor = _cycle_payload(state_dir, new_id)
            for key in ("review_brief", "rounds", "active_findings", "decisions", "validation", "convergence"):
                assert old_saved[key] == before[key]
            assert old_saved["superseded_by"]["review"] == new_id
            assert successor["restart"]["supersedes"] == public_id
            assert successor["restart"]["kind"] == "review-brief-restart"
            assert successor["mode"] == before["mode"]
            assert successor["review_brief"] == "Approved amended implementation"
            assert successor["validation"] == dict.fromkeys(
                ("review_green", "focused", "full_suite", "ci"), "unknown"
            )
            assert successor["convergence"]["accepted_findings_heads"] == []
            assert successor["decisions"] == []
            monkeypatch.setattr(sys, "argv", ["review.py", *restart])
            assert review.main() == 2
            assert _cycle_payload(state_dir, public_id) == old_saved
            assert _cycle_payload(state_dir, new_id) == successor
            assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 2
            assert len(review_calls) == 5
    else:
        clean = _cycle_payload(state_dir, public_id)
        assert len(deslop_calls) == 0
        assert clean["deslop"]["status"] == "skipped"
        assert classified["done"] is True
        assert clean["validation"]["full_suite"] == "unknown"
        assert len(clean["convergence"]["accepted_findings_heads"]) == 3
        _, closure = _run_review_after_cleanup(
            monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
        )
        assert closure["done"] is True
        assert len(deslop_calls) == 0


def test_repeat_continue_restores_completed_unclassified_round(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    review_calls = _stub_review(monkeypatch, "round-4")
    deslop_calls = _stub_deslop(monkeypatch)
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/continue")
    _commit_file(repo, "app.txt", "feature\n", "feature")
    _, opened = _run_review_after_cleanup(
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
    public_id = str(opened["review"])
    args = ["--id", public_id, "--state-dir", str(state_dir)]
    pending = _cycle_payload(state_dir, public_id)
    legacy = deepcopy(pending)
    for index in range(3):
        legacy = review.record_findings_decision(
            legacy,
            round_id=f"round-{index}",
            lane="review_base",
            reviewed_head=f"head-{index}",
        )
    legacy = review.record_convergence_decision(legacy, decision="CONTINUE")
    legacy["active_findings"] = None
    legacy["review_heads"] = pending["review_heads"]
    legacy["rounds"] = [*legacy["rounds"][1:], legacy["rounds"][0]]
    legacy["pending_action"] = {"kind": "fix-findings", "round_id": None}
    orchestrator_store.save_cycle(state_dir, legacy)

    for _ in range(2):
        code, output = _run_review_after_cleanup(
            monkeypatch, [*args, "--convergence-decision", "continue"]
        )
        assert code == 0
        _assert_decision_action(output["Action"])
        recovered = _cycle_payload(state_dir, public_id)
        assert recovered["stage"] == pending["stage"]
        assert recovered["pending_action"] == pending["pending_action"]
        for key in (
            "rounds",
            "decisions",
            "convergence",
            "identity",
            "deslop",
            "validation",
            "review_heads",
        ):
            assert recovered[key] == legacy[key]
    assert len(review_calls) == 1
    assert len(deslop_calls) == 0
    code, _ = _run_review_after_cleanup(monkeypatch, [*args, "--decision", "clean"])
    assert code == 0
    clean = _cycle_payload(state_dir, public_id)
    assert clean["decisions"][-1]["round_id"] == "round-4"
    assert clean["decisions"][-1]["command"] == "clean"
    assert len(clean["convergence"]["decisions"]) == 1
    assert clean["validation"]["full_suite"] == "unknown"
    assert clean["deslop"]["status"] == "skipped"


@pytest.mark.parametrize("skip_cleanup", [False, True])
def test_fast_review_can_restart_into_deep_without_becoming_a_restart_target(
    skip_cleanup: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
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
    assert len(deslop_calls) == 0
    assert len(review_calls) == 2
    assert _cycle_payload(state_dir, old_id)["stage"] == "aborted"
    new_state = _cycle_payload(state_dir, new_id)
    assert new_state["mode"] == {"requested": "deep", "effective": "deep"}
    assert new_state["restart"]["from_mode"] == "fast"
    assert new_state["deslop"] == (
        {"tracked": False, "status": "skipped", "source": "cli"}
        if skip_cleanup
        else {"tracked": True, "status": "tracked"}
    )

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
    _stub_deslop(monkeypatch)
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
    _stub_deslop(monkeypatch)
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
    _stub_deslop(monkeypatch)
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


@pytest.mark.parametrize("changed_identity", ["head", "merge_base"])
def test_closure_dismissal_persists_without_bypassing_gates_or_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    changed_identity: str,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "phase_review-round-1", "final-round")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/closure-drift")
    advanced_base = _commit_file(repo, "app.txt", "base\nstep\n", "stack step")
    head = _commit_file(repo, "app.txt", "base\nstep\nhead\n", "feature head")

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
    _, completed = _run_review(monkeypatch, ["--id", public_id, "--decision", "clean"])
    _, completed = _run_review(monkeypatch, ["--id", public_id])

    assert "--deslop-done" in str(completed["Action"]["cmd"])
    assert len(deslop_calls) == 1
    drifted = _cycle_payload(state_dir, public_id)
    drifted["deslop"].update(
        conformance="MATERIALLY_DRIFTED",
        decision="findings",
        findings="Reviewer claims the implementation violates scope.",
    )
    _write_cycle_payload(state_dir, public_id, drifted)
    _, pending = _run_review(monkeypatch, ["--id", public_id, "--show-status"])
    assert "--deslop-done --reason" in pending["Action"]["choices"]["dismiss"]

    reason = "The contract permits this implementation."
    dismiss_args = ["--id", public_id, "--deslop-done", "--reason", reason]
    with monkeypatch.context() as dirty:
        errors: list[str] = []
        dirty.setattr(
            review, "emit_error", lambda message, **kw: errors.append(message) or 2
        )
        dirty.setattr(sys, "argv", ["review.py", *dismiss_args])
        (repo / "app.txt").write_text("dirty\n", encoding="utf-8")
        assert review.main() == 2
        assert "exact clean branch, HEAD, and merge-base" in errors[-1]
        assert _cycle_payload(state_dir, public_id) == drifted
    (repo / "app.txt").write_text("base\nstep\nhead\n", encoding="utf-8")

    exit_code, dismissed = _run_review(monkeypatch, dismiss_args)
    assert exit_code == 0
    assert dismissed["review"] == public_id
    assert dismissed["done"] is False
    assert dismissed["conformance"] == "MATERIALLY_DRIFTED"
    assert dismissed["closure_dismissal_reason"] == reason
    assert [call["step_name"] for call in review_calls] == ["base-signoff"]
    assert (
        _cycle_payload(state_dir, public_id)["validation"]["review_green"] == "unknown"
    )
    closed = _cycle_payload(state_dir, public_id)
    assert closed["deslop"] == {
        **drifted["deslop"],
        "tracked": False,
        "status": "closed",
        "dismissal_reason": reason,
    }
    assert {**closed, "deslop": drifted["deslop"]} == drifted
    _run_review(monkeypatch, ["--id", public_id])
    _run_review(monkeypatch, ["--id", public_id, "--decision", "clean"])
    _, waived = _run_review(
        monkeypatch,
        ["--id", public_id, "--github-result", "waived", "--github-note", "local test"],
    )
    assert waived["done"] is False
    _run_review(
        monkeypatch, ["--id", public_id, "--full-suite", "passed", "--ci", "passed"]
    )
    _, status = _run_review(monkeypatch, ["--id", public_id, "--show-status"])
    assert status["done"] is True
    assert status["deslop"] == "closed"
    assert status["conformance"] == "MATERIALLY_DRIFTED"
    assert status["closure_dismissal_reason"] == reason

    if changed_identity == "merge_base":
        _git(repo, "branch", "-f", "main", advanced_base)
    else:
        head = _commit_file(repo, "app.txt", "changed\n", "changed head")
        advanced_base = _git(repo, "rev-parse", "main")
    exit_code, resumed = _run_review(monkeypatch, dismiss_args)

    assert exit_code == 0
    assert resumed["review"] == public_id
    state = _cycle_payload(state_dir, public_id)
    assert state["identity"]["head"] == head
    assert state["identity"]["merge_base"] == advanced_base
    assert state["stage"] == "created"
    assert state["pending_action"]["kind"] == "run-review-step"
    assert state["deslop"]["status"] == "closed"
    assert state["deslop"]["dismissal_reason"] == reason
    assert len(deslop_calls) == 1
    assert [call["step_name"] for call in review_calls] == ["base-signoff", "final-signoff"]


@pytest.mark.parametrize(
    "change", ["empty_commit", "message_amend", "equivalent_rebase"]
)
def test_cleanup_drift_requires_dismissal_after_changes_without_material_fixes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: str
) -> None:
    cleanup_calls = _stub_deslop(monkeypatch)
    reviews = _stub_review(monkeypatch)
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "README.md", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/drift")
    head = _commit_file(repo, "app.txt", "feature\n", "feature")
    _, opened = _run_review(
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
    public_id = str(opened["review"])
    state = _cycle_payload(state_dir, public_id)
    state["deslop"].update(conformance="MATERIALLY_DRIFTED", decision="findings")
    _write_cycle_payload(state_dir, public_id, state)
    if change == "equivalent_rebase":
        _git(repo, "checkout", "main")
        _commit_file(repo, "README.md", "new base\n", "main advances")
        _git(repo, "checkout", "feature/drift")
        _git(repo, "rebase", "main")
    elif change == "empty_commit":
        _git(repo, "commit", "--allow-empty", "-m", "no code changes")
    else:
        _git(repo, "commit", "--amend", "-m", "new message")
    assert _git(repo, "rev-parse", "HEAD") != head
    _, pending = _run_review(monkeypatch, ["--id", public_id])
    assert "dismiss" in pending["Action"]["choices"]
    assert _cycle_payload(state_dir, public_id)["deslop"]["status"] == "done"
    if change == "equivalent_rebase":
        for extra_args in ([], ["--amend"]):
            _git(
                repo,
                "commit",
                "--allow-empty",
                *extra_args,
                "-m",
                "still no cleanup fixes",
            )
            _, pending = _run_review(monkeypatch, ["--id", public_id])
            assert "dismiss" in pending["Action"]["choices"]
            assert _cycle_payload(state_dir, public_id)["deslop"]["status"] == "done"
    errors = []
    monkeypatch.setattr(
        review, "emit_error", lambda message, **kwargs: errors.append(message) or 2
    )
    monkeypatch.setattr(sys, "argv", ["review.py", "--id", public_id, "--deslop-done"])
    assert review.main() == 2
    assert "explicit dismissal" in errors[-1]
    if change == "equivalent_rebase":
        _amend_file(repo, "app.txt", "simplified\n")
    else:
        _run_review(
            monkeypatch,
            [
                "--id",
                public_id,
                "--deslop-done",
                "--reason",
                "Allowed by the frozen brief",
            ],
        )
    _run_review(monkeypatch, ["--id", public_id])
    assert _cycle_payload(state_dir, public_id)["deslop"]["status"] == "closed"
    assert len(reviews) == 1
    assert len(cleanup_calls) == 1


def test_deslop_done_is_primary_action_when_no_other_action_remains() -> None:
    state = {"deslop": {"tracked": True, "status": "done"}}
    state_dir = Path("state")

    action = review._with_deslop_done_action(
        state, None, "rvw_example", state_dir=state_dir
    )

    assert action == {
        "cmd": review._review_command(
            "rvw_example", "--deslop-done", state_dir=state_dir
        ),
        "note": "Acknowledge the exact-head closure before continuing.",
    }


def test_deslop_done_requires_id_and_rejects_other_actions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    errors: list[str] = []
    monkeypatch.setattr(
        review, "emit_error", lambda message, **kwargs: errors.append(str(message)) or 2
    )
    monkeypatch.setattr(review, "default_state_dir", lambda **_kwargs: tmp_path / "state")
    monkeypatch.setattr(sys, "argv", ["review.py", "--deslop-done"])

    assert review.main() == 2
    assert errors[-1] == "--deslop-done requires --id"

    for read_only_flag in ("--show-findings", "--show-status"):
        monkeypatch.setattr(
            sys,
            "argv",
            ["review.py", "--id", "rvw_example", "--deslop-done", read_only_flag],
        )

        assert review.main() == 2
        assert "--deslop-done cannot be combined" in errors[-1]


def test_review_step_output_is_not_reprinted_by_review_py(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    review_calls: list[dict[str, object]] = []

    def fake_run(**kwargs: object) -> dict[str, object]:
        review_calls.append(dict(kwargs))
        print("Output:\nalpha:\nReviewer body.")
        return {
            "round_id": "phase_review-round-1",
            "lane": "review_base",
            "kind": "review",
            "status": "completed",
            "blocked": False,
            "reviewed_head": "head-1",
            "output_refs": ["rollout://phase_review-round-1/alpha"],
            "runs": [
                {
                    "slot": "alpha",
                    "status": "completed",
                    "summary": "Reviewer body.",
                    "ref": "rollout://phase_review-round-1/alpha",
                    "blocked": False,
                    "block": None,
                }
            ],
        }

    monkeypatch.setattr(orchestrator_runner, "run_review_step", fake_run)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    exit_code, payload = _run_review_after_cleanup(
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
    _stub_deslop(monkeypatch)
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
        "status": "decision-pending",
        "done": False,
        "next_action": "continue",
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
    checkpoint["convergence"] = {"status": "DECISION_REQUIRED", "reason": "budget"}
    orchestrator_store.cycle_path(state_dir, str(before["cycle_key"])).write_text(
        json.dumps(checkpoint), encoding="utf-8"
    )

    assert review.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["status"], payload["next_action"]) == (
        "decision_required",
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
        ([], "toon"),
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
    _stub_deslop(monkeypatch)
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


def test_github_review_rejects_cycle_before_local_green(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_deslop(monkeypatch)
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
    _run_review(monkeypatch, ["--id", public_id, "--decision", "clean"])
    errors: list[tuple[str, dict[str, object]]] = []

    def fake_error(message: str, **kwargs: object) -> int:
        errors.append((message, dict(kwargs)))
        return 2

    monkeypatch.setattr(review, "emit_error", fake_error)
    monkeypatch.setattr(
        sys, "argv", ["review.py", "--id", public_id, "--github-review"]
    )

    exit_code = review.main()

    assert exit_code == 2
    assert errors == [
        (
            "--github-review requires local green review state",
            {
                "status": "usage_error",
                "help_items": [review._help_command()],
            },
        )
    ]


def test_github_review_runs_existing_lane_with_canonical_state_dir_and_force(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, git_commands: list[list[str]]
) -> None:
    review_calls = _stub_review(monkeypatch)
    _stub_deslop(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "default-state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, opened = _run_review_after_cleanup(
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
    public_id = str(opened["review"])
    _, clean = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    assert "stage" not in clean
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _run_review_after_cleanup(monkeypatch, ["--id", public_id, "--deslop-done"])

    calls: list[list[str]] = []
    real_subprocess_run = review.subprocess.run

    def fake_subprocess_run(
        command: list[str], check: bool, **_kwargs: object
    ) -> subprocess.CompletedProcess:
        if command[0] == "git":
            return real_subprocess_run(command, check=check, **_kwargs)
        calls.append(command)
        return subprocess.CompletedProcess(command, 23)

    monkeypatch.setattr(review.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["review.py", "--id", public_id, "--github-review", "--github-force"],
    )

    git_commands.clear()
    exit_code = review.main()

    assert exit_code == 23
    assert len(git_commands) <= 4, git_commands
    assert calls == [
        [
            sys.executable,
            str((SCRIPT_DIR / "review_github.py").resolve()),
            "run",
            "--cd",
            str(repo.resolve()),
            "--state-dir",
            str(state_dir),
            "--force",
        ]
    ]
    assert len(review_calls) == 1


def test_github_result_findings_reenters_existing_cycle_for_final_signoff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "signoff-round-1", "signoff-round-2")
    followup_calls = _stub_followup(monkeypatch, "github-followup-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/github-findings")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, opened = _run_review_after_cleanup(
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
    public_id = str(opened["review"])
    _run_review_after_cleanup(monkeypatch, ["--id", public_id, "--decision", "clean"])
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _, green = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--deslop-done"]
    )
    _assert_github_handoff(
        green["Action"],
        public_id=public_id,
        state_dir=state_dir,
        blocked_by=["full_suite:unknown", "ci:unknown"],
    )

    exit_code, github_findings = _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--github-result",
            "findings",
            "--github-note",
            "GitHub found a stale replay bug.",
            "--state-dir",
            str(state_dir),
        ],
    )

    assert exit_code == 0
    assert github_findings["github_review"] == "findings"
    assert "--fixes-validated" in str(github_findings["Action"]["choices"])
    state = _cycle_payload(state_dir, public_id)
    assert state["active_findings"]["lane"] == "review-github"
    assert state["active_findings"]["profile_round_id"] == "signoff-round-1"
    assert state["validation"]["review_green"] == "unknown"

    fixed_head = _commit_file(repo, "app.txt", "feature\nfixed\n", "fix github finding")
    _, signoff = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    assert len(followup_calls) == 0
    assert len(review_calls) == 2
    assert review_calls[1]["step_name"] == "base-signoff"
    assert review_calls[1]["step_position"] == 1
    assert review_calls[1]["step_total"] == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["pending_action"]["round_id"] == "signoff-round-2"
    assert state["review_progress"]["completed_steps"] == []

    _run_review_after_cleanup(monkeypatch, ["--id", public_id, "--decision", "clean"])
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    assert len(deslop_calls) == 1
    assert review_calls[-1]["review_scope"]["reviewed_head"] == fixed_head
    _, final_clean = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--deslop-done"]
    )
    _assert_github_handoff(
        final_clean["Action"],
        public_id=public_id,
        state_dir=state_dir,
        blocked_by=["full_suite:unknown", "ci:unknown"],
    )
    assert (
        final_clean["Action"]["note"]
        == "GitHub findings were fixed and locally signed off; request GitHub review again."
    )


@pytest.mark.windows_cli
def test_github_result_clean_and_waived_are_terminal_for_existing_cycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_deslop(monkeypatch)
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, opened = _run_review_after_cleanup(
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
    public_id = str(opened["review"])
    _run_review_after_cleanup(monkeypatch, ["--id", public_id, "--decision", "clean"])
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _run_review_after_cleanup(monkeypatch, ["--id", public_id, "--deslop-done"])

    exit_code, clean = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--github-result", "clean", "--state-dir", str(state_dir)],
    )

    assert exit_code == 0
    assert clean["github_review"] == "clean"
    assert clean["done"] is False
    assert clean["review_ladder"] == "pending"
    assert clean["next_action"] == "validation"
    assert clean["Action"]["blocked_by"] == ["full_suite:unknown", "ci:unknown"]
    assert "--full-suite FULL_SUITE_STATUS --ci CI_STATUS" in str(
        clean["Action"]["cmd"]
    )
    assert '--validation-note "reason"' in clean["Action"]["note"]
    assert "alt" not in clean["Action"]
    repair_command = review._validation_status_command(
        public_id, ["ci:waived_without_note"], state_dir=state_dir
    )
    assert "--ci waived --validation-note WAIVER_REASON" in repair_command

    fake_home = tmp_path / "home"
    default_state_dir = fake_home / ".codex" / "state" / "review-suite"
    shutil.copytree(state_dir, default_state_dir)
    before = _cycle_payload(default_state_dir, public_id)
    command = str(clean["Action"]["cmd"])
    invalid = subprocess.run(
        command if os.name == "nt" else shlex.split(command),
        capture_output=True,
        text=True,
        check=False,
        env=os.environ | {"HOME": str(fake_home), "USERPROFILE": str(fake_home)},
    )
    assert invalid.returncode == 2
    assert "invalid choice" in invalid.stdout
    assert _cycle_payload(default_state_dir, public_id) == before

    before_validation = _cycle_payload(state_dir, public_id)
    with pytest.raises(ValueError, match="invalid choice.*classified"):
        review.build_parser().parse_args(
            ["--id", public_id, "--full-suite", "classified"]
        )
    assert _cycle_payload(state_dir, public_id) == before_validation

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
            "--id",
            public_id,
            "--full-suite",
            "passed",
            "--ci",
            "waived",
        ],
    )
    monkeypatch.setattr(review, "default_state_dir", lambda **_kwargs: state_dir)
    exit_code = review.main()

    assert exit_code == 2
    assert errors == [
        "--validation-note is required when --full-suite or --ci is waived"
    ]
    assert _cycle_payload(state_dir, public_id) == before_validation

    exit_code, clean = _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--full-suite",
            "passed",
            "--ci",
            "waived",
            "--validation-note",
            "CI unavailable for this docs-only change",
            "--state-dir",
            str(state_dir),
        ],
    )

    assert exit_code == 0
    assert clean["status"] == "done"
    assert clean["done"] is True
    assert clean["review_ladder"] == "complete"
    assert clean["next_action"] == "none"
    assert clean["github_review"] == "clean"
    assert clean["validation"]["note"] == "CI unavailable for this docs-only change"
    assert "Action" not in clean

    state = _cycle_payload(state_dir, public_id)
    state["github_review"] = {"status": "unknown"}
    state["validation"]["full_suite"] = "unknown"
    state["validation"]["ci"] = "unknown"
    _write_cycle_payload(state_dir, public_id, state)
    errors: list[tuple[str, dict[str, object]]] = []

    def fake_error(message: str, **kwargs: object) -> int:
        errors.append((message, dict(kwargs)))
        return 2

    monkeypatch.setattr(review, "emit_error", fake_error)
    monkeypatch.setattr(
        sys, "argv", ["review.py", "--id", public_id, "--github-result", "waived"]
    )

    assert review.main() == 2
    assert errors[0][0] == "--github-note is required when --github-result waived"

    monkeypatch.setattr(review, "emit_toon", lambda payload: None)
    exit_code, waived = _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--github-result",
            "waived",
            "--github-note",
            "parent agent approved no-github after gh timeout",
            "--state-dir",
            str(state_dir),
        ],
    )

    assert exit_code == 0
    assert waived["github_review"] == "waived"
    assert waived["Action"]["blocked_by"] == ["full_suite:unknown", "ci:unknown"]

    reviewed_head = _git(repo, "rev-parse", "HEAD")
    stale_head = _commit_file(
        repo, "app.txt", "base\nnew work\n", "new work after github waiver"
    )
    exit_code, stale = _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--full-suite",
            "passed",
            "--ci",
            "passed",
            "--state-dir",
            str(state_dir),
        ],
    )
    assert exit_code == 0
    assert stale["done"] is False
    assert stale["review_ladder"] == "pending"
    assert stale["next_action"] == "continue"
    assert "--full-suite" not in str(stale["Action"]["cmd"])
    state = _cycle_payload(state_dir, public_id)
    assert stale_head != reviewed_head and state["identity"]["head"] == stale_head
    assert state["github_review"] == {"status": "unknown"}
    assert state["validation"]["full_suite"] == "unknown"
    assert state["validation"]["ci"] == "unknown"
    assert state["deslop"]["status"] == "closed"


def test_github_result_findings_does_not_auto_start_followup_when_fix_already_committed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_deslop(monkeypatch)
    _stub_review(monkeypatch)
    followup_calls = _stub_followup(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/github-result-boundary")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, opened = _run_review(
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
    public_id = str(opened["review"])
    _run_review(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    _commit_file(
        repo,
        "app.txt",
        "feature\nfix already committed\n",
        "fix before recording github result",
    )

    exit_code, findings = _run_review(
        monkeypatch,
        [
            "--id",
            public_id,
            "--github-result",
            "findings",
            "--state-dir",
            str(state_dir),
        ],
    )

    assert exit_code == 0
    assert len(followup_calls) == 0


def test_pending_github_review_after_amend_reuses_same_id_for_signoff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "signoff-round-1", "signoff-round-2")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/github-amend")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, opened = _run_review_after_cleanup(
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
    public_id = str(opened["review"])
    _, final_clean = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _run_review_after_cleanup(monkeypatch, ["--id", public_id, "--deslop-done"])
    _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--full-suite",
            "passed",
            "--ci",
            "passed",
            "--state-dir",
            str(state_dir),
        ],
    )
    amended_head = _amend_file(repo, "app.txt", "feature\nfix from github review\n")

    exit_code, status = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--show-status", "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert status["review_ladder"] == "pending"
    assert status["next_action"] == "github_review"
    assert status["current_head"] == status["reviewed_head"] != amended_head
    assert status["Action"]["cmd"].endswith(f"review.py --id {public_id} --github-review")

    def fail_github_review(*args: object, **kwargs: object) -> int:
        raise AssertionError("--github-review must not run before amended head signoff")

    monkeypatch.setattr(review, "_run_github_review", fail_github_review)
    _, blocked_github = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--github-review", "--state-dir", str(state_dir)],
    )
    assert blocked_github["next_action"] == "continue"
    assert blocked_github["Action"]["cmd"].endswith(f"review.py --id {public_id}")
    assert "--github-review" not in str(blocked_github["Action"]["cmd"])

    _, rerun = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    assert len(review_calls) == 2
    assert review_calls[1]["step_name"] == "base-signoff"
    assert review_calls[1]["review_scope"]["reviewed_head"] == amended_head
    state = _cycle_payload(state_dir, public_id)
    assert state["validation"]["full_suite"] == "unknown"
    assert state["validation"]["ci"] == "unknown"

    _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _, final_clean = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--deslop-done"]
    )
    _assert_github_handoff(
        final_clean["Action"],
        public_id=public_id,
        state_dir=state_dir,
        blocked_by=["full_suite:pending", "ci:pending"],
    )


def test_mode_rerun_after_pending_github_head_change_reuses_same_id_for_signoff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "signoff-round-1", "signoff-round-2")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/github-head-change-mode-rerun")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, opened = _run_review_after_cleanup(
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
    public_id = str(opened["review"])
    _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    changed_head = _commit_file(
        repo,
        "app.txt",
        "feature\nfix from github review\n",
        "fix github review finding",
    )

    exit_code, resumed = _run_review_after_cleanup(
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
    assert len(review_calls) == 2
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["identity"]["head"] == changed_head
    assert state["review_heads"]["last_fix_head"] == changed_head
    assert state["github_review"]["status"] == "unknown"


@pytest.mark.windows_cli
def test_patch_equivalent_rebase_after_cleanup_keeps_local_signoff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "signoff-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    base_at_review = _commit_file(repo, "README.md", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/green-base-drift")
    original_head = _commit_file(repo, "src/app.txt", "feature\n", "feature")

    _, opened = _run_review_after_cleanup(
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
    public_id = str(opened["review"])
    _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _run_review_after_cleanup(monkeypatch, ["--id", public_id, "--deslop-done"])

    _git(repo, "checkout", "main")
    current_base = _commit_file(repo, "docs/notes.md", "main notes\n", "main moves")
    _git(repo, "checkout", "feature/green-base-drift")
    _git(repo, "rebase", "main")
    rebased_head = _git(repo, "rev-parse", "HEAD")

    exit_code, resumed = _run_review_after_cleanup(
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
    assert len(review_calls) == 1
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["stage"] == "review-green"
    assert state["identity"]["head"] == rebased_head
    assert state["identity"]["merge_base"] == current_base
    assert state["deslop"]["status"] == "closed"
    assert state["deslop"]["reviewed_head"] == original_head
    assert state["base_drift"] == {
        "status": "ignored_no_path_overlap",
        "recorded_merge_base": base_at_review,
        "current_merge_base": current_base,
        "reviewed_head": original_head,
        "current_head": rebased_head,
        "base_changed_path_count": 1,
        "base_changed_paths": ["docs/notes.md"],
        "overlap_paths": [],
        "patch_equivalent": True,
        "equivalent_reviewed_head": rebased_head,
    }


def test_github_result_after_amend_requires_same_id_signoff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_deslop(monkeypatch)
    _stub_review(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/github-result-amend")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, opened = _run_review_after_cleanup(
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
    public_id = str(opened["review"])
    _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    amended_head = _amend_file(repo, "app.txt", "feature\nfix before github result\n")

    _, result = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--github-result", "clean", "--state-dir", str(state_dir)],
    )

    assert result["review_ladder"] == "pending"
    assert result["next_action"] == "continue"
    assert result["Action"]["cmd"].endswith(f"review.py --id {public_id}")
    assert "--github-review" not in str(result["Action"]["cmd"])
    state = _cycle_payload(state_dir, public_id)
    assert state["review_heads"]["last_fix_head"] == amended_head
    assert state["github_review"]["status"] == "unknown"


def test_mode_rerun_after_pending_review_amend_reuses_existing_cycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "phase_review-round-1", output="[P1] Concrete regression.")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir, include_deep=True)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/deslop-amend")
    original_head = _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review_after_cleanup(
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
    state = _cycle_payload(state_dir, public_id)
    assert state["stage"] == "decision-pending"
    assert state["deslop"]["status"] == "tracked"
    assert state["identity"]["head"] == original_head
    assert len(deslop_calls) == 0

    amended_head = _amend_file(repo, "app.txt", "feature\nfix from deslop\n")
    assert amended_head != original_head

    exit_code, resumed = _run_review_after_cleanup(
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
    assert len(deslop_calls) == 1
    assert len(review_calls) == 2
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["identity"]["head"] == amended_head
    assert state["review_heads"]["head"] == amended_head
    assert state["rounds"][0]["reviewed_head"] == amended_head

    exit_code, restarted = _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--restart-mode",
            "deep",
            "--reason",
            "rerun deeper after amended continuation",
            "--state-dir",
            str(state_dir),
        ],
    )
    assert exit_code == 0
    assert restarted["review"] != public_id
    assert len(deslop_calls) == 1


def test_mode_rerun_allows_non_overlapping_merge_base_drift_without_rerunning_deslop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "phase_review-round-1", output="[P1] Concrete regression.")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    base_at_review = _commit_file(repo, "README.md", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/base-drift")
    original_head = _commit_file(repo, "src/app.txt", "feature\n", "feature")

    _, created = _run_review_after_cleanup(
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
    assert len(deslop_calls) == 0

    _git(repo, "checkout", "main")
    current_base = _commit_file(repo, "docs/notes.md", "main notes\n", "main moves")
    _git(repo, "checkout", "feature/base-drift")
    _git(repo, "rebase", "main")
    rebased_head = _git(repo, "rev-parse", "HEAD")
    assert rebased_head != original_head

    exit_code, resumed = _run_review_after_cleanup(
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
    assert len(deslop_calls) == 1
    assert len(review_calls) == 2
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["identity"]["head"] == rebased_head
    assert state["identity"]["merge_base"] == current_base
    assert state["rounds"][0]["reviewed_head"] == rebased_head
    assert state["base_drift"] == {
        "status": "ignored_no_path_overlap",
        "recorded_merge_base": base_at_review,
        "current_merge_base": current_base,
        "reviewed_head": original_head,
        "current_head": rebased_head,
        "base_changed_path_count": 1,
        "base_changed_paths": ["docs/notes.md"],
        "overlap_paths": [],
        "patch_equivalent": True,
        "equivalent_reviewed_head": rebased_head,
    }


def test_mode_rerun_after_non_equivalent_base_drift_starts_fresh_cycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    _stub_review(monkeypatch, "phase_review-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "README.md", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/base-drift-edit")
    _commit_file(repo, "src/app.txt", "feature\n", "feature")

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
    old_id = str(created["review"])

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
    assert len(deslop_calls) == 0
    state = _cycle_payload(state_dir, str(fresh["review"]))
    assert state["identity"]["head"] == edited_head
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 2


def test_mode_rerun_after_initial_review_commit_reuses_cycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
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

    _, created = _run_review_after_cleanup(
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
    old_id = str(created["review"])
    new_head = _commit_file(repo, "app.txt", "feature\nnew work\n", "continue feature")

    exit_code, fresh = _run_review_after_cleanup(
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
    assert len(deslop_calls) == 1
    state = _cycle_payload(state_dir, old_id)
    assert state["identity"]["head"] == new_head
    assert len(review_calls) == 2
    assert state["rounds"][-1]["reviewed_head"] == new_head
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1


def test_mode_rerun_after_overlapping_merge_base_drift_preserves_pending_cycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    _stub_review(monkeypatch, "phase_review-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "one\ntwo\nthree\nfour\n", "base")
    _git(repo, "checkout", "-b", "feature/base-overlap")
    _commit_file(repo, "app.txt", "one\ntwo\nthree\nfeature\n", "feature")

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
    old_id = str(created["review"])

    _git(repo, "checkout", "main")
    _commit_file(repo, "app.txt", "main\ntwo\nthree\nfour\n", "main moves")
    _git(repo, "checkout", "feature/base-overlap")
    _git(repo, "rebase", "main")
    rebased_head = _git(repo, "rev-parse", "HEAD")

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
    assert len(deslop_calls) == 1
    state = _cycle_payload(state_dir, str(fresh["review"]))
    assert state["identity"]["head"] == rebased_head
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1


def test_mode_rerun_after_initial_review_reset_reuses_cycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    _stub_review(monkeypatch, "phase_review-round-1", output="[P1] Concrete regression.")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    base_head = _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/deslop-reset")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review_after_cleanup(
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
    old_id = str(created["review"])
    _git(repo, "checkout", "-B", "feature/deslop-reset", "main")

    exit_code, fresh = _run_review_after_cleanup(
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
    assert len(deslop_calls) == 1
    state = _cycle_payload(state_dir, old_id)
    assert state["identity"]["head"] == base_head
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1


def test_id_rerun_after_pending_decision_amend_auto_verifies_same_cycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_deslop(monkeypatch)
    review_calls = _stub_review(
        monkeypatch, "phase_review-round-1", "phase_review-round-2", output="[P1] Concrete regression."
    )
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/pending-amend")
    original_head = _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review_after_cleanup(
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
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    state = _cycle_payload(state_dir, public_id)
    assert state["stage"] == "decision-pending"
    assert state["rounds"][0]["reviewed_head"] == original_head

    amended_head = _amend_file(repo, "app.txt", "feature\nfix pending finding\n")
    assert amended_head != original_head

    exit_code, verification = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert verification["review"] == public_id
    assert len(review_calls) == 2
    assert review_calls[1]["step_name"] == "base-signoff"
    state = _cycle_payload(state_dir, public_id)
    assert state["decisions"][0]["command"] == "findings"
    assert state["decisions"][0]["reviewed_head"] == original_head
    assert state["review_heads"]["last_fix_head"] == amended_head
    assert state["rounds"][1]["reviewed_head"] == amended_head
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1


def test_id_rerun_after_pending_decision_equivalent_base_drift_updates_reviewed_head(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_deslop(monkeypatch)
    review_calls = _stub_review(
        monkeypatch, "phase_review-round-1", "phase_review-round-2"
    )
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "README.md", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/pending-base-drift")
    original_head = _commit_file(repo, "app.txt", "feature\n", "feature")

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
    _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])

    _git(repo, "checkout", "main")
    current_base = _commit_file(repo, "docs/notes.md", "main notes\n", "main moves")
    _git(repo, "checkout", "feature/pending-base-drift")
    _git(repo, "rebase", "main")
    rebased_head = _git(repo, "rev-parse", "HEAD")
    assert rebased_head != original_head

    exit_code, reprint = _run_review(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert reprint["review"] == public_id
    assert len(review_calls) == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["stage"] == "decision-pending"
    assert state["identity"]["head"] == rebased_head
    assert state["identity"]["merge_base"] == current_base
    assert state["rounds"][0]["reviewed_head"] == original_head
    assert state["review_heads"]["last_reviewed_head"] == original_head
    assert state["base_drift"]["equivalent_reviewed_head"] == rebased_head

    _, findings = _run_review(
        monkeypatch,
        ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)],
    )
    assert "--fixes-validated" in str(findings["Action"]["choices"])
    state = _cycle_payload(state_dir, public_id)
    assert state["active_findings"]["reviewed_head"] == original_head
    assert state["decisions"][0]["reviewed_head"] == original_head


def test_id_rerun_after_findings_fix_allows_non_overlapping_merge_base_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_deslop(monkeypatch)
    review_calls = _stub_review(
        monkeypatch, "phase_review-round-1", "phase_review-round-2"
    )
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    base_at_review = _commit_file(repo, "README.md", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/fix-after-base-drift")
    reviewed_head = _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review_after_cleanup(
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
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)],
    )

    _git(repo, "checkout", "main")
    current_base = _commit_file(repo, "docs/notes.md", "main notes\n", "main moves")
    _git(repo, "checkout", "feature/fix-after-base-drift")
    _git(repo, "rebase", "main")
    rebased_head = _git(repo, "rev-parse", "HEAD")
    fixed_head = _commit_file(
        repo, "app.txt", "feature\nfix\n", "fix findings after rebase"
    )

    exit_code, verification = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert verification["review"] == public_id
    assert len(review_calls) == 2
    assert review_calls[1]["step_name"] == "base-signoff"
    state = _cycle_payload(state_dir, public_id)
    assert state["identity"]["head"] == fixed_head
    assert state["identity"]["merge_base"] == current_base
    assert state["review_heads"]["last_fix_head"] == fixed_head
    assert (
        state["pending_action"]["fix_verification"]["findings_reviewed_head"]
        == reviewed_head
    )
    assert state["decisions"][0]["reviewed_head"] == reviewed_head
    assert state["rounds"][0]["reviewed_head"] == reviewed_head
    assert state["rounds"][1]["reviewed_head"] == fixed_head
    assert state["base_drift"] == {
        "status": "ignored_no_path_overlap",
        "recorded_merge_base": base_at_review,
        "current_merge_base": current_base,
        "reviewed_head": reviewed_head,
        "current_head": fixed_head,
        "base_changed_path_count": 1,
        "base_changed_paths": ["docs/notes.md"],
        "overlap_paths": [],
        "patch_equivalent": False,
        "equivalent_reviewed_head": rebased_head,
    }


@pytest.mark.parametrize("repeat_review", [True, False])
def test_id_findings_fix_allows_overlapping_base_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    repeat_review: bool,
) -> None:
    _stub_deslop(monkeypatch)
    review_calls = _stub_review(
        monkeypatch, "phase_review-round-1", "phase_review-round-2"
    )
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_compact_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "spec.md", "base\nshared\n", "base")
    _git(repo, "checkout", "-b", "feature/fix-after-overlap")
    _commit_file(repo, "app.txt", "feature\n", "feature")
    reviewed_head = _commit_file(
        repo, "spec.md", "feature\nshared\n", "touch shared spec"
    )

    _, created = _run_review_after_cleanup(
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
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    _git(repo, "checkout", "main")
    _commit_file(repo, "spec.md", "base\nmain moved\n", "main moves shared spec")
    _git(repo, "checkout", "feature/fix-after-overlap")
    _git(repo, "rebase", "main", "-X", "theirs")
    fixed_head = _amend_file(repo, "app.txt", "feature\nfix\n")

    _, findings = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)],
    )
    assert "--fixes-validated" in str(findings["Action"]["choices"])

    if not repeat_review:
        code, _ = _run_review(
            monkeypatch,
            [
                "--id",
                public_id,
                "--fixes-validated",
                "Local P2 outside critical behavior; focused validation passed",
            ],
        )
        assert code == 0
        state = _cycle_payload(state_dir, public_id)
        assert len(review_calls) == 1
        assert state["identity"]["head"] == fixed_head
        assert state["validated_fixes"][-1]["findings_head"] == reviewed_head
        assert state["active_findings"] is None
        return

    exit_code, verification = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )

    assert exit_code == 0
    assert verification["review"] == public_id
    assert len(review_calls) == 2
    assert review_calls[1]["step_name"] == "base-signoff"
    assert review_calls[1]["review_scope"]["reviewed_head"] == fixed_head
    state = _cycle_payload(state_dir, public_id)
    assert state["identity"]["head"] == fixed_head
    assert state["review_heads"]["last_fix_head"] == fixed_head
    assert (
        state["pending_action"]["fix_verification"]["findings_reviewed_head"]
        == reviewed_head
    )
    assert state["decisions"][0]["reviewed_head"] == reviewed_head
    assert state["rounds"][0]["reviewed_head"] == reviewed_head
    assert state["rounds"][1]["reviewed_head"] == fixed_head
    assert len(list((state_dir / "orchestrator" / "cycles").glob("*.json"))) == 1


@pytest.mark.parametrize(
    "mode,github,remaining",
    [
        ("fast", False, False),
        ("base", True, False),
        ("deep", False, True),
    ],
)
def test_validated_fixes_preserve_findings_and_remaining_gates_without_review(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    github: bool,
    remaining: bool,
    git_commands: list[list[str]],
) -> None:
    def emit_error(message: str, **kwargs: object) -> int:
        review.emit_toon({"error": message})
        return 2

    monkeypatch.setattr(review, "emit_error", emit_error)
    calls = _stub_review_with_terminal(monkeypatch, "clean" if github else "findings")
    state_dir = tmp_path / "state"
    config = deepcopy(review.load_config(state_dir))
    steps = [
        {
            "name": "base-signoff",
            "count": 2,
            "model_ref": "signoff_base_model",
            "rerun_on_findings": True,
        }
    ]
    if remaining:
        steps.append(
            {"name": "final-signoff", "count": 2, "model_ref": "signoff_deep_model"}
        )
    config["orchestrator"]["profiles"]["stable"][mode]["steps"] = steps
    monkeypatch.setattr(review, "load_config", lambda _: config)
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature")
    findings_head = _commit_file(repo, "app.txt", "feature\n", "feature")
    _, opened = _run_review(
        monkeypatch,
        [
            "--mode",
            mode,
            "--cd",
            str(repo),
            "--base",
            "main",
            "--skip-deslop",
            "--state-dir",
            str(state_dir),
        ],
    )
    public_id = str(opened["review"])
    if github:
        _run_review(monkeypatch, ["--id", public_id, "--github-result", "findings"])
    else:
        assert _cycle_payload(state_dir, public_id)["stage"] == "decision-pending"
        _run_review(monkeypatch, ["--id", public_id, "--decision", "findings"])
    before = _cycle_payload(state_dir, public_id)
    assert before["stage"] == "fix-pending"

    # No committed fix, empty commits, dirty fixes and a different branch cannot close findings.
    def close() -> tuple[int, dict[str, object]]:
        return _run_review(
            monkeypatch,
            [
                "--id",
                public_id,
                "--fixes-validated",
                "Docs/test-only; relevant checks passed",
            ],
        )

    assert close()[0] == 2
    _git(repo, "commit", "--allow-empty", "-m", "empty")
    assert close()[0] == 2
    (repo / "app.txt").write_text("fixed\n")
    assert close()[0] == 2
    fix_head = _commit_file(repo, "app.txt", "fixed\n", "fix")
    _git(repo, "checkout", "-b", "other")
    assert close()[0] == 2
    _git(repo, "checkout", "feature")
    if github:
        # An unrelated saved follow-up can share this cycle's GitHub source round ID.
        round_state_dir = state_dir / "orchestrator" / "review-rounds"
        historic = {
            "round_id": "historic-followup",
            "review_scope": {
                "source_round_id": before["active_findings"]["round_id"],
                "commit": "historic-findings-head",
                "reviewed_head": "historic-fix-head",
            },
            "status": "completed",
            "runs": [],
        }
        write_round(round_state_dir, historic)
        write_round(round_state_dir, {
            **historic,
            "round_id": "other-cycle-followup",
            "review_scope": {
                **historic["review_scope"],
                "cycle_key": "orc-other-cycle",
                "commit": findings_head,
                "reviewed_head": fix_head,
            },
        })
    git_commands.clear()
    code, closed = close()
    assert code == 0
    assert len(git_commands) <= 10, git_commands
    assert len(calls) == 1
    state = _cycle_payload(state_dir, public_id)
    assert state["rounds"] == before["rounds"]
    assert state["decisions"] == before["decisions"]
    assert state["validated_fixes"][-1]["findings_head"] == findings_head
    assert state["validated_fixes"][-1]["head"] == fix_head
    assert state["active_findings"] is None
    assert state["validation"]["focused"] == "passed"
    assert state["validation"]["full_suite"] == "unknown"
    assert state["validation"]["ci"] == "unknown"
    assert state["stage"] == ("created" if remaining else "review-green")
    if remaining:
        assert state["pending_action"]["step_index"] == 1
    elif github:
        assert state["github_review"]["status"] == "waived"
        assert closed["next_action"] == "validation"
    else:
        assert closed["next_action"] == "none"
    _, status = _run_review(monkeypatch, ["--id", public_id, "--show-status"])
    assert status["review_ladder"] != "invalidated"
    assert len(calls) == 1


@pytest.mark.parametrize("checkpoint", [
    "exhausted", "idle", "running", "unconsumed", "wsl-unc-unconsumed", "contract",
])
def test_validated_fixes_close_checkpoints_without_spending_or_bypassing_review(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, checkpoint: str
) -> None:
    wsl_alias = checkpoint == "wsl-unc-unconsumed"
    if wsl_alias:
        monkeypatch.setenv("WSL_DISTRO_NAME", "ReviewTest")
    repo, state_dir, before, _ = _automatic_findings_cycle(
        tmp_path, prior_count=3 if checkpoint == "exhausted" else 0
    )
    (repo / "tests").mkdir()
    head = _commit_file(repo, "tests/test_fixture.py", "fixed\n", "fixture fix")
    if checkpoint not in {"exhausted", "contract"}:
        before = review.mark_fix_detected(before, head=head)
        assert before["stage"] == "followup-pending"
    if checkpoint == "contract":
        before = review.record_contract_conflict(before, conflict="scope")
    round_state_dir = state_dir / "orchestrator" / "review-rounds"
    if wsl_alias:
        with monkeypatch.context() as other_distro:
            other_distro.setenv("WSL_DISTRO_NAME", "OtherReviewTest")
            unrelated = make_round_id("deep_review", review_cwd=repo)
    else:
        unrelated = make_round_id("deep_review", review_cwd=tmp_path / "other-project" / repo.name)
    write_round(round_state_dir, {"round_id": unrelated, "status": "completed"})
    load_round = review.load_round

    def read_followup(directory, round_id):
        assert round_id != unrelated, "opened unrelated worktree review history"
        return load_round(directory, round_id)

    monkeypatch.setattr(review, "load_round", read_followup)
    if checkpoint in {"running", "unconsumed", "wsl-unc-unconsumed"}:
        round_id = make_round_id("base_review", review_cwd=repo)
        if wsl_alias:
            unc = PureWindowsPath(f"//wsl.localhost/ReviewTest{repo.as_posix()}")
            legacy_digest = blake2s(str(unc).encode(), digest_size=3).hexdigest()
            round_id = make_round_id("base_review").replace(
                "base_review-", f"base_review-{repo.name}-{legacy_digest}-", 1,
            )
        write_round(round_state_dir, {
            "round_id": round_id,
            "review_scope": {
                "source_round_id": "automatic",
                "cycle_key": before["cycle_key"],
            },
            "status": "running" if checkpoint == "running" else "completed",
            "runs": [{"pid": os.getpid()}] if checkpoint == "running" else [],
        })
    before = review.save_cycle(state_dir, before)
    monkeypatch.setattr(review, "emit_error", lambda message, **kwargs: review.emit_toon({"error": message}) or 2)
    code, result = _run_review(monkeypatch, [
        "--id", before["public_id"], "--fixes-validated",
        "Test-only fixture correction preserves coverage; owning tests passed",
        "--state-dir", str(state_dir),
    ])
    saved = _cycle_payload(state_dir, before["public_id"])
    if checkpoint in {"running", "unconsumed", "wsl-unc-unconsumed", "contract"}:
        assert code == 2
        if checkpoint.endswith("unconsumed"):
            assert "inspect the unconsumed follow-up review" in str(result["error"])
        assert saved == before
        return
    assert code == 0
    assert saved["active_findings"] is None
    assert saved["rounds"] == before["rounds"]
    assert saved["decisions"] == before["decisions"]
    for field in ("accepted_findings_heads", "continue_used", "decisions"):
        assert saved["convergence"][field] == before["convergence"][field]
    assert saved["stage"] == "created"
    assert saved["review_progress"]["next_step_index"] == 1
    assert saved["validation"]["ci"] == saved["validation"]["full_suite"] == "unknown"
    assert saved["github_review"] == before["github_review"]
    assert saved["validated_fixes"][-1]["findings_head"] == before["active_findings"]["reviewed_head"]
    if checkpoint == "exhausted":
        again = review.record_findings_decision(saved, round_id="remaining-signoff", lane="review_base", reviewed_head=head, reviewed_tree="new-tree")
        assert again["stage"] == "decision-required"
        with pytest.raises(ValueError, match="CONTINUE is available once"):
            review.record_convergence_decision(again, decision="CONTINUE")


def test_validated_fixes_block_legacy_github_followup_after_retry_claim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo, state_dir, state, _ = _automatic_findings_cycle(
        tmp_path, final_step=True, pending=True
    )
    clean = review.record_clean_decision(state, round_id="automatic", lane="review_base")
    findings = review.record_github_result(clean, result="findings")
    source_id = findings["active_findings"]["round_id"]
    head = _commit_file(repo, "app.py", "fixed\n", "fix")
    pending = review.mark_fix_detected(findings, head=head)
    round_state_dir = state_dir / "orchestrator" / "review-rounds"
    write_round(round_state_dir, {
        "round_id": "legacy-followup",
        "review_scope": {"source_round_id": source_id},
        "status": "completed",
        "runs": [],
    })
    pending["pending_action"]["round_id"] = "legacy-followup"
    review.save_cycle(state_dir, pending)

    write_round(round_state_dir, {
        "round_id": "retry",
        "review_scope": {"source_round_id": source_id, "cycle_key": pending["cycle_key"]},
        "status": "sampled",
        "runs": [],
    })
    pending["pending_action"]["round_id"] = "retry"
    review.save_cycle(state_dir, pending, claim_followup=True)
    # Another writer can still have a snapshot from before the claim was saved.
    before = review.save_cycle(state_dir, pending)
    monkeypatch.setattr(review, "emit_error", lambda message, **kwargs: review.emit_toon({"error": message}) or 2)
    code, result = _run_review(monkeypatch, [
        "--id", before["public_id"], "--fixes-validated", "Focused checks passed",
        "--state-dir", str(state_dir),
    ])
    assert code == 2
    assert "inspect the unconsumed follow-up review" in str(result["error"])
    assert _cycle_payload(state_dir, before["public_id"]) == before


def test_clean_followup_note_does_not_leak_to_later_review_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_deslop(monkeypatch)
    _stub_review(
        monkeypatch,
        "phase_review-round-1",
        "phase_review-round-2",
        "phase_review-round-3",
    )
    _stub_followup(monkeypatch, "followup-round-1")
    config = deepcopy(review.load_config(tmp_path / "state"))
    config["orchestrator"]["profiles"]["stable"]["deep"]["steps"] = [
        {
            "name": "base-signoff",
            "count": 1,
            "model_ref": "signoff_deep_model",
            "rerun_on_findings": True,
        },
        {"name": "final-sweep", "count": 1, "model_ref": "signoff_deep_model"},
    ]
    monkeypatch.setattr(review, "load_config", lambda state_dir: config)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/signoff-note-stale")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "deep",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    public_id = str(created["review"])
    _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])
    _run_review(
        monkeypatch,
        ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)],
    )
    _commit_file(repo, "app.txt", "fixed\n", "fix signoff finding")
    _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])

    _, rerun_ready = _run_review(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )

    assert rerun_ready["Action"]["note"] == (
        "Clean follow-up is not final signoff; run review step 1/2 base-signoff "
        "before treating the review as green."
    )

    _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])
    _, final_step_ready = _run_review(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )

    assert set(dict(final_step_ready["Action"])) == {"cmd"}
    state = _cycle_payload(state_dir, public_id)
    assert state["pending_action"] == {
        "kind": "run-review-step",
        "step_index": 1,
        "step": "final-sweep",
    }


@pytest.mark.parametrize("verdict,remaining", [("clean", False), ("clean", True), ("findings", False)])
def test_followup_automatic_verdict_releases_owned_round(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, verdict: str, remaining: bool
) -> None:
    _stub_review(monkeypatch, "initial-round")
    calls = _stub_followup(monkeypatch, "followup-round", terminal_command=verdict)
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    config = deepcopy(review.load_config(state_dir))
    config["orchestrator"]["profiles"]["stable"]["deep"]["steps"] = [
        {"name": "initial", "count": 1, "model_ref": "signoff_base_model"}
    ] + ([{"name": "remaining", "count": 1, "model_ref": "signoff_base_model"}] if remaining else [])
    monkeypatch.setattr(review, "load_config", lambda _: config)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/automatic-followup")
    _commit_file(repo, "app.txt", "feature\n", "feature")
    _, created = _run_review(monkeypatch, ["--mode", "deep", "--skip-deslop", "--cd", str(repo), "--base", "main", "--state-dir", str(state_dir)])
    public_id = str(created["review"])
    _run_review(monkeypatch, ["--id", public_id, "--decision", "findings"])
    _commit_file(repo, "app.txt", "fixed\n", "fix")

    code, _ = _run_review(monkeypatch, ["--id", public_id])

    assert code == 0
    if verdict == "findings":
        assert _cycle_payload(state_dir, public_id)["stage"] == "decision-pending"
        _run_review(monkeypatch, ["--id", public_id, "--decision", "findings"])
    completed = _cycle_payload(state_dir, public_id)
    assert completed["stage"] == ("fix-pending" if verdict == "findings" else "created" if remaining else "review-green")
    assert completed["decisions"][-1]["command"] == verdict
    assert completed["decisions"][-1]["round_id"] == "followup-round"
    assert "wrapper_pid" not in dict(completed.get("pending_action") or {})
    assert len(calls) == 1


def test_followup_findings_loops_back_to_fix_pending(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_deslop(monkeypatch)
    _stub_review(monkeypatch, "phase_review-round-1")
    followup_calls = _stub_followup(monkeypatch, "followup-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/followup-findings")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review(
        monkeypatch,
        [
            "--mode",
            "deep",
            "--cd",
            str(repo),
            "--base",
            "main",
            "--state-dir",
            str(state_dir),
        ],
    )
    public_id = str(created["review"])
    _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])
    _run_review(
        monkeypatch,
        ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)],
    )
    _commit_file(repo, "app.txt", "fixed once\n", "fix findings")

    _, followup = _run_review(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    assert "stage" not in followup
    assert len(followup_calls) == 1

    exit_code, findings = _run_review(
        monkeypatch,
        ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)],
    )

    assert exit_code == 0
    assert "stage" not in findings
    assert "--fixes-validated" in str(findings["Action"]["choices"])
    state = _cycle_payload(state_dir, public_id)
    assert state["active_findings"]["round_id"] == "followup-round-1"
    assert state["active_findings"]["lane"] == "review-followup"
    assert state["active_findings"]["previous_round_id"] == "phase_review-round-1"
    assert state["active_findings"]["status"] == "fix-pending"
    assert state["validation"]["review_green"] == "unknown"

    exit_code, reprint = _run_review(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    assert exit_code == 0
    assert "stage" not in reprint
    assert len(followup_calls) == 1


def test_validation_flags_do_not_run_expensive_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    deslop_calls = _stub_deslop(monkeypatch)
    review_calls = _stub_review(monkeypatch, "phase_review-round-1")
    followup_calls = _stub_followup(monkeypatch, "followup-round-1")
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/validation-only")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, created = _run_review_after_cleanup(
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
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)],
    )
    _commit_file(repo, "app.txt", "fixed\n", "fix findings")

    exit_code, payload = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--full-suite", "pending", "--state-dir", str(state_dir)],
    )

    assert exit_code == 0
    assert "stage" not in payload
    assert len(deslop_calls) == 1
    assert len(review_calls) == 1
    assert followup_calls == []
    state = _cycle_payload(state_dir, public_id)
    assert state["validation"]["full_suite"] == "pending"
    assert state["active_findings"]["round_id"] == "phase_review-round-1"


@pytest.mark.parametrize("resume", ["id", "acknowledge", "mode"])
@pytest.mark.parametrize("edit_kind", ["commit", "amend"])
def test_cleanup_edits_precede_first_base_signoff_and_final_fixes_do_not_repeat_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, resume: str, edit_kind: str
) -> None:
    review_calls = _stub_review(monkeypatch, "signoff-1", "signoff-2")
    cleanup_calls = _stub_deslop(monkeypatch)
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    _use_single_step_base_profile(monkeypatch, state_dir)
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/cleanup")
    _commit_file(repo, "app.txt", "feature\n", "feature")
    _, opened = _run_review(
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
    public_id = str(opened["review"])
    assert len(cleanup_calls) == 1
    assert review_calls == []
    assert opened["done"] is False
    assert "--deslop-done" in opened["Action"]["cmd"]
    _run_review(monkeypatch, ["--id", public_id])
    assert review_calls == []
    state = _cycle_payload(state_dir, public_id)
    state["deslop"].update(conformance="MATERIALLY_DRIFTED", decision="findings")
    state["validation"].update(focused="passed", full_suite="passed", ci="passed")
    _write_cycle_payload(state_dir, public_id, state)

    cleanup_head = (
        _amend_file(repo, "app.txt", "simplified\n")
        if edit_kind == "amend"
        else _commit_file(repo, "app.txt", "simplified\n", "cleanup")
    )
    resume_args = (
        ["--mode", "base", "--cd", str(repo), "--base", "main"]
        if resume == "mode"
        else ["--id", public_id]
        + (["--deslop-done"] if resume == "acknowledge" else [])
    )
    _, resumed = _run_review(monkeypatch, resume_args)
    assert resumed["review"] == public_id
    state = _cycle_payload(state_dir, public_id)
    assert state["deslop"]["status"] == "closed"
    assert state["identity"]["head"] == cleanup_head
    assert state["validation"]["review_green"] == "unknown"
    assert state["validation"]["full_suite"] == "unknown"
    assert resumed["done"] is False
    if resume == "acknowledge":
        assert review_calls == []
        _run_review(monkeypatch, ["--id", public_id])
    assert review_calls[0]["review_scope"]["reviewed_head"] == cleanup_head

    _run_review(monkeypatch, ["--id", public_id, "--decision", "findings"])
    fixed_head = _commit_file(repo, "app.txt", "simplified and fixed\n", "signoff fix")
    _run_review(monkeypatch, ["--id", public_id])
    assert len(review_calls) == 2
    assert review_calls[-1]["review_scope"]["reviewed_head"] == fixed_head
    _, green = _run_review(monkeypatch, ["--id", public_id, "--decision", "clean"])
    assert (
        _cycle_payload(state_dir, public_id)["validation"]["review_green"] == "passed"
    )
    _run_review(monkeypatch, ["--id", public_id])
    assert len(cleanup_calls) == 1
    assert _cycle_payload(state_dir, public_id)["deslop"]["status"] == "closed"


def test_fast_manual_github_findings_keeps_re_review_action(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_review(monkeypatch, "signoff-round-1", "signoff-round-2")

    _stub_deslop(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/fast-github-findings")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, opened = _run_review_after_cleanup(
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
    public_id = str(opened["review"])
    _, clean = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _, clean = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--deslop-done"]
    )
    assert "Action" not in clean

    exit_code, github_findings = _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--github-result",
            "findings",
            "--github-note",
            "GitHub found a stale replay bug.",
            "--state-dir",
            str(state_dir),
        ],
    )
    assert exit_code == 0
    assert github_findings["github_review"] == "findings"
    assert "--fixes-validated" in str(github_findings["Action"]["choices"])

    _commit_file(repo, "app.txt", "feature\nfixed\n", "fix github finding")
    _, signoff = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    assert "--decision clean" in _assert_decision_action(signoff["Action"])["clean"]
    assert len(review_calls) == 2
    assert review_calls[1]["step_name"] == "base-signoff"

    _, final_clean = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _, final_clean = _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--deslop-done"]
    )
    _assert_github_handoff(
        final_clean["Action"],
        public_id=public_id,
        state_dir=state_dir,
        blocked_by=["full_suite:unknown", "ci:unknown"],
    )
    assert (
        final_clean["Action"]["note"]
        == "GitHub findings were fixed and locally signed off; request GitHub review again."
    )


def test_stale_decision_renders_current_action_without_mutating_cycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_review(monkeypatch)

    _stub_deslop(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, payload = _run_review_after_cleanup(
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
    public_id = str(payload["review"])
    _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )
    _run_review_after_cleanup(
        monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)]
    )
    _run_review_after_cleanup(monkeypatch, ["--id", public_id, "--deslop-done"])
    before = _cycle_payload(state_dir, public_id)

    exit_code, stale = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "findings", "--state-dir", str(state_dir)],
    )

    assert exit_code == 0
    assert stale["status"] == "decision_not_pending"
    assert stale["decision"] == "findings"
    assert "already advanced past that decision" in str(stale["note"])
    assert "No further action is pending" in str(stale["note"])
    assert "Action" not in stale
    assert _cycle_payload(state_dir, public_id) == before
    assert len(review_calls) == 1

    exit_code, validation = _run_review_after_cleanup(
        monkeypatch,
        [
            "--id",
            public_id,
            "--decision",
            "clean",
            "--full-suite",
            "passed",
            "--ci",
            "passed",
            "--state-dir",
            str(state_dir),
        ],
    )

    assert exit_code == 0
    assert validation["status"] == "decision_not_pending"
    state = _cycle_payload(state_dir, public_id)
    assert state["validation"]["full_suite"] == "passed"
    assert state["validation"]["ci"] == "passed"


def test_stale_decision_persists_auto_resume_transition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review_calls = _stub_review(monkeypatch, output="[P1] Concrete regression.")

    _stub_deslop(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/stale-decision")
    _commit_file(repo, "app.txt", "feature\n", "feature")

    _, payload = _run_review_after_cleanup(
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
    public_id = str(payload["review"])
    _commit_file(repo, "app.txt", "feature\nfix\n", "fix finding")

    exit_code, stale = _run_review_after_cleanup(
        monkeypatch,
        ["--id", public_id, "--decision", "clean", "--state-dir", str(state_dir)],
    )

    assert exit_code == 0
    assert stale["status"] == "decision_not_pending"
    assert stale["decision"] == "clean"
    assert "Continue with Action.cmd" in str(stale["note"])
    assert "Action.override" in str(stale["note"])
    assert "--decision" not in str(stale["Action"]["cmd"])
    state = _cycle_payload(state_dir, public_id)
    assert state["stage"] == "created"
    assert state["pending_action"]["kind"] == "run-review-step"
    assert state["decisions"][0]["command"] == "findings"
    assert state["review_heads"]["last_fix_head"] == _git(repo, "rev-parse", "HEAD")
    assert len(review_calls) == 1


def test_decision_pending_with_missing_metadata_still_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_review(monkeypatch)

    _stub_deslop(monkeypatch)
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    _commit_file(repo, "app.txt", "base\n", "base")

    _, payload = _run_review_after_cleanup(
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
    public_id = str(payload["review"])
    state = _cycle_payload(state_dir, public_id)
    state["pending_action"] = {"kind": "decision"}
    state["rounds"][0].pop("lane", None)
    _write_cycle_payload(state_dir, public_id, state)

    errors: list[str] = []
    monkeypatch.setattr(
        review, "emit_error", lambda message, **kwargs: errors.append(str(message)) or 2
    )
    monkeypatch.setattr(review, "default_state_dir", lambda **_kwargs: state_dir)
    monkeypatch.setattr(
        sys, "argv", ["review.py", "--id", public_id, "--decision", "clean"]
    )

    assert review.main() == 2
    assert errors[-1] == "no decision is pending for this review cycle"
    assert _cycle_payload(state_dir, public_id) == state


@pytest.mark.windows_cli
def test_changed_pr_patch_reuses_id_and_reviews_only_delta(monkeypatch, tmp_path):
    calls = _stub_review_with_terminal(monkeypatch, "clean", "clean", "clean", "clean",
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


def _interaction_cycle(tmp_path: Path) -> tuple[Path, Path, str]:
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    _init_repo(repo)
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
        "app.py",
        "def a():\n    return 1\n\ndef b():\n    return 20\n",
        "base changes",
    )
    _git(repo, "checkout", "feature/interaction")
    _git(repo, "rebase", "main")
    return repo, state_dir, state["public_id"]


def _stub_interaction(monkeypatch: pytest.MonkeyPatch, *, verdict: str | None = "clean", interrupt: bool = False) -> list:
    calls = []
    def run(**kwargs):
        calls.append(kwargs)
        if "on_round_started" in kwargs:
            kwargs["on_round_started"]({"round_id": "interaction-round"})
            if interrupt:
                write_round(kwargs["state_dir"] / "orchestrator" / "review-rounds", {
                    "round_id": "interaction-round", "status": "running", "runs": []})
                raise RuntimeError("interrupted")
        result = {"round_id": "interaction-round", "status": "completed", "blocked": False,
                "reviewed_head": _git(kwargs["review_cwd"], "rev-parse", "HEAD"),
                "runs": [{"status": "completed", "review_status": "completed", "terminal_command": verdict,
                          "reviewer_output": f"Review result: {verdict}" if verdict else "The diff was not inspected."}]}
        result["review_scope"] = kwargs.get("review_scope") or {"reviewed_head": result["reviewed_head"]}
        write_round(kwargs["state_dir"] / "orchestrator" / "review-rounds", result)
        return result
    monkeypatch.setattr(review_suite_arena, "run_orchestrator_followup_review_step", run)
    monkeypatch.setattr(review_suite_arena, "resume_orchestrator_review_step", run)
    return calls


def test_base_interaction_clean_receipt_and_new_head_reflags(monkeypatch, tmp_path):
    repo, state_dir, public_id = _interaction_cycle(tmp_path)
    calls = _stub_interaction(monkeypatch)
    args = ["--id", public_id, "--state-dir", str(state_dir)]
    code, status = _run_review(
        monkeypatch, [*args, "--check-base-interaction", "--cd", str(repo)]
    )
    assert code == 0
    assert status["base_interaction"]["check"] is False
    assert status["base_interaction"]["status"] == "checked"
    assert status["base_interaction"]["receipt"]["round_id"] == "interaction-round"
    assert _cycle_payload(state_dir, public_id)["review_patch"][
        "reviewed_head"
    ] != _git(repo, "rev-parse", "HEAD")
    _run_review(monkeypatch, [*args, "--check-base-interaction"])
    assert len(calls) == 1
    _git(repo, "commit", "--allow-empty", "-m", "new head")
    _, status = _run_review(monkeypatch, [*args, "--show-status"])
    assert status["base_interaction"]["status"] == "checked"
    assert status["accepted_head"] != _git(repo, "rev-parse", "HEAD")
    _run_review(monkeypatch, args)
    _, status = _run_review(monkeypatch, [*args, "--show-status"])
    assert status["base_interaction"]["check"] is True
    assert status["base_interaction"]["status"] == "outstanding"


@pytest.mark.parametrize("github_head", ["original", "current"])
def test_equivalent_patch_with_older_followup_exposes_remaining_gates(
    monkeypatch, tmp_path, github_head, git_commands
):
    repo, state_dir, public_id = _interaction_cycle(tmp_path)
    state = _cycle_payload(state_dir, public_id)
    original_head = state["review_heads"]["last_reviewed_head"]
    state["review_heads"]["last_followup_head"] = _git(repo, "rev-parse", f"{original_head}^")
    state["mode"]["effective"] = "base"
    state["convergence"].update(
        accepted_findings_heads=[{"head": f"historical-{i}"} for i in range(3)],
        continue_used=True, decision="CONTINUE", reason="budget_exhausted",
        decisions=[{"decision": "CONTINUE", "reason": "budget_exhausted"}],
    )
    _write_cycle_payload(state_dir, public_id, state)
    historical = deepcopy(state)
    current = _git(repo, "rev-parse", "HEAD")
    calls = _stub_interaction(monkeypatch)
    args = ["--id", public_id, "--state-dir", str(state_dir)]

    code, status = _run_review(monkeypatch, [*args, "--check-base-interaction"])
    assert code == 0
    assert status["base_interaction"]["status"] == "checked"
    assert status["review_ladder"] == "pending"
    assert status["reviewed_head"] == original_head
    assert status["accepted_head"] == current
    assert status["next_action"] == "github_review"
    git_commands.clear()
    _, resumed = _run_review(monkeypatch, args)
    assert len(git_commands) <= 19, git_commands
    assert resumed["next_action"] == "github_review"
    assert not resumed["done"]
    assert len(calls) == 1

    # Both a carried receipt and a new exact-head receipt leave current checks due.
    state = _cycle_payload(state_dir, public_id)
    state = review.record_github_result(
        state, result="clean",
        reviewed_head=original_head if github_head == "original" else current,
    )
    _write_cycle_payload(state_dir, public_id, state)
    _, status = _run_review(monkeypatch, args)
    assert status["next_action"] == "validation"
    assert not status["done"]
    _, status = _run_review(monkeypatch, [*args, "--full-suite", "passed", "--ci", "passed"])
    assert status["done"]
    final = _cycle_payload(state_dir, public_id)
    for key in ("review_patch", "convergence", "active_findings"):
        assert final.get(key) == historical.get(key)
    assert final["decisions"][:len(historical["decisions"])] == historical["decisions"]
    for key in ("last_reviewed_head", "last_followup_head"):
        assert final["review_heads"][key] == historical["review_heads"][key]

    # A receipt for C must not clear the interaction on an equivalent later head.
    _git(repo, "commit", "--allow-empty", "-m", "new identity")
    _, status = _run_review(monkeypatch, [*args, "--show-status"])
    assert status["done"] and status["accepted_head"] == current
    _run_review(monkeypatch, args)
    _, status = _run_review(monkeypatch, [*args, "--show-status"])
    assert not status["done"]
    assert status["base_interaction"]["status"] == "outstanding"
    assert status["base_interaction"]["check"]
    assert status["review_ladder"] == "pending"
    assert status["accepted_head"] == _git(repo, "rev-parse", "HEAD")
    assert status["next_action"] == "validation"
    changed = _commit_file(repo, "app.py", "def a():\n    return 30\n\ndef b():\n    return 20\n", "changed patch")
    _, after_change = _run_review(monkeypatch, [*args, "--show-status"])
    assert after_change == status
    assert after_change["accepted_head"] != changed


def test_mode_continuation_preserves_equivalent_signoff_without_base_drift(monkeypatch, tmp_path):
    repo, state_dir, public_id = _interaction_cycle(tmp_path)
    state = _cycle_payload(state_dir, public_id)
    state["mode"]["effective"] = "base"
    _write_cycle_payload(state_dir, public_id, state)
    calls = _stub_interaction(monkeypatch)
    _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir), "--check-base-interaction"])
    _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir)])
    historical = _cycle_payload(state_dir, public_id)
    _git(repo, "commit", "--allow-empty", "-m", "equivalent head")
    code, status = _run_review(monkeypatch, [
        "--mode", "base", "--no-arena", "--cd", str(repo),
        "--base", "main", "--state-dir", str(state_dir),
    ])
    assert code == 0
    assert status["review"] == public_id
    assert status["next_action"] == "github_review"
    assert len(calls) == 1
    final = _cycle_payload(state_dir, public_id)
    for key in ("rounds", "review_progress", "review_patch", "validation", "decisions", "convergence"):
        assert final[key] == historical[key]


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


def test_base_interaction_findings_enter_fix_flow(monkeypatch, tmp_path):
    _, state_dir, public_id = _interaction_cycle(tmp_path)
    _stub_interaction(monkeypatch, verdict="findings")
    initial = _cycle_payload(state_dir, public_id)
    original_receipt = initial["review_patch"]
    initial["validation"]["ci"] = "pending"
    _write_cycle_payload(state_dir, public_id, initial)
    code, status = _run_review(
        monkeypatch,
        ["--id", public_id, "--state-dir", str(state_dir), "--check-base-interaction"],
    )
    assert code == 0
    assert _cycle_payload(state_dir, public_id)["stage"] == "decision-pending"
    real_save = review.save_cycle

    def save_after_ci_finishes(directory, incoming, **kwargs):
        if incoming.get("stage") == "fix-pending":
            latest = _cycle_payload(directory, public_id)
            latest["validation"]["ci"] = "passed"
            real_save(directory, latest, validation_only=True)
        return real_save(directory, incoming, **kwargs)

    monkeypatch.setattr(review, "save_cycle", save_after_ci_finishes)
    code, _ = _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir), "--decision", "findings"])
    assert code == 0
    state = _cycle_payload(state_dir, public_id)
    assert state["stage"] == "fix-pending"
    assert state["active_findings"]["round_id"] == "interaction-round"
    assert state["review_patch"] == original_receipt
    assert state["identity"]["head"] == state["active_findings"]["reviewed_head"]
    assert state["pending_action"]["kind"] == "fix-findings"
    assert state["validation"]["review_green"] == "unknown"
    assert state["validation"]["ci"] == "passed"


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


def test_base_interaction_accepts_completed_inconclusive_round(monkeypatch, tmp_path):
    repo, state_dir, public_id = _interaction_cycle(tmp_path)
    calls = _stub_interaction(monkeypatch, verdict=None)
    args = ["--id", public_id, "--state-dir", str(state_dir)]
    assert _run_review(monkeypatch, [*args, "--check-base-interaction"])[0] == 0
    pending = _cycle_payload(state_dir, public_id)
    assert pending["stage"] == "decision-pending"
    accept = [*args, "--accept-base-interaction", "--reason", "Owner inspected the exact base delta"]
    code, status = _run_review(monkeypatch, accept)
    assert code == 0
    interaction = status["base_interaction"]
    assert interaction["status"] == "overridden"
    assert interaction["check"] is False
    assert interaction["override"] == {
        "reason": "Owner inspected the exact base delta",
        "head": _git(repo, "rev-parse", "HEAD"),
        "base": _git(repo, "rev-parse", "main"),
        "round_id": "interaction-round",
    }
    resolved = _cycle_payload(state_dir, public_id)
    assert resolved["stage"] == "review-green"
    assert "base_interaction_pending" not in resolved
    for key in ("rounds", "decisions", "convergence", "validation"):
        assert resolved[key] == pending[key]
    assert resolved["base_interaction_overrides"][-1]["round_id"] == "interaction-round"
    assert _run_review(monkeypatch, accept)[0] == 0
    assert _cycle_payload(state_dir, public_id)["base_interaction_overrides"] == resolved["base_interaction_overrides"]
    assert len(calls) == 1


@pytest.mark.parametrize("condition", ["running", "findings", "changed-head"])
def test_base_interaction_cannot_accept_other_pending_rounds(monkeypatch, tmp_path, condition, capsys):
    repo, state_dir, public_id = _interaction_cycle(tmp_path)
    _stub_interaction(
        monkeypatch, verdict="findings" if condition == "findings" else None, interrupt=condition == "running"
    )
    args = ["--id", public_id, "--state-dir", str(state_dir)]
    if condition == "running":
        with pytest.raises(RuntimeError, match="interrupted"):
            _run_review(monkeypatch, [*args, "--check-base-interaction"])
    else:
        assert _run_review(monkeypatch, [*args, "--check-base-interaction"])[0] == 0
    if condition == "changed-head":
        _git(repo, "commit", "--allow-empty", "-m", "new head")
    pending = _cycle_payload(state_dir, public_id)
    accept = [*args, "--accept-base-interaction", "--reason", "Owner inspected the base delta"]
    monkeypatch.setattr(sys, "argv", ["review.py", *_without_state_dir_args(monkeypatch, accept)])
    assert review.main() != 0
    assert "cannot override" in capsys.readouterr().out
    assert _cycle_payload(state_dir, public_id) == pending


@pytest.mark.parametrize("first", ["findings", "override"])
def test_base_interaction_resolution_cannot_overwrite_concurrent_decision(monkeypatch, tmp_path, first, capsys):
    _, state_dir, public_id = _interaction_cycle(tmp_path)
    _stub_interaction(monkeypatch, verdict=None)
    args = ["--id", public_id, "--state-dir", str(state_dir)]
    assert _run_review(monkeypatch, [*args, "--check-base-interaction"])[0] == 0
    real_save = review.save_cycle
    reason = "Owner inspected the exact base delta"
    inject = True

    def concurrent_save(directory, incoming, **kwargs):
        nonlocal inject
        if inject and "base_interaction_pending" not in incoming:
            inject = False
            latest = _cycle_payload(directory, public_id)
            if first == "findings":
                decided = review._apply_decision_to_ready_state(latest, "findings", state_dir=directory)
                real_save(directory, decided)
            else:
                assert review._check_base_interaction(latest, state_dir=directory, reason=reason) == 0
        return real_save(directory, incoming, **kwargs)

    monkeypatch.setattr(review, "save_cycle", concurrent_save)
    losing = ["--accept-base-interaction", "--reason", reason] if first == "findings" else ["--decision", "findings"]
    monkeypatch.setattr(sys, "argv", ["review.py", *_without_state_dir_args(monkeypatch, [*args, *losing])])
    assert review.main() != 0
    assert "base interaction round is no longer pending" in capsys.readouterr().out
    state = _cycle_payload(state_dir, public_id)
    if first == "findings":
        assert state["active_findings"]["round_id"] == "interaction-round"
        assert state["stage"] == "fix-pending"
        assert "base_interaction_overrides" not in state
    else:
        assert state["base_interaction_receipt"]["status"] == "overridden"
        assert state["base_interaction_receipt"]["round_id"] == "interaction-round"
        assert state["stage"] == "review-green"
        assert not state.get("active_findings")


def test_base_interaction_resume_collects_existing_round(monkeypatch, tmp_path):
    _, state_dir, public_id = _interaction_cycle(tmp_path)
    calls = _stub_interaction(monkeypatch, interrupt=True)
    args = [
        "--id",
        public_id,
        "--state-dir",
        str(state_dir),
        "--check-base-interaction",
    ]
    with pytest.raises(RuntimeError, match="interrupted"):
        _run_review(monkeypatch, args)
    code, status = _run_review(monkeypatch, args)
    assert code == 0
    assert len(calls) == 2
    assert "on_round_started" not in calls[1]
    assert calls[1]["round_id"] == "interaction-round"
    assert status["base_interaction"]["status"] == "checked"


@pytest.mark.parametrize("head_change", ["none", "equivalent", "patch"])
@pytest.mark.parametrize("round_status", ["completed", "sampled", "failed"])
def test_base_interaction_blocked_retry_preserves_concurrent_validation(monkeypatch, tmp_path, head_change, round_status, capsys):
    repo, state_dir, public_id = _interaction_cycle(tmp_path)
    original = _cycle_payload(state_dir, public_id)
    original["validation"].update(full_suite="pending", ci="pending")
    _write_cycle_payload(state_dir, public_id, original)
    calls = []
    real_save = review.save_cycle
    def concurrent_save(directory, incoming, **kwargs):
        if incoming.get("stage") == "decision-pending":
            latest = orchestrator_store.load_cycle_by_public_id(directory, public_id)
            latest["validation"].update(full_suite="passed", ci="passed")
            real_save(directory, latest)
        return real_save(directory, incoming, **kwargs)
    monkeypatch.setattr(review, "save_cycle", concurrent_save)
    def run(**kwargs):
        calls.append(kwargs)
        round_id = f"interaction-{len(calls)}"
        kwargs["on_round_started"]({"round_id": round_id})
        blocked = len(calls) == 1
        runs = [{"status": "completed", "review_status": "failed" if blocked else "completed", "grade_blocked": blocked,
                 "terminal_command": "clean", "reviewer_output": "Review result: clean"}]
        write_round(state_dir / "orchestrator" / "review-rounds", {
            "round_id": round_id, "status": round_status if blocked else "completed", "runs": runs})
        return {"round_id": round_id, "status": "completed", "blocked": blocked,
                "runs": runs, "reviewed_head": _git(repo, "rev-parse", "HEAD")}
    monkeypatch.setattr(review_suite_arena, "run_orchestrator_followup_review_step", run)
    args = ["--id", public_id, "--state-dir", str(state_dir)]
    code, _ = _run_review(monkeypatch, [*args, "--check-base-interaction"])
    assert code == 0
    state = _cycle_payload(state_dir, public_id)
    assert state["validation"]["ci"] == "passed"
    assert state["validation"]["full_suite"] == "passed"
    assert state["base_interaction_pending"]["round_id"] == "interaction-1"
    if head_change == "patch":
        _commit_file(repo, "app.py", (repo / "app.py").read_text().replace("return 10", "return 11"), "change patch")
        monkeypatch.setattr(sys, "argv", ["review.py", "--id", public_id, "--check-base-interaction"])
        assert review.main() != 0
        assert "PR patch changed" in capsys.readouterr().out
        state = _cycle_payload(state_dir, public_id)
        assert "base_interaction_pending" not in state
        assert state["stage"] == "review-green"
        assert len(calls) == 1
        return
    if head_change == "equivalent":
        _git(repo, "commit", "--allow-empty", "-m", "new head")
    code, status = _run_review(monkeypatch, args)
    assert code == 0
    assert len(calls) == 2
    assert status["base_interaction"]["status"] == "checked"
    assert status["base_interaction"]["receipt"]["round_id"] == "interaction-2"
    assert status["base_interaction"]["receipt"]["binding"]["head"] == _git(repo, "rev-parse", "HEAD")


def test_base_interaction_not_required_without_base_drift(monkeypatch, tmp_path):
    repo, state_dir = tmp_path / "repo", tmp_path / "state"
    _init_repo(repo)
    base = _commit_file(repo, "README.md", "base\n", "base")
    _git(repo, "checkout", "-b", "feature/new-file")
    head = _commit_file(repo, "new.py", "print(1)\n", "feature")
    state = review.create_cycle(cwd=repo, base="main", branch="feature/new-file", head=head,
        merge_base=base, requested_mode="fast", effective_mode="fast", selection="auto", effective_selection="stable")
    state = review.record_clean_decision(state, round_id="original", lane="review_base", reviewed_head=head)
    state["stage"] = "review-green"
    state["validation"].update(full_suite="passed", ci="passed", head=head)
    state = orchestrator_store.save_cycle(state_dir, state)
    assert state["review_patch"]["reviewed_head"] == head
    git_commands = []
    popen = subprocess.Popen

    def count_git(command, *args, **kwargs):
        if command[0] == "git":
            git_commands.append(command)
        return popen(command, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(subprocess, "Popen", count_git)
        code, status = _run_review(context, ["--id", state["public_id"], "--state-dir", str(state_dir), "--show-status"])
    assert code == 0
    assert status["done"] is True
    assert status["base_interaction"]["status"] == "not_required"
    assert git_commands == []

    calls = _stub_interaction(monkeypatch)
    code, status = _run_review(monkeypatch, ["--id", state["public_id"], "--state-dir", str(state_dir), "--check-base-interaction"])
    assert code == 0
    assert status["base_interaction"]["status"] == "not_required"
    assert calls == []

    args = ["--id", state["public_id"], "--state-dir", str(state_dir)]
    _git(repo, "commit", "--allow-empty", "-m", "equivalent head")
    carried_head = _git(repo, "rev-parse", "HEAD")
    _run_review(monkeypatch, [*args, "--check-base-interaction"])
    _, carried = _run_review(monkeypatch, [*args, "--show-status"])
    assert carried["accepted_head"] == carried_head != head
    _git(repo, "reset", "--hard", head)
    _run_review(monkeypatch, args)
    _, restored = _run_review(monkeypatch, [*args, "--show-status"])
    assert restored["accepted_head"] == head
    assert restored["done"]


@pytest.mark.parametrize("verdict", ["clean", "findings"])
def test_validation_save_keeps_check_completed_after_validation_loaded(monkeypatch, tmp_path, verdict):
    _, state_dir, public_id = _interaction_cycle(tmp_path)
    _stub_interaction(monkeypatch, verdict=verdict)
    record = review._record_validation_status
    def concurrently_complete(state, args):
        stale = record(state, args)
        with monkeypatch.context() as context:
            context.setattr(review, "_show_status", lambda *args, **kwargs: 0)
            assert review._check_base_interaction(state, state_dir=state_dir, reason=None) == 0
        return stale
    monkeypatch.setattr(review, "_record_validation_status", concurrently_complete)
    code, status = _run_review(monkeypatch, ["--id", public_id, "--state-dir", str(state_dir), "--full-suite", "passed", "--ci", "passed"])
    assert code == 0
    state = _cycle_payload(state_dir, public_id)
    assert state["validation"]["ci"] == "passed"
    if verdict == "clean":
        assert state["base_interaction_receipt"]["status"] == "checked"
        assert status["done"] is True
    else:
        assert state["stage"] == "decision-pending"
        assert state["pending_action"]["round_id"] == "interaction-round"
        assert status["done"] is False
