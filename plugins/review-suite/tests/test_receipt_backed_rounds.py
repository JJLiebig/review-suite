from contextlib import nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import review_reviewer_turn
import review_suite_arena as arena
import review_suite_local as local
from review_suite_core import reviewer_runtime
from review_suite_core.findings_tool import respond
from review_suite_core.patch_identity import reviewed_receipt
from test_review_orchestrator_cli import _commit_file, _git, _init_repo


@pytest.mark.parametrize(("graded", "omit_receipt", "delta", "exit_code"), [
    (False, False, False, None), (True, False, False, None), (True, True, False, None),
    (False, False, True, None), (False, False, False, 23), (True, False, False, -15),
])
def test_orchestrated_round_uses_bound_receipts(tmp_path, monkeypatch, graded, omit_receipt, delta, exit_code):
    blocked = omit_receipt or exit_code is not None
    repository = tmp_path / "repo"
    _init_repo(repository)
    if delta:
        _commit_file(repository, "removed.py", "one\n", "base file")
    base = _commit_file(repository, "src.py", "before\n", "base")
    if delta:
        previous_head = _commit_file(repository, "removed.py", "one\ntwo\nthree\n", "previous patch")
        _git(repository, "rm", "removed.py")
    head = _commit_file(repository, "src.py", "one\ntwo\nthree\n", "reviewed")
    state_dir = tmp_path / "state"
    variants = [{"id": key, "model": "gpt-6.2-sol", "reasoning_effort": "low",
                 "state": "active"} for key in ("one", "two")]
    roster = {"settings": {}, "variants": variants}
    scope = {"base": "branch-base", "merge_base": base, "reviewed_head": head}
    if delta:
        scope["patch_delta"] = reviewed_receipt({"identity": {
            "cwd": str(repository), "base": "branch-base", "merge_base": base, "head": previous_head,
        }})
        assert isinstance(scope["patch_delta"]["patch"], dict)
    expected_launches = 1 if delta else 2
    finding = {
        "severity": "P1", "path": "removed.py" if delta else "src.py",
        "line": 3, "text": "Wrong input is accepted.",
    }
    started = []
    launches = []
    monkeypatch.setattr(local, "_base_review_scope", lambda **_: (scope, "base"))
    monkeypatch.setattr(local, "_ensure_base_review_has_committed_diff_or_clean_worktree", lambda **_: None)
    monkeypatch.setattr(local, "ensure_clean_git_worktree", lambda *args, **kwargs: None)
    monkeypatch.setattr(local, "current_head", lambda _: scope["reviewed_head"])
    monkeypatch.setattr(local, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    monkeypatch.setattr(local, "_apply_capacity_cooldowns", lambda **_: [])
    monkeypatch.setattr(arena, "apply_review_cost_delta_best_effort", lambda **_: None)
    monkeypatch.setattr(arena, "_validate_benchmarked_review_runtime", lambda **_: None)
    monkeypatch.setattr(arena, "load_roster", lambda *args, **kwargs: roster)
    monkeypatch.setattr(local, "_current_arena_roster", lambda *args: roster)
    monkeypatch.setattr(local, "arena_launch_guard", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(arena, "select_pair", lambda **_: {
        "round_id": "arena-round", "status": "sampled", "selection_mode": "configured",
        "runs": [{"slot": slot, "variant_id": variant["id"], **variant}
                 for slot, variant in zip(("alpha", "bravo"), variants)],
    })

    def launch_provider(backend, model, effort, root, turn, target, *args):
        assert (target.base, target.commit_end) == (base, head)
        return ["fake-provider", str(turn)], None, None

    def fake_provider(command, *, input, **kwargs):
        assert input.count("mcp__findings__file") == 1
        reminder = input.startswith(reviewer_runtime.SUBMISSION_REMINDER)
        assert reminder or f"{base[:7]}..{head[:7]}" in input
        assert base not in input and head not in input
        if delta and not reminder:
            assert f"git diff --binary {base[:7]} {previous_head[:7]}" in input
            assert previous_head not in input
        turn = Path(command[1])
        target = json.loads((turn / "target.json").read_text())
        assert (target["base"], target["head"]) == (base, head)
        if delta:
            assert target["previous_head"] == previous_head
        slot = turn.parent.name
        if exit_code is not None and slot == "bravo":
            if exit_code < 0:
                kwargs["stderr"].write(b"Review was interrupted. private stderr")
            kwargs["stdout"].write(b'{"type":"turn.failed","error":{"message":"private error"}}')
            return subprocess.CompletedProcess(command, exit_code)
        if not (omit_receipt and slot == "bravo"):
            reply = respond(turn, {"method": "tools/call", "params": {
                "name": "file", "arguments": {"records": [finding] if slot == "alpha" else []},
            }})
            assert not reply.get("isError")
        # Deliberately contradict the submitted finding. The round must use the receipt.
        output = "\n".join(map(json.dumps, [
            {"type": "thread.started", "thread_id": f"session-{slot}"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Review result: clean"}},
            {"type": "turn.completed", "usage": {"output_tokens": 4}},
        ]))
        kwargs["stdout"].write(output.encode())
        return subprocess.CompletedProcess(command, 0)

    def fake_child(**kwargs):
        request = json.loads(kwargs["stdin_text"])
        slot_dir = Path(request["slot_dir"])
        launches.append(slot_dir)
        output = io.StringIO()
        with monkeypatch.context() as context, redirect_stdout(output):
            context.setattr(sys, "stdin", io.StringIO(kwargs["stdin_text"]))
            assert review_reviewer_turn.main() == int(blocked and slot_dir.name == "bravo")
        stdout = tmp_path / f"{slot_dir.name}.stdout"
        stderr = tmp_path / f"{slot_dir.name}.stderr"
        stdout.write_text(output.getvalue())
        stderr.write_text("")
        return SimpleNamespace(process=SimpleNamespace(pid=len(launches)),
                               stdout_path=stdout, stderr_path=stderr)

    waiting = {}

    def is_running(pid):
        if pid:
            assert len(launches) == expected_launches
        waiting[pid] = waiting.get(pid, 0) + 1
        return pid == 2 and waiting[pid] == 1

    monkeypatch.setattr(reviewer_runtime, "_launch", launch_provider)
    monkeypatch.setattr(reviewer_runtime, "subprocess", SimpleNamespace(run=fake_provider))
    monkeypatch.setattr(local, "launch_captured_child_process", fake_child)
    monkeypatch.setattr(local, "_process_is_running", is_running)
    kwargs = dict(lane="review", task_class="base_review", step_name="correctness",
                  review_cwd=repository, state_dir=state_dir, sqlite_path=tmp_path / "state.sqlite",
                  review_scope=scope, task_id="task", progress_interval_seconds=30,
                  allow_unsafe_windows_wsl_fallback=False, on_round_started=started.append)
    if graded:
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "private-claude-session")
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        kwargs["implementation"] = {**scope, "model": "gpt-6.3-astra", "harness": "codex"}
    result = arena.run_orchestrated_arena_round(**kwargs) if graded else arena.run_orchestrator_review_step(
        **kwargs, reviewer_count=2, model="gpt-6.2-sol", reasoning_effort="low", service_tier=None,
    )
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    monkeypatch.setenv("CODEX_THREAD_ID", "different-grader")
    round_dir = Path(started[0]["round_state_dir"])
    payload = local.load_round(round_dir, result["round_id"])
    alpha = payload["runs"][0]
    assert payload["status"] == "completed"
    assert alpha["session_id"] == "session-alpha"
    assert alpha["submissions"] == {"file": [finding]}
    assert alpha["usage"] == {"output_tokens": 4}
    assert alpha["terminal_command"] == "findings"
    assert finding["text"] in alpha["reviewer_output"]
    assert Path(alpha["reviewer_turn_dir"]).is_dir()
    assert result["needs_grade"] is (graded and not blocked)
    assert result["blocked"] is blocked
    if delta:
        assert len(payload["runs"]) == 1
        assert payload["review_scope"]["patch_delta"] == scope["patch_delta"]
    elif exit_code is not None:
        public = io.StringIO()
        with redirect_stdout(public):
            arena.cmd_show_round(SimpleNamespace(state_dir=round_dir, round_id=result["round_id"], json=True))
        peer, failed = json.loads(public.getvalue())["runs"]
        assert peer["reviewer_output"] == alpha["reviewer_output"]
        assert failed["grade_blocked"]
        assert failed["grade_block_reason"] == ("review_interrupted" if exit_code < 0 else "reviewer_failed")
        diagnostic = "signal 15" if exit_code < 0 and os.name == "posix" else f"code {exit_code}"
        assert diagnostic in failed["reviewer_output"]
        assert "private" not in failed["reviewer_output"]
    elif omit_receipt:
        bravo = payload["runs"][1]
        assert "terminal_command" not in bravo
        assert bravo["grade_blocked"]
        assert bravo["session_id"] == "session-bravo"
        # The original turn and its one submission reminder.
        assert bravo["usage"] == {"output_tokens": 8}
        assert Path(bravo["reviewer_turn_dir"]).is_dir()
    else:
        bravo = payload["runs"][1]
        assert launches[0] != launches[1]
        assert bravo["terminal_command"] == "clean"
        assert bravo["submissions"] == {"file": []}
        assert local.usable_output_slots(payload) == {"alpha", "bravo"}
        if graded:
            assert payload["assessment_required"] is True
            record = local.build_record_from_grade(
                round_payload=payload, roster=roster,
                rubric=local.load_rubric(local.default_rubric_path()),
                task_id="task", rating_pool_id="pool", rank_groups=["alpha", "bravo"],
                basis="valid_findings_vs_none", shared_note=None,
                judgments={"defects": ["P2=alpha.1"]},
            )
            assert local.save_benchmark_record(state_dir, record)
            saved, = local.read_jsonl(state_dir / local.RUN_LOG_FILENAME)
            assert saved["provenance_v1"] == {
                "implementation": {"model": "gpt-6.3-astra", "harness": "codex"},
                "caller": {"harness": "claude"},
            }
            assert record["placement_v1"]["groups"] == [["one"], ["two"]]
            assert saved["assessment_v1"] == {
                "source": "caller",
                "reviews": {
                    "one": {"status": "assessed", "false_alarms": 0},
                    "two": {"status": "empty", "false_alarms": 0},
                },
                "defects": [{"severity": "P2", "reviewers": ["one"]}],
            }
            assert record["runs"][0]["reviewer_output"] == alpha["reviewer_output"]
    recovered = arena.resume_orchestrator_review_step(
        round_id=result["round_id"], lane="review", step_name="correctness", review_cwd=repository,
        state_dir=state_dir, round_state_dir=round_dir, sqlite_path=tmp_path / "state.sqlite",
        task_id="task", progress_interval_seconds=30, grading_required=graded,
    )
    assert recovered == result
    assert len(launches) == expected_launches


def test_receipt_reviewer_stall_uses_live_transport_artifacts(tmp_path):
    stdout = tmp_path / "stdout.json"
    stderr = tmp_path / "stderr.txt"
    stdout.write_text('{"type":"thread.started"}\n')
    stderr.write_text("ERROR: Reconnecting... 5/5\n")
    now = 10_000
    os.utime(stdout, (now, now))
    os.utime(stderr, (now + 1, now + 1))
    run = {"reviewer_turn_dir": str(tmp_path)}
    assert local._transport_stalled(
        run, now_epoch=now + 1 + local.TRANSPORT_STALL_GRACE_SECONDS,
    ) == "reconnect_exhausted_no_output"
    os.utime(stdout, (now + 2, now + 2))
    assert local._transport_stalled(
        run, now_epoch=now + 2 + local.TRANSPORT_STALL_GRACE_SECONDS,
    ) is None


def test_arena_reroll_cannot_mix_receipts_from_different_patches(tmp_path, monkeypatch):
    monkeypatch.setattr(arena, "load_roster", lambda *args, **kwargs: {"variants": []})
    monkeypatch.setattr(arena, "build_reroll_slot_payload", lambda **kwargs: {})
    monkeypatch.setattr(arena, "load_round", lambda *args: {
        "receipt_backed": True, "review_cwd": str(tmp_path),
        "review_scope": {"base": "main", "merge_base": "original", "reviewed_head": "head"},
    })
    monkeypatch.setattr(arena, "merge_base", lambda cwd, base, head: "changed")
    args = arena.build_parser().parse_args([
        "reroll-slot", "--round-id", "arena-round", "--slot", "alpha",
        "--base", "other-branch", "--state-dir", str(tmp_path / "state"),
    ])
    with pytest.raises(ValueError):
        arena.cmd_reroll_slot(args)


def test_interrupted_worker_recovers_native_session_and_validated_filing(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    head = _commit_file(repo, "example.py", "one\n", "reviewed")
    (tmp_path / "target.json").write_text(json.dumps({"root": str(repo), "head": head, "base": None}))
    (tmp_path / "stdout.json").write_text(
        '{"type":"thread.started","thread_id":"native"}\n{"type":"unfinished'
    )
    findings = [{"severity": "P2", "path": "example.py", "line": 1, "text": "Fixture finding."}]
    assert not respond(tmp_path, {"method": "tools/call", "params": {
        "name": "file", "arguments": {"records": findings},
    }}).get("isError")
    collected = local._collect_completed_run_from_artifacts(
        item={"slot": "alpha", "variant_id": "codex", "reviewer_slot_dir": str(tmp_path.parent),
              "reviewer_turn_dir": str(tmp_path), "stdout_path": str(tmp_path / "empty-wrapper")},
        indexed={"codex": {"model": "gpt-6.2-sol", "reasoning_effort": "low"}},
        sqlite_path=tmp_path / "unused.sqlite", review_cwd=tmp_path, transport_stalled=True,
    )
    assert collected["session_id"] == "native"
    assert collected["submissions"] == {"file": findings}
    assert collected["grade_block_reason"] == "review_transport_stalled"
    assert "terminal_command" not in collected


@pytest.mark.parametrize(("model", "code", "reason"), [
    ("claude::claude-sonnet-5-5", 17, "claude_review_failed"),
    ("opencode::opencode-go/glm-5.4", 17, "opencode_review_failed"),
    ("opencode::opencode-go/glm-5.4", 0, "reviewer_failed"),
])
def test_silent_backend_exit_preserves_block_reason(tmp_path, monkeypatch, model, code, reason):
    monkeypatch.setattr(reviewer_runtime, "_launch", lambda *args: (["fake"], None, None))
    monkeypatch.setattr(reviewer_runtime, "resolve_ref", lambda *args: "head")
    monkeypatch.setattr(reviewer_runtime.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, code))
    request = dict(slot_dir=str(tmp_path / "slot"), review_root=str(tmp_path / "repo"), model=model,
                   reasoning_effort="low", prompt="Review.", turn_id="a" * 32)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    stdout = tmp_path / "wrapper.json"
    with stdout.open("w") as output, redirect_stdout(output):
        assert review_reviewer_turn.main() == 1
    run = local._collect_completed_run_from_artifacts(
        item={"slot": "alpha", "variant_id": "one", "reviewer_slot_dir": request["slot_dir"],
              "reviewer_turn_dir": str(tmp_path / "slot" / request["turn_id"]), "stdout_path": str(stdout)},
        indexed={"one": {"model": model, "reasoning_effort": "low"}},
        sqlite_path=tmp_path / "unused.sqlite", review_cwd=tmp_path,
    )
    assert run["grade_block_reason"] == reason
    assert run["status_summary"].endswith(f"Reviewer process exited with code {code}.")
    if code == 0:
        assert "expected session" in run["status_summary"]


def test_opencode_transport_error_keeps_arena_cooldown(tmp_path):
    (tmp_path / "stdout.json").write_text(json.dumps({
        "type": "error", "error": {"name": "APIError", "data": {"message": "connection reset"}},
    }))
    run = local._collect_completed_run_from_artifacts(
        item={"slot": "alpha", "variant_id": "open", "reviewer_slot_dir": str(tmp_path.parent),
              "reviewer_turn_dir": str(tmp_path), "stdout_path": str(tmp_path / "empty-wrapper")},
        indexed={"open": {"model": "opencode::opencode-go/glm-5.4", "reasoning_effort": "low"}},
        sqlite_path=tmp_path / "unused.sqlite", review_cwd=tmp_path,
    )
    cooldown, = local._apply_capacity_cooldowns(
        state_dir=tmp_path, round_payload={"runs": [run], "task_class": "base_review", "arena_round": True},
    )
    assert cooldown["reason"] == "opencode_review_failed"


def test_codex_unsupported_model_blocks_configured_variant(tmp_path):
    error = {"type": "turn.failed", "error": {
        "message": "This model is not supported when using Codex with a ChatGPT account.",
    }}
    (tmp_path / "stdout.json").write_text(json.dumps(error))
    collected = local._collect_completed_run_from_artifacts(
        item={"slot": "alpha", "variant_id": "codex", "reviewer_slot_dir": str(tmp_path.parent),
              "reviewer_turn_dir": str(tmp_path), "stdout_path": str(tmp_path / "empty-wrapper")},
        indexed={"codex": {"model": "gpt-6.2-sol", "reasoning_effort": "low"}},
        sqlite_path=tmp_path / "unused.sqlite", review_cwd=tmp_path,
    )
    assert collected["grade_block_reason"] == "selected_model_not_supported"


@pytest.mark.parametrize(("model", "error"), [
    ("opencode::opencode-go/glm-5.4",
     {"type": "error", "error": {"name": "APIError", "data": {"message": "429 Too Many Requests"}}}),
    ("gpt-6.2-sol", {"type": "turn.failed", "error": {"message": "Selected model is at capacity."}}),
])
def test_capacity_retry_reads_provider_error_when_wrapper_was_interrupted(tmp_path, monkeypatch, model, error):
    (tmp_path / "stdout.json").write_text(json.dumps(error))
    run = {"slot": "alpha", "variant_id": "open", "reviewer_slot_dir": str(tmp_path.parent),
           "reviewer_turn_dir": str(tmp_path), "stdout_path": str(tmp_path / "empty-wrapper"),
           "transport_stalled": True}
    monkeypatch.setattr(local, "write_round", lambda *args: None)
    monkeypatch.setattr(local, "time", SimpleNamespace(sleep=lambda _: None))
    launches = []

    def replace_child(**kwargs):
        kwargs["run"]["stdout_path"] = str(tmp_path / "retry-wrapper")
        launches.append(dict(kwargs["run"]))

    monkeypatch.setattr(local, "_launch_reviewer_process", replace_child)
    kwargs = dict(round_payload={"runs": [run]}, run=run, state_dir=tmp_path, review_cwd=tmp_path,
                  indexed={"open": {"model": model}})
    assert local._maybe_retry_capacity_run(**kwargs)
    assert not local._maybe_retry_capacity_run(**kwargs)
    assert len(launches) == 1
    assert "transport_stalled" not in launches[0]


@pytest.mark.parametrize(("result", "reason", "eligible"), [
    ({"missing_receipt": True, "session_id": "native"}, "missing_reviewer_output", True),
    ({"backend_error": "adapter", "preflight": True}, "review_tooling_failure", False),
])
def test_arena_only_marks_provider_missing_output_for_cooldown(tmp_path, result, reason, eligible):
    stdout = tmp_path / "wrapper.json"
    stdout.write_text(json.dumps({**result, "error": "Specific diagnostic"}))
    collected = local._collect_completed_run_from_artifacts(
        item={"slot": "alpha", "variant_id": "open", "reviewer_slot_dir": str(tmp_path.parent),
              "reviewer_turn_dir": str(tmp_path), "stdout_path": str(stdout)},
        indexed={"open": {"model": "opencode::opencode-go/glm-5.4", "reasoning_effort": "low"}},
        sqlite_path=tmp_path / "unused.sqlite", review_cwd=tmp_path,
    )
    assert collected["grade_block_reason"] == reason
    assert collected["cooldown_eligible"] is eligible
    assert collected["status_summary"] == "Specific diagnostic"


def test_confirmation_child_claim_and_result_survive_caller_restart(tmp_path, monkeypatch):
    slot = tmp_path / "alpha"
    slot.mkdir()
    turn_id = "e3f077cae9ef4ee884bc036ea22d98df"
    turn = slot / turn_id
    request = json.dumps({
        "slot_dir": str(slot), "review_root": str(tmp_path / "repo"), "turn_id": turn_id,
        "confirmation": {"reviewer_session_id": "native"},
    })
    provider_calls = []

    def provider(**kwargs):
        provider_calls.append(kwargs)
        turn.mkdir()
        return {
            "turn_dir": turn, "session_id": "native",
            "submissions": {"resolve": [[1, "withdraw"]]}, "usage": {"output_tokens": 9},
        }

    monkeypatch.setattr(review_reviewer_turn, "run_reviewer_turn", provider)
    for _ in range(2):
        monkeypatch.setattr(sys, "stdin", io.StringIO(request))
        assert review_reviewer_turn.main() == 0
    assert len(provider_calls) == 1
    assert int(turn.with_suffix(".pid").read_text()) == os.getpid()
    assert local._read_reviewer_turn({
        "stdout_path": str(turn / "result.json"), "reviewer_turn_dir": str(turn),
    }, "gpt-6.2-sol")["submissions"] == {"resolve": [[1, "withdraw"]]}
