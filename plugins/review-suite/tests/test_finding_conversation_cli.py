import json
import os
import re
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from cli_commands import assert_grade_command, command_args
from test_review_orchestrator_cli import _git, _commit_file, _init_repo
import review as launcher
import review_orchestrator as review
import review_suite_runtime_bootstrap
import review_suite_arena
import review_suite_local
from review_suite_core import format_command, orchestrator_runner, review_branch_status, reviewer_runtime
from review_suite_core.orchestrator_store import load_cycle_by_public_id
from review_suite_local import write_round


REVIEW_ID = "rvw_conversation"
FINDING = {
    "severity": "P1",
    "path": "app.txt",
    "line": 1,
    "text": "The result is incorrect.",
}


@pytest.fixture
def flow(monkeypatch, tmp_path, capsys):
    repo = tmp_path / "review repo"
    _init_repo(repo)
    _commit_file(repo, "base.txt", "base", "base")
    _git(repo, "switch", "-c", "change")
    _commit_file(repo, "app.txt", "first", "patch")
    state_dir = tmp_path / "state"
    monkeypatch.setenv("REVIEW_SUITE_STATE_DIR", str(state_dir))
    monkeypatch.setattr(review, "default_state_dir", lambda **_: state_dir)
    monkeypatch.setattr(review_suite_runtime_bootstrap, "bootstrap_runtime", lambda _: None)
    rounds = []
    responses = []
    turns = []
    resolves = {}
    native_usage = {}
    closed = []
    during_turn = []
    before_collection = []
    after_start = []
    arena = {"enabled": False}

    def run_step(**kwargs):
        rounds.append(kwargs)
        round_id = f"round-{len(rounds)}"
        round_dir = kwargs["state_dir"] / "orchestrator" / "review-rounds"
        scope = kwargs["review_scope"]
        info = dict(
            round_id=round_id,
            round_state_dir=str(round_dir),
            reviewed_head=scope["reviewed_head"],
        )
        kwargs["on_round_started"](info)
        for check in after_start:
            check()
        runs = []
        response = responses.pop(0)
        for slot, findings in zip(("alpha", "bravo", "charlie"), response, strict=False):
            slot_dir = round_dir / "sessions" / round_id / slot
            slot_dir.mkdir(parents=True)
            runs.append(
                dict(
                    slot=slot,
                    reviewer_slot_dir=str(slot_dir),
                    session_id=f"{round_id}-{slot}",
                    review_status="failed" if findings is None else "completed",
                    blocked=findings is None,
                    grade_blocked=findings is None,
                    submissions={} if findings is None else {"file": findings},
                    model=kwargs["model"],
                    reasoning_effort=kwargs["reasoning_effort"],
                )
            )
        write_round(
            round_dir,
            {
                "round_id": round_id,
                "task_class": kwargs["task_class"],
                "review_scope": scope,
                "status": "completed",
                "runs": runs,
                "receipt_backed": True,
                "arena_round": arena["enabled"],
                "grading_required": arena["enabled"],
            },
        )
        for check in before_collection:
            check()
        return {
            **info,
            "status": "completed",
            "runs": [],
            "blocked": any(findings is None for findings in response),
            "arena_round": arena["enabled"],
            "grading_required": arena["enabled"],
        }

    def resume(**launch):
        kwargs = json.loads(launch["stdin_text"])
        kwargs["slot_dir"] = Path(kwargs["slot_dir"])
        turns.append(kwargs)
        for read_status in during_turn:
            read_status()
        turn = kwargs["slot_dir"] / kwargs["turn_id"]
        turn.with_suffix(".pid").write_text("-1")
        turn.mkdir()
        response = resolves[kwargs["session_id"]]
        if isinstance(response, reviewer_runtime.ReviewerTurnError):
            result = {**response.result, "error": str(response)}
        else:
            result = {
                "submissions": response,
                "session_id": kwargs["session_id"],
                "usage": native_usage.get(kwargs["session_id"], {"output_tokens": 7}),
            }
        result["turn_dir"] = str(turn)
        (turn / "result.json").write_text(json.dumps(result))
        stdout_path, stderr_path = turn / "wrapper.stdout", turn / "wrapper.stderr"
        stdout_path.touch()
        stderr_path.touch()
        return SimpleNamespace(process=SimpleNamespace(wait=lambda: 0), stdout_path=stdout_path, stderr_path=stderr_path)

    def close(**kwargs):
        import shutil
        closed.append(kwargs["session_id"])
        shutil.rmtree(kwargs["slot_dir"])

    real_receipt_step = review_suite_arena.run_receipt_review_step
    monkeypatch.setattr(orchestrator_runner, "run_review_step", run_step)
    monkeypatch.setattr(review_suite_arena, "run_receipt_review_step", run_step)
    monkeypatch.setattr(review.conversation, "launch_captured_child_process", resume)
    monkeypatch.setattr(reviewer_runtime, "close_reviewer_session", close)

    def cli(*args, code=0, raw=False):
        argv = ["--id", REVIEW_ID, *args]
        if args[:1] == ("reply",):
            argv = ["reply", "--id", REVIEW_ID, *args[1:]]
        emitted = []
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", ["review.py", *argv])
            if not raw:
                patch.setattr(review, "emit_toon", lambda payload: emitted.append(payload))
            capsys.readouterr()
            entrypoint = review.main if "--show-status" in args else launcher.main
            assert entrypoint() == code
        captured = capsys.readouterr()
        sys.stderr.write(captured.err)
        output = captured.out
        if raw or code not in (0, 3) or args[:2] == ("--show-status", "--json") or args[:1] == ("--show-findings",):
            return output
        if emitted:
            return emitted[-1]
        # Existing state assertions use operator status after exercising the
        # real command. Worker output is tested directly via raw=True.
        with monkeypatch.context() as patch:
            patch.setattr(review, "emit_toon", lambda payload: emitted.append(payload))
            match = re.search(r"^review: (rvw_[a-z0-9]+)$", output, re.MULTILINE)
            state = load_cycle_by_public_id(state_dir, match[1] if match else REVIEW_ID)
            review._show_status(state, state_dir=state_dir)
        return emitted[-1]

    def branch_status(*, as_json=True):
        # A separate checkout launcher can defer unrelated Windows migration
        # tests because their process check cannot inspect its isolated state env.
        with monkeypatch.context() as patch:
            patch.setattr(review_branch_status, "default_state_dir", lambda: state_dir)
            patch.setattr(sys, "argv", [
                "review.py",
                "--status", "--cd", str(repo), "--base", "main",
                *(("--json",) if as_json else ()),
            ])
            capsys.readouterr()
            assert review.main() == 0
            return capsys.readouterr().out

    def run_command(command, **values):
        _, _, *args = command_args(command)
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", ["review.py", *(values.get(arg, arg) for arg in args)])
            assert launcher.main() == 0
        return capsys.readouterr().out

    return {
        "repo": repo,
        "real_receipt_step": real_receipt_step,
        "run_command": run_command,
        "responses": responses,
        "rounds": rounds,
        "cli": cli,
        "turns": turns,
        "resolves": resolves,
        "native_usage": native_usage,
        "closed": closed,
        "during_turn": during_turn,
        "before_collection": before_collection,
        "after_start": after_start,
        "branch_status": branch_status,
        "arena": arena,
        "state_dir": state_dir,
        "state": lambda: load_cycle_by_public_id(state_dir, REVIEW_ID),
        "start": lambda mode="fast", *, skip_deslop=True, raw=False, code=0: cli(
            "--cd",
            str(repo),
            "--base",
            "main",
            "--mode",
            mode,
            *(("--skip-deslop",) if skip_deslop else ()),
            "--no-arena", raw=raw, code=code,
        ),
    }


def branch_start_command(flow):
    value = re.search(r"^  cmd: (.+)$", flow["branch_status"](as_json=False), re.M)[1]
    return json.loads(value) if value.startswith('"') else value


def assert_finding(output, finding_id, finding):
    line = next(line for line in output.splitlines() if line.startswith(f"#{finding_id} "))
    header = f"#{finding_id} {finding['severity']} {finding['path']}:{finding['line']}"
    assert re.match(rf"{re.escape(header)}[^\w\s]*\s", line)
    assert finding["text"] in line[len(header):]


def assert_branch_status(flow, by_id, *fields):
    branch = json.loads(flow["branch_status"]())
    keys = ("status", "next_action", "done", "comments", *fields)
    assert {key: branch[key] for key in keys} == {
        key: by_id[key][:7] if key == "accepted_head" else by_id[key] for key in keys
    }
    assert branch["branch"] == "change"
    assert branch["head"] == _git(flow["repo"], "rev-parse", "HEAD")[:7]


def test_bare_id_runs_clean_base_deslop_and_signoff_in_one_call(flow, monkeypatch):
    repo = flow["repo"]
    monkeypatch.chdir(repo)
    _git(repo, "update-ref", "refs/remotes/origin/main", "main")
    _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    flow["responses"].extend([[[], []], [[]], [[]]])
    output = flow["cli"](raw=True)
    assert f"reply --id {REVIEW_ID}" in output
    assert "--full-suite FULL_SUITE_STATUS --ci CI_STATUS" in output
    assert "--github" not in output
    assert [step["step_name"] for step in flow["rounds"]] == ["base-signoff", "deslop", "final-signoff"]


@pytest.mark.orchestrator_cli
@pytest.mark.windows_cli
@pytest.mark.parametrize("has_findings", [False, True])
def test_branch_status_start_drives_review_to_the_next_worker_action(flow, has_findings, monkeypatch):
    mirrored = []
    pr_open = False

    def sync_pr_comment(state, **kwargs):
        if pr_open:
            mirrored.append(state["public_id"])

    monkeypatch.setattr(review.pr_comment, "sync_pr_comment", sync_pr_comment)
    flow["responses"].extend([[[FINDING] if has_findings else [], []], [[]], [[]]])
    start_command = branch_start_command(flow)
    assert "--id" not in start_command
    run_command = flow["run_command"]
    output = run_command(start_command)

    if has_findings:
        finding, guidance, reply_command = output.splitlines()
        assert_finding(finding, 1, FINDING)
        assert guidance.strip()
        public_id = re.search(r"reply --id (rvw_[a-z0-9]+)", reply_command)[1]
        assert len(flow["rounds"]) == 1
        assert mirrored == []
        pr_open = True
        assert run_command(start_command) == output
        assert len(flow["rounds"]) == 1
        assert mirrored == [public_id]
        flow["resolves"]["round-1-alpha"] = {"resolve": [[1, "withdraw"]]}
        payload = '[[1,"rejected","Outside deployment"]]'
        output = run_command(reply_command, JSON_ARRAY=payload)

    _, command = output.splitlines()
    assert "--github" not in output
    handoff_id = re.search(r"reply --id (rvw_[a-z0-9]+)", command)[1]
    if has_findings:
        assert handoff_id == public_id
    status_command = command.split(" reply ")[0] + f" --id {handoff_id} --show-status --json"
    before = json.loads(run_command(status_command))
    assert before["next_action"] == "validation"
    live = json.loads(flow["branch_status"]())
    assert live["next_action"] == "validation"
    assert live["done"] is before["done"] is False
    output = run_command(command, FULL_SUITE_STATUS="passed", CI_STATUS="passed")
    head = _git(flow["repo"], "rev-parse", "HEAD")
    assert output == f"done: accepted {head[:7]}\n"
    after = json.loads(run_command(status_command))
    assert after["next_action"] == "none"
    assert after["accepted_head"] == head
    assert_branch_status(flow, after, "accepted_head")

    (flow["repo"] / "app.txt").write_text("uncommitted edit", encoding="utf-8")
    result = run_command(status_command.removesuffix(" --show-status --json"))
    assert "done: accepted" not in result
    assert json.loads(run_command(status_command))["accepted_head"] == head
    assert [step["step_name"] for step in flow["rounds"]] == ["base-signoff", "deslop", "final-signoff"]


def test_completed_cycles_prioritize_live_acceptance_and_allow_a_fresh_start(flow):
    repo = flow["repo"]
    flow["responses"].extend([[[], []], [[], []], [[], []]])
    first_head = _git(repo, "rev-parse", "HEAD")
    assert flow["start"](raw=True) == f"done: accepted {first_head[:7]}\n"
    second_head = _commit_file(repo, "app.txt", "second patch", "second")
    args = [sys.executable, "review.py", "--cd", str(repo), "--base", "main", "--mode", "fast", "--no-arena", "--skip-deslop"]
    run = flow["run_command"]
    assert run(format_command([*args, "--id", "rvw_secondreview"])) == f"done: accepted {second_head[:7]}\n"

    _git(repo, "reset", "--hard", first_head)
    status = json.loads(flow["branch_status"]())
    assert status["review"] == REVIEW_ID
    assert status["accepted_head"] == first_head[:7]

    latest_head = _commit_file(repo, "app.txt", "third patch", "third")
    (repo / "app.txt").write_text("uncommitted edit", encoding="utf-8")
    status = json.loads(flow["branch_status"]())
    assert status["review"] == "rvw_secondreview"
    assert status["next_action"] == "commit_or_stash"
    text_status = flow["branch_status"](as_json=False)
    assert "  cmd:" not in text_status
    _git(repo, "restore", "app.txt")
    assert run(format_command(args)) == f"done: accepted {latest_head[:7]}\n"


def test_deep_review_finishes_with_validation_reply(flow):
    flow["responses"].extend([[[], []], [[], []], [[]]])
    status = flow["start"]("deep")
    assert status["next_action"] == "validation"
    assert status["Action"]["blocked_by"] == ["full_suite:unknown", "ci:unknown"]
    assert "--github" not in status["Action"]["cmd"]
    head = _git(flow["repo"], "rev-parse", "HEAD")
    assert flow["cli"]("reply", "[]", "--full-suite", "passed", "--ci", "passed", raw=True) == (
        f"done: accepted {head[:7]}\n"
    )
    assert_branch_status(flow, json.loads(flow["cli"]("--show-status", "--json")), "accepted_head")


def test_failed_confirmation_stops_before_another_paid_turn(flow):
    cli = flow["cli"]
    flow["responses"].extend([[[FINDING], []], [[]]])
    flow["start"]("base")
    flow["resolves"]["round-1-alpha"] = {}
    with pytest.warns(UserWarning):
        result = cli("reply", '[[1,"rejected","Outside deployment"]]', raw=True, code=3)
    assert result.count(f"--id {REVIEW_ID}") == 1
    assert len(flow["turns"]) == len(flow["rounds"]) == 1

    flow["resolves"]["round-1-alpha"] = {"resolve": [[1, "withdraw"]]}
    assert cli(raw=True).rstrip().endswith("--full-suite FULL_SUITE_STATUS --ci CI_STATUS")
    assert len(flow["turns"]) == len(flow["rounds"]) == 2


def test_combined_round_waits_and_only_comment_bearing_slot_resumes(flow):
    cli = flow["cli"]
    flow["responses"].append([[], [FINDING]])
    listed = flow["start"](raw=True)
    assert flow["closed"] == ["round-1-alpha"]
    assert_finding(listed, 1, FINDING)
    assert "reply --id" in listed
    status = json.loads(cli("--show-status", "--json"))
    assert (status["status"], status["done"], status["comments"]["open"]) == (
        "awaiting_reply",
        False,
        1,
    )
    assert status["next_action"] == "findings_reply"
    assert_branch_status(flow, status)
    flow["resolves"]["round-1-bravo"] = {"resolve": [[1, "withdraw"]]}
    head = _git(flow["repo"], "rev-parse", "HEAD")
    assert len(listed.splitlines()) == 3
    assert cli("reply", '[[1,"rejected","This code is outside the deployed path."]]', raw=True) == (
        f"done: accepted {head[:7]}\n"
    )
    assert [turn["session_id"] for turn in flow["turns"]] == ["round-1-bravo"]
    assert flow["closed"] == ["round-1-alpha", "round-1-bravo"]


def test_grouped_cross_slot_fix_is_atomic_and_findings_keep_independent_ids(flow):
    cli = flow["cli"]
    other = {**FINDING, "text": "A different defect."}
    flow["responses"].extend([
        [[{**FINDING, "path": "aaa.py"}, {**FINDING, "line": 10}],
         [{**FINDING, "path": str(flow["repo"] / FINDING["path"])}, other]],
        [[], []],
    ])
    listed = flow["start"](raw=True)
    assert [line.split()[0] for line in listed.splitlines() if line.startswith("#")] == [
        "#1", "#3", "#4", "#2",
    ]
    assert_finding(listed, 4, other)
    before = flow["state"]()
    fix = _commit_file(flow["repo"], "app.txt", "corrected", "fix")
    for ids, sha in [
        ([1, 3, 4, 2, 1], fix), ([1, 3, 4, 9], fix),
        ([1, 3, 4], fix), ([1, 3, 4, True], fix),
        ([1, 3, 4, 2], "definitely-not-a-sha"),
        ([1, 3, 4, 2], before["identity"]["head"]),
    ]:
        cli("reply", json.dumps([[ids, "fixed", sha, "Correct the result"]]), code=2)
        assert flow["state"]() == before
    for extra in ([], [4, 4]):
        cli("reply", json.dumps([
            [[1, 2, 3, 4], "fixed", fix, "Correct the result"],
            [extra, "rejected", "Outside deployment"],
        ]), code=2)
        assert flow["state"]() == before
    reply = json.dumps([[[1, 3, 4], "fixed", fix[:7], "Correct the result"],
                        [2, "fixed", fix, "Correct the result"]])
    cli("reply", reply, "--ci", "waived", code=2)
    assert flow["state"]() == before
    assert cli("reply", reply, "--focused-validation", "passed", "--full-suite", "passed",
               "--ci", "waived", "--validation-note", "CI ran outside GitHub", raw=True) == (
        f"done: accepted {fix[:7]}\n"
    )
    assert flow["state"]()["validation"] == {
        "head": fix, "review_green": "passed", "focused": "passed",
        "full_suite": "passed", "ci": "waived", "note": "CI ran outside GitHub",
    }
    assert json.loads(cli("--show-status", "--json"))["accepted_head"] == fix
    recorded_text = cli("--show-status", raw=True)
    assert re.search(rf'^accepted_head: ("?){fix[:7]}\1$', recorded_text, re.M)
    assert fix not in recorded_text
    branch = json.loads(flow["branch_status"]())
    assert branch["head"] == branch["accepted_head"] == fix[:7]
    items = flow["state"]()["comments"]["items"]
    assert [(item["id"], item["reviewer_slot"], item["thread"][-1]["sha"]) for item in items] == [
        (1, "alpha", fix), (2, "alpha", fix), (3, "bravo", fix), (4, "bravo", fix),
    ]
    assert not flow["turns"]


@pytest.mark.parametrize("outcome", ["withdraw", "reject", "accept", "regression", "fast_cap", "foreign_verdict"])
def test_mixed_round_settles_rejection_before_fresh_correctness(flow, outcome):
    cli = flow["cli"]
    unsupported = {**FINDING, "severity": "P2", "text": "Unsupported objection."}
    other_slot = {**FINDING, "severity": "P2", "text": "Other slot fix."}
    flow["responses"].extend([[[FINDING, unsupported], [other_slot]], [[], []]])
    fast = outcome in ("fast_cap", "foreign_verdict")
    flow["start"]("fast" if fast else "base", skip_deslop=False)
    fix = _commit_file(flow["repo"], "app.txt", "corrected", "fix")
    reply = json.dumps([
        [[1, 3], "fixed", fix[:7], "Correct the result"],
        [2, "rejected", "Outside deployment"],
    ])
    verdict = [2, "maintain", "The route calls it."] if outcome in ("accept", "reject") else [2, "withdraw"]
    flow["resolves"]["round-1-alpha"] = {"resolve": [verdict]}
    if outcome == "regression":
        flow["resolves"]["round-1-alpha"]["file"] = [FINDING]
    if outcome == "foreign_verdict":
        flow["resolves"]["round-1-alpha"]["resolve"] += [[1, "addressed"]]
        with pytest.warns(UserWarning):
            result = cli("reply", reply)
        assert flow["state"]()["comments"]["items"][1]["status"] == "replied"
    else:
        flow["responses"].extend([[[], []], [[], []]])
        result = cli("reply", reply)
    (turn,) = flow["turns"]
    assert turn["session_id"] == "round-1-alpha"
    assert unsupported["text"] in turn["prompt"]
    assert FINDING["text"] not in turn["prompt"] and other_slot["text"] not in turn["prompt"]
    assert [item["id"] for item in turn["confirmation"]["ledger"]["items"]] == [2]
    if fast or outcome in ("accept", "reject", "regression"):
        assert flow["state"]()["comments"]["items"][0]["status"] == "replied"
    if fast:
        assert result["status"] == "fast_cap"
        assert "--restart-mode base" in cli()["Action"]["cmd"]
        assert not result["done"]
        assert flow["state"]()["conversation_rounds"] == 2
        assert len(flow["rounds"]) == 1
        return
    if outcome in ("accept", "reject"):
        assert result["status"] == "deadlock"
        assert cli()["status"] == "deadlock"
        assert len(flow["rounds"]) == 1
        cli("--decide", "2", outcome, "--reason", "Caller checked deployment")
    if outcome in ("accept", "regression"):
        finding_id = 2 if outcome == "accept" else 4
        new_fix = _commit_file(flow["repo"], "app.txt", "second correction", "fix")
        cli("reply", json.dumps([[finding_id, "fixed", new_fix, "Second correction"]]))
    assert len(flow["rounds"]) == 4
    ledger = flow["rounds"][1]["custom_instructions"]
    assert "Outside deployment" in ledger
    if outcome in ("accept", "reject"):
        assert "Caller checked deployment" in ledger
    else:
        assert "withdrawn" in ledger
    assert len(flow["turns"]) == 1
    steps = [step["step_name"] for step in flow["rounds"]]
    assert steps[0] == steps[1]
    assert len(steps) == 4 and steps[-1] == "final-signoff"
    assert "deslop" in steps[2]


@pytest.mark.parametrize("choice", ["reject", "accept"])
def test_deadlock_exposes_caller_command_and_records_decision(flow, choice):
    cli = flow["cli"]
    flow["responses"].append([[FINDING], []])
    flow["start"]()
    flow["resolves"]["round-1-alpha"] = {
        "resolve": [[1, "maintain", "The route calls it."]]
    }
    listed = cli("reply", '[[1,"rejected","Deployment excludes this path."]]', raw=True)
    status = json.loads(cli("--show-status", "--json"))
    assert (status["status"], status["done"], status["comments"]["deadlock"]) == (
        "deadlock",
        False,
        1,
    )
    assert status["next_action"] == "caller_decision"
    assert_branch_status(flow, status)
    cli("--restart-brief", "Replace the brief", "--reason", "Try again", code=2)
    assert "The route calls it" in listed
    assert "Deployment excludes this path." in listed
    assert "--decide 1" in listed and "accept|reject" in listed
    assert listed.count("--decide") == 1
    result = cli(
        "--decide", "1", choice, "--reason",
        "Caller checked the deployment", "--by", "orchestrator",
    )
    item = flow["state"]()["comments"]["items"][0]
    assert item["thread"][-1]["actor"] == "orchestrator"
    assert item["status"] == ("decided_reject" if choice == "reject" else "open")
    if choice == "reject":
        assert result["done"]
    else:
        assert not result["done"]
        assert len(flow["turns"]) == 1


def test_deadlock_keeps_the_reviewer_reason_when_a_worker_rejects_after_a_fix(flow):
    cli = flow["cli"]
    flow["responses"].append([[{**FINDING, "severity": "P2"}], []])
    flow["start"]("base")
    fix = _commit_file(flow["repo"], "app.txt", "first fix", "fix")
    flow["resolves"]["round-1-alpha"] = {"resolve": [[1, "maintain", "The old call still exists."]]}
    assert cli("reply", json.dumps([[1, "fixed", fix, "Updated a caller"]]))["status"] == "awaiting_reply"

    output = cli("reply", '[[1,"rejected","The old call is unreachable."]]', raw=True)
    assert "The old call is unreachable." in output
    assert "The old call still exists." in output
    assert len(flow["turns"]) == 1


def test_deadlock_on_third_blocking_fix_cannot_skip_the_challenge(flow):
    cli = flow["cli"]
    low = {**FINDING, "severity": "P2"}
    flow["responses"].extend([[[FINDING], []], [[FINDING], []], [[low], []]])
    flow["start"]("base")
    flow["resolves"]["round-3-alpha"] = {
        "resolve": [[3, "maintain", "Still reachable"]], "file": [FINDING],
    }
    for i in range(1, 4):
        fix = _commit_file(flow["repo"], "app.txt", f"fix {i}", "fix")
        cli("reply", json.dumps([[i, "fixed", fix, "Correct the result"]]))
    third = _commit_file(flow["repo"], "app.txt", "fix regression", "fix")
    reply = [[3, "rejected", "No affected callers"], [4, "fixed", third, "Fix regression"]]
    assert cli("reply", json.dumps(reply))["status"] == "deadlock"
    cli("--restart-mode", "deep", "--reason", "Same head", code=2)
    result = cli("--decide", "3", "reject", "--reason", "Verified deployment")
    assert result["status"] == "convergence_pause"
    assert result["convergence"]["recommendations"] == ["CONTINUE"]


def test_fast_cap_requires_escalation_for_blocking_fixes_and_retains_mixed_rejections(
    flow,
):
    cli = flow["cli"]
    low = {**FINDING, "severity": "P2"}
    flow["responses"].extend([[[FINDING], []], [[FINDING, FINDING, low], []]])
    flow["start"]()
    fix = _commit_file(flow["repo"], "app.txt", "first fix", "fix")
    cli("reply", json.dumps([[1, "fixed", fix, "First fix"]]))
    assert cli()["status"] == "awaiting_reply"
    second_fix = _commit_file(flow["repo"], "app.txt", "second fix", "fix")
    cli("reply", json.dumps([
        [2, "rejected", "Outside the deployment"],
        [3, "fixed", second_fix[:9], "Correct second result"],
        [4, "rejected", "Intentional behavior"],
    ]))
    status = json.loads(cli("--show-status", "--json"))
    assert (status["status"], status["next_action"], status["done"]) == (
        "fast_cap",
        "restart_mode",
        False,
    )
    assert_branch_status(flow, status)
    listed = cli(raw=True)
    assert listed == cli("--show-findings")
    assert_finding(listed, 2, FINDING)
    assert "Outside the deployment" in listed
    assert_finding(listed, 3, FINDING)
    assert second_fix[:7] in listed and "Correct second result" in listed
    assert "#1 " not in listed
    assert_finding(listed, 4, low)
    assert "Intentional behavior" in listed
    assert "reply --id" not in listed and "--restart-mode base" in listed
    cli("--restart-brief", "Replace the brief", "--reason", "Try again", code=2)
    result = cli()
    assert not result["done"]
    assert "--restart-mode base" in result["Action"]["cmd"]
    assert len(flow["rounds"]) == 2
    assert not flow["turns"]
    items = flow["state"]()["comments"]["items"]
    assert items[1]["status"] == "replied"
    assert items[3]["status"] == "replied"
    assert [event["kind"] for event in items[3]["thread"]] == ["rejected"]
    flow["responses"].append([[], []])
    arguments = result["Action"]["cmd"].split("--restart-mode ", 1)[1].split()
    successor = cli("--restart-mode", *arguments[:-1], "Fast review reached its cap")[
        "review"
    ]
    assert successor != REVIEW_ID
    assert flow["state"]()["superseded_by"]["review"] == successor
    replacement = load_cycle_by_public_id(flow["state_dir"], successor)
    assert replacement["mode"]["effective"] == "base"
    assert replacement["convergence"]["accepted_findings_heads"] == [{"head": fix}, {"head": second_fix}]


def test_third_fix_at_fast_cap_needs_continue_and_stricter_review(flow, monkeypatch):
    cli = flow["cli"]
    flow["responses"].extend([[[FINDING], []], [[], []], [[FINDING], []], [[FINDING], []]])
    flow["start"]()
    first = _commit_file(flow["repo"], "app.txt", "first fix", "fix")
    assert cli("reply", json.dumps([[1, "fixed", first, "First fix"]]))["done"]
    replacement = cli("--restart-brief", "Check public aliases", "--reason", "Expanded requirements")
    monkeypatch.setattr(sys.modules[__name__], "REVIEW_ID", replacement["review"])
    for i in (2, 3):
        fix = _commit_file(flow["repo"], "app.txt", f"fix {i}", "fix")
        result = cli("reply", json.dumps([[i, "fixed", fix, "Correct alias"]]))
    assert result["status"] == "convergence_pause"
    assert result["convergence"]["recommendations"] == ["CONTINUE"]
    cli("--restart-mode", "base", "--reason", "Escalate", code=2)
    assert cli("--convergence-decision", "continue")["status"] == "fast_cap"
    assert len(flow["rounds"]) == 4
    flow["responses"].append([[], []])
    successor = cli("--restart-mode", "base", "--reason", "Escalate")
    assert successor["convergence"]["accepted_findings_heads"] == 3
    assert successor["convergence"]["continue_used"]


def test_low_severity_confirmation_uses_committed_interdiff(flow):
    cli = flow["cli"]
    flow["responses"].append([[{**FINDING, "severity": "P2"}], []])
    flow["start"]()
    prior = _git(flow["repo"], "rev-parse", "HEAD")
    fixed = _commit_file(flow["repo"], "app.txt", "corrected", "fix")
    flow["resolves"]["round-1-alpha"] = {"resolve": [[1, "addressed"]]}
    assert cli("reply", json.dumps([[1, "fixed", fixed, "Correct the result"]]))["accepted_head"] == fixed[:7]
    assert [(turn["base"], turn["commit_end"]) for turn in flow["turns"]] == [
        (prior, fixed)
    ]


@pytest.fixture
def reviewer_processes(flow, monkeypatch):
    local = review_suite_local
    monkeypatch.setattr(orchestrator_runner, "run_review_step", review_suite_arena.run_orchestrator_review_step)
    monkeypatch.setattr(review_suite_arena, "run_receipt_review_step", flow["real_receipt_step"])
    monkeypatch.setattr(review_suite_arena, "apply_review_cost_delta_best_effort", lambda **_: None)
    monkeypatch.setattr(local, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    monkeypatch.setattr(local, "_process_is_running", lambda pid: False)
    launches = []
    responses = flow["responses"]

    def launch(**kwargs):
        request = json.loads(kwargs["stdin_text"])
        slot = Path(request["slot_dir"])
        launches.append(slot.name)
        turn = slot / request["turn_id"]
        turn.mkdir(parents=True)
        stdout, stderr = turn / "wrapper.json", turn / "wrapper.stderr"
        stderr.touch()
        response = responses.pop(0)
        if isinstance(response, str):
            (turn / "stdout.json").write_text(json.dumps({"type": "turn.failed", "error": {"message": response}}))
            stdout.touch()
        elif isinstance(response, dict):
            stdout.write_text(json.dumps(response))
        else:
            stdout.write_text(json.dumps({
                "session_id": f"{slot.name}-{len(launches)}", "submissions": {"file": response},
            }))
        return SimpleNamespace(process=SimpleNamespace(pid=len(launches)), stdout_path=stdout, stderr_path=stderr)

    monkeypatch.setattr(local, "launch_captured_child_process", launch)
    return launches


REFUSAL = "This content was flagged for possible cybersecurity risk. private-details"


@pytest.mark.parametrize("peer", [[], [FINDING]])
def test_retry_only_failed_slot_across_interruption(flow, reviewer_processes, monkeypatch, peer):
    cli = flow["cli"]
    second = {**FINDING, "text": "Second issue"}
    flow["responses"].extend([peer, REFUSAL, [second]])
    blocked = flow["start"](raw=True, code=3)
    assert "possible cybersecurity risk" in blocked and "private-details" not in blocked
    assert (FINDING["text"] if peer else "alpha finished clean") in blocked
    state = flow["state"]()
    record = state["rounds"][0]
    assert not state["comments"]["items"] and not flow["closed"]
    assert reviewer_processes == ["alpha", "bravo"]
    history = json.loads(flow["branch_status"]())["round_history"]
    assert history[0]["outcome"] == "blocked"
    assert not json.loads(cli("--show-status", "--json"))["done"]
    assert "not awaiting replies" in cli("reply", '[[1,"rejected","OK"]]', code=2)
    with monkeypatch.context() as patch:
        def stop(**kwargs):
            raise KeyboardInterrupt
        patch.setattr(review_suite_local, "collect_round_results", stop)
        with pytest.raises(KeyboardInterrupt):
            cli()
    assert reviewer_processes == ["alpha", "bravo", "bravo"]
    running = json.loads(cli("--show-status", "--json"))
    assert running["status"] == "running" and running["round_history"][0]["outcome"] is None
    output = cli(raw=True)
    assert_finding(output, len(peer) + 1, second)
    state = flow["state"]()
    assert len(state["rounds"]) == state["conversation_rounds"] == 1
    assert state["rounds"][0]["round_id"] == record["round_id"]
    assert [item["text"] for item in state["comments"]["items"]] == [f["text"] for f in [*peer, second]]
    assert reviewer_processes == ["alpha", "bravo", "bravo"]
    for status in [json.loads(flow["branch_status"]()), json.loads(cli("--show-status", "--json"))]:
        current, = status["round_history"]
        assert current["started_at"] == history[0]["started_at"]
        assert (current["number"], current["retries"], current["outcome"]) == (1, 1, "findings")
    ids = [1, 2] if peer else [1]
    flow["resolves"].update({"alpha-1": {"resolve": [[1, "withdraw"]]},
                             "bravo-3": {"resolve": [[ids[-1], "withdraw"]]}})
    assert cli("reply", json.dumps([[n, "rejected", "By design"] for n in ids]))["done"]
    assert sorted(turn["session_id"] for turn in flow["turns"]) == (["alpha-1", "bravo-3"] if peer else ["bravo-3"])


@pytest.mark.parametrize("change", ["head", "instructions"])
def test_changed_review_keeps_partial_for_reference_only(flow, reviewer_processes, monkeypatch, change):
    flow["responses"].extend([[FINDING], REFUSAL, [], []])
    flow["start"](code=3)
    if change == "head":
        _commit_file(flow["repo"], "app.txt", "different", "different patch")
    else:
        monkeypatch.setattr(orchestrator_runner, "_review_instructions", lambda _: "Different instructions")
    assert flow["cli"]()["done"]
    assert reviewer_processes == ["alpha", "bravo", "alpha", "bravo"]
    first, second = flow["state"]()["rounds"]
    assert first["review_blocked"] and second["command"] == "clean"
    assert not flow["state"]()["comments"]["items"]
    assert FINDING["text"] in flow["cli"]("--show-findings", raw=True)
    from review_suite_core import pr_comment
    body = pr_comment.render(flow["state"]())
    assert "Round 1 · blocked" in body and FINDING["text"] in body and "Round 2 · clean" in body


def test_transient_retry_stops_after_one_attempt_and_keeps_fast_budget(flow, reviewer_processes):
    timeout = "stream disconnected before completion"
    flow["responses"].extend([[], timeout, timeout, REFUSAL, []])
    output = flow["start"](raw=True, code=3)
    assert "connection interrupted" in output and "1 retry" in output
    assert reviewer_processes == ["alpha", "bravo", "bravo"]
    assert flow["cli"](code=3)["next_action"] == "continue"
    assert flow["cli"]()["done"]
    assert reviewer_processes == ["alpha", "bravo", "bravo", "bravo", "bravo"]
    assert flow["state"]()["conversation_rounds"] == 1


def test_automatic_retry_preserves_paid_failed_attempt(flow, reviewer_processes):
    from review_costs import _record_cost_runs

    flow["responses"].extend([[], {
        "session_id": "paid", "usage": {"output_tokens": 7}, "cost_usd": 0.03,
        "error": "provider failed", "provider_error": "connection reset", "backend_error": "failed",
    }, []])
    assert flow["start"]()["done"]
    assert reviewer_processes == ["alpha", "bravo", "bravo"]
    record, = flow["state"]()["rounds"]
    assert record["retries"] == 1
    runs = _record_cost_runs(review.conversation.read_round(record))
    assert [run["session_id"] for run in runs] == ["alpha-1", "bravo-3", "paid"]
    assert runs[-1]["tokens_used"] == 7 and runs[-1]["cost_usd"] == 0.03


def test_recover_second_fast_round_preserves_fix_and_budget(flow, reviewer_processes):
    flow["responses"].extend([[FINDING], [], [], REFUSAL, []])
    flow["start"]()
    fixed = _commit_file(flow["repo"], "app.txt", "corrected", "fix")
    reply = [[1, "fixed", fixed, "Corrected"]]
    assert flow["cli"]("reply", json.dumps(reply), code=3)["next_action"] == "continue"
    result = flow["cli"]()
    assert result["done"] and result["accepted_head"] == fixed[:7]
    assert reviewer_processes == ["alpha", "bravo", "alpha", "bravo", "bravo"]
    state = flow["state"]()
    assert state["comments"]["items"][0]["thread"][0]["sha"] == fixed
    assert len(state["rounds"]) == state["conversation_rounds"] == 2


@pytest.mark.parametrize("outcome", ["clean", "dispute", "exception"])
def test_verify_final_fix_and_pause_only_for_another_blocker(flow, outcome):
    cli = flow["cli"]
    flow["responses"].extend([[[FINDING], []] for _ in range(4)])
    flow["start"]("base")
    for i in range(1, 4):
        third = _commit_file(flow["repo"], "app.txt", f"fix {i}", "fix")
        output = cli("reply", json.dumps([[i, "fixed", third, "Correct the result"]]), raw=True)
    status = json.loads(cli("--show-status", "--json"))
    assert (status["status"], status["done"]) == ("convergence_pause", False)
    assert status["convergence"]["recommendations"] == ["CONTINUE"]
    assert status["convergence"]["paused_head"] == third
    assert "--convergence-decision continue" in output
    cli("--convergence-decision", "exception", "--reason", "Too early", code=2)
    assert cli("--convergence-decision", "continue")["status"] == "awaiting_reply"
    fourth = _commit_file(flow["repo"], "app.txt", "fix 4", "fix")
    findings = [FINDING] if outcome != "clean" else []
    if outcome == "dispute":
        findings.append({**FINDING, "severity": "P2"})
    flow["responses"].extend([[findings, []], [[]]])
    output = cli("reply", json.dumps([[4, "fixed", fourth, "Correct the result"]]), raw=True)
    decisions = [{"decision": "CONTINUE", "review": REVIEW_ID, "head": third}]
    last = fourth
    if outcome != "clean":
        assert_finding(output, 5, FINDING)
        assert "--convergence-decision exception --reason" in output
        status = json.loads(cli("--show-status", "--json"))
        assert_branch_status(flow, status)
        assert status["convergence"]["recommendations"] == ["EXCEPTION"]
        assert status["convergence"]["paused_head"] == fourth
        cli("--convergence-decision", "continue", code=2)
        cli("--convergence-decision", "exception", "--reason", " ", code=2)
        replies = [[5, "rejected", "Unreachable"]]
        verdicts = [[5, "maintain", "Still reachable"]]
        if outcome == "dispute":
            last = _merge_main_with_fix(flow["repo"], conflict=True)
            replies.append([6, "fixed", last, "Resolve alias conflict"])
            verdicts.append([6, "addressed"])
        flow["resolves"]["round-5-alpha"] = {"resolve": verdicts}
        assert cli("reply", json.dumps(replies))["status"] == "deadlock"
        if outcome == "exception":
            last = _commit_file(flow["repo"], "app.txt", "fix 5", "fix")
            cli("--restart-mode", "deep", "--reason", "Escalate with unrecorded fix", code=2)
        verdict = "reject" if outcome == "dispute" else "accept"
        cli("--decide", "5", verdict, "--reason", "Checked deployment")
    if outcome == "exception":
        assert cli()["status"] == "convergence_pause"
        reply = json.dumps([[5, "fixed", last, "Correct the fallback"]])
        cli("reply", reply, code=2)
        reason = "Fix an incorrect fallback result on empty input"
        assert cli("--convergence-decision", "exception", "--reason", reason)["status"] == "awaiting_reply"
        decisions.append({"decision": "EXCEPTION", "head": fourth, "review": REVIEW_ID, "reason": reason})
        flow["responses"].insert(0, [[FINDING], []])
        cli("reply", reply)
        terminal = json.loads(cli("--show-status", "--json"))
        assert (terminal["status"], terminal["next_action"], terminal["done"]) == (
            "convergence_pause", "split_or_redesign", False,
        )
        assert_branch_status(flow, terminal)
        assert not terminal["convergence"].get("recommendations")
        cli("--convergence-decision", "exception", "--reason", reason, code=2)
        cli("--restart-mode", "deep", "--reason", "Repeat", code=2)
        flow["resolves"]["round-6-alpha"] = {"resolve": [[6, "withdraw"]]}
        cli("reply", '[[6,"rejected","No affected callers"]]')
    assert cli("reply", "[]", "--full-suite", "passed", "--ci", "passed", raw=True) == f"done: accepted {last[:7]}\n"
    final = json.loads(cli("--show-status", "--json"))["convergence"]
    assert final["decisions"] == decisions
    assert final["continue_used"] and final["exception_used"] == (outcome == "exception")
    assert final["accepted_findings_heads"] == len(decisions) + 3
    if outcome == "exception":
        assert final["exception_reason"] == reason
        flow["responses"].append([[FINDING], []])
        successor = cli("--restart-brief", "Check approved empty state", "--reason", "New brief")
        assert successor["next_action"] == "split_or_redesign"
        command = review._review_command(successor["review"], "--show-status", "--json")
        recorded = json.loads(flow["run_command"](command))["convergence"]
        assert recorded["decisions"] == decisions
        assert recorded["accepted_findings_heads"] == 5 and recorded["exception_reason"] == reason


def test_mixed_fixes_count_each_accepted_head_before_fresh_review(flow):
    cli = flow["cli"]
    objection = {**FINDING, "severity": "P2", "text": "Unsupported objection."}
    flow["responses"].extend([[[FINDING, objection], []], [[], []]])
    flow["start"]("base")
    heads = []
    for blocking_id in (1, 3, 5):
        fix = _commit_file(flow["repo"], "app.txt", f"fix {blocking_id}", "fix")
        heads.append({"head": fix})
        rejected_id = blocking_id + 1
        flow["resolves"]["round-1-alpha"] = {
            "resolve": [[rejected_id, "withdraw"]],
            "file": [FINDING, objection] if blocking_id < 5 else [],
        }
        result = cli("reply", json.dumps([
            [blocking_id, "fixed", fix, "Correct the result"],
            [rejected_id, "rejected", "Outside deployment"],
        ]))
        assert result["status"] == ("awaiting_reply" if blocking_id < 5 else "convergence_pause")
    assert flow["state"]()["convergence"]["accepted_findings_heads"] == heads
    assert len(flow["turns"]) == 2 and len(flow["rounds"]) == 1
    flow["responses"].append([[]])
    cli("--convergence-decision", "continue")
    assert len(flow["turns"]) == 3 and len(flow["rounds"]) == 3


@pytest.mark.parametrize("mode", ["base", "fast"])
def test_github_findings_review_only_changed_patch_and_preserve_validation_gate(
    flow, mode
):
    cli = flow["cli"]
    flow["responses"].extend([[[], []], [[]], [[]]])
    result = flow["start"](mode)
    if mode == "base":
        assert not cli()["done"]
    else:
        assert result["done"]
    local_rounds = len(flow["rounds"])
    before = _git(flow["repo"], "rev-parse", "HEAD")
    after = _commit_file(flow["repo"], "app.txt", "fix GitHub finding", "fix")
    cli("--github-result", "findings", "--github-note", "Correct the GitHub finding")
    assert len(flow["rounds"]) == local_rounds
    assert cli(
        "reply", "[]", "--focused-validation", "passed", "--full-suite", "waived",
        "--ci", "waived", "--validation-note", "Covered by focused tests", raw=True,
    ) == f"done: accepted {after[:7]}\n"
    assert flow["rounds"][-1]["review_scope"]["patch_delta"]["reviewed_head"] == before
    assert flow["rounds"][-1]["review_scope"]["reviewed_head"] == after
    assert flow["state"]()["validation"] == {
        "head": after, "review_green": "passed", "focused": "passed",
        "full_suite": "waived", "ci": "waived", "note": "Covered by focused tests",
    }
    assert cli("--github-result", "clean")["done"]


def test_check_only_reply_binds_validation_after_amending_an_accepted_commit(flow):
    cli = flow["cli"]
    flow["responses"].extend([[[], []], [[]]])
    flow["start"]("base")
    assert not json.loads(cli("--show-status", "--json"))["done"]
    repo = flow["repo"]
    _git(repo, "commit", "--amend", "-m", "Update the commit message")
    head = _git(repo, "rev-parse", "HEAD")

    assert cli("reply", "[]", "--full-suite", "passed", "--ci", "passed", raw=True) == (
        f"done: accepted {head[:7]}\n"
    )
    assert flow["state"]()["validation"]["head"] == head
    assert len(flow["rounds"]) == 2


@pytest.mark.orchestrator_cli
@pytest.mark.windows_cli
def test_arena_findings_are_withheld_until_the_completed_round_is_graded(flow):
    flow["arena"]["enabled"] = True
    flow["responses"].append([[FINDING], []])
    start_command = branch_start_command(flow)
    inspect, _, grade, resume = flow["run_command"](start_command).splitlines()
    public_id = re.search(r"--id (rvw_[a-z0-9]+) --show-findings$", inspect)[1]
    assert_grade_command(grade)
    assert resume.endswith(f"--id {public_id}")
    state_dir = flow["state_dir"]
    state = load_cycle_by_public_id(state_dir, public_id)
    assert state["comments"]["items"] == []
    assert flow["closed"] == []
    round_dir = state_dir / "orchestrator" / "review-rounds"
    payload = review_suite_local.load_round(round_dir, "round-1")
    payload["graded_at"] = "2026-12-11T00:00:00Z"
    write_round(round_dir, payload)
    assert f"reply --id {public_id}" in flow["run_command"](resume)
    assert flow["closed"] == ["round-1-bravo"]


ARENA_VARIANTS = {"alpha": "gpt-6.1-sol-low", "bravo": "gpt-6.1-terra-low", "charlie": "gpt-6.2-sol-low"}


def start_arena_round(flow, responses, *, required=True):
    flow["arena"]["enabled"] = True
    flow["responses"].append(responses)
    inspect, _, grade, resume = flow["run_command"](branch_start_command(flow)).splitlines()
    round_dir = flow["state_dir"] / "orchestrator" / "review-rounds"
    payload = review_suite_local.load_round(round_dir, "round-1")
    payload.update(
        task_class="base_review", selection_mode="configured", rating_pool_id="pool",
        **({"assessment_required": True} if required else {}),
    )
    for run in payload["runs"]:
        run.update(variant_id=ARENA_VARIANTS[run["slot"]], usage={}, cost_usd=0)
    write_round(round_dir, payload)
    return round_dir, inspect, grade, resume


@pytest.fixture
def grade_round(monkeypatch, capsys):
    def grade(command, *args, code=0):
        _, _, *argv = command_args(command)
        # Drop the emitted placeholders and keep the round and state arguments.
        fixed = [
            value for flag, item in zip(argv[1::2], argv[2::2])
            if flag in ("--round-id", "--task-id", "--state-dir") for value in (flag, item)
        ]
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", ["review_suite_arena.py", "grade", *fixed, "--rating-pool-id", "pool", *args])
            assert review_suite_arena.main() == code
        return capsys.readouterr().out
    return grade


@pytest.mark.orchestrator_cli
def test_arena_grade_groups_reports_and_survives_retry_before_reply(flow, grade_round):
    minor = {**FINDING, "severity": "P0", "text": "The label is misspelled."}
    wrong = {**FINDING, "text": "This branch cannot run."}
    round_dir, inspect, grade, resume = start_arena_round(
        flow, [[FINDING, {**FINDING, "text": "Same defect again."}, minor, wrong], [wrong, FINDING], []],
    )
    assert all(flag in grade for flag in ("--defect", "--false-alarm", "--unknown"))
    shown = flow["run_command"](inspect)
    for reference, finding in (("alpha.1", FINDING), ("alpha.3", minor), ("bravo.2", FINDING)):
        assert f"{reference} [{finding['severity']}] app.txt:1 — {finding['text']}" in shown
    assert not any(name in shown for name in (*ARENA_VARIANTS.values(), "gpt-"))

    ranking = ("--rank", "alpha", "--rank", "bravo,charlie", "--basis", "better_bug_coverage")
    error = grade_round(grade, *ranking, "--defect", "P1=alpha.1,bravo.2", code=2)
    assert all(reference in error for reference in ("alpha.2", "alpha.3", "alpha.4", "bravo.1"))
    assert not (round_dir / "runs.jsonl").exists()
    assert "--defect" in flow["run_command"](resume)

    judgments = (
        "--defect", "P1=alpha.1,alpha.2,bravo.2", "--defect", "P3=alpha.3",
        "--false-alarm", "alpha.4", "--unknown", "bravo.1",
    )
    assert "warning" not in grade_round(grade, *ranking, *judgments)
    alpha, bravo, charlie = ARENA_VARIANTS.values()
    expected = {
        "source": "caller",
        "reviews": {
            alpha: {"status": "assessed", "false_alarms": 1},
            bravo: {"status": "unknown", "false_alarms": None},
            charlie: {"status": "empty", "false_alarms": 0},
        },
        "defects": [
            {"severity": "P1", "reviewers": [alpha, bravo]},
            {"severity": "P3", "reviewers": [alpha]},
        ],
    }

    def saved():
        record, = review_suite_local.read_jsonl(round_dir / "runs.jsonl")
        return record

    first = saved()
    assert first["assessment_v1"] == expected
    grade_round(grade, *ranking, *judgments)
    assert saved() == first
    grade_round(grade, "--rank", "bravo", *ranking[2:], *judgments, code=2)
    assert saved() == first

    # A correction updates the same rating even with its ties reordered and a new note.
    reordered = ("--rank", "alpha", "--rank", "charlie,bravo", *ranking[4:], "--note", "Checked again")
    output = grade_round(grade, *reordered, *judgments, "--compromised", "charlie")
    assert output.count("JJLiebig/review-suite issues") == 1
    assert "charlie lacked" in output
    assert not any(private in output for private in (*ARENA_VARIANTS.values(), "alpha", "bravo", "app.txt"))
    assert "warning" not in grade_round(grade, *reordered, *judgments, "--compromised", "charlie")
    expected["reviews"][charlie] = {"status": "compromised", "false_alarms": None}
    corrected = saved()
    assert corrected == {**first, "assessment_v1": expected}
    payload = review_suite_local.load_round(round_dir, "round-1")
    del payload["assessment_required"]
    write_round(round_dir, payload)
    grade_round(grade, *ranking)
    grade_round(grade, *ranking, "--compromised", "charlie", code=2)
    assert saved() == corrected

    assert "reply --id" in flow["run_command"](resume)


@pytest.mark.orchestrator_cli
def test_interrupted_grade_still_warns_about_missing_context_once(flow, grade_round, monkeypatch):
    _, _, grade, _ = start_arena_round(flow, [[], []])
    args = ("--rank", "alpha,bravo", "--basis", "tie_clean", "--compromised", "bravo")

    def interrupted(**_):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(review_suite_arena, "_refresh_state_and_reports", interrupted)
        assert "bravo lacked" not in grade_round(grade, *args, code=1)
    assert "bravo lacked" in grade_round(grade, *args)
    assert "warning" not in grade_round(grade, *args)


@pytest.mark.orchestrator_cli
def test_round_started_before_assessments_finishes_with_unknown_findings(flow, grade_round):
    round_dir, _, grade, resume = start_arena_round(flow, [[FINDING], []], required=False)
    output = grade_round(grade, "--rank", "alpha", "--rank", "bravo", "--basis", "valid_findings_vs_none")
    assert "warning" not in output
    record, = review_suite_local.read_jsonl(round_dir / "runs.jsonl")
    assert record["assessment_v1"] == {
        "source": "caller",
        "reviews": {
            ARENA_VARIANTS["alpha"]: {"status": "unknown", "false_alarms": None},
            ARENA_VARIANTS["bravo"]: {"status": "empty", "false_alarms": 0},
        },
        "defects": [],
    }
    assert "reply --id" in flow["run_command"](resume)


@pytest.mark.parametrize(
    "outcome", [
        "clean", "reply_clean", "finding", "retry_clean", "retry_blocked",
        "retry_no_drift", "retry_capped_no_drift", "retry_capped_changed_patch",
    ],
)
def test_base_interaction_uses_receipts_on_the_exact_patch_binding(flow, outcome):
    cli = flow["cli"]
    repo = flow["repo"]
    filings = [FINDING] if outcome == "finding" else []
    flow["responses"].extend([[[], []], [None] if outcome.startswith("retry") else [filings]])
    assert flow["start"]()["done"]
    _git(repo, "switch", "main")
    # Keep the patch equivalent by structuring the base change as a path rename
    # outside the branch edits. This drives the structural interaction gate.
    _git(repo, "mv", "base.txt", "renamed-base.txt")
    _git(repo, "commit", "-m", "rename shared contract")
    _git(repo, "switch", "change")
    _git(repo, "rebase", "main")
    if outcome == "reply_clean":
        result = cli("reply", "[]", "--full-suite", "passed", "--ci", "passed")
    elif outcome == "finding":
        output = cli(raw=True).splitlines()
        assert_finding(output[0], 1, FINDING)
        assert len(output) == 3 and f"reply --id {REVIEW_ID}" in output[-1]
        result = cli("--show-status")
    else:
        result = cli()
    if outcome.startswith("retry"):
        assert result["next_action"] == "continue"
        assert "--restart-mode" not in result["Action"]["cmd"]
        recorded = json.loads(cli("--show-status", "--json"))
        assert recorded["next_action"] == "continue"
        assert json.loads(flow["branch_status"]())["next_action"] == "continue"
        if outcome == "retry_no_drift":
            _git(repo, "rebase", "--onto", "main^", "main")
            cli()
            assert "base_interaction_pending" not in flow["state"]()
            assert len(flow["rounds"]) == 2
            return

        def check_pending_retry():
            recorded = json.loads(cli("--show-status", "--json"))
            assert recorded["status"] != "fast_cap"
            assert recorded["next_action"] == "continue"
            branch = json.loads(flow["branch_status"]())
            assert branch.get("status") != "fast_cap"
            assert branch["next_action"] == "continue"
            # Check both action renderers without disturbing the outer CLI's emitter.
            for recorded in (False, True):
                assert "--restart-mode" not in review._action_payload(
                    flow["state"](), state_dir=flow["state_dir"], recorded=recorded,
                )["cmd"]
            assert "--restart-mode base" not in flow["branch_status"](as_json=False)

        flow["after_start"].append(check_pending_retry)
        flow["before_collection"].append(check_pending_retry)
        exhausted = outcome == "retry_blocked" or outcome.startswith("retry_capped")
        flow["responses"].append([None] if exhausted else [[]])
        assert "--check-base-interaction" not in result["Action"]["cmd"]
        assert len(flow["rounds"]) == 2
        result = cli()
        flow["after_start"].clear()
        flow["before_collection"].clear()
        assert len(flow["rounds"]) == 3
        if outcome == "retry_capped_no_drift":
            _git(repo, "rebase", "--onto", "main^", "main")
            assert "--restart-mode" not in cli(raw=True)
            assert "base_interaction_pending" not in flow["state"]()
            assert len(flow["rounds"]) == 3
            return
        if outcome == "retry_capped_changed_patch":
            _commit_file(repo, "app.txt", "changed patch", "change the patch")
            flow["responses"].append([[], []])
            assert "--restart-mode" not in cli(raw=True)
            assert "base_interaction_pending" not in flow["state"]()
            assert len(flow["rounds"]) == 4
            assert "base_interaction" not in flow["rounds"][-1]["review_scope"]
            return
        if outcome == "retry_blocked":
            for status in (result, cli(), cli("--show-status")):
                assert (status["status"], status["next_action"], status["done"]) == (
                    "fast_cap", "restart_mode", False,
                )
                assert "--restart-mode base" in status["Action"]["cmd"]
            assert flow["state"]()["base_interaction_pending"]["round_id"] == "round-3"
            recorded = json.loads(cli("--show-status", "--json"))
            assert (recorded["status"], recorded["next_action"]) == ("fast_cap", "restart_mode")
            assert_branch_status(flow, recorded)
            assert "--restart-mode base" in flow["branch_status"](as_json=False)
            assert len(flow["rounds"]) == 3
            assert not flow["state"]().get("base_interaction_receipt")
            flow["responses"].append([[]])
            successor = cli("--restart-mode", "base", "--reason", "Fast interaction retries exhausted")["review"]
            assert successor != REVIEW_ID
            assert flow["state"]()["superseded_by"]["review"] == successor
            replacement = load_cycle_by_public_id(flow["state_dir"], successor)
            assert replacement["restart"]["supersedes"] == REVIEW_ID
            assert replacement["mode"]["effective"] == "base"
            assert replacement["identity"]["head"] == _git(repo, "rev-parse", "HEAD")
            assert replacement["identity"]["merge_base"] == _git(repo, "rev-parse", "main")
            return
    if outcome == "finding":
        assert result["status"] == "awaiting_reply"
        flow["resolves"]["round-2-alpha"] = {"resolve": [[1, "withdraw"]]}
        result = cli("reply", '[[1,"rejected","The old contract has no callers here."]]')
    state = flow["state"]()
    assert result["accepted_head"] == _git(repo, "rev-parse", "HEAD")[:7]
    assert state["base_interaction_receipt"]["status"] == "checked"
    binding = state["base_interaction_receipt"]["binding"]
    assert binding == flow["rounds"][-1]["review_scope"]["base_interaction"]
    assert binding["head"] == _git(repo, "rev-parse", "HEAD")
    assert binding["base"] == _git(repo, "rev-parse", "main")
    assert binding["patch"] == state["review_patch"]["patch"]


def test_interrupted_base_checks_use_fast_escalation_after_two_failed_receipts(flow, monkeypatch):
    cli = flow["cli"]
    repo = flow["repo"]
    flow["responses"].extend([[[], []], [None], [None]])
    flow["start"]()
    _git(repo, "switch", "main")
    _git(repo, "mv", "base.txt", "renamed-base.txt")
    _git(repo, "commit", "-m", "rename shared contract")
    _git(repo, "switch", "change")
    _git(repo, "rebase", "main")
    run = review_suite_arena.run_receipt_review_step

    def interrupted(**kwargs):
        run(**kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(review_suite_arena, "run_receipt_review_step", interrupted)
        for _ in range(2):
            with pytest.raises(KeyboardInterrupt):
                cli()

    output = cli(raw=True)
    assert "--restart-mode base" in output == cli(raw=True)
    assert len(flow["rounds"]) == 3


def test_base_interaction_convergence_decision_rechecks_fix(flow):
    cli = flow["cli"]
    repo = flow["repo"]
    flow["responses"].extend([[[FINDING], []], [[FINDING], []], [[], []], [[]], [[FINDING]]])
    flow["start"]("base")
    for finding_id in (1, 2):
        fix = _commit_file(repo, "app.txt", f"fix {finding_id}", "fix")
        cli("reply", json.dumps([[finding_id, "fixed", fix, "Corrected the result"]]))

    _git(repo, "switch", "main")
    _git(repo, "mv", "base.txt", "renamed-base.txt")
    _git(repo, "commit", "-m", "rename shared contract")
    _git(repo, "switch", "change")
    _git(repo, "rebase", "main")
    cli()
    fix = _commit_file(repo, "app.txt", "base interaction fix", "fix")
    assert cli("reply", json.dumps([[3, "fixed", fix, "Corrected the base interaction"]]))["status"] == "convergence_pause"

    flow["responses"].append([[]])
    result = cli("--convergence-decision", "continue")
    assert result["next_action"] == "validation"
    accepted = cli("reply", "[]", "--full-suite", "passed", "--ci", "passed")
    assert accepted["accepted_head"] == fix[:7]
    assert len(flow["rounds"]) == 6


@pytest.mark.parametrize(("retry", "reply"), [(False, False), (True, False), (False, True)])
def test_continue_routes_an_interrupted_base_check_to_recovery(flow, monkeypatch, retry, reply):
    cli = flow["cli"]
    repo = flow["repo"]
    flow["responses"].append([[], []])
    flow["start"]()
    _git(repo, "switch", "main")
    _git(repo, "mv", "base.txt", "renamed-base.txt")
    _git(repo, "commit", "-m", "rename shared contract")
    _git(repo, "switch", "change")
    _git(repo, "rebase", "main")
    if retry:
        flow["responses"].append([None])
        assert cli()["next_action"] == "continue"

    def interrupted(**kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(review_suite_arena, "run_receipt_review_step", interrupted)
        with pytest.raises(KeyboardInterrupt):
            cli()
    assert "round_id" not in flow["state"]()["base_interaction_pending"]

    _commit_file(repo, "app.txt", "changed patch", "change the patch")
    flow["responses"].append([[], []])
    if reply:
        cli("reply", "[]", "--full-suite", "passed", "--ci", "passed")
    else:
        cli()
    assert "base_interaction_pending" not in flow["state"]()
    assert "base_interaction" not in flow["rounds"][-1]["review_scope"]


def test_fast_cap_accepts_only_the_head_with_recorded_low_severity_fixes(flow):
    cli = flow["cli"]
    low = {**FINDING, "severity": "P2"}
    flow["responses"].extend([[[FINDING], []], [[low], []]])
    flow["start"]()
    first_fix = _commit_file(
        flow["repo"], "app.txt", "first fix", "fix blocking finding"
    )
    cli("reply", json.dumps([[1, "fixed", first_fix, "First fix"]]))
    assert cli()["status"] == "awaiting_reply"
    second_fix = _commit_file(
        flow["repo"], "app.txt", "second fix", "fix minor finding"
    )
    cli("reply", json.dumps([[2, "fixed", second_fix, "Second fix"]]))
    result = cli()
    assert result["done"] and result["accepted_head"] == second_fix[:7]
    assert len(flow["rounds"]) == 2
    assert not flow["turns"]


def _merge_main_with_fix(repo, *, conflict, rebase=False):
    _git(repo, "switch", "main")
    _commit_file(repo, "base.txt", "unrelated update", "base change")
    if rebase:
        # main takes the name the branch used, so the rebased patch must change too.
        _commit_file(repo, "app.txt", "new default", "add default")
        _git(repo, "switch", "change")
        with pytest.raises(AssertionError):
            _git(repo, "rebase", "main")
        _commit_file(repo, "app.txt", "renumbered", "resolve")
        _git(repo, "-c", "core.editor=true", "rebase", "--continue")
        return _commit_file(repo, "app.txt", "corrected", "fix")
    if conflict:
        _commit_file(repo, "app.txt", "new default", "add default")
    _git(repo, "switch", "change")
    if conflict:
        with pytest.raises(AssertionError):
            _git(repo, "merge", "main")
        assert _git(repo, "diff", "--name-only", "--diff-filter=U") == "app.txt"
        return _commit_file(repo, "app.txt", "corrected", "resolve and fix")
    fix = _commit_file(repo, "app.txt", "corrected", "fix")
    _git(repo, "merge", "--no-edit", "main")
    return fix


@pytest.mark.parametrize("conflict,rebase", [(True, False), (False, False), (True, True)])
def test_reply_after_merging_main_confirms_fix_at_merge_head(flow, conflict, rebase):
    repo = flow["repo"]
    flow["responses"].extend([[[{**FINDING, "severity": "P2"}], []], [[]]])
    flow["start"]()
    reviewed = _git(repo, "rev-parse", "HEAD")
    old_base = _git(repo, "rev-parse", "main")
    fix = _merge_main_with_fix(repo, conflict=conflict, rebase=rebase)
    base = _git(repo, "rev-parse", "main")
    head = _git(repo, "rev-parse", "HEAD")
    flow["resolves"]["round-1-alpha"] = {"resolve": [[1, "addressed"]]}

    def check_before_base_verdict():
        status = review.review_ladder_summary(flow["state"](), current_head=head)
        assert not status["done"] and "accepted_head" not in status

    flow["before_collection"].append(check_before_base_verdict)
    result = flow["cli"]("reply", json.dumps([[1, "fixed", fix, "Corrected"]]))
    assert result["done"] and result["accepted_head"] == head[:7]
    turn, = flow["turns"]
    assert turn["session_id"] == "round-1-alpha"
    assert (turn["base"], turn["commit_end"]) == (base, head)
    assert turn["patch_delta"] == {"reviewed_base": old_base, "reviewed_head": reviewed}
    assert f"git diff {old_base[:7]} {base[:7]}" in turn["prompt"]
    assert _git(repo, "diff", "--name-only", turn["base"], turn["commit_end"]) == "app.txt"
    state = flow["state"]()
    receipt = state["base_interaction_receipt"]
    assert receipt["status"] == "checked"
    assert receipt["binding"] == {"base": base, "head": head, "patch": state["review_patch"]["patch"]}
    flagged = flow["rounds"][-1]["review_scope"]["interaction_diffs"]["Flagged base diff"]
    assert flagged[flagged.index("--") - 2:flagged.index("--")] == [old_base, base]


def test_combined_reply_locates_reviewed_patch_before_multiple_fixes_after_rebase(flow):
    cli = flow["cli"]
    repo = flow["repo"]
    flow["responses"].extend([[[FINDING], [FINDING]], [[], []]])
    flow["start"]()
    _git(repo, "switch", "main")
    _commit_file(repo, "base.txt", "updated base", "base change")
    _git(repo, "switch", "change")
    _git(repo, "rebase", "main")
    rebased = _git(repo, "rev-parse", "HEAD")
    first = _commit_file(repo, "app.txt", "first fix", "first fix")
    second = _commit_file(repo, "app.txt", "second fix", "second fix")

    cli(
        "reply",
        json.dumps([[1, "fixed", first, "first"], [2, "fixed", second, "second"]]),
    )
    assert flow["state"]()["base_drift"]["equivalent_reviewed_head"] == rebased
    result = cli()
    assert result["done"] and result["accepted_head"] == second[:7]
    assert len(flow["rounds"]) == 2


def test_confirming_status_and_resume_cost_receipt(flow):
    cli = flow["cli"]
    flow["responses"].append([[FINDING], []])
    flow["start"]()

    def read_during_confirmation():
        actual = subprocess.check_output(
            [
                sys.executable,
                str(Path(review.__file__).with_name("review.py")),
                "--id",
                REVIEW_ID,
                "--show-status",
                "--json",
            ],
            env={**os.environ, "REVIEW_SUITE_STATE_DIR": str(flow["state_dir"])},
        )
        status = json.loads(actual)
        assert (status["status"], status["next_action"], status["done"]) == (
            "confirming",
            "wait",
            False,
        )
        assert_branch_status(flow, status)

    flow["during_turn"].append(read_during_confirmation)
    flow["resolves"]["round-1-alpha"] = {"resolve": [[1, "withdraw"]]}
    assert cli("reply", '[[1,"rejected","Deployment excludes this."]]')["done"]
    record = review_suite_local.load_round(
        flow["state_dir"] / "orchestrator" / "review-rounds", "round-1"
    )
    assert "round-1-alpha" in flow["closed"]
    (turn,) = record["confirmation_turns"]
    assert turn["confirmation_id"] == flow["turns"][0]["turn_id"]
    assert turn["session_id"] == "round-1-alpha"
    assert turn["usage"] == {"output_tokens": 7}
    assert turn["cost_usd"] == review_suite_local.compute_cost_usd(turn, turn["usage"])


def test_fast_cap_leaves_unrelated_tip_unaccepted(flow):
    cli = flow["cli"]
    low = {**FINDING, "severity": "P2"}
    flow["responses"].extend([[[FINDING], []], [[low], []]])
    flow["start"]()
    before = _commit_file(flow["repo"], "app.txt", "first fix", "first fix")
    cli("reply", json.dumps([[1, "fixed", before, "First fix"]]))
    assert cli()["status"] == "awaiting_reply"
    fix = _commit_file(flow["repo"], "app.txt", "second fix", "second fix")
    unrelated = _commit_file(
        flow["repo"], "unrelated.txt", "unrelated change", "unrelated"
    )
    assert fix != unrelated
    cli("reply", json.dumps([[2, "fixed", fix, "Second fix"]]))
    assert cli()["status"] == "fast_cap"
    status = json.loads(cli("--show-status", "--json"))
    assert not status["done"] and status.get("accepted_head") != unrelated
    listed = cli(raw=True)
    assert_finding(listed, 2, low)
    assert fix[:7] in listed and "Second fix" in listed


def test_legacy_fast_cycle_can_restart_in_base_mode_with_the_same_brief(flow):
    from review_suite_core.orchestrator_store import save_cycle

    flow["responses"].extend([[[FINDING], []], [[], []]])
    flow["start"]()
    state = flow["state"]()
    state["schema_version"] = 1
    state["stage"] = "fix-pending"
    state["review_brief"] = "Existing frozen review brief"
    state.pop("comments")
    save_cycle(flow["state_dir"], state)

    successor_id = flow["cli"](
        "--restart-mode", "base", "--reason", "Upgrade the older review"
    )["review"]
    successor = load_cycle_by_public_id(flow["state_dir"], successor_id)
    assert successor["mode"]["effective"] == "base"
    assert successor["review_brief"] == state["review_brief"]
    assert flow["state"]()["superseded_by"]["review"] == successor_id


def test_capped_reply_can_close_at_a_confirmed_head_after_rebase(flow):
    cli = flow["cli"]
    repo = flow["repo"]
    low = {**FINDING, "severity": "P2"}
    flow["responses"].append([[low], []])
    flow["start"]()
    _git(repo, "switch", "main")
    _commit_file(repo, "base.txt", "updated base", "base change")
    _git(repo, "switch", "change")
    _git(repo, "rebase", "main")
    fix = _commit_file(repo, "app.txt", "fixed", "fix after rebase")
    flow["resolves"]["round-1-alpha"] = {"resolve": [[1, "addressed"]], "file": [low]}
    assert cli("reply", json.dumps([[1, "fixed", fix, "Corrected"]]))["status"] == "awaiting_reply"
    result = cli("reply", '[[2,"rejected","Intentional"]]')
    assert result["done"] and result["accepted_head"] == fix[:7]


@pytest.mark.parametrize("lost_session", [False, True])
def test_paid_confirmation_without_receipt_is_accounted_for_without_a_verdict(flow, monkeypatch, lost_session):
    cli = flow["cli"]
    flow["responses"].append([[FINDING], []])
    flow["start"]()
    record = flow["state"]()["rounds"][0]
    payload = review.conversation.read_round(record)
    run = payload["runs"][0]
    run.update(model="gpt-6.2-sol", usage={"output_tokens": 100})
    write_round(Path(record["round_state_dir"]), payload)
    session = run["session_id"]
    usage = {"output_tokens": 7 if lost_session else 107}
    error = "codex reviewer turn failed or lost its session" if lost_session else "Missing resolve receipt"
    if lost_session:
        launch = review.conversation.launch_captured_child_process

        def launch_with_wrong_session_stdout(**kwargs):
            child = launch(**kwargs)
            (child.stdout_path.parent / "stdout.json").write_text("\n".join(map(json.dumps, [
                {"type": "thread.started", "thread_id": "other-session"},
                {"type": "turn.completed", "usage": usage},
            ])))
            return child

        monkeypatch.setattr(review.conversation, "launch_captured_child_process", launch_with_wrong_session_stdout)
    flow["resolves"][session] = reviewer_runtime.ReviewerTurnError(
        error,
        {
            "turn_dir": "turn-without-receipt",
            "session_id": session,
            "usage": usage,
        },
    )
    with pytest.warns(UserWarning):
        assert cli("reply", '[[1,"rejected","Outside the scenario"]]')["status"] == "fast_cap"
    state = flow["state"]()
    assert [event["kind"] for event in state["comments"]["items"][0]["thread"]] == [
        "rejected"
    ]
    record = review_suite_local.load_round(
        flow["state_dir"] / "orchestrator" / "review-rounds", "round-1"
    )
    (turn,) = record["confirmation_turns"]
    assert turn["review_status"] == "failed"
    assert turn["session_id"] == ("other-session" if lost_session else session)
    assert turn["usage"] == {"output_tokens": 7}
    assert turn["cost_usd"] == 0.00007


def test_deslop_confirmed_fix_keeps_one_session_then_final_signoff_can_restart(flow):
    cli = flow["cli"]
    flow["responses"].extend([[[], []], [[FINDING]], [[FINDING]], [[]]])
    listed = cli(
        "--cd", str(flow["repo"]), "--base", "main", "--mode", "base", "--no-arena",
        "--model", "gpt-5.6-sol", "--reasoning", "medium", raw=True,
    )
    finding, reply_command = listed.splitlines()
    assert_finding(finding, 1, FINDING)
    assert f"reply --id {REVIEW_ID}" in reply_command
    status = json.loads(cli("--show-status", "--json"))
    assert status["conformance"] == "MATERIALLY_DRIFTED"
    assert_branch_status(flow, status, "conformance", "deslop_comments")
    deslop = flow["rounds"][-1]
    assert (deslop["reviewer_count"], deslop["model"], deslop["reasoning_effort"]) == (
        1, "gpt-5.6-sol", "medium",
    )
    fix = _commit_file(flow["repo"], "app.txt", "simpler", "deslop fix")
    flow["resolves"]["round-2-alpha"] = {"resolve": [[1, "addressed"]]}

    assert cli("reply", json.dumps([[1, "fixed", fix, "Remove duplicate work"]]))["conformance"] == "CONFORMS"
    assert [turn["session_id"] for turn in flow["turns"]] == ["round-2-alpha"]
    payload = json.loads(cli("--show-status", "--json"))
    assert payload["deslop_comments"]["addressed"] == 1
    branch = json.loads(flow["branch_status"]())
    assert branch["conformance"] == "CONFORMS"
    assert branch["deslop_comments"] == payload["deslop_comments"]
    record = flow["state"]()["rounds"][1]
    assert review.conversation.read_round(record)["confirmation_turns"][0]["cost_usd"] == 0.00021

    cli()
    fix = _commit_file(flow["repo"], "app.txt", "corrected", "final sign-off fix")
    cli("reply", json.dumps([[2, "fixed", fix, "Correct the result"]]))
    cli()
    assert [call["step_name"] for call in flow["rounds"]] == [
        "base-signoff", "deslop", "final-signoff", "final-signoff",
    ]
    assert json.loads(cli("--show-status", "--json"))["next_action"] == "validation"


def test_deslop_p2_deadlock_requires_caller_and_retains_dispositions(flow):
    cli = flow["cli"]
    flow["responses"].extend([[[], []], [[
        {**FINDING, "severity": "P2"}, {**FINDING, "severity": "P3"},
    ]], [[]]])
    flow["start"]("base", skip_deslop=False)
    flow["resolves"]["round-2-alpha"] = {
        "resolve": [[1, "maintain", "Can cut the mechanism"], [2, "withdraw"]],
    }
    assert cli("reply", '[[1,"rejected","This mechanism is required"],[2,"rejected","Already minimal"]]')["status"] == "deadlock"
    cli("--restart-brief", "Replace the brief", "--reason", "Try again", code=2)
    assert cli("--decide", "1", "reject", "--reason", "The deployment requires it")["conformance"] == "CONFORMS"
    counts = json.loads(cli("--show-status", "--json"))["deslop_comments"]
    assert counts["decided_reject"] == counts["withdrawn"] == 1
    assert [turn["session_id"] for turn in flow["turns"]] == ["round-2-alpha"]


@pytest.mark.parametrize(("mode", "mixed"), [("fast", False), ("base", False), ("base", True)])
def test_confirmation_restart_recovers_paid_verdict_before_charging_again(flow, monkeypatch, mode, mixed):
    cli = flow["cli"]
    low = {**FINDING, "severity": "P2"}
    flow["responses"].append([[FINDING, low] if mixed else [low], []])
    flow["start"](mode)
    initial_usage = dict(
        input_tokens=100760, output_tokens=1142, cached_input_tokens=71424,
        reasoning_output_tokens=83, cache_write_input_tokens=0,
    )
    record = flow["state"]()["rounds"][0]
    payload = review.conversation.read_round(record)
    payload["runs"][0].update(model="gpt-6.2-sol", usage=initial_usage)
    write_round(Path(record["round_state_dir"]), payload)
    flow["native_usage"]["round-1-alpha"] = dict(
        input_tokens=193502, output_tokens=1715, cached_input_tokens=158720,
        reasoning_output_tokens=122, cache_write_input_tokens=0,
    )
    fixed = _commit_file(flow["repo"], "app.txt", "corrected", "fix")
    replies = [[1, "fixed", fixed, "Corrected"]]
    verdict = [2, "withdraw"] if mixed else [1, "addressed"]
    if mixed:
        replies.append([2, "rejected", "Outside deployment"])
    flow["resolves"]["round-1-alpha"] = {"resolve": [verdict]}

    with monkeypatch.context() as patch:
        save = review._save_and_mirror

        def interrupted(state_dir, state, **kwargs):
            if state["rounds"][0].get("pending_confirmations") is None and flow["turns"]:
                raise KeyboardInterrupt
            return save(state_dir, state, **kwargs)

        patch.setattr(review, "_save_and_mirror", interrupted)
        with pytest.raises(KeyboardInterrupt):
            cli("reply", json.dumps(replies))
    state = flow["state"]()
    assert state["stage"] == "confirming"
    assert state["conversation_rounds"] == 2
    assert state["comments"]["items"][0]["status"] == "replied"
    record = state["rounds"][0]
    assert record["pending_confirmations"][0]["finding_ids"] == [verdict[0]]
    (receipt,) = review.conversation.read_round(record)["confirmation_turns"]
    assert receipt["usage"] == dict(
        input_tokens=92742, output_tokens=573, cached_input_tokens=87296,
        reasoning_output_tokens=39, cache_write_input_tokens=0,
    )
    assert receipt["cost_usd"] == 0.025352

    turn_path = flow["turns"][0]["slot_dir"] / flow["turns"][0]["turn_id"]
    assert not (turn_path / "wrapper.stdout").exists()
    assert not (turn_path / "wrapper.stderr").exists()

    def stale_pid(_pid):
        pytest.fail("Completed result must not wait for an unrelated reused PID")

    monkeypatch.setattr(review.conversation, "_process_is_running", stale_pid)
    if mode == "base":
        flow["responses"].extend([[[], []], [[]]] if mixed else [[[]]])
    result = cli()
    assert result.get("accepted_head") == fixed[:7] or mode == "base"
    state = flow["state"]()
    assert state["conversation_rounds"] == (2 if mode == "fast" else 4 if mixed else 3)
    assert [item["status"] for item in state["comments"]["items"]] == (
        ["superseded", "withdrawn"] if mixed else ["addressed"]
    )
    assert len(flow["turns"]) == 1
    record = state["rounds"][0]
    assert "pending_confirmations" not in record
    assert review.conversation.read_round(record)["confirmation_turns"] == [receipt]


def test_fast_cap_does_not_dispose_failed_confirmation_when_sibling_files_a_new_finding(flow, monkeypatch):
    cli = flow["cli"]
    low = {**FINDING, "severity": "P2"}
    flow["responses"].append([[low], [low]])
    flow["start"]()
    fix = _commit_file(flow["repo"], "app.txt", "corrected", "fix")
    flow["resolves"].update({
        "round-1-alpha": {"resolve": [[1, "addressed"]], "file": [low]},
        "round-1-bravo": reviewer_runtime.ReviewerTurnError(
            "Missing resolve receipt", {"usage": {"output_tokens": 9}, "cost_usd": 0.03},
        ),
    })
    # Simulate loss of the cycle save after one validated result and one paid failure.
    with monkeypatch.context() as patch:
        save = review._save_and_mirror

        def interrupted(state_dir, state, **kwargs):
            if state["rounds"][0].get("pending_confirmations") is None and flow["turns"]:
                raise KeyboardInterrupt
            return save(state_dir, state, **kwargs)

        patch.setattr(review, "_save_and_mirror", interrupted)
        with pytest.warns(UserWarning), pytest.raises(KeyboardInterrupt):
            cli("reply", json.dumps([[1, "fixed", fix, "Corrected"], [2, "fixed", fix, "Corrected"]]))
    with pytest.warns(UserWarning):
        assert cli()["status"] == "awaiting_reply"
    turns = {turn["session_id"]: turn for turn in flow["turns"]}
    for slot, own in [("alpha", 1), ("bravo", 2)]:
        ledger = turns[f"round-1-{slot}"]["confirmation"]["ledger"]
        assert [item["id"] for item in ledger["items"]] == [own]
    items = flow["state"]()["comments"]["items"]
    assert [item["status"] for item in items] == ["addressed", "replied", "open"]
    assert cli("reply", '[[3,"rejected","Intentional"]]')["status"] == "fast_cap"
    assert [item["status"] for item in flow["state"]()["comments"]["items"]] == [
        "addressed", "replied", "superseded",
    ]
    assert not cli()["done"]
    assert len(flow["turns"]) == 2


def test_fast_no_receipt_for_committed_p2_remains_unresolved(flow):
    cli = flow["cli"]
    flow["responses"].append([[{**FINDING, "severity": "P2"}], []])
    flow["start"]()
    fix = _commit_file(flow["repo"], "app.txt", "corrected", "fix")
    flow["resolves"]["round-1-alpha"] = {}
    with pytest.warns(UserWarning):
        result = cli("reply", json.dumps([[1, "fixed", fix, "Corrected"]]))
    assert result["status"] == "fast_cap" and not result["done"]
    assert flow["state"]()["comments"]["items"][0]["status"] == "replied"
    assert flow["state"]()["validation"]["review_green"] != "passed"


def test_interrupted_confirmation_waits_for_live_sibling_and_launches_only_unstarted_slot(flow, monkeypatch):
    cli = flow["cli"]
    low = {**FINDING, "severity": "P2"}
    flow["responses"].append([[low], [low]])
    flow["start"]()
    # Interrupt after the charged allocation, before launching the provider children.
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(review.conversation, "resume_sessions", interrupted)
        with pytest.raises(KeyboardInterrupt):
            cli("reply", '[[1,"rejected","Intentional"],[2,"rejected","Intentional"]]')
    record = flow["state"]()["rounds"][0]
    alpha = record["pending_confirmations"][0]
    turn = Path(review.conversation.read_round(record)["runs"][0]["reviewer_slot_dir"]) / alpha["confirmation_id"]
    turn.with_suffix(".pid").write_text("42")
    turn.mkdir()
    running = {42}

    def finish_child(_):
        (turn / "result.json").write_text(json.dumps({
            "session_id": "round-1-alpha", "submissions": {"resolve": [[1, "withdraw"]]},
            "usage": {"output_tokens": 10}, "cost_usd": 0.04, "turn_dir": str(turn),
        }))
        running.remove(42)

    monkeypatch.setattr(review.conversation, "_process_is_running", lambda pid: pid in running)
    monkeypatch.setattr(review.conversation, "sleep", finish_child)
    flow["resolves"]["round-1-bravo"] = {"resolve": [[2, "withdraw"]]}
    assert cli()["done"]
    assert [turn["session_id"] for turn in flow["turns"]] == ["round-1-bravo"]
    assert flow["state"]()["conversation_rounds"] == 2
    assert [item["status"] for item in flow["state"]()["comments"]["items"]] == ["withdrawn", "withdrawn"]


@pytest.mark.parametrize("interrupt_rejection_save", [False, True])
def test_rejected_head_confirmation_cannot_be_recovered_as_green(flow, monkeypatch, interrupt_rejection_save):
    cli = flow["cli"]
    low = {**FINDING, "severity": "P2"}
    flow["responses"].append([[low], []])
    flow["start"]()
    fixed = _commit_file(flow["repo"], "app.txt", "corrected", "fix")
    flow["resolves"]["round-1-alpha"] = {"resolve": [[1, "addressed"]]}
    flow["during_turn"].append(
        lambda: _commit_file(flow["repo"], "app.txt", "changed while reviewing", "different")
    )

    if interrupt_rejection_save:
        save = review._save_and_mirror

        def interrupted(state_dir, state, **kwargs):
            if state["rounds"][0].get("pending_confirmations") is None and flow["turns"]:
                raise KeyboardInterrupt
            return save(state_dir, state, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(review, "_save_and_mirror", interrupted)
            with pytest.raises(KeyboardInterrupt):
                cli("reply", json.dumps([[1, "fixed", fixed, "Corrected"]]))
        assert flow["state"]()["stage"] == "confirming"
    else:
        cli("reply", json.dumps([[1, "fixed", fixed, "Corrected"]]), code=2)
    record = flow["state"]()["rounds"][0]
    (receipt,) = review.conversation.read_round(record)["confirmation_turns"]
    assert receipt["review_status"] == "failed"
    assert receipt["cost_usd"] == review_suite_local.compute_cost_usd(receipt, receipt["usage"])

    _git(flow["repo"], "reset", "--hard", fixed)
    result = cli()
    assert result["status"] == "fast_cap" and not result["done"]
    assert flow["state"]()["comments"]["items"][0]["status"] == "replied"
    assert len(flow["turns"]) == 1
    assert flow["state"]()["conversation_rounds"] == 2


def test_dead_confirmation_recovers_paid_usage_without_masking_sibling(flow, monkeypatch):
    from review_costs import _run_seconds

    cli = flow["cli"]
    low = {**FINDING, "severity": "P2"}
    flow["responses"].append([[low], [low]])
    flow["start"]()

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(review.conversation, "resume_sessions", interrupted)
        with pytest.raises(KeyboardInterrupt):
            cli("reply", '[[1,"rejected","Intentional"],[2,"rejected","Intentional"]]')
    record = flow["state"]()["rounds"][0]
    attempt = record["pending_confirmations"][1]
    turn = Path(review.conversation.read_round(record)["runs"][1]["reviewer_slot_dir"]) / attempt["confirmation_id"]
    turn.with_suffix(".pid").write_text("-1")
    turn.mkdir()
    (turn / "stdout.json").write_text("\n".join(map(json.dumps, [
        {"type": "thread.started", "thread_id": "round-1-bravo"},
        {"type": "turn.completed", "usage": {"output_tokens": 9}},
    ])))
    flow["resolves"]["round-1-alpha"] = {"resolve": [[1, "withdraw"]]}

    with pytest.warns(UserWarning):
        assert cli()["status"] == "fast_cap"
    payload = review.conversation.read_round(flow["state"]()["rounds"][0])
    first, second = payload["confirmation_turns"]
    assert first["review_status"] == "completed"
    assert second["review_status"] == "failed"
    assert second["usage"] == {"output_tokens": 9}
    assert _run_seconds(payload, [first, second]) >= 0
    assert [item["status"] for item in flow["state"]()["comments"]["items"]] == ["withdrawn", "replied"]
    assert [attempt["session_id"] for attempt in flow["turns"]] == ["round-1-alpha"]


def test_claude_confirmation_accounts_for_prior_paid_failure_in_same_session():
    attempt = {"slot": "alpha", "session_id": "native", "confirmation_id": "confirm-2"}
    run = {
        "model": "claude::claude-opus-5-5",
        "session_id": "native",
        "usage": dict(input_tokens=20108, output_tokens=503, cached_input_tokens=16619,
                      cache_write_tokens=3483, total_tokens=20611),
        "cost_usd": 0.0206359,
    }
    result = {
        "usage": dict(input_tokens=35835, output_tokens=748, cached_input_tokens=31347,
                      cache_write_tokens=4478, total_tokens=36583),
        "cost_usd": 0.0285467,
    }
    account = review.conversation.confirmation_accounting
    usage, cost = account(run, result, attempt, [])
    assert usage == dict(input_tokens=15727, output_tokens=245, cached_input_tokens=14728,
                         cache_write_tokens=995, total_tokens=15972)
    assert cost == pytest.approx(0.0079108)
    failed = {**attempt, "confirmation_id": "confirm-1", "review_status": "failed",
              "usage": usage, "cost_usd": cost}
    next_turn = dict(input_tokens=500, output_tokens=50, cached_input_tokens=300,
                     cache_write_tokens=100, total_tokens=550)
    cumulative = {key: result["usage"][key] + value for key, value in next_turn.items()}
    second = {"usage": cumulative, "cost_usd": 0.0305467}
    usage, cost = account(run, second, attempt, [
        failed,
        {**failed, "slot": "bravo"},
        {**failed, "session_id": "replaced"},
        {**attempt, "usage": next_turn, "cost_usd": 0.002},
    ])
    assert usage == next_turn
    assert cost == pytest.approx(0.002)
    assert account(run, {}, attempt, [failed]) == ({}, None)


def test_opencode_confirmation_preserves_latest_turn_usage_and_native_cost():
    turn = {"usage": {"input_tokens": 20, "output_tokens": 4}, "cost_usd": 0.004}
    run = {"model": "opencode::provider/model", "usage": {"input_tokens": 100}, "cost_usd": 0.02}
    assert review.conversation.confirmation_accounting(run, turn, {}, []) == (
        turn["usage"], turn["cost_usd"],
    )
