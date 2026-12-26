from __future__ import annotations

import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rollout_capture  # noqa: E402
import review_suite_core  # noqa: E402
import review_suite_local  # noqa: E402
from review_suite_core.opencode_driver import REVIEW_METADATA_PREFIX  # noqa: E402
from review_suite_core.review_backend import prepare_review_launch  # noqa: E402


THREAD_SCHEMA = """
create table threads (
    id text primary key,
    rollout_path text,
    cwd text,
    source text,
    created_at integer,
    updated_at integer,
    tokens_used integer,
    model text,
    reasoning_effort text,
    title text
)
"""


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _assistant_message(text: str) -> dict[str, object]:
    return {
        "type": "response_item",
        "payload": {
            "type": "message",
            "role": "assistant",
            "phase": "final_answer",
            "content": [{"text": text}],
        },
    }


def _launcher_rollout(path: Path, text: str) -> None:
    _write_jsonl(
        path,
        [
            {"type": "session_meta", "payload": {}},
            {"type": "event_msg", "payload": {"type": "entered_review_mode"}},
            _assistant_message(text),
            {"type": "event_msg", "payload": {"type": "task_complete"}},
        ],
    )


def _child_rollout(
    path: Path,
    *,
    model: str,
    reasoning_effort: str,
    usage: dict[str, int],
    text: str,
    parent_thread_id: str,
    thread_id: str | None = None,
    cwd: str | None = None,
    timestamp: str | None = None,
) -> None:
    total_tokens = int(usage["input_tokens"]) + int(usage["output_tokens"])
    _write_jsonl(
        path,
        [
            {
                "type": "session_meta",
                "payload": {
                    "id": thread_id,
                    "parent_thread_id": parent_thread_id,
                    "source": {"subagent": "review"},
                    "cwd": cwd,
                    "timestamp": timestamp,
                },
            },
            {
                "type": "turn_context",
                "payload": {
                    "model": model,
                    "effort": reasoning_effort,
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            **usage,
                            "reasoning_output_tokens": 0,
                            "total_tokens": total_tokens,
                        },
                        "last_token_usage": {
                            **usage,
                            "reasoning_output_tokens": 0,
                            "total_tokens": total_tokens,
                        },
                    },
                },
            },
            _assistant_message(text),
        ],
    )


def test_rollout_activity_summary_ignores_token_count_heartbeats(
    tmp_path: Path,
) -> None:
    rollout = tmp_path / "heartbeat-only.jsonl"
    _write_jsonl(
        rollout,
        [
            {
                "timestamp": "2026-04-23T20:00:00Z",
                "type": "session_meta",
                "payload": {},
            },
            {
                "timestamp": "2026-04-23T20:00:01Z",
                "type": "turn_context",
                "payload": {},
            },
            {
                "timestamp": "2026-04-23T20:05:01Z",
                "type": "event_msg",
                "payload": {"type": "token_count", "info": {}},
            },
        ],
    )

    summary = rollout_capture.rollout_activity_summary(rollout)

    assert summary["last_event_at"].isoformat() == "2026-04-23T20:05:01+00:00"
    assert summary["last_meaningful_at"] is None
    assert summary["last_meaningful_type"] is None


def test_rollout_activity_summary_tracks_recovered_writes(tmp_path: Path) -> None:
    rollout = tmp_path / "recovered.jsonl"
    _write_jsonl(rollout, [_assistant_message("Earlier response.")])
    with rollout.open("a", encoding="utf-8") as handle:
        handle.write('{"type":"response_item\n')
        handle.write(
            json.dumps(
                {
                    "timestamp": "2026-04-23T20:05:01Z",
                    "type": "response_item",
                    "payload": {"type": "function_call"},
                }
            )
            + "\n"
        )

    summary = rollout_capture.rollout_activity_summary(rollout)

    assert summary["last_meaningful_at"].isoformat() == "2026-04-23T20:05:01+00:00"
    assert summary["last_meaningful_type"] == "function_call"
    assert rollout_capture.rollout_final_assistant_text(rollout) == ""


def test_rollout_activity_summary_tracks_assistant_activity(tmp_path: Path) -> None:
    rollout = tmp_path / "assistant-output.jsonl"
    _write_jsonl(
        rollout,
        [
            {
                "timestamp": "2026-04-23T20:00:00Z",
                "type": "session_meta",
                "payload": {},
            },
            {
                "timestamp": "2026-04-23T20:00:01Z",
                "type": "turn_context",
                "payload": {},
            },
            {
                "timestamp": "2026-04-23T20:03:01Z",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"text": "No findings."}],
                },
            },
        ],
    )

    summary = rollout_capture.rollout_activity_summary(rollout)

    assert summary["last_meaningful_at"].isoformat() == "2026-04-23T20:03:01+00:00"
    assert summary["last_meaningful_type"] == "message"


def test_rollout_activity_summary_tracks_custom_tool_activity(tmp_path: Path) -> None:
    rollout = tmp_path / "tool-output.jsonl"
    _write_jsonl(
        rollout,
        [
            {
                "timestamp": "2026-04-23T20:00:00Z",
                "type": "session_meta",
                "payload": {},
            },
            {
                "timestamp": "2026-04-23T20:00:01Z",
                "type": "turn_context",
                "payload": {},
            },
            {
                "timestamp": "2026-04-23T20:04:01Z",
                "type": "response_item",
                "payload": {"type": "custom_tool_call", "name": "exec_command"},
            },
        ],
    )

    summary = rollout_capture.rollout_activity_summary(rollout)

    assert summary["last_meaningful_at"].isoformat() == "2026-04-23T20:04:01+00:00"
    assert summary["last_meaningful_type"] == "custom_tool_call"


def test_rollout_activity_summary_preserves_activity_across_compaction(
    tmp_path: Path,
) -> None:
    rollout = tmp_path / "compacted.jsonl"
    _write_jsonl(
        rollout,
        [
            {
                "timestamp": "2026-04-23T20:00:00Z",
                "type": "response_item",
                "payload": {"type": "custom_tool_call_output"},
            },
            {
                "timestamp": "2026-04-23T20:00:01Z",
                "type": "turn_context",
                "payload": {},
            },
        ],
    )

    summary = rollout_capture.rollout_activity_summary(rollout)

    assert summary["last_meaningful_at"].isoformat() == "2026-04-23T20:00:00+00:00"
    assert summary["last_meaningful_type"] == "custom_tool_call_output"


def _insert_thread(
    con: sqlite3.Connection,
    *,
    thread_id: str,
    rollout_path: Path,
    cwd: str,
    source: str,
    created_at: int,
    updated_at: int,
    tokens_used: int,
    title: str,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> None:
    con.execute(
        """
        insert into threads (
            id, rollout_path, cwd, source, created_at, updated_at, tokens_used, model, reasoning_effort, title
        ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            thread_id,
            str(rollout_path),
            cwd,
            source,
            created_at,
            updated_at,
            tokens_used,
            model,
            reasoning_effort,
            title,
        ],
    )


def _minimal_roster() -> dict[str, object]:
    return {
        "variants": [
            {
                "id": "gpt-5.4-xhigh",
                "model": "gpt-5.4",
                "reasoning_effort": "xhigh",
                "pricing": {
                    "input_per_million_usd": 2.5,
                    "cached_input_per_million_usd": 0.25,
                    "output_per_million_usd": 15.0,
                },
            },
            {
                "id": "gpt-5.3-codex-medium",
                "model": "gpt-5.3-codex",
                "reasoning_effort": "medium",
                "pricing": {
                    "input_per_million_usd": 1.75,
                    "cached_input_per_million_usd": 0.175,
                    "output_per_million_usd": 14.0,
                },
            },
        ]
    }


def _minimal_rubric() -> dict[str, object]:
    return {
        "basis": [
            "valid_findings_vs_none",
            "more_valid_findings",
            "better_finding_validity",
            "better_bug_coverage",
            "false_positive_loss",
            "hallucinated_finding_loss",
            "fringe_finding_loss",
            "tie_clean",
            "tie_both_useful",
        ],
    }


def test_collect_round_results_persists_each_exited_reviewer_immediately(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_dir = tmp_path / "state"
    review_cwd = tmp_path / "repo"
    review_cwd.mkdir()
    sqlite_path = tmp_path / "state_5.sqlite"

    alpha_stdout = tmp_path / "alpha.stdout"
    alpha_stderr = tmp_path / "alpha.stderr"
    bravo_stdout = tmp_path / "bravo.stdout"
    bravo_stderr = tmp_path / "bravo.stderr"
    alpha_stdout.write_text("alpha completed body\n", encoding="utf-8")
    alpha_stderr.write_text("", encoding="utf-8")
    bravo_stdout.write_text("bravo completed body\n", encoding="utf-8")
    bravo_stderr.write_text("", encoding="utf-8")

    round_payload = {
        "round_id": "round-live-capture",
        "task_class": "deep_review",
        "selection_mode": "scramble",
        "status": "running",
        "runs": [
            {
                "slot": "alpha",
                "variant_id": "gpt-5.4-xhigh",
                "title": "review-suite::round-live-capture::alpha::gpt-5.4-xhigh",
                "command": ["codex", "review"],
                "pid": 101,
                "started_at": "2026-04-23T12:00:00Z",
                "stdout_path": str(alpha_stdout),
                "stderr_path": str(alpha_stderr),
            },
            {
                "slot": "bravo",
                "variant_id": "gpt-5.3-codex-medium",
                "title": "review-suite::round-live-capture::bravo::gpt-5.3-codex-medium",
                "command": ["codex", "review"],
                "pid": 202,
                "started_at": "2026-04-23T12:00:00Z",
                "stdout_path": str(bravo_stdout),
                "stderr_path": str(bravo_stderr),
            },
        ],
    }

    bravo_checks = {"count": 0}

    def fake_process_is_running(pid: int | None) -> bool:
        if pid == 101:
            return False
        if pid == 202:
            bravo_checks["count"] += 1
            return bravo_checks["count"] == 1
        return False

    writes: list[dict[str, object]] = []
    streamed: list[dict[str, object]] = []

    def fake_write_round(_state_dir: Path, payload: dict[str, object]) -> Path:
        writes.append(json.loads(json.dumps(payload)))
        return _state_dir / "rounds" / f"{payload['round_id']}.json"

    monkeypatch.setattr(
        review_suite_local, "_process_is_running", fake_process_is_running
    )
    monkeypatch.setattr(
        review_suite_local, "find_review_child_thread", lambda **_: None
    )
    monkeypatch.setattr(review_suite_local, "write_round", fake_write_round)
    monkeypatch.setattr(
        review_suite_local,
        "_print_live_completed_run",
        lambda run: streamed.append(dict(run)),
    )
    monkeypatch.setattr(review_suite_local.time, "sleep", lambda _: None)

    completed = review_suite_local.collect_round_results(
        round_payload=round_payload,
        roster=_minimal_roster(),
        state_dir=state_dir,
        review_cwd=review_cwd,
        sqlite_path=sqlite_path,
        progress_interval_seconds=3600,
        wait=True,
    )

    alpha_partial = next(
        snapshot
        for snapshot in writes
        if snapshot["status"] == "running"
        and snapshot["runs"][0].get("reviewer_output") == "alpha completed body"
        and not snapshot["runs"][1].get("reviewer_output")
    )
    assert alpha_partial["runs"][0]["review_status"] == "completed"
    assert [run["slot"] for run in streamed] == ["alpha", "bravo"]
    assert completed["live_completion_statuses"] == {
        "alpha": "completed",
        "bravo": "completed",
    }
    assert all(
        "stdout_path" not in run and "stderr_path" not in run and "pid" not in run
        for run in completed["runs"]
    )
    assert not alpha_stdout.exists()
    assert not alpha_stderr.exists()
    assert not bravo_stdout.exists()
    assert not bravo_stderr.exists()


def test_collect_round_results_resolves_identical_parallel_launches_by_parent(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    sqlite_path = tmp_path / "state_5.sqlite"
    review_cwd = r"C:\repo\demo"
    prompt_title = "Review the code changes against the base branch 'main'."

    launcher_alpha_rollout = tmp_path / "launcher-alpha.jsonl"
    child_alpha_rollout = tmp_path / "child-alpha.jsonl"
    launcher_bravo_rollout = tmp_path / "launcher-bravo.jsonl"
    child_bravo_rollout = tmp_path / "child-bravo.jsonl"
    _launcher_rollout(launcher_alpha_rollout, "launcher alpha text")
    _launcher_rollout(launcher_bravo_rollout, "launcher bravo text")
    _child_rollout(
        child_alpha_rollout,
        model="gpt-5.4",
        reasoning_effort="xhigh",
        usage={"input_tokens": 1200, "cached_input_tokens": 300, "output_tokens": 70},
        text="alpha child findings",
        parent_thread_id="launcher-alpha",
    )
    _child_rollout(
        child_bravo_rollout,
        model="gpt-5.4",
        reasoning_effort="xhigh",
        usage={"input_tokens": 900, "cached_input_tokens": 200, "output_tokens": 40},
        text="bravo child findings",
        parent_thread_id="launcher-bravo",
    )

    con = sqlite3.connect(sqlite_path)
    con.execute(THREAD_SCHEMA)
    _insert_thread(
        con,
        thread_id="launcher-alpha",
        rollout_path=launcher_alpha_rollout,
        cwd=review_cwd,
        source="exec",
        created_at=1_700_000_100,
        updated_at=1_700_000_160,
        tokens_used=0,
        title=prompt_title,
    )
    _insert_thread(
        con,
        thread_id="child-alpha",
        rollout_path=child_alpha_rollout,
        cwd=review_cwd,
        source='{"subagent":"review"}',
        created_at=1_700_000_101,
        updated_at=1_700_000_160,
        tokens_used=1_570,
        title=prompt_title,
        model="gpt-5.4",
        reasoning_effort="xhigh",
    )
    _insert_thread(
        con,
        thread_id="launcher-bravo",
        rollout_path=launcher_bravo_rollout,
        cwd=review_cwd,
        source="exec",
        created_at=1_700_000_100,
        updated_at=1_700_000_140,
        tokens_used=0,
        title=prompt_title,
    )
    _insert_thread(
        con,
        thread_id="child-bravo",
        rollout_path=child_bravo_rollout,
        cwd=review_cwd,
        source='{"subagent":"review"}',
        created_at=1_700_000_101,
        updated_at=1_700_000_140,
        tokens_used=1_140,
        title=prompt_title,
        model="gpt-5.4",
        reasoning_effort="xhigh",
    )
    con.commit()
    con.close()

    alpha_stdout = tmp_path / "alpha.stdout"
    alpha_stderr = tmp_path / "alpha.stderr"
    bravo_stdout = tmp_path / "bravo.stdout"
    bravo_stderr = tmp_path / "bravo.stderr"
    alpha_stdout.write_text("", encoding="utf-8")
    bravo_stdout.write_text("", encoding="utf-8")
    alpha_stderr.write_text("Session ID: launcher-alpha\n", encoding="utf-8")
    bravo_stderr.write_text("Session ID: launcher-bravo\n", encoding="utf-8")

    round_payload = {
        "round_id": "round-1",
        "task_class": "deep_review",
        "selection_mode": "scramble",
        "status": "running",
        "runs": [
            {
                "slot": "alpha",
                "variant_id": "gpt-5.4-xhigh",
                "title": "review-suite::round-1::alpha::gpt-5.4-xhigh",
                "command": ["codex", "review"],
                "started_at": "2023-11-14T22:15:00Z",
                "stdout_path": str(alpha_stdout),
                "stderr_path": str(alpha_stderr),
            },
            {
                "slot": "bravo",
                "variant_id": "gpt-5.3-codex-medium",
                "title": "review-suite::round-1::bravo::gpt-5.3-codex-medium",
                "command": ["codex", "review"],
                "started_at": "2023-11-14T22:15:00Z",
                "stdout_path": str(bravo_stdout),
                "stderr_path": str(bravo_stderr),
            },
        ],
    }

    completed = review_suite_local.collect_round_results(
        round_payload=round_payload,
        roster=_minimal_roster(),
        state_dir=state_dir,
        review_cwd=Path(review_cwd),
        sqlite_path=sqlite_path,
        wait=False,
    )

    runs_by_slot = {run["slot"]: run for run in completed["runs"]}
    assert runs_by_slot["alpha"]["session_id"] == "launcher-alpha"
    assert runs_by_slot["alpha"]["thread_id"] == "child-alpha"
    assert runs_by_slot["alpha"]["tokens_used"] == 1_570
    assert runs_by_slot["alpha"]["usage"] == {
        "input_tokens": 1200,
        "cached_input_tokens": 300,
        "output_tokens": 70,
    }
    assert runs_by_slot["alpha"]["cost_usd"] == pytest.approx(0.003375)
    assert runs_by_slot["alpha"]["reviewer_output"] == "alpha child findings"
    assert (
        runs_by_slot["alpha"]["reviewer_output_ref"]
        == "rollout://child-alpha/gpt-5.4-xhigh"
    )

    assert runs_by_slot["bravo"]["session_id"] == "launcher-bravo"
    assert runs_by_slot["bravo"]["thread_id"] == "child-bravo"
    assert runs_by_slot["bravo"]["tokens_used"] == 1_140
    assert runs_by_slot["bravo"]["usage"] == {
        "input_tokens": 900,
        "cached_input_tokens": 200,
        "output_tokens": 40,
    }
    assert runs_by_slot["bravo"]["cost_usd"] == pytest.approx(0.00182)
    assert runs_by_slot["bravo"]["reviewer_output"] == "bravo child findings"
    assert (
        runs_by_slot["bravo"]["reviewer_output_ref"]
        == "rollout://child-bravo/gpt-5.3-codex-medium"
    )
    assert review_suite_local.total_usage_tokens(runs_by_slot["alpha"]["usage"]) == 970
    assert review_suite_local.total_usage_tokens(runs_by_slot["bravo"]["usage"]) == 740

    record = review_suite_local.build_record_from_grade(
        round_payload=completed,
        roster=_minimal_roster(),
        rubric=_minimal_rubric(),
        task_id="demo",
        rating_pool_id="arena-phase-v1",
        rank_groups=["alpha", "bravo"],
        basis="valid_findings_vs_none",
        shared_note="ok",
    )
    record_runs = {run["variant_id"]: run for run in record["runs"]}
    assert record_runs["gpt-5.4-xhigh"]["cost_usd"] == pytest.approx(0.003375)
    assert record_runs["gpt-5.3-codex-medium"]["cost_usd"] == pytest.approx(0.00182)


def test_rollout_summary_requires_final_answer_phase(tmp_path: Path) -> None:
    rollout = tmp_path / "unfinished.jsonl"
    _write_jsonl(
        rollout,
        [
            {"type": "session_meta", "payload": {"parent_thread_id": "launcher"}},
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "phase": "commentary",
                    "content": [{"text": "Still reviewing."}],
                },
            },
        ],
    )

    assert rollout_capture.rollout_final_assistant_text(rollout) == ""


def test_collect_round_results_rejects_child_lookup_when_launcher_id_is_missing(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    sqlite_path = tmp_path / "state_5.sqlite"
    review_cwd = r"C:\repo\demo"
    prompt_title = "You are reviewing a manually supplied diff artifact."

    child_rollout = tmp_path / "child-only.jsonl"
    _child_rollout(
        child_rollout,
        model="gpt-5.4",
        reasoning_effort="xhigh",
        usage={"input_tokens": 500, "cached_input_tokens": 100, "output_tokens": 25},
        text="child only findings",
        parent_thread_id="unknown-launcher",
    )

    con = sqlite3.connect(sqlite_path)
    con.execute(THREAD_SCHEMA)
    _insert_thread(
        con,
        thread_id="child-only",
        rollout_path=child_rollout,
        cwd=review_cwd,
        source='{"subagent":"review"}',
        created_at=1_700_000_200,
        updated_at=1_700_000_240,
        tokens_used=625,
        title=prompt_title,
        model="gpt-5.4",
        reasoning_effort="xhigh",
    )
    con.commit()
    con.close()

    stdout_path = tmp_path / "stdout.txt"
    stderr_path = tmp_path / "stderr.txt"
    stdout_path.write_text("", encoding="utf-8")
    stderr_path.write_text("no session marker here\n", encoding="utf-8")

    round_payload = {
        "round_id": "round-2",
        "task_class": "deep_review",
        "selection_mode": "scramble",
        "status": "running",
        "runs": [
            {
                "slot": "alpha",
                "variant_id": "gpt-5.4-xhigh",
                "title": "review-suite::round-2::alpha::gpt-5.4-xhigh",
                "command": ["codex", "review"],
                "started_at": "2023-11-14T22:16:40Z",
                "stdout_path": str(stdout_path),
                "stderr_path": str(stderr_path),
            }
        ],
    }

    completed = review_suite_local.collect_round_results(
        round_payload=round_payload,
        roster={"variants": [_minimal_roster()["variants"][0]]},
        state_dir=state_dir,
        review_cwd=Path(review_cwd),
        sqlite_path=sqlite_path,
        wait=False,
    )

    run = completed["runs"][0]
    assert run["session_id"] is None
    assert run["thread_id"] is None
    assert run["reviewer_output"] == ""
    assert run["review_status"] == "process_died"


def test_collect_round_results_matches_review_child_created_after_default_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "state"
    sqlite_path = tmp_path / "state_5.sqlite"
    review_cwd = r"C:\repo\demo"
    prompt_title = "Review the code changes against the base branch 'main'."

    launcher_rollout = tmp_path / "launcher.jsonl"
    child_rollout = tmp_path / "child.jsonl"
    _launcher_rollout(launcher_rollout, "launcher text")
    _child_rollout(
        child_rollout,
        model="gpt-5.4",
        reasoning_effort="xhigh",
        usage={"input_tokens": 840, "cached_input_tokens": 240, "output_tokens": 36},
        text="slow child findings",
        parent_thread_id="launcher-alpha",
    )

    con = sqlite3.connect(sqlite_path)
    con.execute(THREAD_SCHEMA)
    _insert_thread(
        con,
        thread_id="launcher-alpha",
        rollout_path=launcher_rollout,
        cwd=review_cwd,
        source="exec",
        created_at=1_700_000_100,
        updated_at=1_700_000_200,
        tokens_used=0,
        title=prompt_title,
    )
    _insert_thread(
        con,
        thread_id="child-alpha",
        rollout_path=child_rollout,
        cwd=review_cwd,
        source='{"subagent":"review"}',
        created_at=1_700_000_112,
        updated_at=1_700_000_190,
        tokens_used=876,
        title=prompt_title,
        model="gpt-5.4",
        reasoning_effort="xhigh",
    )
    unrelated_paths = set()
    for thread_id, cwd, created_at in (
        ("older-child", review_cwd, 1_699_000_000),
        ("foreign-child", r"C:\repo\elsewhere", 1_700_000_180),
    ):
        unrelated = tmp_path / f"{thread_id}.jsonl"
        unrelated.write_text("unrelated history", encoding="utf-8")
        unrelated_paths.add(unrelated)
        _insert_thread(
            con, thread_id=thread_id, rollout_path=unrelated, cwd=cwd,
            source=rollout_capture.REVIEW_SUBAGENT_SOURCE, created_at=created_at,
            updated_at=1_700_000_190, tokens_used=0, title=prompt_title,
        )
    con.commit()
    con.close()
    read_meta = rollout_capture.rollout_parent_thread_id

    def read_candidate(path):
        assert path not in unrelated_paths, f"opened unrelated review history: {path}"
        return read_meta(path)

    monkeypatch.setattr(rollout_capture, "rollout_parent_thread_id", read_candidate)

    stdout_path = tmp_path / "stdout.txt"
    stderr_path = tmp_path / "stderr.txt"
    stdout_path.write_text("", encoding="utf-8")
    stderr_path.write_text("Session ID: launcher-alpha\n", encoding="utf-8")

    round_payload = {
        "round_id": "round-slow-child",
        "task_class": "deep_review",
        "selection_mode": "scramble",
        "status": "running",
        "runs": [
            {
                "slot": "alpha",
                "variant_id": "gpt-5.4-xhigh",
                "title": "review-suite::round-slow-child::alpha::gpt-5.4-xhigh",
                "command": ["codex", "review"],
                "started_at": "2023-11-14T22:15:00Z",
                "stdout_path": str(stdout_path),
                "stderr_path": str(stderr_path),
            }
        ],
    }

    completed = review_suite_local.collect_round_results(
        round_payload=round_payload,
        roster={"variants": [_minimal_roster()["variants"][0]]},
        state_dir=state_dir,
        review_cwd=Path(review_cwd),
        sqlite_path=sqlite_path,
        wait=False,
    )

    run = completed["runs"][0]
    assert run["session_id"] == "launcher-alpha"
    assert run["thread_id"] == "child-alpha"
    assert run["tokens_used"] == 876
    assert run["usage"] == {
        "input_tokens": 840,
        "cached_input_tokens": 240,
        "output_tokens": 36,
    }
    assert run["cost_usd"] == pytest.approx(0.0021)
    assert run["reviewer_output"] == "slow child findings"


def test_collect_round_results_retries_child_lookup_after_launcher_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state"
    sqlite_path = tmp_path / "state_5.sqlite"
    review_cwd = r"C:\repo\demo"
    prompt_title = "Review the code changes against the base branch 'main'."

    launcher_rollout = tmp_path / "launcher.jsonl"
    child_rollout = tmp_path / "child.jsonl"
    _launcher_rollout(launcher_rollout, "launcher text")
    _child_rollout(
        child_rollout,
        model="gpt-5.4",
        reasoning_effort="xhigh",
        usage={"input_tokens": 750, "cached_input_tokens": 200, "output_tokens": 30},
        text="delayed child findings",
        parent_thread_id="launcher-alpha",
    )

    launcher_thread = {
        "id": "launcher-alpha",
        "rollout_path": str(launcher_rollout),
        "cwd": review_cwd,
        "source": "exec",
        "created_at": 1_700_000_100,
        "updated_at": 1_700_000_140,
        "tokens_used": 0,
        "model": None,
        "reasoning_effort": None,
        "title": prompt_title,
    }
    child_thread = {
        "id": "child-alpha",
        "rollout_path": str(child_rollout),
        "cwd": review_cwd,
        "source": '{"subagent":"review"}',
        "created_at": 1_700_000_101,
        "updated_at": 1_700_000_150,
        "tokens_used": 780,
        "model": "gpt-5.4",
        "reasoning_effort": "xhigh",
        "title": prompt_title,
    }

    stdout_path = tmp_path / "stdout.txt"
    stderr_path = tmp_path / "stderr.txt"
    stdout_path.write_text("", encoding="utf-8")
    stderr_path.write_text("Session ID: launcher-alpha\n", encoding="utf-8")

    round_payload = {
        "round_id": "round-3",
        "task_class": "deep_review",
        "selection_mode": "scramble",
        "status": "running",
        "runs": [
            {
                "slot": "alpha",
                "variant_id": "gpt-5.4-xhigh",
                "title": "review-suite::round-3::alpha::gpt-5.4-xhigh",
                "command": ["codex", "review"],
                "started_at": "2023-11-14T22:15:00Z",
                "stdout_path": str(stdout_path),
                "stderr_path": str(stderr_path),
            }
        ],
    }

    child_lookup_calls = {"count": 0}

    monkeypatch.setattr(
        review_suite_local, "find_thread_by_id", lambda **_: launcher_thread
    )

    def delayed_child_lookup(**_: object) -> dict[str, object] | None:
        child_lookup_calls["count"] += 1
        if child_lookup_calls["count"] == 1:
            return None
        return child_thread

    monkeypatch.setattr(
        review_suite_local, "find_review_child_thread", delayed_child_lookup
    )
    monkeypatch.setattr(review_suite_local.time, "sleep", lambda _: None)

    completed = review_suite_local.collect_round_results(
        round_payload=round_payload,
        roster={"variants": [_minimal_roster()["variants"][0]]},
        state_dir=state_dir,
        review_cwd=Path(review_cwd),
        sqlite_path=sqlite_path,
        wait=False,
    )

    run = completed["runs"][0]
    assert child_lookup_calls["count"] >= 2
    assert run["session_id"] == "launcher-alpha"
    assert run["thread_id"] == "child-alpha"
    assert run["tokens_used"] == 780
    assert run["usage"] == {
        "input_tokens": 750,
        "cached_input_tokens": 200,
        "output_tokens": 30,
    }
    assert run["cost_usd"] == pytest.approx(0.001875)
    assert run["reviewer_output"] == "delayed child findings"


def test_core_usage_tokens_exclude_cache_reads_and_fold_reasoning() -> None:
    usage = {
        "input_tokens": 2_417_374,
        "cached_input_tokens": 2_340_864,
        "output_tokens": 23_880,
        "reasoning_output_tokens": 1_200,
    }

    assert review_suite_local.total_usage_tokens(usage) == 101_590
    assert review_suite_core.core_usage_tokens(usage) == 101_590


def test_core_usage_tokens_keep_cache_writes_as_input() -> None:
    usage = {
        "input_tokens": 1_000,
        "cached_input_tokens": 400,
        "cache_write_tokens": 100,
        "output_tokens": 50,
    }

    assert review_suite_core.core_usage_tokens(usage) == 650


def test_run_total_tokens_prefers_usage_then_falls_back_to_tokens_used() -> None:
    assert (
        review_suite_core.run_total_tokens(
            {
                "usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 80,
                    "output_tokens": 5,
                }
            }
        )
        == 25
    )
    assert (
        review_suite_core.run_total_tokens({"usage": {}, "tokens_used": 1_654_249})
        == 1_654_249
    )
    assert review_suite_core.run_total_tokens({}) == 0


def test_run_total_tokens_trusts_zero_core_usage_over_tokens_used() -> None:
    run = {
        "usage": {"input_tokens": 100, "cached_input_tokens": 100, "output_tokens": 0},
        "tokens_used": 5_000,
    }

    assert review_suite_core.run_total_tokens(run) == 0


def test_run_total_tokens_rejects_bool_tokens_used() -> None:
    assert review_suite_core.run_total_tokens({"usage": {}, "tokens_used": True}) == 0


def test_compact_benchmark_run_keeps_int_and_drops_bool_tokens_used() -> None:
    kept = review_suite_local.compact_benchmark_run(
        {"variant_id": "alpha", "tokens_used": 123}
    )
    dropped = review_suite_local.compact_benchmark_run(
        {"variant_id": "alpha", "tokens_used": True}
    )

    assert kept["tokens_used"] == 123
    assert "tokens_used" not in dropped


def test_compute_cost_and_total_tokens_treat_cached_input_as_subset() -> None:
    variant = _minimal_roster()["variants"][0]
    usage = {
        "input_tokens": 2_417_374,
        "cached_input_tokens": 2_340_864,
        "output_tokens": 23_880,
    }

    assert review_suite_local.total_usage_tokens(usage) == 100_390
    assert review_suite_local.compute_cost_usd(variant, usage) == pytest.approx(
        1.134691
    )


def test_compute_cost_splits_cache_write_tokens() -> None:
    variant = {
        "pricing": {
            "input_per_million_usd": 5.0,
            "cached_input_per_million_usd": 0.5,
            "cache_write_input_per_million_usd": 6.25,
            "output_per_million_usd": 30.0,
        }
    }
    usage = {
        "input_tokens": 100,
        "cached_input_tokens": 20,
        "cache_write_tokens": 30,
        "output_tokens": 10,
    }

    assert review_suite_local.compute_cost_usd(variant, usage) == pytest.approx(
        0.000748
    )


def test_default_roster_includes_current_model_pricing() -> None:
    roster_path = Path(__file__).resolve().parents[1] / "references" / "roster.json"
    roster = review_suite_local.load_roster(roster_path)
    index = review_suite_local.variant_index(roster)

    astra_layout = {
        variant["reasoning_effort"]: (variant["task_classes"], variant["state"])
        for variant in index.values()
        if variant["model"] == "gpt-6.3-astra"
    }
    assert astra_layout == {
        "low": (["base_review", "deep_review"], "active"),
        "medium": (["base_review", "deep_review"], "active"),
        "high": (["deep_review"], "active"),
        "xhigh": (["deep_review"], "active"),
        "max": (["deep_review"], "active"),
    }
    assert not any(
        variant["model"].startswith("gpt-5.4")
        for task_class in ("base_review", "deep_review")
        for variant in review_suite_local.eligible_variants(roster, task_class)
    )

    expected_pricing = {
        "gpt-6-astra": {
            "input_per_million_usd": 10.0,
            "cached_input_per_million_usd": 1.0,
            "cache_write_input_per_million_usd": 12.5,
            "output_per_million_usd": 50.0,
        },
        "gpt-5.6-sol": {
            "input_per_million_usd": 5.0,
            "cached_input_per_million_usd": 0.5,
            "cache_write_input_per_million_usd": 6.25,
            "output_per_million_usd": 30.0,
        },
        "gpt-5.6-terra": {
            "input_per_million_usd": 2.0,
            "cached_input_per_million_usd": 0.2,
            "cache_write_input_per_million_usd": 2.5,
            "output_per_million_usd": 12.0,
        },
        "gpt-5.6-luna": {
            "input_per_million_usd": 0.2,
            "cached_input_per_million_usd": 0.02,
            "cache_write_input_per_million_usd": 0.25,
            "output_per_million_usd": 1.2,
        },
    }
    for variant in index.values():
        if variant["model"] in expected_pricing:
            assert variant["pricing"] == expected_pricing[variant["model"]]


@pytest.mark.parametrize(
    "pool_name,task_class,model_id,provider_model,efforts",
    [
        ("arena_base", "base_review", "deepseek-v4.1-flash-1214", "opencode-go/deepseek-v4.1-flash", ("low", "high", "max")),
        ("arena_deep", "deep_review", "deepseek-v4.1-flash-1214", "opencode-go/deepseek-v4.1-flash", ("high", "max")),
        ("arena_base", "base_review", "glm-5.4", "opencode-go/glm-5.4", ("low", "high", "max")),
        ("arena_deep", "deep_review", "glm-5.4", "opencode-go/glm-5.4", ("max",)),
    ],
)
def test_opencode_arena_selection_launches_current_versions(
    tmp_path: Path,
    pool_name: str,
    task_class: str,
    model_id: str,
    provider_model: str,
    efforts: tuple[str, ...],
) -> None:
    roster_path = Path(__file__).resolve().parents[1] / "references" / "roster.json"
    roster = review_suite_local.load_roster(roster_path)
    pool = review_suite_core.load_config(tmp_path / "state")["arena"]["pools"][pool_name]
    expected_efforts = {f"{model_id}-{effort}": effort for effort in efforts}
    opponents = ("glm-5.3-flash-high", "glm-5.3-flash-max", "deepseek-v4.1-flash-1214-high")
    candidates = set(expected_efforts) | set(opponents[: 4 - len(efforts)])
    payload = review_suite_local.select_pair(
        roster=roster,
        operational_state=review_suite_local.default_operational_state(),
        records=[
            {"task_class": task_class, "rating_pool_id": pool["rating_pool_id"], "runs": []}
            for _ in pool["variant_groups"]
        ],
        task_class=task_class,
        review_cwd=tmp_path,
        seed=0,
        rating_pool_id=pool["rating_pool_id"],
        variant_groups=pool["variant_groups"],
        variant_ids=pool["variant_ids"],
        excluded_variant_ids=set(pool["variant_ids"]) - candidates,
    )
    selected = {run["variant_id"]: run for run in payload["runs"]}
    for variant_id, effort in expected_efforts.items():
        run = selected[variant_id]
        launch = prepare_review_launch(
            tool_name="review-suite",
            model=run["model"],
            reasoning_effort=run["reasoning_effort"],
            title="review-suite::test",
            review_root=tmp_path,
            base="main",
            allow_unsafe_windows_wsl_fallback=False,
        )
        assert launch.command[launch.command.index("--model") + 1] == provider_model
        assert launch.command[launch.command.index("--variant") + 1] == effort


def test_collect_round_results_preserves_foreign_review_cwd_for_capture(
    monkeypatch, tmp_path: Path
) -> None:
    class ForeignReviewCwd:
        def __str__(self) -> str:
            return r"C:\repo\demo"

        def resolve(self) -> Path:
            raise AssertionError(
                "foreign review cwd should not be resolved during capture lookup"
            )

    state_dir = tmp_path / "state"
    stdout_path = tmp_path / "stdout.txt"
    stderr_path = tmp_path / "stderr.txt"
    stdout_path.write_text("", encoding="utf-8")
    stderr_path.write_text("Session ID: launcher-alpha\n", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_collect(**kwargs: object) -> dict[str, object]:
        captured["review_cwd"] = kwargs["review_cwd"]
        return {
            "slot": "alpha",
            "variant_id": "gpt-5.4-xhigh",
            "status": "completed",
            "reviewer_output": "No findings.",
        }

    monkeypatch.setattr(
        review_suite_local, "_collect_completed_run_from_artifacts", fake_collect
    )
    monkeypatch.setattr(review_suite_local, "_cleanup_run_artifacts", lambda item: None)

    completed = review_suite_local.collect_round_results(
        round_payload={
            "round_id": "round-foreign-cwd",
            "task_class": "deep_review",
            "selection_mode": "scramble",
            "status": "running",
            "runs": [
                {
                    "slot": "alpha",
                    "variant_id": "gpt-5.4-xhigh",
                    "title": "review-suite::round-foreign-cwd::alpha::gpt-5.4-xhigh",
                    "stdout_path": str(stdout_path),
                    "stderr_path": str(stderr_path),
                }
            ],
        },
        roster={"variants": [_minimal_roster()["variants"][0]]},
        state_dir=state_dir,
        review_cwd=ForeignReviewCwd(),  # type: ignore[arg-type]
        wait=False,
    )

    assert completed["status"] == "completed"
    assert str(captured["review_cwd"]) == r"C:\repo\demo"


def test_collect_completed_review_capture_does_not_use_title_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stdout_path = tmp_path / "review.stdout.txt"
    stderr_path = tmp_path / "review.stderr.txt"
    stdout_path.write_text("No findings.\n", encoding="utf-8")
    stderr_path.write_text("", encoding="utf-8")

    monkeypatch.setattr(review_suite_local, "find_thread_by_id", lambda **_: None)
    monkeypatch.setattr(
        review_suite_local, "find_review_child_thread", lambda **_: None
    )
    monkeypatch.setattr(review_suite_local.time, "sleep", lambda _: None)

    monkeypatch.setattr(review_suite_local, "enrich_thread_record", lambda thread: {})

    variant = {
        "id": "gpt-5.5-medium",
        "model": "gpt-5.5",
        "reasoning_effort": "medium",
        "pricing": {
            "input_per_million_usd": 5.0,
            "cached_input_per_million_usd": 0.5,
            "output_per_million_usd": 30.0,
        },
    }
    started_at = "2026-04-13T10:00:00Z"
    review_suite_local.collect_completed_review_capture(
        slot="review-1",
        variant_id="gpt-5.5-medium",
        variant=variant,
        title="local-review::repo::review-1",
        command=["codex", "review"],
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        started_at=started_at,
        sqlite_path=tmp_path / "state_5.sqlite",
        review_cwd=tmp_path,
    )

    assert started_at


@pytest.mark.parametrize("indexed_launcher", [True, False])
def test_collect_completed_review_capture_finds_unindexed_review_child(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, indexed_launcher: bool,
) -> None:
    sqlite_path = tmp_path / "state_5.sqlite"
    review_cwd = tmp_path / "repo"
    monkeypatch.setenv("CODEX_HOME", "codex-home")
    started = datetime(2026, 4, 13, 23, 59, 59).astimezone()
    sessions = review_cwd / "codex-home" / "sessions" / "2026" / "04" / "14"
    older_dir = sessions.with_name("13")
    unrelated_old = older_dir / "rollout-2026-04-13T22-00-00-older-session.jsonl"
    launcher_rollout = tmp_path / "launcher.jsonl"
    _launcher_rollout(launcher_rollout, "launcher text")
    with sqlite3.connect(sqlite_path) as con:
        con.execute(THREAD_SCHEMA)
        if indexed_launcher:
            _insert_thread(
                con,
                thread_id="launcher-alpha",
                rollout_path=launcher_rollout,
                cwd=str(review_cwd),
                source="exec",
                created_at=int(started.timestamp()),
                updated_at=int(started.timestamp()),
                tokens_used=0,
                title="review",
            )
        _insert_thread(
            con, thread_id="older-session", rollout_path=unrelated_old, cwd=str(review_cwd),
            source=rollout_capture.REVIEW_SUBAGENT_SOURCE,
            created_at=int(started.timestamp()) - 3600, updated_at=int(started.timestamp()),
            tokens_used=0, title="earlier review",
        )
    con.close()

    # The child started after local midnight, on the day after its launcher.
    sessions.mkdir(parents=True)
    older_dir.mkdir()
    if not indexed_launcher:
        _write_jsonl(older_dir / "rollout-2026-04-13T23-59-59-launcher-alpha.jsonl", [{
            "type": "session_meta",
            "payload": {"id": "launcher-alpha", "timestamp": started.isoformat(), "cwd": str(review_cwd)},
        }])
    _launcher_rollout(unrelated_old, "Unrelated earlier output.")
    read_session_meta = rollout_capture._rollout_session_meta

    def read_candidate(path):
        assert path != unrelated_old, "opened a rollout older than its launcher"
        return read_session_meta(path)

    monkeypatch.setattr(rollout_capture, "_rollout_session_meta", read_candidate)
    child_rollout = sessions / "rollout-2026-04-14T00-00-00-child-alpha.jsonl"
    _child_rollout(
        child_rollout,
        model="gpt-5.4",
        reasoning_effort="xhigh",
        usage={"input_tokens": 840, "cached_input_tokens": 240, "output_tokens": 36},
        text="No findings.",
        parent_thread_id="launcher-alpha",
        thread_id="child-alpha",
        cwd=str(review_cwd),
    )
    _child_rollout(
        sessions / "rollout-2026-04-14T00-00-03-other-worktree.jsonl",
        model="gpt-5.4",
        reasoning_effort="xhigh",
        usage={"input_tokens": 500, "output_tokens": 25},
        text="Findings from another checkout.",
        parent_thread_id="launcher-alpha",
        thread_id="foreign-child",
        cwd=str(tmp_path / "other-worktree"),
    )
    _write_jsonl(
        sessions / "rollout-2026-04-14T00-00-01-other-child.jsonl",
        [
            {
                "type": "session_meta",
                "payload": {
                    "id": "other-child",
                    "parent_thread_id": "launcher-alpha",
                    "source": {"subagent": "compact"},
                },
            },
        ],
    )
    _child_rollout(
        sessions / "rollout-2026-04-14T00-00-02-child-bravo.jsonl",
        model="gpt-5.4",
        reasoning_effort="xhigh",
        usage={"input_tokens": 500, "output_tokens": 25},
        text="Unrelated findings.",
        parent_thread_id="launcher-bravo",
        thread_id="child-bravo",
    )

    stdout_path = tmp_path / "review.stdout.txt"
    stderr_path = tmp_path / "review.stderr.txt"
    stderr_path.write_text("Session ID: launcher-alpha\n", encoding="utf-8")
    monkeypatch.setattr(review_suite_local.time, "sleep", lambda _: None)

    capture = review_suite_local.collect_completed_review_capture(
        slot="review-1",
        variant_id="gpt-5.4-xhigh",
        variant=_minimal_roster()["variants"][0],
        title="local-review::repo::review-1",
        command=["codex", "review"],
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        started_at=started.isoformat(),
        sqlite_path=sqlite_path,
        review_cwd=review_cwd,
    )

    assert capture["thread_id"] == "child-alpha"
    assert capture["rollout_path"] == str(child_rollout)
    assert capture["reviewer_output_ref"] == "rollout://child-alpha/gpt-5.4-xhigh"
    assert capture["reviewer_output"] == "No findings."
    assert capture["review_status"] == "completed"
    assert capture["tokens_used"] == 876
    assert capture["usage"] == {
        "input_tokens": 840,
        "cached_input_tokens": 240,
        "output_tokens": 36,
    }
    assert capture["cost_usd"] == pytest.approx(0.0021)


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="requires a controllable local time zone")
def test_unindexed_review_child_survives_daylight_saving_rollback(monkeypatch, tmp_path):
    launcher_at = "2026-11-01T01:59:59-04:00"
    child_path = tmp_path / "sessions/2026/11/01/rollout-2026-11-01T01-00-00-child-alpha.jsonl"
    child_path.parent.mkdir(parents=True)
    _child_rollout(
        child_path, model="gpt-5.4", reasoning_effort="xhigh",
        usage={"input_tokens": 100, "output_tokens": 5}, text="No findings.",
        parent_thread_id="launcher-alpha", thread_id="child-alpha",
        cwd=str(tmp_path), timestamp="2026-11-01T01:00:00-05:00",
    )
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    try:
        with monkeypatch.context() as local_clock:
            local_clock.setenv("TZ", "EST5EDT,M3.2.0,M11.1.0")
            time.tzset()
            child = rollout_capture.find_review_child_thread(
                sqlite_path=tmp_path / "absent.sqlite",
                parent_thread_id="launcher-alpha", started_at=launcher_at,
                launcher={
                    "created_at": int(datetime.fromisoformat(launcher_at).timestamp()),
                    "rollout_path": "rollout-2026-11-01T01-59-59-launcher-alpha.jsonl",
                    "cwd": str(tmp_path),
                },
                review_cwd=tmp_path,
            )
    finally:
        time.tzset()
    assert child and child["id"] == "child-alpha"


def test_collect_completed_review_capture_prefers_final_message_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stdout_path = tmp_path / "review.stdout.txt"
    stderr_path = tmp_path / "review.stderr.txt"
    final_path = tmp_path / "review.final.txt"
    stdout_path.write_text("", encoding="utf-8")
    stderr_path.write_text("", encoding="utf-8")
    final_path.write_text("No findings from output file.\n", encoding="utf-8")

    monkeypatch.setattr(review_suite_local, "find_thread_by_id", lambda **_: None)
    monkeypatch.setattr(
        review_suite_local, "find_review_child_thread", lambda **_: None
    )
    monkeypatch.setattr(review_suite_local, "enrich_thread_record", lambda thread: {})
    monkeypatch.setattr(review_suite_local.time, "sleep", lambda _: None)

    variant = {
        "id": "gpt-5.5-medium",
        "model": "gpt-5.5",
        "reasoning_effort": "medium",
        "pricing": {
            "input_per_million_usd": 5.0,
            "cached_input_per_million_usd": 0.5,
            "output_per_million_usd": 30.0,
        },
    }

    capture = review_suite_local.collect_completed_review_capture(
        slot="review-1",
        variant_id="gpt-5.5-medium",
        variant=variant,
        title="local-review::repo::review-1",
        command=["codex", "exec"],
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        started_at="2026-04-13T10:00:00Z",
        sqlite_path=tmp_path / "state_5.sqlite",
        review_cwd=tmp_path,
        final_message_path=final_path,
    )

    assert capture["review_status"] == "completed"
    assert capture["reviewer_output"] == "No findings from output file."


def test_collect_completed_review_capture_uses_opencode_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stdout_path = tmp_path / "review.stdout.txt"
    stderr_path = tmp_path / "review.stderr.txt"
    stdout_path.write_text("Review result: clean\n", encoding="utf-8")
    metadata = {
        "session_id": "ses_opencode",
        "usage": {
            "input_tokens": 1500,
            "cached_input_tokens": 1200,
            "output_tokens": 60,
            "total_tokens": 1560,
        },
        "cost_usd": 0.0123,
    }
    stderr_path.write_text(
        REVIEW_METADATA_PREFIX + json.dumps(metadata) + "\n", encoding="utf-8"
    )

    def fail_codex_lookup(**_kwargs: object) -> None:
        raise AssertionError("OpenCode reviews must not query Codex threads")

    monkeypatch.setattr(review_suite_local, "find_thread_by_id", fail_codex_lookup)
    monkeypatch.setattr(
        review_suite_local, "find_review_child_thread", fail_codex_lookup
    )

    capture = review_suite_local.collect_completed_review_capture(
        slot="review-1",
        variant_id="deepseek-flash-medium",
        variant={
            "id": "deepseek-flash-medium",
            "model": "opencode::opencode-go/deepseek-v4.1-flash",
            "reasoning_effort": "medium",
        },
        title="review-suite::round::review-1",
        command=["python", "opencode_driver.py"],
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        started_at=None,
        sqlite_path=tmp_path / "state_5.sqlite",
        review_cwd=tmp_path,
    )

    assert capture["review_status"] == "completed"
    assert capture["session_id"] == "ses_opencode"
    assert capture["thread_id"] is None
    assert capture["usage"]["cached_input_tokens"] == 1200
    assert capture["tokens_used"] == 1560
    assert capture["cost_usd"] == pytest.approx(0.0123)
    assert capture["reviewer_output"] == "Review result: clean"
    assert capture["cooldown_eligible"] is False


def test_collect_completed_review_capture_uses_claude_subscription_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stdout_path = tmp_path / "review.stdout.txt"
    stderr_path = tmp_path / "review.stderr.txt"
    stdout_path.write_text("Review result: clean\n", encoding="utf-8")
    metadata = {
        "session_id": "claude-session",
        "cost_usd": 0.41,
        "actual_model": "claude-opus-5-5",
        "actual_models": ["claude-opus-5-5"],
        "usage": {
            "input_tokens": 40,
            "cached_input_tokens": 20,
            "output_tokens": 10,
            "total_tokens": 50,
        },
    }
    stderr_path.write_text(
        "[review-suite] claude-metadata: " + json.dumps(metadata) + "\n",
        encoding="utf-8",
    )

    def fail_codex_lookup(**_kwargs: object) -> None:
        raise AssertionError("Claude reviews must not query Codex threads")

    monkeypatch.setattr(review_suite_local, "find_thread_by_id", fail_codex_lookup)
    monkeypatch.setattr(
        review_suite_local, "find_review_child_thread", fail_codex_lookup
    )
    capture = review_suite_local.collect_completed_review_capture(
        slot="review-1",
        variant_id="claude-opus-5.5-medium",
        variant={
            "id": "claude-opus-5.5-medium",
            "model": "claude::claude-opus-5-5",
            "reasoning_effort": "medium",
            "state": "disabled",
        },
        title="review-suite::round::review-1",
        command=["python", "claude_driver.py"],
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        started_at=None,
        sqlite_path=tmp_path / "state.sqlite",
        review_cwd=tmp_path,
    )
    assert capture["review_status"] == "completed"
    assert capture["actual_model"] == "claude-opus-5-5"
    assert capture["usage"]["cached_input_tokens"] == 20
    assert capture["cost_usd"] == 0.41
    assert (
        review_suite_local.compact_benchmark_run(capture)["actual_model"]
        == "claude-opus-5-5"
    )


def test_collect_completed_review_capture_marks_opencode_failure_cooldown_eligible(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stdout_path = tmp_path / "review.stdout.txt"
    stderr_path = tmp_path / "review.stderr.txt"
    stdout_path.write_text("", encoding="utf-8")
    metadata = {
        "session_id": "ses_opencode",
        "usage": {},
        "error_class": "capacity",
        "error_name": "ProviderError",
        "error_message": "rate limit exceeded",
    }
    stderr_path.write_text(
        REVIEW_METADATA_PREFIX + json.dumps(metadata) + "\n", encoding="utf-8"
    )

    def fail_codex_lookup(**_kwargs: object) -> None:
        raise AssertionError("OpenCode reviews must not query Codex threads")

    monkeypatch.setattr(review_suite_local, "find_thread_by_id", fail_codex_lookup)
    monkeypatch.setattr(
        review_suite_local, "find_review_child_thread", fail_codex_lookup
    )

    capture = review_suite_local.collect_completed_review_capture(
        slot="review-1",
        variant_id="deepseek-v4.1-flash-low",
        variant={
            "id": "deepseek-v4.1-flash-low",
            "model": "opencode::opencode-go/deepseek-v4.1-flash",
            "reasoning_effort": "low",
        },
        title="review-suite::round::review-1",
        command=["python", "opencode_driver.py"],
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        started_at=None,
        sqlite_path=tmp_path / "state_5.sqlite",
        review_cwd=tmp_path,
    )

    assert capture["review_status"] == "interrupted_capacity"
    assert capture["grade_blocked"] is True
    assert capture["grade_block_reason"] == "selected_model_at_capacity"
    assert capture["cooldown_eligible"] is True


def test_collect_completed_review_capture_maps_unsupported_model_error(
    tmp_path: Path,
) -> None:
    rollout_path = tmp_path / "unsupported-model.jsonl"
    _write_jsonl(
        rollout_path,
        [
            {"type": "session_meta", "payload": {}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "task_complete",
                    "error": {
                        "message": json.dumps(
                            {
                                "detail": "The 'gpt-example' model is not supported when using Codex with a ChatGPT account."
                            }
                        )
                    },
                },
            },
        ],
    )
    sqlite_path = tmp_path / "state_5.sqlite"
    con = sqlite3.connect(sqlite_path)
    con.execute(THREAD_SCHEMA)
    _insert_thread(
        con,
        thread_id="unsupported-model",
        rollout_path=rollout_path,
        cwd=str(tmp_path),
        source=rollout_capture.REVIEW_SUBAGENT_SOURCE,
        created_at=1,
        updated_at=1,
        tokens_used=0,
        title="unsupported model",
    )
    con.commit()
    con.close()
    stdout_path = tmp_path / "review.stdout.txt"
    stderr_path = tmp_path / "review.stderr.txt"
    stdout_path.write_text("", encoding="utf-8")
    stderr_path.write_text("Session ID: unsupported-model\n", encoding="utf-8")

    capture = review_suite_local.collect_completed_review_capture(
        slot="alpha",
        variant_id="gpt-5.4-xhigh",
        variant=_minimal_roster()["variants"][0],
        title="unsupported model",
        command=["codex", "exec"],
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        started_at=None,
        sqlite_path=sqlite_path,
        review_cwd=tmp_path,
    )

    assert capture["review_status"] == "unsupported_model"
    assert capture["grade_block_reason"] == "selected_model_not_supported"


@pytest.mark.parametrize("final_message", ["", "No findings."])
def test_collect_completed_review_capture_handles_an_incomplete_rollout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, final_message: str
) -> None:
    rollout_path = tmp_path / "interrupted.jsonl"
    _write_jsonl(rollout_path, [_assistant_message("No findings in an earlier turn.")])
    with rollout_path.open("a", encoding="utf-8") as handle:
        handle.write('{"type":"turn_context')
    thread = {
        "id": "interrupted-review",
        "rollout_path": str(rollout_path),
        "source": rollout_capture.REVIEW_SUBAGENT_SOURCE,
    }
    monkeypatch.setattr(review_suite_local, "find_thread_by_id", lambda **_: thread)
    stdout_path = tmp_path / "review.stdout.txt"
    stderr_path = tmp_path / "review.stderr.txt"
    final_path = tmp_path / "review.final.txt"
    stdout_path.write_text("", encoding="utf-8")
    stderr_path.write_text("Session ID: interrupted-review\n", encoding="utf-8")
    final_path.write_text(final_message, encoding="utf-8")

    capture = review_suite_local.collect_completed_review_capture(
        slot="alpha",
        variant_id="gpt-5.4-xhigh",
        variant=_minimal_roster()["variants"][0],
        title="interrupted review",
        command=["codex", "exec"],
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        started_at=None,
        sqlite_path=tmp_path / "state_5.sqlite",
        review_cwd=tmp_path,
        final_message_path=final_path,
    )

    assert capture["reviewer_output"] == final_message
    assert capture["grade_blocked"] is (not final_message)
    assert capture["grade_block_reason"] == (
        None if final_message else "review_interrupted"
    )
    if not final_message:
        assert capture["returncode"] == 0
        assert review_suite_local.final_display_body(capture).endswith("Termination diagnostic unavailable.")
    assert rollout_capture.rollout_activity_summary(rollout_path)["last_meaningful_type"] == "message"


def test_rollout_capture_missing_threads_table_returns_none(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "state_5.sqlite"
    sqlite3.connect(sqlite_path).close()

    assert (
        rollout_capture.find_thread_by_id(sqlite_path=sqlite_path, thread_id="thread-1")
        is None
    )
    assert (
        rollout_capture.find_thread_by_title(sqlite_path=sqlite_path, title="review")
        is None
    )
    assert (
        rollout_capture.find_review_child_thread(
            sqlite_path=sqlite_path,
            parent_thread_id="launcher",
        )
        is None
    )


def test_review_child_lookup_skips_malformed_rollout(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "state_5.sqlite"
    malformed = tmp_path / "malformed.jsonl"
    non_object = tmp_path / "non-object.jsonl"
    matched = tmp_path / "matched.jsonl"
    malformed.write_text("{not-json\n", encoding="utf-8")
    non_object.write_text("null\n", encoding="utf-8")
    _write_jsonl(
        matched,
        [
            {
                "type": "session_meta",
                "payload": {"parent_thread_id": "launcher-alpha"},
            }
        ],
    )
    con = sqlite3.connect(sqlite_path)
    con.execute(THREAD_SCHEMA)
    _insert_thread(
        con,
        thread_id="malformed",
        rollout_path=malformed,
        cwd="repo",
        source='{"subagent":"review"}',
        created_at=2,
        updated_at=2,
        tokens_used=0,
        title="review",
    )
    _insert_thread(
        con,
        thread_id="non-object",
        rollout_path=non_object,
        cwd="repo",
        source='{"subagent":"review"}',
        created_at=3,
        updated_at=3,
        tokens_used=0,
        title="review",
    )
    _insert_thread(
        con,
        thread_id="matched",
        rollout_path=matched,
        cwd="repo",
        source='{"subagent":"review"}',
        created_at=1,
        updated_at=1,
        tokens_used=0,
        title="review",
    )
    con.commit()
    con.close()

    child = rollout_capture.find_review_child_thread(
        sqlite_path=sqlite_path, parent_thread_id="launcher-alpha"
    )

    assert child and child["id"] == "matched"
