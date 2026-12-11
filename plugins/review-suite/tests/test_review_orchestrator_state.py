from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from review_suite_core.orchestrator_state import (
    STAGE_CREATED,
    STAGE_REVIEW_GREEN,
    STAGE_RETRY_REQUESTED,
    create_cycle,
    mark_deslop_closed,
    mark_deslop_done,
    mark_deslop_failed,
    mark_review_step_pending,
    mark_review_step_retry,
    record_clean_decision,
    record_github_result,
)


def _cycle(
    tmp_path: Path, *, mode: str = "base", restart_token: str | None = None
) -> dict[str, object]:
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    return create_cycle(
        cwd=repo,
        base="main",
        branch="feature/orchestrator",
        head="head-1",
        merge_base="base-1",
        requested_mode=mode,
        effective_mode=mode,
        selection="auto",
        effective_selection="stable",
        restart_token=restart_token,
    )


def test_create_cycle_is_compact_json_state_keyed_by_normalized_inputs(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    state = create_cycle(
        cwd=repo,
        base="main",
        branch="feature/orchestrator",
        head="head-1",
        merge_base="base-1",
        requested_mode="base",
        effective_mode="base",
        selection="auto",
        effective_selection="stable",
    )
    same_state = create_cycle(
        cwd=repo / ".",
        base="main",
        branch="feature/orchestrator",
        head="head-1",
        merge_base="base-1",
        requested_mode="base",
        effective_mode="base",
        selection="auto",
        effective_selection="stable",
    )
    fast = create_cycle(
        cwd=repo,
        base="main",
        branch="HEAD",
        head="head-1",
        merge_base="base-1",
        requested_mode="fast",
        effective_mode="fast",
        selection="stable",
    )
    skipped = create_cycle(
        cwd=repo,
        base="main",
        branch="feature/no-deslop",
        head="head-1",
        merge_base="base-1",
        requested_mode="base",
        effective_mode="base",
        selection="stable",
        deslop_enabled=False,
    )

    assert json.loads(json.dumps(state)) == state
    assert state["cycle_key"] == same_state["cycle_key"]
    assert state["mode"] == {"requested": "base", "effective": "base"}
    assert state["selection"] == {"requested": "auto", "effective": "stable"}
    assert state["deslop"] == {"tracked": True, "status": "tracked"}
    assert state["validation"]["review_green"] == "unknown"
    assert state["validation"]["full_suite"] == "unknown"
    assert fast["identity"]["branch"] is None
    assert fast["deslop"] == {
        "tracked": False,
        "status": "skipped",
        "source": "profile",
    }
    assert skipped["deslop"] == {
        "tracked": False,
        "status": "skipped",
        "source": "profile",
    }


def test_create_cycle_preserves_exact_optional_review_brief(tmp_path: Path) -> None:
    brief = "# Goal\n\nKeep the provider-neutral contract.\n"

    briefed = create_cycle(
        cwd=tmp_path / "repo",
        base="main",
        branch="feature/brief",
        head="head-1",
        merge_base="base-1",
        requested_mode="fast",
        review_brief=brief,
    )
    briefless = create_cycle(
        cwd=tmp_path / "repo",
        base="main",
        branch="feature/brief",
        head="head-1",
        merge_base="base-1",
        requested_mode="fast",
    )

    assert briefed["review_brief"] == brief
    assert briefless["review_brief"] is None


def test_mark_deslop_closed_requires_completion_and_explicit_drift_dismissal(
    tmp_path: Path,
) -> None:
    tracked = _cycle(tmp_path)
    with pytest.raises(ValueError, match="only close after"):
        mark_deslop_closed(tracked, reason="not completed")

    done = mark_deslop_done(
        tracked,
        command="review-deslop",
        conformance="CONFORMS",
        reviewed_head="head-1",
    )
    closed = mark_deslop_closed(done)
    closed_again = mark_deslop_closed(closed)

    assert closed["deslop"]["status"] == "closed"
    assert closed_again == closed
    assert tracked["deslop"] == {"tracked": True, "status": "tracked"}

    drifted = mark_deslop_done(
        tracked,
        command="review-deslop",
        conformance="MATERIALLY_DRIFTED",
        reviewed_head="head-1",
        decision="findings",
        findings="Reviewer claims the implementation violates scope.",
    )
    with pytest.raises(ValueError, match="materially drifted"):
        mark_deslop_closed(drifted)
    with pytest.raises(ValueError, match="dismissal reason is required"):
        mark_deslop_closed(drifted, reason="  ")

    dismissed = mark_deslop_closed(drifted, reason="  The contract permits this.  ")
    assert dismissed["deslop"] == {
        **drifted["deslop"],
        "tracked": False,
        "status": "closed",
        "dismissal_reason": "The contract permits this.",
    }
    assert {**dismissed, "deslop": drifted["deslop"]} == drifted
    assert mark_deslop_closed(dismissed, reason="another reason") == dismissed


def test_failed_closure_cannot_be_skipped(tmp_path: Path) -> None:
    failed = mark_deslop_failed(
        _cycle(tmp_path), command="review-deslop", returncode=2, reason="deslop failed"
    )

    assert failed["stage"] == STAGE_RETRY_REQUESTED
    assert failed["pending_action"] == {"kind": "run-deslop"}
    with pytest.raises(ValueError, match="only close after"):
        mark_deslop_closed(failed, reason="not completed")


def test_clean_profile_steps_record_progress_until_final_review_green(
    tmp_path: Path,
) -> None:
    state = _cycle(tmp_path)
    state["review_plan"] = {
        "steps": [
            {
                "name": "broad-discovery",
                "count": 1,
                "model": "gpt-5.4",
                "reasoning_effort": "medium",
            },
            {
                "name": "base-signoff",
                "count": 1,
                "model": "gpt-5.5",
                "reasoning_effort": "medium",
            },
        ]
    }
    first_pending = mark_review_step_pending(
        state,
        round_id="round-1",
        lane="review_base",
        step_index=0,
        step_name="broad-discovery",
        reviewed_head="head-1",
    )

    assert first_pending["review_progress"]["current_step"] == {
        "index": 0,
        "name": "broad-discovery",
        "round_id": "round-1",
        "lane": "review_base",
    }
    assert first_pending["rounds"][0]["profile_step"] == {
        "index": 0,
        "name": "broad-discovery",
    }

    queued = record_clean_decision(
        first_pending, round_id="round-1", lane="review_base", reviewed_head="head-1"
    )

    assert queued["stage"] == "created"
    assert queued["pending_action"] == {
        "kind": "run-review-step",
        "step_index": 1,
        "step": "base-signoff",
    }
    assert queued["review_progress"]["current_step"] is None
    assert queued["review_progress"]["next_step_index"] == 1
    assert queued["review_progress"]["completed_steps"] == [
        {
            "index": 0,
            "name": "broad-discovery",
            "round_id": "round-1",
            "lane": "review_base",
            "reviewed_head": "head-1",
        }
    ]

    second_pending = mark_review_step_pending(
        queued,
        round_id="round-2",
        lane="review_base",
        step_index=1,
        step_name="base-signoff",
        reviewed_head="head-1",
    )
    green = record_clean_decision(
        second_pending, round_id="round-2", lane="review_base", reviewed_head="head-1"
    )

    assert green["stage"] == STAGE_REVIEW_GREEN
    assert green["pending_action"] is None
    assert green["review_progress"]["next_step_index"] == 2
    assert [
        item["round_id"] for item in green["review_progress"]["completed_steps"]
    ] == ["round-1", "round-2"]


def test_clean_discovery_skips_remaining_discovery_loops_to_signoff(
    tmp_path: Path,
) -> None:
    state = _cycle(tmp_path)
    state["review_plan"] = {
        "steps": [
            {
                "name": "broad-discovery-1",
                "count": 1,
                "model": "gpt-5.4",
                "reasoning_effort": "medium",
            },
            {
                "name": "broad-discovery-2",
                "count": 1,
                "model": "gpt-5.4",
                "reasoning_effort": "medium",
            },
            {
                "name": "broad-discovery-3",
                "count": 1,
                "model": "gpt-5.4",
                "reasoning_effort": "medium",
            },
            {
                "name": "base-signoff",
                "count": 1,
                "model": "gpt-5.5",
                "reasoning_effort": "medium",
            },
        ]
    }
    pending = mark_review_step_pending(
        state,
        round_id="round-1",
        lane="review_base",
        step_index=0,
        step_name="broad-discovery-1",
        reviewed_head="head-1",
    )

    clean = record_clean_decision(
        pending, round_id="round-1", lane="review_base", reviewed_head="head-1"
    )

    assert clean["stage"] == STAGE_CREATED
    assert clean["pending_action"] == {
        "kind": "run-review-step",
        "step_index": 3,
        "step": "base-signoff",
    }
    assert clean["review_progress"]["next_step_index"] == 3
    assert [item["name"] for item in clean["review_progress"]["completed_steps"]] == [
        "broad-discovery-1"
    ]


def test_clean_deep_discovery_skips_remaining_deep_discovery_to_deep_signoff(
    tmp_path: Path,
) -> None:
    state = _cycle(tmp_path, mode="deep")
    state["review_plan"] = {
        "steps": [
            {
                "name": "broad-discovery-1",
                "count": 1,
                "model": "gpt-5.4",
                "reasoning_effort": "medium",
            },
            {
                "name": "base-signoff",
                "count": 1,
                "model": "gpt-5.5",
                "reasoning_effort": "medium",
            },
            {
                "name": "deep-discovery-1",
                "count": 1,
                "model": "gpt-5.4",
                "reasoning_effort": "xhigh",
            },
            {
                "name": "deep-discovery-2",
                "count": 1,
                "model": "gpt-5.4",
                "reasoning_effort": "xhigh",
            },
            {
                "name": "deep-signoff",
                "count": 1,
                "model": "gpt-5.5",
                "reasoning_effort": "xhigh",
            },
        ]
    }
    pending = mark_review_step_pending(
        state,
        round_id="round-1",
        lane="review_deep",
        step_index=2,
        step_name="deep-discovery-1",
        reviewed_head="head-1",
    )

    clean = record_clean_decision(
        pending, round_id="round-1", lane="review_deep", reviewed_head="head-1"
    )

    assert clean["stage"] == STAGE_CREATED
    assert clean["pending_action"] == {
        "kind": "run-review-step",
        "step_index": 4,
        "step": "deep-signoff",
    }
    assert clean["review_progress"]["next_step_index"] == 4
    assert [item["name"] for item in clean["review_progress"]["completed_steps"]] == [
        "deep-discovery-1"
    ]


def test_clean_arena_round_skips_remaining_arena_rounds_to_next_stage(
    tmp_path: Path,
) -> None:
    state = _cycle(tmp_path)
    state["review_plan"] = {
        "steps": [
            {
                "name": "arena-discovery-1",
                "kind": "arena",
                "lane": "review_base",
                "task_class": "base_review",
            },
            {
                "name": "arena-discovery-2",
                "kind": "arena",
                "lane": "review_base",
                "task_class": "base_review",
            },
            {
                "name": "arena-deep-review",
                "kind": "arena",
                "lane": "review_deep",
                "task_class": "deep_review",
            },
            {
                "name": "broad-discovery",
                "count": 1,
                "model": "gpt-5.4",
                "reasoning_effort": "medium",
            },
            {
                "name": "base-signoff",
                "count": 1,
                "model": "gpt-5.5",
                "reasoning_effort": "medium",
            },
        ]
    }
    pending = mark_review_step_pending(
        state,
        round_id="round-1",
        lane="review_base",
        step_index=0,
        step_name="arena-discovery-1",
        reviewed_head="head-1",
        grading_required=True,
        arena_round=True,
    )

    clean = record_clean_decision(
        pending, round_id="round-1", lane="review_base", reviewed_head="head-1"
    )

    assert clean["pending_action"] == {
        "kind": "run-review-step",
        "step_index": 2,
        "step": "arena-deep-review",
        "step_kind": "arena",
    }
    assert clean["review_progress"]["next_step_index"] == 2


def test_clean_arena_round_skips_terminal_arena_rounds(tmp_path: Path) -> None:
    state = _cycle(tmp_path)
    state["review_plan"] = {
        "steps": [
            {
                "name": f"arena-discovery-{index}",
                "kind": "arena",
                "lane": "review_base",
                "task_class": "base_review",
            }
            for index in (1, 2)
        ]
    }
    pending = mark_review_step_pending(
        state,
        round_id="round-1",
        lane="review_base",
        step_index=0,
        step_name="arena-discovery-1",
        reviewed_head="head-1",
        grading_required=True,
        arena_round=True,
    )

    clean = record_clean_decision(
        pending, round_id="round-1", lane="review_base", reviewed_head="head-1"
    )

    assert clean["stage"] == STAGE_REVIEW_GREEN
    assert clean["review_progress"]["next_step_index"] == 2


def test_blocked_retries_do_not_consume_accepted_findings_budget(
    tmp_path: Path,
) -> None:
    state = _cycle(tmp_path, mode="fast")
    state["review_plan"] = {
        "steps": [
            {
                "name": "base-signoff",
                "count": 2,
                "model": "gpt-5.6-sol",
                "reasoning_effort": "medium",
                "max_review_rounds": 2,
            },
        ]
    }
    first_pending = mark_review_step_pending(
        state,
        round_id="signoff-1",
        lane="review_base",
        step_index=0,
        step_name="base-signoff",
        reviewed_head="head-1",
    )
    first_retry = mark_review_step_retry(
        first_pending, step_index=0, step_name="base-signoff"
    )
    second_pending = mark_review_step_pending(
        first_retry,
        round_id="signoff-2",
        lane="review_base",
        step_index=0,
        step_name="base-signoff",
        reviewed_head="head-1",
    )

    retried = mark_review_step_retry(
        second_pending, step_index=0, step_name="base-signoff"
    )

    assert retried["stage"] == STAGE_CREATED
    assert retried["pending_action"]["kind"] == "run-review-step"
    assert retried["convergence"]["accepted_findings_heads"] == []


def test_github_result_defaults_to_latest_local_reviewed_head(tmp_path: Path) -> None:
    state = _cycle(tmp_path)
    state["review_plan"] = {
        "steps": [
            {
                "name": "base-signoff",
                "count": 1,
                "model": "gpt-5.5",
                "reasoning_effort": "medium",
                "rerun_on_findings": True,
            },
        ]
    }
    pending = mark_review_step_pending(
        state,
        round_id="signoff-1",
        lane="review_base",
        step_index=0,
        step_name="base-signoff",
        reviewed_head="head-2",
    )
    green = record_clean_decision(
        pending, round_id="signoff-1", lane="review_base", reviewed_head="head-2"
    )

    github_findings = record_github_result(green, result="findings")

    assert github_findings["github_review"]["reviewed_head"] == "head-2"
    assert github_findings["stage"] == "github-fix-pending"
