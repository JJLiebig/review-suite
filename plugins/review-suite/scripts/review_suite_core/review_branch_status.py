from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from review_suite_runtime_bootstrap import launcher_script_path
from review_suite_core import (
    effective_base_ref,
    emit_toon,
    format_command,
    has_worktree_changes,
    inspect_workflow_status,
    resolve_repo_root,
)
from review_suite_core.arena_assessment import assessment_placeholders
from review_suite_core.comments import requires_correctness_review
from review_suite_core.config import default_state_dir
from review_suite_core.cycle_status import (
    LEGACY_RESTART_ARGS,
    LEGACY_RESTART_NOTE,
    _load_output_round_payload,
    _public_status_payload,
    conversation_next_action,
    conversation_status_fields,
    display_status,
    fast_retry_capped,
    json_status_payload,
    legacy_restart_required,
    review_status_details,
    route_convergence,
    uses_legacy_workflow,
)
from review_suite_core.orchestrator_profiles import MODE_STRICTNESS_ORDER
from review_suite_core.orchestrator_state import (
    HEAD_CHANGED_AFTER_GREEN_REVIEW_LADDER,
    convergence_summary,
    green_review_head_change_summary,
    review_ladder_summary,
    validation_blockers,
)
from review_suite_local import (
    grade_rank_placeholders,
    normalize_review_cwd_value,
    round_needs_caller_grade,
)

ORCHESTRATOR_HIDDEN_STAGES = {"aborted", "dismissed"}


def _script_path(name: str) -> str:
    return launcher_script_path(
        Path(__file__).resolve().parents[1] / "review.py", name
    ).as_posix()


def _wsl_unc_cd(cd: str | None) -> bool:
    normalized = str(cd or "").strip().replace("\\", "/").lower()
    return normalized.startswith("//wsl.localhost/") or normalized.startswith("//wsl$/")


def _status_path_for_wsl_check(cd: str | None) -> str | None:
    if str(cd or "").strip():
        return str(cd)
    try:
        return str(Path.cwd())
    except OSError:
        return None


def _reject_status_unc_wsl(path: str | None) -> None:
    if sys.platform != "win32" or not _wsl_unc_cd(path):
        return
    raise ValueError(
        "review.py --status does not launch Codex, so --wsl is not useful here. "
        "Run review.py --status from native WSL with the Linux repo path instead of a Windows UNC path; Windows git over //wsl.localhost can hang."
    )


def _review_mode_for_lane(lane: str) -> str:
    return "deep" if lane == "review_deep" else "base"


def _start_review_command(*, review_cwd: Path, base: str, mode: str) -> str:
    return format_command(
        [
            sys.executable,
            _script_path("review.py"),
            "--mode",
            mode,
            "--cd",
            str(review_cwd),
            "--base",
            base,
        ]
    )


def _with_action_context(
    action: dict[str, object], *, review_cwd: Path, round_id: str | None = None
) -> dict[str, object]:
    action["cwd"] = str(review_cwd)
    if round_id:
        action["round_id"] = round_id
    return action


def _review_command(public_id: str, *, extra: tuple[str, ...] = ()) -> str:
    return format_command(
        [
            sys.executable,
            _script_path("review.py"),
            "--id",
            public_id,
            *extra,
        ]
    )


def _reply_command(public_id: str, payload: str, *options: str) -> str:
    return format_command([
        sys.executable, _script_path("review.py"), "reply", "--id", public_id, payload, *options,
    ])


def _orchestrator_validation_status_command(public_id: str, blockers: list[str]) -> str:
    args: list[str] = []
    for blocker in blockers:
        key, value = blocker.split(":", 1)
        if key == "full_suite":
            args.extend(
                [
                    "--full-suite",
                    "waived" if value == "waived_without_note" else "FULL_SUITE_STATUS",
                ]
            )
        if key == "ci":
            args.extend(
                ["--ci", "waived" if value == "waived_without_note" else "CI_STATUS"]
            )
    if any(blocker.endswith(":waived_without_note") for blocker in blockers):
        args.extend(["--validation-note", "WAIVER_REASON"])
    return _reply_command(public_id, "[]", *args)


def _orchestrator_validation_blocker_action(
    public_id: str, blockers: list[str]
) -> dict[str, object]:
    return {
        "cmd": _orchestrator_validation_status_command(public_id, blockers),
        "blocked_by": blockers,
        "note": 'Replace validation status placeholders with passed, or waived and append --validation-note "reason", before PR-final or merge-ready.',
    }


def _restart_deep_action(
    state: dict[str, object], public_id: str
) -> dict[str, object] | None:
    stage = str(state.get("stage") or "").strip()
    if stage == "deadlock" or stage in ORCHESTRATOR_HIDDEN_STAGES or isinstance(
        state.get("superseded_by"), dict
    ):
        return None
    mode = str(
        dict(state.get("mode") or {}).get("effective")
        or dict(state.get("mode") or {}).get("requested")
        or ""
    ).strip()
    if (
        mode not in MODE_STRICTNESS_ORDER
        or MODE_STRICTNESS_ORDER[mode] >= MODE_STRICTNESS_ORDER["deep"]
    ):
        return None
    return {
        "cmd": _review_command(
            public_id, extra=("--restart-mode", "deep", "--reason", "REASON")
        ),
        "mode": "deep",
        "note": "Use only for explicit escalation; replace REASON.",
    }


def _orchestrator_cycles(state_dir: Path) -> list[dict[str, object]]:
    cycles: list[dict[str, object]] = []
    for path in sorted((state_dir / "orchestrator" / "cycles").glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            try:
                payload["_state_file_mtime"] = path.stat().st_mtime
            except OSError:
                payload["_state_file_mtime"] = 0.0
            cycles.append(payload)
    return cycles


def _review_step_position(
    state: dict[str, object], step_index: int
) -> tuple[int | None, int | None]:
    steps = [
        item
        for item in list(dict(state.get("review_plan") or {}).get("steps") or [])
        if isinstance(item, dict)
    ]
    review_indices = [
        index
        for index, item in enumerate(steps)
        if str(item.get("kind") or "review").strip() == "review"
    ]
    if step_index not in review_indices:
        return None, None
    return review_indices.index(step_index) + 1, len(review_indices)


def _orchestrator_progress_label(state: dict[str, object]) -> str | None:
    candidates: list[dict[str, object]] = []
    pending = dict(state.get("pending_action") or {})
    if pending:
        candidates.append(pending)
    current_step = dict(
        dict(state.get("review_progress") or {}).get("current_step") or {}
    )
    if current_step:
        candidates.append(current_step)
    for item in candidates:
        try:
            step_index = int(
                item.get("step_index")
                if item.get("step_index") is not None
                else item.get("index")
            )
        except TypeError, ValueError:
            continue
        step_name = str(item.get("step") or item.get("name") or "").strip()
        lane = str(item.get("lane") or "review_base").strip()
        if lane not in {"review_base", "review_deep"} or not step_name:
            continue
        position, total = _review_step_position(state, step_index)
        if position and total:
            return f"review {position}/{total} {step_name}"
    return None


def _round_by_id(state: dict[str, object], round_id: str) -> dict[str, object]:
    for item in list(state.get("rounds") or []):
        if isinstance(item, dict) and str(item.get("round_id") or "") == round_id:
            return dict(item)
    return {}


def _pending_grade_payload(
    state: dict[str, object], *, state_dir: Path
) -> dict[str, object] | None:
    pending = dict(state.get("pending_action") or {})
    round_id = str(pending.get("round_id") or "").strip()
    if str(pending.get("kind") or "") != "decision" or not round_id:
        return None
    round_record = _round_by_id(state, round_id)
    if not bool(round_record.get("grading_required")):
        return None
    payload = _load_output_round_payload(state_dir, round_record)
    if not bool(round_record.get("arena_round") or payload.get("arena_round")):
        return None
    if not round_needs_caller_grade(payload):
        return None
    return payload


def _arena_grade_command(
    state: dict[str, object],
    *,
    state_dir: Path,
) -> str | None:
    pending_payload = _pending_grade_payload(state, state_dir=state_dir)
    if pending_payload is None:
        return None
    round_id = str(pending_payload.get("round_id") or "").strip()
    task_id = str(pending_payload.get("task_id_hint") or "").strip()
    if not task_id:
        task_id = str(
            dict(state.get("identity") or {}).get("branch")
            or state.get("public_id")
            or ""
        ).strip()
    grade_state_dir = Path(str(pending_payload.get("_round_state_dir") or state_dir))
    command = [
        sys.executable,
        _script_path("review_suite_arena.py"),
        "grade",
        "--round-id",
        round_id,
        "--task-id",
        task_id,
        "--rating-pool-id",
        str(pending_payload.get("rating_pool_id") or "").strip() or "RATING_POOL_ID",
    ]
    for rank_group in grade_rank_placeholders(pending_payload):
        command.extend(["--rank", rank_group])
    command.extend(["--basis", "BASIS", *assessment_placeholders(pending_payload)])
    command.extend(["--state-dir", str(grade_state_dir)])
    return format_command(command)


def _orchestrator_mode_label(state: dict[str, object]) -> str:
    mode = dict(state.get("mode") or {})
    return str(mode.get("effective") or mode.get("requested") or "").strip()


def convergence_action(state, public_id):
    available = convergence_summary(state).get("recommendations", [])
    if "CONTINUE" in available:
        return {
            "choices": {"CONTINUE": _review_command(public_id, extra=("--convergence-decision", "continue"))},
            "note": "Pause. Which approved requirement fails without this change? Could it be simpler? Ask your caller before another fix.",
        }
    action = {"note": "If a fix is required, split or redesign the change outside review."}
    if not any(
        item["status"] == "open" and requires_correctness_review(item)
        and any(event["kind"] == "decide_accept" for event in item["thread"])
        for item in state["comments"]["items"]
    ):
        action["note"] = "Reply to dispute remaining findings. " + action["note"]
        action["cmd"] = _reply_command(public_id, "JSON_ARRAY")
    if "EXCEPTION" in available:
        action["note"] += " Only your caller can authorize one exception for a single corrective revision."
        action["choices"] = {"EXCEPTION": _review_command(
            public_id, extra=("--convergence-decision", "exception", "--reason", "CHANGE AND WHY"),
        )}
    return action


def _orchestrator_action(
    state: dict[str, object],
    public_id: str,
    *,
    state_dir: Path,
    current_head: str | None = None,
    summary: dict[str, object] | None = None,
) -> dict[str, object] | None:
    stage = str(state.get("stage") or "").strip()
    if summary is None:
        summary = review_ladder_summary(state, current_head=current_head)
    if legacy_restart_required(state):
        return {
            "cmd": _review_command(public_id, extra=LEGACY_RESTART_ARGS),
            "note": LEGACY_RESTART_NOTE,
        }
    if stage == "convergence_pause":
        return convergence_action(state, public_id)
    if convergence_summary(state).get("status") != "ACTIVE":
        return None
    superseded_by = state.get("superseded_by")
    if stage == "aborted" and isinstance(superseded_by, dict):
        replacement = str(superseded_by.get("review") or "").strip()
        if replacement:
            return {
                "cmd": _review_command(replacement),
                "note": f"Review {public_id} was superseded by {replacement}.",
            }
    if stage == "fast_cap" or fast_retry_capped(state):
        action = {"cmd": _review_command(public_id, extra=("--restart-mode", "base", "--reason", "REASON"))}
    elif stage == "decision-pending":
        grade = _arena_grade_command(state, state_dir=state_dir)
        if grade:
            action = {
                "cmd": grade,
                "note": "Grade the arena round, then rerun this review id to continue.",
                "next": _review_command(public_id),
            }
        else:
            action = {"cmd": _review_command(public_id)}
    elif stage == "confirming":
        action = {"note": "Wait for the reviewer confirmations. Continue this id if interrupted."}
    elif stage == "awaiting_reply":
        action = {"cmd": _reply_command(public_id, "JSON_ARRAY")}
    elif stage == "deadlock":
        item = next(item for item in state["comments"]["items"] if item["status"] == "deadlock")
        action = {"cmd": _review_command(public_id, extra=("--decide", str(item["id"]), "accept|reject", "--reason", "REASON"))}
    elif stage in {"review-green", "local-green-handoff"}:
        if summary["done"]:
            return None
        if summary["review_ladder"] == "invalidated":
            return None
        if summary["review_ladder"] == HEAD_CHANGED_AFTER_GREEN_REVIEW_LADDER:
            return {"cmd": _review_command(public_id), "note": "Review only the changed PR patch on this id."}
        if (summary.get("base_interaction") or {}).get("check"):
            action = {"cmd": _review_command(public_id)}
        elif blockers := validation_blockers(state, current_head=current_head):
            action = _orchestrator_validation_blocker_action(public_id, blockers)
        else:
            return None
    else:
        action = {"cmd": _review_command(public_id)}
    restart = _restart_deep_action(state, public_id)
    if restart:
        action["restart"] = restart
    return action


def _orchestrator_status_override(
    *,
    state_dir: Path,
    review_cwd: Path,
    base: str,
    current_payload: dict[str, object],
) -> dict[str, object] | None:
    normalized_cwd = str(normalize_review_cwd_value(review_cwd) or "")
    branch = str(current_payload.get("branch") or "").strip()
    current_head = str(current_payload.get("head") or "").strip()
    candidates = []
    for state in _orchestrator_cycles(state_dir):
        identity = dict(state.get("identity") or {})
        if str(identity.get("cwd") or "") != normalized_cwd:
            continue
        if str(identity.get("base") or "") != str(base or "").strip():
            continue
        cycle_branch = str(identity.get("branch") or "").strip()
        if branch and cycle_branch and cycle_branch != branch:
            continue
        if str(state.get("stage") or "") in ORCHESTRATOR_HIDDEN_STAGES:
            continue
        if not str(state.get("public_id") or "").strip():
            continue
        summary = review_ladder_summary(state, current_head=current_head)
        if uses_legacy_workflow(state):
            recorded = review_ladder_summary(state, recorded=True)
            if recorded["done"] and (not summary["done"] or recorded["accepted_head"] != current_head):
                continue
        if (
            summary["review_ladder"] == "invalidated"
            and not legacy_restart_required(state)
            and not green_review_head_change_summary(state, summary=summary, include_paths=False)
        ):
            continue
        candidates.append((state, summary))
    if not candidates:
        return None

    def priority(candidate):
        state, summary = candidate
        return (
            summary["review_ladder"] != "invalidated",
            float(state.get("_state_file_mtime") or 0.0),
            str(state.get("updated_at") or state.get("created_at") or state["public_id"]),
        )

    state, summary = max(candidates, key=priority)
    public_id = str(state.get("public_id") or "").strip()
    payload: dict[str, object] = {
        "review": public_id,
        "base": current_payload.get("base"),
        "branch": current_payload.get("branch"),
        "head": current_payload.get("head"),
        "mode": _orchestrator_mode_label(state),
    }
    payload.update(review_status_details(state, state_dir=state_dir))
    payload.update(conversation_status_fields(state))
    convergence = convergence_summary(state)
    if convergence.get("status") != "ACTIVE" or convergence.get(
        "accepted_findings_heads"
    ):
        payload["convergence"] = convergence
    legacy_restart = legacy_restart_required(state)
    if not legacy_restart:
        summary = green_review_head_change_summary(state, summary=summary) or summary
    action = _orchestrator_action(
        state, public_id, state_dir=state_dir, current_head=current_head, summary=summary,
    )
    payload.update(summary)
    if legacy_restart and has_worktree_changes(review_cwd):
        payload["next_action"] = "commit_or_stash"
        action = {"note": "Commit intended changes or stash unrelated changes before continuing this review."}
    elif legacy_restart:
        payload["next_action"] = "restart_brief"
    elif convergence.get("status") != "ACTIVE":
        route_convergence(payload, convergence, state=state)
    elif summary.get("review_ladder") == "invalidated":
        payload["status"] = "stale"
        payload["next_action"] = "rerun_review"
    elif summary.get("review_ladder") == HEAD_CHANGED_AFTER_GREEN_REVIEW_LADDER:
        payload["status"] = HEAD_CHANGED_AFTER_GREEN_REVIEW_LADDER
        if has_worktree_changes(review_cwd):
            payload["next_action"] = "commit_or_stash"
            action = {"note": "Commit intended changes or stash unrelated changes before continuing this review."}
        else:
            payload["next_action"] = "continue"
    elif bool(summary.get("done")):
        payload["status"] = "done"
        payload["next_action"] = "none"
    elif next_action := conversation_next_action(state):
        payload["next_action"] = next_action
    elif action is not None:
        command = str(action.get("cmd") or "")
        if "--full-suite" in command or "--ci" in command:
            payload["next_action"] = "validation"
        else:
            payload["next_action"] = "continue"
    else:
        payload["next_action"] = "none"
    if action is not None and (summary.get("review_ladder") != "invalidated" or legacy_restart):
        payload["Action"] = action
    progress = _orchestrator_progress_label(state)
    if progress:
        payload["progress"] = progress
    return payload


def _status_action(
    payload: dict[str, object], *, review_cwd: Path, base: str, state_dir: Path
) -> dict[str, object] | None:
    recommendation = str(payload.get("recommendation") or "")
    if recommendation == "commit-or-stash":
        return _with_action_context({"note": "Commit intended changes or stash unrelated changes before reviewing."}, review_cwd=review_cwd)
    recommended_lane = str(payload.get("recommended_lane") or "").strip()
    if recommendation in {"coherence-review", "full-review"} and recommended_lane in {
        "review_base",
        "review_deep",
    }:
        return _with_action_context(
            {
                "lane": recommended_lane,
                "cmd": _start_review_command(
                    review_cwd=review_cwd,
                    base=base,
                    mode=_review_mode_for_lane(recommended_lane),
                ),
            },
            review_cwd=review_cwd,
        )
    if recommendation == "coherence-review":
        return _with_action_context(
            {
                "lane": "coherence-review",
                "cmd": _start_review_command(
                    review_cwd=review_cwd, base=base, mode="base"
                ),
            },
            review_cwd=review_cwd,
        )
    if recommendation == "full-review":
        return _with_action_context(
            {
                "lane": "full-review",
                "cmd": _start_review_command(
                    review_cwd=review_cwd, base=base, mode="base"
                ),
            },
            review_cwd=review_cwd,
        )
    return None


def cmd_status(args: argparse.Namespace) -> int:
    _reject_status_unc_wsl(_status_path_for_wsl_check(getattr(args, "cd", None)))
    review_cwd = resolve_repo_root(args.cd)
    state_dir = Path(default_state_dir()).resolve(strict=False)
    base = str(effective_base_ref(review_cwd, args.base)["base"])
    payload = inspect_workflow_status(
        state_dir=state_dir,
        review_cwd=review_cwd,
        base=base,
    )
    orchestrator_override = _orchestrator_status_override(
        state_dir=state_dir,
        review_cwd=review_cwd,
        base=base,
        current_payload=payload,
    )
    if orchestrator_override is not None:
        payload = orchestrator_override
    action = _status_action(
        payload, review_cwd=review_cwd, base=base, state_dir=state_dir
    )
    if action is not None:
        payload["Action"] = action
    if bool(args.json):
        print(json.dumps(display_status(json_status_payload(payload)), sort_keys=True))
    else:
        emit_toon(display_status(payload if bool(args.verbose) else _public_status_payload(payload)))
    return 0
