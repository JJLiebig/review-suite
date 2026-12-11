from __future__ import annotations

import json
from copy import deepcopy
from hashlib import blake2s
from pathlib import Path
from typing import Any

from .comments import has_open_p1, new_ledger
from .cycle_status import (
    CONVERGENCE_DECISIONS as CONVERGENCE_DECISIONS,
    DEFAULT_ACCEPTED_FINDINGS_LIMIT as DEFAULT_ACCEPTED_FINDINGS_LIMIT,
    _compact as _compact,
    _effective_findings_heads as _effective_findings_heads,
    CHANGED_SINCE_REVIEW_PATH_LIMIT as CHANGED_SINCE_REVIEW_PATH_LIMIT,
    CONVERGENCE_DEFAULTS as CONVERGENCE_DEFAULTS,
    DECISION_CLEAN as DECISION_CLEAN,
    DECISION_COMMANDS as DECISION_COMMANDS,
    DECISION_FINDINGS as DECISION_FINDINGS,
    DESLOP_STATUS_CLOSED as DESLOP_STATUS_CLOSED,
    DESLOP_STATUS_DONE as DESLOP_STATUS_DONE,
    GITHUB_RESULT_CLEAN as GITHUB_RESULT_CLEAN,
    GITHUB_RESULT_WAIVED as GITHUB_RESULT_WAIVED,
    HEAD_CHANGED_AFTER_GREEN_REVIEW_LADDER as HEAD_CHANGED_AFTER_GREEN_REVIEW_LADDER,
    HEAD_CHANGED_AFTER_GREEN_REVIEW_NOTE as HEAD_CHANGED_AFTER_GREEN_REVIEW_NOTE,
    STAGE_LOCAL_GREEN_HANDOFF as STAGE_LOCAL_GREEN_HANDOFF,
    STAGE_REVIEW_GREEN as STAGE_REVIEW_GREEN,
    VALIDATION_READY_STATUSES as VALIDATION_READY_STATUSES,
    _convergence as _convergence,
    _effective_mode as _effective_mode,
    _optional_text as _optional_text,
    convergence_summary as convergence_summary,
    green_review_head_change_summary as green_review_head_change_summary,
    review_ladder_summary as review_ladder_summary,
    validation_blockers as validation_blockers,
)
from .orchestrator_profiles import SUPPORTED_MODES, SUPPORTED_SELECTIONS
from .paths import normalize_cwd


ORCHESTRATOR_STATE_SCHEMA_VERSION = 2

STAGE_CREATED = "created"
STAGE_RUNNING = "running"
STAGE_DECISION_PENDING = "decision-pending"
STAGE_GITHUB_FIX_PENDING = "github-fix-pending"
STAGE_BLOCKED = "blocked"
STAGE_CRASHED = "crashed"
STAGE_RETRY_REQUESTED = "retry-requested"
STAGE_DISMISSED = "dismissed"
STAGE_ABORTED = "aborted"


GITHUB_RESULT_FINDINGS = "findings"
GITHUB_RESULT_COMMANDS = {
    GITHUB_RESULT_CLEAN,
    GITHUB_RESULT_FINDINGS,
    GITHUB_RESULT_WAIVED,
}

DESLOP_STATUS_TRACKED = "tracked"
DESLOP_STATUS_FAILED = "failed"
DESLOP_STATUS_SKIPPED = "skipped"
CONFORMANCE_VERDICTS = {"CONFORMS", "MATERIALLY_DRIFTED", "NOT_APPLICABLE"}
NO_WORK_STAGES = {
    STAGE_DECISION_PENDING,
    STAGE_GITHUB_FIX_PENDING,
    STAGE_BLOCKED,
    STAGE_CRASHED,
    STAGE_RUNNING,
}
CLI_VALIDATION_STATUSES = ("passed", "failed", "pending", "waived")
VALIDATION_STATUSES = {"unknown", *CLI_VALIDATION_STATUSES}


def _required_text(value: Any, *, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{field} is required")
    return text


def _normalize_mode(mode: str, *, field: str) -> str:
    value = _required_text(mode, field=field)
    if value not in SUPPORTED_MODES:
        raise ValueError(f"{field} must be one of: {', '.join(SUPPORTED_MODES)}")
    return value


def _normalize_selection(selection: str, *, field: str) -> str:
    value = _required_text(selection, field=field)
    if value not in SUPPORTED_SELECTIONS:
        raise ValueError(f"{field} must be one of: {', '.join(SUPPORTED_SELECTIONS)}")
    return value


def _normalize_branch(branch: str | None) -> str | None:
    value = _optional_text(branch)
    if value == "HEAD":
        return None
    return value


def normalize_cycle_identity(
    *,
    cwd: str | Path,
    base: str,
    branch: str | None,
    head: str,
    merge_base: str,
) -> dict[str, str | None]:
    return {
        "cwd": normalize_cwd(str(cwd)),
        "base": _required_text(base, field="base"),
        "branch": _normalize_branch(branch),
        "head": _required_text(head, field="head"),
        "merge_base": _required_text(merge_base, field="merge_base"),
    }


def cycle_key(
    *,
    cwd: str | Path,
    base: str,
    branch: str | None,
    head: str,
    merge_base: str,
    restart_token: str | None = None,
) -> str:
    identity = normalize_cycle_identity(
        cwd=cwd, base=base, branch=branch, head=head, merge_base=merge_base
    )
    token = _optional_text(restart_token)
    material_payload: dict[str, Any] = (
        identity if token is None else {"identity": identity, "restart_token": token}
    )
    material = json.dumps(material_payload, sort_keys=True, separators=(",", ":"))
    return f"orc-{blake2s(material.encode('utf-8'), digest_size=10).hexdigest()}"


def create_cycle(
    *,
    cwd: str | Path,
    base: str,
    branch: str | None,
    head: str,
    merge_base: str,
    requested_mode: str,
    effective_mode: str | None = None,
    selection: str = "auto",
    effective_selection: str | None = None,
    deslop_enabled: bool | None = None,
    deslop_skip_source: str | None = None,
    cycle_token: str | None = None,
    restart_token: str | None = None,
    review_brief: str | None = None,
) -> dict[str, Any]:
    identity = normalize_cycle_identity(
        cwd=cwd, base=base, branch=branch, head=head, merge_base=merge_base
    )
    requested = _normalize_mode(requested_mode, field="requested_mode")
    effective = _normalize_mode(effective_mode or requested, field="effective_mode")
    requested_selection = _normalize_selection(selection, field="selection")
    resolved_selection = _normalize_selection(
        effective_selection or requested_selection, field="effective_selection"
    )
    deslop_tracked = bool(deslop_enabled) if deslop_enabled is not None else True
    # Fast mode currently excludes cleanup/deslop; run correctness review only.
    if effective == "fast":
        deslop_tracked = False
    if deslop_tracked:
        deslop_status = DESLOP_STATUS_TRACKED
        deslop_skip = None
    else:
        deslop_status = DESLOP_STATUS_SKIPPED
        deslop_skip = _optional_text(deslop_skip_source) or "profile"
    fresh_token = _optional_text(cycle_token)
    restart = _optional_text(restart_token)
    if fresh_token is not None and restart is not None:
        raise ValueError("cycle_token cannot be combined with restart_token")
    key_token = restart or fresh_token
    if review_brief is not None and not review_brief.strip():
        raise ValueError("review_brief cannot be blank")
    state = {
        "schema_version": ORCHESTRATOR_STATE_SCHEMA_VERSION,
        "cycle_key": cycle_key(
            cwd=cwd,
            base=base,
            branch=branch,
            head=head,
            merge_base=merge_base,
            restart_token=key_token,
        ),
        "identity": identity,
        "mode": {
            "requested": requested,
            "effective": effective,
        },
        "selection": {
            "requested": requested_selection,
            "effective": resolved_selection,
        },
        "review_brief": review_brief,
        "stage": STAGE_CREATED,
        "pending_action": None,
        "deslop": {
            "tracked": deslop_tracked,
            "status": deslop_status,
        },
        "review_heads": {
            "head": identity["head"],
            "merge_base": identity["merge_base"],
            "last_reviewed_head": None,
            "last_fix_head": None,
        },
        "validation": {
            "review_green": "unknown",
            "focused": "unknown",
            "full_suite": "unknown",
            "ci": "unknown",
        },
        "github_review": {
            "status": "unknown",
        },
        "recovery": {
            "status": "none",
            "retry_count": 0,
        },
        "review_progress": {
            "next_step_index": 0,
            "current_step": None,
            "completed_steps": [],
        },
        "rounds": [],
        "comments": new_ledger(),
        "convergence": deepcopy(CONVERGENCE_DEFAULTS),
    }
    if restart is not None:
        state["restart"] = {"token": restart}
    if fresh_token is not None:
        state["fresh"] = {"token": fresh_token}
    if deslop_skip is not None:
        state["deslop"]["source"] = deslop_skip
    return state


def _copy_state(state: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(state)


def _state_head(state: dict[str, Any]) -> str:
    return _required_text(
        dict(state.get("identity") or {}).get("head"), field="state.identity.head"
    )


def _last_reviewed_head(state: dict[str, Any]) -> str | None:
    review_heads = dict(state.get("review_heads") or {})
    for key in (
        "last_reviewed_head",
        "head",
    ):
        value = _optional_text(review_heads.get(key))
        if value:
            return value
    return None


def _upsert_round(
    state: dict[str, Any],
    *,
    round_id: str,
    lane: str,
    status: str,
    reviewed_head: str | None = None,
    command: str | None = None,
    source_round_id: str | None = None,
) -> dict[str, Any]:
    resolved_round_id = _required_text(round_id, field="round_id")
    resolved_lane = _required_text(lane, field="lane")
    payload = _compact(
        {
            "round_id": resolved_round_id,
            "lane": resolved_lane,
            "kind": "review",
            "status": status,
            "reviewed_head": reviewed_head,
            "command": command,
            "source_round_id": source_round_id,
        }
    )
    rounds = state.setdefault("rounds", [])
    for item in rounds:
        if isinstance(item, dict) and item.get("round_id") == resolved_round_id:
            item.update(payload)
            return item
    rounds.append(payload)
    return payload


def _set_stage(
    state: dict[str, Any], stage: str, pending_action: dict[str, Any] | None = None
) -> None:
    state["stage"] = stage
    state["pending_action"] = _compact(deepcopy(pending_action or {})) or None


def record_convergence_decision(
    state: dict[str, Any], *, decision: str
) -> dict[str, Any]:
    resolved = _required_text(decision, field="decision").upper()
    if resolved not in CONVERGENCE_DECISIONS:
        raise ValueError(
            f"convergence decision must be one of: {', '.join(sorted(CONVERGENCE_DECISIONS))}"
        )
    next_state = _copy_state(state)
    convergence = _convergence(next_state)
    if (
        convergence.get("status") == "DECIDED"
        and convergence.get("decision") == resolved
    ):
        return next_state
    if convergence.get("status") != "DECISION_REQUIRED":
        raise ValueError("no convergence decision is required")
    if resolved == "CONTINUE" and convergence.get("continue_used"):
        raise ValueError("CONTINUE is available once per review cycle")
    convergence["decisions"].append(
        {"decision": resolved, "reason": convergence.get("reason")}
    )
    convergence["decision"] = resolved
    if resolved == "CONTINUE":
        convergence.update(status="ACTIVE", continue_used=True, continue_pending=True)
        next_state["stage"] = "awaiting_reply"
    else:
        convergence["status"] = "DECIDED"
        _set_stage(next_state, "convergence-decided")
    return next_state


def _nonnegative_int(value: Any, *, field: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if number < 0:
        raise ValueError(f"{field} must be >= 0")
    return number


def _review_plan_steps(state: dict[str, Any]) -> list[dict[str, Any]]:
    plan = state.get("review_plan")
    if not isinstance(plan, dict):
        return []
    return [
        dict(item) for item in list(plan.get("steps") or []) if isinstance(item, dict)
    ]


def _review_progress(state: dict[str, Any]) -> dict[str, Any]:
    progress = dict(state.get("review_progress") or {})
    completed = [
        dict(item)
        for item in list(progress.get("completed_steps") or [])
        if isinstance(item, dict)
    ]
    current = progress.get("current_step")
    return {
        "next_step_index": _nonnegative_int(
            progress.get("next_step_index", len(completed)),
            field="review_progress.next_step_index",
        ),
        "current_step": dict(current) if isinstance(current, dict) else None,
        "completed_steps": completed,
        **(
            {"next_step_name": str(progress.get("next_step_name"))}
            if str(progress.get("next_step_name") or "").strip()
            else {}
        ),
    }


def _review_step_name(state: dict[str, Any], step_index: int) -> str | None:
    steps = _review_plan_steps(state)
    if step_index < 0 or step_index >= len(steps):
        return None
    return _optional_text(steps[step_index].get("name"))


def _profile_step_kind(step: dict[str, Any]) -> str:
    return str(step.get("kind") or "review").strip() or "review"


def _next_profile_step_action(state: dict[str, Any]) -> dict[str, Any]:
    progress = _review_progress(state)
    step_index = int(progress["next_step_index"])
    steps = _review_plan_steps(state)
    step = steps[step_index] if 0 <= step_index < len(steps) else {}
    action = {
        "kind": "run-review-step",
        "step_index": step_index,
        "step": progress.get("next_step_name"),
    }
    step_kind = _profile_step_kind(step)
    if step_kind != "review":
        action["step_kind"] = step_kind
    return action


def _rewind_profile_step_action(
    state: dict[str, Any], profile_step: dict[str, Any]
) -> dict[str, Any]:
    index = _nonnegative_int(profile_step.get("index"), field="profile_step.index")
    completed = [
        item
        for item in _review_progress(state)["completed_steps"]
        if int(item.get("index") or 0) < index
    ]
    _set_review_progress(
        state, next_step_index=index, current_step=None, completed_steps=completed
    )
    return _next_profile_step_action(state)


def _set_review_progress(
    state: dict[str, Any],
    *,
    next_step_index: int,
    current_step: dict[str, Any] | None,
    completed_steps: list[dict[str, Any]] | None = None,
) -> None:
    progress = _review_progress(state)
    index = _nonnegative_int(next_step_index, field="review_progress.next_step_index")
    progress["next_step_index"] = index
    progress["current_step"] = deepcopy(current_step) if current_step else None
    if completed_steps is not None:
        progress["completed_steps"] = deepcopy(completed_steps)
    next_step_name = _review_step_name(state, index)
    if next_step_name:
        progress["next_step_name"] = next_step_name
    else:
        progress.pop("next_step_name", None)
    state["review_progress"] = progress


def next_review_profile_step(state: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    progress = _review_progress(state)
    step_index = int(progress["next_step_index"])
    steps = _review_plan_steps(state)
    if step_index >= len(steps):
        raise ValueError("no review profile steps remain")
    return step_index, dict(steps[step_index])


def review_profile_has_next_step(state: dict[str, Any]) -> bool:
    progress = _review_progress(state)
    return int(progress["next_step_index"]) < len(_review_plan_steps(state))


def mark_review_step_pending(
    state: dict[str, Any],
    *,
    round_id: str,
    lane: str,
    step_index: int,
    step_name: str,
    reviewed_head: str | None = None,
    grading_required: bool = False,
    arena_round: bool = False,
) -> dict[str, Any]:
    index = _nonnegative_int(step_index, field="step_index")
    name = _required_text(step_name, field="step_name")
    action = {
        "kind": "decision",
        "round_id": round_id,
        "lane": lane,
        "step_index": index,
        "step": name,
    }
    if grading_required:
        action["grading_required"] = True
    if arena_round:
        action["arena_round"] = True
    next_state = mark_decision_pending(
        state,
        round_id=round_id,
        lane=lane,
        reviewed_head=reviewed_head,
        pending_action=action,
    )
    profile_step = {
        "index": index,
        "name": name,
        "round_id": _required_text(round_id, field="round_id"),
        "lane": _required_text(lane, field="lane"),
    }
    if grading_required:
        profile_step["grading_required"] = True
    if arena_round:
        profile_step["arena_round"] = True
    for item in list(next_state.get("rounds") or []):
        if isinstance(item, dict) and item.get("round_id") == round_id:
            item["profile_step"] = {
                key: profile_step[key]
                for key in (
                    "index",
                    "name",
                    "grading_required",
                    "arena_round",
                )
                if key in profile_step
            }
            if grading_required:
                item["grading_required"] = True
            if arena_round:
                item["arena_round"] = True
            break
    _set_review_progress(next_state, next_step_index=index, current_step=profile_step)
    return next_state


def _profile_step_for_round(
    state: dict[str, Any], round_id: str
) -> dict[str, Any] | None:
    progress = _review_progress(state)
    current = progress.get("current_step")
    if isinstance(current, dict) and current.get("round_id") == round_id:
        return dict(current)
    pending = dict(state.get("pending_action") or {})
    if (
        pending.get("round_id") == round_id
        and "step_index" in pending
        and pending.get("step")
    ):
        payload = {
            "index": pending.get("step_index"),
            "name": pending.get("step"),
            "round_id": round_id,
            "lane": pending.get("lane"),
        }
        if pending.get("arena_round"):
            payload["arena_round"] = True
        if pending.get("grading_required"):
            payload["grading_required"] = True
        return payload
    for item in list(state.get("rounds") or []):
        if not isinstance(item, dict) or item.get("round_id") != round_id:
            continue
        profile_step = item.get("profile_step")
        if isinstance(profile_step, dict):
            payload = {
                "index": profile_step.get("index"),
                "name": profile_step.get("name"),
                "round_id": round_id,
                "lane": item.get("lane"),
            }
            if bool(profile_step.get("arena_round")):
                payload["arena_round"] = True
            if bool(profile_step.get("grading_required")):
                payload["grading_required"] = True
            if bool(item.get("arena_round")):
                payload["arena_round"] = True
            if bool(item.get("grading_required")):
                payload["grading_required"] = True
            return payload
    return None


def _complete_profile_step_from_metadata(
    state: dict[str, Any],
    *,
    profile_step: dict[str, Any],
    round_id: str,
    lane: str,
    reviewed_head: str,
) -> bool:
    index = _nonnegative_int(profile_step.get("index"), field="profile_step.index")
    name = _required_text(profile_step.get("name"), field="profile_step.name")
    progress = _review_progress(state)
    completed = list(progress["completed_steps"])
    step_kind = _profile_step_kind(profile_step)
    completed_item = _compact(
        {
            "index": index,
            "name": name,
            "round_id": _required_text(round_id, field="round_id"),
            "lane": _required_text(lane, field="lane"),
            "kind": step_kind if step_kind != "review" else None,
            "reviewed_head": reviewed_head,
            "arena_round": True if profile_step.get("arena_round") else None,
        }
    )
    for item in completed:
        if item.get("round_id") == round_id:
            item.update(completed_item)
            break
    else:
        completed.append(completed_item)
    _set_review_progress(
        state,
        next_step_index=max(int(progress["next_step_index"]), index + 1),
        current_step=None,
        completed_steps=completed,
    )
    return True


def _profile_step_is_discovery(profile_step: dict[str, Any]) -> bool:
    name = str(profile_step.get("name") or "").strip()
    return "discovery" in name and not bool(profile_step.get("arena_round"))


def _advance_after_clean_discovery_or_arena(
    state: dict[str, Any], profile_step: dict[str, Any]
) -> None:
    arena_round = bool(profile_step.get("arena_round"))
    if not arena_round and not _profile_step_is_discovery(profile_step):
        return
    index = _nonnegative_int(profile_step.get("index"), field="profile_step.index")
    steps = _review_plan_steps(state)
    arena_stage = tuple(
        steps[index].get(key) for key in ("lane", "task_class", "rating_pool_id")
    )
    for next_index in range(index + 1, len(steps)):
        next_step = steps[next_index]
        next_arena_stage = tuple(
            next_step.get(key) for key in ("lane", "task_class", "rating_pool_id")
        )
        if arena_round and (
            _profile_step_kind(next_step) != "arena" or next_arena_stage != arena_stage
        ):
            progress = _review_progress(state)
            if int(progress["next_step_index"]) < next_index:
                _set_review_progress(
                    state, next_step_index=next_index, current_step=None
                )
            return
        name = str(steps[next_index].get("name") or "").strip()
        if not arena_round and "signoff" in name:
            progress = _review_progress(state)
            if int(progress["next_step_index"]) < next_index:
                _set_review_progress(
                    state, next_step_index=next_index, current_step=None
                )
            return
    if arena_round:
        _set_review_progress(state, next_step_index=len(steps), current_step=None)


def _last_completed_profile_round_id(state: dict[str, Any]) -> str | None:
    for item in reversed(_review_progress(state)["completed_steps"]):
        if not isinstance(item, dict):
            continue
        round_id = _optional_text(item.get("round_id"))
        if not round_id:
            continue
        profile_step = _profile_step_for_round(state, round_id)
        if profile_step:
            return round_id
    return None


def mark_latest_profile_step_rerun_needed(
    state: dict[str, Any], *, head: str
) -> dict[str, Any]:
    next_state = _copy_state(state)
    profile_round_id = _last_completed_profile_round_id(next_state)
    profile_step = (
        _profile_step_for_round(next_state, profile_round_id)
        if profile_round_id
        else None
    )
    if not profile_step:
        raise ValueError("cannot rerun review signoff without a completed profile step")
    review_heads = next_state.setdefault("review_heads", {})
    review_heads["last_fix_head"] = _required_text(head, field="head")
    validation = next_state.setdefault("validation", {})
    for key in ("focused", "full_suite", "ci"):
        validation[key] = "unknown"
    validation.pop("note", None)
    action = _rewind_profile_step_action(next_state, profile_step)
    _set_review_green(next_state, "unknown")
    _set_stage(next_state, STAGE_CREATED, action)
    return next_state


def deslop_is_ready(state: dict[str, Any]) -> bool:
    deslop = dict(state.get("deslop") or {})
    if not bool(deslop.get("tracked")):
        return True
    return deslop.get("status") == DESLOP_STATUS_TRACKED and not deslop_should_run(
        state
    )


def deslop_should_run(state: dict[str, Any]) -> bool:
    deslop = dict(state.get("deslop") or {})
    if not bool(deslop.get("tracked")):
        return False
    status = str(deslop.get("status") or "")
    if status == DESLOP_STATUS_FAILED:
        return (
            state.get("stage") == STAGE_RETRY_REQUESTED
            and dict(state.get("pending_action") or {}).get("kind") == "run-deslop"
        )
    steps = _review_plan_steps(state)
    return (
        status == DESLOP_STATUS_TRACKED
        and state.get("stage") == STAGE_CREATED
        and bool(steps)
        and int(_review_progress(state)["next_step_index"]) == len(steps) - 1
        and _profile_step_kind(steps[-1]) == "review"
    )


def mark_deslop_done(
    state: dict[str, Any],
    *,
    command: str,
    conformance: str,
    reviewed_head: str,
    decision: str | None = None,
    findings: str | None = None,
) -> dict[str, Any]:
    next_state = _copy_state(state)
    verdict = _required_text(conformance, field="conformance")
    if verdict not in CONFORMANCE_VERDICTS:
        raise ValueError("invalid deslop conformance verdict")
    prior = dict(next_state.get("deslop") or {})
    next_state["deslop"] = {
        **prior,
        "tracked": True,
        "status": DESLOP_STATUS_DONE,
        "command": _required_text(command, field="command"),
        "returncode": 0,
        "conformance": verdict,
        "reviewed_head": _required_text(reviewed_head, field="reviewed_head"),
    }
    next_state["deslop"].pop("findings", None)
    if decision is not None:
        parsed_decision = _required_text(decision, field="decision")
        if parsed_decision not in {"clean", "findings"}:
            raise ValueError("invalid deslop review decision")
        next_state["deslop"]["decision"] = parsed_decision
        if parsed_decision == "findings" and _optional_text(findings):
            next_state["deslop"]["findings"] = _optional_text(findings)
    recovery = dict(next_state.get("recovery") or {})
    next_state["recovery"] = {
        "status": "none",
        "retry_count": int(recovery.get("retry_count") or 0),
    }
    action = _next_profile_step_action(next_state)
    _set_stage(next_state, STAGE_CREATED, action)
    return next_state


def mark_deslop_closed(
    state: dict[str, Any], *, reason: str | None = None, fixes_applied: bool = False
) -> dict[str, Any]:
    next_state = _copy_state(state)
    deslop = dict(next_state.get("deslop") or {})
    if not bool(deslop.get("tracked")):
        return next_state
    if str(deslop.get("status") or "") != DESLOP_STATUS_DONE:
        raise ValueError("cleanup can only close after the bounded closure pass")
    dismissal_reason = (
        _required_text(reason, field="closure dismissal reason")
        if reason is not None
        else None
    )
    if (
        deslop.get("conformance") == "MATERIALLY_DRIFTED"
        and not dismissal_reason
        and not fixes_applied
    ):
        raise ValueError(
            "materially drifted closure requires fixes or explicit dismissal; "
            "use --deslop-done --reason '<why the findings are dismissed>'"
        )
    next_state["deslop"] = {
        **deslop,
        "tracked": False,
        "status": DESLOP_STATUS_CLOSED,
    }
    if dismissal_reason:
        next_state["deslop"]["dismissal_reason"] = dismissal_reason
    return next_state


def mark_deslop_failed(
    state: dict[str, Any], *, command: str, returncode: int | None, reason: str
) -> dict[str, Any]:
    next_state = _copy_state(state)
    next_state["deslop"] = {
        **dict(next_state.get("deslop") or {}),
        "tracked": True,
        "status": DESLOP_STATUS_FAILED,
        "command": _required_text(command, field="command"),
        "returncode": returncode,
    }
    recovery = dict(next_state.get("recovery") or {})
    next_state["recovery"] = {
        **recovery,
        "status": STAGE_RETRY_REQUESTED,
        "reason": _required_text(reason, field="reason"),
        "retry_count": int(recovery.get("retry_count") or 0) + 1,
    }
    action = {"kind": "run-deslop"}
    _set_stage(next_state, STAGE_RETRY_REQUESTED, action)
    return next_state


def _set_review_green(state: dict[str, Any], value: str) -> None:
    if value not in VALIDATION_STATUSES:
        raise ValueError(
            f"review_green must be one of: {', '.join(sorted(VALIDATION_STATUSES))}"
        )
    state.setdefault("validation", {})["review_green"] = value


def mark_running(
    state: dict[str, Any],
    *,
    round_id: str,
    lane: str,
    reviewed_head: str | None = None,
) -> dict[str, Any]:
    next_state = _copy_state(state)
    head = reviewed_head or _state_head(next_state)
    _upsert_round(
        next_state,
        round_id=round_id,
        lane=lane,
        status=STAGE_RUNNING,
        reviewed_head=head,
    )
    _set_stage(next_state, STAGE_RUNNING)
    return next_state


def mark_review_step_running(
    state: dict[str, Any],
    *,
    round_id: str,
    lane: str,
    step_index: int,
    step_name: str,
    reviewed_head: str | None = None,
    round_state_dir: str | None = None,
    grading_required: bool = False,
    arena_round: bool = False,
) -> dict[str, Any]:
    index = _nonnegative_int(step_index, field="step_index")
    name = _required_text(step_name, field="step_name")
    next_state = mark_running(
        state, round_id=round_id, lane=lane, reviewed_head=reviewed_head
    )
    action = {
        "kind": "collect-review-step",
        "round_id": round_id,
        "lane": lane,
        "step_index": index,
        "step": name,
        "round_state_dir": _optional_text(round_state_dir),
    }
    if grading_required:
        action["grading_required"] = True
    if arena_round:
        action["arena_round"] = True
    _set_stage(next_state, STAGE_RUNNING, action)
    profile_step = {
        "index": index,
        "name": name,
        "round_id": _required_text(round_id, field="round_id"),
        "lane": _required_text(lane, field="lane"),
    }
    if grading_required:
        profile_step["grading_required"] = True
    if arena_round:
        profile_step["arena_round"] = True
    for item in list(next_state.get("rounds") or []):
        if isinstance(item, dict) and item.get("round_id") == round_id:
            item["profile_step"] = {
                key: profile_step[key]
                for key in (
                    "index",
                    "name",
                    "grading_required",
                    "arena_round",
                )
                if key in profile_step
            }
            if action.get("round_state_dir"):
                item["round_state_dir"] = action["round_state_dir"]
            if grading_required:
                item["grading_required"] = True
            if arena_round:
                item["arena_round"] = True
            break
    _set_review_progress(next_state, next_step_index=index, current_step=profile_step)
    return next_state


def mark_decision_pending(
    state: dict[str, Any],
    *,
    round_id: str,
    lane: str,
    reviewed_head: str | None = None,
    pending_action: dict[str, Any] | None = None,
) -> dict[str, Any]:
    next_state = _copy_state(state)
    head = reviewed_head or _state_head(next_state)
    _upsert_round(
        next_state,
        round_id=round_id,
        lane=lane,
        status=STAGE_DECISION_PENDING,
        reviewed_head=head,
    )
    next_state.setdefault("review_heads", {})["last_reviewed_head"] = head
    _set_stage(next_state, STAGE_DECISION_PENDING, pending_action)
    return next_state


def _archive_review_patch(state: dict[str, Any]) -> None:
    state.pop("accepted_review", None)
    state.pop("accepted_review_scope", None)
    state.pop("accepted_review_github_head", None)
    if receipt := state.pop("review_patch", None):
        state.setdefault("review_patch_history", []).append(receipt)


def queue_fresh_round(state: dict[str, Any], record: dict[str, Any]) -> None:
    profile = _profile_step_for_round(state, record["round_id"])
    if not profile:
        raise ValueError("No correctness step to restart")
    _set_stage(state, STAGE_CREATED, _rewind_profile_step_action(state, profile))


def record_clean_decision(
    state: dict[str, Any],
    *,
    round_id: str,
    lane: str,
    reviewed_head: str | None = None,
) -> dict[str, Any]:
    if has_open_p1(state["comments"]):
        raise ValueError("Blocking findings require a disposition before signoff")
    next_state = _copy_state(state)
    _archive_review_patch(next_state)
    resolved_lane = _required_text(lane, field="lane")
    head = reviewed_head or _state_head(next_state)
    _upsert_round(
        next_state,
        round_id=round_id,
        lane=resolved_lane,
        status="decided",
        reviewed_head=head,
        command=DECISION_CLEAN,
    )
    next_state.setdefault("review_heads", {})["last_reviewed_head"] = head
    _convergence(next_state).pop("continue_pending", None)
    completed_profile_step = False
    profile_step = _profile_step_for_round(next_state, round_id)
    if profile_step:
        completed_profile_step = _complete_profile_step_from_metadata(
            next_state,
            profile_step=profile_step,
            round_id=round_id,
            lane=resolved_lane,
            reviewed_head=head,
        )
        _advance_after_clean_discovery_or_arena(next_state, profile_step)
    if completed_profile_step and review_profile_has_next_step(next_state):
        _set_review_green(next_state, "unknown")
        _set_stage(next_state, STAGE_CREATED, _next_profile_step_action(next_state))
        return next_state
    _set_review_green(next_state, "passed")
    _set_stage(next_state, STAGE_REVIEW_GREEN)
    return next_state


def can_advance_or_anchor(state: dict[str, Any]) -> bool:
    return (
        state.get("stage") in {STAGE_REVIEW_GREEN, STAGE_LOCAL_GREEN_HANDOFF}
        and dict(state.get("validation") or {}).get("review_green") == "passed"
    )


def record_github_result(
    state: dict[str, Any],
    *,
    result: str,
    note: str | None = None,
    reviewed_head: str | None = None,
) -> dict[str, Any]:
    resolved_result = _required_text(result, field="github_result")
    if resolved_result not in GITHUB_RESULT_COMMANDS:
        raise ValueError(
            f"github_result must be one of: {', '.join(sorted(GITHUB_RESULT_COMMANDS))}"
        )
    if resolved_result == GITHUB_RESULT_WAIVED and not _optional_text(note):
        raise ValueError("--github-note is required when --github-result waived")
    if not can_advance_or_anchor(state):
        raise ValueError("--github-result requires local green review state")

    next_state = _copy_state(state)
    head = reviewed_head or _last_reviewed_head(next_state) or _state_head(next_state)
    next_state["github_review"] = _compact(
        {
            "status": resolved_result,
            "reviewed_head": head,
            "note": note,
        }
    )
    if resolved_result != GITHUB_RESULT_FINDINGS:
        return next_state

    if not _last_completed_profile_round_id(next_state):
        raise ValueError("--github-result findings requires a completed local signoff step")
    _set_review_green(next_state, "unknown")
    _set_stage(next_state, STAGE_GITHUB_FIX_PENDING)
    return next_state


def mark_blocked(
    state: dict[str, Any],
    *,
    reason: str,
    round_id: str | None = None,
) -> dict[str, Any]:
    next_state = _copy_state(state)
    next_state["recovery"] = {
        **dict(next_state.get("recovery") or {}),
        "status": STAGE_BLOCKED,
        "reason": _required_text(reason, field="reason"),
    }
    if round_id:
        next_state["recovery"]["round_id"] = round_id
    _set_stage(next_state, STAGE_BLOCKED)
    return next_state


def mark_arena_recovery_requested(
    state: dict[str, Any],
    *,
    reason: str,
    round_id: str,
    lane: str,
    step_index: int,
    step_name: str,
    round_state_dir: str | None = None,
) -> dict[str, Any]:
    index = _nonnegative_int(step_index, field="step_index")
    name = _required_text(step_name, field="step_name")
    next_state = _copy_state(state)
    recovery = dict(next_state.get("recovery") or {})
    next_state["recovery"] = {
        **recovery,
        "status": STAGE_RETRY_REQUESTED,
        "reason": _required_text(reason, field="reason"),
        "round_id": _required_text(round_id, field="round_id"),
        "retry_count": int(recovery.get("retry_count") or 0) + 1,
    }
    action = {
        "kind": "arena-blocked",
        "round_id": round_id,
        "lane": lane,
        "step_index": index,
        "step": name,
        "round_state_dir": _optional_text(round_state_dir),
    }
    _set_stage(next_state, STAGE_RETRY_REQUESTED, action)
    return next_state


def mark_recovery_resolved(state: dict[str, Any]) -> dict[str, Any]:
    next_state = _copy_state(state)
    recovery = dict(next_state.get("recovery") or {})
    next_state["recovery"] = {
        "status": "none",
        "retry_count": int(recovery.get("retry_count") or 0),
    }
    return next_state


def mark_review_step_retry(
    state: dict[str, Any],
    *,
    step_index: int,
    step_name: str,
) -> dict[str, Any]:
    index = _nonnegative_int(step_index, field="step_index")
    name = _required_text(step_name, field="step_name")
    next_state = mark_recovery_resolved(state)
    _set_review_progress(next_state, next_step_index=index, current_step=None)
    action = {"kind": "run-review-step", "step_index": index, "step": name}
    _set_stage(next_state, STAGE_CREATED, action)
    return next_state


def mark_crashed(
    state: dict[str, Any],
    *,
    reason: str,
    round_id: str | None = None,
) -> dict[str, Any]:
    next_state = _copy_state(state)
    next_state["recovery"] = {
        **dict(next_state.get("recovery") or {}),
        "status": STAGE_CRASHED,
        "reason": _required_text(reason, field="reason"),
    }
    if round_id:
        next_state["recovery"]["round_id"] = round_id
    _set_stage(next_state, STAGE_CRASHED)
    return next_state


def mark_retry_requested(
    state: dict[str, Any], *, reason: str | None = None
) -> dict[str, Any]:
    next_state = _copy_state(state)
    recovery = dict(next_state.get("recovery") or {})
    recovery["status"] = STAGE_RETRY_REQUESTED
    recovery["retry_count"] = int(recovery.get("retry_count") or 0) + 1
    if reason:
        recovery["reason"] = reason
    next_state["recovery"] = recovery
    _set_stage(next_state, STAGE_RETRY_REQUESTED)
    return next_state


def dismiss_recovery(
    state: dict[str, Any], *, reason: str | None = None
) -> dict[str, Any]:
    next_state = _copy_state(state)
    recovery = dict(next_state.get("recovery") or {})
    recovery["status"] = STAGE_DISMISSED
    if reason:
        recovery["reason"] = reason
    next_state["recovery"] = recovery
    _set_stage(next_state, STAGE_DISMISSED)
    return next_state


def abort_cycle(state: dict[str, Any], *, reason: str) -> dict[str, Any]:
    next_state = _copy_state(state)
    next_state["recovery"] = {
        **dict(next_state.get("recovery") or {}),
        "status": STAGE_ABORTED,
        "reason": _required_text(reason, field="reason"),
    }
    _set_stage(next_state, STAGE_ABORTED)
    return next_state


def _set_validation_status(state: dict[str, Any], key: str, value: str | None) -> None:
    if value is None:
        return
    if value not in VALIDATION_STATUSES:
        raise ValueError(
            f"{key} must be one of: {', '.join(sorted(VALIDATION_STATUSES))}"
        )
    state.setdefault("validation", {})[key] = value


def record_validation_statuses(
    state: dict[str, Any],
    *,
    focused: str | None = None,
    full_suite: str | None = None,
    ci: str | None = None,
    validation_note: str | None = None,
) -> dict[str, Any]:
    note = _optional_text(validation_note)
    if "waived" in (full_suite, ci) and not note:
        raise ValueError(
            "--validation-note is required when --full-suite or --ci is waived"
        )
    if note and "waived" not in (full_suite, ci):
        raise ValueError(
            "--validation-note requires --full-suite waived or --ci waived"
        )
    next_state = _copy_state(state)
    _set_validation_status(next_state, "focused", focused)
    _set_validation_status(next_state, "full_suite", full_suite)
    _set_validation_status(next_state, "ci", ci)
    validation = next_state.setdefault("validation", {})
    if note:
        validation["note"] = note
    elif not any(validation.get(key) == "waived" for key in ("full_suite", "ci")):
        validation.pop("note", None)
    return next_state


def mark_local_green_handoff(
    state: dict[str, Any],
    *,
    focused: str | None = None,
    full_suite: str | None = None,
    ci: str | None = None,
    validation_note: str | None = None,
) -> dict[str, Any]:
    if not can_advance_or_anchor(state):
        raise ValueError(
            "local-green handoff requires review_green without unresolved findings"
        )
    next_state = record_validation_statuses(
        state,
        focused=focused,
        full_suite=full_suite,
        ci=ci,
        validation_note=validation_note,
    )
    _set_stage(next_state, STAGE_LOCAL_GREEN_HANDOFF)
    return next_state


def no_work_stage_is_idle(state: dict[str, Any]) -> bool:
    if state.get("stage") == STAGE_DECISION_PENDING:
        return True
    return state.get("stage") in NO_WORK_STAGES and state.get("pending_action") is None
