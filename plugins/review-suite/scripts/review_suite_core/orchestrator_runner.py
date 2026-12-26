from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from review_deslop import build_prompt as build_deslop_prompt
from review_suite_arena import (
    resume_orchestrator_review_step,
    run_orchestrated_arena_round,
    run_orchestrator_review_step,
)
from review_suite_local import (
    latest_rerolled_round_payload,
    load_round,
    payload_has_blocked_runs,
    round_needs_caller_grade,
)

from .comments import render_ledger_for_prompt, render_review_brief, short_commit_ref
from .git_reads import git_read_scope, refresh_git_reads
from .lens_runtime import DEFAULT_PROGRESS_INTERVAL_SECONDS
from .orchestrator_state import (
    STAGE_CREATED,
    STAGE_RETRY_REQUESTED,
    STAGE_RUNNING,
    mark_arena_recovery_requested,
    mark_recovery_resolved,
    mark_review_step_running,
    mark_review_step_pending,
    mark_review_step_retry,
    next_review_profile_step,
    review_profile_has_next_step,
)
from .paths import cwd_path_from_normalized
from .workflow_state import current_head, merge_base


INITIAL_REVIEW_LANE = "review_base"
ARENA_BLOCKED_REASON = "arena review round blocked before caller grading; reroll or dismiss the arena round before continuing"
ARENA_LANES_BY_TASK_CLASS = {
    "base_review": "review_base",
    "deep_review": "review_deep",
}


@dataclass(frozen=True)
class OrchestratorRunnerResult:
    state: dict[str, Any]
    ran_step: bool
    step: str | None = None


StatePersister = Callable[[dict[str, Any]], dict[str, Any] | None]


def _identity_text(state: dict[str, Any], key: str) -> str:
    value = str(dict(state.get("identity") or {}).get(key) or "").strip()
    if not value:
        raise ValueError(f"state.identity.{key} is required")
    return value


def _allow_unsafe_windows_wsl_fallback(state: dict[str, Any]) -> bool:
    return bool(
        dict(state.get("runtime") or {}).get("allow_unsafe_windows_wsl_fallback")
    )


def _review_should_run(state: dict[str, Any]) -> bool:
    if state.get("stage") != STAGE_CREATED:
        return False
    pending_kind = dict(state.get("pending_action") or {}).get("kind")
    return pending_kind in (
        None,
        "run-review-step",
    ) and review_profile_has_next_step(state)


def _step_kind(step: dict[str, Any]) -> str:
    return str(step.get("kind") or "review").strip() or "review"


def _next_profile_step(state: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    step_index, step = next_review_profile_step(state)
    if not str(step.get("name") or "").strip():
        raise ValueError(f"state.review_plan.steps[{step_index}].name is required")
    kind = _step_kind(step)
    if kind == "arena":
        task_class = str(step.get("task_class") or "").strip()
        if task_class not in ARENA_LANES_BY_TASK_CLASS:
            raise ValueError(
                f"state.review_plan.steps[{step_index}].task_class must be one of: {', '.join(ARENA_LANES_BY_TASK_CLASS)}"
            )
        lane = str(step.get("lane") or ARENA_LANES_BY_TASK_CLASS[task_class]).strip()
        if lane not in set(ARENA_LANES_BY_TASK_CLASS.values()):
            raise ValueError(
                f"state.review_plan.steps[{step_index}].lane must be one of: {', '.join(ARENA_LANES_BY_TASK_CLASS.values())}"
            )
        expected_lane = ARENA_LANES_BY_TASK_CLASS[task_class]
        if lane != expected_lane:
            raise ValueError(
                f"state.review_plan.steps[{step_index}].lane must be {expected_lane} for task_class {task_class}"
            )
        step["kind"] = kind
        step["task_class"] = task_class
        step["lane"] = lane
        return step_index, step
    if kind not in {"review", "deslop"}:
        raise ValueError(
            f"state.review_plan.steps[{step_index}].kind must be review, deslop, or arena"
        )
    for key in ("count", "model", "reasoning_effort"):
        if not str(step.get(key) or "").strip():
            raise ValueError(f"state.review_plan.steps[{step_index}].{key} is required")
    step["kind"] = kind
    step["count"] = int(step["count"])
    if int(step["count"]) <= 0:
        raise ValueError(f"state.review_plan.steps[{step_index}].count must be > 0")
    return step_index, step


def _identity_cwd(state: dict[str, Any]) -> Path:
    return cwd_path_from_normalized(_identity_text(state, "cwd"))


def _review_scope(state: dict[str, Any], cwd: Path) -> dict[str, object]:
    base = _identity_text(state, "base")
    try:
        live_head = current_head(cwd)
    except ValueError:
        live_head = None
    try:
        merge_base_head = merge_base(cwd, base, live_head or "HEAD")
    except ValueError:
        merge_base_head = _identity_text(state, "merge_base")
    return {
        "base": base,
        "merge_base": merge_base_head,
        "reviewed_head": live_head if live_head is not None else _identity_text(state, "head"),
        "target_label": f"base `{short_commit_ref(base)}`",
    }


def _review_instructions(state: dict[str, Any]) -> str | None:
    parts: list[str] = []
    review_brief = render_review_brief(state).strip()
    if review_brief:
        parts.append(
            "Use the frozen review brief below to interpret intended behavior and scope.\n"
            f"<review_brief>\n{review_brief}\n</review_brief>"
        )
    if state["comments"]["items"]:
        parts.append(
            "Consider previous replies and decisions. Reopen a settled finding only with new evidence.\n"
            f"<review_ledger>\n{render_ledger_for_prompt(state['comments'])}\n</review_ledger>"
        )
    return "\n\n".join(parts) or None


def _task_id(state: dict[str, Any]) -> str | None:
    branch = str(dict(state.get("identity") or {}).get("branch") or "").strip()
    return branch or None


def _round_by_id(state: dict[str, Any], round_id: str) -> dict[str, Any]:
    return next((record for record in state.get("rounds", []) if record.get("round_id") == round_id), {})


def _review_step_position(
    state: dict[str, Any], step_index: int
) -> tuple[int | None, int | None]:
    steps = [
        item
        for item in list(dict(state.get("review_plan") or {}).get("steps") or [])
        if isinstance(item, dict)
    ]
    return step_index + 1, len(steps)


def _attach_review_result(
    state: dict[str, Any], review_result: dict[str, object]
) -> dict[str, Any]:
    round_id = str(review_result.get("round_id") or "").strip()
    for item in list(state.get("rounds") or []):
        if not isinstance(item, dict) or str(item.get("round_id") or "") != round_id:
            continue
        if task_class := review_result.get("task_class"):
            item["task_class"] = str(task_class)
        item["review_status"] = str(review_result.get("status") or "")
        item["review_blocked"] = bool(review_result.get("blocked"))
        if review_result.get("retries"):
            item["retries"] = review_result["retries"]
        output_refs = [
            str(ref)
            for ref in list(review_result.get("output_refs") or [])
            if str(ref).strip()
        ]
        if not output_refs:
            output_refs = [
                str(run.get("ref") or "")
                for run in list(review_result.get("runs") or [])
                if isinstance(run, dict) and str(run.get("ref") or "").strip()
            ]
        if output_refs:
            item["output_refs"] = output_refs
        runs = [
            dict(run)
            for run in list(review_result.get("runs") or [])
            if isinstance(run, dict)
        ]
        if runs:
            item["runs"] = runs
        round_state_dir = str(review_result.get("round_state_dir") or "").strip()
        if round_state_dir:
            item["round_state_dir"] = round_state_dir
        if bool(review_result.get("grading_required")):
            item["grading_required"] = True
        if bool(review_result.get("arena_round")):
            item["arena_round"] = True
        if "needs_grade" in review_result:
            item["needs_grade"] = bool(review_result.get("needs_grade"))
        if "graded" in review_result:
            item["graded"] = bool(review_result.get("graded"))
        break
    return state


def _mark_arena_recovery(
    state: dict[str, Any],
    *,
    round_id: str,
    lane: str,
    step_index: int,
    step_name: str,
    round_state_dir: str | None,
) -> dict[str, Any]:
    return mark_arena_recovery_requested(
        state,
        reason=ARENA_BLOCKED_REASON,
        round_id=round_id,
        lane=lane,
        step_index=step_index,
        step_name=step_name,
        round_state_dir=round_state_dir,
    )


def _orchestrator_review_state_dir(state_dir: Path) -> Path:
    return state_dir / "orchestrator" / "review-rounds"


def _arena_recovery_search_dirs(
    state: dict[str, Any], *, state_dir: Path, round_id: str
) -> list[Path]:
    round_record = _round_by_id(state, round_id)
    candidates: list[Path] = []
    pending = dict(state.get("pending_action") or {})
    if str(pending.get("round_id") or "").strip() == round_id:
        pending_round_state_dir = str(pending.get("round_state_dir") or "").strip()
        if pending_round_state_dir:
            candidates.append(Path(pending_round_state_dir))
    round_state_dir = str(round_record.get("round_state_dir") or "").strip()
    if round_state_dir:
        candidates.append(Path(round_state_dir))
    candidates.extend([_orchestrator_review_state_dir(state_dir), state_dir])
    return candidates


def _load_arena_recovery_payload(
    state: dict[str, Any], *, state_dir: Path, round_id: str
) -> dict[str, object]:
    round_record = _round_by_id(state, round_id)
    seen: set[str] = set()
    for candidate in _arena_recovery_search_dirs(
        state, state_dir=state_dir, round_id=round_id
    ):
        key = (
            str(candidate.resolve(strict=False)).lower()
            if sys.platform == "win32"
            else str(candidate.resolve(strict=False))
        )
        if key in seen:
            continue
        seen.add(key)
        try:
            return load_round(candidate, round_id)
        except ValueError:
            continue
    return round_record


def _latest_arena_recovery_payload(
    state: dict[str, Any], *, state_dir: Path, round_id: str
) -> tuple[str, dict[str, object], Path]:
    payload = _load_arena_recovery_payload(
        state, state_dir=state_dir, round_id=round_id
    )
    target_round_id, target_payload, target_state_dir = latest_rerolled_round_payload(
        round_id=round_id,
        payload=dict(payload),
        search_dirs=_arena_recovery_search_dirs(
            state, state_dir=state_dir, round_id=round_id
        ),
    )
    return target_round_id, target_payload, target_state_dir


def _arena_round_ready_for_decision(payload: dict[str, object]) -> bool:
    if str(payload.get("status") or "") != "completed":
        return False
    if payload_has_blocked_runs(dict(payload)):
        return False
    return bool(
        round_needs_caller_grade(dict(payload))
        or str(payload.get("graded_at") or "").strip()
    )


def _output_refs_from_payload(payload: dict[str, object]) -> list[str]:
    refs: list[str] = []
    for run in list(payload.get("runs") or []):
        if not isinstance(run, dict):
            continue
        ref = str(run.get("reviewer_output_ref") or run.get("ref") or "").strip()
        if ref:
            refs.append(ref)
    return refs


def _arena_recovery_review_result(
    payload: dict[str, object],
    *,
    lane: str,
    state_dir: Path,
    grading_required: bool,
    arena_round: bool,
) -> dict[str, object]:
    review_scope = dict(payload.get("review_scope") or {})
    result: dict[str, object] = {
        "round_id": str(payload.get("round_id") or ""),
        "lane": lane,
        "kind": "review",
        "status": payload.get("status"),
        "blocked": payload_has_blocked_runs(dict(payload)),
        "reviewed_head": str(
            payload.get("reviewed_head")
            or review_scope.get("reviewed_head")
            or review_scope.get("commit_end")
            or ""
        ),
        "output_refs": _output_refs_from_payload(payload),
        "runs": [
            dict(run)
            for run in list(payload.get("runs") or [])
            if isinstance(run, dict)
        ],
        "round_state_dir": str(state_dir),
    }
    if grading_required:
        result["grading_required"] = True
    if arena_round:
        result["arena_round"] = True
    if grading_required or arena_round:
        result["needs_grade"] = bool(round_needs_caller_grade(dict(payload)))
        result["graded"] = bool(str(payload.get("graded_at") or "").strip())
    return result


def run_review_step(**kwargs: Any) -> dict[str, object]:
    return run_orchestrator_review_step(**kwargs)


def run_arena_step(**kwargs: Any) -> dict[str, object]:
    return run_orchestrated_arena_round(**kwargs)


def resume_review_step(**kwargs: Any) -> dict[str, object]:
    return resume_orchestrator_review_step(**kwargs)


def _run_profile_review_once(
    state: dict[str, Any],
    *,
    state_dir: Path,
    step_index: int | None = None,
    step: dict[str, Any] | None = None,
    persist_state: StatePersister | None = None,
) -> OrchestratorRunnerResult:
    if step_index is None or step is None:
        step_index, step = _next_profile_step(state)
    if _step_kind(step) not in {"review", "deslop"}:
        raise ValueError("profile step is not a review step")
    lane = str(step["lane"])
    cwd = _identity_cwd(state)
    scope = _review_scope(state, cwd)
    custom_instructions = _review_instructions(state)
    review_prompt = {}
    if _step_kind(step) == "deslop":
        review_prompt["review_prompt"] = build_deslop_prompt()
    step_position, step_total = _review_step_position(state, step_index)
    running_base_state = state

    def on_round_started(round_info: dict[str, object]) -> None:
        nonlocal running_base_state
        running_state = mark_review_step_running(
            state,
            round_id=str(round_info.get("round_id") or ""),
            lane=lane,
            step_index=step_index,
            step_name=str(step["name"]),
            reviewed_head=str(
                round_info.get("reviewed_head") or scope.get("reviewed_head") or ""
            ).strip()
            or None,
            round_state_dir=str(round_info.get("round_state_dir") or "").strip()
            or None,
        )
        running_state["conversation_rounds"] = state.get("conversation_rounds", 0) + 1
        if round_info["round_id"] == (state.get("pending_action") or {}).get("retry_round_id"):
            record = _round_by_id(running_state, round_info["round_id"])
            record.pop("review_blocked", None)
            record.pop("runs", None)
        if persist_state is not None:
            saved = persist_state(running_state)
            if saved is not None:
                running_state = saved
        running_base_state = running_state

    delta = dict(state.get("patch_delta") or {})
    if delta:
        scope["patch_delta"] = delta
    review_result = run_review_step(
        lane=lane,
        task_class=str(step["task_class"]),
        step_name=str(step["name"]),
        step_position=step_position,
        step_total=step_total,
        reviewer_count=int(step["count"]),
        model=str(step["model"]),
        reasoning_effort=str(step["reasoning_effort"]),
        service_tier=str(step.get("service_tier") or "").strip() or None,
        review_cwd=cwd,
        state_dir=state_dir,
        sqlite_path=Path.home() / ".codex" / "state_5.sqlite",
        review_scope=scope,
        task_id=_task_id(state),
        progress_interval_seconds=DEFAULT_PROGRESS_INTERVAL_SECONDS,
        allow_unsafe_windows_wsl_fallback=_allow_unsafe_windows_wsl_fallback(state),
        on_round_started=on_round_started,
        custom_instructions=custom_instructions,
        retry_round_id=(state.get("pending_action") or {}).get("retry_round_id"),
        **review_prompt,
    )
    round_id = str(review_result.get("round_id") or "").strip()
    if not round_id:
        raise ValueError("review step did not return a round_id")
    reviewed_head = (
        str(
            review_result.get("reviewed_head") or scope.get("reviewed_head") or ""
        ).strip()
        or None
    )
    next_state = mark_review_step_pending(
        running_base_state,
        round_id=round_id,
        lane=lane,
        step_index=step_index,
        step_name=str(step["name"]),
        reviewed_head=reviewed_head,
    )
    return OrchestratorRunnerResult(
        _attach_review_result(next_state, review_result),
        ran_step=True,
        step=_step_kind(step),
    )


def _run_profile_arena_once(
    state: dict[str, Any],
    *,
    state_dir: Path,
    step_index: int | None = None,
    step: dict[str, Any] | None = None,
    persist_state: StatePersister | None = None,
) -> OrchestratorRunnerResult:
    if step_index is None or step is None:
        step_index, step = _next_profile_step(state)
    if _step_kind(step) != "arena":
        raise ValueError("profile step is not an arena step")
    lane = str(step["lane"])
    cwd = _identity_cwd(state)
    scope = _review_scope(state, cwd)
    custom_instructions = _review_instructions(state)
    step_position, step_total = _review_step_position(state, step_index)
    running_base_state = state

    def on_round_started(round_info: dict[str, object]) -> None:
        nonlocal running_base_state
        running_state = mark_review_step_running(
            state,
            round_id=str(round_info.get("round_id") or ""),
            lane=lane,
            step_index=step_index,
            step_name=str(step["name"]),
            reviewed_head=str(
                round_info.get("reviewed_head") or scope.get("reviewed_head") or ""
            ).strip()
            or None,
            round_state_dir=str(round_info.get("round_state_dir") or "").strip()
            or None,
            grading_required=True,
            arena_round=True,
        )
        running_state["conversation_rounds"] = state.get("conversation_rounds", 0) + 1
        if persist_state is not None:
            saved = persist_state(running_state)
            if saved is not None:
                running_state = saved
        running_base_state = running_state

    review_result = run_arena_step(
        implementation=state.get("implementation"),
        lane=lane,
        task_class=str(step["task_class"]),
        step_name=str(step["name"]),
        rating_pool_id=str(step.get("rating_pool_id") or "") or None,
        reporting_pool=bool(step.get("reporting_pool")),
        variant_groups=[list(group) for group in step.get("variant_groups") or []]
        or None,
        variant_ids=[str(value) for value in step.get("variant_ids") or []] or None,
        review_cwd=cwd,
        state_dir=state_dir,
        sqlite_path=Path.home() / ".codex" / "state_5.sqlite",
        review_scope=scope,
        task_id=_task_id(state),
        progress_interval_seconds=DEFAULT_PROGRESS_INTERVAL_SECONDS,
        allow_unsafe_windows_wsl_fallback=_allow_unsafe_windows_wsl_fallback(state),
        step_position=step_position,
        step_total=step_total,
        on_round_started=on_round_started,
        custom_instructions=custom_instructions,
    )
    round_id = str(review_result.get("round_id") or "").strip()
    if not round_id:
        raise ValueError("arena step did not return a round_id")
    reviewed_head = (
        str(
            review_result.get("reviewed_head") or scope.get("reviewed_head") or ""
        ).strip()
        or None
    )
    next_state = mark_review_step_pending(
        running_base_state,
        round_id=round_id,
        lane=lane,
        step_index=step_index,
        step_name=str(step["name"]),
        reviewed_head=reviewed_head,
        grading_required=True,
        arena_round=True,
    )
    next_state = _attach_review_result(next_state, review_result)
    if bool(review_result.get("blocked")):
        return OrchestratorRunnerResult(
            _mark_arena_recovery(
                next_state,
                round_id=round_id,
                lane=lane,
                step_index=step_index,
                step_name=str(step["name"]),
                round_state_dir=str(review_result.get("round_state_dir") or "").strip()
                or None,
            ),
            ran_step=True,
            step="arena",
        )
    return OrchestratorRunnerResult(
        next_state,
        ran_step=True,
        step="arena",
    )


def _collect_running_review_once(
    state: dict[str, Any], *, state_dir: Path
) -> OrchestratorRunnerResult:
    pending = dict(state.get("pending_action") or {})
    if str(pending.get("kind") or "") != "collect-review-step":
        return OrchestratorRunnerResult(state, ran_step=False)
    round_id = str(pending.get("round_id") or "").strip()
    lane = (
        str(pending.get("lane") or INITIAL_REVIEW_LANE).strip() or INITIAL_REVIEW_LANE
    )
    step_name = str(pending.get("step") or "").strip()
    if not round_id or not step_name:
        raise ValueError("running review step is missing round_id or step")
    cwd = _identity_cwd(state)
    round_payload = _round_by_id(state, round_id)
    round_state_dir_text = str(
        pending.get("round_state_dir") or round_payload.get("round_state_dir") or ""
    ).strip()
    round_state_dir = Path(round_state_dir_text) if round_state_dir_text else None
    grading_required = bool(pending.get("grading_required")) or bool(
        round_payload.get("grading_required")
    )
    arena_round = bool(pending.get("arena_round")) or bool(
        round_payload.get("arena_round")
    )
    review_result = resume_review_step(
        round_id=round_id,
        lane=lane,
        step_name=step_name,
        review_cwd=cwd,
        state_dir=state_dir,
        round_state_dir=round_state_dir,
        sqlite_path=Path.home() / ".codex" / "state_5.sqlite",
        task_id=_task_id(state),
        progress_interval_seconds=DEFAULT_PROGRESS_INTERVAL_SECONDS,
        grading_required=grading_required,
    )
    step_index = int(
        pending.get("step_index") if pending.get("step_index") is not None else 0
    )
    reviewed_head = (
        str(
            review_result.get("reviewed_head")
            or round_payload.get("reviewed_head")
            or ""
        ).strip()
        or None
    )
    next_state = mark_review_step_pending(
        state,
        round_id=round_id,
        lane=lane,
        step_index=step_index,
        step_name=step_name,
        reviewed_head=reviewed_head,
        grading_required=grading_required,
        arena_round=arena_round,
    )
    next_state = _attach_review_result(next_state, review_result)
    if arena_round and bool(review_result.get("blocked")):
        return OrchestratorRunnerResult(
            _mark_arena_recovery(
                next_state,
                round_id=round_id,
                lane=lane,
                step_index=step_index,
                step_name=step_name,
                round_state_dir=str(
                    review_result.get("round_state_dir")
                    or round_payload.get("round_state_dir")
                    or ""
                ).strip()
                or None,
            ),
            ran_step=True,
            step="review",
        )
    return OrchestratorRunnerResult(
        next_state,
        ran_step=True,
        step="review",
    )


def _recover_blocked_arena_once(
    state: dict[str, Any], *, state_dir: Path
) -> OrchestratorRunnerResult:
    pending = dict(state.get("pending_action") or {})
    if (
        state.get("stage") != STAGE_RETRY_REQUESTED
        or str(pending.get("kind") or "") != "arena-blocked"
    ):
        return OrchestratorRunnerResult(state, ran_step=False)
    round_id = str(pending.get("round_id") or "").strip()
    lane = str(pending.get("lane") or "").strip()
    step_name = str(pending.get("step") or "").strip()
    if not round_id or not lane or not step_name:
        raise ValueError("arena recovery is missing round_id, lane, or step")
    step_index = int(
        pending.get("step_index") if pending.get("step_index") is not None else 0
    )
    target_round_id, payload, target_state_dir = _latest_arena_recovery_payload(
        state, state_dir=state_dir, round_id=round_id
    )
    original_round = _round_by_id(state, round_id)
    original_profile = dict(original_round.get("profile_step") or {})
    arena_round = bool(
        pending.get("arena_round")
        or original_round.get("arena_round")
        or original_profile.get("arena_round")
        or payload.get("arena_round")
    )
    grading_required = arena_round and bool(
        pending.get("grading_required")
        or original_round.get("grading_required")
        or payload.get("grading_required")
    )
    status = str(payload.get("status") or "").strip()
    if not arena_round and (
        payload_has_blocked_runs(dict(payload))
        or status not in {"", "completed", "dismissed"}
    ):
        return OrchestratorRunnerResult(
            mark_review_step_retry(
                state,
                step_index=step_index,
                step_name=step_name,
                round_id=round_id,
            ),
            ran_step=True,
            step="review-recovery",
        )
    if status == "dismissed" or bool(payload.get("dismissed")):
        return OrchestratorRunnerResult(
            mark_review_step_retry(
                state,
                step_index=step_index,
                step_name=step_name,
            ),
            ran_step=True,
            step="arena-recovery",
        )
    reviewed_head = (
        str(
            payload.get("reviewed_head")
            or dict(payload.get("review_scope") or {}).get("reviewed_head")
            or ""
        ).strip()
        or None
    )
    if not _arena_round_ready_for_decision(payload):
        if target_round_id != round_id:
            next_state = mark_review_step_pending(
                mark_recovery_resolved(state),
                round_id=target_round_id,
                lane=lane,
                step_index=step_index,
                step_name=step_name,
                reviewed_head=reviewed_head,
                grading_required=grading_required,
                arena_round=arena_round,
            )
            next_state = _attach_review_result(
                next_state,
                _arena_recovery_review_result(
                    payload,
                    lane=lane,
                    state_dir=target_state_dir,
                    grading_required=grading_required,
                    arena_round=arena_round,
                ),
            )
            return OrchestratorRunnerResult(
                _mark_arena_recovery(
                    next_state,
                    round_id=target_round_id,
                    lane=lane,
                    step_index=step_index,
                    step_name=step_name,
                    round_state_dir=str(target_state_dir),
                ),
                ran_step=True,
                step="arena-recovery",
            )
        return OrchestratorRunnerResult(state, ran_step=False)
    next_state = mark_review_step_pending(
        mark_recovery_resolved(state),
        round_id=target_round_id,
        lane=lane,
        step_index=step_index,
        step_name=step_name,
        reviewed_head=reviewed_head,
        grading_required=grading_required,
        arena_round=arena_round,
    )
    next_state = _attach_review_result(
        next_state,
        _arena_recovery_review_result(
            payload,
            lane=lane,
            state_dir=target_state_dir,
            grading_required=grading_required,
            arena_round=arena_round,
        ),
    )
    return OrchestratorRunnerResult(next_state, ran_step=True, step="arena-recovery")


def _run_profile_step_once(
    state: dict[str, Any],
    *,
    state_dir: Path,
    persist_state: StatePersister | None,
) -> OrchestratorRunnerResult:
    step_index, step = _next_profile_step(state)
    if _step_kind(step) == "arena":
        return _run_profile_arena_once(
            state,
            state_dir=state_dir,
            step_index=step_index,
            step=step,
            persist_state=persist_state,
        )
    return _run_profile_review_once(
        state,
        state_dir=state_dir,
        step_index=step_index,
        step=step,
        persist_state=persist_state,
    )


def run_one_expensive_step(
    state: dict[str, Any],
    *,
    state_dir: Path | None = None,
    persist_state: StatePersister | None = None,
) -> OrchestratorRunnerResult:
    from .state_paths import default_state_dir

    resolved_state_dir = state_dir or default_state_dir()
    # A new round binds its scope to the checkout after cycle selection.
    with git_read_scope():
        if state.get("stage") == STAGE_RUNNING:
            result = _collect_running_review_once(state, state_dir=resolved_state_dir)
        elif (
            state.get("stage") == STAGE_RETRY_REQUESTED
            and dict(state.get("pending_action") or {}).get("kind") == "arena-blocked"
        ):
            result = _recover_blocked_arena_once(state, state_dir=resolved_state_dir)
        elif _review_should_run(state):
            result = _run_profile_step_once(
                state,
                state_dir=resolved_state_dir,
                persist_state=persist_state,
            )
        else:
            return OrchestratorRunnerResult(state, ran_step=False)
    if result.ran_step:
        refresh_git_reads()
    return result
