"""Advance a completed receipt-backed round and its reviewer conversations."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import json
import sys
from time import sleep
from uuid import uuid4
from warnings import warn

from review_costs import apply_review_cost_delta_best_effort
from review_suite_local import (
    _process_is_running,
    _read_reviewer_turn,
    compute_cost_usd,
    launch_captured_child_process,
    write_round,
)

from . import comments, reviewer_runtime
from .codex_runtime import effective_execution_cwd
from .cycle_status import cap_reached, convergence_summary
from .patch_identity import delta_prompt
from .paths import utc_now_iso
from .review_backend import split_review_backend_model
from .round_store import load_round
from .workflow_state import has_committed_diff, is_ancestor, merge_base, resolve_ref


STAGES = {
    "awaiting_reply",
    "ready",
    "confirming",
    "fast_cap",
    "deadlock",
    "convergence_pause",
}


def read_round(record):
    return load_round(Path(record["round_state_dir"]), record["round_id"])


def current_round(state):
    round_id = state["pending_action"]["round_id"]
    return next(record for record in state["rounds"] if record["round_id"] == round_id)


def add_receipts(state, record, payload):
    # The caller must finish collection and any required Arena grade first.
    if payload.get("status") != "completed" or any(
        run.get("review_status") != "completed" for run in payload["runs"]
    ):
        raise ValueError(
            "Finish or recover all reviewer slots before consuming findings"
        )
    head = payload["review_scope"]["reviewed_head"]
    for run in payload["runs"]:
        comments.add_round_comments(
            state["comments"],
            run["submissions"]["file"],
            round_id=record["round_id"],
            step=record.get("profile_step", {}).get("name", record["lane"]),
            reviewer_slot=run["slot"],
            reviewer_session_id=run["session_id"],
            reviewed_head=head,
        )


def session_args(root, run):
    return {
        "slot_dir": Path(run["reviewer_slot_dir"]),
        "review_root": root,
        "model": run["model"],
        "session_id": run["session_id"],
    }


def close_sessions(state, root, record, *, all_slots=False):
    active = comments.active_sessions(state["comments"], round_id=record["round_id"])
    try:
        runs = read_round(record)["runs"]
    except ValueError as exc:
        warn(f"Could not load reviewer slots for closure: {exc}", stacklevel=2)
        return
    for run in runs:
        if not run.get("session_id") or not run.get("reviewer_slot_dir"):
            continue
        if not all_slots and (run["slot"], run["session_id"]) in active:
            continue
        args = session_args(root, run)
        if args["slot_dir"].is_dir():
            try:
                reviewer_runtime.close_reviewer_session(**args)
            except OSError as exc:
                warn(
                    f"Could not close reviewer slot {run['slot']}: {exc}", stacklevel=2
                )


def round_items(state, record):
    return [
        item
        for item in state["comments"]["items"]
        if item["round_id"] == record["round_id"]
    ]


def reply(state, replies, *, root, head, equivalent_head=None, new_base=None):
    record = current_round(state)
    # Validate tuple shape and coverage before inspecting any supplied SHAs.
    ledger = deepcopy(state["comments"])
    answered = comments.apply_worker_replies(ledger, replies, round_id=record["round_id"])
    fixed = [item for item in answered if item["thread"][-1]["kind"] == "fixed"]
    if head not in (state["identity"]["head"], equivalent_head) and not fixed:
        raise ValueError("A changed head requires a committed fix reply")
    for item in fixed:
        event = item["thread"][-1]
        invalid_fix = f"Finding #{item['id']} requires a committed fix on the review branch"
        try:
            sha = resolve_ref(root, event["sha"] + "^{commit}")
        except ValueError:
            raise ValueError(invalid_fix) from None
        start = (
            equivalent_head
            or record.get("conversation_heads", {}).get(item["reviewer_slot"])
            or item["reviewed_head"]
        )
        if not (
            sha.startswith(event["sha"].lower())
            # After a rebase the fix descends from the new base instead of the reviewed head.
            and (is_ancestor(root, start, sha) or (new_base and not is_ancestor(root, sha, new_base)))
            and is_ancestor(root, sha, head)
            and has_committed_diff(root, start, sha)
            and has_committed_diff(root, start, head)
        ):
            raise ValueError(invalid_fix)
        event["sha"] = sha
    blocking = [item for item in fixed if comments.requires_correctness_review(item)]
    if blocking:
        heads = state["convergence"]["accepted_findings_heads"]
        if all(previous["head"] != head for previous in heads):
            if budget_exhausted(state, blocking):
                raise ValueError("No blocking fix available. Follow the convergence pause before fixing.")
            heads.append({"head": head})
    state["comments"] = ledger
    needs_fresh = comments.has_accepted_p1_fix(ledger, round_id=record["round_id"])
    if cap_reached(state):
        dispose_capped_replies(record, answered, head, equivalent_head, needs_fresh=needs_fresh)
    update_stage(state, record)


def dispose_capped_replies(record, answered, head, equivalent_head, *, needs_fresh):
    previously_reviewed = (
        equivalent_head
        or record.get("conversation_head")
        or record.get("equivalent_reviewed_head")
        or record["reviewed_head"]
    )
    replied = [item for item in answered if item["status"] == "replied"]
    if head != previously_reviewed and not any(item["thread"][-1].get("sha") == head for item in replied):
        return
    for item in replied:
        kind = item["thread"][-1]["kind"]
        if item["severity"] in comments.BLOCKING or (needs_fresh and kind == "rejected"):
            continue
        if kind == "fixed":
            record["conversation_head"] = head
        item["status"] = "superseded"
        item["thread"].append({"actor": "review-suite", "kind": "round_cap"})


def budget_exhausted(state, blocking):
    summary = convergence_summary(state)
    limit = summary["accepted_findings_limit"] + summary["continue_used"]
    # A disputed or superseded finding cannot transfer its exception to a
    # later defect. Finding IDs are monotonic across linked successors.
    targets = state["convergence"].get("exception_findings", [])
    if blocking and all(item["id"] in targets for item in blocking):
        limit += 1
    return summary["accepted_findings_heads"] >= limit


def update_stage(state, record):
    items = round_items(state, record)
    convergence = state["convergence"]
    if state["stage"] == "convergence_pause":
        convergence.update(status="ACTIVE", reason=None)
    if any(item["status"] == "deadlock" for item in items):
        state["stage"] = "deadlock"
        return
    if any(item["status"] in comments.PENDING for item in items):
        state["stage"] = "awaiting_reply"
    elif cap_reached(state) and any(item["status"] == "replied" for item in items):
        state["stage"] = "fast_cap"
    else:
        state["stage"] = "ready"

    # Challenge the third fix once. After that, verify every authorized
    # revision and pause only if a new blocking fix may be necessary.
    pending = [
        item for item in items if item["status"] in comments.PENDING and comments.requires_correctness_review(item)
    ]
    challenge = (
        not convergence["continue_used"] and state["stage"] in {"ready", "fast_cap"}
        and comments.has_accepted_p1_fix(state["comments"], round_id=record["round_id"])
    )
    if (challenge or pending) and budget_exhausted(state, pending):
        convergence.update(status="DECISION_REQUIRED", reason="budget_exhausted", decision=None)
        state["stage"] = "convergence_pause"


def allocate_confirmations(record, items):
    pending = {}
    for item in items:
        key = (item["reviewer_slot"], item["reviewer_session_id"])
        pending.setdefault(key, []).append(item["id"])
    attempts = []
    for run in read_round(record)["runs"]:
        key = (run["slot"], run["session_id"])
        if ids := pending.pop(key, None):
            attempts.append({
                "slot": key[0], "session_id": key[1], "confirmation_id": uuid4().hex,
                "finding_ids": ids,
            })
    if pending:
        raise ValueError("Reviewer session is missing; restart this review")
    record["pending_confirmations"] = attempts


def confirmation_accounting(run, result, attempt, previous_turns):
    usage = result.get("usage") or {}
    cost = result.get("cost_usd")
    backend, _ = split_review_backend_model(run["model"])
    if backend == "opencode":
        return usage, cost if cost is not None else compute_cost_usd(run, usage)

    # Codex and Claude report session totals when resuming. Failed attempts can
    # still be paid, and recovery can encounter the current receipt already saved.
    prior = [
        turn for turn in previous_turns
        if turn["slot"] == attempt["slot"]
        and turn["session_id"] == attempt["session_id"]
        and turn["confirmation_id"] != attempt["confirmation_id"]
    ]
    if run["session_id"] == attempt["session_id"]:
        prior.append(run)
    usage = {
        key: max(0, total - sum((turn.get("usage") or {}).get(key, 0) for turn in prior))
        for key, total in usage.items()
    }
    if backend == "claude" and cost is not None:
        cost = max(0.0, cost - sum(turn.get("cost_usd") or 0.0 for turn in prior))
    else:
        cost = compute_cost_usd(run, usage)
    return usage, cost


def resume_sessions(state, root, record, *, state_dir, head, head_is_current, equivalent_head=None):
    ledger = state["comments"]
    round_id = record["round_id"]
    payload = read_round(record)
    runs = {(run["slot"], run["session_id"]): run for run in payload["runs"]}

    def resume(attempt):
        run = runs[attempt["slot"], attempt["session_id"]]
        turn_id = attempt["confirmation_id"]
        turn = Path(run["reviewer_slot_dir"]) / turn_id
        claim = turn.with_suffix(".pid")
        result_path = turn / "result.json"
        attribution = {
            "round_id": round_id,
            "reviewed_head": head,
            "reviewer_slot": run["slot"],
            "reviewer_session_id": run["session_id"],
        }
        own_items = comments.comments_for_session(
            ledger, round_id=round_id, reviewer_slot=run["slot"], reviewer_session_id=run["session_id"],
        )
        ids = attempt.get("finding_ids")
        if ids is None:
            # Attempts claimed by older versions included every replied item in the session.
            ids = [item["id"] for item in own_items if item["status"] == "replied"]
        selected = {"items": [item for item in own_items if item["id"] in ids]}
        start = (
            equivalent_head
            or record.get("conversation_heads", {}).get(run["slot"])
            or record["reviewed_head"]
        )
        scope = {"base": start, "commit_end": head} if start != head else {}
        prompt = (
            "Verify each fix against its finding. For rejections, withdraw unless you can cite "
            "evidence that answers the worker's reason and shows the issue remains. "
            "File new findings only for regressions introduced by those fixes. "
            f"Resolve exactly these finding IDs: {ids}. Submit one verdict per ID; no other IDs.\n\n"
            f"<review_brief>\n{comments.render_review_brief(state)}\n</review_brief>\n"
            f"<review_ledger>\n{comments.render_ledger_for_prompt(selected)}\n</review_ledger>"
        )
        if start != head and record.get("merged_base") and not equivalent_head:
            base = state["identity"]["merge_base"]
            old_base = merge_base(root, base, start)
            if old_base != base:
                scope.update(base=base, patch_delta={"reviewed_base": old_base, "reviewed_head": start})
                prompt = delta_prompt(old_base, start, base, head, receipt_backed=True) + "\n" + prompt
        allow_fallback = bool((state.get("runtime") or {}).get("allow_unsafe_windows_wsl_fallback"))
        try:
            if not claim.exists():
                child = launch_captured_child_process(
                    command=[sys.executable, "-B", str(Path(__file__).parents[1] / "review_reviewer_turn.py")],
                    cwd=effective_execution_cwd(root, allow_fallback),
                    stdout_prefix=f"review-suite-{run['slot']}-confirmation-",
                    stdin_text=json.dumps({
                        **session_args(root, run),
                        **scope,
                        "turn_id": turn_id,
                        "reasoning_effort": run["reasoning_effort"],
                        "service_tier": run.get("service_tier"),
                        "prompt": prompt,
                        "confirmation": {"ledger": selected, **attribution},
                        "allow_unsafe_windows_wsl_fallback": allow_fallback,
                    }, default=str),
                )
                child.process.wait()
                child.stdout_path.unlink(missing_ok=True)
                child.stderr_path.unlink(missing_ok=True)
        except OSError as exc:
            warn(f"Reviewer slot {run['slot']} could not start confirmation: {exc}", stacklevel=2)
        if claim.is_file() and not result_path.is_file():
            pid = int(claim.read_text())
            while not result_path.is_file() and _process_is_running(pid):
                sleep(1)
        result = _read_reviewer_turn({
            "stdout_path": str(result_path), "reviewer_turn_dir": str(turn),
        }, run["model"])
        submissions = result.get("submissions", {})
        if result.get("error") or result.get("session_id") != run["session_id"] or "resolve" not in submissions:
            warn(f"Reviewer slot {run['slot']} could not confirm its findings: {result.get('error') or 'missing receipt or session'}", stacklevel=2)
            submissions = None
        reported_session = result.get("session_id")
        if (
            result.get("error")
            and reported_session == run["session_id"]
            and (result.get("usage") or result.get("cost_usd") is not None)
        ):
            # The failed child result can substitute the requested session ID.
            native = reviewer_runtime.read_reviewer_turn_artifacts(turn, run["model"])
            reported_session = native.get("session_id") or reported_session
        accounted_attempt = {**attempt, "session_id": reported_session or run["session_id"]}
        usage, cost_usd = confirmation_accounting(
            run, result, accounted_attempt, payload.get("confirmation_turns", ()),
        )
        receipt = {
            **accounted_attempt,
            "review_status": "completed" if submissions is not None else "failed",
            "confirmation_round": state["conversation_rounds"],
            "model": run["model"],
            "reasoning_effort": run["reasoning_effort"],
            "service_tier": run.get("service_tier"),
            "reviewed_head": head,
            "finished_at": utc_now_iso(),
            "elapsed_seconds": result.get("elapsed_seconds") or 0.0,
            "usage": usage,
            "cost_usd": cost_usd,
        }
        return attribution, ids, submissions, receipt

    with ThreadPoolExecutor() as pool:
        outcomes = list(pool.map(resume, record["pending_confirmations"]))
    head_matches = head_is_current()
    recorded_turns = {turn["confirmation_id"]: turn for turn in payload.get("confirmation_turns", [])}
    for attribution, ids, submissions, turn in outcomes:
        # The round is written before the cycle. Never revive an attempt whose
        # receipt was already rejected (including a checkout change).
        recorded = recorded_turns.get(turn["confirmation_id"])
        if not head_matches or (recorded and recorded["review_status"] == "failed"):
            submissions = None
            turn["review_status"] = "failed"
        if submissions is not None:
            updated = deepcopy(state["comments"])
            try:
                selected = {"items": [item for item in updated["items"] if item["id"] in ids]}
                comments.apply_confirm_verdicts(selected, submissions["resolve"], **attribution)
                comments.add_round_comments(
                    updated,
                    submissions.get("file", []),
                    step=record.get("profile_step", {}).get("name", record["lane"]),
                    **attribution,
                )
            except ValueError as exc:
                warn(f"Reviewer slot {turn['slot']} submitted invalid verdicts: {exc}", stacklevel=2)
                turn["review_status"] = "failed"
            else:
                state["comments"] = updated
                record.setdefault("conversation_heads", {})[attribution["reviewer_slot"]] = head
                record["conversation_head"] = head
        stored = recorded_turns.setdefault(turn["confirmation_id"], turn)
        stored["review_status"] = turn["review_status"]
    payload["confirmation_turns"] = list(recorded_turns.values())
    write_round(Path(record["round_state_dir"]), payload)
    apply_review_cost_delta_best_effort(state_dir=state_dir, review_cwd=root, record=payload)
    record["confirmation_failed"] = any(turn["review_status"] == "failed" for _, _, _, turn in outcomes)
    record.pop("pending_confirmations")
    update_stage(state, record)
    return head_matches
