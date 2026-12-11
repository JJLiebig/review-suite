"""Advance a completed receipt-backed round and its reviewer conversations."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from subprocess import TimeoutExpired
from warnings import warn

from . import comments, reviewer_runtime
from .cycle_status import _effective_mode
from .round_store import load_round
from .workflow_state import has_committed_diff, is_ancestor, resolve_ref


STAGES = {"awaiting_reply", "deadlock", "convergence_pause"}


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


def reply(state, replies, *, root, head, equivalent_head=None):
    record = current_round(state)
    # Validate tuple shape and coverage before inspecting any supplied SHAs.
    ledger = deepcopy(state["comments"])
    comments.apply_worker_replies(ledger, replies, round_id=record["round_id"])
    items = {item["id"]: item for item in ledger["items"]}
    for row in replies:
        item = items[row[0]]
        if row[1] == "fixed":
            sha = resolve_ref(root, row[2] + "^{commit}")
            start = (
                equivalent_head
                or record.get("conversation_heads", {}).get(item["reviewer_slot"])
                or item["reviewed_head"]
            )
            if not (
                is_ancestor(root, start, sha)
                and is_ancestor(root, sha, head)
                and has_committed_diff(root, start, sha)
                and has_committed_diff(root, start, head)
            ):
                raise ValueError(
                    f"Finding #{item['id']} requires a committed fix on the review branch"
                )
            item["thread"][-1]["sha"] = sha
    state["comments"] = ledger
    update_stage(state, record)


def cap_reached(state):
    return _effective_mode(state) == "fast" and state.get("conversation_rounds", 0) >= 2


def update_stage(state, record):
    items = round_items(state, record)
    if cap_reached(state):
        for item in items:
            if item["severity"] in comments.BLOCKING or item["status"] != "replied":
                continue
            # Keep the actual worker disposition without claiming a reviewer verdict.
            item["status"] = "superseded"
            item["thread"].append({"actor": "review-suite", "kind": "round_cap"})
    state["stage"] = (
        "deadlock"
        if any(item["status"] == "deadlock" for item in items)
        else "awaiting_reply"
    )


def resume_sessions(state, root, record, *, head, equivalent_head=None):
    ledger = state["comments"]
    round_id = record["round_id"]
    payload = read_round(record)
    pending = {
        (item["reviewer_slot"], item["reviewer_session_id"])
        for item in round_items(state, record)
        if item["status"] == "replied"
    }

    def resume(run):
        context = {
            "ledger": ledger,
            "round_id": round_id,
            "reviewed_head": head,
            "reviewer_slot": run["slot"],
            "reviewer_session_id": run["session_id"],
        }
        start = (
            equivalent_head
            or record.get("conversation_heads", {}).get(run["slot"])
            or record["reviewed_head"]
        )
        scope = {"base": start, "commit_end": head} if start != head else {}
        prompt = (
            "Evaluate the replies to your findings against the committed fixes. "
            "File new findings only for regressions introduced by those fixes.\n\n"
            f"<review_brief>\n{state.get('review_brief') or ''}\n</review_brief>\n"
            f"<review_ledger>\n{comments.render_ledger_for_prompt(ledger)}\n</review_ledger>"
        )
        result = reviewer_runtime.run_reviewer_turn(
            **session_args(root, run),
            **scope,
            reasoning_effort=run["reasoning_effort"],
            service_tier=run.get("service_tier"),
            prompt=prompt,
            confirmation=context,
            allow_unsafe_windows_wsl_fallback=bool(
                (state.get("runtime") or {}).get("allow_unsafe_windows_wsl_fallback")
            ),
        )
        return context, result["submissions"]

    selected = [
        run for run in payload["runs"] if (run["slot"], run["session_id"]) in pending
    ]
    if len(selected) != len(pending):
        raise ValueError("Reviewer session is missing; restart this review")
    receipts = []
    with ThreadPoolExecutor() as pool:
        pending_turns = [(run, pool.submit(resume, run)) for run in selected]
        for run, turn in pending_turns:
            try:
                receipts.append(turn.result())
            except (reviewer_runtime.ReviewerTurnError, OSError, TimeoutExpired) as exc:
                warn(
                    f"Reviewer slot {run['slot']} could not confirm its findings: {exc}",
                    stacklevel=2,
                )
    for context, submissions in receipts:
        attribution = {key: value for key, value in context.items() if key != "ledger"}
        comments.apply_confirm_verdicts(ledger, submissions["resolve"], **attribution)
        comments.add_round_comments(
            ledger,
            submissions.get("file", []),
            step=record.get("profile_step", {}).get("name", record["lane"]),
            **attribution,
        )
        record.setdefault("conversation_heads", {})[context["reviewer_slot"]] = head
    if receipts or cap_reached(state):
        record["conversation_head"] = head
    update_stage(state, record)
