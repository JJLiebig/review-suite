"""Canonical finding ledger. Callers own round completion, session authentication and Git checks."""

from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime
from html import escape
from os.path import normcase
from posixpath import normpath
import re
from textwrap import shorten
from typing import Any

Ledger = dict[str, Any]
Comment = dict[str, Any]
PENDING = {"open", "not_addressed"}
CLOSED = {"addressed", "withdrawn", "decided_reject", "superseded"}
BLOCKING = {"P0", "P1"}


def new_ledger() -> Ledger:
    return {"next_id": 1, "items": []}


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()


def _array(value: Any) -> list:
    if not isinstance(value, list):
        raise ValueError("Expected an array")
    return value


def _event(actor: str, kind: str, **fields: Any) -> dict:
    return {"actor": actor, "kind": kind, "at": datetime.now(UTC).isoformat(), **fields}


def add_round_comments(
    ledger: Ledger, findings: list, *, round_id: str, step: str,
    reviewer_slot: str, reviewer_session_id: str, reviewed_head: str,
) -> list[int]:
    """File a turn's findings. On resume these must concern introduced regressions.

    Attribution comes from the active slot, not from the reviewer's arguments.
    """
    attribution = {
        "round_id": round_id, "step": step, "reviewer_slot": reviewer_slot,
        "reviewer_session_id": reviewer_session_id, "reviewed_head": reviewed_head,
    }
    items = []
    for finding in _array(findings):
        if not isinstance(finding, dict):
            raise ValueError("Each finding must be an object")
        severity = finding.get("severity")
        if severity not in ("P0", "P1", "P2", "P3"):
            raise ValueError("severity must be P0, P1, P2 or P3")
        line = finding.get("line")
        if type(line) is not int or line < 1:
            raise ValueError("line must be a positive integer")
        items.append({
            "id": ledger["next_id"] + len(items), **attribution,
            "severity": severity, "path": _text(finding.get("path"), "path"),
            "line": line, "text": _text(finding.get("text"), "text"),
            "status": "open", "thread": [],
        })
    ledger["items"].extend(items)
    ledger["next_id"] += len(items)
    return [item["id"] for item in items]


def comments_for_session(
    ledger: Ledger, *, round_id: str, reviewer_slot: str, reviewer_session_id: str,
) -> list[Comment]:
    return [
        item for item in ledger["items"]
        if item["round_id"] == round_id and item["reviewer_slot"] == reviewer_slot
        and item["reviewer_session_id"] == reviewer_session_id
    ]


def active_sessions(ledger: Ledger, *, round_id: str) -> set[tuple[str, str]]:
    return {
        (item["reviewer_slot"], item["reviewer_session_id"])
        for item in ledger["items"]
        if item["round_id"] == round_id and item["status"] not in CLOSED
    }


def _round_items(ledger: Ledger, round_id: str) -> list[Comment]:
    return [item for item in ledger["items"] if item["round_id"] == round_id]


def _match_all(items: list[Comment], payload: list) -> list[tuple[Comment, list]]:
    """Match exactly the outstanding IDs, rejecting duplicates and foreign IDs."""
    remaining = {item["id"]: item for item in items}
    matched = []
    for row in _array(payload):
        if not isinstance(row, list) or len(row) < 2 or type(row[0]) is not int:
            raise ValueError("Expected a finding ID and action")
        item = remaining.pop(row[0], None)
        if item is None:
            raise ValueError(f"Finding #{row[0]} is duplicate or not pending for this turn")
        matched.append((item, row[1:]))
    if remaining:
        raise ValueError(f"Missing replies for findings: {', '.join(map(str, remaining))}")
    return matched


def _expand_worker_replies(replies: list) -> list:
    expanded = []
    for row in _array(replies):
        if not isinstance(row, list) or len(row) < 2:
            raise ValueError("Expected a finding ID or array of IDs and action")
        ids = row[0] if isinstance(row[0], list) else [row[0]]
        if not ids or any(type(finding_id) is not int for finding_id in ids):
            raise ValueError("Expected an integer finding ID or nonempty array of integer IDs")
        expanded.extend([finding_id, *row[1:]] for finding_id in ids)
    return expanded


def apply_worker_replies(ledger: Ledger, replies: list, *, round_id: str) -> list[Comment]:
    """Answer every pending finding of the completed round in one transaction.

    The caller verifies that each fixed SHA identifies a committed code fix.
    """
    items = _round_items(ledger, round_id)
    if any(item["status"] == "deadlock" for item in items):
        raise ValueError("Resolve outstanding deadlocks first")
    updates = []
    pending = [item for item in items if item["status"] in PENDING]
    for item, args in _match_all(pending, _expand_worker_replies(replies)):
        match args:
            case ["fixed", sha, how]:
                sha = _text(sha, "fixed SHA")
                if any(c not in "0123456789abcdefABCDEF" for c in sha):
                    raise ValueError("fixed requires a commit SHA")
                event = _event("worker", "fixed", sha=sha, text=_text(how, "how"))
            case ["rejected", reason]:
                if any(e["kind"] == "decide_accept" for e in item["thread"]):
                    raise ValueError(f"Finding #{item['id']} requires a fix by caller decision")
                event = _event("worker", "rejected", text=_text(reason, "reason"))
            case _:
                raise ValueError("Expected [id, fixed, sha, how] or [id, rejected, reason]")
        status = "deadlock" if item["status"] == "not_addressed" and event["kind"] == "rejected" else "replied"
        updates.append((item, event, status))
    for item, event, status in updates:
        item["thread"].append(event)
        item["status"] = status
    return [item for item, _, _ in updates]


def apply_confirm_verdicts(
    ledger: Ledger, verdicts: list, *, round_id: str, reviewer_slot: str,
    reviewer_session_id: str, reviewed_head: str,
) -> None:
    """Settle all replied findings owned by exactly this reviewer session."""
    items = comments_for_session(
        ledger, round_id=round_id, reviewer_slot=reviewer_slot,
        reviewer_session_id=reviewer_session_id,
    )
    updates = []
    for item, args in _match_all([i for i in items if i["status"] == "replied"], verdicts):
        reply = item["thread"][-1]["kind"]
        text = ""
        match args:
            case ["addressed"] if reply == "fixed":
                status = "addressed"
            case ["withdraw"] if reply == "rejected":
                status = "withdrawn"
            case ["maintain", reason]:
                text = _text(reason, "reason")
                status = "deadlock" if reply == "rejected" else "not_addressed"
            case _:
                raise ValueError("Use addressed for a fix, withdraw for a rejection, or maintain with reason")
        updates.append((item, status, _event(
            f"reviewer:{reviewer_slot}", args[0], head=reviewed_head, text=text,
        )))
    for item, status, event in updates:
        item["thread"].append(event)
        item["status"] = status


def apply_caller_decision(
    ledger: Ledger, finding_id: int, decision: str, *, reason: str, by: str,
) -> None:
    """Resolve a deadlock; authorization is checked by the caller."""
    item = next((i for i in ledger["items"] if i["id"] == finding_id), None)
    if type(finding_id) is not int or item is None or item["status"] != "deadlock":
        raise ValueError("Caller decisions require a deadlocked finding")
    if decision not in ("accept", "reject"):
        raise ValueError("decision must be accept or reject")
    event = _event(_text(by, "caller"), f"decide_{decision}", text=_text(reason, "reason"))
    item["thread"].append(event)
    item["status"] = "open" if decision == "accept" else "decided_reject"


def requires_correctness_review(item: Comment) -> bool:
    return item["severity"] in BLOCKING and item["step"] != "deslop"


def has_accepted_p1_fix(ledger: Ledger, *, round_id: str) -> bool:
    return any(
        requires_correctness_review(item) and item["status"] == "replied"
        and item["thread"][-1]["kind"] == "fixed"
        for item in _round_items(ledger, round_id)
    )


def supersede_round(ledger: Ledger, *, round_id: str) -> None:
    """Close answered findings only when launching a replacement correctness round."""
    items = [i for i in _round_items(ledger, round_id) if i["status"] not in CLOSED]
    if not has_accepted_p1_fix(ledger, round_id=round_id) or any(
        item["status"] != "replied" or item["thread"][-1]["kind"] != "fixed"
        for item in items
    ):
        raise ValueError("Fresh round requires settled rejections and a P0/P1 code fix")
    for item in items:
        item["status"] = "superseded"


def has_open_p1(ledger: Ledger) -> bool:
    return any(
        item["severity"] in BLOCKING and item["status"] not in CLOSED
        for item in ledger["items"]
    )


def status_counts(ledger: Ledger) -> dict[str, int]:
    counts = Counter(item["status"] for item in ledger["items"])
    return {status: counts[status] for status in sorted(PENDING | CLOSED | {"replied", "deadlock"})}


def carry_forward_decisions(ledger: Ledger) -> Ledger:
    """Copy caller rejections into a successor without reusing their IDs."""
    return {
        "next_id": ledger["next_id"],
        "items": deepcopy([i for i in ledger["items"] if i["status"] == "decided_reject"]),
    }


def _location(item: Comment) -> str:
    return f"#{item['id']} {item['severity']} {item['path']}:{item['line']}"


def _label(item: Comment) -> str:
    return f"{_location(item)} — {item['text']}"


_OID = r"(?:[0-9a-f]{64}|[0-9a-f]{40})"
_COMMIT_MENTION = re.compile(
    r"(?P<label>\b(?:commits?(?: range)?|git sha|merge[- ]base|fixed (?:in|at))\s*[:=]?\s*[`'\"]?)?"
    rf"(?<![\w/.-])(?P<start>{_OID})(?:(?P<separator>\.{{2,3}})(?P<end>{_OID}))?(?![\w/-])",
    re.IGNORECASE,
)


def short_commit_ref(ref: str, *, abbreviated: bool = False) -> str:
    pattern = r"[0-9a-f]{7,64}" if abbreviated else _OID
    return ref[:7] if re.fullmatch(pattern, ref, re.IGNORECASE) else ref


def display_commit_mentions(text: str, *commits: str | None) -> str:
    exact = {commit.lower() for commit in commits if commit}

    def abbreviate(match: re.Match[str]) -> str:
        label, start, separator, end = match.group("label", "start", "separator", "end")
        if label or start.lower() in exact or (end and end.lower() in exact):
            return (label or "") + start[:7] + (separator + end[:7] if end else "")
        return match.group(0)

    return _COMMIT_MENTION.sub(abbreviate, text)


def _display_finding_text(item: Comment, text: str) -> str:
    commits = [item["reviewed_head"], *(event["sha"] for event in item["thread"] if "sha" in event)]
    return display_commit_mentions(text, *commits)


def render_review_brief(state: dict[str, Any]) -> str:
    identity = state.get("identity") or {}
    return display_commit_mentions(
        str(state.get("review_brief") or ""),
        *(identity.get(key) for key in ("base", "merge_base", "head")),
    )


def partial_results(payload: dict) -> list[str]:
    """Read-only preview. Reply IDs belong to the fully collected round."""
    lines = []
    for run in payload.get("runs", []):
        if run.get("review_status") != "completed" or run.get("grade_blocked"):
            continue
        findings = run["submissions"]["file"]
        if not findings:
            lines.append(f"{run['slot']} finished clean.")
        for finding in findings:
            text = f"{run['slot']} [{finding['severity']}] {finding['path']}:{finding['line']} — {finding['text']}"
            lines.append(display_commit_mentions(text, payload["review_scope"]["reviewed_head"]))
    return lines


def retry_label(count: int) -> str:
    return f" · {count} {'retry' if count == 1 else 'retries'}" if count else ""


def render_findings_list(
    ledger: Ledger, *, round_id: str, include_replied: bool = False, review_root: str = "",
) -> str:
    root_prefix = normpath(normcase(review_root).replace("\\", "/")).rstrip("/") + "/"

    def sort_key(item: Comment) -> tuple[str, int, int]:
        path = normpath(normcase(item["path"]).replace("\\", "/"))
        return path.removeprefix(root_prefix), item["line"], item["id"]

    def render(item: Comment) -> str:
        return _display_finding_text(item, finding_lines(item))

    def finding_lines(item: Comment) -> str:
        if item["status"] == "deadlock":
            objection = next(event["text"] for event in reversed(item["thread"]) if event["kind"] == "rejected")
            reason = next(event["text"] for event in reversed(item["thread"]) if event["kind"] == "maintain")
            return (
                f"#{item['id']} deadlock — caller decides\n  {_label(item)}"
                f"\n  Worker rejected: {objection}\n  Reviewer: {reason}"
            )
        if item["status"] == "replied":
            reply = item["thread"][-1]
            disposition = f"fixed at {reply['sha'][:7]}" if reply["kind"] == "fixed" else "rejected"
            return f"{_label(item)}\n  Worker {disposition}: {reply['text']}"
        lines = [_label(item)]
        for event in item["thread"]:
            if event["kind"] == "maintain":
                lines.append(f"  Reviewer: {event['text']}")
            elif event["kind"] == "decide_accept":
                lines.append(f"  Caller requires a fix: {event['text']}")
            elif event["kind"] == "rejected":
                lines.append(f"  Worker rejected: {event['text']}")
        return "\n".join(lines)

    return "\n".join(
        render(item) for item in sorted(_round_items(ledger, round_id), key=sort_key)
        if item["status"] in PENDING | {"deadlock"}
        or (include_replied and item["status"] == "replied")
    )


def render_ledger_for_prompt(ledger: Ledger) -> str:
    return "\n".join(
        _display_finding_text(item, "\n".join([
            f"{_label(item)} [{item['status']}; {item['step']}/{item['reviewer_slot']}]",
            *(
                f"  {event['actor']} {event['kind']}"
                f"{' @' + event['sha'][:7] if 'sha' in event else ''}: {event.get('text', '')}"
                for event in item["thread"]
            ),
        ]))
        for item in ledger["items"]
    )


def _quote(text: str) -> str:
    # A quote ends even an unclosed code fence before the next speaker or finding.
    return "\n".join(f"> {part}" for part in text.splitlines())


def _markdown_event(item: Comment, event: dict) -> str:
    actor = event["actor"].removeprefix("reviewer:")
    action = {
        "addressed": "confirmed the fix",
        "withdraw": "withdrew the finding",
        "maintain": "maintained the finding",
        "decide_accept": "required a fix",
        "decide_reject": "dismissed the finding",
    }.get(event["kind"], event["kind"])
    if "sha" in event:
        action += f" at `{event['sha'][:7]}`"
    if actor in {"worker", "caller"}:
        actor = actor.capitalize()
    line = f"**{actor}** {action}"
    if event.get("text"):
        line += "\n" + _quote(_display_finding_text(item, event["text"]))
    return line


def render_finding_markdown(item: Comment, model: str | None) -> str:
    status = {
        "decided_reject": "Dismissed by caller",
        "not_addressed": "Needs changes",
        "replied": "Awaiting review",
    }.get(item["status"], item["status"].capitalize())
    reviewer = f"**{item['reviewer_slot']}**"
    if model:
        reviewer += f" (`{model}`)"
    text = _display_finding_text(item, item["text"])
    body = _quote(text)
    if len(text) > 300:
        first = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text, maxsplit=1)[0]
        preview = shorten(first, width=160, placeholder="…")
        body = f"<details>\n<summary>{escape(preview)}</summary>\n\n{body}\n\n</details>"
    return "\n\n".join([
        f"#### `{item['severity']}` · Finding {item['id']} · {status}",
        f"{reviewer} · `{item['path']}:{item['line']}`",
        body,
        *(_markdown_event(item, event) for event in item["thread"]),
    ])
