"""Recover what one historical Arena round proves about its reviewers.

Pure functions: no files, network or model calls. Reviewers without settled
evidence stay ``unknown``. Placements and filed priorities are never read as grades.
"""

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

SETTLED = {"addressed", "superseded"}


def replay_assessment(
    record: dict[str, Any], round_payload: dict[str, Any] | None, comments: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Return ``assessment_v1`` for a ``runs.jsonl`` row.

    ``comments`` are ledger items from the round's cycles; other rounds are ignored.
    """
    variants = [run["variant_id"] for run in record["runs"]]
    reviews = {variant: {"status": "unknown", "false_alarms": None} for variant in variants}
    assessment = {"source": "replay", "reviews": reviews, "defects": []}
    if (
        not round_payload
        or round_payload["round_id"] != record["round_id"]
        or sorted(run["variant_id"] for run in round_payload["runs"]) != sorted(variants)
    ):
        return assessment

    ledger = _ledger_by_submission(comments, record["round_id"])
    head = (round_payload.get("review_scope") or {}).get("reviewed_head")
    fixes = []
    for run in round_payload["runs"]:
        variant = run["variant_id"]
        if run.get("review_status") != "completed" or run.get("grade_blocked"):
            continue
        if "submissions" not in run:
            # Older reviewers ended their prose with an explicit result line.
            if run.get("terminal_command") == "clean":
                reviews[variant] = {"status": "empty", "false_alarms": 0}
            continue
        findings = run["submissions"].get("file")
        if findings is None:
            continue
        found = [_accepted_fix(ledger, run, head, finding) for finding in findings]
        fixes += [(variant, *fix) for fix in found if fix]
        if all(found):
            reviews[variant] = {"status": "assessed" if findings else "empty", "false_alarms": 0}

    groups, uncertain = _distinct_defects(fixes)
    assessment["defects"] = [{"severity": None, "reviewers": group} for group in groups]
    for variant in uncertain:
        reviews[variant] = {"status": "unknown", "false_alarms": None}
    return assessment


def _submission_key(slot: str, session: str, head: str | None, finding: dict[str, Any]) -> tuple:
    # The ledger strips path and text when it files a submission.
    return (
        slot, session, head, finding["path"].strip(), finding["line"],
        finding["severity"], finding["text"].strip(),
    )


def _ledger_by_submission(comments: Iterable[dict[str, Any]], round_id: str) -> dict[tuple, list[dict]]:
    ledger = defaultdict(list)
    for item in comments:
        if item["round_id"] == round_id:
            key = _submission_key(item["reviewer_slot"], item["reviewer_session_id"], item["reviewed_head"], item)
            # Successor cycles carry identical copies of some items.
            if item not in ledger[key]:
                ledger[key].append(item)
    return ledger


def _accepted_fix(ledger: dict, run: dict[str, Any], head: str | None, finding: dict[str, Any]) -> tuple | None:
    """Return the (fix replies, location) of a settled fix, or None when validity is unproven."""
    items = ledger.get(_submission_key(run["slot"], run["session_id"], head, finding), [])
    if len(items) != 1 or items[0]["status"] not in SETTLED:
        return None
    replies = [event for event in items[0]["thread"] if event["kind"] in {"fixed", "rejected"}]
    if not replies or replies[-1]["kind"] != "fixed":
        return None
    # A shared rejection reason says nothing about shared fixes.
    history = tuple((reply["sha"], reply["text"]) for reply in replies if reply["kind"] == "fixed")
    return history, (items[0]["path"], items[0]["line"])


def _distinct_defects(fixes: list[tuple]) -> tuple[list[list[str]], set[str]]:
    """Group fixes by defect and return the reviewers whose defects cannot be told apart.

    A shared reply proves a shared fix. It proves a shared defect only when every
    reviewer filed one finding at the same location and got the same fix replies
    throughout. Different replies at one location could describe one defect or two.
    """
    by_history, by_reply, by_location = defaultdict(list), defaultdict(list), defaultdict(list)
    for variant, history, location in fixes:
        by_history[history].append((variant, location))
        by_location[location].append((variant, history))
        for reply in history:
            by_reply[reply].append((variant, history))

    def conflicting(entries: list[tuple]) -> bool:
        return len({value for _, value in entries}) > 1

    contested = {
        location for location, entries in by_location.items()
        if conflicting(entries) and len({variant for variant, _ in entries}) > 1
    }
    groups, uncertain = [], set()
    for history, entries in by_history.items():
        reviewers = [variant for variant, _ in entries]
        if (
            conflicting(entries)
            or len(set(reviewers)) != len(reviewers)
            or any(location in contested for _, location in entries)
            or any(conflicting(by_reply[reply]) for reply in history)
        ):
            uncertain.update(reviewers)
        else:
            groups.append(reviewers)
    return groups, uncertain
