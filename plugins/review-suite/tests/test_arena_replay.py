from copy import deepcopy

import pytest

from review_suite_core import comments as ledger_comments
from review_suite_core.arena_replay import replay_assessment

ROUND = "round-1"
HEAD = "a" * 40
FIX = "b" * 40
UNKNOWN = {"status": "unknown", "false_alarms": None}
EMPTY = {"status": "empty", "false_alarms": 0}
ASSESSED = {"status": "assessed", "false_alarms": 0}


def finding(line=10, text="Defect", severity="P1", path="src/a.py"):
    return {"path": path, "line": line, "severity": severity, "text": text}


def build(*submissions):
    """A completed round whose reviewers m1, m2, ... filed these submissions."""
    slots = ["alpha", "bravo", "charlie", "delta"]
    runs = [
        {
            "variant_id": f"m{n}", "slot": slots[n - 1], "session_id": f"s{n}",
            "review_status": "completed", "grade_blocked": False,
            "submissions": {"file": deepcopy(findings)},
        }
        for n, findings in enumerate(submissions, 1)
    ]
    record = {
        "round_id": ROUND, "runs": [{"variant_id": run["variant_id"]} for run in runs],
        "placement_v1": {"groups": [[run["variant_id"]] for run in runs], "basis": "more_valid_findings"},
    }
    ledger = ledger_comments.new_ledger()
    for run in runs:
        ledger_comments.add_round_comments(
            ledger, run["submissions"]["file"], round_id=ROUND, step="arena",
            reviewer_slot=run["slot"], reviewer_session_id=run["session_id"], reviewed_head=HEAD,
        )
    return record, {"round_id": ROUND, "review_scope": {"reviewed_head": HEAD}, "runs": runs}, ledger


def settle(ledger, replies):
    ledger_comments.apply_worker_replies(ledger, replies, round_id=ROUND)
    for item in ledger["items"]:
        verdict = "addressed" if item["thread"][-1]["kind"] == "fixed" else "withdraw"
        ledger_comments.apply_confirm_verdicts(
            {"items": [item]}, [[item["id"], verdict]], round_id=ROUND, reviewer_slot=item["reviewer_slot"],
            reviewer_session_id=item["reviewer_session_id"], reviewed_head=FIX,
        )


def replay(record, payload, ledger):
    result = replay_assessment(record, payload, ledger["items"])
    assert result["source"] == "replay"
    return result["reviews"], [defect["reviewers"] for defect in result["defects"]]


def test_shared_defect_credits_every_reviewer_once_and_stays_separate_in_one_commit():
    record, payload, ledger = build(
        [finding(text=" Null input crashes ", severity="P0"), finding(40, "Leaks handle", "P3")],
        [finding(text="Crash without input", severity="P2")],
        [],
    )
    settle(ledger, [[[1, 3], "fixed", FIX, "Guard input"], [2, "fixed", FIX, "Close handle"]])
    before = deepcopy((record, payload, ledger))

    result = replay_assessment(record, payload, iter(ledger["items"]))

    assert result == {
        "source": "replay",
        "reviews": {"m1": ASSESSED, "m2": ASSESSED, "m3": EMPTY},
        "defects": [{"severity": None, "reviewers": ["m1", "m2"]}, {"severity": None, "reviewers": ["m1"]}],
    }
    assert (record, payload, ledger) == before


@pytest.mark.parametrize("submissions, replies, unknown", [
    # One reply covers findings at different locations.
    ([[finding(10)], [finding(90)]], [[[1, 2], "fixed", FIX, "Fix both"]], {"m1", "m2"}),
    # One reply covers several findings from the same reviewer.
    ([[finding(10), finding(10, "Other")], [finding(10)]], [[[1, 2, 3], "fixed", FIX, "Fix all"]], {"m1", "m2"}),
    # Different replies at one location may describe the same defect.
    ([[finding(10)], [finding(10)]], [[1, "fixed", FIX, "Guard"], [2, "fixed", FIX, "Same as 1"]], {"m1", "m2"}),
])
def test_uncertain_identity_is_neither_merged_nor_double_counted(submissions, replies, unknown):
    record, payload, ledger = build(*submissions, [finding(200, "Clear", path="src/b.py")])
    clear = len(ledger["items"])
    settle(ledger, [*replies, [clear, "fixed", FIX, "Clear fix"]])

    reviews, defects = replay(record, payload, ledger)

    assert defects == [["m3"]]
    assert {variant for variant, review in reviews.items() if review == UNKNOWN} == unknown
    assert reviews["m3"] == ASSESSED


def test_shared_reply_still_links_findings_after_one_needs_a_second_fix():
    record, payload, ledger = build([finding(10)], [finding(90)])
    second_fix = "c" * 40
    ledger_comments.apply_worker_replies(ledger, [[[1, 2], "fixed", FIX, "Fix both"]], round_id=ROUND)
    for number, verdict in ((1, ["addressed"]), (2, ["maintain", "Still fails"])):
        ledger_comments.apply_confirm_verdicts(
            ledger, [[number, *verdict]], round_id=ROUND, reviewer_slot=payload["runs"][number - 1]["slot"],
            reviewer_session_id=f"s{number}", reviewed_head=FIX,
        )
    ledger_comments.apply_worker_replies(ledger, [[2, "fixed", second_fix, "Finish"]], round_id=ROUND)
    ledger_comments.apply_confirm_verdicts(
        ledger, [[2, "addressed"]], round_id=ROUND, reviewer_slot="bravo",
        reviewer_session_id="s2", reviewed_head=second_fix,
    )

    reviews, defects = replay(record, payload, ledger)

    assert defects == []
    assert reviews == {"m1": UNKNOWN, "m2": UNKNOWN}


def test_shared_rejection_does_not_link_separately_fixed_findings():
    record, payload, ledger = build([finding(10)], [finding(90)])
    ledger_comments.apply_worker_replies(ledger, [[[1, 2], "rejected", "Outside scope"]], round_id=ROUND)
    for number, slot in ((1, "alpha"), (2, "bravo")):
        ledger_comments.apply_confirm_verdicts(
            ledger, [[number, "maintain", "In scope"]], round_id=ROUND, reviewer_slot=slot,
            reviewer_session_id=f"s{number}", reviewed_head=HEAD,
        )
        ledger_comments.apply_caller_decision(ledger, number, "accept", reason="Fix it", by="caller")
    settle(ledger, [[1, "fixed", FIX, "Guard"], [2, "fixed", FIX, "Close"]])

    reviews, defects = replay(record, payload, ledger)

    assert defects == [["m1"], ["m2"]]
    assert reviews == {"m1": ASSESSED, "m2": ASSESSED}


def test_rejected_or_unanswered_findings_leave_only_partial_credit():
    record, payload, ledger = build([finding(10), finding(50, "Noise")], [finding(80, "Open")])
    settle(ledger, [
        [1, "fixed", FIX, "Guard"], [2, "rejected", "Real, but outside this change"], [3, "fixed", FIX, "Close"],
    ])
    ledger["items"][2].update(status="replied")

    reviews, defects = replay(record, payload, ledger)

    assert defects == [["m1"]]
    assert reviews == {"m1": UNKNOWN, "m2": UNKNOWN}


def test_superseded_fix_counts_and_follow_ups_and_amended_entries_do_not():
    record, payload, ledger = build([finding(10)], [finding(50, "Original wording")], [], [finding(90, "Refiled")])
    ledger_comments.apply_worker_replies(
        ledger, [[1, "fixed", FIX, "Guard"], [2, "fixed", FIX, "Close"], [3, "fixed", FIX, "Reopen"]], round_id=ROUND,
    )
    ledger_comments.supersede_round(ledger, round_id=ROUND)
    ledger["items"][1]["text"] = "Amended wording"
    follow_up = {**deepcopy(ledger["items"][0]), "id": 9, "reviewed_head": FIX, "line": 70}
    other_round = {**deepcopy(ledger["items"][0]), "id": 10, "round_id": "round-2"}
    carried_copy = deepcopy(ledger["items"][0])
    refiled = {**deepcopy(ledger["items"][2]), "id": 11}
    ledger["items"] += [follow_up, other_round, carried_copy, refiled]

    reviews, defects = replay(record, payload, ledger)

    assert defects == [["m1"]]
    assert reviews == {"m1": ASSESSED, "m2": UNKNOWN, "m3": EMPTY, "m4": UNKNOWN}


def test_older_rounds_only_prove_an_explicit_clean_result():
    record, payload, _ = build([], [], [], [])
    for run, command in zip(payload["runs"], ["clean", "findings", None, "clean"]):
        del run["submissions"]
        run["terminal_command"] = command
    payload["runs"][3]["review_status"] = "interrupted"
    record["placement_v1"] = {"groups": [["m1", "m2", "m3", "m4"]], "basis": "tie_clean"}

    reviews, defects = replay(record, payload, {"items": []})

    assert defects == []
    assert reviews == {"m1": EMPTY, "m2": UNKNOWN, "m3": UNKNOWN, "m4": UNKNOWN}


@pytest.mark.parametrize("change", [None, {"round_id": "round-2"}, {"runs": []}])
def test_missing_or_mismatched_round_proves_nothing(change):
    record, payload, ledger = build([finding()], [])
    settle(ledger, [[1, "fixed", FIX, "Guard"]])

    reviews, defects = replay(record, payload | change if change else None, ledger)

    assert defects == []
    assert reviews == {"m1": UNKNOWN, "m2": UNKNOWN}
