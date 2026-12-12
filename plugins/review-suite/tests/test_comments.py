from copy import deepcopy

import pytest

from review_suite_core import comments, pr_comment


ROUND = "round-1"
HEAD = "a" * 40
FIX = "b" * 40


def file(ledger, *severities, slot="alpha", session="session-a", round_id=ROUND,
         step="base-review", head=HEAD):
    return comments.add_round_comments(
        ledger, [
            {"severity": severity, "path": "src/a.py", "line": 12, "text": f"Finding {severity}"}
            for severity in severities
        ], round_id=round_id, step=step, reviewer_slot=slot,
        reviewer_session_id=session, reviewed_head=head,
    )


def resolve(ledger, verdicts, *, slot="alpha", session="session-a"):
    comments.apply_confirm_verdicts(
        ledger, verdicts, round_id=ROUND, reviewer_slot=slot,
        reviewer_session_id=session, reviewed_head=FIX,
    )


def reply(ledger, replies):
    comments.apply_worker_replies(ledger, replies, round_id=ROUND)


def test_combined_round_and_monotonic_attribution():
    ledger = comments.new_ledger()
    assert file(ledger, "P2") == [1]
    assert file(ledger, "P1", slot="beta", session="session-b") == [2]
    assert file(ledger, slot="clean", session="session-c") == []
    assert comments.active_sessions(ledger, round_id=ROUND) == {
        ("alpha", "session-a"), ("beta", "session-b"),
    }
    assert comments.comments_for_session(
        ledger, round_id=ROUND, reviewer_slot="beta", reviewer_session_id="session-b",
    ) == [ledger["items"][1]]
    assert ledger["items"][1]["reviewed_head"] == HEAD
    assert ledger["items"][1]["step"] == "base-review"

    reply(ledger, [[1, "fixed", FIX, "guard input"], [2, "rejected", "unreachable"]])
    assert not comments.has_accepted_p1_fix(ledger, round_id=ROUND)
    assert comments.has_open_p1(ledger)
    resolve(ledger, [[1, "addressed"]])
    resolve(ledger, [[2, "withdraw"]], slot="beta", session="session-b")
    assert not comments.has_open_p1(ledger)
    assert not comments.active_sessions(ledger, round_id=ROUND)
    assert file(ledger, "P3", round_id="round-2") == [3]


@pytest.mark.parametrize("bad", [
    {"severity": "P4", "path": "a", "line": 1, "text": "bad"},
    {"severity": "P1", "path": "a", "line": True, "text": "bad"},
    {"severity": "P1", "path": "", "line": 1, "text": "bad"},
    {"severity": "P1", "path": "a", "line": 1, "text": {}},
    "prose",
])
def test_invalid_filing_leaves_no_partial_records(bad):
    ledger = comments.new_ledger()
    valid = {"severity": "P1", "path": "a", "line": 1, "text": "first"}
    with pytest.raises(ValueError):
        comments.add_round_comments(
            ledger, [valid, bad], round_id=ROUND, step="base-review",
            reviewer_slot="alpha", reviewer_session_id="session-a", reviewed_head=HEAD,
        )
    assert ledger == comments.new_ledger()
    assert file(ledger, "P3") == [1]


@pytest.mark.parametrize("second", [
    [], [[1, "rejected", "duplicate"]], [[3, "rejected", "unknown"]],
    [[2, "fixed", "HEAD", "invalid SHA"]], [[2, "rejected", " "]],
    [[True, "rejected", "boolean ID"]], [[2, "addressed"]],
])
def test_worker_reply_is_atomic_across_slots(second):
    ledger = comments.new_ledger()
    file(ledger, "P0")
    file(ledger, "P3", slot="beta", session="session-b")
    before = deepcopy(ledger)
    with pytest.raises(ValueError):
        reply(ledger, [[1, "fixed", FIX, "corrected"], *second])
    assert ledger == before
    assert comments.has_open_p1(ledger)


def test_reviewer_cannot_resolve_foreign_or_contradictory_replies():
    ledger = comments.new_ledger()
    file(ledger, "P2", "P3")
    file(ledger, "P1", slot="beta", session="session-b")
    reply(ledger, [[1, "fixed", FIX, "changed"], [2, "rejected", "no failure"],
                   [3, "fixed", FIX, "corrected"]])
    before = deepcopy(ledger)
    for verdicts in (
        [[1, "addressed"]], [[1, "addressed"], [3, "addressed"]],
        [[1, "withdraw"], [2, "withdraw"]], [[1, "addressed"], [2, "addressed"]],
        [[1, "addressed"], [2, "maintain", ""]],
    ):
        with pytest.raises(ValueError):
            resolve(ledger, verdicts)
        assert ledger == before
    with pytest.raises(ValueError):
        resolve(ledger, [[1, "addressed"], [2, "withdraw"]], session="wrong-session")
    assert ledger == before
    resolve(ledger, [[1, "addressed"], [2, "withdraw"]])
    assert comments.active_sessions(ledger, round_id=ROUND) == {("beta", "session-b")}
    assert comments.has_open_p1(ledger)


def test_maintained_fix_and_regression_return_to_worker_then_close():
    ledger = comments.new_ledger()
    file(ledger, "P2")
    reply(ledger, [[1, "fixed", FIX, "first fix"]])
    reason = "still fails"
    resolve(ledger, [[1, "maintain", reason]])
    assert file(ledger, "P3", head=FIX) == [2]  # new regression in the fix diff
    assert comments.status_counts(ledger)["not_addressed"] == 1
    assert ledger["items"][1]["reviewer_session_id"] == "session-a"
    assert ledger["items"][1]["reviewed_head"] == FIX
    pending = comments.render_findings_list(ledger, round_id=ROUND)
    assert reason in pending
    for item in ledger["items"]:
        assert f"#{item['id']}" in pending and item["text"] in pending
    reply(ledger, [[1, "fixed", "c" * 40, "second fix"], [2, "rejected", "not introduced"]])
    resolve(ledger, [[1, "addressed"], [2, "withdraw"]])
    assert not comments.active_sessions(ledger, round_id=ROUND)
    assert comments.status_counts(ledger)["addressed"] == 1


def test_deadlock_and_caller_decisions_are_durable():
    ledger = comments.new_ledger()
    file(ledger, "P1", "P0")
    reply(ledger, [[1, "rejected", "outside scope"], [2, "rejected", "not reachable"]])
    reason = "The export calls it."
    resolve(ledger, [[1, "maintain", "scope includes this"], [2, "maintain", reason]])
    assert comments.status_counts(ledger)["deadlock"] == 2
    assert comments.has_open_p1(ledger)
    with pytest.raises(ValueError):
        reply(ledger, [])
    comments.apply_caller_decision(ledger, 1, "reject", reason="confirmed scope", by="user")
    comments.apply_caller_decision(ledger, 2, "accept", reason="verified failure", by="orchestrator")
    with pytest.raises(ValueError):
        comments.apply_caller_decision(ledger, 1, "accept", reason="changed mind", by="user")
    assert comments.has_open_p1(ledger)
    pending = comments.render_findings_list(ledger, round_id=ROUND)
    assert reason in pending and "verified failure" in pending
    with pytest.raises(ValueError):
        reply(ledger, [[2, "rejected", "same objection"]])
    reply(ledger, [[2, "fixed", FIX[:4], "corrected"]])
    resolve(ledger, [[2, "addressed"]])
    assert not comments.has_open_p1(ledger)
    prompt = comments.render_ledger_for_prompt(ledger)
    assert "#1 P1" in prompt and "decided_reject" in prompt
    markdown = "\n".join(comments.render_finding_markdown(item, None) for item in ledger["items"])
    for output in (prompt, markdown):
        assert "confirmed scope" in output and "user" in output
        assert "verified failure" in output and FIX[:4] in output
    successor = comments.carry_forward_decisions(ledger)
    assert successor["items"] == [ledger["items"][0]]
    assert file(successor, "P2", round_id="round-2") == [3]
    assert len(ledger["items"]) == 2


@pytest.mark.parametrize("severity", ["P0", "P1"])
def test_fresh_correctness_round_requires_complete_replies_and_blocking_fix(severity):
    ledger = comments.new_ledger()
    file(ledger, severity)
    file(ledger, "P1", slot="beta", session="session-b")
    with pytest.raises(ValueError):
        comments.supersede_round(ledger, round_id=ROUND)
    reply(ledger, [[1, "fixed", FIX, "corrected"], [2, "rejected", "not reachable"]])
    assert comments.has_accepted_p1_fix(ledger, round_id=ROUND)
    with pytest.raises(ValueError):
        comments.supersede_round(ledger, round_id=ROUND)
    resolve(ledger, [[2, "withdraw"]], slot="beta", session="session-b")
    comments.supersede_round(ledger, round_id=ROUND)
    assert not comments.active_sessions(ledger, round_id=ROUND)
    assert not comments.has_accepted_p1_fix(ledger, round_id=ROUND)
    assert comments.status_counts(ledger)["superseded"] == 1
    assert comments.status_counts(ledger)["withdrawn"] == 1
    assert file(ledger, "P1", round_id="round-2", head=FIX) == [3]
    assert comments.has_open_p1(ledger)
    assert "not reachable" in comments.render_ledger_for_prompt(ledger)


def test_deslop_blocking_fix_must_resume_instead_of_starting_fresh():
    ledger = comments.new_ledger()
    file(ledger, "P1", step="deslop")
    reply(ledger, [[1, "fixed", FIX, "removed machinery"]])
    assert not comments.has_accepted_p1_fix(ledger, round_id=ROUND)
    with pytest.raises(ValueError):
        comments.supersede_round(ledger, round_id=ROUND)
    assert comments.has_open_p1(ledger)
    resolve(ledger, [[1, "addressed"]])
    assert not comments.has_open_p1(ledger)


def test_rejection_after_maintained_fix_deadlocks_without_another_reviewer_turn():
    ledger = comments.new_ledger()
    file(ledger, "P2")
    file(ledger, "P2", slot="beta", session="session-b")
    reply(ledger, [[1, "fixed", FIX, "first fix"], [2, "fixed", FIX, "first fix"]])
    resolve(ledger, [[1, "maintain", "still fails"]])
    resolve(ledger, [[2, "maintain", "still fails"]], slot="beta", session="session-b")
    reply(ledger, [[1, "rejected", "outside scope"], [2, "fixed", FIX, "second fix"]])
    assert comments.status_counts(ledger)["deadlock"] == 1
    assert comments.status_counts(ledger)["replied"] == 1
    comments.apply_caller_decision(ledger, 1, "accept", reason="in scope", by="user")
    reply(ledger, [[1, "fixed", FIX, "fixed as requested"]])
    resolve(ledger, [[1, "addressed"]])
    resolve(ledger, [[2, "addressed"]], slot="beta", session="session-b")
    assert not comments.active_sessions(ledger, round_id=ROUND)


def test_markdown_keeps_multiline_finding_and_reply_inside_their_items():
    ledger = comments.new_ledger()
    comments.add_round_comments(
        ledger, [{"severity": "P1", "path": "a", "line": 1, "text": "Output:\n```\nexample"}],
        round_id=ROUND, step="base-review", reviewer_slot="alpha",
        reviewer_session_id="session-a", reviewed_head=HEAD,
    )
    file(ledger, "P0")
    reply(ledger, [[1, "fixed", FIX, "Fixed:\n```\ncorrected"], [2, "rejected", "unrelated"]])
    markdown = pr_comment.render({
        "public_id": "rvw_test", "stage": "ready", "comments": ledger, "rounds": [{"round_id": ROUND}],
    })
    _, first, second = markdown.split("\n#### ")
    finding, reply_body = first.split("> Output:\n> ```\n> example")
    assert "alpha" in finding and "a:1" in finding
    assert not reply_body.strip().startswith(">")
    assert "> Fixed:\n> ```\n> corrected" in reply_body
    heading = second.splitlines()[0]
    assert "P0" in heading and "2" in heading.split()


def test_display_commit_mentions_keeps_non_commit_checksums_and_urls_intact():
    base = "a" * 40
    head = "b" * 40
    checksum = "c" * 64
    url = f"https://github.com/owner/repo/compare/{base}...{head}"
    text = f"Compare {base}..{head} and {base}...{head}. Expected sha: {checksum}. See {url}."
    assert comments.display_commit_mentions(text, base, head) == (
        f"Compare aaaaaaa..bbbbbbb and aaaaaaa...bbbbbbb. Expected sha: {checksum}. See {url}."
    )


def test_reviewer_prompt_ledger_and_brief_abbreviate_commits_without_changing_records():
    from review_suite_core.orchestrator_runner import _review_instructions

    ledger = comments.new_ledger()
    file(ledger, "P2")
    ledger["items"][0]["text"] = f"Failure at {HEAD}"
    reply(ledger, [[1, "fixed", FIX, f"Compare {HEAD}..{FIX}"]])
    base = "d" * 40
    brief = f"Inspect {HEAD} and {base} and commit {FIX}."
    state = {"identity": {"head": HEAD, "merge_base": base}, "review_brief": brief, "comments": ledger}
    prompt = _review_instructions(state)
    assert f"Failure at {HEAD[:7]}" in prompt
    assert f"Compare {HEAD[:7]}..{FIX[:7]}" in prompt
    displayed_brief = f"Inspect {HEAD[:7]} and {base[:7]} and commit {FIX[:7]}."
    assert displayed_brief in prompt
    assert comments.render_review_brief(state) == displayed_brief
    assert HEAD not in prompt and FIX not in prompt and base not in prompt
    assert state["review_brief"] == brief
    assert ledger["items"][0]["reviewed_head"] == HEAD
    assert ledger["items"][0]["thread"][-1]["sha"] == FIX
