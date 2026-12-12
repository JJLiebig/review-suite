import json
import subprocess

import pytest

from review_suite_core import pr_comment
from test_finding_conversation_cli import FINDING, _commit_file, _git
import test_finding_conversation_cli

conversation_flow = test_finding_conversation_cli.flow


class GitHub:
    def __init__(self):
        self.calls = []
        self.comment = None
        self.pr = True
        self.auth = True
        self.fail = False

    def run(self, args, *, cwd, env, shell=False, body=None):
        self.calls.append((args, env.get("GH_TOKEN"), body))
        if shell:
            return self.result(args, "configured-token\n")
        if args == ["gh", "auth", "token"]:
            return self.result(args, "gh-token\n" if self.auth else "", code=0 if self.auth else 1)
        if args[:3] == ["gh", "pr", "view"]:
            if not self.pr:
                return self.result(args, code=1, error="no pull requests found for branch")
            return self.result(args, json.dumps({
                "number": 42, "url": "https://github.com/owner/repo/pull/42", "state": "OPEN",
            }))
        if "--method" not in args:
            assert args[-3:] == ["repos/owner/repo/issues/42/comments", "--paginate", "--slurp"]
            return self.result(args, json.dumps([[], [self.comment] if self.comment else []]))
        if self.fail:
            return self.result(args, code=1, error="secret-token")
        if "POST" in args:
            assert args[4] == "repos/owner/repo/issues/42/comments"
            assert self.comment is None
        else:
            assert args[4] == "repos/owner/repo/issues/comments/71"
        self.comment = {"id": 71, **json.loads(body)}
        return self.result(args, json.dumps(self.comment))

    @staticmethod
    def result(args, output="", *, code=0, error=""):
        return subprocess.CompletedProcess(args, code, output, error)

    @property
    def writes(self):
        return [args for args, _, _ in self.calls if "--method" in args]


@pytest.fixture
def github(monkeypatch):
    github = GitHub()
    monkeypatch.setattr(pr_comment, "_run", github.run)
    monkeypatch.delenv("REVIEW_SUITE_GITHUB_TOKEN", raising=False)
    return github


def test_sticky_comment_follows_the_persisted_conversation(conversation_flow, github):
    finding = {**FINDING, "text": "Compare `P1` at `app.txt:1` with `P2` at `app.txt:10`."}
    conversation_flow["responses"].append([[finding], []])
    conversation_flow["start"]()
    body = github.comment["body"]
    assert body.startswith("<!-- review-suite-ledger:rvw_conversation -->\n")
    model = conversation_flow["rounds"][0]["model"]
    heading, metadata, quoted = [line for line in body.split("#### ", 1)[1].splitlines() if line]
    assert f"`{finding['severity']}`" in heading
    assert model in metadata and "alpha" in metadata
    assert f"`{finding['path']}:{finding['line']}`" in metadata
    assert quoted == f"> {finding['text']}"
    assert conversation_flow["state"]()["pr_comment"]["comment_id"] == 71
    cli = conversation_flow["cli"]
    calls = len(github.calls)
    cli("--show-status", "--json")
    cli("--show-findings")
    assert len(github.calls) == calls
    conversation_flow["resolves"]["round-1-alpha"] = {"resolve": [[1, "maintain", "Actually reachable."]]}
    cli("reply", '[[1,"rejected","Excluded from deployment."]]')
    lines = github.comment["body"].splitlines()
    assert lines.index("> Excluded from deployment.") < lines.index("> Actually reachable.")
    assert cli("--decide", "1", "reject", "--reason", "Caller checked scope")["done"]
    assert "Caller checked scope" in github.comment["body"]
    calls = len(github.calls)
    cli()
    assert len(github.calls) == calls
    assert len(github.writes) == 5
    assert sum("POST" in args for args in github.writes) == 1


def test_comment_keeps_rounds_and_reviewer_exchanges_together(conversation_flow, github):
    flow = conversation_flow
    details = "The computed value omits the final row. " * 10
    text = f"Total < expected per [Sec. 2](https://example.org). {details}"
    long_finding = {**FINDING, "text": text}
    final_finding = {**FINDING, "text": "Final round finding."}
    flow["responses"].extend([[[], [long_finding]], [[FINDING]], [[final_finding]]])
    flow["resolves"]["round-1-bravo"] = {"resolve": [[1, "withdraw"]]}
    flow["resolves"]["round-2-alpha"] = {"resolve": [[2, "addressed"]]}
    flow["start"]("base", skip_deslop=False)
    flow["cli"]("reply", '[[1,"rejected","The last row is a footer."]]')
    fix = _commit_file(flow["repo"], "app.txt", "simpler", "simplify")
    flow["cli"]("reply", json.dumps([[2, "fixed", fix, "Removed the extra loop."]]))
    _, base, deslop, final = github.comment["body"].split("\n### ")
    details, reply = base.split("<details>")[1].split("</details>")
    summary, quoted = details.split("</summary>")
    assert "&lt;" in summary and f"> {text.strip()}" in quoted
    assert "> The last row is a footer." in reply
    assert f"> {FINDING['text']}" in deslop and "> Removed the extra loop." in deslop
    assert f"> {final_finding['text']}" in final


def test_sticky_comment_and_cli_abbreviate_commit_mentions(conversation_flow, github):
    flow = conversation_flow
    repo = flow["repo"]
    head = _git(repo, "rev-parse", "HEAD")
    flow["responses"].extend([[[{**FINDING, "text": f"Regression in {head}."}], []], [[], []]])
    output = flow["start"](raw=True)
    assert f"Regression in {head[:7]}." in output
    assert head not in output
    assert output == flow["cli"]("--show-findings", raw=True)
    fix = _commit_file(repo, "app.txt", "corrected", "fix")
    reply = json.dumps([[1, "fixed", fix, f"Corrected in {fix}."]])
    assert flow["cli"]("reply", reply, raw=True) == f"done: accepted {fix[:7]}\n"
    body = github.comment["body"]
    assert f"Regression in {head[:7]}." in body
    assert f"Corrected in {fix[:7]}." in body
    assert head not in body and fix not in body
    assert flow["state"]()["comments"]["items"][0]["thread"][0]["sha"] == fix


@pytest.mark.parametrize("condition", ["disabled", "no-pr", "no-auth", "no-gh"])
def test_optional_mirror_is_silent(conversation_flow, github, monkeypatch, capsys, condition):
    if condition == "disabled":
        monkeypatch.setattr(pr_comment, "load_config", lambda _: {"pr_comment": {"enabled": False}})
    elif condition == "no-pr":
        github.pr = False
    elif condition == "no-auth":
        github.auth = False
    else:
        def missing(*args, **kwargs):
            raise FileNotFoundError("gh")
        monkeypatch.setattr(pr_comment, "_run", missing)
    conversation_flow["responses"].append([[], []])
    assert conversation_flow["start"]()["done"]
    assert not github.writes
    assert "pr_comment" not in conversation_flow["state"]()
    assert not capsys.readouterr().err
    if condition == "disabled":
        assert not github.calls


def test_token_precedence_and_existing_marker_recovery(conversation_flow, github, monkeypatch):
    conversation_flow["responses"].append([[FINDING], []])
    monkeypatch.setattr(pr_comment, "load_config", lambda _: {"pr_comment": {"token_command": "get-token"}})
    monkeypatch.setenv("REVIEW_SUITE_GITHUB_TOKEN", "override-token")
    conversation_flow["start"]()
    assert all(token == "override-token" for _, token, _ in github.calls)
    state = conversation_flow["state"]()
    state.pop("pr_comment")
    monkeypatch.delenv("REVIEW_SUITE_GITHUB_TOKEN")
    github.calls.clear()
    metadata = pr_comment.sync_pr_comment(state, state_dir=conversation_flow["state_dir"])
    assert metadata["comment_id"] == 71
    assert github.calls[0][0] == "get-token"
    assert all(token == "configured-token" for _, token, _ in github.calls[1:])
    assert not github.writes
    monkeypatch.setattr(pr_comment, "load_config", lambda _: {})
    github.calls.clear()
    pr_comment.sync_pr_comment(state, state_dir=conversation_flow["state_dir"])
    assert github.calls[0][0] == ["gh", "auth", "token"]
    assert all(token == "gh-token" for _, token, _ in github.calls[1:])


def test_write_failure_does_not_block_local_review(conversation_flow, github, capsys):
    github.fail = True
    conversation_flow["responses"].append([[], []])
    assert conversation_flow["start"]()["done"]
    assert "pr_comment" not in conversation_flow["state"]()
    warning = capsys.readouterr().err
    assert warning
    assert "secret-token" not in warning



def test_linked_github_fallback_updates_source_comment(conversation_flow, github, monkeypatch):
    import review_orchestrator
    from review_suite_core.orchestrator_store import create_cycle_with_public_id

    conversation_flow["responses"].append([[], []])
    conversation_flow["start"]()
    source = conversation_flow["state"]()
    fallback = create_cycle_with_public_id(
        conversation_flow["state_dir"],
        {**source, "cycle_key": "orc-fallback", "public_id": "rvw_fallback"},
        "rvw_fallback",
    )
    # The link's validation is independent of the post-save mirror.
    monkeypatch.setattr(review_orchestrator, "_check_github_fallback", lambda *_, **__: [fallback])
    reason = "Fallback passed"
    conversation_flow["cli"]("--link-github-fallback", "rvw_fallback", "--reason", reason)
    assert conversation_flow["state"]()["stage"] == "aborted"
    assert "rvw_fallback" in github.comment["body"] and reason in github.comment["body"]
    assert len(github.writes) == 2
