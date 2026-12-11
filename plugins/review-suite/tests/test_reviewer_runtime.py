import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from review_deslop import build_prompt as build_deslop_prompt
from review_suite_core import findings_tool, lens_runtime, reviewer_runtime
from review_suite_core.findings_tool import respond
from test_review_orchestrator_cli import _commit_file, _git, _init_repo


def _call(turn, name, records):
    return respond(turn, {
        "method": "tools/call",
        "params": {"name": name, "arguments": {"records": records}},
    })


def test_codex_review_target_preserves_named_base_but_shortens_explicit_commit_refs():
    prompt = lens_runtime.codex_review_stdin_text(prompt="Review the base 20261211.", base="20261211")
    assert "against base ref `20261211`" in prompt
    assert "Review the base 20261211." in prompt
    prompt = lens_runtime.codex_review_stdin_text(prompt="Review.", commit="0123456789ab")
    assert "introduced by commit `0123456`" in prompt


def test_findings_submission_validates_and_cannot_overwrite(tmp_path):
    first, other = tmp_path / "first", tmp_path / "other"
    first.mkdir()
    other.mkdir()
    root = tmp_path / "repo"
    _init_repo(root)
    _commit_file(root, "deleted.txt", "one\ntwo\n", "base")
    base = _commit_file(root, "src/a", "one\ntwo\nthree\nfour\n", "base file")
    _git(root, "rm", "deleted.txt")
    head = _commit_file(root, "src/a", "one\ntwo\nthree", "reviewed")
    _commit_file(root, "src/a", "one\ntwo\nthree\nfour\nfive\n", "later head")
    (first / "target.json").write_text(json.dumps({"root": str(root), "head": head, "base": base}))

    finding = {"severity": "P1", "path": str(root / "src/a"), "line": 4, "text": "Finding"}
    deleted = {**finding, "path": "./deleted.txt", "line": 2}
    errors = (
        ({"line": 0}, "positive integer"),
        ({"line": 5}, "valid lines are 1–4"),
        ({"path": "../outside"}, "inside the reviewed repository"),
        ({"path": "src"}, "has no file"),
    )
    for change, expected in errors:
        response = _call(first, "file", [deleted, {**finding, **change}])
        assert response["isError"]
        message = response["content"][0]["text"]
        assert expected in message
        assert "call file again with the full array" in message
        assert not (first / "file.json").exists()
    assert not _call(first, "file", [deleted, finding]).get("isError")
    assert _call(first, "file", [])["isError"]
    assert not _call(other, "file", []).get("isError")
    assert json.loads((first / "file.json").read_text()) == [
        {**deleted, "path": "deleted.txt"}, {**finding, "path": "src/a"},
    ]
    assert json.loads((other / "file.json").read_text()) == []
    assert _call(first, "resolve", [])["isError"]


def test_published_tools_describe_the_records_for_each_turn(tmp_path):
    request = {"method": "tools/list"}
    read_tool, file_tool = respond(tmp_path, request)["tools"]
    assert read_tool["name"] == "github_read"
    assert read_tool["inputSchema"]["required"] == ["operation", "number"]
    assert file_tool["name"] == "file"
    description = file_tool["description"]
    assert "Submit one complete array of every actionable P0–P3 finding" in description
    assert "before final output" in description
    assert "Pass [] if clean and omit non-blocking scope questions" in description
    assert "A successful filing is final. If rejected as invalid, correct and resubmit the full array" in description
    schema = file_tool["inputSchema"]
    assert schema["required"] == ["records"]
    record_schema = schema["properties"]["records"]["items"]
    assert set(record_schema["required"]) == {"severity", "path", "line", "text"}
    assert record_schema["properties"]["severity"]["enum"] == ["P0", "P1", "P2", "P3"]
    assert record_schema["properties"]["line"]["minimum"] == 1

    (tmp_path / "confirmation.json").touch()
    _, confirmation_file_tool, resolve_tool = respond(tmp_path, request)["tools"]
    assert "only new regressions during resolution" in confirmation_file_tool["description"]
    assert resolve_tool["name"] == "resolve"
    assert resolve_tool["inputSchema"]["properties"]["records"]["items"]["type"] == "array"
    for example in ('[[7, "addressed"]]', '[[7, "withdraw"]]', '[[7, "maintain", "reason"]]'):
        assert example in resolve_tool["description"]


def test_github_reads_use_fixed_argv_and_leave_no_submission(tmp_path, monkeypatch):
    head, reviewed, node_id = "a" * 40, "b" * 40, "c" * 40
    target = tmp_path / "target.json"
    target.write_text(json.dumps({"root": str(tmp_path), "head": head}))
    calls = []
    outputs = iter([
        (0, json.dumps({"number": 42, "body": f"commit {head}"}), ""),
        (0, f"diff --git a/file b/file\n+value = '{head}'", ""),
        (0, json.dumps({
            "comments": [{"body": f"discussion of {reviewed}", "id": node_id}],
            "reviews": [{"body": f"review of {reviewed}", "commit": {"oid": reviewed}}],
        }), ""),
        (0, '{"nameWithOwner":"Other/Repo","url":"https://github.com/Other/Repo"}', ""),
        (0, json.dumps({"body": f"inline\u2028comment at {head}", "path": "file", "line": 2}) + "\n", ""),
        (8, '[{"bucket":"pending"}]', ""), (1, '[{"bucket":"fail"}]', ""),
        (0, '{"number":42}', ""), (0, '[{"body":"issue comment"}]', ""),
        (4, "", "sensitive stderr must stay private"),
    ])

    def run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["cwd"] == tmp_path
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["env"]["GH_PROMPT_DISABLED"] == "1"
        assert "GH_REPO" not in kwargs["env"]
        return subprocess.CompletedProcess(argv, *next(outputs))

    def read(**arguments):
        return respond(tmp_path, {
            "method": "tools/call",
            "params": {"name": "github_read", "arguments": {"number": 42, **arguments}},
        })

    monkeypatch.setattr(findings_tool.subprocess, "run", run)
    monkeypatch.setenv("GH_REPO", "Wrong/Checkout")
    for arguments in [
        {"operation": "pr_edit"}, {"operation": []}, {"operation": "pr", "number": True},
        {"operation": "pr", "number": 0}, {"operation": "pr", "number": "--help"},
        {"operation": "pr", "repo": "https://github.com/Other/Repo"},
        {"operation": "pr", "repo": "Other/.."}, {"operation": "pr", "repo": "--arg/repo"},
    ]:
        assert read(**arguments)["isError"]
    assert calls == []
    assert [path.name for path in tmp_path.iterdir()] == ["target.json"]

    def output(operation, **arguments):
        result = read(operation=operation, **arguments)
        assert not result.get("isError")
        return result["content"][0]["text"]

    assert json.loads(output("pr", argv=["pr", "edit"])) == {"number": 42, "body": "commit aaaaaaa"}
    assert output("pr_diff", repo="Other/Repo") == f"diff --git a/file b/file\n+value = '{head}'"
    comments = json.loads(output("pr_comments", repo="Other/Repo"))
    assert comments["comments"][0] == {"body": "discussion of bbbbbbb", "id": node_id}
    assert comments["reviews"][0] == {"body": "review of bbbbbbb", "commit": {"oid": "bbbbbbb"}}
    assert comments["inline"][0]["body"] == "inline\u2028comment at aaaaaaa"
    assert "pending" in output("pr_checks")
    assert json.loads(output("pr_checks"))[0]["bucket"] == "fail"
    assert json.loads(output("issue"))["number"] == 42
    assert json.loads(output("issue_comments"))[0]["body"] == "issue comment"
    error = read(operation="pr")
    assert error["isError"]
    assert "authentication is required" in error["content"][0]["text"]
    assert "sensitive stderr" not in error["content"][0]["text"]
    assert calls == [
        ["gh", "pr", "view", "--json", "number,title,state,body,url,author,baseRefName,headRefName", "42"],
        ["gh", "pr", "diff", "--color", "never", "42", "--repo", "Other/Repo"],
        ["gh", "pr", "view", "--json", "comments,reviews", "42", "--repo", "Other/Repo"],
        ["gh", "repo", "view", "--json", "nameWithOwner,url", "Other/Repo"],
        ["gh", "api", "--method", "GET", "--hostname", "github.com", "--paginate",
         "repos/Other/Repo/pulls/42/comments", "--jq",
         ".[] | {author: .user.login, body, path, line, original_line, url: .html_url}"],
        ["gh", "pr", "checks", "--json", "name,workflow,state,bucket,link", "42"],
        ["gh", "pr", "checks", "--json", "name,workflow,state,bucket,link", "42"],
        ["gh", "issue", "view", "--json", "number,title,state,body,url,author,labels", "42"],
        ["gh", "issue", "view", "--json", "comments", "--jq", ".comments", "42"],
        ["gh", "pr", "view", "--json", "number,title,state,body,url,author,baseRefName,headRefName", "42"],
    ]
    assert [path.name for path in tmp_path.iterdir()] == ["target.json"]


def test_confirmation_validates_against_bound_session(tmp_path):
    context = {
        "ledger": {"items": [{
            "round_id": "round", "reviewer_slot": "slot", "reviewer_session_id": "session",
            "status": "replied", "id": 1, "thread": [{"kind": "fixed"}],
        }]},
        "round_id": "round", "reviewer_slot": "slot", "reviewer_session_id": "session",
        "reviewed_head": "head",
    }
    (tmp_path / "confirmation.json").write_text(json.dumps(context))
    assert _call(tmp_path, "resolve", [[2, "addressed"]])["isError"]
    assert _call(tmp_path, "resolve", [[1, "withdraw"]])["isError"]
    assert not _call(tmp_path, "resolve", [[1, "addressed"]]).get("isError")


@pytest.mark.parametrize("session,submit,reported,expected", [
    ("native", False, "native", "did not submit"),
    ("native", True, "other", "lost its session"),
    ("native", True, "native", None),
    (None, True, "native", None),
])
def test_reviewer_requires_matching_session_and_tool_receipt(
    tmp_path, monkeypatch, session, submit, reported, expected,
):
    root = (tmp_path / ".worktrees" / "repo").resolve()
    root.parent.mkdir()
    source = tmp_path / "source"
    _init_repo(source)
    head = _commit_file(source, "src.py", "line\n", "reviewed")
    _git(source, "worktree", "add", "--detach", str(root), head)
    slot = tmp_path / "slot"
    original_run = subprocess.run
    finding = {"severity": "P2", "path": "src.py", "line": 1, "text": "Finding"}

    def run(command, **kwargs):
        if command[0] == "git":
            return original_run(command, **kwargs)
        assert command[-1] == "-"
        if session:
            assert command[-3:] == ["resume", session, "-"]
        else:
            assert "resume" not in command
        if sys.platform == "win32":
            # Windows' unelevated sandbox can't enforce per-path reads; plain read-only.
            assert command[command.index("-s") + 1] == "read-only"
            assert not any(arg.startswith("permissions=") for arg in command)
        else:
            assert "-s" not in command
            assert 'default_permissions="reviewer"' in command
            filesystem = tomllib.loads(next(
                arg for arg in command if arg.startswith("permissions=")
            ))["permissions"]["reviewer"]
            assert filesystem["filesystem"][":minimal"] == "read"
            assert filesystem["filesystem"][":workspace_roots"] == "read"
            assert filesystem["filesystem"][str((source / ".git").resolve())] == "read"
            assert set(filesystem["filesystem"].values()) == {"read"}
            assert filesystem["network"] == {"enabled": False}
        assert command[command.index("-C") + 1] == str(root)
        assert {
            command[index + 1] for index, arg in enumerate(command) if arg == "--disable"
        } == {"apps", "goals", "hooks", "memories", "multi_agent_v2", "plugins"}
        assert "agents.enabled=false" in command
        assert "skills.include_instructions=false" in command
        assert "--ignore-rules" in command
        assert "--ignore-user-config" in command
        assert 'approval_policy="never"' in command
        assert kwargs["cwd"] == root
        projects = tomllib.loads(next(arg for arg in command if arg.startswith("projects=")))
        assert projects == {"projects": {str(root): {"trust_level": "untrusted"}}}
        turn = next(slot.iterdir()).resolve()
        servers = tomllib.loads(next(arg for arg in command if arg.startswith("mcp_servers=")))
        assert servers == {"mcp_servers": {"findings": {
            "command": sys.executable,
            "args": [str(Path(reviewer_runtime.__file__).with_name("findings_tool.py")), str(turn)],
            "required": True, "default_tools_approval_mode": "approve",
            "env_vars": ["GH_CONFIG_DIR", "XDG_CONFIG_HOME", "APPDATA", "GH_HOST"],
        }}}
        base_instructions = tomllib.loads(next(
            arg for arg in command if arg.startswith("instructions=")
        ))["instructions"]
        assert base_instructions == reviewer_runtime.CODEX_REVIEW_BASE_INSTRUCTIONS
        assert "technical code reviewer" in base_instructions
        assert "read-only tools" in base_instructions
        instructions = tomllib.loads(next(
            arg for arg in command if arg.startswith("developer_instructions=")
        ))["developer_instructions"]
        assert instructions == lens_runtime.TECHNICAL_REVIEW_DEVELOPER_INSTRUCTIONS
        simplification, correctness = instructions.split("For a correctness review", 1)
        assert "For a simplification review, propose concrete cuts" in simplification
        assert "including removing entire mechanisms" in simplification
        assert "Preserve authentication, authorization" in simplification
        assert "Trace each realistic trigger" in correctness
        assert "This is a simplification review." in kwargs["input"]
        if session and submit:
            assert "mcp__findings__resolve" in kwargs["input"]
            assert not _call(turn, "resolve", []).get("isError")
        else:
            assert "File through `mcp__findings__file`" in kwargs["input"]
        assert "End with at most one line of prose" in kwargs["input"]
        if submit:
            assert not _call(turn, "file", [finding]).get("isError")
        output = "\n".join(map(json.dumps, [
            {"type": "thread.started", "thread_id": reported},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "clean"}},
            {"type": "turn.completed", "usage": {"output_tokens": 4}},
        ]))
        kwargs["stdout"].write(output.encode())
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(lens_runtime, "validate_codex_runtime", lambda **kwargs: None)
    monkeypatch.setattr(lens_runtime, "_isolated_runtime_user_config_args", lambda: [])
    monkeypatch.setattr(reviewer_runtime.subprocess, "run", run)
    kwargs = dict(
        slot_dir=slot, review_root=root, model="gpt-6.2-sol", reasoning_effort="low",
        prompt=build_deslop_prompt(base="main"), session_id=session,
        confirmation={
            "ledger": {"items": []}, "round_id": "round", "reviewer_slot": "slot",
            "reviewer_session_id": session, "reviewed_head": head,
        } if session and submit else None,
    )
    if expected:
        with pytest.raises(RuntimeError, match=expected):
            reviewer_runtime.run_reviewer_turn(**kwargs)
    else:
        result = reviewer_runtime.run_reviewer_turn(**kwargs)
        assert result["submissions"] == {"file": [finding], **({"resolve": []} if session else {})}
        assert result["session_id"] == "native"
        assert result["usage"] == {"output_tokens": 4}
        assert result["turn_dir"].is_dir()
        reviewer_runtime.close_reviewer_session(
            slot_dir=slot, review_root=root, model="gpt-6.2-sol", session_id="native",
        )
        assert not slot.exists()


def test_open_code_close_cleans_local_slot_after_provider_failure(tmp_path, monkeypatch):
    root, slot = tmp_path / "repo", tmp_path / "slot"
    root.mkdir()
    slot.mkdir()

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(reviewer_runtime.subprocess, "run", fail)
    with pytest.warns(UserWarning, match="Could not delete OpenCode reviewer session"):
        reviewer_runtime.close_reviewer_session(
            slot_dir=slot, review_root=root, model="opencode::opencode-go/glm-5.4",
            session_id="native",
        )
    assert not slot.exists()


def test_opencode_failure_preserves_structured_capacity_and_existing_filing(tmp_path, monkeypatch):
    root, slot = tmp_path / "repo", tmp_path / "slot"
    root.mkdir()
    monkeypatch.setattr(reviewer_runtime, "_launch", lambda *args: (["opencode"], None, None))
    monkeypatch.setattr(reviewer_runtime, "resolve_ref", lambda *args: "head")

    def run(command, **kwargs):
        turn = next(slot.iterdir())
        assert not _call(turn, "file", []).get("isError")
        event = {"type": "error", "sessionID": "native",
                 "error": {"name": "APIError", "data": {"message": "429 Too Many Requests"}}}
        kwargs["stdout"].write((json.dumps(event) + "\n").encode())
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(reviewer_runtime.subprocess, "run", run)
    monkeypatch.setattr(reviewer_runtime, "_fetch_export_payload", lambda *args, **kwargs: "export")
    monkeypatch.setattr(reviewer_runtime, "_usage_from_export", lambda *args, **kwargs: ({"output_tokens": 9}, 0.1))
    with pytest.raises(reviewer_runtime.ReviewerTurnError) as exc:
        reviewer_runtime.run_reviewer_turn(
            slot_dir=slot, review_root=root, model="opencode::opencode-go/glm-5.4",
            reasoning_effort="low", prompt="Review.",
        )
    assert exc.value.result["backend_error"] == "capacity"
    assert exc.value.result["submissions"] == {"file": []}
    assert exc.value.result["usage"] == {"output_tokens": 9}
    assert exc.value.result["cost_usd"] == 0.1


@pytest.mark.parametrize(("actual_model", "expected"), [
    ("claude-sonnet-5-5", "capacity"), ("claude-opus-5-5", "unavailable"),
])
def test_claude_failure_classification_comes_from_provider_metadata(tmp_path, actual_model, expected):
    (tmp_path / "stdout.json").write_text(json.dumps({
        "subtype": "error_during_execution", "is_error": True, "session_id": "native",
        "modelUsage": {actual_model: {}}, "result": "Rate limit reached",
    }))
    result = reviewer_runtime.read_reviewer_turn_artifacts(
        tmp_path, "claude::claude-sonnet-5-5", returncode=1,
    )
    assert result["error"]
    assert result["backend_error"] == expected


def test_claude_subscription_preflight_reports_unavailability(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(reviewer_runtime, "_write_target_patch", lambda *args: None)
    monkeypatch.setattr(reviewer_runtime, "resolve_ref", lambda *args: "head")
    monkeypatch.setattr(reviewer_runtime, "merge_base", lambda *args: "base")
    monkeypatch.setattr(reviewer_runtime, "has_claude_subscription", lambda *args: False)
    with pytest.raises(reviewer_runtime.ReviewerTurnError, match="subscription login is required") as exc:
        reviewer_runtime.run_reviewer_turn(
            slot_dir=tmp_path / "slot", review_root=root, model="claude::claude-sonnet-5-5",
            reasoning_effort="low", prompt="Review.", base="main",
        )
    assert exc.value.result["backend_error"] == "unavailable"


def test_missing_provider_executable_is_an_adapter_error(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(reviewer_runtime, "_launch", lambda *args: (["opencode"], None, None))
    monkeypatch.setattr(reviewer_runtime, "resolve_ref", lambda *args: "head")

    def missing(*args, **kwargs):
        raise FileNotFoundError("opencode")

    monkeypatch.setattr(reviewer_runtime.subprocess, "run", missing)
    with pytest.raises(reviewer_runtime.ReviewerTurnError, match="opencode CLI executable was not found") as exc:
        reviewer_runtime.run_reviewer_turn(
            slot_dir=tmp_path / "slot", review_root=root, model="opencode::opencode-go/glm-5.4",
            reasoning_effort="low", prompt="Review.",
        )
    assert exc.value.result["backend_error"] == "adapter"


@pytest.mark.parametrize("backend", ["claude", "opencode"])
@pytest.mark.parametrize("session_id", [None, "native"])
def test_restricted_base_interaction_review_receives_only_scoped_pinned_hunks(
    backend, session_id, tmp_path, monkeypatch,
):
    from review_suite_core.patch_identity import interaction_diffs, interaction_prompt

    root, slot = tmp_path / "repo", tmp_path / "slot"
    _init_repo(root)
    _commit_file(root, "deleted.txt", "removed contract\n", "original contract")
    old = _commit_file(root, "shared.txt", "old contract\nsecond clause\n", "base")
    _commit_file(root, "unrelated.txt", "unrelated base hunk\n", "unrelated")
    _git(root, "rm", "deleted.txt")
    base = _commit_file(root, "shared.txt", "new contract\n", "change contract")
    _commit_file(root, "unrelated-pr.txt", "unrelated PR hunk\n", "unrelated PR")
    head = _commit_file(root, "shared.txt", "new consumer\n", "consumer")
    diffs = interaction_diffs(
        {"repo": str(root), "reviewed_base": old, "accepted_base": base, "accepted_head": head},
        {"reason": "shared_paths", "paths": ["shared.txt", "deleted.txt"]},
    )
    prompt = interaction_prompt(
        {"head": head, "base": base}, {"reason": "shared_paths"}, diffs,
    )
    assert f"Current head: {head[:7]}; base: {base[:7]}" in prompt
    assert all(commit not in prompt for commit in (old, base, head))
    assert all(f'"{commit[:7]}"' in prompt for commit in (old, base, head))
    original_run = subprocess.run
    calls = []
    codex_home = tmp_path / "codex-config"
    codex_home.mkdir()
    global_rules = "# Global rules\n\nUse the smallest repair.\n"
    (codex_home / "AGENTS.md").write_bytes(global_rules.encode("utf-8"))
    monkeypatch.setattr(reviewer_runtime, "_codex_user_config_path", lambda: codex_home / "config.toml")

    def run(command, **kwargs):
        if command[0] == "git":
            return original_run(command, **kwargs)
        calls.append(command)
        turn = next(path for path in slot.iterdir() if path.name != "home")
        patch_dir = turn / "patches" if backend == "claude" else turn
        files = sorted(patch_dir.glob("*.patch"))
        assert len(files) == 2
        assert "new contract" in files[0].read_text()
        assert "new consumer" in files[1].read_text()
        assert all("unrelated" not in path.read_text() for path in files)
        assert all(str(path) in kwargs["input"] for path in files)
        assert kwargs["input"].count(global_rules) == (0 if session_id else 1)
        command_prefix = "findings_" if backend == "opencode" else "mcp__findings__"
        assert f"File through `{command_prefix}file`" in kwargs["input"]
        assert "End with at most one line of prose" in kwargs["input"]
        if backend == "opencode":
            assert ("--session" in command) == bool(session_id)
            assert all(command[command.index(str(path)) - 1] == "--file" for path in files)
            env = kwargs["env"]
            assert env["HOME"] == str(slot / "home")
            assert env["XDG_CONFIG_HOME"] == str(slot / "home" / ".config")
            assert env["XDG_DATA_HOME"] == str(tmp_path / "provider-data")
            assert "OPENCODE_CONFIG" not in env
            assert "OPENCODE_CONFIG_DIR" not in env
            config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
            assert list(config["mcp"]["servers"]) == ["findings"]
            assert config["agents"]["review-suite"]["system"] == reviewer_runtime.OPENCODE_REVIEW_SYSTEM_PROMPT
            event = {"type": "step_finish", "sessionID": "native", "part": {"tokens": {}}}
        else:
            assert ("--resume" in command) == bool(session_id)
            assert "--restricted" in command
            assert "--strict-mcp-config" in command
            assert command[command.index("--add-dir") + 1] == str(patch_dir)
            assert json.loads(command[command.index("--settings") + 1])["enabledPlugins"] == {
                "cc-plugin-plugin-authoring@builtin": False, "cc-plugin-verbs@builtin": False,
            }
            event = {"subtype": "success", "session_id": "native", "result": "clean",
                     "modelUsage": {"claude-sonnet-5-5": {}}}
        assert not _call(turn, "file", findings).get("isError")
        kwargs["stdout"].write((json.dumps(event) + "\n").encode())
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(reviewer_runtime, "has_claude_subscription", lambda *args: True)
    monkeypatch.setattr(
        reviewer_runtime, "opencode_review_env",
        lambda *args: {
            "OPENCODE_CONFIG_CONTENT": '{"agent":{}}',
            "OPENCODE_CONFIG": "/inherited/opencode.json",
            "OPENCODE_CONFIG_DIR": "/inherited/config",
            "XDG_DATA_HOME": str(tmp_path / "provider-data"),
        },
    )
    monkeypatch.setattr(reviewer_runtime, "_fetch_export_payload", lambda *args, **kwargs: None)
    monkeypatch.setattr(reviewer_runtime, "_usage_from_export", lambda *args, **kwargs: ({}, None))
    monkeypatch.setattr(reviewer_runtime.subprocess, "run", run)
    models = {"claude": "claude::claude-sonnet-5-5", "opencode": "opencode::opencode-go/glm-5.4"}
    findings = [
        {"severity": "P1", "path": "shared.txt", "line": 2, "text": "Consumer violates contract"},
        {"severity": "P1", "path": "deleted.txt", "line": 1, "text": "Consumer still needs this contract"},
    ]
    result = reviewer_runtime.run_reviewer_turn(
        slot_dir=slot, review_root=root, model=models[backend], reasoning_effort="low",
        prompt=prompt, base=base, commit_end=head,
        interaction_diffs=diffs, session_id=session_id,
    )
    assert result["submissions"] == {"file": findings}
    assert len(calls) == 1
