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
    base = "20261211"
    prompt = lens_runtime.codex_review_stdin_text(prompt="Review.", base=base)
    assert base in prompt
    prompt = lens_runtime.codex_review_stdin_text(prompt="Review.", commit="0123456789ab")
    assert "0123456" in prompt and "0123456789ab" not in prompt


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
    for change in ({"line": 0}, {"line": 5}, {"path": "../outside"}, {"path": "src"}):
        response = _call(first, "file", [deleted, {**finding, **change}])
        assert response["isError"]
        assert not (first / "file.json").exists()
    assert not _call(first, "file", [deleted, finding]).get("isError")
    assert _call(first, "file", [])["isError"]
    assert not _call(other, "file", []).get("isError")
    assert json.loads((first / "file.json").read_text()) == [
        {**deleted, "path": "deleted.txt"}, {**finding, "path": "src/a"},
    ]
    assert json.loads((other / "file.json").read_text()) == []
    assert _call(first, "resolve", [])["isError"]


def test_published_tool_schemas_for_each_turn(tmp_path):
    request = {"method": "tools/list"}
    read_tool, file_tool = respond(tmp_path, request)["tools"]
    assert read_tool["name"] == "github_read"
    assert read_tool["inputSchema"]["required"] == ["args"]
    assert file_tool["name"] == "file"
    schema = file_tool["inputSchema"]
    assert schema["required"] == ["records"]
    record_schema = schema["properties"]["records"]["items"]
    assert set(record_schema["required"]) == {"severity", "path", "line", "text"}
    assert record_schema["properties"]["severity"]["enum"] == ["P0", "P1", "P2", "P3"]
    assert record_schema["properties"]["line"]["minimum"] == 1

    (tmp_path / "confirmation.json").touch()
    _, _, resolve_tool = respond(tmp_path, request)["tools"]
    assert resolve_tool["name"] == "resolve"
    assert resolve_tool["inputSchema"]["properties"]["records"]["items"]["type"] == "array"


def test_github_read_allows_reads_and_refuses_writes(tmp_path, monkeypatch):
    (tmp_path / "target.json").write_text(json.dumps({"root": str(tmp_path), "head": "a" * 40}))
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["env"]["GH_PROMPT_DISABLED"] == "1"
        assert "GH_REPO" not in kwargs["env"]
        return subprocess.CompletedProcess(argv, 0, "ok", "")

    def read(*args):
        return respond(tmp_path, {
            "method": "tools/call", "params": {"name": "github_read", "arguments": {"args": list(args)}},
        })

    monkeypatch.setattr(findings_tool.subprocess, "run", run)
    monkeypatch.setenv("GH_REPO", "Wrong/Checkout")
    for args in [
        ("pr", "merge", "42"), ("issue", "comment", "1", "--body", "x"), ("api", "-X", "POST", "repos/o/r/issues"),
        ("api", "--method=DELETE", "repos/o/r"), ("api", "graphql", "-f", "query=mutation { x }"),
        ("auth", "status", "--show-token"), ("secret", "list"), ("pr", "view", "42", "--web"),
        ("api", "repos/o/r/issues", "--input", "body.json"), ("api", "-XPOST", "repos/o/r/issues"),
        ("api", "-iXPUT", "repos/o/r/pulls/1/merge"),
        ("api", "graphql", "-f", "query=query A { viewer { login } } mutation B { x }", "-f", "operationName=B"),
    ]:
        assert read(*args)["isError"], args
    assert calls == []
    for args in [
        ("pr", "view", "42", "--comments"), ("run", "view", "7", "--log"), ("search", "issues", "flaky"),
        ("api", "repos/o/r/pulls/42/comments"), ("api", "graphql", "-f", "query=query { viewer { login } }"),
    ]:
        assert not read(*args).get("isError"), args
    assert calls[3] == ["gh", "api", "--method", "GET", "repos/o/r/pulls/42/comments"]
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


@pytest.mark.parametrize("session,submit,reported", [
    ("native", False, "native"),
    ("native", True, "other"),
    ("native", True, "native"),
    (None, True, "native"),
])
def test_reviewer_requires_matching_session_and_tool_receipt(
    tmp_path, monkeypatch, session, submit, reported,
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
        servers = tomllib.loads(next(arg for arg in command if arg.startswith("mcp_servers=")))
        turn = Path(servers["mcp_servers"]["findings"]["args"][1])
        assert turn.parent == slot.resolve()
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
        instructions = tomllib.loads(next(
            arg for arg in command if arg.startswith("developer_instructions=")
        ))["developer_instructions"]
        assert instructions == lens_runtime.TECHNICAL_REVIEW_DEVELOPER_INSTRUCTIONS
        if session and submit:
            assert "mcp__findings__resolve" in kwargs["input"]
            assert not _call(turn, "resolve", []).get("isError")
        else:
            assert "mcp__findings__file" in kwargs["input"]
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
        prompt=build_deslop_prompt(), session_id=session,
        confirmation={
            "ledger": {"items": []}, "round_id": "round", "reviewer_slot": "slot",
            "reviewer_session_id": session, "reviewed_head": head,
        } if session and submit else None,
    )
    if not submit or (session and session != reported):
        with pytest.raises(RuntimeError):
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


def test_reviewer_that_ends_in_prose_is_asked_once_to_submit(tmp_path, monkeypatch):
    root = (tmp_path / ".worktrees" / "repo").resolve()
    root.parent.mkdir()
    source = tmp_path / "source"
    _init_repo(source)
    head = _commit_file(source, "src.py", "line\n", "reviewed")
    _git(source, "worktree", "add", "--detach", str(root), head)
    original_run = subprocess.run
    prompts = []

    def run(command, **kwargs):
        if command[0] == "git":
            return original_run(command, **kwargs)
        prompts.append(kwargs["input"])
        servers = tomllib.loads(next(arg for arg in command if arg.startswith("mcp_servers=")))
        turn = Path(servers["mcp_servers"]["findings"]["args"][1])
        if len(prompts) == 2:
            assert command[-3:] == ["resume", "native", "-"]
            assert not _call(turn, "file", []).get("isError")
        kwargs["stdout"].write("\n".join(map(json.dumps, [
            {"type": "thread.started", "thread_id": "native"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "No findings."}},
            {"type": "turn.completed", "usage": {"output_tokens": 4}},
        ])).encode())
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(lens_runtime, "validate_codex_runtime", lambda **kwargs: None)
    monkeypatch.setattr(lens_runtime, "_isolated_runtime_user_config_args", lambda: [])
    monkeypatch.setattr(reviewer_runtime.subprocess, "run", run)
    result = reviewer_runtime.run_reviewer_turn(
        slot_dir=tmp_path / "slot", review_root=root, model="gpt-6.3-astra", reasoning_effort="low",
        prompt=build_deslop_prompt(), base=head,
    )
    assert len(prompts) == 2
    assert prompts[1].startswith(reviewer_runtime.SUBMISSION_REMINDER)
    assert result["submissions"] == {"file": []}
    assert result["usage"] == {"output_tokens": 8}


def test_open_code_close_cleans_local_slot_after_provider_failure(tmp_path, monkeypatch):
    root, slot = tmp_path / "repo", tmp_path / "slot"
    root.mkdir()
    slot.mkdir()

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(reviewer_runtime.subprocess, "run", fail)
    with pytest.warns(UserWarning):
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
    with pytest.raises(reviewer_runtime.ReviewerTurnError) as exc:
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
    with pytest.raises(reviewer_runtime.ReviewerTurnError) as exc:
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
        assert f"{command_prefix}file" in kwargs["input"]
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
