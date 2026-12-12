"""Run isolated conversational reviewer turns without changing standalone review."""

from argparse import Namespace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import warnings
from uuid import UUID, uuid4

from .claude_driver import has_claude_subscription, parse_claude_result
from .claude_runtime import CLAUDE_AUTH_ENV, CLAUDE_REVIEW_SYSTEM_PROMPT
from .codex_runtime import effective_execution_cwd, windows_wsl_codex_child_env
from .comments import display_commit_mentions
from .findings_tool import FINAL_PROSE_INSTRUCTION, RESOLVE_RECORDS_DESCRIPTION
from .lens_runtime import (
    TECHNICAL_REVIEW_DEVELOPER_INSTRUCTIONS, _codex_command_prefix,
    _codex_user_config_path, _toml_literal, codex_review_stdin_text,
)
from .opencode_driver import (
    _fetch_export_payload, _opencode_run_command, _parse_event_stream, _usage_from_export, _write_target_patch,
    classify_opencode_error,
)
from .opencode_runtime import (
    OPENCODE_REVIEW_SYSTEM_PROMPT, isolate_opencode_reviewer_env, opencode_reasoning_variant, opencode_review_env,
)
from .patch_identity import git
from .review_backend import split_review_backend_model
from .workflow_state import merge_base, resolve_ref


CODEX_REVIEW_BASE_INSTRUCTIONS = (
    "You are a technical code reviewer, not an implementation agent. "
    "Follow applicable policy, permission restrictions, repository instructions, and the review charter. "
    "Inspect the target diff and relevant source, tests, and repository history with read-only tools. "
    "Use the github_read tool for read-only gh commands when needed. "
    "Do not modify files, commits, configuration, or remote state, or disclose secrets. "
    "Use safe shell quoting and keep sensitive data out of command output. "
    "Report evidence and actionable findings through the requested findings protocol; "
    "when resumed, assess the worker's replies against the original findings and new evidence."
)

SUBMISSION_REMINDER = (
    "Your turn ended without the required submission. Submit your existing result now "
    "without reviewing again; an empty records list is valid when you have nothing to report."
)


class ReviewerTurnError(RuntimeError):
    def __init__(self, message: str, result: dict):
        super().__init__(message)
        self.result = result


def _codex_result(stdout: str) -> dict:
    result = {"error": True}
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # An interrupted process can leave a partial final event.
        match event.get("type"):
            case "thread.started":
                result["session_id"] = event["thread_id"]
            case "turn.completed":
                result.update(error=False, usage=event["usage"])
            case "error":
                result["rollout_error"] = event.get("message")
            case "turn.failed":
                detail = event.get("error") or {}
                result.update(error=True, rollout_error=detail.get("message") or result.get("rollout_error"))
    return result


def read_reviewer_turn_artifacts(turn: Path, model: str, returncode: int | None = None) -> dict:
    backend, model = split_review_backend_model(model)
    result = {
        "turn_dir": str(turn), "submissions": {
            name: json.loads(path.read_text(encoding="utf-8"))
            for name in ("file", "resolve") if (path := turn / f"{name}.json").is_file()
        },
    }
    stdout_path, stderr_path = turn / "stdout.json", turn / "stderr.txt"
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
    stderr = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
    backend_error = None
    try:
        if backend == "codex":
            metadata = _codex_result(stdout)
            if metadata["error"] or returncode:
                result["rollout_error"] = metadata.get("rollout_error")
        elif backend == "claude":
            metadata = parse_claude_result(stdout, model)
            if metadata["model_mismatch"]:
                backend_error = "unavailable"
            elif metadata["error"] or returncode:
                backend_error = classify_opencode_error(
                    returncode=returncode or 1, stderr_text=stderr + " " + metadata["result"],
                )
        else:
            metadata = _parse_event_stream(stdout)
            backend_error = classify_opencode_error(
                returncode=returncode or 0, errors=metadata["errors"], stderr_text=stderr,
            )
    except (ValueError, KeyError, AttributeError):
        metadata = {"error": True}
        if backend == "claude" and returncode:
            backend_error = classify_opencode_error(returncode=returncode, stderr_text=stderr or stdout)
    result.update(
        session_id=metadata.get("session_id"), usage=metadata.get("usage", {}),
        cost_usd=metadata.get("cost_usd"), backend_error=backend_error,
        error=bool(returncode is None or returncode or metadata.get("error") or backend_error),
    )
    return result


def _patch_directory(backend: str, turn: Path) -> Path:
    return turn / "patches" if backend == "claude" else turn


def _launch(backend, model, effort, root, turn, target, session_id, service_tier,
            allow_unsafe_windows_wsl_fallback, scoped_diffs=False):
    server = [sys.executable, str(Path(__file__).with_name("findings_tool.py")), str(turn)]
    env = None
    patch = None
    patch_dir = _patch_directory(backend, turn)
    if backend == "claude":
        patch_dir.mkdir(mode=0o700)
    if backend != "codex" and not scoped_diffs and (not session_id or target.base or target.commit or target.commit_end):
        patch = _write_target_patch(target, root, patch_dir)
    if backend == "codex":
        command = _codex_command_prefix(
            tool_name="review-suite", review_root=root, subcommand="exec",
            model=model, reasoning_effort=effort, service_tier=service_tier,
            allow_unsafe_windows_wsl_fallback=allow_unsafe_windows_wsl_fallback,
            # Windows' unelevated sandbox can't enforce per-path read limits and refuses
            # to start commands under them, so reviewers there use plain read-only.
            sandbox_mode="read-only" if sys.platform == "win32" else None,
        )
        config = {"findings": {
            "command": server[0], "args": server[1:], "required": True,
            "default_tools_approval_mode": "approve",
            "env_vars": ["GH_CONFIG_DIR", "XDG_CONFIG_HOME", "APPDATA", "GH_HOST"],
        }}
        common_dir = Path(os.fsdecode(git(
            root, "rev-parse", "--path-format=absolute", "--git-common-dir",
        ).rstrip(b"\r\n"))).resolve()
        executable = Path(command[0]).resolve()
        filesystem = {":minimal": "read", ":workspace_roots": "read", str(common_dir): "read"}
        filesystem.update(dict.fromkeys(_codex_executable_dirs(executable), "read"))
        permissions = {"reviewer": {"filesystem": filesystem, "network": {"enabled": False}}}
        command += [
            "--json", "--disable", "hooks", "--ignore-rules",
            "--disable", "apps", "--disable", "plugins", "--disable", "memories",
            "--disable", "goals", "--disable", "multi_agent_v2",
            "-c", "agents.enabled=false",
            "-c", "skills.include_instructions=false",
            "-c", "tools.update_plan.enabled=false",
            "-c", 'web_search="disabled"',
        ]
        if sys.platform != "win32":
            command += [
                "-c", 'default_permissions="reviewer"',
                "-c", f"permissions={_toml_literal(permissions)}",
            ]
        command += [
            "-c", f"projects={_toml_literal({str(root): {'trust_level': 'untrusted'}})}",
            "-c", f"mcp_servers={_toml_literal(config)}",
            "-c", f"instructions={_toml_literal(CODEX_REVIEW_BASE_INSTRUCTIONS)}",
            "-c", f"developer_instructions={_toml_literal(TECHNICAL_REVIEW_DEVELOPER_INSTRUCTIONS)}",
        ]
        if session_id:
            command += ["resume", session_id]
        command += ["-"]
        env = windows_wsl_codex_child_env(root, allow_unsafe_windows_wsl_fallback)
    elif backend == "claude":
        env = {key: value for key, value in os.environ.items() if key not in CLAUDE_AUTH_ENV}
        try:
            signed_in = has_claude_subscription("claude", root, env)
        except FileNotFoundError as exc:
            raise _missing_executable(backend, turn) from exc
        if not signed_in:
            raise ReviewerTurnError(
                "Claude Code subscription login is required",
                {"turn_dir": str(turn), "backend_error": "unavailable", "preflight": True},
            )
        config = {"mcpServers": {"findings": {"command": server[0], "args": server[1:]}}}
        settings = {"disableAllHooks": True, "enabledPlugins": {
            "cc-plugin-plugin-authoring@builtin": False, "cc-plugin-verbs@builtin": False,
        }}
        command = [
            "claude", "-p", "--output-format", "json", "--model", model, "--effort", effort,
            "--restricted", "--setting-sources", "", "--disable-slash-commands",
            "--settings", json.dumps(settings), "--add-dir", str(patch_dir),
            "--strict-mcp-config", "--mcp-config", json.dumps(config),
            "--tools", "Read,Glob,Grep", "--allowedTools",
            "Read,Glob,Grep,mcp__findings__file,mcp__findings__resolve,mcp__findings__github_read",
            "--permission-mode", "dontAsk", "--permission-prompts", "none",
            "--append-system-prompt", CLAUDE_REVIEW_SYSTEM_PROMPT,
        ]
        if session_id:
            command += ["--resume", session_id]
    else:
        target.model, target.variant, target.title = model, opencode_reasoning_variant(model, effort), "Review Suite"
        command = _opencode_run_command("opencode", target, patch)
        if session_id:
            command += ["--session", session_id]
        host_env = opencode_review_env(model)
        gh_config = host_env.get("GH_CONFIG_DIR")
        if not gh_config:
            config_home = host_env.get("XDG_CONFIG_HOME")
            app_data = host_env.get("APPDATA") if sys.platform == "win32" else None
            gh_config = str(
                Path(config_home) / "gh" if config_home else
                Path(app_data) / "GitHub CLI" if app_data else Path.home() / ".config" / "gh"
            )
        env = isolate_opencode_reviewer_env(host_env, turn.parent)
        config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
        config.pop("agent")
        actions = ["read", "glob", "grep", "findings_file", "findings_resolve", "findings_github_read"]
        permissions = [{"action": "*", "resource": "*", "effect": "deny"}]
        permissions += [{"action": action, "resource": "*", "effect": "allow"} for action in actions]
        permissions += [
            {"action": "read", "resource": pattern, "effect": effect}
            for pattern, effect in [("*.env", "deny"), ("*.env.*", "deny"), ("*.env.example", "allow")]
        ]
        config["agents"] = {"review-suite": {
            "mode": "primary", "system": OPENCODE_REVIEW_SYSTEM_PROMPT, "permissions": permissions,
        }}
        config["mcp"] = {"servers": {"findings": {
            "type": "local", "command": server, "codemode": False,
            "environment": {"GH_CONFIG_DIR": gh_config},
        }}}
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
    return command, env, patch


def _codex_executable_dirs(executable: Path) -> list[str]:
    binary = "codex.exe" if sys.platform == "win32" else "codex"
    if executable.suffix == ".cmd":
        for scope, name in (("@jjliebig", "codex-plus-plus"), ("@openai", "codex")):
            launcher = executable.parent / "node_modules" / scope / name / "bin" / "codex.js"
            if launcher.is_file():
                return _codex_executable_dirs(launcher.resolve())
    if executable.suffix != ".js":
        return [str(executable.parent)]
    # npm launchers exec a native binary that the sandbox needs for its re-exec.
    package = executable.parent.parent
    from_vendor = package.glob(f"vendor/*/bin/{binary}")
    from_platform_package = package.glob(f"node_modules/@*/*/vendor/*/bin/{binary}")
    return [str(path.resolve().parent) for path in (*from_vendor, *from_platform_package)]


def _global_reviewer_instructions() -> str:
    home = _codex_user_config_path().parent
    for name in ("AGENTS.override.md", "AGENTS.md"):
        path = home / name
        if path.is_file() and (contents := path.read_bytes().decode("utf-8")).strip():
            return f"Global instructions from {path}:\n\n{contents}\n\n"
    return ""


def run_reviewer_turn(
    *, slot_dir: Path, review_root: Path, model: str, reasoning_effort: str, prompt: str,
    base: str | None = None, commit: str | None = None, commit_end: str | None = None,
    session_id: str | None = None, confirmation: dict | None = None,
    service_tier: str | None = None,
    allow_unsafe_windows_wsl_fallback: bool = False,
    turn_id: UUID | None = None,
    patch_delta: dict[str, str] | None = None,
    interaction_diffs: dict[str, list[str]] | None = None,
    submission_reminder: bool = False,
) -> dict:
    """Return provider metadata and independently submitted records for one review turn.

    Confirmation context is trusted ledger state and attribution for apply_confirm_verdicts.
    The caller owns ledger mutation and persistence of returned session IDs.
    """
    model_spec = model
    backend, model = split_review_backend_model(model_spec)
    root = review_root.resolve()
    slot = _reviewer_slot(slot_dir, root)
    if service_tier and backend != "codex":
        raise ValueError("service_tier is only supported by the Codex review backend")
    if confirmation is not None and (
        not session_id or confirmation["reviewer_session_id"] != session_id
    ):
        raise ValueError("Confirmation requires the matching reviewer session")
    turn = slot / (turn_id or uuid4()).hex
    head = resolve_ref(root, commit_end or commit or (confirmation or {}).get("reviewed_head") or "HEAD")
    if commit:
        _, *parents = git(root, "rev-list", "--parents", "-n", "1", head).decode("ascii").split()
        snapshot_base = parents[0] if parents else None
    elif base:
        snapshot_base = resolve_ref(root, base) if commit_end else merge_base(root, base, head)
    else:
        snapshot_base = None
    turn.mkdir(mode=0o700, parents=True)
    snapshot = {"root": str(root), "head": head, "base": snapshot_base}
    if patch_delta is not None:
        snapshot["previous_head"] = patch_delta["reviewed_head"]
    if interaction_diffs:
        flagged_diff = interaction_diffs["Flagged base diff"]
        separator = flagged_diff.index("--")
        snapshot["base_interaction"] = {
            "old_base": flagged_diff[separator - 2],
            "paths": flagged_diff[separator + 1:],
        }
    (turn / "target.json").write_text(json.dumps(snapshot), encoding="utf-8")
    if confirmation is not None:
        (turn / "confirmation.json").write_text(json.dumps(confirmation), encoding="utf-8")
    command, env, patch = _launch(
        backend, model, reasoning_effort, root, turn,
        Namespace(base=base, commit=commit, commit_end=commit_end), session_id, service_tier,
        allow_unsafe_windows_wsl_fallback, bool(interaction_diffs),
    )
    delta = patch_delta or {}
    prompt = display_commit_mentions(
        prompt, base, commit, commit_end, head, snapshot_base,
        delta.get("reviewed_base"), delta.get("reviewed_head"),
        (snapshot.get("base_interaction") or {}).get("old_base"),
    )
    if not session_id:
        prompt = "Read the applicable repository instructions, including AGENTS.md where present.\n\n" + prompt
        if backend != "codex":
            prompt = _global_reviewer_instructions() + prompt
    prefix = {"codex": "mcp__findings__", "claude": "mcp__findings__", "opencode": "findings_"}[backend]
    if confirmation is None:
        prompt += f"\n\nFile through `{prefix}file`."
    else:
        prompt += (
            f"\n\nCall `{prefix}resolve` once with all verdicts. {RESOLVE_RECORDS_DESCRIPTION} "
            f"Use `{prefix}file` if you find new regressions."
        )
    if submission_reminder:
        prompt = SUBMISSION_REMINDER + prompt
    else:
        prompt += f"\nUse seven-character Git commit references in finding text. {FINAL_PROSE_INSTRUCTION}"
        if backend == "codex" and not interaction_diffs and (base or commit or commit_end):
            prompt = codex_review_stdin_text(prompt=prompt, base=base, commit=commit, commit_end=commit_end)
        if patch is not None:
            prompt += f"\n\nTarget patch: {patch}. Read it first."
            if patch_delta is not None:
                old_base = patch_delta["reviewed_base"]
                for label, start, end in (
                    ("Previously reviewed patch", old_base, patch_delta["reviewed_head"]),
                    ("Base changes", old_base, base),
                ):
                    attachment = _write_target_patch(Namespace(base=start, commit=None, commit_end=end), root, patch.parent)
                    prompt += f"\n{label}: {attachment}."
                    if backend == "opencode":
                        command += ["--file", str(attachment)]
        if backend != "codex" and interaction_diffs:
            for index, (label, argv) in enumerate(interaction_diffs.items(), 1):
                attachment = _patch_directory(backend, turn) / f"interaction-{index}.patch"
                attachment.write_bytes(git(root, *argv))
                prompt += f"\n{label} attachment: {attachment}"
                if backend == "opencode":
                    command += ["--file", str(attachment)]
    cwd = effective_execution_cwd(root, allow_unsafe_windows_wsl_fallback) if backend == "codex" else root
    stdout_path, stderr_path = turn / "stdout.json", turn / "stderr.txt"
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        try:
            proc = subprocess.run(
                command, cwd=cwd, env=env, input=prompt, stdout=stdout, stderr=stderr,
                encoding="utf-8", errors="replace", timeout=7200, check=False,
            )
        except FileNotFoundError as exc:
            raise _missing_executable(backend, turn) from exc
    turn_result = read_reviewer_turn_artifacts(turn, model_spec, proc.returncode)
    reported = turn_result["session_id"]
    if backend == "opencode" and reported and (not session_id or reported == session_id):
        exported = _fetch_export_payload(command[0], reported, root, env=env)
        usage, cost = _usage_from_export(exported, latest_turn=True)
        if usage:
            turn_result["usage"] = usage
        if cost is not None:
            turn_result["cost_usd"] = cost
    cause = _first_stderr_error(stderr_path)
    if turn_result.pop("error") or not reported or (session_id and reported != session_id):
        turn_result["session_id"] = session_id or reported
        raise ReviewerTurnError(f"{backend} reviewer turn failed or lost its session{cause}", turn_result)
    required = "resolve" if confirmation is not None else "file"
    if required not in turn_result["submissions"] and not submission_reminder:
        # Some models end a clean review in prose without submitting; ask the same session once.
        try:
            reminded = run_reviewer_turn(
                slot_dir=slot_dir, review_root=review_root, model=model_spec, reasoning_effort=reasoning_effort,
                prompt="", base=base, commit=commit, commit_end=commit_end, session_id=reported,
                confirmation=confirmation, service_tier=service_tier,
                allow_unsafe_windows_wsl_fallback=allow_unsafe_windows_wsl_fallback,
                patch_delta=patch_delta, interaction_diffs=interaction_diffs, submission_reminder=True,
            )
        except ReviewerTurnError as exc:
            _add_turn_spend(exc.result, turn_result)
            raise
        return _add_turn_spend(reminded, turn_result)
    if required not in turn_result["submissions"]:
        turn_result["missing_receipt"] = True
        raise ReviewerTurnError(f"{backend} did not submit required findings {required} records{cause}", turn_result)
    turn_result["turn_dir"] = turn
    return turn_result


def _add_turn_spend(result: dict, earlier: dict) -> dict:
    usage = dict(result.get("usage") or {})
    for key, value in (earlier.get("usage") or {}).items():
        if isinstance(value, (int, float)) and isinstance(usage.get(key, 0), (int, float)):
            usage[key] = usage.get(key, 0) + value
    result["usage"] = usage
    if result.get("cost_usd") is not None and earlier.get("cost_usd") is not None:
        result["cost_usd"] += earlier["cost_usd"]
    return result


def _first_stderr_error(path: Path) -> str:
    # The first launcher error usually names the cause (a sandbox refusal, auth, a missing tool).
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    line = next((line for line in lines if " ERROR " in line or line.startswith("Error")), "")
    message = line.split("error=", 1)[-1].strip()
    return f" (first error: {message[:300]})" if message else ""


def _missing_executable(backend: str, turn: Path) -> ReviewerTurnError:
    return ReviewerTurnError(
        f"The {backend} CLI executable was not found. Install it or correct PATH before retrying.",
        {"turn_dir": str(turn), "backend_error": "adapter", "preflight": True},
    )


def _reviewer_slot(slot_dir: Path, review_root: Path) -> Path:
    slot, root = slot_dir.resolve(), review_root.resolve()
    if slot.is_relative_to(root) or root.is_relative_to(slot):
        raise ValueError("Reviewer slot and repository must be separate directories")
    return slot


def close_reviewer_session(*, slot_dir: Path, review_root: Path, model: str, session_id: str) -> None:
    slot = _reviewer_slot(slot_dir, review_root)
    backend, _ = split_review_backend_model(model)
    try:
        if backend == "opencode":
            env = isolate_opencode_reviewer_env(opencode_review_env(), slot)
            subprocess.run(
                ["opencode", "session", "delete", "--standalone", session_id],
                cwd=review_root, env=env, capture_output=True, check=True, timeout=30,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        warnings.warn(f"Could not delete OpenCode reviewer session {session_id}: {exc}", stacklevel=2)
    finally:
        shutil.rmtree(slot)
