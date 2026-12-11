#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_previous_dont_write_bytecode = sys.dont_write_bytecode
sys.dont_write_bytecode = True

from review_suite_runtime_bootstrap import (
    bootstrap_runtime,
    launcher_script_path,
)

bootstrap_runtime(__file__)
sys.dont_write_bytecode = _previous_dont_write_bytecode

from review_suite_core import (
    AxiArgumentParser,
    effective_base_ref,
    emit_error,
    emit_toon,
    format_command,
    lens_model_config,
    resolve_repo_root,
    resolve_ref,
    validated_linear_review_range,
)
from review_suite_local import ensure_clean_git_worktree
from review_suite_core.config import override_model_config
from review_suite_core.comments import BLOCKING, display_commit_mentions
from review_suite_core.reviewer_runtime import (
    ReviewerTurnError, close_reviewer_session, run_reviewer_turn,
)
from review_suite_core.model_labels import SUPPORTED_REASONING_EFFORTS
from review_suite_core.workflow_state import merge_base

STATIC_CLEANUP_LIMIT = 20
STATIC_CLEANUP_MIN_CONFIDENCE = 90
VULTURE_OUTPUT_RE = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+): (?P<message>.+) "
    r"\((?P<confidence>\d+)% confidence(?:, (?P<size>\d+) lines?)?\)$"
)
DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(?P<path>.+)$")
DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(?P<start>\d+)(?:,(?P<count>\d+))? @@")


@dataclass(frozen=True)
class StaticCleanupSuggestion:
    path: str
    line: int
    message: str
    confidence: int


@dataclass(frozen=True)
class StaticCleanupScan:
    process: subprocess.Popen[str]
    changed_lines: dict[str, set[int]]
    stdout_path: Path
    stderr_path: Path


def build_parser() -> argparse.ArgumentParser:
    parser = AxiArgumentParser(
        description="Review Deslop post-implementation review wrapper."
    )
    parser.add_argument("--cd")
    parser.add_argument("--base", help="Override the detected default branch ref.")
    parser.add_argument("--commit", nargs="+")
    parser.add_argument("--focus")
    parser.add_argument("--review-brief", help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    parser.add_argument(
        "--reasoning", choices=sorted(SUPPORTED_REASONING_EFFORTS), help=argparse.SUPPRESS
    )
    parser.add_argument("--wsl", action="store_true")
    return parser


def _help_command() -> str:
    return format_command(
        [sys.executable, str(launcher_script_path(__file__)), "--help"]
    )


def normalize_commit_spec(
    commit_values: list[str] | None,
) -> tuple[str | None, str | None]:
    if not commit_values:
        return None, None
    if len(commit_values) == 1:
        return commit_values[0], None
    if len(commit_values) == 2:
        return commit_values[0], commit_values[1]
    raise ValueError("--commit accepts one sha or two shas")


def build_prompt(
    *,
    base: str | None = None,
    commit: str | None = None,
    commit_end: str | None = None,
    focus: str | None = None,
    review_brief: str | None = None,
) -> str:
    focus_block = (
        f"\nPay extra attention to this focus area:\n- {focus.strip()}\n"
        if focus
        else ""
    )
    if commit and commit_end:
        target_block = (
            f"Review the commit range `{commit}..{commit_end}` in the current repository.\n"
            "Inspect that range and adjacent touched paths, not the whole branch diff.\n\n"
        )
    elif commit:
        target_block = (
            f"Review commit `{commit}` in the current repository.\n"
            "Inspect that commit and adjacent touched paths, not the whole branch diff.\n\n"
        )
    else:
        target_block = (
            f"Review the current repository changes against base branch `{base}`.\n\n"
        )
    brief = (
        f"Compare the implementation with the frozen review brief:\n<review_brief>\n{review_brief.strip()}\n</review_brief>\n"
        if review_brief else ""
    )
    cleanup = (
        "Is this change over-engineered or carrying garbage or slop? Identify concrete cuts, including entire mechanisms "
        "or simpler ownership, that still meet the brief and preserve required behavior. "
        "Focus on simplification. For each cut, say what goes and what, if anything, takes its place. Skip style-only comments. "
        "For over-validation, name the valid input it rejects from its entry point or the guarantee it duplicates. "
        "Preserve authentication, authorization, idempotency, data-integrity constraints, output encoding, and other security boundaries.\n"
    )
    return (
        "This is a simplification review.\n\n" + target_block + brief + cleanup + focus_block
        + "\nFile P0/P1 only for material drift from the frozen brief or required behavior. "
        "File useful simplification cuts that preserve required behavior as P2/P3."
    )


def _git_output(
    review_root: Path, args: list[str], *, timeout_seconds: int = 20
) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=review_root,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return ""
    if proc.returncode != 0:
        return ""
    return str(proc.stdout or "")


def _git_lines(
    review_root: Path, args: list[str], *, timeout_seconds: int = 20
) -> list[str]:
    return [
        line.strip()
        for line in _git_output(
            review_root, args, timeout_seconds=timeout_seconds
        ).splitlines()
        if line.strip()
    ]


def _changed_python_lines(*, review_root: Path, diff_range: str) -> dict[str, set[int]]:
    diff = _git_output(
        review_root,
        ["diff", "--unified=0", "--find-renames", diff_range, "--", "*.py"],
    )
    changed: dict[str, set[int]] = {}
    current_path: str | None = None
    for line in diff.splitlines():
        file_match = DIFF_FILE_RE.match(line)
        if file_match:
            path = _normalize_repo_path(file_match.group("path"))
            current_path = path if path.endswith(".py") else None
            if current_path:
                changed.setdefault(current_path, set())
            continue
        if not current_path:
            continue
        hunk_match = DIFF_HUNK_RE.match(line)
        if not hunk_match:
            continue
        start = int(hunk_match.group("start"))
        count = int(hunk_match.group("count") or "1")
        if count > 0:
            changed[current_path].update(range(start, start + count))
    return {path: lines for path, lines in changed.items() if lines}


def _normalize_repo_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _module_is_available(command: list[str]) -> bool:
    try:
        proc = subprocess.run(
            [*command, "--version"],
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return False
    return proc.returncode == 0


def _ensure_vulture_command() -> list[str] | None:
    local_command = [sys.executable, "-m", "vulture"]
    if _module_is_available(local_command):
        return local_command
    path_command = shutil.which("vulture")
    if path_command and _module_is_available([path_command]):
        return [path_command]
    return None


def _start_static_cleanup_scan(
    *,
    review_root: Path,
    base: str | None,
    commit: str | None,
    commit_end: str | None,
) -> StaticCleanupScan | None:
    if commit and not commit_end:
        return None
    if commit_end and resolve_ref(review_root, commit_end) != resolve_ref(
        review_root, "HEAD"
    ):
        return None
    diff_range = (
        f"{commit}..{commit_end}" if commit else f"{base}...HEAD" if base else None
    )
    if not diff_range:
        return None
    changed_lines = _changed_python_lines(
        review_root=review_root, diff_range=diff_range
    )
    if not changed_lines:
        return None
    command = _ensure_vulture_command()
    if not command:
        return None
    stdout_handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix="review-deslop-vulture-stdout-",
        suffix=".txt",
        delete=False,
    )
    stderr_handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix="review-deslop-vulture-stderr-",
        suffix=".txt",
        delete=False,
    )
    try:
        process = subprocess.Popen(
            [
                *command,
                *sorted(changed_lines),
                "--min-confidence",
                str(STATIC_CLEANUP_MIN_CONFIDENCE),
            ],
            cwd=review_root,
            text=True,
            stdout=stdout_handle,
            stderr=stderr_handle,
        )
    except OSError, subprocess.SubprocessError:
        stdout_handle.close()
        stderr_handle.close()
        _unlink_quietly(Path(stdout_handle.name))
        _unlink_quietly(Path(stderr_handle.name))
        return None
    finally:
        stdout_handle.close()
        stderr_handle.close()
    return StaticCleanupScan(
        process=process,
        changed_lines=changed_lines,
        stdout_path=Path(stdout_handle.name),
        stderr_path=Path(stderr_handle.name),
    )


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _stop_static_cleanup_scan(scan: StaticCleanupScan) -> None:
    try:
        if scan.process.poll() is None:
            scan.process.terminate()
            try:
                scan.process.wait(timeout=1)
            except OSError, subprocess.TimeoutExpired:
                scan.process.kill()
    finally:
        _unlink_quietly(scan.stdout_path)
        _unlink_quietly(scan.stderr_path)


def _collect_static_cleanup_scan(
    scan: StaticCleanupScan | None,
) -> list[StaticCleanupSuggestion]:
    if not scan:
        return []
    if scan.process.poll() is None:
        _stop_static_cleanup_scan(scan)
        return []
    try:
        scan.process.wait(timeout=1)
        output = "\n".join(
            path.read_text(encoding="utf-8", errors="replace")
            for path in (scan.stdout_path, scan.stderr_path)
            if path.exists()
        )
    except OSError, subprocess.SubprocessError:
        return []
    finally:
        _unlink_quietly(scan.stdout_path)
        _unlink_quietly(scan.stderr_path)
    return _parse_static_cleanup_output(output, scan.changed_lines)


def _parse_static_cleanup_output(
    output: str, changed_lines: dict[str, set[int]]
) -> list[StaticCleanupSuggestion]:
    suggestions: list[StaticCleanupSuggestion] = []
    for line in output.splitlines():
        match = VULTURE_OUTPUT_RE.match(line.strip())
        if not match:
            continue
        path = _normalize_repo_path(match.group("path"))
        line_number = int(match.group("line"))
        if line_number not in changed_lines.get(path, set()):
            continue
        confidence = int(match.group("confidence"))
        message = match.group("message").strip()
        if confidence >= 100 or (
            confidence >= 90 and "unused import" in message.lower()
        ):
            suggestions.append(
                StaticCleanupSuggestion(
                    path=path,
                    line=line_number,
                    message=message,
                    confidence=confidence,
                )
            )
        if len(suggestions) >= STATIC_CLEANUP_LIMIT:
            break
    return suggestions


def _static_cleanup_fix_suggestion(message: str) -> str:
    lowered = message.lower()
    if "unused import" in lowered:
        return "Remove the unused import."
    if "unreachable code" in lowered:
        return "Remove the unreachable code."
    if "unused variable" in lowered:
        return "Remove the unused variable or mark it intentionally unused."
    return "Remove the unused code if it is not required."


def main() -> int:
    parser = build_parser()
    display_commits = ()
    try:
        args = parser.parse_args()
        commit, commit_end = normalize_commit_spec(args.commit)
        display_commits = tuple(ref for ref in (commit, commit_end) if ref)
        if commit and args.base is not None:
            raise ValueError("use either --base or --commit")
        review_root = resolve_repo_root(args.cd)
        model = override_model_config(
            lens_model_config("review-deslop"),
            {"model": args.model, "reasoning": args.reasoning},
        )
        if commit_end:
            validated_linear_review_range(
                review_root, commit, commit_end, label="commit-range deslop review"
            )
        base = None if commit else str(effective_base_ref(review_root, args.base)["base"])
        if base or commit_end:
            ensure_clean_git_worktree(review_root)
        scan = _start_static_cleanup_scan(
            review_root=review_root, base=base, commit=commit, commit_end=commit_end,
        )
        try:
            with tempfile.TemporaryDirectory(prefix="review-deslop-") as directory:
                session = {
                    "slot_dir": Path(directory) / "session",
                    "review_root": review_root,
                    "model": model.model,
                }
                result = run_reviewer_turn(
                    **session,
                    base=merge_base(review_root, base, "HEAD") if base else commit if commit_end else None,
                    commit=None if commit_end else commit,
                    commit_end=commit_end or ("HEAD" if base else None),
                    prompt=build_prompt(
                        base=base, commit=commit, commit_end=commit_end,
                        focus=args.focus, review_brief=args.review_brief,
                    ),
                    reasoning_effort=model.reasoning_effort,
                    service_tier=model.service_tier,
                    allow_unsafe_windows_wsl_fallback=bool(args.wsl),
                )
                if turn_dir := result.get("turn_dir"):
                    target = json.loads((turn_dir / "target.json").read_text(encoding="utf-8"))
                    display_commits = (target["head"], target["base"], *display_commits)
                close_reviewer_session(**session, session_id=result["session_id"])
            findings = result["submissions"]["file"]
            if scan is not None:
                suggestions = _collect_static_cleanup_scan(scan)
                scan = None
                findings += [
                    {
                        "severity": "P2",
                        "path": item.path,
                        "line": item.line,
                        "text": f"{item.message}. {_static_cleanup_fix_suggestion(item.message)}",
                    }
                    for item in suggestions[:STATIC_CLEANUP_LIMIT]
                ]
        finally:
            if scan is not None:
                _stop_static_cleanup_scan(scan)
        emit_toon({
            "status": "findings" if findings else "clean",
            "conformance": "MATERIALLY_DRIFTED" if any(
                item["severity"] in BLOCKING for item in findings
            ) else "CONFORMS",
            "findings": [
                {**item, "text": display_commit_mentions(item["text"], *display_commits)}
                for item in findings
            ],
        })
        return 0
    except (ReviewerTurnError, OSError, subprocess.SubprocessError) as exc:
        return emit_error(display_commit_mentions(str(exc), *display_commits))
    except ValueError as exc:
        return emit_error(display_commit_mentions(str(exc), *display_commits), status="usage_error", help_items=[_help_command()])


if __name__ == "__main__":
    raise SystemExit(main())
