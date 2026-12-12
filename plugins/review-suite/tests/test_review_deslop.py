from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import review_deslop
from review_suite_core.config import LensModelConfig



def test_static_cleanup_parser_keeps_high_confidence_touched_items() -> None:
    output = "\n".join(
        [
            "app.py:1: unused import 'os' (90% confidence)",
            "app.py:9: unreachable code after 'return' (100% confidence)",
            "app.py:12: unused function 'helper' (60% confidence, 2 lines)",
            "app.py:20: unused import 'json' (90% confidence)",
            "other.py:2: unused import 'sys' (90% confidence)",
        ]
    )

    suggestions = review_deslop._parse_static_cleanup_output(
        output, {"app.py": {1, 9, 12}}
    )

    assert suggestions == [
        review_deslop.StaticCleanupSuggestion("app.py", 1, "unused import 'os'", 90),
        review_deslop.StaticCleanupSuggestion(
            "app.py", 9, "unreachable code after 'return'", 100
        ),
    ]


def test_normalize_repo_path_preserves_dot_prefixed_paths() -> None:
    assert (
        review_deslop._normalize_repo_path("./.github/scripts/check.py")
        == ".github/scripts/check.py"
    )
    assert (
        review_deslop._normalize_repo_path(".github\\scripts\\check.py")
        == ".github/scripts/check.py"
    )


def test_static_cleanup_scan_skips_single_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        review_deslop.subprocess,
        "Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("commit mode must not scan the worktree")
        ),
    )

    assert (
        review_deslop._start_static_cleanup_scan(
            review_root=tmp_path, base=None, commit="abc123", commit_end=None
        )
        is None
    )


def test_static_cleanup_scan_only_uses_current_head_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    diff_ranges: list[str] = []
    current_head = ["head789"]
    monkeypatch.setattr(
        review_deslop,
        "resolve_ref",
        lambda repo, ref: current_head[0] if ref == "HEAD" else ref,
    )
    monkeypatch.setattr(
        review_deslop,
        "_changed_python_lines",
        lambda **kwargs: diff_ranges.append(kwargs["diff_range"]) or {},
    )

    assert (
        review_deslop._start_static_cleanup_scan(
            review_root=tmp_path, base=None, commit="abc123", commit_end="def456"
        )
        is None
    )
    assert diff_ranges == []

    current_head[0] = "def456"
    assert (
        review_deslop._start_static_cleanup_scan(
            review_root=tmp_path, base=None, commit="abc123", commit_end="def456"
        )
        is None
    )
    assert diff_ranges == ["abc123..def456"]


def test_static_cleanup_scan_skip_without_changed_python(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    diff_ranges: list[str] = []
    monkeypatch.setattr(
        review_deslop,
        "_changed_python_lines",
        lambda **kwargs: diff_ranges.append(kwargs["diff_range"]) or {},
    )
    monkeypatch.setattr(
        review_deslop.subprocess,
        "Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("non-python diffs must not scan")
        ),
    )

    assert (
        review_deslop._start_static_cleanup_scan(
            review_root=tmp_path, base="origin/main", commit=None, commit_end=None
        )
        is None
    )
    assert diff_ranges == ["origin/main...HEAD"]


def test_static_cleanup_scan_starts_with_exact_tracked_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        review_deslop, "_ensure_vulture_command", lambda: ["python", "-m", "vulture"]
    )
    monkeypatch.setattr(
        review_deslop, "_changed_python_lines", lambda **kwargs: {"pkg/app.py": {1}}
    )

    class FakeProcess:
        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["cwd"] = kwargs["cwd"]
        captured["stdout"] = kwargs["stdout"]
        captured["stderr"] = kwargs["stderr"]
        kwargs["stdout"].write("pkg/app.py:1: unused import 'os' (90% confidence)\n")
        kwargs["stdout"].flush()
        return FakeProcess()

    monkeypatch.setattr(review_deslop.subprocess, "Popen", fake_popen)

    scan = review_deslop._start_static_cleanup_scan(
        review_root=tmp_path, base="origin/main", commit=None, commit_end=None
    )

    assert scan is not None
    assert captured["cwd"] == tmp_path
    assert captured["command"] == [
        "python",
        "-m",
        "vulture",
        "pkg/app.py",
        "--min-confidence",
        "90",
    ]
    assert captured["stdout"] != subprocess.PIPE
    assert captured["stderr"] != subprocess.PIPE
    assert review_deslop._collect_static_cleanup_scan(scan) == [
        review_deslop.StaticCleanupSuggestion("pkg/app.py", 1, "unused import 'os'", 90)
    ]
    assert not scan.stdout_path.exists()
    assert not scan.stderr_path.exists()


def test_static_cleanup_collect_does_not_wait_for_running_scan(tmp_path: Path) -> None:
    class FakeProcess:
        stopped = False

        def poll(self):
            return None

        def terminate(self):
            self.stopped = True

        def wait(self, timeout):
            return 0

        def kill(self):
            raise AssertionError("terminated process should not be killed")

    process = FakeProcess()
    stdout_path = tmp_path / "stdout.txt"
    stderr_path = tmp_path / "stderr.txt"
    stdout_path.write_text("", encoding="utf-8")
    stderr_path.write_text("", encoding="utf-8")

    suggestions = review_deslop._collect_static_cleanup_scan(
        review_deslop.StaticCleanupScan(
            process=process,
            changed_lines={"app.py": {1}},
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
    )

    assert suggestions == []
    assert process.stopped is True
    assert not stdout_path.exists()
    assert not stderr_path.exists()


def test_standalone_emits_receipt_and_static_finding_records(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["review_deslop.py", "--cd", str(tmp_path), "--review-brief", "Preserve behavior"])
    monkeypatch.setattr(review_deslop, "resolve_repo_root", lambda _: tmp_path)
    monkeypatch.setattr(review_deslop, "effective_base_ref", lambda *_: {"base": "main"})
    monkeypatch.setattr(review_deslop, "ensure_clean_git_worktree", lambda _: None)
    monkeypatch.setattr(review_deslop, "merge_base", lambda *_: "merge-base")
    monkeypatch.setattr(review_deslop, "lens_model_config", lambda _: LensModelConfig("gpt-6.2-sol", "medium"))
    monkeypatch.setattr(review_deslop, "_start_static_cleanup_scan", lambda **_: object())
    monkeypatch.setattr(review_deslop, "_collect_static_cleanup_scan", lambda _: [
        review_deslop.StaticCleanupSuggestion("app.py", 2, "unused variable", 100),
    ])
    drift = {"severity": "P1", "path": "app.py", "line": 1, "text": "Required behavior was removed"}
    calls = []
    monkeypatch.setattr(review_deslop, "run_reviewer_turn", lambda **kwargs: (
        calls.append(kwargs) or {"submissions": {"file": [drift]}, "session_id": "session"}
    ))
    monkeypatch.setattr(review_deslop, "close_reviewer_session", lambda **_: None)
    output = []
    monkeypatch.setattr(review_deslop, "emit_toon", output.append)
    assert review_deslop.main() == 0
    assert calls[0]["base"] == "merge-base"
    assert calls[0]["commit_end"] == "HEAD"
    assert "`main`" not in calls[0]["prompt"]
    assert "Preserve behavior" in calls[0]["prompt"]
    assert output[0]["conformance"] == "MATERIALLY_DRIFTED"
    assert output[0]["findings"] == [drift, {
        "severity": "P2", "path": "app.py", "line": 2,
        "text": "unused variable. Remove the unused variable or mark it intentionally unused.",
    }]
