from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from review_suite_core.orchestrator_store import orchestrator_store_lock


@pytest.fixture
def git_commands(monkeypatch):
    calls = []
    popen = subprocess.Popen

    def record(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and command[0] == "git":
            calls.append(command)
        return popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", record)
    return calls


@pytest.fixture
def review_process_lock():
    """Serializes tests that run Review Suite entry points with tests that migrate state.

    State migration waits for every other running review entry point, so these tests
    must not overlap across parallel workers.
    """
    with orchestrator_store_lock(
        state_dir=Path(tempfile.gettempdir()) / "review-suite-tests",
        name="review-processes",
        timeout_seconds=600,
    ):
        yield


# TEMPORARY PROFILING
import collections, time
_SPAWN = collections.defaultdict(lambda: [0, 0.0])
_orig_popen_init = subprocess.Popen.__init__
_orig_wait = subprocess.Popen.wait
_orig_comm = subprocess.Popen.communicate


def _key(args):
    if isinstance(args, (list, tuple)):
        name = Path(str(args[0])).stem.lower()
        if name == "git":
            rest = [str(a) for a in args[1:]]
            while rest and rest[0].startswith("-"):
                rest = rest[2:] if rest[0] in ("-C", "-c") else rest[1:]
            return "git " + (rest[0] if rest else "")
        return name
    return "shell"


def _init(self, args, *a, **k):
    self._k, self._t = _key(args), time.perf_counter()
    _orig_popen_init(self, args, *a, **k)
    _SPAWN[self._k][0] += 1
    _SPAWN[self._k][1] += time.perf_counter() - self._t


def _comm(self, *a, **k):
    t = time.perf_counter()
    try:
        return _orig_comm(self, *a, **k)
    finally:
        _SPAWN[getattr(self, "_k", "?")][1] += time.perf_counter() - t


subprocess.Popen.__init__ = _init
subprocess.Popen.communicate = _comm


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    report.user_properties = [("spawn", {k: list(v) for k, v in _SPAWN.items()})]
    _SPAWN.clear()
    return report


_ROWS = []


def pytest_runtest_logreport(report):
    _ROWS.append((report.nodeid.split("/")[-1], report.when, report.duration, dict(report.user_properties).get("spawn", {})))


def pytest_terminal_summary(terminalreporter):
    w = terminalreporter.write_line
    tests = collections.defaultdict(lambda: [0, 0, 0, 0, 0.0])
    files = collections.defaultdict(lambda: [0, 0.0, 0, 0.0])
    cmds = collections.defaultdict(lambda: [0, 0.0])
    for node, when, dur, sp in _ROWS:
        t = tests[node]
        t[{"setup": 0, "call": 1, "teardown": 2}[when]] += dur
        f = files[node.split("::")[0]]
        f[0] += when == "call"
        f[1] += dur
        for k, (n, s) in sp.items():
            t[3] += n; t[4] += s; f[2] += n; f[3] += s
            cmds[k][0] += n; cmds[k][1] += s
    for k, v in sorted(files.items(), key=lambda x: -x[1][1]):
        w(f"PROF-FILE {k} tests={v[0]} secs={v[1]:.1f} spawns={v[2]} spawnsecs={v[3]:.1f}")
    for k, v in sorted(cmds.items(), key=lambda x: -x[1][1])[:30]:
        w(f"PROF-CMD {k} n={v[0]} secs={v[1]:.1f}")
    for k, v in sorted(tests.items(), key=lambda x: -sum(x[1][:3]))[:220]:
        w(f"PROF-TEST {k} setup={v[0]:.2f} call={v[1]:.2f} td={v[2]:.2f} spawns={v[3]} spawnsecs={v[4]:.2f}")
