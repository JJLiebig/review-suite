import json
from pathlib import Path

import pytest

import regrade_arena
from review_suite_local import aggregate_records, default_roster_path, load_operational_state, load_roster

A, B, C = "gpt-a", "gpt-b", "gpt-c"
UNKNOWN = {"status": "unknown", "false_alarms": None}
EMPTY = {"status": "empty", "false_alarms": 0}
COMPROMISED = {"status": "compromised", "false_alarms": None}


def row(round_id, groups, **extra):
    return {
        "recorded_at": "2026-01-01T00:00:00Z", "round_id": round_id, "task_class": "deep_review",
        "task_id": round_id, "selection_mode": "configured", "rating_pool_id": "pool",
        "placement_v1": {"groups": groups, "basis": "more_valid_findings"},
        "runs": [
            {"variant_id": v, "elapsed_seconds": 1.5, "usage": {}, "cost_usd": 0.25, "legacy_note": "keep"}
            for group in groups for v in group
        ],
        **extra,
    }


def completed(variant, **evidence):
    return {"variant_id": variant, "review_status": "completed", "grade_blocked": False, **evidence}


def snapshot(root: Path):
    return {path.relative_to(root): path.read_bytes() if path.is_file() else None for path in root.rglob("*")}


def write_lines(path, rows):
    path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")


@pytest.fixture
def copy(tmp_path):
    state = tmp_path / "copy"
    nested = state / "orchestrator" / "review-rounds" / "rounds"
    nested.mkdir(parents=True)
    (state / "rounds").mkdir()
    supplied = {
        "source": "caller",
        "reviews": {
            A: {"status": "assessed", "false_alarms": 2},
            B: {"status": "assessed", "false_alarms": 0},
            C: EMPTY,
        },
        "defects": [
            {"severity": "P1", "reviewers": [A, B]},
            {"severity": "P3", "reviewers": [A]},
            {"severity": None, "reviewers": [B]},
        ],
    }
    provenance = {"implementation": {"model": "model-no-longer-in-roster"}, "caller": {"harness": "codex"}}
    rows = [
        row("graded", [[A], [B], [C]], assessment_v1=supplied, provenance_v1=provenance),
        row("filed", [[C], [B], [A]]),
        row("prose", [[B], [A], [C]]),
        row("prose", [[A], [B], [C]]),
        row("../outside", [[A], [B]]),
        row("mismatched", [[A], [B]]),
        row("absent", [[A], [B]]),
    ]
    write_lines(state / "runs.jsonl", rows)
    clean = [completed(v, submissions={"file": []}) for v in (A, B)]
    rounds = {
        nested / "filed.json": [
            completed(A, submissions={"file": []}, stdout_path=str(tmp_path / "never-read")),
            completed(B, submissions={"file": [{"severity": "P0", "text": "Private finding"}]}),
            completed(C, submissions=[], terminal_command="clean"),
        ],
        state / "rounds" / "prose.json": [
            completed(A, terminal_command="clean"),
            completed(B, terminal_command="findings"),
            completed(C, terminal_command="clean") | {"grade_blocked": True},
        ],
        state / "outside.json": clean,
        state / "rounds" / "mismatched.json": [clean[0], {"review_status": "completed"}],
    }
    for path, runs in rounds.items():
        round_id = "../outside" if path.stem == "outside" else path.stem
        path.write_text(json.dumps({"round_id": round_id, "status": "completed", "runs": runs}), encoding="utf-8")
    return state, rows


def run(state, output, *extra):
    return regrade_arena.main(["--state-dir", str(state), "--output-dir", str(output), *map(str, extra)])


def output_rows(output):
    return [json.loads(line) for line in (output / "runs.jsonl").read_text(encoding="utf-8").splitlines()]


def test_replay_keeps_supplied_grades_and_only_adds_recorded_clean_completions(copy, tmp_path, capsys):
    state, rows = copy
    before = snapshot(state)

    assert run(state, tmp_path / "first") == run(state, tmp_path / "second") == 0

    assert snapshot(state) == before
    result = output_rows(tmp_path / "first")
    assert result[0] == rows[0]
    assert [{k: v for k, v in item.items() if k != "assessment_v1"} for item in result[1:]] == rows[1:]
    assert [item["assessment_v1"] for item in result[1:]] == [
        {"source": "replay", "reviews": reviews, "defects": []}
        for reviews in (
            {A: EMPTY, B: UNKNOWN, C: UNKNOWN},
            {A: EMPTY, B: UNKNOWN, C: UNKNOWN},
            {A: EMPTY, B: UNKNOWN, C: UNKNOWN},
            *[{A: UNKNOWN, B: UNKNOWN}] * 3,
        )
    ]
    assert (tmp_path / "first/runs.jsonl").read_bytes() == (tmp_path / "second/runs.jsonl").read_bytes()
    first, second = (json.loads((tmp_path / name / "summary.json").read_text()) for name in ("first", "second"))
    original = aggregate_records(
        load_roster(default_roster_path()), rows, load_operational_state(state / "absent.json"),
    )
    for summary in (first, second, original):
        summary.pop("generated_at")
    assert first == second

    def ratings(summary):
        return [
            (r["variant_id"], r["elo"], r["sample_count"], r["wtl"])
            for r in summary["task_classes"]["deep_review"]["leaderboard"]
        ]

    assert ratings(first) == ratings(original)
    output = capsys.readouterr().out
    assert "warning" not in output
    assert "Private finding" not in output and A not in output


def test_exclusions_remove_credit_and_blame_and_warn_once(copy, tmp_path, capsys):
    state, rows = copy
    exclusions = tmp_path / "compromised.jsonl"
    write_lines(exclusions, [
        {"round_id": "graded", "variant_id": A}, {"round_id": "graded", "variant_id": A},
        {"round_id": "prose", "variant_id": A},
    ])
    before = snapshot(state)

    assert run(state, tmp_path / "out", "--compromised", exclusions) == 0

    assert snapshot(state) == before
    result = output_rows(tmp_path / "out")
    supplied = rows[0]["assessment_v1"]
    assert result[0]["assessment_v1"] == {
        "source": "caller",
        "reviews": supplied["reviews"] | {A: COMPROMISED},
        "defects": [{"severity": "P1", "reviewers": [B]}, {"severity": None, "reviewers": [B]}],
    }
    assert [item["assessment_v1"]["reviews"][A] for item in result[1:4]] == [EMPTY, COMPROMISED, COMPROMISED]
    output = capsys.readouterr().out
    assert output.count("JJLiebig/review-suite issues") == 1
    assert "2 review(s) excluded" in output
    assert A not in output and "prose" not in output


def test_supplied_exclusions_warn_without_a_file_and_count_once_with_one(copy, tmp_path, capsys):
    state, rows = copy
    rows[0]["assessment_v1"]["reviews"][C] = COMPROMISED
    write_lines(state / "runs.jsonl", rows)
    exclusions = tmp_path / "compromised.jsonl"
    write_lines(exclusions, [{"round_id": "graded", "variant_id": v} for v in (A, C)])

    assert run(state, tmp_path / "supplied") == 0
    assert "1 review(s) excluded" in capsys.readouterr().out
    assert run(state, tmp_path / "both", "--compromised", exclusions) == 0
    assert "2 review(s) excluded" in capsys.readouterr().out


@pytest.mark.parametrize("linked", ["runs.jsonl", "arena_retirements.json", "rounds"])
def test_state_outside_the_copy_is_refused(copy, tmp_path, capsys, linked):
    state, _ = copy
    outside = tmp_path / "live" / linked
    outside.parent.mkdir()
    if (state / linked).exists():
        (state / linked).rename(outside)
    else:
        outside.write_text("{}", encoding="utf-8")
    try:
        (state / linked).symlink_to(outside, target_is_directory=outside.is_dir())
    except OSError:
        pytest.skip("links are unavailable")

    assert run(state, tmp_path / "out") == 2

    assert not (tmp_path / "out").exists()
    assert f"{linked} is outside --state-dir" in capsys.readouterr().out


@pytest.mark.parametrize("problem", [
    "unmatched exclusion", "invalid grade", "invalid provenance", "invalid placement", "missing history",
    "existing output",
])
def test_invalid_input_writes_nothing(copy, tmp_path, capsys, problem):
    state, rows = copy
    output, extra = tmp_path / "out", []
    if problem == "unmatched exclusion":
        exclusions = tmp_path / "compromised.jsonl"
        write_lines(exclusions, [{"round_id": "graded", "variant_id": A}, {"round_id": "absent", "variant_id": C}])
        extra = ["--compromised", exclusions]
    elif problem == "invalid grade":
        rows[0]["assessment_v1"]["defects"][0]["reviewers"] = [C]
        write_lines(state / "runs.jsonl", rows)
    elif problem == "invalid provenance":
        rows[0]["provenance_v1"]["caller"] = "codex"
        write_lines(state / "runs.jsonl", rows)
    elif problem == "invalid placement":
        rows[0]["placement_v1"]["groups"] = [[A], [B]]
        write_lines(state / "runs.jsonl", rows)
    elif problem == "missing history":
        (state / "runs.jsonl").unlink()
    else:
        output = state
    before = snapshot(tmp_path)

    assert run(state, output, *extra) == (1 if problem == "missing history" else 2)

    assert snapshot(tmp_path) == before
    expected = {
        "unmatched exclusion": "lines match no recorded review: 2",
        "invalid placement": "placement that does not match",
        "missing history": "cannot read runs.jsonl",
        "existing output": "must not exist",
    }.get(problem, "runs.jsonl line 1")
    message = capsys.readouterr().out
    assert expected in message
    assert str(tmp_path) not in message and "gpt-" not in message
