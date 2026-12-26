#!/usr/bin/env python3
"""Regrade a private copy of the Arena history into a new directory."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from review_suite_core.arena_lifecycle import RETIREMENTS_FILENAME, retirement_state_dir
from review_suite_core.arena_replay import assess_record, validate_provenance
from review_suite_core.axi_output import AxiArgumentParser, emit_error, emit_toon
from review_suite_local import (
    OPERATIONAL_STATE_FILENAME,
    ORCHESTRATOR_ROUND_STATE_DIR,
    RUN_LOG_FILENAME,
    SUMMARY_FILENAME,
    aggregate_records,
    default_roster_path,
    load_operational_state,
    load_roster,
    write_json,
    write_jsonl,
)


def _read_rows(path: Path, label: str) -> list[tuple[int, dict[str, Any]]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OSError(f"cannot read {label}: {exc.strerror}") from exc
    rows = []
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{label} line {number} is not valid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{label} line {number} must be an object")
        rows.append((number, row))
    return rows


def _read_exclusions(path: Path, records: list[dict[str, Any]]) -> dict[str, set[str]]:
    known = {
        (record.get("round_id"), run["variant_id"])
        for record in records for run in record.get("runs") or []
    }
    excluded: dict[str, set[str]] = defaultdict(set)
    unmatched = []
    for number, row in _read_rows(path, "--compromised"):
        round_id, variant_id = row.get("round_id"), row.get("variant_id")
        if not isinstance(round_id, str) or not isinstance(variant_id, str):
            raise ValueError(f"--compromised line {number} requires a text round_id and variant_id")
        if (round_id, variant_id) in known:
            excluded[round_id].add(variant_id)
        else:
            unmatched.append(str(number))
    if unmatched:
        raise ValueError(f"--compromised lines match no recorded review: {', '.join(unmatched)}")
    return excluded


def _require_copied(state_dir: Path) -> None:
    root = state_dir.resolve()
    for path in (
        state_dir / RUN_LOG_FILENAME,
        state_dir / OPERATIONAL_STATE_FILENAME,
        retirement_state_dir(state_dir) / RETIREMENTS_FILENAME,
        *_round_directories(state_dir),
    ):
        if not path.resolve().is_relative_to(root):
            raise ValueError(
                f"{path.name} is outside --state-dir; pass the top directory of a full copy without links"
            )


def _round_directories(state_dir: Path) -> list[Path]:
    return [state_dir / "rounds", state_dir / ORCHESTRATOR_ROUND_STATE_DIR / "rounds"]


class _Rounds:
    """Original round files inside the copy. Recorded IDs and links never lead outside it."""

    def __init__(self, state_dir: Path) -> None:
        self._root = state_dir.resolve()
        self._paths: dict[str, Path] = {}
        for directory in _round_directories(state_dir):
            for path in directory.glob("*.json"):
                self._paths.setdefault(path.stem, path)

    def load(self, round_id: Any) -> dict[str, Any] | None:
        path = self._paths.get(round_id) if isinstance(round_id, str) else None
        if path is None or not path.resolve().is_relative_to(self._root):
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return None  # A damaged round proves nothing, so its reviews stay unknown.
        return payload if isinstance(payload, dict) else None


def regrade(state_dir: Path, output_dir: Path, compromised: Path | None = None) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError("--output-dir must not exist yet")
    _require_copied(state_dir)
    rows = _read_rows(state_dir / RUN_LOG_FILENAME, RUN_LOG_FILENAME)
    records = [record for _, record in rows]
    excluded = _read_exclusions(compromised, records) if compromised else {}
    rounds = _Rounds(state_dir)
    statuses = Counter(dict.fromkeys(("assessed", "empty", "unknown", "compromised"), 0))
    supplied = missing_rounds = defects = 0
    regraded = []
    missing_context = set()
    for number, record in rows:
        round_payload = None
        if "assessment_v1" in record:
            supplied += 1
        else:
            round_payload = rounds.load(record.get("round_id"))
            missing_rounds += round_payload is None
        try:
            if "provenance_v1" in record:
                validate_provenance(record["provenance_v1"])
            assessment = assess_record(record, round_payload, excluded.get(record.get("round_id"), set()))
        except ValueError as exc:
            raise ValueError(f"{RUN_LOG_FILENAME} line {number}: {exc}") from exc
        statuses.update(review["status"] for review in assessment["reviews"].values())
        missing_context.update(
            (record.get("round_id"), variant)
            for variant, review in assessment["reviews"].items() if review["status"] == "compromised"
        )
        defects += len(assessment["defects"])
        regraded.append({**record, "assessment_v1": assessment})

    # The underlying messages can name reviewers or paths.
    try:
        roster = load_roster(default_roster_path(), state_dir=state_dir, persist_retirements=False)
        operational_state = load_operational_state(state_dir / OPERATIONAL_STATE_FILENAME)
    except ValueError as exc:
        raise ValueError(f"{RETIREMENTS_FILENAME} or {OPERATIONAL_STATE_FILENAME} is invalid") from exc
    try:
        summary = aggregate_records(roster=roster, records=regraded, operational_state=operational_state)
    except ValueError as exc:
        raise ValueError(f"{RUN_LOG_FILENAME} has a placement that does not match its reviews") from exc
    output_dir.mkdir(mode=0o700)
    write_jsonl(output_dir / RUN_LOG_FILENAME, regraded)
    write_json(output_dir / SUMMARY_FILENAME, summary)

    result: dict[str, Any] = {
        "status": "ok",
        "rows": len(rows),
        "supplied_assessments": supplied,
        "rows_without_round": missing_rounds,
        "defects": defects,
        "reviews": dict(statuses),
    }
    if missing_context:
        result["warning"] = (
            f"{len(missing_context)} review(s) excluded because required context was confirmed missing. "
            "Check JJLiebig/review-suite issues for a matching report and file one sanitized "
            "reproduction if none exists."
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = AxiArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True, help="private copy of the Review Suite state")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for runs.jsonl and summary.json")
    parser.add_argument(
        "--compromised", type=Path,
        help="JSON Lines file of round_id and variant_id pairs reviewed without required context",
    )
    try:
        args = parser.parse_args(argv)
        emit_toon(regrade(args.state_dir, args.output_dir, args.compromised))
    except ValueError as exc:
        return emit_error(str(exc), status="usage_error")
    except OSError as exc:
        return emit_error(exc.strerror or str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
