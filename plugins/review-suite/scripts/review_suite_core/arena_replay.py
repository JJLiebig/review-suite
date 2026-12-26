"""Assess historical Arena rows from supplied grades and recorded clean completions."""

from collections import Counter
from typing import Any

from .arena_assessment import validate_assessment


def assess_record(
    record: dict[str, Any], round_payload: dict[str, Any] | None, compromised: set[str],
) -> dict[str, Any]:
    """Return a validated assessment without changing the inputs.

    A supplied assessment is kept as is. Without one, a round proves only which
    reviews completed clean. Exclusions override either.
    """
    variants = [run["variant_id"] for run in record.get("runs") or []]
    if "assessment_v1" in record:
        assessment = record["assessment_v1"]
        validate_assessment(assessment, variants)
    else:
        clean = _clean_variants(record, round_payload)
        assessment = {
            "source": "replay",
            "reviews": {
                variant: {"status": "empty", "false_alarms": 0} if variant in clean
                else {"status": "unknown", "false_alarms": None}
                for variant in variants
            },
            "defects": [],
        }
    if not compromised:
        return assessment

    defects = []
    for defect in assessment["defects"]:
        reviewers = [variant for variant in defect["reviewers"] if variant not in compromised]
        if reviewers:
            defects.append({**defect, "reviewers": reviewers})
    return {
        **assessment,
        "reviews": {
            variant: {**review, "status": "compromised", "false_alarms": None}
            if variant in compromised else review
            for variant, review in assessment["reviews"].items()
        },
        "defects": defects,
    }


def _clean_variants(record: dict[str, Any], round_payload: dict[str, Any] | None) -> set[str]:
    runs = (round_payload or {}).get("runs") or []
    if (
        not runs
        or round_payload.get("round_id") != record.get("round_id")
        or round_payload.get("status") != "completed"
        or Counter(run.get("variant_id") for run in runs) != Counter(run["variant_id"] for run in record["runs"])
    ):
        return set()
    return {run["variant_id"] for run in runs if _completed_clean(run)}


def _completed_clean(run: dict[str, Any]) -> bool:
    if run.get("review_status") not in ("completed", "completed_no_findings") or run.get("grade_blocked"):
        return False
    if "submissions" in run:
        return isinstance(run["submissions"], dict) and run["submissions"].get("file") == []
    # Earlier reviewers ended their prose with an explicit result line.
    return run.get("terminal_command") == "clean"


def validate_provenance(value: object) -> None:
    if not isinstance(value, dict):
        raise ValueError("provenance_v1 must be an object")
    for role in ("implementation", "caller"):
        facts = value.get(role, {})
        if not isinstance(facts, dict) or not all(
            isinstance(facts.get(key, ""), str) for key in ("model", "harness")
        ):
            raise ValueError(f"provenance_v1.{role} must hold a text model or harness")
