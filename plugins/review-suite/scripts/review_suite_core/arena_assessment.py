from collections.abc import Iterable
from typing import Any

SEVERITIES = ("P0", "P1", "P2", "P3")
COMPROMISED_INSTRUCTION = "--compromised REVIEWER: it lacked the brief or other needed context. Leave out its findings."
FINDING_INSTRUCTIONS = """\
Trace each finding and assign it once. Repeat flags as needed and drop unused ones.
--defect P0|P1|P2|P3|unknown=FINDING[,FINDING]: one real reachable defect and every report of it. Judge actual impact, not the proposed priority. Use unknown if impact is unproven.
--false-alarm FINDING[,FINDING]: no real reachable defect.
--unknown FINDING[,FINDING]: validity could not be determined."""


def _filing(run: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Return the findings the reviewer filed, or None without a receipt."""
    filed = (run.get("submissions") or {}).get("file")
    return filed if isinstance(filed, list) else None


def _references(run: dict[str, Any]) -> list[str]:
    return [f"{run['slot']}.{number}" for number in range(1, len(_filing(run) or []) + 1)]


def referenced_runs(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Show Arena findings with the anonymous references that grading accepts."""
    runs = [dict(run) for run in payload.get("runs") or [] if isinstance(run, dict)]
    if payload.get("arena_round"):
        for run in runs:
            if run.get("review_status") == "completed" and _filing(run):
                run["reviewer_output"] = "\n".join(
                    f"{reference} [{finding['severity']}] {finding['path']}:{finding['line']} — {finding['text']}"
                    for reference, finding in zip(_references(run), _filing(run))
                )
    return runs


def assessment_instructions(payload: dict[str, Any]) -> str:
    if any(_filing(run) for run in payload["runs"]):
        return f"{FINDING_INSTRUCTIONS}\n{COMPROMISED_INSTRUCTION}"
    return COMPROMISED_INSTRUCTION


def assessment_placeholders(payload: dict[str, Any]) -> list[str]:
    if not any(_filing(run) for run in payload.get("runs") or []):
        return []
    return [
        "--defect", "SEVERITY=FINDING[,FINDING]",
        "--false-alarm", "FINDING[,FINDING]",
        "--unknown", "FINDING[,FINDING]",
    ]


def missing_context_warning(reviewers: list[str]) -> str:
    return (
        f"{', '.join(dict.fromkeys(reviewers))} lacked the brief or other required context. "
        "Check JJLiebig/review-suite issues for this problem. If none matches, file one sanitized "
        "reproduction without the brief, paths, model names or finding text."
    )


def build_assessment(
    payload: dict[str, Any],
    *,
    defects: list[str] | None = None,
    false_alarms: list[str] | None = None,
    unknown: list[str] | None = None,
    compromised: list[str] | None = None,
) -> dict[str, Any]:
    """Turn the caller's judgments of anonymous findings into assessment_v1."""
    runs = payload["runs"]
    variants = {run["slot"]: run["variant_id"] for run in runs}
    owners = {reference: run["slot"] for run in runs for reference in _references(run)}
    excluded = set(compromised or [])
    if invalid := sorted(excluded - variants.keys()):
        raise ValueError(f"unknown compromised reviewer: {', '.join(invalid)}")
    judged: dict[str, str] = {}

    def assign(group: str, verdict: str) -> list[str]:
        references = [reference.strip() for reference in group.split(",")]
        for reference in references:
            if reference not in owners:
                raise ValueError(f"unknown finding: {reference or '<empty>'}")
            if owners[reference] in excluded:
                raise ValueError(f"{owners[reference]} is compromised. Leave out {reference}")
            if reference in judged:
                raise ValueError(f"finding {reference} is assigned more than once")
            judged[reference] = verdict
        return references

    credited = []
    for entry in defects or []:
        severity, _, group = entry.partition("=")
        if severity not in (*SEVERITIES, "unknown"):
            raise ValueError("--defect requires P0, P1, P2, P3 or unknown before =")
        references = assign(group, "defect")
        credited.append({
            "severity": None if severity == "unknown" else severity,
            # Several reports from one reviewer still earn one catch.
            "reviewers": list(dict.fromkeys(variants[owners[reference]] for reference in references)),
        })
    for group in false_alarms or []:
        assign(group, "false_alarm")
    for group in unknown or []:
        assign(group, "unknown")
    missing = [
        reference for reference, slot in owners.items()
        if slot not in excluded and reference not in judged
    ]
    # Rounds started before assessments existed can finish without any judgments.
    if missing and (judged or excluded or payload.get("assessment_required")):
        raise ValueError(
            f"assign every finding with --defect, --false-alarm or --unknown. Missing: {', '.join(missing)}"
        )

    reviews = {}
    for run in runs:
        verdicts = [judged.get(reference, "unknown") for reference in _references(run)]
        count = verdicts.count("false_alarm")
        if run["slot"] in excluded:
            status, count = "compromised", None
        elif _filing(run) == []:
            status = "empty"
        elif not verdicts or "unknown" in verdicts:
            status, count = "unknown", count or None
        else:
            status = "assessed"
        reviews[run["variant_id"]] = {"status": status, "false_alarms": count}
    return {"source": "caller", "reviews": reviews, "defects": credited}


def validate_assessment(assessment: object, variant_ids: Iterable[str]) -> None:
    """Validate one private assessment against the round's participants."""
    if not isinstance(assessment, dict) or assessment.get("source") not in (
        "caller",
        "replay",
    ):
        raise ValueError("assessment_v1 requires a caller or replay source")
    reviews = assessment.get("reviews")
    if not isinstance(reviews, dict) or reviews.keys() != set(variant_ids):
        raise ValueError("assessment_v1.reviews must cover exactly the round variants")
    for review in reviews.values():
        if not isinstance(review, dict) or review.get("status") not in (
            "assessed",
            "empty",
            "unknown",
            "compromised",
        ):
            raise ValueError("invalid assessment review status")
        count = review.get("false_alarms")
        if "false_alarms" not in review or (
            count is not None and (type(count) is not int or count < 0)
        ):
            raise ValueError("false_alarms must be a nonnegative integer or null")
        if count and review["status"] in ("empty", "compromised"):
            raise ValueError("empty or compromised reviews cannot incur false alarms")

    defects = assessment.get("defects")
    if not isinstance(defects, list):
        raise ValueError("assessment_v1.defects must be an array")
    for defect in defects:
        if not isinstance(defect, dict) or defect.get("severity", "") not in (*SEVERITIES, None):
            raise ValueError("defect severity must be P0 through P3 or null")
        reviewers = defect.get("reviewers")
        if not isinstance(reviewers, list) or not reviewers:
            raise ValueError("a defect requires a nonempty reviewers array")
        seen = set()
        for reviewer in reviewers:
            if not isinstance(reviewer, str) or reviewer not in reviews:
                raise ValueError("unknown defect reviewer")
            if reviewer in seen:
                raise ValueError("duplicate defect reviewer")
            if reviews[reviewer]["status"] in ("empty", "compromised"):
                raise ValueError("cannot credit an empty or compromised review")
            seen.add(reviewer)
