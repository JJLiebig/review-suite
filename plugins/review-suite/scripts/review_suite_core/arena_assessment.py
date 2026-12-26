from collections.abc import Iterable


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
        if not isinstance(defect, dict) or defect.get("severity", "") not in (
            "P0",
            "P1",
            "P2",
            "P3",
            None,
        ):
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
