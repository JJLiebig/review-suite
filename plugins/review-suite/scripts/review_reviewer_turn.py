"""Run a reviewer turn in a child that the round collector can recover."""

import json
from pathlib import Path
import sys
from uuid import UUID

from review_suite_core.reviewer_runtime import ReviewerTurnError, run_reviewer_turn


def main() -> int:
    request = json.load(sys.stdin)
    for key in ("slot_dir", "review_root"):
        request[key] = Path(request[key])
    request["turn_id"] = UUID(request["turn_id"])
    try:
        result = run_reviewer_turn(**request)
    except ReviewerTurnError as exc:
        result = {**exc.result, "error": str(exc)}
    result["turn_dir"] = str(result["turn_dir"])
    print(json.dumps(result))
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
