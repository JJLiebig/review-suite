"""Run a reviewer turn in a child that the round collector can recover."""

import json
from pathlib import Path
import sys

from review_suite_core.reviewer_runtime import ReviewerTurnError, run_reviewer_turn


def main() -> int:
    request = json.load(sys.stdin)
    for key in ("slot_dir", "review_root"):
        request[key] = Path(request[key])
    try:
        result = run_reviewer_turn(**request)
    except ReviewerTurnError as exc:
        print(json.dumps({
            "error": str(exc), "session_id": exc.session_id, "turn_dir": str(exc.turn_dir),
        }))
        return 1
    result["turn_dir"] = str(result["turn_dir"])
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
