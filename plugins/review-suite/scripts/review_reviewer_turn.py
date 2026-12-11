"""Run a reviewer turn in a child that the round collector can recover."""

import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic
from uuid import UUID

from review_suite_core.reviewer_runtime import ReviewerTurnError, run_reviewer_turn
from review_suite_core.workflow_state import _atomic_write_json


def claim_confirmation(turn: Path) -> bool:
    # Publish the claim and PID together, before starting the provider. A
    # resumed caller may launch another child before the first child claims.
    with tempfile.NamedTemporaryFile(dir=turn.parent, delete=False) as claim:
        claim.write(str(os.getpid()).encode())
    try:
        os.link(claim.name, turn.with_suffix(".pid"))
    except FileExistsError:
        return False
    finally:
        Path(claim.name).unlink()
    return True


def main() -> int:
    request = json.load(sys.stdin)
    for key in ("slot_dir", "review_root"):
        request[key] = Path(request[key])
    request["turn_id"] = UUID(request["turn_id"])
    turn = request["slot_dir"] / request["turn_id"].hex
    confirming = request.get("confirmation") is not None
    if confirming and not claim_confirmation(turn):
        return 0
    started = monotonic()
    try:
        result = run_reviewer_turn(**request)
    except ReviewerTurnError as exc:
        result = {**exc.result, "error": str(exc)}
    result["turn_dir"] = str(result["turn_dir"])
    if confirming:
        result["elapsed_seconds"] = monotonic() - started
        _atomic_write_json(turn / "result.json", result)
    print(json.dumps(result))
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
