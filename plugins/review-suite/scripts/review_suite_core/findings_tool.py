"""Turn-scoped stdio MCP server for reviewer submissions."""

import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from review_suite_core.comments import add_round_comments, apply_confirm_verdicts, new_ledger


def submit(turn: Path, name: str, records: list, confirmation: dict | None) -> str:
    if name == "file":
        add_round_comments(
            new_ledger(), records, round_id="", step="", reviewer_slot="",
            reviewer_session_id="", reviewed_head="",
        )
    elif name == "resolve" and confirmation is not None:
        apply_confirm_verdicts(**confirmation, verdicts=records)
    else:
        raise ValueError("Tool is unavailable for this turn")

    handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=turn, delete=False)
    pending = Path(handle.name)
    try:
        with handle:
            json.dump(records, handle)
        os.link(pending, turn / f"{name}.json")
    except FileExistsError:
        raise ValueError("This tool already accepted a submission for this turn") from None
    finally:
        pending.unlink()
    return f"Accepted {len(records)} records"


def respond(turn: Path, request: dict) -> dict:
    method = request["method"]
    params = request.get("params", {})
    if method == "initialize":
        return {
            "protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
            "serverInfo": {"name": "findings", "version": "1"},
        }
    if method == "ping":
        return {}
    context = turn / "confirmation.json"
    if method == "tools/list":
        tools = {
            "file": "File findings [{severity,path,line,text}]. Submit [] if clean.",
        }
        if context.exists():
            tools["resolve"] = "Resolve findings: [id, addressed], [id, withdraw], or [id, maintain, reason]."
        return {"tools": [
            {
                "name": name, "description": description,
                "inputSchema": {
                    "type": "object", "required": ["records"],
                    "properties": {"records": {"type": "array", "items": {}}},
                },
            }
            for name, description in tools.items()
        ]}
    if method == "tools/call":
        try:
            confirmation = json.loads(context.read_text(encoding="utf-8")) if context.exists() else None
            result = submit(turn, params["name"], params["arguments"]["records"], confirmation)
            return {"content": [{"type": "text", "text": result}]}
        except (KeyError, ValueError) as exc:
            return {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
    raise ValueError("Method not found")


def serve(turn: Path) -> None:
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        response = {"jsonrpc": "2.0", "id": request["id"]}
        try:
            response["result"] = respond(turn, request)
        except ValueError as exc:
            response["error"] = {"code": -32601, "message": str(exc)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
