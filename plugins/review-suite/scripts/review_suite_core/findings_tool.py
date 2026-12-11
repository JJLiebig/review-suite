"""Turn-scoped stdio MCP server for reviewer submissions."""

import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from review_suite_core.comments import add_round_comments, apply_confirm_verdicts, new_ledger
from review_suite_core.patch_identity import git


RESOLVE_RECORDS_DESCRIPTION = (
    'Pass one tuple per pending finding in `records`. '
    'For finding #7, use the integer 7. '
    'Use `[[7, "addressed"]]` for a verified fix, `[[7, "withdraw"]]` to agree with a rejection, '
    'or `[[7, "maintain", "reason"]]` to uphold the finding.'
)
FILE_RECORD_SCHEMA = {
    "type": "object",
    "properties": {
        "severity": {"type": "string", "enum": ["P0", "P1", "P2", "P3"]},
        "path": {"type": "string", "description": "File path for the finding."},
        "line": {"type": "integer", "minimum": 1, "description": "One-based line number."},
        "text": {"type": "string", "description": "Finding and supporting evidence."},
    },
    "required": ["severity", "path", "line", "text"],
}
FILE_RETRY = "Correct the records and call file again with the full array."
RESOLVE_RECORD_SCHEMA = {
    "type": "array",
    "items": {},
    "minItems": 2,
    "maxItems": 3,
}


def _blob_at(root: Path, revision: str, path: str) -> str | None:
    entry = git(
        root, "--literal-pathspecs", "ls-tree", "--full-tree",
        "--format=%(objecttype) %(objectname)", revision, "--", path,
    ).strip()
    if entry.startswith(b"blob "):
        return entry.split()[1].decode("ascii")
    return None


def _validate_locations(turn: Path, records: list, items: list) -> list:
    if not records:
        return records
    target = json.loads((turn / "target.json").read_text(encoding="utf-8"))
    root = Path(target["root"])
    line_counts = {}
    canonical = []
    for record, item in zip(records, items):
        submitted = item["path"]
        path = Path(os.path.abspath(root / submitted))
        if "\0" in submitted or path == root or not path.is_relative_to(root):
            raise ValueError(f"Path {submitted!r} must identify a file inside the reviewed repository. {FILE_RETRY}")
        relative = path.relative_to(root).as_posix()
        if relative not in line_counts:
            blob = _blob_at(root, target["head"], relative)
            if blob is None and target["base"]:
                blob = _blob_at(root, target["base"], relative)
            if blob is None and (previous_head := target.get("previous_head")):
                blob = _blob_at(root, previous_head, relative)
            # A flagged base change may itself have deleted the file before the PR diff starts.
            interaction = target.get("base_interaction")
            if blob is None and interaction and relative in interaction["paths"]:
                blob = _blob_at(root, interaction["old_base"], relative)
            if blob is None:
                raise ValueError(f"Path {relative!r} has no file in the reviewed snapshot. {FILE_RETRY}")
            content = git(root, "cat-file", "blob", blob)
            line_counts[relative] = content.count(b"\n") + bool(content and not content.endswith(b"\n"))
        count = line_counts[relative]
        if item["line"] > count:
            valid_lines = f"valid lines are 1–{count}" if count else "the file is empty"
            raise ValueError(f"Line {item['line']} for {relative!r} is out of range ({valid_lines}). {FILE_RETRY}")
        canonical.append({**record, "path": relative})
    return canonical


def submit(turn: Path, name: str, records: list, confirmation: dict | None) -> str:
    if name == "file":
        ledger = new_ledger()
        try:
            add_round_comments(
                ledger, records, round_id="", step="", reviewer_slot="",
                reviewer_session_id="", reviewed_head="",
            )
        except ValueError as exc:
            raise ValueError(f"{exc}. {FILE_RETRY}") from exc
        records = _validate_locations(turn, records, ledger["items"])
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
        tools = [("file", "File one array of findings. Pass [] in records if clean.", FILE_RECORD_SCHEMA)]
        if context.exists():
            tools.append(("resolve", RESOLVE_RECORDS_DESCRIPTION, RESOLVE_RECORD_SCHEMA))
        return {"tools": [
            {
                "name": name, "description": description,
                "inputSchema": {
                    "type": "object", "required": ["records"],
                    "properties": {"records": {"type": "array", "items": record_schema}},
                },
            }
            for name, description, record_schema in tools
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
