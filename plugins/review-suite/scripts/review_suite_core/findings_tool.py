"""Turn-scoped stdio MCP server for reviewer submissions and GitHub reads."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from review_suite_core.comments import (
    add_round_comments, apply_confirm_verdicts, display_commit_mentions, new_ledger, short_commit_ref,
)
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
FILE_RECORDS_DESCRIPTION = (
    "Submit one complete array of every actionable P0–P3 finding before final output. "
    "Pass [] if clean and omit non-blocking scope questions. "
    "A successful filing is final. If rejected as invalid, correct and resubmit the full array."
)
FINAL_PROSE_INSTRUCTION = "End with at most one line of prose."
FILE_RETRY = "Correct the records and call file again with the full array."
RESOLVE_RECORD_SCHEMA = {
    "type": "array",
    "items": {},
    "minItems": 2,
    "maxItems": 3,
}
GITHUB_READ_COMMANDS = {
    "pr": ("pr", "view", "--json", "number,title,state,body,url,author,baseRefName,headRefName"),
    "pr_diff": ("pr", "diff", "--color", "never"),
    "pr_comments": ("pr", "view", "--json", "comments,reviews"),
    "pr_checks": ("pr", "checks", "--json", "name,workflow,state,bucket,link"),
    "issue": ("issue", "view", "--json", "number,title,state,body,url,author,labels"),
    "issue_comments": ("issue", "view", "--json", "comments", "--jq", ".comments"),
}
GITHUB_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+")
GITHUB_READ_TOOL = {
    "name": "github_read",
    "description": "Read a GitHub PR, diff, discussion and inline comments, checks, or an issue and its comments.",
    "inputSchema": {
        "type": "object",
        "required": ["operation", "number"],
        "properties": {
            "operation": {"type": "string", "enum": list(GITHUB_READ_COMMANDS)},
            "number": {"type": "integer", "minimum": 1},
            "repo": {"type": "string", "description": "Optional owner/repo. Defaults to the reviewed checkout."},
        },
    },
}


def _gh(root: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "GH_PROMPT_DISABLED": "1", "GH_NO_UPDATE_NOTIFIER": "1", "GH_PAGER": "cat"}
    env.pop("GH_DEBUG", None)
    env.pop("DEBUG", None)
    env.pop("GH_REPO", None)
    try:
        return subprocess.run(
            ["gh", *args], cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True,
            encoding="utf-8", errors="replace", timeout=60, check=False,
        )
    except FileNotFoundError:
        raise ValueError("GitHub reads require the gh CLI on the host.") from None
    except subprocess.TimeoutExpired:
        raise ValueError("GitHub read timed out.") from None


def _gh_output(result: subprocess.CompletedProcess, *, checks: bool = False) -> str:
    if result.returncode == 0 or (checks and result.returncode in (1, 8) and result.stdout.strip()):
        return result.stdout
    if result.returncode == 4 or "HTTP 401" in result.stderr:
        raise ValueError("GitHub authentication is required. Check gh auth status on the host.")
    raise ValueError("GitHub read failed. Check the repository, number, and host gh access.")


def github_read(turn: Path, arguments: dict) -> str:
    if not isinstance(arguments, dict):
        raise ValueError("GitHub read arguments must be an object.")
    operation, number, repo = (arguments.get(key) for key in ("operation", "number", "repo"))
    if not isinstance(operation, str) or operation not in GITHUB_READ_COMMANDS:
        raise ValueError("Unknown GitHub read operation.")
    if type(number) is not int or number < 1:
        raise ValueError("GitHub number must be a positive integer.")
    if "repo" in arguments and (
        not isinstance(repo, str) or not GITHUB_REPO.fullmatch(repo) or repo.split("/")[1] in (".", "..")
    ):
        raise ValueError("GitHub repository must be owner/repo.")

    target = json.loads((turn / "target.json").read_text(encoding="utf-8"))
    root = Path(target["root"])
    repo_flag = ("--repo", repo) if repo else ()
    result = _gh(root, *GITHUB_READ_COMMANDS[operation], str(number), *repo_flag)
    output = _gh_output(result, checks=operation == "pr_checks")
    if operation == "pr_comments":
        # Use the same CLI repository selection for the fixed inline comment endpoint.
        identity = json.loads(_gh_output(_gh(
            root, "repo", "view", "--json", "nameWithOwner,url", *((repo,) if repo else ()),
        )))
        host = urlsplit(identity["url"]).hostname
        inline = _gh_output(_gh(
            root, "api", "--method", "GET", "--hostname", host, "--paginate",
            f"repos/{identity['nameWithOwner']}/pulls/{number}/comments",
            "--jq", ".[] | {author: .user.login, body, path, line, original_line, url: .html_url}",
        ))
        output = json.dumps({**json.loads(output), "inline": [json.loads(line) for line in inline.split("\n") if line]})
    if operation == "pr_diff":
        # Preserve source lines and blob IDs in the actual patch.
        return output
    data = json.loads(output)
    commits = [
        target.get("base"), target.get("head"), target.get("previous_head"),
        (target.get("base_interaction") or {}).get("old_base"),
    ]
    if operation == "pr_comments":
        for review in data["reviews"]:
            commit = review.get("commit")
            if commit and commit.get("oid"):
                commits.append(commit["oid"])
                commit["oid"] = short_commit_ref(commit["oid"])
        records = [*data["comments"], *data["reviews"], *data["inline"]]
    else:
        records = data if isinstance(data, list) else [data]
    for record in records:
        for field in ("body", "title", "name", "workflow"):
            if isinstance(record.get(field), str):
                record[field] = display_commit_mentions(record[field], *commits)
    output = json.dumps(data, ensure_ascii=False)
    if operation == "pr_checks" and result.returncode == 8:
        return "Checks pending.\n" + output
    return output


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
    revisions = (target["head"], target["base"], target.get("previous_head"))
    interaction = target.get("base_interaction")
    line_counts = {}
    canonical = []
    for record, item in zip(records, items):
        submitted = item["path"]
        path = Path(os.path.abspath(root / submitted))
        if "\0" in submitted or path == root or not path.is_relative_to(root):
            raise ValueError(f"Path {submitted!r} must identify a file inside the reviewed repository. {FILE_RETRY}")
        relative = path.relative_to(root).as_posix()
        if relative not in line_counts:
            applicable = revisions
            if interaction and relative in interaction["paths"]:
                applicable += (interaction["old_base"],)
            blobs = {
                blob for revision in applicable
                if revision and (blob := _blob_at(root, revision, relative))
            }
            if not blobs:
                raise ValueError(f"Path {relative!r} has no file in the reviewed snapshot. {FILE_RETRY}")
            count = 0
            for blob in blobs:
                content = git(root, "cat-file", "blob", blob)
                lines = content.count(b"\n") + bool(content and not content.endswith(b"\n"))
                count = max(count, lines)
            line_counts[relative] = count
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


def findings_file_instruction(command: str) -> str:
    return (
        f"File through `{command}`. {FILE_RECORDS_DESCRIPTION} "
        "Each record has a severity (P0–P3), a file path, a positive integer line, and finding text "
        "in the fields `severity`, `path`, `line`, and `text`. "
        f"{FINAL_PROSE_INSTRUCTION}"
    )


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
        tools = [(
            "file",
            FILE_RECORDS_DESCRIPTION + (" File only new regressions during resolution." if context.exists() else ""),
            FILE_RECORD_SCHEMA,
        )]
        if context.exists():
            tools.append(("resolve", RESOLVE_RECORDS_DESCRIPTION, RESOLVE_RECORD_SCHEMA))
        submission_tools = [
            {
                "name": name, "description": description,
                "inputSchema": {
                    "type": "object", "required": ["records"],
                    "properties": {"records": {"type": "array", "items": record_schema}},
                },
            }
            for name, description, record_schema in tools
        ]
        return {"tools": [GITHUB_READ_TOOL, *submission_tools]}
    if method == "tools/call":
        try:
            name, arguments = params["name"], params["arguments"]
            if name == "github_read":
                result = github_read(turn, arguments)
            else:
                confirmation = json.loads(context.read_text(encoding="utf-8")) if context.exists() else None
                result = submit(turn, name, arguments["records"], confirmation)
            return {"content": [{"type": "text", "text": result}]}
        except (KeyError, ValueError) as exc:
            return {"isError": True, "content": [{"type": "text", "text": display_commit_mentions(str(exc))}]}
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
