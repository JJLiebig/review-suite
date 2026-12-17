"""Best-effort GitHub mirror of the locally persisted finding ledger."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .comments import _quote, partial_results, render_finding_markdown, retry_label
from .config import load_config
from .orchestrator_profiles import step_label
from .paths import cwd_path_from_normalized
from .round_store import load_round
from .workflow_state import current_branch


def _reviewer_models(record: dict) -> dict:
    # The cycle summary omits models. The round stores the actual run for each session.
    try:
        runs = load_round(Path(record["round_state_dir"]), record["round_id"])["runs"]
    except (KeyError, ValueError, OSError):
        runs = record.get("runs", [])
    return {(run["slot"], run.get("session_id")): run.get("model") for run in runs}


def render(state: dict) -> str:
    stage = "blocked" if (state.get("pending_action") or {}).get("retry_round_id") else state["stage"]
    lines = [
        f"<!-- review-suite-ledger:{state['public_id']} -->",
        "## Review Suite findings",
        "",
        f"Review: **{stage}**",
    ]
    if successor := (state.get("superseded_by") or {}).get("review"):
        lines.append(f"Superseded by {successor}: {state['superseded_by']['reason']}")
    groups = {}
    for item in state["comments"]["items"]:
        groups.setdefault(item["round_id"], []).append(item)
    rounds = {record["round_id"]: (i, record) for i, record in enumerate(state["rounds"], 1)}
    previous = [key for key in groups if key not in rounds]
    for round_id in [*previous, *rounds]:
        items = groups.get(round_id, [])
        number, record = rounds.get(round_id, (None, {}))
        label = f"Round {number}" if number else "Previous review"
        label += retry_label(record.get("retries", 0))
        if not items:
            if record.get("review_blocked") and not record.get("arena_round"):
                lines.extend(["", f"**{label} · blocked** (partial results at {record['reviewed_head'][:7]})"])
                try:
                    payload = load_round(Path(record["round_state_dir"]), round_id)
                except (KeyError, ValueError, OSError):
                    continue
                for run in payload["runs"]:
                    if run.get("grade_block_reason") == "provider_content_flag":
                        lines.append(f"{run['slot']} failed. {run['status_summary']}")
                lines.extend(_quote(text) for text in partial_results(payload))
            elif record.get("command") == "clean":
                lines.extend(["", f"{label} · clean"])
            continue
        title = step_label(items[0]["step"]).capitalize()
        lines.extend(["", f"### {label} · {title}"])
        models = _reviewer_models(record)
        for item in items:
            model = models.get((item["reviewer_slot"], item["reviewer_session_id"]))
            lines.extend(["", render_finding_markdown(item, model)])
    return "\n".join(lines) + "\n"


def _run(args, *, cwd, env, shell=False, body=None):
    return subprocess.run(
        args, cwd=cwd, env=env, shell=shell,
        input=body, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=30,
    )


def _token(settings, cwd, env):
    if token := env.get("REVIEW_SUITE_GITHUB_TOKEN", "").strip():
        return token
    if command := settings.get("token_command"):
        result = _run(command, cwd=cwd, env=env, shell=True)
        if result.returncode:
            raise RuntimeError("token command failed")
        if token := result.stdout.strip():
            return token
    result = _run(["gh", "auth", "token"], cwd=cwd, env=env)
    return result.stdout.strip() if result.returncode == 0 else ""


def sync_pr_comment(state: dict, *, state_dir: Path) -> dict | None:
    """Return mirror metadata on success; never let GitHub failure block review."""
    if "comments" not in state:
        return None
    try:
        body = render(state)
        digest = hashlib.sha256(body.encode()).hexdigest()
        cached = state.get("pr_comment") or {}
        if cached.get("digest") == digest:
            return None
        settings = load_config(state_dir).get("pr_comment", {})
        if not isinstance(settings, dict):
            raise ValueError("pr_comment must be a table")
        if not settings.get("enabled", True):
            return None
        identity = state["identity"]
        cwd = cwd_path_from_normalized(identity["cwd"])
        if current_branch(cwd) != identity["branch"]:
            return None
        env = os.environ.copy()
        env.pop("GH_REPO", None)
        env["GH_PROMPT_DISABLED"] = "1"
        token = _token(settings, cwd, env)
        if not token:
            return None
        env.update(GH_TOKEN=token, GH_ENTERPRISE_TOKEN=token)
        result = _run(
            ["gh", "pr", "view", "--json", "number,url,state"],
            cwd=cwd, env=env,
        )
        if result.returncode:
            if result.returncode == 4 or any(
                message in result.stderr.lower() for message in (
                    "no pull requests found", "no git remotes", "none of the git remotes",
                    "http 401", "not logged into", "bad credentials",
                )
            ):
                return None
            raise RuntimeError("PR lookup failed")
        pr = json.loads(result.stdout)
        if pr["state"] != "OPEN":
            return None
        url = urlsplit(pr["url"])
        owner, repo, _, _ = url.path.strip("/").split("/")
        endpoint = f"repos/{owner}/{repo}/issues"

        def api(path, *args, payload=None):
            return _run(
                ["gh", "api", "--hostname", url.hostname, path, *args],
                cwd=cwd, env=env, body=json.dumps(payload) if payload is not None else None,
            )

        def write(path, method):
            return api(path, "--method", method, "--input", "-", payload={"body": body})

        comment_id = cached.get("comment_id") if cached.get("url") == pr["url"] else None
        if comment_id:
            result = write(f"{endpoint}/comments/{comment_id}", "PATCH")
            if result.returncode and "HTTP 404" in result.stderr:
                comment_id = None
        if not comment_id:
            listing = f"{endpoint}/{pr['number']}/comments"
            result = api(listing, "--paginate", "--slurp")
            if result.returncode:
                raise RuntimeError("comment lookup failed")
            marker = body.splitlines()[0] + "\n"
            existing = next((
                comment for page in json.loads(result.stdout) for comment in page
                if comment["body"].startswith(marker)
            ), None)
            if existing:
                comment_id = existing["id"]
                if existing["body"] != body:
                    result = write(f"{endpoint}/comments/{comment_id}", "PATCH")
            else:
                result = write(listing, "POST")
                if result.returncode == 0:
                    comment_id = json.loads(result.stdout)["id"]
        if result.returncode:
            raise RuntimeError("comment write failed")
        return {"url": pr["url"], "comment_id": comment_id, "digest": digest}
    except FileNotFoundError:
        # GitHub CLI is optional.
        return None
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, RuntimeError):
        # Never print subprocess output, environment or token-command arguments.
        print("Warning: could not sync Review Suite PR finding comment.", file=sys.stderr)
        return None
