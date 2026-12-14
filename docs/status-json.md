# Status JSON

`review.py --status --json --cd <worktree> [--base <base>]` reports the current
review without advancing it. Branch status and text status display commit SHAs
with seven characters. When
a current review cycle exists, the response also includes:

- `steps`: the planned ladder in order, with zero-based `index`, `name`, and
  `state` (`done`, `current`, or `pending`), from `review_plan` and
  `review_progress`.
- `round_history`: the latest 20 round records, oldest first. `number` is the
  one-based position in the complete cycle, so a truncated history keeps its
  original numbering. Each entry has `round_id`, `lane`, `step` (the profile step
  name, or null), `status`, `outcome`, `findings`, `started_at`, and `finished_at`.
- `rounds`: the total number of round records in the full cycle. Subtract
  `round_history.length` to count earlier rounds omitted from the response.
- `started_at`: the first round's recorded `review_started_at`, or null. This
  marks the first reviewer launch, not cycle creation. If that time is missing,
  a later round's time is not substituted.
- `round_started_at`: the latest round's recorded `review_started_at`, or null,
  including when that round has completed.

Round times come from stored round output (`review_started_at` and
`review_completed_at`). They are ISO 8601 strings when recorded; missing times
are null. File modification times, sampling times, and elapsed durations are
never used to invent timestamps.

`outcome` is `findings`, `clean`, `blocked`, or null. Recorded caller corrections
and finding dispositions take precedence over the original audit decisions,
which take precedence over reviewer verdicts. Without a caller decision, blocked
flags take precedence over structured reviewer verdicts. An unfinished or unclassified
round has a null outcome. Review Suite does not persist numeric finding counts,
so `findings` is null even for clean rounds; it never counts reviewer prose.

The added fields contain no prompts, finding bodies, file contents, or raw round
payloads. They also appear in `review.py --id <id> --show-status`; the compact
default branch status output remains unchanged.

## Status by id

`review.py --id <id> --show-status --json` reads the recorded status for one
review cycle from any directory. This machine interface returns full commit
SHAs for exact comparisons. `head` is the full commit recorded by the
cycle. `current_head` is the head used to report the recorded status, and
`accepted_head` identifies the commit covered by acceptance when available.
Consumers compare `accepted_head` to the current PR head before treating
`done` as approval for that commit. Review commands record any acceptance
carried forward to a new head and any base interaction checks. Use
`review.py --status` to inspect the live checkout.

`status`, `done`, and `next_action` say whether the review is still running,
finished, or waiting on the caller. An unknown id exits with code 2 and prints
`{"error": "unknown review cycle id: <id>", "status": "usage_error"}`.

Local review reports `done: true` when the reviewed patch and applicable
validation cover the accepted head. Use the validation reply when
`next_action` is `validation`. A manually recorded GitHub result is review
history. For `head_changed_after_review`, continue the same id to review
the changed patch. Live branch status reports `commit_or_stash` when the
worktree must be cleaned before that recheck.

Finding conversations report `done: false` until the round closes.
`awaiting_reply` means the worker has pending findings. Use the same id to
continue from `ready`, or wait during `confirming`. A `deadlock` or
`convergence_pause` needs a caller decision. `fast_cap` uses
`next_action: "restart_mode"` when the remaining findings require base review.
The `comments` object counts findings
by status. Its keys are `open`, `replied`, `not_addressed`, `deadlock`,
`addressed`, `withdrawn`, and `decided_reject`.

After three distinct blocking fix heads, status enters `convergence_pause`
with `done` set to `false`, `next_action` set to `caller_decision`, and
`convergence.recommendations` set to `["CONTINUE"]`. The caller can grant one
`CONTINUE` so a fourth fix receives normal verification. When further blocking
findings remain after that fourth fix, the pause keeps `next_action` at
`caller_decision`, allows disputes by reply, and offers `["EXCEPTION"]`.
Split or redesign outside review or grant one corrective revision and verification
via `--convergence-decision exception --reason "<one concrete change and why>"`.
Any subsequent convergence pause sets `next_action` to `split_or_redesign`
with no `convergence.recommendations`.

While `status` is `convergence_pause`, `convergence.paused_head` contains the
full recorded commit SHA. Once a decision is made, `convergence.decisions`
accumulates entries with `decision` (`CONTINUE` or `EXCEPTION`), `review`
(review ID at the pause), `head` (full paused SHA), and `reason` (present only
for `EXCEPTION`). The `convergence` object records `accepted_findings_heads`
(count), `continue_used`, `exception_used`, and `exception_reason` when granted,
persisting them across linked brief or mode restarts and acceptance.

For any supported `--restart-brief`, the current head and merge-base must
equal or descend from the corresponding recorded commits.

When a supported restart links cycles, the predecessor includes
`superseded_by: {"review": "<successor id>"}` and the successor includes
`supersedes: {"review": "<predecessor id>"}`. These optional fields expose the
recorded links without changing either cycle's verdict, history or readiness.
Consumers can read each linked id to follow a chain; status reads never advance it.

The `deslop_comments` object reports the same counts for deslop findings. An unresolved P0/P1 deslop finding reports `conformance: "MATERIALLY_DRIFTED"`. A completed clean or resolved deslop pass reports `conformance: "CONFORMS"`.
