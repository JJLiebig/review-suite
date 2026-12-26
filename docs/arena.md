# Arena

Stable profiles do not run discovery brawls. Discovery pools and ratings remain
available for deliberate calibration.

Arena is an opt-in evaluation overlay. Base and deep run their configured
Arena counts only when Arena is enabled and the count is positive. The calling
agent grades the outputs; Review Suite never selects or promotes a winner.
Each reporting pool uses its balanced groups once, then favors under-sampled
candidates and opponents they have met least often. When both cohorts can fill
half a group, bootstrap rounds mix under-sampled and established candidates
evenly. New candidates join the existing pool at 1500 Elo without resetting
established ratings.

The roster includes `gpt-6-sol` and `gpt-6-luna` with the supported
low/medium/high/xhigh/max efforts. Review task assignments follow Sol and Luna; all supported Luna efforts are active, with low limited to base reviews. `gpt-6-astra-minor` remains disabled and excluded
from the pools until the model resolves; its efforts provisionally follow Astra.
Sol and Luna rates follow the [launch announcement](https://openai.com/index/introducing-gpt-6-sol-and-luna/):
$2/$10 and $0.10/$0.50 per million input/output tokens respectively.
Cached reads use 0.1x input and cache writes 1.25x input under the
[GPT-5.6-and-later caching policy](https://developers.openai.com/api/docs/guides/prompt-caching).
GPT-6.1 Sol uses the same effort allocation as GPT-6 Sol: base low/medium;
PR medium/high/xhigh/max. Its [launch pricing](https://developers.openai.com/api/docs/models/gpt-6.1-sol)
is $2 input, $0.10 cached input, and $10 output per million tokens; cache writes
use the policy above ($2.50 per million). It is enabled for rollout, but the
local ChatGPT-account availability check rejected the model on 2026-09-29.
Astra Minor remains unpriced.
Existing model defaults and rating pool IDs are unchanged.
Pinned user `variant_ids` overrides must include the new candidates to sample them.

GPT-6.1 Terra is available at low/medium/high/xhigh for base reviews and
medium/high/xhigh/max for deep reviews. Its [standard API rates](https://developers.openai.com/api/docs/models/gpt-6.1-terra)
are $1 input, $0.05 cached input, $1.25 cache write, and $5 output per million
tokens. Estimates use these standard short-context rates; long-context and
speed-tier pricing can differ.

GPT-6.2 Astra and GPT-6.3 Astra run at low/medium in base reviews and
low/medium/high/xhigh/max in deep reviews. GPT-6.2 Sol runs at low/medium in base reviews and
medium/high/xhigh/max in deep reviews. Claude Opus and Sonnet (5.5 and 5.6) run at
low/medium in base reviews and low/medium/high/xhigh in deep reviews. Arena uses the cost ledger's model rates
when a variant has no pricing override. After updating Review Suite on the
publisher machine, run `review_suite_arena.py refresh` to fill missing costs in
`runs.jsonl` from saved model IDs and token usage. The daemon publishes the
updated history on its next cycle.

DeepSeek V4.1 Flash 1214 ([Dec 14 update](https://api-docs.deepseek.com/updates/))
replaces 1017 with separate `deepseek-v4.1-flash-1214-*` variants in the same
low/high/max effort slots (low is base-only). Flash 1017 is retired and earlier
variants remain inactive, with their history and ratings retained. The OpenCode
route remains `opencode-go/deepseek-v4.1-flash`.

GLM 5.4 uses the OpenCode Go route `opencode-go/glm-5.4`, running at
low/high/max effort in base reviews and only max in deep reviews.

## Automatic retirement

Arena automatically keeps the newest **two released model generations per
lineage** eligible for new rounds. Register a release by adding its variants with
an explicit `model_id` and appending that ID to the lineage's chronological list
in `references/roster.json`. Add its eligible variants to the comparison pools as
usual. There is no separate retirement command or refresh step to run for an
older generation: normal Arena loading and dispatch apply the policy.

The lists are release order, not a version-name sort. Sol, Terra, Luna, Astra,
Opus, and Sonnet are separate lineages. Each generation contains all its declared
reasoning efforts and task assignments. Unreleased/disabled previews must not be
added to a released lineage list. A snapshot that reuses an API route still gets
its own `model_id`, as the two DeepSeek Flash revisions do. Models without a
declared lineage can be retired explicitly.

The shipped policy retires GPT-5.6 Sol and GPT-6 Sol because GPT-6.1 Sol and GPT-6.2 Sol follow them.
GPT-5.6 Terra and legacy GPT-5.5 and GPT-5.4 models are explicitly retired.
GPT-5.6 Luna remains an eligible predecessor.
Other disabled states, task limits, reasoning settings, and ordinary signoff
jobs are unchanged.

Retirement is permanent for a model generation. Review Suite stores model and
variant tombstones in `~/.agents/state/review-suite/arena_retirements.json` (or the
selected state directory). Normal Arena commands record new automatic
retirements before dispatch; `--dry-run` applies the policy without writing
state. Retiring the predecessor early does not bring back an older generation.
Later roster edits, an old roster snapshot, a new reasoning effort, or removal and
re-addition of an ID cannot undo an existing tombstone. Keep this file with the
rest of the review state when backing up or migrating machines. Its retirement
date is when this installation first recorded the retirement, not a guessed
historical release or retirement date. Older scheduler binaries predate this
feature; retain a retirement-aware scheduler when rolling back an installation.

For an optional early retirement of every effort of one generation:

```powershell
<python> <plugin-root>/scripts/review_suite_arena.py retire-model --model-id MODEL_ID --reason "No longer useful for my reviews"
```

This updates the retirement ledger and reports; it does not call any models.
There is no unretire command. Queued Arena rounds are checked again before each
reviewer starts, including retries and resumed rounds. A retired queued reviewer
is blocked; already running reviewers can finish and their results remain valid.
Stale configured groups automatically select a full group from the remaining
eligible configured models, or fail clearly if there are too few. Existing
rating pool IDs are preserved.

Models with recorded results remain in `summary.json` and the local leaderboard,
with their metrics intact, including retired and disabled variants. Every
historical match continues to contribute to ratings. Summary rows include
their scheduling status and, for declared lineages, their generation position:

```json
{"lifecycle": {"status": "retired", "retired_at": "2026-11-02T12:00:00Z", "reason": "Retired in the roster", "lineage": "openai-terra", "generation": "previous"}}
```

Active rows use `{"status":"active"}`. Read-only previews may omit the date for
retirements not yet persisted. Arena Web consumes this metadata to separate the
active board from its retired-model archive; it still fits all retained matches.

## Configuration

Arena is disabled by default and is not needed for ordinary reviews.
The shipped maintainer settings are in
[`arena_settings.toml`](../plugins/review-suite/references/arena_settings.toml):
comparison pools, scheduling groups, rating pool IDs, enablement, and Arena loop counts.

To opt in, add only the overrides you need to
`~/.agents/state/review-suite/settings.toml`:

```toml
[arena]
enabled = true

[orchestrator.stable_defaults]
base_arena_loops = 1
deep_arena_loops = 1
```

Existing overrides continue to work. Keep rating pool IDs stable when moving
settings so historical ratings retain their identity.

Use `review.py --no-arena --cd <repo-root>` to skip Arena for one new review
cycle. To disable Arena for future reviews in one repository while retaining
the global setting elsewhere, use `review.py --set-no-arena --cd <repo-root>`;
`--clear-no-arena` returns that repository to the global setting. These
repository preferences are local to the clone and do not modify tracked files.

Review sequences and reviewer counts live separately in
[`workflow_settings.toml`](../plugins/review-suite/references/workflow_settings.toml).
The loader merges workflow settings, Arena settings, model defaults, then user
overrides. Installed runtime copies include all three shipped files.

## Implementation and caller

If you know which model or harness implemented a patch, supply either or both
when creating the review. For example, to record an implementation by Astra
in Codex, run the following command with Arena enabled.

```sh
python review.py --cd <repo-root> --implementation-model gpt-6.3-astra --implementation-harness codex
```

Use a bundled roster `model_id` and one of `codex`, `claude` or `opencode`.
Omit uncertain facts. The evidence is frozen for the original head and merge
base. Later Arena rounds on a changed patch omit it. These options leave
reviewer selection and reviewer prompts unchanged.

In `runs.jsonl`, `provenance_v1.implementation` holds those explicit facts.
`provenance_v1.caller` identifies the harness that launched the round when
exactly one of `CODEX_THREAD_ID` or `CLAUDE_CODE_SESSION_ID` is present.
Caller data alone cannot identify who wrote the patch. Grading or resuming
the round elsewhere preserves the launch evidence. Neither field includes
session IDs, file paths or free text.

## Local rollout handoff

Deploy the paired Arena Web lifecycle consumer before updating the local Review
Suite installation, so the first expanded summary can distinguish archived rows.
Normal Arena work then records automatic retirements without an operator action.
Verify the effective local roster/pools and preserve the retirement ledger with
review history. Ordinary signoff configuration, Arena loop counts, and rating
math are unchanged by this feature.

## Grading findings

Run the emitted `--show-findings` command first. It lists each finding with an
anonymous reference such as `alpha.1`. References follow the order in which the
reviewer filed them and stay the same through retries and rerolls of other reviewers.
Pass the judgments in the same `grade` command as the ranking:

```sh
review_suite_arena.py grade ... --rank alpha --rank bravo --basis better_bug_coverage \
  --defect P1=alpha.1,bravo.2 --defect P3=alpha.2 --false-alarm bravo.1 --unknown alpha.3
```

- `--defect` groups every report of one real reachable defect. Use P0 to P3 for
  its actual impact, whatever priority the reviewers proposed, or `unknown` when
  the defect is real but its impact is unproven. Each reviewer listed gets one catch.
- `--false-alarm` lists findings with no real reachable defect.
- `--unknown` lists findings whose validity could not be determined. That
  reviewer keeps its known catches and false alarms, but adds no misses.
- `--compromised REVIEWER` marks a review that lacked the brief or other needed
  context. Leave out its findings. It gets neither credit nor blame for quality.
  The grade output then warns once, naming only the anonymous reviewers. Check this
  repository's issues for the problem and file one sanitized reproduction if none matches.

New rounds with findings need every finding assigned exactly once. Reviewers that
filed an empty list are recorded as clean automatically. Rounds started before this
requirement can be graded without any of these flags. Their findings are then recorded as unknown.

Repeating a grade with the same ranking corrects the saved assessment without adding
another rating. A repeat without these flags never erases it, and one with a
different ranking is refused.
Assessments don't change placements or ratings.

## Finding rates

Each distinct validated defect counts once for every fully assessed reviewer
and every reviewer confirmed to have completed a clean review. All eligible
reviewers who caught it get credit. The rest missed it. A round with no
validated defects adds no opportunities. Unknown and compromised reviews add
no opportunities or misses. Compromised reviews also drop out of the low-quality rate.

Private `runs.jsonl` records keep the original placement. Optional
`assessment_v1` identifies caller or replay evidence, each review's status and
false alarm count, and the reviewers who found each defect. P0 and P1 are
serious, P2 and P3 are minor, and null means the defect is valid but its
severity is unknown. A null false alarm count means unknown. For an unknown
review, a number counts only the confirmed false alarms. Placements alone
give no finding credit. Elo and its existing ordering for equal ratings stay
unchanged. The leaderboard shows caller and replay catches separately alongside
the combined rates.

## Regrading history

`regrade_arena.py` rebuilds finding rates for past rounds from a private copy of
the review state. It makes no model or network calls, changes nothing in the
copy and never applies its result.

1. Copy the whole state directory, without links to the original. Keep `runs.jsonl`, `rounds/`,
   `orchestrator/review-rounds/rounds/`, `arena_retirements.json` and
   `operational_state.json` in their original layout.
2. Add `assessment_v1` to each row of the copied `runs.jsonl` that you have
   verified grades for. List each distinct defect once with every reviewer who
   found it. `provenance_v1` can be added the same way when it is known.

   ```json
   {"source": "replay", "reviews": {"VARIANT_A": {"status": "assessed", "false_alarms": 1}, "VARIANT_B": {"status": "empty", "false_alarms": 0}}, "defects": [{"severity": "P1", "reviewers": ["VARIANT_A"]}]}
   ```

3. Optionally list reviews that ran without required context, one
   `{"round_id": "...", "variant_id": "..."}` object per line. These override
   supplied grades and clean results. An entry that matches no review stops the run.
4. Write the result to a new directory:

   ```sh
   python plugins/review-suite/scripts/regrade_arena.py --state-dir COPY --output-dir NEW --compromised PRIVATE.jsonl
   ```

Supplied assessments are validated and kept. For other rows, a reviewer counts
as `empty` only when the original round recorded a completed, unblocked review
with an empty submission or an explicit clean result. Every other review stays
`unknown`. Placements, fixes and proposed priorities are never read as grades.

The new directory holds the full private history in `runs.jsonl` and the rebuilt
`summary.json`. All other row fields, their order and the ratings are unchanged.
The command prints only totals, plus one warning when any supplied grade or
exclusion marks a review as `compromised`. Repeating it on the same copy gives the same
result apart from the summary's generation time and cooldowns that expired in between.
