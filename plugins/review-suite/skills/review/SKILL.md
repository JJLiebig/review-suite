---
name: review
description: "Run local code review and reply to findings; choose fast, base, or deep by risk."
---

# Review

Start from a clean, committed worktree using the installed launcher.
Run relevant validation before starting and keep required checks current.

## 1. Start once

Run assigned commands as given, including any supplied brief.
For a new standalone review, add `--review-brief "<text>"` only if the diff
and commit leave the goal, behavior to preserve, or an approved exception unclear.

```sh
python "<review-suite-plugin-root>/scripts/review.py" --id <id> --cd <worktree>
```

Use the supplied id or an unused `rvw_[a-z0-9]{8,32}` id. Add `--mode` as needed
and `--base <ref>` to override the default branch. Use Python 3.14.7 or later
and the installed skill or marketplace cache. Use a source checkout only for
explicitly requested dogfooding.

- Use `base` (default) for ordinary changes and `fast` for small, well-tested
  changes with limited impact. Fast allows two rounds.
- Use `deep` for material security, billing, integrity, concurrency, or similarly
  high-impact changes. Wait for both reviewers and grade any Arena action before replying.
- Base and deep run one deslop pass before single-reviewer final sign-off.
  Deslop checks the frozen brief and can propose removing a whole mechanism.

## 2. Reply to the printed findings

Start prints numbered findings sorted by path and line. Trace each
finding to a reachable trigger. Commit and validate accepted fixes, then reply
to all outstanding IDs in one batch. Use an integer ID or a list of IDs for
findings that share one response.

```sh
python "<review-suite-plugin-root>/scripts/review.py" reply --id <id> '[[[1,3],"fixed","abc1234","Corrected the calculation"],[2,"rejected","This entry point cannot reach that branch"]]'
```

The reply advances the review and prints the next findings or action. Follow
the emitted command. Accepted P0/P1 correctness fixes trigger a fresh round
over the whole change once any rejections are settled. Fixes from a base
interaction get a review of the changed patch. Other replies go back to the
reviewer who filed each finding. Send deadlocks to the caller for `--decide`.

Record completed validation on the final reply. Use `[]` with the same flags
on a clean review or when a later validation gate is due.

```sh
python "<review-suite-plugin-root>/scripts/review.py" reply --id <id> '[]' --focused-validation passed --full-suite passed --ci passed
```

Omit `--validation-note` unless the same reply sets `--full-suite waived`
or `--ci waived`. Get caller approval for a waiver and give its reason in
`--validation-note`. Wait for required checks before calling the PR
merge-ready. Use [review-github](../review-github/SKILL.md) when the caller
explicitly requests GitHub review.

Hand off when the launcher prints `done: accepted <7-char sha>`. Skip
`--status`, `--show-status`, `--show-findings`, `--help`, list and continue
as routine progress or handoff checks.

For interrupted reviews, a caller decision, a base check or Arena grading, see
[review recovery](references/recovery.md). A moving `main` alone does not
require a rebase or repeat review.
