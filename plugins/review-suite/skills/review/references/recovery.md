# Review recovery

Use the existing review id. Here, `review.py` means
`python "<review-suite-plugin-root>/scripts/review.py"`.

- Resume an interrupted or blocked run with `review.py --id <id>` after
  restoring the reviewer connection. Wait if a reviewer is still running.
  For exceptional inspection, use `--id <id> --show-status` for recorded status
  or `--status --cd <worktree>` for the live branch.
- When a locally green review needs validation, use the emitted validation
  reply for the current head. Local recovery ends at `done: accepted <head>`.
- Follow any Arena reroll or grade action. Use `--id <id> --show-findings` if
  grading requires saved output. Trace each finding before rating it. Mark
  unnecessary scope `scope_bloat_loss` and immaterial triggers
  `fringe_finding_loss`. Flag wrong results with
  `--low-quality <slot-or-variant>=<reason>` (`false_positive`,
  `hallucination`, `fringe`, `scope_bloat` or `other`). Rank best to worst
  using the requested pool, with comma-separated ties.
- The caller resolves a deadlock with
  `review.py --id <id> --decide <finding-id> accept|reject --reason "<why>"`.
  Acceptance returns the finding for a fix.
- At the fast cap, use `--restart-mode base --reason "<why>"` if findings
  still require review. Use `deep` for stricter review.
- At convergence, the caller records `--convergence-decision continue`,
  `replan` or `reslice`. Continue grants one extra round when offered.
  After an approved replan or reslice, use
  `--restart-brief "<new brief>" --reason "<why>"` for the linked successor.
  Keep the same clean worktree, branch and base ref. HEAD and merge-base must
  equal or descend from the recorded commits.
- Recover an older cycle with the emitted `--restart-brief` or
  `--restart-mode` action. The old id retains its output and successor link.
- On `head_changed_after_review`, continue on the same id to review the
  changed PR patch and concrete interactions with base. If a conflict forces
  a rebase, review only changes to the PR patch. Keep checks current.
- When the output flags a base interaction, run the emitted
  `--check-base-interaction` action. Reply to any findings as usual. A clean
  receipt covers the current head, base and patch. With caller approval,
  `--accept-base-interaction --reason "<why>"` records an override.
