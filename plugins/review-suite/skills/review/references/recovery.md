# Review recovery

`main` moving never blocks work. Leave a ready branch alone until merge; merge `main` in or rebase only to fix a conflict. If the PR's own diff is unchanged, its review still counts. If it changed, review only what changed. Never restart a whole review because `main` moved. Keep required checks on every new head; check concrete base interactions, including structural changes.

When status flags `base_interaction.check`, run `review.py --id <id> --check-base-interaction [--cd <worktree>]`. This reviews only the flagged base changes and the PR code that uses or touches them, using the configured base-mode reviewer; rerunning resumes the check. A clean receipt clears only the current head/base/patch binding; findings use the normal fix flow. The owner can use `review.py --id <id> --accept-base-interaction --reason "<why>"` instead. Agents use this override only on their parent's say-so. Status JSON reports `outstanding`, `checked` with a receipt, or `overridden` with the reason.

Use the installed launcher and existing review id.

- Rerun a blocked review using the emitted action after restoring the reviewer connection. For Arena, follow its reroll and grade actions.
- Use `review.py --id <id> --show-status --json` to read recorded status. Use `review.py findings list --id <id>` for pending findings and caller decisions, or `review.py --id <id> --show-findings` for saved reviewer output.
- At the fast cap, use `review.py --id <id> --restart-mode base --reason "<why>"` when more review is required. For stricter review, use `--restart-mode deep`.
- After a caller-approved replan or reslice, record the decision with `--convergence-decision replan` or `--convergence-decision reslice`. Start the linked review with `review.py --id <id> --restart-brief "<new brief>" --reason "<why>"`. Use the same clean worktree, branch and base ref. The current HEAD and merge-base must equal or descend from the recorded commits.
- To recover a cycle started under an older workflow, use `--restart-brief` or `--restart-mode` to start a linked successor. The old review id retains its output and points to the successor.
- On `head_changed_after_review`, continue the same id to review the changed PR patch. Keep required checks current.
- For a deslop deadlock, the caller records `--decide <finding-id> accept|reject --reason "<why>"`. Continue the same review id. An accepted finding returns to the worker for a fix and confirmation by the original reviewer.
