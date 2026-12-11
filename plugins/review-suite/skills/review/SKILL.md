---
name: review
description: "Run local code review/status; choose `fast`, `base`, or `deep` by risk."
---

# Review

`main` moving never blocks work. Leave a ready branch alone until merge; merge `main` in or rebase only to fix a conflict. If the PR's own diff is unchanged, its review still counts. If it changed, review only what changed. Never restart a whole review because `main` moved. Keep required checks on every new head; check concrete base interactions, including structural changes.

When status flags `base_interaction.check`, run `review.py --id <id> --check-base-interaction [--cd <worktree>]`. This reviews only the flagged base changes and the PR code that uses or touches them, using the configured base-mode reviewer; rerunning resumes the check. A clean receipt clears only the current head/base/patch binding; findings use the normal fix flow. The owner can use `review.py --id <id> --accept-base-interaction --reason "<why>"` instead. Agents use this override only on their parent's say-so. Status JSON reports `outstanding`, `checked` with a receipt, or `overridden` with the reason.

Use for local code review.

```powershell
<python> <review-suite-plugin-root>/scripts/review.py --cd <repo-root>
```

Path rules:
- `<review-suite-plugin-root>` is the installed Codex plugin cache root, such as `%USERPROFILE%\.codex\plugins\cache\review-suite\review-suite\0.1.0` for the git marketplace install.
- When reviewing Review Suite itself, use the current source checkout only if the user explicitly requests dogfooding unsynced source changes.
- Do not run scripts from `%USERPROFILE%\.codex\.tmp\marketplaces\review-suite`; that is Codex's marketplace source clone.
- Follow the emitted `Action`; its commands should use installed-launcher paths for runtime-backed runs.

Mode:
- Omit `--mode` for `base`, the default for ordinary changes.
- Use `--mode fast` for UI-only, local presentation, and other small, well-tested changes. It runs two correctness reviewers using the configured base model, with a two-round limit.
- Use `--mode deep` for billing, login/authentication, authorization/security, business-critical systems, database integrity or migrations, concurrency, and similarly critical or high-blast-radius logic.
- Treat those mappings as risk heuristics. A nominally UI-only change that crosses a trust or data-integrity boundary is not `fast`.

Rules:
- Run validation relevant to the changed surface before dispatch. Start any required slow checks after dispatch and track their final status. Run a full suite only when repository requirements or reachable effects justify it; record an explicit reason when waiving an unnecessary full-suite or CI gate.
- Base and deep run one deslop reviewer before the single final sign-off. Deslop checks the frozen brief and can propose removing whole mechanisms. The same reviewer confirms every fix, including P0/P1 fixes. Use `--skip-deslop` when creating a cycle to omit the pass. Fast omits deslop and final sign-off.
- Accepted P0/P1 correctness fixes start a fresh round of the same step, including at final sign-off. Other replies go back to the original reviewer. At the convergence checkpoint, the caller records `CONTINUE`, `REPLAN`, or `RESLICE`. See [recovery](references/recovery.md).
- Review orchestration expects committed review changes. If `git diff` is non-empty but `base..HEAD` is empty, commit intended changes or stash unrelated worktree changes before rerunning.
- There is no `--allow-dirty` override.
- Read `Output:`, then follow the emitted `Action`: run `cmd` when present, or classify the output and run exactly one matching `choices` command.
- For arena grading actions, grade only after checking each finding's trigger path from a data entry point or caller against the diff/repo. Plausible but unverified findings do not count as valid. Use `scope_bloat_loss` when a review asks for product behavior, AI guardrails, validation, fallback behavior, UX policy, or safety checks that are not required by the diff, a real bug, a trust boundary, or the user request.
- Use `fringe_finding_loss` for a finding that is technically valid but unreachable in normal operation or too narrow to matter. A suggested fix that rejects valid input or adds an unneeded guard counts as `scope_bloat_loss` even when the underlying finding is right.
- If a reviewer gave garbage, add `--low-quality <slot-or-variant>=<reason>` to the grade command. Reasons are `false_positive`, `hallucination`, `fringe`, `scope_bloat`, or `other`; repeat the flag for each applicable reviewer and reason. Your judgment is authoritative: wrong flags, hallucinations, and demands against the requested product behavior count even when the same review also has a useful finding. A missed bug or unresolved disagreement alone does not. Flagged reviewers are placed below unflagged reviewers, preserving your order and ties within each group; omitting the flag assesses every reviewer as not low quality.
- Supply the requested rating pool and repeat `--rank` from best to worst; comma-separated variants within one rank tie. The caller grades; Review Suite never promotes a winner automatically.
- Without an id, use `review.py --status --cd <repo-root>` for branch routing.
- The default base is the repository's remote default branch. Use `--base <ref>` only as an explicit override.
- To run under an id you already hold, start with `review.py --id <id> --mode <mode> --cd <repo-root>`. An unused id matching `rvw_[a-z0-9]{8,32}` creates a new cycle under that exact id; repeating the same command resumes it. An id that belongs to another worktree is refused.
- Resume with `review.py --id <id>`. Use `review.py findings list --id <id>` to inspect findings. Verify each trigger path, then commit and validate accepted fixes.
- Reply with `review.py findings reply --id <id> '<JSON array>'`. Each entry is `[id, "fixed", "sha", "what changed"]` or `[id, "rejected", "why"]`. Continue the same review id after replying. Send deadlocks to the caller, who records a decision with `--decide <finding-id> accept|reject --reason "<why>"`.
- Status reports `MATERIALLY_DRIFTED` while a P0/P1 deslop finding remains open and `CONFORMS` after a completed clean or resolved pass. Deslop disposition counts include caller rejections.
- After GitHub review returns, record the result on the owning review id: `--github-result clean`, `--github-result findings`, or `--github-result waived --github-note "why"`. Do not start a new ladder for GitHub findings. If GitHub review cannot run, use the deep-review fallback in [review-github](../review-github/SKILL.md).
- Do not call PR-final/merge-ready until required validation passes. Record full-suite/CI gates as passed or explicitly waived with a reason; follow the emitted validation commands.

For status-only inspection, session recovery, changed-head recovery or escalation to deep mode, read [references/recovery.md](references/recovery.md) before acting.
