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
- Use `--mode fast` for UI-only, local presentation, and other small, well-tested changes. It runs dual signoff using the configured base model with no Arena or GitHub review; convergence and bounded closure match the other modes.
- Use `--mode deep` for billing, login/authentication, authorization/security, business-critical systems, database integrity or migrations, concurrency, and similarly critical or high-blast-radius logic.
- Treat those mappings as risk heuristics. A nominally UI-only change that crosses a trust or data-integrity boundary is not `fast`.

Rules:
- Run validation relevant to the changed surface before dispatch. Start any required slow checks after dispatch and track their final status. Run a full suite only when repository requirements or reachable effects justify it; record an explicit reason when waiving an unnecessary full-suite or CI gate.
- Immediately before final correctness signoff, base and deep modes run one bounded pass for frozen-brief conformance and local cleanup. Fast mode currently excludes this pass. Handle or dismiss its output, then close it with `review.py --id <id> --deslop-done`. Accepted edits proceed to final signoff on the new exact head. Cleanup runs once per cycle and does not restart after final-review or GitHub fixes.
- Three distinct caller-accepted findings heads require a durable `CONTINUE`, `REPLAN`, or `RESLICE` decision. `CONTINUE` is available once for one additional fix head and its correctness decision. After a recorded `RESLICE`, complete the approved split and use `--restart-brief` to start one linked, narrowed successor. For any supported `--restart-brief`, the current head and merge-base must equal or descend from the recorded commits. While findings await a fix, report conflicts with the frozen goal, acceptance, scope, stop condition, owner, authorized behavior, or unit boundary using `review.py --id <id> --contract-conflict <dimension>`. For a caller-approved contract change while findings await a fix or follow-up, or while the review is idle between steps after accepted findings, see the contract replan command in [recovery](references/recovery.md).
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
- Resume with `review.py --id <id>` without creation flags. Use `--decision clean|findings` when auto-advance cannot classify a pending verdict or the caller intentionally disagrees. To reject the latest automatically recorded finding, use `--decision clean --reason "<why the finding is invalid>"`; follow the exact-head and audit requirements in [recovery](references/recovery.md).
- Before advancing HEAD or consuming completed structured findings, classify the output. To reject a pending false finding, use `--decision clean --reason "<why invalid; descendant behavior/coverage and validation>"`. This also accepts a clean descendant changing only Python files under `tests/` or Markdown/reStructuredText under `docs/`, preserves the reviewed/current head pair and output digest, and does not count the rejected finding toward convergence. Completed structured findings stay pending until the caller explicitly classifies them, including after arena grading. The existing exact-head recovery applies to automatic findings already accepted by earlier runs.
- Check each finding's trigger path from a data entry point or caller against the diff/repo before accepting or fixing it.
- After fixing accepted findings, run relevant validation. **Do not rerun review** when every fix is either:
  1. Docs/test-only, preserving intended behavior and test coverage.
  2. A low-blast-radius P2 or lower, outside high-stakes or business-critical behavior such as security, billing, data integrity, or concurrency.
- Otherwise, rerun on the same review id. Do not rerun solely for a clean verdict, a changed commit hash, or extra confidence. Report: **“Fixed and validated; no repeat review required.”**
- For eligible fixes, commit/amend and run `review.py --id <id> --fixes-validated "<eligibility and validation passed>"`. This also works at a budget-exhausted checkpoint or an idle follow-up checkpoint with active findings. Finish and consume any running follow-up first. It records caller validation, preserves accepted findings and the spent CONTINUE allowance, and skips only the eligible repeat review. Any later accepted findings still face the existing budget. Contract conflicts and recorded REPLAN/RESLICE decisions cannot use `--fixes-validated`; use the applicable linked-successor command in [recovery](references/recovery.md). Remaining scheduled steps and required validation still apply.
- After GitHub review returns, record the result on the owning review id: `--github-result clean`, `--github-result findings`, or `--github-result waived --github-note "why"`. Do not start a new ladder for GitHub findings. If GitHub review cannot run, use the deep-review fallback in [review-github](../review-github/SKILL.md).
- Do not call PR-final/merge-ready until required validation passes. Record full-suite/CI gates as passed or explicitly waived with a reason; follow the emitted validation commands.

For status-only inspection, session recovery, changed-head recovery, closure dismissal, or escalation to deep mode, read [references/recovery.md](references/recovery.md) before acting.
