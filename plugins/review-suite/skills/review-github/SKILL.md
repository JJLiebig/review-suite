---
name: review-github
description: "Run the anchored GitHub PR review cycle and relay the returned review."
---

# Review GitHub

`main` moving never blocks work. Leave a ready branch alone until merge; merge `main` in or rebase only to fix a conflict. If the PR's own diff is unchanged, its review still counts. If it changed, review only what changed. Never restart a whole review because `main` moved. Keep required checks on every new head; check concrete base interactions, including structural changes.

Use for PR-scoped GitHub review.

```powershell
<python> <review-suite-plugin-root>/scripts/review.py --id <id> --github-review
```

Use the installed Codex plugin cache root by default. When reviewing Review Suite itself, use the current source checkout only if the user explicitly requests dogfooding unsynced source changes. Never use `%USERPROFILE%\.codex\.tmp\marketplaces\review-suite`.

Rules:
- Run after local Review Suite review reaches the GitHub handoff action for the same id.
- Wait for wrapper output; do not post another request.
- Code only valid findings.
- Record the GitHub result on the owning local review id: `review.py --id <id> --github-result clean|findings`, or `--github-result waived --github-note "why"` when GitHub cannot run or no-GitHub is approved.
- If GitHub review cannot run (usage limit, billing, outage or anything else blocking it), don't wait or retry. Run one deep review of the same head under a new id (`review.py --id <new-id> --mode deep --cd <repo-root>`) and fix its valid findings. Record `--github-result waived --github-note "GitHub unavailable: <reason>; replaced by deep review <new-id>"` on both ids when each reaches its GitHub step.
- Once the approved deep fallback or its linked successor passes review and validation for the current head, run `review.py --id <original-id> --link-github-fallback <deep-root-id> --reason "<approved fallback and why>"` from the same clean worktree and branch. Use the first deep review id named in the original GitHub waiver, including after a linked replan.
- After `--github-result findings`, fix the issue and follow the emitted actions. Apply the [no-repeat criteria](../review/SKILL.md): eligible fixes close with `--fixes-validated "<eligibility and validation passed>"` without another local or GitHub review; otherwise the same id reruns local signoff before GitHub is requested again.
- Do not call the PR final/merge-ready until full-suite/CI is passed or explicitly waived with a reason.
