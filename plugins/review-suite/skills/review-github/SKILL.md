---
name: review-github
description: "Run the anchored GitHub PR review cycle and relay the returned review."
---

# Review GitHub

Run the emitted GitHub handoff after the local review reaches that step.

```powershell
<python> <review-suite-plugin-root>/scripts/review.py --id <id> --github-review
```

Use the installed launcher. Wait for wrapper output before acting.

- Verify each finding before editing.
- Record the GitHub result on the owning local review id: `review.py --id <id> --github-result clean|findings`, or `--github-result waived --github-note "why"` when GitHub cannot run or no-GitHub is approved.
- If GitHub review is unavailable, use `review.py --id <new-id> --mode deep --cd <repo-root> --base <original-base>` to start one deep review from the same accepted handoff head. Copy the base from the original review status. While still on that head, record `--github-result waived --github-note "GitHub unavailable due to <reason>. Replaced by deep review <new-id>."` on the original id. Fix valid findings and record the GitHub outage on the deep review that reaches the GitHub step.
- Once the approved deep fallback or its linked successor passes review and validation for the current head, run `review.py --id <original-id> --link-github-fallback <deep-root-id> --reason "<approved fallback and why>"` from the same clean worktree and branch. Use the original fallback id named in the GitHub waiver, including after a linked replan.
- After `--github-result findings`, commit the fixes and continue the same review id. Review Suite checks the changed patch before requesting GitHub review again.
- After recording the terminal GitHub result, use the emitted validation reply if checks are still due. See [review](../review/SKILL.md).
