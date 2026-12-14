---
name: review-github
description: "Run the anchored GitHub PR review cycle and relay the returned review."
---

# Review GitHub

Use this skill when the caller explicitly requests GitHub review. Push the
locally reviewed commit and create or update the PR, then run the command on
the owning local review id.

```powershell
<python> <review-suite-plugin-root>/scripts/review.py --id <id> --github-review
```

Use the installed launcher. Wait for wrapper output before acting.

- Verify each finding before editing.
- Record the GitHub result on the owning local review id: `review.py --id <id> --github-result clean|findings`.
- If the caller approves a deep fallback for an unavailable GitHub review, use `review.py --id <new-id> --mode deep --cd <repo-root> --base <original-base>` to start one deep review from the same accepted handoff head. Copy the base from the original review status. While still on that head, record `--github-result waived --github-note "GitHub unavailable due to <reason>. Replaced by deep review <new-id>."` on the original id. Fix valid findings and finish local review and validation on the fallback.
- Once the approved deep fallback or its linked successor passes review and validation for the current head, run `review.py --id <original-id> --link-github-fallback <deep-root-id> --reason "<approved fallback and why>"` from the same clean worktree and branch. Use the original fallback id named in the GitHub waiver, including after a linked restart.
- After `--github-result findings`, commit the fixes and continue the same review id. Review Suite checks the changed patch and completes local review after applicable validation. Run `--github-review` again if the caller asks for another GitHub pass.
- After recording the terminal GitHub result, use the emitted validation reply if checks are still due. If the task requires a deep fallback for a GitHub outage, complete its review and validation and link it before handing off, once the fallback reports local acceptance. See [review](../review/SKILL.md).
