---
name: review-github
description: "Run the anchored GitHub PR review cycle and relay the returned review."
---

# Review GitHub

For PR work, run the emitted GitHub handoff after the local review reaches
that step. For an assigned local-only task with no remote or PR, skip the
GitHub command and ask the caller to approve the GitHub waiver and any
required hosted CI waiver. After approval, record
`review.py --id <id> --github-result waived --github-note "<reason>"`
and follow any emitted validation reply using the approved waivers.

```powershell
<python> <review-suite-plugin-root>/scripts/review.py --id <id> --github-review
```

Use the installed launcher. Wait for wrapper output before acting.

- Verify each finding before editing.
- Record the GitHub result on the owning local review id: `review.py --id <id> --github-result clean|findings`.
- If the GitHub review lane for a PR is unavailable, use `review.py --id <new-id> --mode deep --cd <repo-root> --base <original-base>` to start one deep review from the same accepted handoff head. Copy the base from the original review status. While still on that head, record `--github-result waived --github-note "GitHub unavailable due to <reason>. Replaced by deep review <new-id>."` on the original id. Fix valid findings and record the GitHub outage on the deep review that reaches the GitHub step.
- Once the approved deep fallback or its linked successor passes review and validation for the current head, run `review.py --id <original-id> --link-github-fallback <deep-root-id> --reason "<approved fallback and why>"` from the same clean worktree and branch. Use the original fallback id named in the GitHub waiver, including after a linked replan.
- After `--github-result findings`, commit the fixes and continue the same review id. Review Suite checks the changed patch before requesting GitHub review again.
- After recording the terminal GitHub result, use the emitted validation reply if checks are still due. If the task requires a deep fallback for a GitHub outage, complete its review and validation and link it before handing off, even if the original waiver already reports `done: true`. For a clean result or an approved no-PR waiver that reports `done: true`, hand off directly with the first seven characters of `accepted_head`. See [review](../review/SKILL.md).
