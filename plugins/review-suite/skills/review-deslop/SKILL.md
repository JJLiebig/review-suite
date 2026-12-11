---
name: review-deslop
description: "Run an explicit one-off simplification review for a completed implementation slice."
---

# Review Deslop

Use only for an explicit cleanup pass. Base and deep reviews include one deslop session before final sign-off. Reply to those findings in the [ordinary review batch](../review/SKILL.md).

```powershell
<python> <review-suite-plugin-root>/scripts/review_deslop.py --cd <repo-root>
<python> <review-suite-plugin-root>/scripts/review_deslop.py --commit <sha> --cd <repo-root>
<python> <review-suite-plugin-root>/scripts/review_deslop.py --commit <from-sha> <to-sha> --cd <repo-root>
```

Use the installed launcher. Both seven-character and full commit SHAs are accepted.

Rules:
- The wrapper returns structured findings. P0/P1 findings indicate material drift. P2/P3 findings propose simplifications.
- Verify findings locally before editing.
- Use `--focus` for a coherence/reset cleanup pass.
- Do not loop this lane until green.
