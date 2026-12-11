---
name: review-deslop
description: "Run an explicit one-off simplification review for a completed implementation slice."
---

# Review Deslop

Use only for an explicit cleanup pass. Base and deep reviews include one deslop session before final sign-off. Reply to those findings through the main review command.

```powershell
<python> <review-suite-plugin-root>/scripts/review_deslop.py --cd <repo-root>
<python> <review-suite-plugin-root>/scripts/review_deslop.py --commit <sha> --cd <repo-root>
<python> <review-suite-plugin-root>/scripts/review_deslop.py --commit <from-sha> <to-sha> --cd <repo-root>
```

Use the installed Codex plugin cache root by default. When reviewing Review Suite itself, use the current source checkout only if the user explicitly requests dogfooding unsynced source changes. Never use `%USERPROFILE%\.codex\.tmp\marketplaces\review-suite`.

Rules:
- The wrapper returns structured findings. P0/P1 findings indicate material drift. P2/P3 findings propose simplifications.
- Verify findings locally before editing.
- Use `--focus` for a coherence/reset cleanup pass.
- Do not loop this lane until green.
