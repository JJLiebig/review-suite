---
name: review-suite
description: Run Review Suite local review, plan review, simplification review, and GitHub review from an installed skill.
---

# Review Suite

This skill includes the Review Suite Python engine at `plugins/review-suite/`.
Use a Python 3.14.7+ interpreter and resolve paths relative to this `SKILL.md`:

| Task | Read the existing workflow | Entry point |
| --- | --- | --- |
| Local review or status | `plugins/review-suite/skills/review/SKILL.md` | `plugins/review-suite/scripts/review.py` |
| Plan review | `plugins/review-suite/skills/review-plan/SKILL.md` | `plugins/review-suite/scripts/review_plan.py` |
| One-off simplification | `plugins/review-suite/skills/review-deslop/SKILL.md` | `plugins/review-suite/scripts/review_deslop.py` |
| Manual GitHub review | `plugins/review-suite/skills/review-github/SKILL.md` | `plugins/review-suite/scripts/review.py` |

Read the matching workflow and use the installed scripts. For ordinary local
review, follow the two commands in the
[review workflow](plugins/review-suite/skills/review/SKILL.md) and the next
action printed by the launcher. `done: accepted <7-char sha>` is enough for
worker handoff.

In the workflows, `<review-suite-plugin-root>` is the installed
`plugins/review-suite/` directory or marketplace plugin root. The default
review backend, plan review and one-off deslop require Codex CLI. Local
review supports configured OpenCode and Claude backends.
