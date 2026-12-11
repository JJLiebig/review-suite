# Review strategy

Public modes describe risk, not model experiments:

| Mode | Use | Ladder |
| --- | --- | --- |
| `fast` | UI-only, local presentation, and other small, well-tested changes | Dual configured base-model review; no cleanup; at most two local rounds |
| `base` | Everything else | Optional base Arena rounds, dual configured base-model review with reviewer conversations, one deslop pass, single configured final sign-off, GitHub review |
| `deep` | Billing, authentication/login, authorization/security, database integrity or migrations, concurrency, and similarly critical logic | Dual configured base-model review with reviewer conversations, optional deep Arena rounds, dual configured deep-model review with reviewer conversations, one deslop pass, single configured final sign-off, GitHub review |

Omitting `--mode` creates a `base` review. Risk wins over labels: a UI change
that crosses a trust or data-integrity boundary is not `fast`.

Arena is opt-in. Stable profiles omit Arena steps when it is disabled or their
configured loop count is zero. Discovery pools, historical ratings, and manual
calibration remain available, but stable profiles do not run fixed discovery
brawls. The caller grades Arena output; Review Suite does not automatically
select or promote models.

The [generated workflow diagram](review-workflow.md) shows the sequences,
reviewer models, and optional Arena rounds from the shipped defaults.

Arena uses its mixed-model roster when enabled. GitHub review uses the GitHub
Codex service; these model settings do not select its model. Workers reply to each finding after committing and validating fixes.
Accepted P0/P1 fixes start a fresh correctness round. For other replies, Review
Suite resumes the reviewer that filed the finding. A rejection the reviewer
maintains goes to the caller for a decision. Fast mode allows at most two rounds
and requires escalation when blocking findings remain.
Deslop runs once per base/deep cycle, before final sign-off. It checks whether
the change meets the frozen brief and proposes simplifications, including
removing whole mechanisms. Reply to its findings through the same conversation.
The original deslop reviewer confirms fixes of every severity. Later final
sign-off or GitHub fixes do not restart the pass.

Base and deep correctness reviews use their configured models. Plan review and cleanup inherit from `base` unless overridden per job. Both base
and deep have a single final sign-off configured by `[jobs.final_signoff]`
(default: `gpt-6.2-astra` at `xhigh`).
See [model settings](../README.md#settings) and the [Arena maintainer guide](arena.md).
