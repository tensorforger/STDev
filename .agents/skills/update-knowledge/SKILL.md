---
name: update-knowledge
description: Record results in the project's knowledge files - reports/, research logs, research questions, docs/, and the CONTEXT.md current-state table - following the repository rules on what goes where. Use after any experiment, training stage or benchmark that produced numbers, and when the user asks to "write a report" or "add to CONTEXT".
---

# Updating project knowledge

Where things go:

| Content | Place | Who decides |
|---|---|---|
| round-by-round evidence of a phase | `research/arNN_<topic>/log.md` | agent |
| answer to a bounded question | `research/questions/qNNN_<slug>.md` | agent |
| setups, tables, final numbers of a stage or study | `reports/<subject>/<topic>.md` + row in `reports/README.md` | agent |
| how to run / port a pipeline, pitfalls, throughputs | `docs/pipelines/<model>.md`, `docs/*.md` | agent |
| current state table (status, canonical numbers, artifacts) | `CONTEXT.md` section 2 | agent, following the rules under the table |
| history blocks, default recipe, negatives, open problems, plan | `CONTEXT.md` other sections | only when the user asks |

Rules:
- Numbers always name the benchmark set, weights (raw / EMA), sampler and hff setting, and come with a reference
  row (bicubic, oracle, native decoder, previous best).
- Link instead of copying: `CONTEXT.md` links reports, reports link logs and code entry points.
- Never rewrite old numbers; add a dated update.
- Paths follow `docs/storage.md`; mention R2 run names for weights, not local paths (machines are not persistent).
- Report status in `reports/README.md`: current, reference, superseded (name the successor), legacy.
- A `CONTEXT.md` history block (when asked): next number, title with date and hardware, setup in one line, key
  numbers, decision, links. Short paragraphs only.
