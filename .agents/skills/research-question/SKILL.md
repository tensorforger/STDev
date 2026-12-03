---
name: research-question
description: Answer a bounded research question ("would X work better than Y here?", "is it worth trying Z?") from existing results, quick dev experiments, or a 1-2 round mini phase, and record the answer in research/questions/. Use for "what would work better" questions that do not need a full autoresearch phase.
---

# Research question

1. Search existing knowledge first: `CONTEXT.md` (sections 3-5: recipe, negatives, VAE facts), `reports/README.md`,
   `research/README.md` and the relevant `research/*/log.md` "Key findings". If the question is already answered,
   answer with the source and numbers and stop (still record it, step 5).
2. Create `research/questions/qNNN_<slug>.md` (next number, format in `research/questions/README.md`) with the
   question, status open, and what would change the decision.
3. Choose the cheapest test that can change the decision:
   - analysis of existing outputs (`outputs/`, logs, tensorboard);
   - a dev experiment in `dev/qNNN_<slug>/` (no training or < 10 min GPU), e.g. latent statistics, a probe, a
     benchmark of an existing checkpoint;
   - a mini phase: 1-2 rounds of training runs. Use the `autoresearch` skill with a reduced budget, either in a new
     phase directory or as extra runs of the matching phase if its benchmark and interface fit.
4. Run it; for GPU jobs follow the long-run rules in `AGENTS.md` (background, notification, no polling).
5. Write the answer: one paragraph with the deciding numbers and confidence, evidence section, what was not tested.
   Update the table in `research/questions/README.md`.
6. If it changes the default recipe or adds a negative, propose a `CONTEXT.md` update to the user (do not write it
   without being asked).
