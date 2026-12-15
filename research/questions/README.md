# Research questions

One file per bounded question: `qNNN_<slug>.md` (3 digit, continue from the highest). Use
`.agents/skills/research-question`. Structure:

```markdown
# qNNN: <question>

Date, asked by, status (open / answered / promoted to phase arNN).

## Answer
One paragraph: the answer, confidence, the deciding numbers.

## Evidence
Existing results (links to logs / reports with numbers), new experiments (`dev/qNNN_<slug>/` scripts, commands,
results tables), what was not tested.
```

Promote a question to a phase (`research/arNN_<topic>/`) when it needs more than ~2 rounds of training runs.

| Question | Status | Answer |
|---|---|---|
| [24 trainer-GPU-hours for H3 video](q001_h3_video_single_trainer.md) | answered | s259m, 90/10 short/long windows, full spatial and corruption mix, 12-hour decay. |
| [Frozen KVAE encoder and local WiT decoder](q002_kvae_wit_decoder.md) | answered | [Round 36](../../reports/vaes/ar09_frozen_decoders.md) reached 6.58 ms and 0.9312 patch_fid with 0133 and a 10M WiT. The released encoder causes tone drift. [Round 37](../../reports/vaes/ar09_responses.md) improved the fast pair to 0.7135 frozen, 0.6553 tuned and 0.6335 with encoder 0146 and decoder 0144 using posterior means. |
| [AyVAE production machine and schedule](q003_ayvae.md) | answered | 8×5090, 32 h base + 16 h parallel branches + 6 h overhead at ~$247. Single-GPU probes and live repricing tool. |
