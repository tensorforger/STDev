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
| [Why do seven AyVAE heads prefer the same 2×2 slot?](q004_ayvae_offsets.md) | answered | Mixing matching positions across cells retained 96.8% of their measured loss benefit with learned weights, 74.6% with equal weights. Test +0.75 on even/even relative logits at initialization. |
| [Can BanDiT replace the small AyVAE students?](q005_ayvae_bandit.md) | answered | Keep AR11’s independent compact students. Even one head and one MLP channel per base block cost 0.543 TFLOP per call versus 0.412 for the proposed RGBA tiny student. |
| [Should AyVAE finish pretraining on a four-step grid?](q006_ayvae_sampler.md) | answered | 30 Euler calls led at 1.5062 patch FID. Four corrected calls gave 1.5436 after fixed-grid tuning versus 1.6270 for continuous tuning. Preserve the general base. |
| [Does AyVAE benefit from exact sampler times?](q007_ayvae_noise.md) | answered | Four-call patch FID was 1.4180 with two pure-noise examples per eight, 1.4318 grid, 1.5508 Plateau and 1.6071 continuous. |
| [Initial noise and boundary errors](q008_initial_noise.md) | answered | Lower variance explains clipping gains. Selecting the closest of eight outputs to their mean cut crop edge MSE by 5.39%. |
| [Parallel compact AyVAE student timing](q009_student_time.md) | answered | Budget five hours for two pruned students with 3 shared generators, 4 larger-model trainers and 1 smaller-model trainer. |
| [Compact AyVAE DMD](q010_ayvae_dmd.md) | answered | Double weight led on patch FID for both sizes. Half weight led the refinements on whole-image FID. |
| [Translator group timing](q011_translator_time.md) | answered | 10h52m projected. A 35-minute base could fit before full evaluation. |
| [Direct 100M FLUX.2 translator](q012_direct_flux_100m.md) | answered | Two-call warm flow reached 0.7860 patch FID. Four calls gained little. Neither direct objective matched 502M. |
| [Which Taiga component should be tuned?](q013_taiga_components.md) | answered | Translator-only recovered 96% and 77% of the joint patch FID gain on H3 and FLUX.2 at matched LR. At 2e−5 it led H3 and tied FLUX.2 on Axis, then led both on reserved photos. |
