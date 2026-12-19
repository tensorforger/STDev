# AyVAE one-step rectified flow distillation

2026-12-18 · `ayvae_rf_v1` · Eight RTX 5090 GPUs

## Teacher substitution

The one-call EMA model is a candidate for bulk generation. Keep a six-step reference subset for guided targets, particularly illustrations and transparent layers. The measured patch FID penalty was 5.96–7.31% relative to the teacher. No smaller model has yet been trained from this student.

Axis v1 1k opaque RGB 512→1024 with the Ay teacher decoder, seed 0, T1. [Edge EMA](edge.md) uses six corrected Euler calls, shift 1.25 and correction 0.55. The student uses one Euler call, shift 1. Target HFF is measured from the high-resolution reference and is unavailable from a standalone low-resolution input. Each cell gives teacher EMA / student EMA / student raw.

| HFF and CFG | Patch FID | FID | PSNR |
|---|---|---|---|
| Null, 1 | 1.3636 / 1.4533 / 1.4520 | .9978 / 1.0713 / 1.0720 | 31.200 / 31.192 / 31.183 |
| Target, 1 | 1.3012 / 1.3963 / 1.3967 | .9797 / 1.0652 / 1.0633 | 31.206 / 31.196 / 31.182 |
| Target, 1.5 | 1.3432 / 1.4233 / 1.4260 | .9879 / 1.0698 / 1.0716 | 31.186 / 31.188 / 31.169 |

[Timing and sensitivity](../../scripts/analysis/ayvae_scaling/rf_speed.py) used EMA, batch four, fixed HFF 0.6, warm GPU and 10 timed repeats. Median milliseconds per latent image were 813.28 vs 136.23 at CFG 1 and 1633.52 vs 136.17 at 1.5. This excludes VAE, storage and preprocessing. The teacher uses sequential positive and negative evaluations when guided.

On 32 examples outside the RF set (eight per source, measured HFF), compare the normalized latent change when CFG moves from 1 to 1.5 with source and noise fixed. The median student/teacher change norm ratio was 1.20, median cosine 0.372. Median cosine by source was 0.631 ReLAION, 0.581 4KLSDB, 0.290 Prism and 0.069 Danbooru. This small diagnostic measures direction, not perceptual quality. Transparent output fidelity remains unverified. Full Axis uses one seed.

## Method

[Generation](../../scripts/pipelines/ayvae/rf_pairs.py) used the Edge step 4201 EMA network on windows 116–118. The first 376 null pairs were retained after stopping the original null-only job. The revised scheduler interleaved them into a stratified [FLUX.2 distribution](../../src/stdev/pipelines/flux2/distill/config.py). Audited 5,920 unique pairs including 1,509 ReLAION, 1,483 4KLSDB, 1,468 Danbooru and 1,460 Prism. 592 null, 2,664 measured and 2,664 uniform random HFF. Half of non-null pairs used uniform CFG in [1,2] against null HFF before each solver correction. Each pair contains the raw source, FP16 standardized teacher residual and condition. The Gaussian draw is recreated from the source digest.

The [student](../../src/stdev/pipelines/ayvae/rf.py) starts at the teacher FP32 EMA weights with the FLUX.2 zero-initialized guidance projection. It has 502,696,800 parameters. The [trainer](../../scripts/pipelines/ayvae/rf_train.py) regresses noise minus teacher residual at σ = 1 on every update. AdamW, batch eight, token-weighted, peak LR 0.0003 after 50 updates with linear decay over the final half, weight decay .01, gradient clipping 1, EMA .995 with 100 warmup updates.

Generation used 1,182.4 budgeted seconds, including an estimated 55 seconds for the interrupted initial generation. Training used 2,418.6 seconds, 2,810 updates, 22,480 presentations, 486,581,120 tokens and 3.80 passes. Setup, code changes, saves and evaluation were outside the active budget. First and last 100 update mean losses were .08978 and .01313. All finite, two clipped gradients.

## Files

R2 `checkpoints/ayvae_rf_v1/` has `final.safetensors`, `checkpoint_000002810.pt` and `finished.json`. Upload sizes verified. Both networks and calibration match the recovery file after casting. The local RF set is under `data/cache/pairs/ayvae_rf_v1/`. The [pipeline guide](../../docs/pipelines/ayvae.md#one-step-rf-with-guidance) covers reproduction. Metrics under `outputs/analysis/ayvae_rf_v1/sampler_2810/` and `outputs/analysis/ayvae_edge_v1/sampler_4201/`.
