# Autoresearch 7 experiment log: learned mean bases (translator and upscaler)

Setup, questions and schedule: `research/ar07_mean_bases/instruction.md`.

## Round 0: data and code (2026-11-29)

- Downloads: FLUX.2-klein-4B VAE, FLUX.2-small-decoder, MiniMax-H3-Image `vae_diffusers`, Axis-V1 1k, 4KLSDB
  `train_x4` files 0-31 (20,128 images at 1024, ~5 min with 8 processes).
- Encoding: `torchrun --nproc_per_node=4 scripts/data/encode_ar7_datasets.py` (H3 fp32 via the exact batched tile encoder of
  the H3 pretrain, ~5.5 img/s per GPU together with two FLUX.2 encodes). Rank 0 also builds both Axis benchmarks with
  the unchanged AR3 / AR6 builders (CPU bound, ~20 min); `dev/autoresearch_7/encode_helper.py` splits rank 0's
  remaining rows over all GPUs afterwards.
- Linear base (3x3 least squares, 4000 training images): translator R2 0.371 train / 0.371 validation (AR6: 0.36);
  bilinear upscaler base R2 0.398 / 0.395. Residual std ~0.74 / 0.73 (validation / train ratio 1.00).
- Fixed before round 1: the compile warm-up passed the same tensor as base and noisy sample, so dynamo guarded on
  the aliasing and recompiled (max-autotune) on the first real step, inside the training clock.

## Round 1: the bases (2026-11-29, 22:04 - 22:45)

| Run ID | Run name | Parent runs | Run purpose |
|---|---|---|---|
| 0000 | translator mean model M (w384 d12, 47.4M), MSE over the linear base | AR6 0001 architecture | learned base, Q2 |
| 0001 | translator mean model S (w192 d8, 11.7M) | 0000 | base scale, Q2 |
| 0002 | upscaler mean model M (47.5M), MSE over bilinear | 0000 | learned base, Q3 |
| 0003 | translator simple base: 0.7M conv MLP, 3x3 receptive field like the linear base, 14 min, batch 16 | - | Q1 |
| 0004 | upscaler simple base (0003 for the upscaler), 14 min | 0003 | Q3 |
| 0005 / 0006 | references: linear base alone / bilinear alone (no training) | - | |

Launched: ./research/infra/start_round.sh 0000 0001 0002 0003+0004 (M models compile ~8 min with max-autotune, S ~3.5 min).

### Round 1 results: the bases alone (deterministic, decoded; translator with the FLUX.2 small decoder, upscaler with the full VAE)

R2 = explained variance of the target latent (`research/ar07_mean_bases/prepare_bases.py`, 4000 training / 256 held-out images).
Token dE = 16 px Lab distance to the oracle decode; dE>6 / dE>10 = such tokens per MP.

| run | base | steps | R2 train / val | patch_fid | fid | PSNR | ΔE00 | latent MSE | dE>6 /MP | dE>10 /MP | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0005 | T linear 3x3 | - | 0.370 / 0.361 | 34.81 | 29.51 | 21.86 | 6.90 | 0.556 | 2359 | 1260 | 0.1 |
| 0003 | T simple conv MLP 0.7M | 108k (b16) | 0.586 / 0.573 | 15.83 | 20.46 | 23.25 | 5.96 | 0.385 | 2058 | 956 | 0.3 |
| 0001 | T mean S 11.7M | 53.8k | 0.744 / 0.733 | 10.18 | 9.22 | 29.12 | 2.59 | 0.238 | 60 | 5.8 | 2.5 |
| 0000 | T mean M 47.4M | 14.0k | 0.751 / 0.740 | 9.72 | 8.83 | 29.15 | 2.60 | 0.232 | 77 | 8.7 | 8.2 |
| 0006 | U bilinear | - | 0.399 / 0.394 | 124.58 | 91.70 | 21.33 | 5.47 | 0.514 | 602 | 136 | 0.0 |
| 0004 | U simple conv MLP 0.7M | 99.8k (b16) | 0.688 / 0.684 | 13.24 | 12.70 | 27.36 | 3.15 | 0.282 | 415 | 78 | 0.2 |
| 0002 | U mean M 47.5M | 13.7k | 0.776 / 0.767 | 7.97 | 5.05 | 30.59 | 1.99 | 0.203 | 14.5 | 0.08 | 8.1 |

References: H3 native decoder 2.47 / 4.37 / PSNR 29.78 / ΔE00 2.29; FLUX.2 small decoder oracle 0.68 / 0.78; upscaler
oracle 0.71, pixel bicubic 8.12 (AR3 / AR6, same benchmark builders).

- The linear translator base is a poor mean: the simple non-linear map with the **same 3x3 receptive field** raises R2
  from 0.36 to 0.57 (MSE -31%), but its colour stays almost as wrong (dE>6: 2058 vs 2359 /MP, PSNR 23.3). The colour
  error of the linear base is a context problem, not (only) a non-linearity problem: both window transformers (large
  receptive field) cut colour failures 30-40x (60-77 /MP) and reach H3-level PSNR (29.1) as plain regressions.
- Mean model scale barely matters at 30 min: M (4x parameters, 3.8x fewer steps) R2 0.740 vs S 0.733, patch_fid 9.7 vs
  10.2, colour equal. Small overfit for both (validation residual std +2.4% over train).
- Upscaler: bilinear latent upsampling explains only 39% (decoded it is unusable, patch_fid 125); the simple 3x3
  base 68%, the mean model 77%. The mean model alone decodes to patch_fid 7.97 / PSNR 30.6, about pixel bicubic
  (8.12), with almost no colour failures.
- Generator residual targets therefore shrink a lot: residual std 0.74 (linear) / 0.60 (simple) / 0.47-0.48 (means)
  for the translator; 0.73 (bilinear) / 0.52 / 0.44 for the upscaler.

## Round 2: translator generator M (47.5M, 30 min) over different bases (2026-11-29, 22:52 - 23:36)

| Run ID | Run name | Parent runs | Run purpose |
|---|---|---|---|
| 0010 | generator M over the linear base | AR6 0001 | reference |
| 0011 | generator M over the simple base (run_0003) | 0010 | Q1 |
| 0012 | generator M over mean S (run_0001) | 0010 | Q2 (base scale) |
| 0013 | generator M over mean M (run_0000) | 0010 | Q2 (base scale) |

Same seed, data order, initialization of shared tensors and sampling noise in every run; all ~13.8k steps.

| run | base (R2 val) | patch_fid | fid | PSNR | ΔE00 | latent MSE | mean token dE | dE>6 /MP | dE>10 /MP | ms base + 1 pass | VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0010 | linear (0.36) | 2.43 | **5.02** | **28.97** | **2.66** | 0.432 | **1.68** | 66.7 | 7.2 | 8.3 | 255 |
| 0011 | simple (0.57) | 2.49 | 5.33 | 28.73 | 2.79 | 0.440 | 1.88 | 92.5 | 14.3 | 8.4 | 256 |
| 0012 | mean S (0.73) | 2.45 | 5.83 | 28.32 | 2.78 | 0.412 | 1.77 | 63.3 | 6.3 | 10.4 | 278 |
| 0013 | mean M (0.74) | 2.44 | 5.80 | 28.28 | 2.81 | 0.407 | 1.84 | 80.2 | 8.4 | 16.2 | 349 |

Conditional colour failure, P(token dE > 6) x 1e-4 binned by the linear base's token error (`conditional_glitch.py`):

| run | base dE 0-3 | 3-6 | 6-10 | 10-15 | > 15 |
|---|---|---|---|---|---|
| 0010 linear | 14.5 | 54.0 | 112 | 223 | 615 |
| 0011 simple | 37.4 | 108 | 187 | 317 | 696 |
| 0012 mean S | 18.7 | 52.0 | 112 | 214 | 560 |
| 0013 mean M | 19.1 | 68.7 | 147 | 267 | 707 |
| 0001 mean S alone | 17.9 | 27.8 | 80 | 173 | 663 |
| 0000 mean M alone | 8.9 | 47.3 | 116 | 252 | 784 |

(token share per bin 0.16 / 0.24 / 0.28 / 0.19 / 0.13)

- **Q1 at this budget: no.** The simple non-linear base is slightly worse than the linear base on every metric
  (patch_fid +0.06 within noise, fid +0.31, PSNR -0.24, colour failures +39%). Better mean R2 does not translate into
  a better generator.
- **Learned mean bases do not help either**: patch_fid is equal (2.43-2.49, within single run noise), while fid, PSNR and
  ΔE00 get monotonically *worse* with a stronger base (fid 5.02 -> 5.33 -> 5.8). Mean S vs mean M makes no difference
  (2.45 vs 2.44), consistent with the near equal R2 of the two means. The pipelines with a learned base cost 2x the
  training compute and +2 / +8 ms per pass.
- Colour failures: the generator's failure curve is almost the same for every base and equal to that of a plain
  regression (mean S alone: 60 /MP, generator over linear: 67 /MP). At 30 min the colour error rate is a property of
  how well any model of this budget can infer colour from H3 latents, not of the base. The over-correction regime of
  the long-trained model (3.8 /MP on Axis) is not reached here; this is the main caveat of Q1.
- Possible reasons why the stronger base is slightly worse in fid / PSNR: (1) the mean models overfit their training
  set a little (validation residual std +2.4%), so the generator learns residuals of a base that is better on training
  data than at test time; (2) the generator has to model a residual whose distribution depends on the mean model's
  own errors. To be checked: out-of-fold (cross-fitted) base caches, and the generated residual magnitude.

## Round 3: upscaler generator over the mean, generator scale (2026-11-29 23:37 - 2026-11-30 00:20)

| Run ID | Run name | Parent runs | Run purpose |
|---|---|---|---|
| 0020 | upscaler generator M over bilinear (Steppe parameterization) | AR3 0016 | Q3 reference |
| 0021 | upscaler generator M over the upscaler mean M (run_0002) | 0020 | Q3 |
| 0022 | translator generator S (11.8M, w192 d8) over linear | 0010 | Q2 (generator scale) |
| 0023 | translator generator S over mean M (run_0000) | 0022 | Q2 |

| run | task / base | steps | patch_fid | fid | PSNR | ΔE00 | latent MSE | mean token dE | dE>6 /MP | ms base + 1 pass |
|---|---|---|---|---|---|---|---|---|---|---|
| 0020 | U, bilinear | 14.0k | 2.46 | **2.85** | **29.68** | **2.08** | 0.379 | 0.85 | 2.7 | 8.2 |
| 0021 | U, mean M | 13.9k | **2.28** | 3.20 | 29.54 | 2.14 | 0.374 | 0.97 | 5.2 | 16.0 |
| 0022 | T gen S, linear | 53.3k | 2.80 | **5.48** | **28.78** | **2.71** | 0.461 | 1.71 | 80.6 | 2.5 |
| 0023 | T gen S, mean M | 53.5k | **2.59** | 5.60 | 28.54 | 2.77 | 0.411 | 1.77 | 80.7 | 10.5 |

References: upscaler oracle 0.71, pixel bicubic 8.12, AR3 best 30 min model 2.45 (40k images, ReLAION + 4KLSDB);
H3 native decoder token dE 1.18, dE>6 5.6 /MP, dE>10 0.24 /MP (`dev/autoresearch_7/h3_reference_tokens.py`).

- Same pattern in all three settings: a learned mean base lowers patch_fid where the generator is weak (upscaler
  -0.18, generator S -0.21; generator M translator: 0) but makes fid, PSNR and ΔE00 slightly worse every time.
- Generator scale (linear base): S -> M = patch_fid 2.80 -> 2.43 (-0.37), with 4x the parameters (3.8x fewer steps).
  Mean scale (generator M): S -> M = 2.45 -> 2.44. With generator S, a mean M base recovers -0.21 of that gap, at
  10.5 ms per pass vs 8.3 ms for generator M over linear.

### Between rounds 3 and 4: what does the generator do with the base? (`residual_magnitude.py`, 200 Axis images)

rms ratio = rms(prediction - base) / rms(target - base); corr = correlation of generated and true residual;
low band = 4x4 average pooled (>= 32 px), high = the rest.

| run | base | rms all | rms low | rms high | corr all | corr low | corr high |
|---|---|---|---|---|---|---|---|
| 0010 | T linear | 0.95 | 0.94 | 0.95 | 0.58 | 0.78 | 0.43 |
| 0013 | T mean M | 0.92 | 0.87 | 0.93 | 0.05 | 0.07 | 0.05 |
| 0022 | T gen S, linear | 0.95 | 0.95 | 0.94 | 0.55 | 0.75 | 0.40 |
| 0023 | T gen S, mean M | 0.92 | 0.86 | 0.93 | 0.04 | 0.04 | 0.04 |
| 0020 | U bilinear | 0.97 | 0.98 | 0.97 | 0.62 | 0.78 | 0.56 |
| 0021 | U mean M | 0.93 | 0.90 | 0.94 | 0.01 | 0.02 | 0.01 |

- Over a learned mean the generator cannot predict anything more of the residual (correlation ~0, as it should be for
  a good mean), so it **samples** the whole residual, including its low band at ~0.87-0.90 of the true rms. That low
  band is the mean model's colour / shading error: the generator adds random coarse colour variations of the same size
  instead of correcting them. This is the likely cause of the worse fid / PSNR / ΔE00, and it is the opposite of the
  hoped-for effect on colour.
- Over the linear / bilinear base the generator itself explains the coarse part (low band correlation 0.78): it is an
  implicit mean model, already as good as the explicit one at this budget.
- Next (no training): keep the mean's low band and take only the generator's high band (runs 0040-0042, evaluation
  only); and the cross-fitted base (round 4) for the train / test mismatch of the mean.

## Round 4: cross-fitted base, grid completion, upscaler simple base (2026-11-30, 00:25 - 01:10)

| Run ID | Run name | Parent runs | Run purpose |
|---|---|---|---|
| 0030 / 0031 | translator mean S trained on fold 0 / fold 1 (row % 2) | 0001 | cross-fitted (out-of-fold) base "run_0030+run_0031" |
| 0024 | translator generator S over mean S (run_0001) | 0023 | completes the Q2 grid |
| 0025 | upscaler generator M over the simple base run_0004 | 0020 | Q3, simple base |

Evaluation only (no training, between rounds): 0040 / 0041 / 0042 = weights of 0013 / 0021 / 0023 with the generated
residual's low band (4x4 average pooled, bilinear back, >= 32 px) removed, i.e. coarse colour from the mean, detail from
the generator; 0043 = 0013 with the initial noise's 4x4 block mean scaled by 0.5 (lower temperature for the coarse part
only). All with the training-time sampler otherwise.

| run | setting | patch_fid | fid | PSNR | ΔE00 | latent MSE | mean token dE | dE>6 /MP | dE>10 /MP | ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 0010 | T gen M, linear | 2.43 | **5.02** | **28.97** | **2.66** | 0.432 | 1.68 | 66.7 | 7.2 | 8.3 |
| 0013 | T gen M, mean M | 2.44 | 5.80 | 28.28 | 2.81 | 0.407 | 1.84 | 80.2 | 8.4 | 16.2 |
| 0040 | 0013, low band from mean | **2.37** | 5.47 | 28.48 | 2.69 | 0.381 | **1.63** | **50.5** | **4.8** | 16.2 |
| 0043 | 0013, low band noise x0.5 | 2.42 | 5.47 | 28.49 | 2.70 | 0.380 | 1.65 | 55.8 | 5.4 | 16.2 |
| 0022 | T gen S, linear | 2.80 | 5.48 | **28.78** | 2.71 | 0.461 | 1.71 | 80.6 | 12.1 | 2.5 |
| 0024 | T gen S, mean S | 2.67 | 5.54 | 28.57 | 2.73 | 0.417 | 1.69 | 62.6 | 9.3 | 4.9 |
| 0023 | T gen S, mean M | 2.59 | 5.60 | 28.54 | 2.77 | 0.411 | 1.77 | 80.7 | 11.0 | 10.5 |
| 0042 | 0023, low band from mean | **2.52** | **5.29** | 28.58 | **2.68** | 0.384 | **1.62** | **50.7** | **5.3** | 10.5 |
| 0020 | U, bilinear | 2.46 | 2.85 | **29.68** | **2.08** | 0.379 | **0.85** | **2.7** | 0.10 | 8.2 |
| 0025 | U, simple base | 2.48 | **2.80** | 29.66 | 2.10 | 0.387 | 0.93 | 3.9 | 0.16 | 8.4 |
| 0021 | U, mean M | 2.28 | 3.20 | 29.54 | 2.14 | 0.374 | 0.97 | 5.2 | 0.20 | 16.0 |
| 0041 | 0021, low band from mean | **2.27** | 3.11 | 29.65 | 2.09 | 0.352 | 0.88 | 2.9 | 0.09 | 16.0 |
| 0030 / 0031 | fold mean models alone | 10.23 / 9.94 | 9.30 / 9.09 | 29.00 / 29.06 | 2.62 / 2.60 | 0.240 / 0.238 | | | | |

- **Cross-fitting is not needed**: the out-of-fold base has the same train / validation gap as the full data model
  (R2 0.741 / 0.732, residual std ratio 1.022 vs 1.025), and the half data fold models are as good as the full data
  mean S (patch_fid 9.9-10.2, R2 equal). The gap is a harder held-out shard, not overfitting; the mean models are not
  data limited at 20k images. The planned generator over the cross-fitted base (0050) was dropped.
- **Taking the low band from the mean recovers about half of the mean-base fid / PSNR loss** and gives the lowest
  colour failure rate of all runs (dE>6: 50 /MP vs 67 linear, 80 mean base): 0040 patch_fid 2.37 / fid 5.47 vs 0013
  2.44 / 5.80 (linear 2.43 / 5.02). With generator S it beats the linear base on patch_fid, fid, ΔE00 and colour
  failures (0042 vs 0022: 2.52 vs 2.80, 5.29 vs 5.48), PSNR -0.2 dB. Halving only the coarse noise (0043) does about
  the same: the coarse part of the residual should not be sampled at full temperature.
- Q2 grid: with generator S, mean M > mean S > linear on patch_fid (2.59 / 2.67 / 2.80); with generator M all equal.
- Upscaler simple base: no effect (2.48 / 2.80 vs 2.46 / 2.85), although its R2 is 0.68 vs 0.39 for bilinear.

Stopped before round 5 (user decision).

## FINAL SUMMARY (autoresearch 7, 4 rounds of 4 x 30 min, 2026-11-30)

Setting: 20k 4KLSDB images, 30 min per run on one RTX 5090, generators 47.5M (M) / 11.8M (S), mean models 47.4M / 11.7M,
Axis-V1 1k benchmark, single seed per configuration (patch_fid noise of a single run ~0.1-0.3 in earlier rounds; no
replicates were run here, so patch_fid differences below ~0.2 are not established).

### Answers

1. **Simple non-linear base vs linear base (translator), all else equal: no gain.** A 0.7M conv MLP with the linear
   base's 3x3 receptive field explains much more of the target (R2 0.57 vs 0.36), but its colour is almost as wrong
   (2058 vs 2359 failing tokens /MP decoded alone), and the generator over it is slightly worse on every metric
   (patch_fid 2.49 vs 2.43, fid 5.33 vs 5.02, colour failures +39%). The linear base's colour error is a context
   problem: only the large receptive field mean models fix it (30-40x fewer colour failures as plain regressions).
2. **Serious mean model + residual generator.** The mean models are good regressors (R2 0.73-0.74 translator, 0.77
   upscaler; decoded alone translator PSNR 29.1 = H3 native level, upscaler patch_fid 8.0 = pixel bicubic level).
   But as a base they help only a weak generator, and only on patch_fid:
   - generator M: linear 2.43, mean S 2.45, mean M 2.44 (no gain); generator S: linear 2.80, mean S 2.67, mean M 2.59.
   - **Base scale matters much less than generator scale**: 4x mean parameters change patch_fid by 0.01 (gen M) /
     0.08 (gen S); 4x generator parameters by 0.37 (linear base) / 0.15 (mean M base). At this budget the mean model
     saturates early (S = M in R2), the generator does not.
   - fid, PSNR and ΔE00 get slightly worse with a learned base in every pair, because the generator, unable to predict
     anything more of the residual, samples its whole low band (the mean's coarse colour error) at full temperature.
     Taking the low band from the mean (or halving its sampling noise) recovers about half of that and gives the lowest
     colour failure rate; with generator S it then beats the linear base on everything but PSNR.
   - Cost: the learned base doubles training compute and adds 2.4 ms (S) / 8 ms (M) per pass at 1024.
3. **Upscaler (bilinear -> learned mean): patch_fid -0.18 (2.46 -> 2.28, 2.27 with the mean's low band), fid +0.26 /
   +0.36, PSNR -0.03 to -0.14.** Within the single run noise band for patch_fid and with worse fid: not a clear win at
   equal generator compute, and it is not compute matched (a second 47.5M model trained for 30 min, +8 ms per pass).
   The simple 3x3 non-linear base does nothing for the upscaler either.

### What we learned beyond the questions

- A generator over a simple fixed base is already an implicit mean model as good as an explicit one of the same budget
  (low band correlation with the true residual 0.78 over linear / bilinear, 0.02-0.07 over a learned mean).
- R2 of a base does not predict generator quality; what matters is whether the residual left to the generator is
  "detail" (sample it) or "unknown coarse colour" (sampling it hurts).
- At 30 min every translator fails on colour ~10x more often than the native H3 decoder (60-90 vs 5.6 tokens /MP with
  dE > 6), base-independent; the conditional failure curves are the same for generators and plain regressions. The
  deterministic point glitches of the long-trained model (same spots for every translator seed) are a different
  regime that this budget cannot reach.

### Open questions

1. Does a mean base help at long training, where the generator is no longer weak? Round 3 / 4 suggest the gain shrinks
   with generator strength; the direct test is a fine-tune of the 192M translator on a mean base residual (with the
   low band from the mean) and a glitch evaluation set at 2-4 MP.
2. The production glitches are deterministic local over-corrections on unusual inputs, not sampling. Is the fix data
   at the failing content scale (2-4 MP photos / H3 generations, `reports/h3_translator/resolution_glitches.md`) rather
   than the base? Needs the labelled glitch set; Axis patch_fid and the 16 px dE count do not see them.
3. Training-time version of "colour from the mean, detail from the generator": train the generator on the high-pass
   residual only (or with lower noise on the coarse band) instead of removing the low band after sampling.
4. Seed replicates for the patch_fid gains of the mean base with weak generators (upscaler -0.18, generator S -0.21)
   and a compute matched control (linear base generator with the mean's training time added).
5. Why does the remaining PSNR / fid gap to the linear base persist after removing the low band (28.48 vs 28.97 dB)?
   The 4x4 split is arbitrary; the mid band may carry the same effect.
