# Autoresearch 7: learned mean bases for latent translation and upscaling

4x RTX 5090, 5 rounds of 30 min training (4 GPUs each) plus short no-training experiments between rounds (each
<= 10 min). Log: `./research/ar07_mean_bases/log.md`.

## Background

- Autoresearch 6 / H3 pretrain (CONTEXT.md history 23-24): a generative H3-Image -> FLUX.2 latent translator beats the
  native H3 decoder. It generates the normalized residual over a **linear** 3x3 least squares base (R2 0.37).
- Glitch analysis (`reports/h3_translator/residual_distributions.md`, `..._weight_editing.md`): the linear base gets
  colour wrong (3x the colour error of the bilinear base of an upscaler), the residual has to carry large coarse colour
  corrections, and the network sometimes over-corrects (token sized colour blotches). Hypothesis: the linear base is the
  problem, the translation is non-linear.

## Questions (user)

1. Is a simple non-linear base better than the linear base for the translator, all other conditions equal?
2. Train a serious non-linear mean prediction model (MSE regression of the high resolution latent, a smaller copy of
   the Steppe window transformer), then a generator of its residuals (everything that has to be generated). Does the
   scale of the mean model matter as much as the scale of the generator?
3. Does it transfer to general upscalers: the mean from a model instead of bilinear latent upsampling?

## Setup

- Data: `data/training/ar7_4klsdb_20k` (20,128 4KLSDB 1024 center crops, 32 parquet files), packed fp16 arrays
  `latents_h3.npy` [N, 24, 64, 64] (fp32 tiled H3 encoder, posterior mode), `latents_flux2.npy` [N, 32, 128, 128] and
  `latents_flux2_512.npy` [N, 32, 64, 64] (bf16 FLUX.2 VAE of the 1024 image / its bilinear 512 downscale).
  The last 256 valid rows are held out (validation of mean models and residual statistics). Script:
  `scripts/data/encode_ar7_datasets.py`.
- Benchmarks (Axis-V1 1k, unchanged builders): translator `axis_v1_1k_h3_flux2` decoded with the FLUX.2 small
  decoder (AR6 convention); upscaler `axis_v1_1k_flux2_2x` decoded with the full FLUX.2 VAE (AR3 convention).
- Code: `research/ar07_mean_bases/core.py` (one code path; runs differ only in a `RunConfig`), run files
  `research/ar07_mean_bases/runs/run_<ID>.py`, bases `research/ar07_mean_bases/prepare_bases.py` (linear fits, residual statistics, caches of
  mean model predictions on the training set), benchmark `research/ar07_mean_bases/benchmark.py`, rounds
  `./research/infra/start_round.sh ar07_mean_bases 0000 0001 0002 0003+0004` (`+` = sequential runs on one GPU).
- Model family: Steppe-Flux.2 window transformer at the 128x128 target grid (adaLN-zero, shifted 8x8 windows, QK-norm,
  depthwise conv MLP) with a learned source path (pixel shuffle). Sizes: **M** = w384 d12 (47.5M), **S** = w192 d8
  (11.8M). Generator recipe (AR3 / AR6): batch 4, LR 1.7e-3, warmup 1k, linear decay over the last 50%, AdamW
  (0.9, 0.95), wd 0.01, bf16 autocast, max-autotune compile (outside the clock), training sigma logit-normal shift 1;
  sampling 30 Euler steps, shift 2, temperature 1.0, fixed seeds (same data order and noise for every run).
- Bases:
  - `linear`: 3x3 least squares map (translator, R2 0.37); `bilinear`: bilinear latent upsampling (upscaler, R2 0.40).
  - simple non-linear: `conv_mlp` (0.7M, same 3x3 receptive field as the linear base, 3 GELU layers) on top of the
    prior base, MSE.
  - mean models: the window transformer without the noisy input (constant condition), MSE regression on top of the
    prior base (zero initialized head, starts at the prior base).
  - Every generator sees [noisy residual, base] in the stem and the source through the source path, and generates the
    per channel normalized residual (target - base - mean) / std (statistics from training rows). Learned bases are
    cached on the training set with the inference path (bf16) and recomputed at inference (included in latency).
- Metrics: patch_fid (main), fid, PSNR, low_res_mse / ΔE00 roundtrip, latent MSE, and colour glitch counts: 16 px
  tokens whose Lab mean differs from the oracle decode by > 6 / > 10 (per MP) — the glitch proxy of the residual
  distribution report. Speed: batch 1 base + one generator pass (a 1-step student) at 1024 output.

## Schedule

| Round | Slots (GPU 0-3) | Purpose |
|---|---|---|
| 1 | T mean M (0000), T mean S (0001), U mean M (0002), T simple 14 min + U simple 14 min (0003+0004) | all bases (mean models train in parallel) |
| between | refit linear base on full data, cache bases, residual statistics, R2 train / validation, benchmark bases alone (0005 linear, 0006 bilinear, and the trained mean models) | how good are the means |
| 2 | translator generator M with base: linear / simple / mean S / mean M | Q1 and the base scale half of Q2 |
| between | conditional glitch analysis (output error vs base error per token), sampler check on the winner | why |
| 3 | upscaler generator M: bilinear / mean M; translator generator S: linear / mean M | Q3 and the generator scale half of Q2 |
| 4 | cross-fitted mean S folds (0030, 0031), gen S x mean S (0024), U simple base (0025); between: evaluation-only low band from the mean (0040-0043) | confirm |
| 5 | not run (stopped by the user after round 4) | |

Q2 is answered by the 2x3 grid {generator S, M} x {linear, mean S, mean M}: compare the gain from 4x mean model
parameters with the gain from 4x generator parameters. Single run patch_fid noise is ~0.1-0.3 (earlier rounds);
differences below that need a replicate.
