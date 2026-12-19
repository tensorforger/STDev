# Steppe–AyVAE edge fine-tune

2026-12-18 · `ayvae_edge_v1` · eight RTX 5090 GPUs

## Results

The six-call EMA model gave the lowest patch FID at 1.3636. Four calls gave 1.3991. Three calls with raw weights gave the lowest full-image FID at 0.9471. Raw and EMA patch FID differed by less than 0.0006 at three through six calls. These are single-seed comparisons.

Axis v1 1k opaque RGB 512→1024, seed 0, teacher decoder, null HFF, standard Gaussian inference noise and corrected Euler. Reference columns show raw [parent](pretrain.md) and [previous eight-GPU grid](grid_finetune.md) patch FID. Each new cell lists raw / EMA.

| Calls | Shift / correction | Parent | Grid | Edge patch FID | Edge FID | Edge PSNR |
|---|---|---:|---:|---:|---:|---:|
| 2 | 1.5 / .55 | 2.1040 | 1.8851 | 1.8547 / 1.8478 | .9880 / .9921 | 31.721 / 31.732 |
| 3 | 1 / .60 | 1.6985 | 1.4468 | 1.4352 / 1.4352 | .9471 / .9519 | 31.496 / 31.508 |
| 4 | 1.25 / .55 | 1.6226 | 1.4158 | 1.3994 / 1.3991 | .9600 / .9632 | 31.324 / 31.337 |
| 6 | 1.25 / .55 | 1.5389 | 1.3782 | 1.3642 / 1.3636 | .9968 / .9978 | 31.187 / 31.200 |

The earlier grid run used half the active time and different noise sampling. These scores cannot isolate which change helped. See the [matched trials](noise_sampling.md). Native transparency and HFF-conditioned inference remain unvalidated here.

## Run and verification

The [one-hour schedule](../../docs/pipelines/ayvae.md#one-hour-endpoint-fine-tune) started from FP32 raw step 165351. Each batch contained two σ = 1 examples and six original logit-normal draws. All 4,201 updates passed that check. Fresh AdamW with betas (0.9, 0.95), weight decay .05, gradient clipping at 1, EMA decay .995 and 100-update warmup. LR peaked at 2e-5 after 337.5 seconds, held through 1,350 seconds and decayed linearly to zero at 3,600 seconds. Last applied LR was 4.34e-9. All losses were finite. One update triggered clipping.

3,602.02 active seconds, 728,802,496 tokens and 33,608 presentations over 10,752 cached RGBA pairs (3.13 passes). The four sources contributed 8,437 4KLSDB, 8,431 ReLAION, 8,430 Danbooru and 8,310 PrismLayersPro examples. Retained the full size and aspect mix, input corruption and 10% HFF dropout. Recovery smoke resumed at step two. Inference snapshots at steps 1054, 2129, 3184 and 4201.

R2 bucket `checkpoints`, prefix `ayvae_edge_v1/`, upload sizes verified.

- `final.safetensors` contains raw and EMA BF16 networks with four FP32 statistics tensors. All 802 tensors matched the local recovery state after casting and passed finite checks.
- `checkpoint_000004201.pt` holds FP32 weights, EMA, optimizer and RNG state. `finished.json` identifies the run.
- Local `outputs/analysis/ayvae_edge_v1/sampler_4201/` has all eight metric files. All 240 visual sample PNGs passed verification. Under `outputs/training/ayvae_edge_v1/benchmarks/`, each sampler has a visual gallery.
