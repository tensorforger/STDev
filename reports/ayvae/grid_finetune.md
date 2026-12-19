# Steppe–AyVAE · Four-step fine-tuning after 48 hours

2026-12-18 · Eight RTX 5090s · Run `ayvae_grid_v1`

## Result

With four corrected Euler calls the fine-tuned model scored **1.4158
patch FID** on Axis v1 1k, down from 1.6226 for the same sampler at
the end of [pretraining](pretrain.md#final-sampler-sweep).
The original 30-call model scored 1.4362. The 0.0205 difference in
favor of the four-call fine-tune is a single-seed observation.

## Experiment

One copy of the FP32 raw weights from `ayvae_pretrain_v1` step 165,351
trained on all eight GPUs with a fresh AdamW optimizer. The
[earlier 128-update test](../../research/questions/q006_ayvae_sampler.md)
used the 39-hour EMA and included a continuous-time control. Here the
parent is the 48-hour raw model, the batch is eight, and the data cover
the full production resolution range. There was no parallel control
trained for the same 30 minutes. The comparison measures the combined
effect of additional training and time selection.

The [trainer](../../scripts/pipelines/ayvae/finetune_grid.py) draws two
examples at each of 1, 15/19, 5/9 and 5/17, shuffled among ranks.
These are the evaluation times of the four-call sampler with shift 1.25.
Each example predicts the original straight-line velocity at one time.
There is no rollout or teacher generation in the loss. All 502,302,560
parameters train with token weighting, BF16 autocast and gradient
exchange, gradient clipping at 1.0, AdamW betas (0.9, 0.95) and weight
decay 0.05. Peak LR was 0.00002 with warmup over the first 12/128 of
the active budget and linear decay over the last 80/128. One update
triggered clipping. The final evaluation uses raw weights in BF16.

Windows 116–118 had been encoded ahead of the pretrain cursor. They
held 10,752 distinct RGBA pairs, 2,688 per source, retaining the full
aspect and area mix. The timed run took 1,800.84 seconds for 2,143
updates, 17,144 presentations and 366,940,032 target tokens. These included
4,236 4KLSDB, 4,289 ReLAION, 4,305 Danbooru and 4,314 PrismLayersPro.
Input corruption affected 3,443 presentations. HFF dropout was 10%.

## Checkpoint

The R2 object `checkpoints/ayvae_grid_v1/final.safetensors` holds BF16
raw weights, FP32 calibration and model metadata. Size is 1,004,650,728
bytes and SHA-256 is
`b014dfd41f214d5966f139142cac162c08f0ccfde0b5ac21924cf5bb71f37169`.
This is an inference snapshot without optimizer state. All 399 network
tensors were finite and the calibration vectors matched the parent.

## Low-step sweep

All rows use full Axis v1 1k, clean opaque RGB, 512² → 1024², Ay
teacher decoder, seed 0, unit Gaussian noise and null HFF. Each pair
uses matched raw weights before and after the adaptation, identical
noise slots and the indicated sampler settings. Patch FID uses native
256² tiles. The last four columns show the fine-tuned model. The
[commands](../../docs/pipelines/ayvae.md#fixed-grid-fine-tuning-after-pretraining)
use the same predictor as the scheduled pretraining checks.

| Solver | Calls | Shift | Correction | Base patch FID ↓ | Tuned patch FID ↓ | Change | FID ↓ | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Euler | 1 | 1 | 0 | 6.5429 | 5.9600 | -8.91% | 1.3328 | 32.298 | 4.2843 | 1.4629 |
| corrected Euler | 2 | 1.5 | 0.55 | 2.1040 | 1.8851 | -10.41% | 0.9946 | 31.686 | 5.2551 | 1.5632 |
| corrected Euler | 3 | 1 | 0.6 | 1.6985 | 1.4468 | -14.82% | 0.9478 | 31.463 | 5.5392 | 1.6028 |
| Euler | 4 | 1.25 | 0 | 2.1717 | 1.8124 | -16.54% | 0.9399 | 31.811 | 4.9667 | 1.5308 |
| corrected Euler | 4 | 1.25 | 0.55 | 1.6226 | 1.4158 | -12.75% | 0.9591 | 31.291 | 5.7502 | 1.6299 |
| corrected Euler | 6 | 1.25 | 0.55 | 1.5389 | 1.3782 | -10.44% | 0.9946 | 31.179 | 5.8981 | 1.6584 |
| Euler | 8 | 2 | 0 | 1.7177 | 1.5545 | -9.51% | 0.9491 | 31.586 | 5.2965 | 1.5738 |
| corrected Euler | 8 | 1.25 | 0.55 | 1.5143 | 1.3884 | -8.31% | 1.0270 | 31.116 | 5.9936 | 1.6737 |

All eight configurations improved on all five metrics relative to
their matched parent. For four corrected calls, FID fell from 1.0486
to 0.9591, PSNR rose by 0.165 dB and patch FID fell 12.75%. Six
corrected calls gave the best observed patch FID, 4.04% below the
original 30-call result of 1.4362. Six also led eight corrected calls
on all five scores. The 0.0102 patch FID gap between them is small.
Three corrected calls gave 1.4468 with higher PSNR and lower FID than
four or six. This is a useful speed option. One-call patch FID remained
high despite its PSNR, so the run leaves a role for distillation.

The fixed 30-image visual inspection at four corrected calls improved
PSNR on 28 cases, low-resolution MSE on 25 and chroma error on 25.
Mean PSNR rose from 26.174 to 26.550 dB. The largest increase was
on circuit board markings (0843, +2.36 dB). Full predictions and
input/prediction/target crops were verified for each of the eight
configurations. All 80 paired full-set scores matched TensorBoard.

Only one training run and one sampling seed were measured. This test
does not isolate the impact of training at pure noise, or establish
native alpha quality, downstream student quality or translator transfer.
