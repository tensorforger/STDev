# q006: Should Steppe–AyVAE finish pretraining on a fixed four-step grid?

2026-12-17 · Asked by the user · Answered for the 39-hour EMA.

## Answer

Keep continuous pretraining for the shared base and test a short
four-call specialization on a copy of the final EMA. At step 143,062
the 30-call Euler recipe led on patch FID (1.5062). Fixed-time
adaptation reduced four-call patch FID from 1.6418 to 1.5436 versus
1.6270 for a paired continuous control. Confidence is moderate for
this short adaptation on this checkpoint. The best timing for a
specialization and the impact on distillation remain open.

## Evidence

[AR11 sampler comparison](../ar11_ayvae/log.md#short-sampler-validation-on-full-axis) on the smaller model.

### Inference sweep

The parent is the step 143,062 EMA of `ayvae_pretrain_v1` at 39.028 hours,
with 502M parameters. Each row uses the same 1,000 Axis v1 clean RGB pairs,
512² to 1024², native 256² patches, the Ay teacher decoder, unit noise,
seed 0 and null HFF. Use [the production sampler](../../src/stdev/pipelines/ayvae/sampling.py)
for the reference. The variable-step version reproduced all eight
decoded tensors in the first batch exactly at the reference settings.

| Method | Calls | Shift | Correction | Patch FID ↓ | FID ↓ | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Production corrected Euler | 4 | 1.25 | 0.55 | 1.6418 | 1.0820 | 31.090 | 6.0530 | 1.668 |
| Corrected Euler | 8 | 1.25 | 0.55 | 1.5855 | 1.1442 | 30.970 | 6.2877 | 1.708 |
| Corrected Euler | 16 | 1.25 | 0.55 | 1.5533 | 1.2060 | 30.981 | 6.3457 | 1.723 |
| Canonical Euler | 30 | 2 | 0 | 1.5062 | 1.1327 | 31.156 | 6.0696 | 1.684 |

At fixed shift and correction, moving from four to sixteen calls lowered
patch FID by 5.39% while worsening all four secondary metrics. The 30-call
recipe had 8.26% lower patch FID than four calls, compared with a near tie
on AR11's 47.57M model. The 30-call row changes shift and solver too.
Four calls gave the lowest whole-image FID and roundtrip errors. The
teacher's quality advantage at 30 calls does not establish that spending
7.5 times as many calls per pair helps distillation on a fixed budget.

### Fine-tuning design

The [production objective](../../src/stdev/pipelines/ayvae/pretrain/trainer.py)
draws a logit-normal time per example. For the fixed arm, shuffle
1, 15/19, 5/9 and 5/17 within each batch of four. These are the shifted
times at which the model is called. Zero is only the endpoint.
Both arms use the same straight interpolation from true residual to
Gaussian noise and the same velocity target. This tests discrete time
sampling without unrolling the four-call solver or distilling a teacher.

### Paired adaptation at 39.028 hours

Two independent copies start from the same BF16 EMA snapshot converted
to FP32. Fit the full model in eager mode, BF16 autocast, 128 updates,
batch four. Fresh AdamW, betas (0.9, 0.95), weight decay 0.05, clip
norm 1.0. At zero-based update i use LR 0.00002 times the minimum of
1, (i+1)/12 and (128−i)/80. Score the final raw weights converted to BF16.
Both runs use 512 pairs once, in identical order, 128 per source from
committed windows 95–97. These windows were ahead of the parent at
snapshot time. Restrict each target to at most 16,384 tokens, retaining
varying shapes, RGBA, the original corruptions (106/512) and HFF with
10% dropout. Total 4,616,576 target tokens. Weight each image loss by
its fraction of batch tokens. Noise and masks match across arms. Each
row draws noise, a standard normal and a uniform in sequence from a
CUDA generator seeded with 141011 plus the zero-based row index. Use
the sigmoid of the normal for the control, or replace it with the
shuffled grid value (Python random seed 4511). The fixed arm takes
164.7 s of training, the control 163.9 s, excluding setup and evaluation.

| Axis v1 1k, 4 corrected calls | Patch FID ↓ | FID ↓ | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|---:|---:|
| Original EMA | 1.6418 | 1.0820 | 31.090 | 6.0530 | 1.668 |
| Continuous fine-tune | 1.6270 | 1.0706 | 31.053 | 6.0570 | 1.673 |
| Fixed-grid fine-tune | 1.5436 | 1.0512 | 31.220 | 5.9928 | 1.667 |

All three use the reference settings above. The fixed arm improved all
five metrics on this set. Its patch FID was 5.98% below the untouched
parent and 5.13% below the control. Against the 30-call parent, patch
FID was 2.48% higher but the other four metrics improved. The fixed arm
also edged out the 16-call parent in patch FID by 0.0097. The margin is
too small to rely on without repetitions.

### Where the velocity error changed

For each of 32 other pairs (eight per source), use one draw seeded
9700 plus pair index at all eight times. Evaluate BF16 snapshot weights
with the training autocast path and null HFF. The table shows mean
per-image RGBA velocity MSE against the known straight-line target.
These are independently noised true residuals. Later states visited by
the sampler may differ.

| Time | Parent EMA | Continuous | Fixed | Fixed lower than continuous |
|---|---:|---:|---:|---:|
| 1 | 0.231753 | 0.231861 | 0.224798 | 31/32 |
| 0.7895 | 0.288979 | 0.288752 | 0.289020 | 11/32 |
| 0.5556 | 0.396588 | 0.396397 | 0.396535 | 6/32 |
| 0.2941 | 0.499688 | 0.499458 | 0.499576 | 2/32 |
| 0.90 | 0.248609 | 0.248413 | 0.248921 | 10/32 |
| 0.68 | 0.337758 | 0.337544 | 0.337723 | 9/32 |
| 0.43 | 0.450367 | 0.450154 | 0.450262 | 2/32 |
| 0.15 | 0.559022 | 0.558754 | 0.558927 | 1/32 |

At pure noise, the fixed arm reduced mean velocity MSE by 3.05%,
including 2.14% for RGB and 10.36% for alpha. Its MSE rose 0.044%
across the three other grid times and 0.061% across the four additional
times. One quarter of the fixed updates' examples use pure noise.
In the original training log, the mean share in the entire top decile
of noise levels was only 1.42% over hours 36–39. The next ablation
would keep one example at pure noise and draw the other three from
the original continuous distribution. This would test whether endpoint
exposure explains the gain.

One seed, one snapshot, and one budget. Native transparency, translator
quality, distilled students and large resolutions were not scored. The
production run and its checkpoints were unchanged. The working files
are under `dev/q006_ayvae_sampler/` (run.py, pin.py, finetune.py and
diagnose.py) and the results under `outputs/analysis/ayvae_pretrain_v1/q006/`.
The fixed BF16 weights have SHA-256
`dfd90a05c0598998cca2b4b8365b1fb593c2276b83ab693bc10fbac5317d0776`.


## 2026-12-18 · Final raw model

The [30-minute follow-up](../../reports/ayvae/grid_finetune.md) left the
48-hour original intact. Raw four-call corrected Euler patch FID on
Axis v1 1k with null HFF, shift 1.25 and correction 0.55 fell from
1.6226 to 1.4158. Six corrected calls scored 1.3782. This follow-up
compares the fine-tune with the unchanged base and leaves endpoint-only
oversampling untested.
