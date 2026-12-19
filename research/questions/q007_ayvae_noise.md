# q007: Does AyVAE need more high noise or exact sampler times?

2026-12-18 · Asked by the user · Answered from existing runs

## Answer

I would keep two of eight examples at pure noise and return six to continuous time for a one-hour trial. Confidence is moderate that the first call matters and low that this change beats the fixed grid. Three corrected calls shared only σ = 1 with training and gained 14.82% in patch FID. In an earlier matched trial the fixed arm reduced held-out velocity MSE by 3.05% at σ = 1 and increased it slightly at every other measured time. Neither trial isolated exact pure noise from near-pure noise.

## Evidence

The [pretraining loss](../../src/stdev/pipelines/ayvae/pretrain/trainer.py) samples σ = sigmoid(Z) for standard normal Z. The upper tail above x is the Gaussian tail above log(x/(1−x)). Only 1.40% of draws exceed 0.90, 0.162% exceed 0.95 and about two per million exceed 0.99. Every sampler starts at 1. There the input is independent noise and the optimal squared-error velocity is noise minus the conditional mean residual. A better first prediction can affect the entire trajectory.

Using the [sampler](../../src/stdev/pipelines/ayvae/sampling.py), intersect each set of call times s(n−i)/(i+s(n−i)) for i = 0,…,n−1 with {1, 15/19, 5/9, 5/17}. Selected [30-minute results](../../reports/ayvae/grid_finetune.md) on Axis v1 1k, seed 0, teacher decoder, null HFF, raw step 165351 versus raw tuned weights follow.

| Corrected calls | Shift / correction | Matching times | Parent patch FID | Tuned patch FID |
|---|---|---|---:|---:|
| 2 | 1.5 / .55 | 1 | 2.1040 | 1.8851 |
| 3 | 1 / .60 | 1 | 1.6985 | 1.4468 |
| 4 | 1.25 / .55 | All | 1.6226 | 1.4158 |
| 6 | 1.25 / .55 | 1, 5/9 | 1.5389 | 1.3782 |

The [earlier matched trial](q006_ayvae_sampler.md#where-the-velocity-error-changed) used the hour-39 EMA parent, 128 updates and null HFF for evaluation. On 32 independently noised held-out examples, 31 improved at σ = 1 versus continuous tuning. Mean error rose 0.20% at 0.90 and 0.02–0.09% at the three interior training times. This probe excludes errors accumulated during sampling.

## Proposed test

Start again from raw step 165351. Keep the 30-minute setup including shuffled ranks, RGBA mix, HFF, corruption and AdamW. Use two pure-noise draws plus six original continuous draws per update. Stretch the LR schedule to 60 minutes, reaching 2e-5 at 5m38s, holding to 22m30s and decaying linearly to zero. Save every 15 minutes. Expect about 4,286 updates and 3.2 passes if reusing windows 116–118. Select on four-call patch FID with three and six calls, full FID, PSNR and transparent edges as checks.

Duration and time sampling both change. For attribution, hold parent, examples, noise, updates and LR fixed across continuous, two draws uniform in [0.95,1) plus six continuous, two exact ones plus six continuous, and the previous four-time grid. Repeat close comparisons with a second sampling seed. No new training was run.

## 2026-12-18 matched follow-up

[Four parallel trials](../../reports/ayvae/noise_sampling.md) support retaining the first call. On full Axis v1 1k, raw weights, null HFF, four corrected calls (1.25, 0.55), patch FID was 1.6071 continuous, 1.5508 Plateau, 1.4180 endpoint and 1.4318 grid. The last two were close at all tested call counts. Matching the interior times appears unnecessary. Plateau replaced the uniform high-noise arm, so exact equality at 1 versus equally frequent near-one samples remains open.
