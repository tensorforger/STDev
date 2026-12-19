# Steppe–AyVAE noise distribution comparison

2026-12-18 · Four parallel two-GPU fine-tunes from raw pretrain step 165351

Adding two pure-noise examples per eight gave the lowest patch FID at 3, 4 and 6 calls. The fixed grid was within 1.1% in each case. Plateau improved over continuous training but recovered only 30% of the four-call gain from adding pure noise. Keep the original eight-GPU grid snapshot for six-call use and consider the endpoint schedule for future experiments.

## Matched results

Full Axis v1 1k opaque RGB 512→1024, teacher decoder, raw BF16 snapshots, null HFF, seed 0. The first four scores are patch FID. One call uses Euler. Corrected Euler uses shift 1 and correction 0.6 at three calls, 1.25 and 0.55 at four and six.

| Training | 1 | 3 | 4 | 6 | 4-call FID | 4-call PSNR |
|---|---:|---:|---:|---:|---:|---:|
| Parent | 6.5429 | 1.6985 | 1.6226 | 1.5389 | 1.0486 | 31.126 |
| Continuous | 6.5312 | 1.6917 | 1.6071 | 1.5265 | 1.0708 | 31.164 |
| Plateau | 6.3426 | 1.6225 | 1.5508 | 1.4795 | 1.0334 | 31.311 |
| Endpoint | 5.8944 | 1.4432 | 1.4180 | 1.3860 | 0.9561 | 31.390 |
| Grid | 5.8606 | 1.4545 | 1.4318 | 1.4001 | 0.9597 | 31.383 |

For context the [previous eight-GPU grid](grid_finetune.md) scored 1.4468, 1.4158 and 1.3782 at 3, 4 and 6 calls in 2,143 updates. The matched experiment used 565 updates per arm. Single training and evaluation seeds limit conclusions about small differences. Axis does not establish native transparency quality.

## Controls

[Trainer](../../scripts/pipelines/ayvae/finetune_grid.py) with [compare mode](../../docs/pipelines/ayvae.md#matched-noise-distribution-comparison), prefix `ayvae_noise_v1`. The four arms shared 1,804.77 active seconds, 4,520 RGBA presentations, 94,806,080 target tokens, identical data digests, LR traces, noise seeds and HFF masks. Same corruption, cached windows 116–118 and optimizer as the previous grid experiment. Per-example times were logged and verified. The endpoint branch kept the exact six continuous draws outside the two grid endpoint positions.

- Continuous drew sigmoid of standard normal noise. 53 draws exceeded 0.9.
- [BFL Plateau Logit Normal](https://bfl.ai/techblog/representation-comparison) retained the density up to 0.5 and extended its peak density horizontally to 1 before renormalizing, with unit shift and standard deviation. 515 draws exceeded 0.9, none equaled 1.
- Endpoint drew 1,130 exact ones and another 39 above 0.9.
- Grid drew 1,130 examples each at 1, 15/19, 5/9 and 5/17.

## Velocity error

[Probe](../../scripts/analysis/ayvae_scaling/noise_probe.py) on 32 q006 RGBA pairs with no digest overlap with fine-tuning windows, same Gaussian noise per pair, raw BF16, null HFF. Changes in mean velocity MSE versus continuous tuning follow. Negative values indicate improvement.

| Arm | σ = 1 | 0.999 | 0.99 | 0.95 | 0.90 |
|---|---:|---:|---:|---:|---:|
| Plateau | −1.94% | −1.76% | −0.68% | +0.11% | −0.01% |
| Endpoint | −3.07% | −2.62% | −0.13% | +1.46% | +0.48% |
| Grid | −3.00% | −2.55% | +0.04% | +1.72% | +0.65% |

The endpoint and grid arms improved at σ = 1 on 27 of 32 pairs each. Errors are measured on independently noised targets. A dose-matched near-one arm would be needed to separate exact equality from the amount of training close to 1.

## Artifacts

- R2 `checkpoints/ayvae_noise_v1_endpoint/final.safetensors`, size verified.
- Local `outputs/analysis/ayvae_noise_v1/comparison.csv` contains all five metrics.
- Each `outputs/training/ayvae_noise_v1_<arm>/benchmarks/final_raw_<calls>_<shift>_<correction>/visual/raw/samples/` contains the same 30 case IDs. All 480 PNGs passed verification.
