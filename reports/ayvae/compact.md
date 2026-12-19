# One-step compact Steppe–AyVAE students

2026-12-18 · `ayvae_s100m_v1` and `ayvae_s20m_v1` · eight RTX 5090s

## Model selection

Use the 102.56M model for the better patch FID and the 20.28M model for latency. Raw and EMA are close within each model. The primary null-HFF measurement favors raw for 102.56M and EMA for 20.28M. Measured target HFF helps the larger model and requires the high-resolution reference. There is no evidence here of a benefit from raising CFG to 1.5 on the smaller model. Native transparent output quality needs a separate evaluation.

Axis v1 1k opaque RGB 512→1024, Ay teacher decoder, Gaussian seed 0, one Euler call at pure noise. The full-size [RF model](rf.md) is the primary reference. The [Edge EMA](edge.md) six-call teacher at shift 1.25 and correction .55 has null-HFF patch FID 1.3636.

| Model | HFF | CFG | Patch FID | FID | PSNR | Chroma ΔE00 |
|---|---|---:|---:|---:|---:|---:|
| RF EMA | null | 1 | 1.4533 | 1.0713 | 31.192 | 1.668 |
| 102.56M raw | null | 1 | 1.6786 | 1.3424 | 31.037 | 1.724 |
| 102.56M EMA | null | 1 | 1.6816 | 1.3454 | 31.027 | 1.726 |
| 20.28M raw | null | 1 | 2.6893 | 2.2193 | 30.506 | 1.881 |
| 20.28M EMA | null | 1 | 2.6747 | 2.2117 | 30.512 | 1.881 |
| RF EMA | target | 1 | 1.3963 | 1.0652 | 31.196 | 1.677 |
| 102.56M raw | target | 1 | 1.6404 | 1.3429 | 31.022 | 1.737 |
| 102.56M EMA | target | 1 | 1.6422 | 1.3410 | 31.018 | 1.737 |
| 20.28M raw | target | 1 | 2.6860 | 2.2155 | 30.492 | 1.894 |
| 20.28M EMA | target | 1 | 2.6755 | 2.2181 | 30.494 | 1.895 |
| RF EMA | target | 1.5 | 1.4233 | 1.0698 | 31.188 | 1.681 |
| 102.56M EMA | target | 1.5 | 1.6631 | 1.3467 | 31.005 | 1.741 |
| 20.28M EMA | target | 1.5 | 2.7225 | 2.2275 | 30.476 | 1.900 |

[Latent-only timing](../../scripts/analysis/ayvae_scaling/compact_speed.py), eager BF16, HFF 0.6, CFG 1.5, one card, median of ten warm trials. Milliseconds per image, batch one / four. Excludes VAE and storage.

| Model | Batch 1 | Batch 4 | Batch 1 speedup |
|---|---:|---:|---:|
| RF EMA | 122.05 | 138.97 | 1× |
| 102.56M raw | 29.77 | 33.12 | 4.10× |
| 20.28M EMA | 9.71 | 9.79 | 12.58× |

## Five-hour schedule

[Pipeline and controls](../../docs/pipelines/ayvae.md#pruned-10256m-and-2028m-one-call-students). Independent models initialized by AR11 structured prefix projection from FP32 RF EMA step 2810. Width / depth / source width / conditioning dimensions 576 / 16 / 320 / 512 and 256 / 14 / 192 / 256. Paired velocity regression only. Guidance embedding and HFF retained. AdamW (.9, .95), weight decay .01, norm clipping 1, EMA .999 after 100 warmup updates. Batch eight and token weighting. Warm up over 1,000 optimizer steps to .001 and .0015 respectively. Linear decay over the last 90 minutes. Hourly EMA patch FID on the same full Axis protocol with null HFF follows.

| Student | 1 h | 2 h | 3 h | 4 h | 5 h | Updates | Presentations | Target tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 102.56M, four ranks | 1.9713 | 1.8627 | 1.8075 | 1.7553 | 1.6816 | 76,133 | 609,064 | 7,855,254,080 |
| 20.28M, one rank | 3.7528 | 3.2392 | 3.0315 | 2.8746 | 2.6747 | 40,860 | 326,880 | 4,216,587,776 |

All training losses were finite. Both curves improved through decay. These runs do not establish the quality gain from a longer schedule or from changing the teacher mix.

Three concurrent generators committed 195,040 distinct examples. 156,032 RF EMA and 39,008 Edge EMA. 29,256 of the Edge examples used guidance. Measured/random/null HFF counts were 87,768 / 87,768 / 19,504. CFG was uniform from 1 to 2 for half the non-null set. The shared set comprised 48,833 ReLAION, 48,685 4KLSDB, 48,772 Danbooru and 48,750 Prism examples. Generated mix is exact. The moving training windows can differ from this mix. Presentations divided by total generated were 3.12 and 1.68, below the [planning estimates](../../research/questions/q009_student_time.md). Metadata and recipes remain under `outputs/training/ayvae_compact_v1/manifest/`. The rolling tensor cache was temporary.

## Artifacts

R2 bucket `checkpoints`, prefixes `ayvae_s100m_v1/` and `ayvae_s20m_v1/`. Each has `final.safetensors`, `before_decay.pt`, `finished.json` and a recovery checkpoint (step 76133 or 40860). Upload sizes verified. All local snapshot tensors matched the FP32 recovery checkpoints after casting. Snapshots package both raw and EMA networks and FP32 statistics. Each student has 14 visual galleries and 420 verified PNG predictions. The 30-minute gallery metadata was corrected and validation restarted independently of training.
