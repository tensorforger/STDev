# How should H3 video pretraining use 24 trainer-GPU-hours?

2026-12-05, requested by the project owner. Status answered.

## Answer

Train the 259.5M handoff for 24 hours on GPU 0 with full-VAE online encoding on GPU 1. Use 90% 39-frame / 10%
73-frame windows, all spatial sizes and all three modes. Warm up over 40M tokens to 8e-4 and decay over the final
12 hours. Split eligible batches to avoid redundant backward-pass computation. The fixed-token estimate is 7.7%
more windows from the length mix, and three equal-token timing checks saved 15.1–15.4% on eligible backward passes.
The effect on final patch FID and FVD still needs a paired comparison with the five-trainer recipe.

## Evidence

The reference launch budgeted five trainers for 24 hours. The local preflight uses the same real vk-50k rolling cache and the production producer. [H3 video handoff](../../docs/pipelines/h3_video.md)

### Allocation

Use 24 scheduled hours on one 259M trainer. Keep the three mode shares at 50/25/25, the entire 256–1024 spatial
distribution, HFF dropout, crop/pad augmentation, and every corruption variant. Change the fraction of 73-frame
windows from 20% to 10%. AR8's 39-frame model generalized to 107 frames on its 30-clip check, while larger spatial
sizes degraded. That difference motivated reducing long-window exposure first.
The 1.5 h production A/B favored s259m over s432m, raw patch FID/FVD 10.91/43.1 against 12.35/47.6.
The preferred width at 24 trainer-hours remains an estimate. [AR8 generalization](../ar08_h3_video/log.md#generalization-check-dev-no-training-after-the-budget-2026-12-04) · [Size comparison](../../docs/pipelines/h3_video.md)

Across 150,000 paired draws from the production spatial distribution (seed 8), expected target tokens per window
fell from 18,382 to 17,068. At equal token throughput this gives 7.7% more windows, with long clips receiving
16.6% of tokens (31.1% previously). The token share at a longest side of at least 896 pixels was 58.2% in both.
These are sampling estimates before real shard packing, training rates or quality measurements. Producers choose
73-frame clips with probability 1/7 to produce 10% long windows (four windows per long clip, six per short clip).
The first 570 prefill windows use the earlier mix.

Use a 40M-token warmup (about 1,000 updates at 40k tokens per micro-batch), peak LR 8e-4 and the original 1→2
accumulation ramp at 15% elapsed time. The peak is an interpolation for the smaller global batch. AR8 used 1.7e-3
at width 384 and the five-rank handoff used 1e-3 at width 768. Start linear decay at 12 h. FLUX.2 was flat at
2.15–2.18 patch FID at constant LR before reaching 1.69 with decay (raw final, ground-truth HFF, 30/2).
The H3 image translator also gained during decay. Wan improved only slightly on paired patch FID late in its run.
These earlier learning curves motivated spending less time at peak LR.
[FLUX.2](../../reports/flux2/pretrain.md) · [H3 translator](../../reports/h3_translator/pretrain.md) · [Wan](../../reports/wan2_1/pretrain.md)

### Hardware checks

- One RTX 5090 per role, driver power limit 450 W. The ten-clip visual set uses six joint, two spatial and two
  temporal samples. Producer prefill confirmed all nine source variants on real vk-50k clips. Five CPU clip workers
  filled the 12-job queue.
- Tiny s1m, 400 steps with a concurrently filling cache. Two classes initially waited 51 and 203 seconds for their
  first shards. After both arrived, 312 steps covered all modes and classes with 0.98 ms mean host time, 90.4% of
  iteration time in forward/backward, 0.20 s worst iteration and zero recompiles. Keep all-class cache warmup.
- Temporal-only s259m memory ladder (full spatial input, AdamW, rank-zero EMA, 3 GiB margin). The inferred ceilings
  for 0/8 checkpointed blocks were 27,948/52,737 target tokens. At the largest window, 73×1024², all 16 blocks
  checkpointed used 15.51 GiB reserved at 74.3k tokens/s. Expected OOMs above the lighter settings are part of
  the ladder. At 45,056 tokens and 8 blocks, throughput was 86.3k tokens/s and reserved memory was 25.00 GiB.
- Largest temporal tiny-VAE round trip (56×1024² input) with a resident 124-frame target, the full encoder and
  the shared 55% VRAM cap. Peak allocated memory fell from 16.59 to 12.07 GiB by releasing the unused full decoder.
  The tiny encoder and tiny decoder still run in parallel over frames.
- On 60/60/55 fresh shards (joint/spatial/temporal, about four million tokens per mode) the median measured-to-stored
  residual standard-deviation ratios were 0.986/1.003/1.026. Median absolute mean offsets were 0.068/0.045/0.025 in
  stored standard-deviation units. Keep the original per-mode residual normalizers. The producer counter included
  all nine clean/corrupted source variants before changing the length mix.

### Equal-token backward-pass comparison

s259m, one RTX 5090, compiled bf16, five repetitions at each setting with the median of the last four. Each row
uses the same inputs, target and optimizer batch for both timings. The packed pass checkpointed eight blocks. The split pass accumulated two half-batch gradients with zero checkpointed blocks. Times exclude the optimizer.

| Mode | Batch × target latent grid | Packed | Two half batches | Time saved |
|---|---|---:|---:|---:|
| Joint | 4 × 12×32×32 | 545 ms | 461 ms | 15.4% |
| Temporal | 2 × 22×32×32 | 519 ms | 441 ms | 15.1% |
| Spatial | 8 × 12×16×32 | 549 ms | 466 ms | 15.2% |

Use two forward/backward passes on one rank for even batches that would otherwise need checkpointing and whose
halves fit at 24,576 tokens. Noise, crop/pad masks, HFF dropout, effective optimizer batch and token weighting are
shared across the same logical update. A CPU fp32 check on the 0.84M architecture with nonzero weights and unequal
valid areas found identical per-sample losses and relative gradient differences below 3e-7 in all three modes.
Repeating on CUDA with bf16 autocast gave a maximum sample-loss difference of 8.4e-7 and relative gradient
differences of 0.30–0.33%. Under ideal full-shard packing, 35.0% of the proposed distribution's target tokens qualify.
End-to-end throughput also includes optimizer, data loading and unsplittable windows.

The first resume probe began when step 300 printed its finish line and overlapped the retiring CUDA context.
It failed loading optimizer state while the previous process held 28.15 GiB. After torchrun exited, the same
checkpoint loaded successfully. The GPU memory measurements above use exclusive trainer access.

The visual watcher also completed both raw and EMA evaluations while sharing GPU 1 with the live encoder.
The 10 held-out clips cover all modes, 30 Euler steps / shift 2 / temperature 1 / null HFF, full H3 decode.
The trilinear PSNR reference was 27.89 dB. At step 300 the model scored 17.56 raw and 17.92 EMA. On the same
clips at step 1,200 it reached 19.43 raw and 20.40 EMA. This checks early learning, decode, metrics, video export
and contention with encoding. Final quality requires the larger AR8 benchmark on a trained snapshot.

### Integration check

The first 300 steps used the production trainer and an independent smoke run name. The optimized resume continued
from step 300 to 1,200, reached peak LR 8e-4, and wrote a second complete checkpoint and snapshot. Across its 36
logging intervals, median throughput was 84k tokens/s, median input rate 4.4 windows/s, and peak allocated memory
27.0 GiB. There were no compile events after warmup. TensorBoard included all three modes, both window lengths,
all eight token classes, and all nine source variants. The step-1,200 training loss was finite at 0.7134.
The first smoke had a median of 81k tokens/s. These two medians use different real batches, so the paired timings
above are the basis for the packing decision. At 84k tokens/s, 24 training hours would deliver about 7.26B target
tokens. Actual throughput will vary as the cache fills and the accumulation factor changes.

Start production from the complete step-1,200 smoke checkpoint. This run began with random weights and used the
production architecture, optimizer and 24-hour schedule throughout. The checkpoint carries 45,507,968 tokens,
2,493 windows and 549.55 seconds of training, including AdamW and EMA. The 24-hour budget includes those seconds.
The production supervisor continues writing to its own run directory. The checkpoint retained the smoke run's
first scheduled visual snapshot at hour 1. Subsequent scheduled snapshots use the two-hour launch interval.

The final independent 400-iteration s259m profile on a populated cache compiled 11 graphs during its 368-second
warmup. Across the last 360 iterations it delivered 84.4k wall tokens/s versus 86.8k forward/backward tokens/s
(97%), 0.8 ms host time and 11.5 ms optimizer time per iteration. All eight classes and all three modes ran.
There were zero post-warmup graph compilations and zero iterations longer than five seconds.

### Held-out H.264 input check

Reconstructed one source clip per mode from vk-50k and verified its clean full-VAE latent against the visual set.
Re-encoded with H.264 at CRF 35 and the mode's native frame rate, keeping the target, noise seed and sampler fixed.
Step-1,200 EMA, full H3 decoder, 30 Euler steps / shift 2 / temperature 1 / null HFF. This three-clip check
exercises the corruption pathway. The 24-hour model's robustness across clips, codecs and severities remains unmeasured.

| Visual clip and mode | Clean reference, trilinear PSNR | Clean input, EMA PSNR | H.264 input, EMA PSNR |
|---|---:|---:|---:|
| 0, joint | 29.48 | 19.04 | 19.22 |
| 2, spatial | 28.55 | 19.91 | 20.06 |
| 5, temporal | 24.59 | 19.86 | 20.00 |

### Launch

The production supervisor started at 01:41:13 UTC on 2026-12-05 under run name `h3_video_pretrain_1gpu_v1`.
The prefill held 2,948 windows across 43 spatial shapes. There were 1,394 joint, 790 spatial and 764 temporal
windows, including 380 long windows. All nine source variants were present, with at least 20 shards in each of
the eight token classes. Early cache counts include the initial 570-window prefill at the original length mix.

The last prefill interval reported a session average of 0.79 fresh windows/s and zero failed clips. Compared with
the resumed trainer's 4.4 windows/s median, that projects roughly 5.6 training presentations per new window at
steady rates. The original five-trainer handoff estimated about eight. Full-VAE targets remain practical here.

Production resumed at step 1,200 and completed steps 1,225 and 1,250 at peak LR. The first two intervals logged
90k and 89k target tokens/s and 26.5 GiB peak allocated memory. Step 1,250 loss was 0.6458.

### Production outcome (2026-12-06)

The single trainer completed 24 hours, processing 7.14B target tokens and 395,438 windows. On the clean joint `vk50k_1k_h3_video` benchmark the final raw checkpoint scored patch FID 6.62 and FVD 29.50, compared with 9.19 and 42.4 for the AR8 raw handoff (30 Euler steps, shift 2, null HFF). A matched 24-hour five-trainer run would be needed to measure the quality cost of the budget reduction. [Final benchmark and checkpoint](../../reports/h3_video/pretrain.md)
