# Experiment log — AR09 local RGB VAE

[Protocol](instruction.md)

## Status

Paused after round 43. Keep 0133 for quality, 0168 for fast decoding and 0170 for previews. Start fresh decoder comparisons from 0165. The joint leaders remain 0124 at 30 minutes and 0132 at 120 minutes. Keep research weights local.

## Key findings

- R43 — four conditioned WiT blocks are the speed choice. At fixed width and 30 minutes, six improve reconstruction and Steppe patch FID by 0.026 and 0.063. The longer 0168 reaches 0.6364 and 2.4216. Five convolutions give 38.26 dB at preview size. See the [recipe](#decoder-distillation-recipe).
- R42 — on exactly the same photo codes, training only against clean teacher pixels beats training against real pixels, 0.8282 vs 0.9271 on reconstruction and 2.6174 vs 2.7725 on Steppe. Temporary hidden targets help the mix but do not beat teacher-only patch_fid.
- R41 — 30 minutes more on 0148 reached 0.6398 reconstruction and 2.4248 Steppe patch_fid. A full-resolution head reached 0.6358 and 2.4182 at 20% higher latency. Raising Gram weight hurt PSNR and reconstruction patch_fid.
- R40 — Reintroducing raw codes before both local upsampling blocks cuts reconstruction patch_fid from 1.0259 to 0.8546 at nearly identical latency and improves Steppe by 0.214. DiT FID is 0.54 worse. Four progressive convolutions reach 36.88 dB on 256² final previews at 0.47 ms for full RGB.
- R39 — At 30 minutes, WiT beats a parameter-matched narrow KVAE by 0.510 reconstruction and 0.556 Steppe patch_fid. KVAE is ahead on crop PSNR at 4,096 updates but takes 2.2× as long to get there. Three convolutions take 0.30 ms and show excess 8-pixel boundary energy.
- R38 — Clean supervision reaches 0.6642 reconstruction and 2.4541 Steppe patch_fid after another half hour. Training on final generated codes ties at 2.4533 on Steppe. Feature supervision more than doubles the finest readout R² while 2× and DiT FID get worse. See the [distillation study](../../reports/vaes/ar09_distillation.md).
- R37 — With one more hour, 0144 reaches 0.7135 frozen and 0146 reaches 0.6553 with gradual unfreezing. Crossing with decoder 0144 gives 0.6335 for 0146 on roundtrips and 2.4145 for 0147 on Axis 2×. The slower 0147 → 0133 reaches 1.9275 on 2×. The DiT gain from preserving 0133 codes is limited by the decoder. Native posterior sampling fails in all three tuned runs. See the [variance remedy and controls](../../reports/vaes/ar09_responses.md).
- R36 — The 10M decoder on frozen 0133 takes 6.58 ms and reaches 0.9312 patch_fid. The same initialization on the released KVAE reaches 3.1041. A 30M decoder brings that down to 2.5816 but gives no benefit for local 0133 at 30 minutes.
- R35 — Weakening the KVAE target cuts scratch patch_fid from 1.0313 to 0.8453 and raises PSNR on every Axis photo. Late Gram yields 0.6762 without a teacher but costs 0.63 dB against 0123.
- R34 — Doubling Gram to 9.6 lowers patch_fid from 0.2548 to 0.2487. PSNR falls on 998 of 1,000 images. The local KVAE pair at 0.3076 gives the best short generation FID among two-hour runs at 122.35. Scratch 0130 still leads its family at 0.4206.
- R33 — The first matched two-hour runs improve all four patch_fid scores. Scratch 0130 goes from 0.6821 to 0.4206 and gains 1.55 dB on average. Its 11.82 ms roundtrip takes 11% of the time of 0128 at 0.2548 patch_fid.
- R32 — Increasing the Gram coefficient to 4.8 gives local FLUX.2 a new low of 0.2675 patch_fid. KVAE supervision at fixed weight benefits from wider WiT layers, gaining 0.1319 patch_fid, 0.39 dB and 2.22 generation FID over 0119.
- R31 — 0123 reaches 0.6821 patch_fid without DCT and leads the scratch models in this run. Both color starts reach a similar score with 4.66M parameters but more noise at eight-pixel boundaries. Generation remains weak in all four cases.
- R30 — Direct supervision of the scratch WiT changes its representation substantially. Strong FLUX.2 matching raises effective rank from 11.0 to 20.0 and edge concentration from 12.2% to 23.2%, with a 0.9689 loss in patch_fid. KVAE at 0.02 gives the smallest penalty, 0.0853.
- R29 — Dropping the critic helps the compact scratch WiT at both Gram weights. Raising the weight from 0.6 to 2.4 raises its patch_fid by 0.0812 with and 0.0914 without the critic. Local pretrained FLUX.2 had improved by 0.0299 and 0.0319 at two seeds.
- R28 — At 16,400 identical batches, 0111 starts pretrained and reaches 0.2793 patch_fid against 38.0241 for the same graph with random weights. Raising the scratch LR gives 3.4460. At this higher rate the matched-size scratch WiT scores 0.7861 and takes 2.21× as many updates.
- R27 — With FLUX.2 mean alignment, Gram 0.3 to 2.4 improves patch_fid by 0.0952 at a cost of 2.36 five-minute generation FID. At 2.4 the alignment cost is 0.0246 patch_fid and its generation gain is 17.08 FID.
- R26 — Increasing the Gram coefficient from 0.3 to 0.6 improves patch_fid by 0.0294 and 0.0318 on two matched seeds. At 2.4 the first seed reaches 0.2783. Full-image FID and PSNR both worsen as texture weight increases.
- R25 — The aligned FLUX.2 pair 0075 gains little from wider context. At LR ×0.1 the encoder gives up 0.0217 patch_fid with essentially the same generation FID.
- R24 — Doubling the texture weight in 0093 improves patch_fid to 0.3082 from 0.3376, with a 0.22 dB PSNR cost. Doubling the entire perceptual loss gives 0.3209. Both improve short DiT FID by about 3.
- R23 — The faster KVAE student in 0088 takes 119 ms per 1024² roundtrip vs 254 ms in 0082. Axis patch_fid changes by −0.0058, generation FID by +2.40. Teacher weight 0.02 gives the best patch_fid in this round.
- R22 — At 30 minutes 128² and 256² tie on patch_fid within 0.0006. 128² gives higher PSNR and worse generation. 512² raises patch_fid to 0.3607 and improves generation FID by 8.03 vs 256².
- R21 — All local KVAE fine-tunes score below 0.45 patch_fid. 0082 reaches generation FID 115.78 vs FLUX.2 116.52, with worse KID and lower class accuracy. Released KVAE remains strongest at 108.88.
- R20 — A noisy DINOv2-B probe reduces five-minute DiT FID by 25.44 at weight 0.15 vs 0074, at a cost of 0.0519 patch_fid. At weight 1.5 a clean probe gives stronger generation than the noisy probe.
- R19 — Without adversarial gradients, patch_fid improves on both seeds, from 0.3560/0.3633 to 0.3407/0.3419. Removing the critic and aligning to FLUX.2 gives 0.3981 and generation FID 121.40.
- R18 — Moving 4.72–9.44M parameters into or out of the stride-8 residual stages gives no reliable change in patch_fid or five-minute generation. 0068 uses the fewest parameters in the top group.
- R17 — The pretrained pair has a different loss preference than the scratch VAE. Zeroing GAN weight improves patch_fid by 0.0153 and PSNR by 0.35 dB. Dropping texture matching worsens patch_fid by 0.1443 despite higher PSNR.
- R16 — Increasing the raw mean penalty from 0.005 to 0.02 gains 5.13 generation FID at a patch_fid cost of 0.0199. Increasing it to 0.08 gives only another 0.15 and costs 0.0330. Swapping the small decoder for full helps both metrics.
- R15 — Excluding the seven overlap photos, 0056 gives 0.3776 and generation FID 152.55. Matching spatial relations to DINOv2 or FLUX.2 improves generation to 137.72 or 130.65. Centered FLUX.2 matching reaches 123.04 at a higher reconstruction cost.
- R14 — 0054 preserves generation within 7.61 FID of FLUX.2. The 0055 reconstruction improvement is smaller than the 0.0136 difference between seeds for 0045 and 0052.
- R13 — 0043 replicates within 0.0011. More texture matching gains 0.0451 patch_fid and costs 0.22 dB. Lower perceptual weight restores 0.74 dB but loses 0.0775 patch_fid.
- R12 — Local FLUX.2 initialization and joint fine-tuning nearly halve patch_fid against the small decoder. 0044 gains 1.89 dB. All four pass the noise seam screen.
- R11 — Matching VGG feature correlations gains 0.1285 patch_fid and costs 0.91 dB. The three early VGG levels alone lose 0.1529.
- R10 — 0036 and 0038 tie by seed spread. The weaker critic reaches higher PSNR and per-channel noise robustness. Two paths do not transfer to the learned control.
- R9 — KL ×10 and training noise tie 0030 in patch_fid. Larger KL and the full-resolution head lose 0.40 and 0.61.
- R8 — Dropping fixed DC costs 0.2851 vs 0018. Crossfade costs 0.1754. DINO alignment costs 0.1355 vs 0030 in this run.
- R7 — AR08 attention ties AR03 within the measured spread. Two-path upsampling gains 0.0165 and 0.0315 on the two seeds, below the 0.0644–0.0794 seed gaps.
- R6 — Two-path upsampling gains 0.0165 on 0018, below the prior seed spread. AR03 blocks have higher patch_fid than the simplified trunk.
- R5 — 0018 narrowly passes FLUX.2 full 0.7150 on one seed. The 0013 replicate spread is 0.092. Removing GAN loses 0.4194 despite better PSNR.
- R4 — DCT replicate spread 0.022. Slower discriminator and VGG are tied by this estimate, but 0013 is 1.68 dB better in PSNR.
- R3 — 0009 passes 1.0 with 37.90 dB. The two 0003 seeds differ by 0.302, so small gaps in the first three rounds are uncertain.
- R2 — No gain at stride 4 or with either frozen teacher. Pixel flow improves PSNR by 0.95 dB but loses 0.60 patch_fid.
- R1 — WiT decoder helps both encoders by 0.28–0.33 patch_fid. WiT encoder gains 0.10–0.16, pending replicas.

## Round 0 — 2026-12-12

Four RTX 5090s, 32 GB each. CUDA 13.0, torch 2.14.1. Local artifacts only.

- Cached RGB in 1024² uint8 HWC shards. Shards 0–19 use the existing PNG path and cache_ar09.py,
  the rest use stream_ar09.py and the same crop_maximal_rectangle. All 35 cross-checks against
  the PNG source were byte-identical. Direct packing avoids temporary PNG writes.
- Scratch pilots with a developing subset, 75 seconds on GPU 1 / 3, 256 px and batch 16.
  Conv/conv 3568 steps, 760 crops/s, 1.68 GB peak. WiT/WiT 2496 steps, 532 crops/s, 3.04 GB.
  Both losses remained finite. Pilots are excluded from comparisons. All four initial models
  responded to edge perturbations with exactly zero opposite-edge change at 1024 in both directions.
- Initial factorial design uses stride-2 unshuffle, half and quarter resolution residual blocks,
  two residual blocks or four 8×8 attention blocks at stride 8, width 192. Shifted windows pad
  and crop. LayerNorm over channels only. Matched seeds by component. Raw AdamW, peak LR 3e-4,
  400-step warmup, linear decay over second half. RGB L1 on [-1,1], Alex LPIPS ×0.25, mean KL
  per latent scalar ×1e-4, hinge PatchGAN ×0.01 ramping from 10–20%. CUDA graph warmup at zero
  LR and reset Adam moments before timing. Timed in groups of eight steps.
- The packed Axis mirror matched every pixel in all 1000 PNGs. The benchmark calls the standard
  evaluate_roundtrip and measure_speed functions. Use posterior means, raw weights, no HFF unless
  indicated, eager bf16, batch-one latency in ms. Detailed speed and memory in each benchmark/metrics.json.
- Frozen teacher forward cost in a captured graph at batch 16 and 256² RGB on one 5090
  was 2.98 ms for DINOv2-S (resized to 224) and 40.98 ms for FLUX.2. Test the latter on a
  fraction of each batch. Teacher features are never inputs to evaluation.

### Reference, Axis v1 1k at 1024 px

| Model | patch_fid | fid | PSNR | MSE | ΔE00 | enc / dec ms | enc / dec MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full, official klein-4B VAE, posterior mean, bf16, no HFF | 0.71503 | 0.71519 | 36.566 | 0.00041085 | 1.577 | 65.91 / 123.97 | 1542 / 2438 |

Matches the [historical reference](../../reports/vaes/kvae_2d_3_0_roundtrip.md).
- Final dataset validated as 79 × 629 = 49,691 images, RGB uint8, 1024², range 0–255.
  Preflight and all four training / checkpoint reload / 16-image benchmark smokes passed.
  Timed round 1 launched on four cards at 01:19 UTC.
- All 79 memory maps are regular local files after checksum-verified copies of the tmpfs shards.
  The first 30-second throughput check (runs 0000–0003) was 783 / 643 / 682 / 557 crops per second.
- CPU scratch diagnostic on 970,752 8×8 RGB training blocks sampled from 948 crops.
  Orthonormal opponent transform and DCT, best 32 fixed coefficients by mean energy, gave 32.21 dB
  from pooled MSE on these crops. 28 components were luminance, 4 chromatic. This motivates a
  learned correction to a low-frequency shortcut. This diagnostic is outside the Axis leaderboard.

## Round 1 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0000 | — | Conv encoder and decoder | 2.0149 | 0.3029 | 35.113 | 0.0005782 | 1.932 | 1.95 / 2.32 | 83976 | 4.30 |
| 0001 | 0000 | WiT decoder | 1.6812 | 0.2051 | 36.482 | 0.0004425 | 1.619 | 2.05 / 4.21 | 68088 | 4.48 |
| 0002 | 0000 | WiT encoder | 1.8572 | 0.3264 | 35.170 | 0.0005766 | 1.946 | 3.30 / 2.32 | 74480 | 4.48 |
| 0003 | 0001 | WiT encoder | 1.5800 | 0.2532 | 36.413 | 0.0004493 | 1.640 | 3.47 / 4.42 | 56936 | 4.66 |

Both WiT wins with 32% fewer steps than both conv. The conv encoder with WiT decoder has the best PSNR and whole-image FID. Next test finer windows, flow and alignment against 0003.

- Trained 0000–0003 also passed both opposite-edge perturbation checks. For 0003 the median
  pre-clip gradient norm grew from 1.39 to 15.19 between the first and fourth quarters of logged
  batches. Check whether a weaker critic improves convergence.
- A texture diagnostic on the first 32 saved Axis RGB images used a Hann window on luma
  and pooled the 2D FFT power at radial frequencies 0.375–0.5 cycles/pixel. Relative to the
  source, FLUX.2 retained 99.1%, 0000 69.0%, 0001 66.7%, 0002 63.5% and 0003 66.4%.
  This subset diagnostic motivates a frequency correction test. Full-set patch_fid remains primary.
- CPU float32 check of 0003 on 316 random training crops of 256², 4 per shard, seed 42.
  Mean and posterior draws had the same high band power ratio 0.644 (mean RGB for this test)
  and mean PSNR 36.44 / 36.43. A local boost of 0.2 × (I − 3×3 box)² gave 1.031 and 35.78.
  Test a slightly smaller boost of 0.18 against the unmodified checkpoint.

## Round 2 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0004 | 0003 | WiT at stride 4 too | 2.1823 | 0.3166 | 36.046 | 0.0004720 | 1.764 | 4.26 / 5.43 | 43248 | 4.71 |
| 0005 | 0003 | Pixel FM, 8 Euler steps | 2.1805 | 0.3571 | 37.359 | 0.0003983 | 1.464 | 3.28 / 5.93 | 56672 | 4.83 |
| 0006 | 0003 | DINOv2-S cosine ×0.05 | 1.8644 | 0.3364 | 36.184 | 0.0004619 | 1.719 | 3.27 / 4.19 | 56264 | 4.66 |
| 0007 | 0003 | FLUX.2 cosine ×0.02 | 2.1964 | 0.3599 | 35.755 | 0.0005004 | 1.798 | 3.30 / 4.23 | 46528 | 4.66 |

0004 replaces the two stride-4 residual blocks by pairs of shifted window blocks. The finer grid costs 24% of steps and loses quality, so the conditional plain pixel-grid follow-up is deferred. 0005 uses noise-to-RGB rectified flow, clean-image prediction with velocity MSE, a latent-only base and local refinement, cubic noise schedule, no pretrained prior or text. The 5.93 ms latency is one forward. Sampling caches the base and repeats refinement. 0006 aligns pooled means to 16×16 DINO tokens via a training-only MLP. 0007 aligns the first two crops per batch with a learned projection to normalized FLUX.2 means. Both remain plausible for downstream learnability. Next replicate 0003 and test a DCT shortcut, a slower discriminator and LPIPS-VGG.

All round 2 edge tests passed. The same 32-image luma diagnostic gave high-band ratios
0.580 / 0.596 / 0.591 / 0.588. Pixel FM preserved midrange power better than GAN training
(0.935 vs 0.818 for 0003 over 0.25–0.375 cycles/pixel).

### Frozen decoder check

The full benchmark with [evaluate_gain.py](evaluate_gain.py), raw weights, posterior means and
0.18 × (I − 3×3 box)² added to RGB, no HFF. No additional training.

| Run | Original patch_fid | With gain | fid | PSNR | MSE | ΔE00 | enc / dec ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0001 | 1.6812 | 2.3474 | 0.2093 | 35.890 | 0.0004978 | 1.707 | 1.97 / 4.30 |
| 0003 | 1.5800 | 2.1750 | 0.2594 | 35.826 | 0.0005045 | 1.739 | 3.27 / 4.28 |

Matching high-band energy by linear sharpening hurts both fidelity and distributional quality. Drop.

## Round 3 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0008 | 0003 | Seed 1 | 1.2783 | 0.1903 | 37.200 | 0.0003796 | 1.511 | 3.26 / 4.18 | 58872 | 4.66 |
| 0009 | 0003 | Fixed DCT shortcut | 0.9361 | 0.2273 | 37.898 | 0.0003276 | 1.445 | 3.35 / 4.27 | 57888 | 4.66 |
| 0010 | 0003 | Discriminator LR ÷4 | 1.1856 | 0.1872 | 37.344 | 0.0003632 | 1.536 | 3.30 / 4.22 | 63248 | 4.66 |
| 0011 | 0003 | LPIPS-VGG | 1.0786 | 0.2605 | 35.759 | 0.0005212 | 1.765 | 3.40 / 4.26 | 27584 | 4.66 |

The fixed DCT encodes 22 brightness and 6+4 opponent-color frequencies and adds the inverse transform in the decoder. All information still passes through 32 sampled channels. 0009 beats both baseline seeds. VGG trades PSNR for patch_fid. Next replicate the DCT model, test lower discriminator LR, VGG and a later start.

The 32-image high-band diagnostic (0008–0011) gave 0.632 / 0.866 / 0.679 / 0.449.
VGG scored well despite strong attenuation. For 0009 the final pre-clip norm was 0.065 vs
10.69 on 0003. The 0009 discriminator hinge was above 1 at each of the 10% progress
samples from 10% through 50% and near 1 at the end. Include a no-GAN ablation.
A CPU shortcut test on the first 64 of the 316 calibration crops compared an orthogonal
prefilter across 8-pixel boundaries (rotation of antisymmetric components). Pooled PSNR
excluding 8 px borders was 32.01 dB at angle 0 (plain DCT), 32.13 at −0.15,
32.09 at −0.3 and 30.26 at +0.5. Try −0.2 if testing lapped filters.

## Round 4 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0012 | 0009 | Seed 1 | 0.9582 | 0.2401 | 37.972 | 0.0003244 | 1.418 | 3.40 / 4.28 | 59520 | 4.66 |
| 0013 | 0009 | Discriminator LR ÷4 | 0.8341 | 0.1460 | 38.739 | 0.0002747 | 1.309 | 3.35 / 4.27 | 57872 | 4.66 |
| 0014 | 0009 | LPIPS-VGG | 0.8473 | 0.1526 | 37.059 | 0.0003986 | 1.499 | 3.36 / 4.27 | 31088 | 4.66 |
| 0015 | 0009 | GAN starts at 65% | 1.0443 | 0.1679 | 38.055 | 0.0003173 | 1.390 | 3.34 / 4.27 | 57408 | 4.66 |

The shortcut persisted across seeds. Delaying the GAN was worse. Test seed 1 for 0013, removing the discriminator, VGG with the slower discriminator, and a lapped DCT.

For 0013 the pre-clip norm was 0.01–0.14 at logged sixths after warmup. Its high-band power ratio
was 0.922 vs 0.766 for 0014, 0.879 for 0012 and 0.761 for 0015 on the same saved subset.

### Learnability warning and follow-up

DCT uses an 8×8 cosine basis, as in lossy JPEG. AR09 keeps continuous coefficients in
a stochastic learned posterior, with no JPEG quantization, entropy coding or pixel bypass.
Per-channel scaling may be essential and shifts can redistribute frequency content across
channels. The 2× prediction task can become harder even if reconstruction improves.
See [linear probe](../../scripts/analysis/ar09_vae/probe.py). This is a diagnostic only.

Axis 64 evenly spaced images, first 48 fit and last 16 test. Raw AR09 posterior means on CPU
fp32, FLUX.2 canonical bf16 latent cache, no HFF. Map 3×3 neighborhoods of 512-image latents
to the four corresponding cells at 1024 with ridge regression (1e-4). Use per-channel
standardization fitted separately at each resolution. R² uses the training mean as baseline.
White R² scores the same predictions after decorrelating the target with the training covariance.
Rank is the participation ratio of standardized HR covariance. Scale ratio is largest/smallest
channel std before normalization. Shift is RMS standardized change on a 1 px horizontal shift,
using CPU fp32 256² crops of the first 16 images and excluding a 4-cell margin.

| Model | Scale ratio | Rank / 32 | Bilinear cosine | R² | White R² | Shift |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0003 | 1.67 | 15.07 | 0.323 | 0.705 | 0.441 | 0.854 |
| 0009 | 112.20 | 30.72 | 0.183 | 0.536 | 0.528 | 0.893 |
| 0013 | 60.91 | 30.81 | 0.176 | 0.523 | 0.516 | 0.917 |

The DCT representation has low cross-scale similarity but much less channel redundancy.
The R² ordering reverses with decorrelation. Neither is sufficient to conclude which wins
downstream. Normalize per channel for Steppe, probe partially fixed shortcuts and retain a
learned-only comparison. Reproduce with
`.venv/bin/python -I scripts/analysis/ar09_vae/probe.py flux2 0003 0009 0013`.
The [DCT illustration script](../../scripts/analysis/ar09_vae/dct_plot.py) writes a PNG.

### Steppe implementation check

The first WiT stack is an adaptation with padded shifts, fixed QK RMS normalization, fixed
0.2 residual scaling and a 3× MLP with a depthwise residual after GELU. To isolate the
difference, 0020 copies the transformer code from AR03 run_0016. The checkpoint-independent
[parity check](../../scripts/analysis/ar09_vae/check_steppe.py) compares it with the production
FLUX.2 TransformerBlock under identical parameters, including nonzero gates and relative
position bias. CPU fp32, width 192, 3 heads, 4× MLP, rectangular 16×24 grid. Max absolute
forward and input-gradient differences were exactly zero for both shifts. Use a constant scalar
condition for ordinary VAEs. The two-path version combines a bilinear stem with production
SourceEncoder adapted to per-pixel LayerNorm and stage widths, retaining both zero-initialized
residual blocks, pixel shuffle and projection. Test at the first two 2× decoder transitions.

AR08 run_0016 and production H3 video changed the spatial block to axial RoPE (base 100)
with a mask-free cyclic shift. Port the spatial block only. In the parity check, adding 10
to the first input row changed the last output row of the native shifted layer. AR09 replaces
that roll with half-window padding and cropping. Port 0024 matches the production spatial
attention exactly inside complete windows in fp32 for both shifts while leaving the opposite
edge unchanged. Compare 8 and 16 windows and exclusion of padded keys. AR08 saw gains
with 16 on video, but the result interacted with the training padding distribution.

## Round 5 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0016 | 0013 | Seed 1 | 0.9261 | 0.1417 | 38.705 | 0.0002763 | 1.302 | 3.43 / 4.29 | 59304 | 4.66 |
| 0017 | 0013 | Remove GAN | 1.2535 | 0.0941 | 39.528 | 0.0002373 | 1.168 | 3.42 / 4.34 | 67792 | 4.66 |
| 0018 | 0013 | LPIPS-VGG | 0.7001 | 0.1275 | 37.720 | 0.0003438 | 1.417 | 3.36 / 4.32 | 31104 | 4.66 |
| 0019 | 0013 | Lapped DCT | 0.8507 | 0.1423 | 38.680 | 0.0002790 | 1.316 | 3.36 / 4.29 | 56968 | 4.66 |

Lapped and plain DCT are tied by current seed spread. Use 0018 as the VGG parent for all Steppe ports. Check locality and replicate 0018 before claiming improvement. The separate historical FLUX.2 small decoder remains at about 0.68.

The trained edge checks pass for 0009, 0013 and 0018, including no opposite-side response
when perturbing a 64-pixel or 8-latent strip. 0018 is 4.658M parameters, 125/139 MiB
encode/decode peak excluding weights at 1024, eager bf16.

More diagnostics with the same 48/16 split and 16 shift crops.

| Model | Scale ratio | Rank / 32 | Bilinear cosine | R² | White R² | Shift |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0006 DINO | 1.41 | 17.18 | 0.466 | 0.735 | 0.550 | 0.707 |
| 0007 FLUX.2 alignment | 1.45 | 19.79 | 0.326 | 0.638 | 0.488 | 0.794 |
| 0018 DCT + VGG | 65.73 | 30.80 | 0.174 | 0.529 | 0.519 | 0.912 |
| 0019 lapped | 60.78 | 31.02 | 0.178 | 0.508 | 0.498 | 0.929 |

DINO helped both linear diagnostics vs 0003 and reduced one-pixel sensitivity at a cost in
patch_fid. Retest on a stronger parent. General learnability remains open.

## Round 6 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0020 | 0018 | AR03 blocks both sides | 0.8218 | 0.1168 | 37.344 | 0.0003757 | 1.466 | 4.70 / 5.59 | 28048 | 5.28 |
| 0021 | 0018 | AR03 decoder blocks | 0.8657 | 0.1307 | 37.239 | 0.0003822 | 1.497 | 3.36 / 5.65 | 27912 | 4.97 |
| 0022 | 0018 | Two-path upsampling | 0.6836 | 0.1219 | 37.486 | 0.0003673 | 1.438 | 3.40 / 5.47 | 28864 | 5.09 |
| 0023 | 0020 | Two-path upsampling | 0.8003 | 0.1298 | 37.154 | 0.0003930 | 1.503 | 4.81 / 6.87 | 25408 | 5.71 |

All four keep the VGG loss and use a local source branch where applicable. 0022 is near the historical small FLUX.2 decoder at 0.68. Compare axial RoPE and replicate 0018 and 0022.

Opposite-edge checks passed for all four AR03 ports. Initial crop test on Axis 0011 and 0333,
256² center core, encoder and decoder cropped independently. At a 320 px halo, 0018 and 0020
matched exactly in both directions. 0022 and 0023 matched exactly on encode, with decoder
RGB RMS 0.000195 and 0.000214. Recheck preserving latent layout and with fixed CUDA shapes.

48/16 linear probe with the same metrics and reference as above.

| Model | Scale ratio | Rank / 32 | Bilinear cosine | R² | White R² | Shift |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0008 | 2.13 | 12.53 | 0.388 | 0.736 | 0.448 | 0.814 |
| 0016 | 61.19 | 30.81 | 0.174 | 0.525 | 0.518 | 0.928 |
| 0020 | 68.37 | 30.65 | 0.177 | 0.544 | 0.534 | 0.891 |
| 0022 | 101.57 | 30.78 | 0.177 | 0.537 | 0.526 | 0.886 |

### Noise sensitivity pilot

[Protocol](../../reports/vaes/ar09_noise.md). CPU fp32, first check on 256 px center crops,
32 4KLSDB images for channel statistics and 12 decoded. Relative white Gaussian noise 10%,
comparison to each clean decode, raw posterior means without HFF. Single scale follows AR04.
Channel scale applies the same fraction of each channel's own std.

| Model | Single scale dB | Worst dB | Channel scale dB | Channel smooth dB |
|---|---:|---:|---:|---:|
| FLUX.2 | 40.36 | 35.66 | 40.01 | 33.59 |
| Qwen-Image 2.1 | 29.99 | 22.87 | 29.94 | 34.70 |
| 0003 | 40.44 | 40.22 | 40.04 | 36.03 |
| 0018 | 36.93 | 36.05 | 31.73 | 31.59 |
| 0022 | 36.04 | 35.16 | 31.52 | 31.58 |

For 0022, 10% channel perturbations applied to the three DC channels only score 31.92 dB,
to all other channels only 42.18 dB, to all channels at equal total power to the single scale
38.90 dB. Reducing only DC noise fivefold gives 40.65 dB. Run the full 1024 diagnostic after
round 7. Check candidates that leave DC to the learned path.

### Round 7 interruption

The launcher exited with SIGTERM on 2026-12-12 around 04:46 UTC after 757–759 s of reported
training. No OOM event or model checkpoint. Partial logs retained under interrupted_0024
through interrupted_0027, excluded from comparison. Start again from initialization and
retain the original four configurations and 1800 s budget.

### Reference and diagnostic follow-up

Reproduced FLUX.2 small on Axis v1 1k, same settings and official encoder as the full
reference. Decoder weights from FLUX.2-small-decoder/diffusion_pytorch_model.safetensors.
patch_fid 0.68114, fid 0.78045, PSNR 36.534, MSE 0.00041430, ΔE00 1.628, enc / dec
65.46 / 88.88 ms, 1542 / 1829 MiB. The gap to 0022 is only 0.0025.

Using [tile_check.py](../../scripts/analysis/ar09_vae/tile_check.py) on the same pair,
a 256 px halo gave zero error in both directions for 0018 and 0022 with fixed shapes.
With cropped tensors, the same halo left decoder RMS 0.000043 and 0.000195,
consistent with shape-dependent bf16 rounding. At 128 px, fixed shapes did show changes.

[1024 results and CPU image grid](../../reports/vaes/ar09_noise.md#results-at-1024-px).
On 24 4KLSDB images, 10% shared / channel / residual dB for FLUX.2 full was
40.19 / 39.91 / 42.87, Qwen 30.83 / 30.64 / 33.92, 0003 41.13 / 40.80 / 41.53,
0018 37.15 / 31.36 / 41.01, 0022 36.22 / 31.19 / 40.79. Dropping DC noise alone
on 0022 raises channel PSNR to 43.16. Test a learned alternative for DC.

### New selection criterion after visual review

At 04:58 UTC the user asked to prefer models without DCT and explore smoother overlap
instead of hard 8×8 synthesis. Finish the active AR08 comparison and replications, then
make learned paths the default. Keep the clean leaderboard intact. Report a separate
recommendation considering latent noise and periodicity. The exact CPU grid files are
in `dev/ar09_vae/images/` on this machine.

On Axis 0350 with 10% per-channel noise, the pooled RMS jump in the decoded error across
8 px boundaries divided by interior jumps was 0.99× for FLUX.2, 1.03× for 0003, 4.42×
for 0018, and 3.98× for 0022. [Protocol](../../reports/vaes/ar09_noise.md#periodic-seams).
On 24 256² 4KLSDB crops, 2% noise already gave 3.03× for 0018, 2.54× for 0022 and
1.04× for 0003. The earlier lapped transform 0019 still gave 2.15×.

CPU synthesis pilot on the first 128 of the 316 calibration crops above. Fixed transforms
without neural corrections, 16 px border discarded, H-axis gradient profile. At 10%
per-channel noise, hard DCT gave 32.79 dB clean PSNR, 10.24× boundary ratio and 10.58×
maximum / minimum gradient RMS across phases. An overlapping 16 px MDCT with a sine window
gave 33.46 dB, 1.01× and 2.54× but higher errors near edges. A separable linear crossfade
on replicated patch edges gave 29.50 dB, 0.91× and 1.34×. A Hann crossfade gave
30.74 dB, 1.31× and 2.04×. Test the linear crossfade with a learned residual.

The [coordinate check](../../reports/vaes/ar09_noise.md#sensitivity-to-latent-coordinates)
improves 0022 from 31.70 to 38.07 dB on per-channel white noise while reducing participation
ratio from 30.37 to 7.74. Keep native measurements and do not treat this as a grid fix.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges).
CPU 24 crops at 256², 10% per-channel noise. RMS change in RGB byte units for normal
images / gray input was 2.84 / 0.36 for FLUX.2 and 2.58 / 2.55 for 0003. Ratio of
noise at detailed vs flat cells after attention / at output was 1.01 / 2.83 for FLUX.2
and 0.86 / 1.05 for 0003. Median posterior deviation relative to channel scale was
23.15% vs 0.78%. Test stronger KL, additional training noise and a nonlinear RGB head.

## Round 7 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0024 | 0020 | AR08 spatial RoPE | 0.8037 | 0.1174 | 37.364 | 0.0003743 | 1.473 | 5.28 / 6.15 | 27096 | 5.28 |
| 0025 | 0024 | 16×16 windows | 0.8091 | 0.1314 | 37.343 | 0.0003737 | 1.473 | 5.27 / 6.17 | 25104 | 5.28 |
| 0026 | 0018 | Seed 1 | 0.7795 | 0.1354 | 37.696 | 0.0003465 | 1.436 | 3.37 / 4.29 | 31136 | 4.66 |
| 0027 | 0022 | Seed 1 | 0.7480 | 0.1316 | 37.395 | 0.0003731 | 1.473 | 3.38 / 5.72 | 26448 | 5.09 |

All four fresh runs completed the full budget. The mean patch_fid for 0018 / 0026 is 0.7398, and for 0022 / 0027 is 0.7158. Neither establishes an advantage over the full FLUX.2 reference at 0.7150. Run 0025 costs about 7% of the steps of 0024 for a tie. Use the simpler window trunk. Next test VGG and DINO without any DCT path, and compare dropping fixed block averages with an explicit 16 px linear crossfade.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0024 | 37.47 | 31.57 | 41.19 | 2.92 | 2.26 | 3.26 | 3.87 | 69.63 | 30.75 | 0.177 | 0.543 | 0.533 | 0.890 |
| 0025 | 37.67 | 31.46 | 41.19 | 2.94 | 2.47 | 3.54 | 4.11 | 64.72 | 30.81 | 0.176 | 0.543 | 0.533 | 0.894 |
| 0026 | 37.29 | 31.26 | 41.01 | 2.99 | 3.12 | 4.42 | 5.12 | 65.02 | 30.84 | 0.174 | 0.532 | 0.522 | 0.902 |
| 0027 | 36.05 | 31.14 | 40.84 | 3.00 | 2.67 | 3.80 | 4.25 | 125.37 | 30.80 | 0.178 | 0.539 | 0.529 | 0.875 |

All four keep the fixed shortcut and show a periodic jump. The AR08 ports have similar linear scores to 0020.

### Selection guidance for the fully learned search

At the user's suggestion, monitor content-dependent sensitivity and whether local
displacements explain the errors. Use the fixed [CPU tests](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges).
On the larger 24 × 1024² diagnostic, 10% channel noise produced G10 / P10 of 1.00 / 1.02
for FLUX.2, 1.03 / 1.05 for 0003, 4.14 / 4.71 for 0018, and 3.59 / 4.02 for 0022.
The same clean weights, latent scales and noise were used to recover earlier profiles,
with at most 0.000008 dB change in any per-image score.

[Freezing the FLUX.2 global responses](../../reports/vaes/ar09_noise.md#which-operations-respond-to-the-noise)
while retaining their clean values kept a 2.90× detailed / flat ratio, compared to 2.83×
unmodified. In the final convolution, independently randomizing all feature perturbation
signs in expectation reduces the ratio to 1.65×. Local feature correlations contribute.

The [24-crop comparison](../../reports/vaes/ar09_noise.md#use-as-a-learnability-signal)
found edge energy shares of 33.8% for FLUX.2 and 33.6% for Qwen, with flat RMS 1.82 vs
6.11. Their gradient predictors explain 28.2% vs 18.4% of remaining edge error. DINO and
FLUX.2 alignment on the early base gave 11.4% and 11.5% edge share vs 11.2% for 0003.
Use these measurements jointly as a diagnostic, with full-set patch_fid still primary.

[Width and architecture controls](../../reports/vaes/ar09_noise.md#decoder-width-and-first-round-architecture-controls).
The small decoder on the same FLUX.2 latents retains a cell ratio of 2.89. The original
four models and pixel flow 0005 all had edge energy shares of 10.4–11.4%. For 0005 the
two decodes use matching pixel sampler noise to measure only the effect of latent error.

## Round 8 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0028 | 0018 | Learn DC, keep 29 AC filters | 0.9852 | 0.1730 | 37.107 | 0.0003913 | 1.554 | 3.34 / 5.10 | 29296 | 4.66 |
| 0029 | 0018 | Linear 16×16 overlap | 0.8755 | 0.1471 | 37.649 | 0.0003514 | 1.427 | 3.43 / 4.36 | 28512 | 4.66 |
| 0030 | 0011 | Discriminator LR ÷4, no DCT | 1.0016 | 0.2060 | 36.568 | 0.0004337 | 1.670 | 3.28 / 4.23 | 30592 | 4.66 |
| 0031 | 0030 | DINOv2-S ×0.05 | 1.1371 | 0.2349 | 36.377 | 0.0004479 | 1.709 | 3.27 / 4.18 | 26040 | 4.66 |

0028 allows all 32 channels to carry learned residuals but zeroes all three DC filters in both directions. 0029 uses linearly weighted overlap-add with edge replication in synthesis. 0030 is equivalent to removing the complete DCT path from 0018. Its gain over 0011 is within the earlier spread, so this is a control for the next round. Test stronger KL, explicit training noise and a nonlinear RGB output at full resolution.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0028 | 42.14 | 38.52 | 41.45 | 1.95 | 1.47 | 1.85 | 1.97 | 6.39 | 30.03 | 0.136 | 0.513 | 0.490 | 0.933 |
| 0029 | 39.45 | 34.05 | 42.10 | 2.52 | 1.44 | 1.71 | 1.86 | 65.14 | 29.58 | 0.146 | 0.483 | 0.454 | 0.943 |
| 0030 | 42.51 | 42.05 | 42.52 | 1.11 | 0.99 | 0.97 | 1.19 | 1.46 | 13.99 | 0.338 | 0.730 | 0.454 | 0.835 |
| 0031 | 41.58 | 41.10 | 42.88 | 1.11 | 0.99 | 0.99 | 1.10 | 1.68 | 14.86 | 0.517 | 0.758 | 0.552 | 0.674 |

The linear blend reduces G10 from 4.14 to 1.71 but leaves a periodic response. Both fully learned models have G10 near one. DINO improves whitened R² by 0.098.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0028 | 0.75 | 3.23 | 3.32 | 3.23 | 10.36 | 9.18 |
| 0029 | 0.90 | 5.09 | 5.33 | 4.97 | 10.63 | 9.87 |
| 0030 | 0.61 | 2.16 | 2.50 | 2.06 | 12.39 | 9.04 |
| 0031 | 0.53 | 2.42 | 2.85 | 2.30 | 12.67 | 8.91 |

0030 remains close to spatially uniform noise. VGG improves the gradient-aligned component compared with 0003. Continue without a fixed transform.

## Round 9 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0032 | 0030 | KL ×10 | 1.0226 | 0.2101 | 36.551 | 0.0004345 | 1.686 | 3.26 / 4.16 | 28688 | 4.66 |
| 0033 | 0030 | KL ×50 | 1.3971 | 0.3411 | 36.698 | 0.0004120 | 1.695 | 3.47 / 4.23 | 27784 | 4.66 |
| 0034 | 0030 | Half-normal noise σ 0.03 | 1.0367 | 0.2132 | 36.917 | 0.0004053 | 1.588 | 3.26 / 4.20 | 30544 | 4.66 |
| 0035 | 0030 | 32-channel full-res RGB head | 1.6145 | 0.4523 | 35.103 | 0.0005982 | 1.903 | 3.30 / 5.66 | 25944 | 4.71 |

0034 adds Gaussian latent perturbations of half-normal scale 0.03 per image, inspired by [RAE decoder training](https://arxiv.org/html/2510.11690v1). Final logged latent RMS is 1.42 vs 0.40 in 0030, so fixed noise weakens as the encoder increases its scale. 0035 inserts 32 full-resolution channels, per-pixel LayerNorm, SiLU and a 3×3 RGB convolution. Test stabilizing the critic and adding learned paths without DCT.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0032 | 42.44 | 41.87 | 42.53 | 1.30 | 0.99 | 0.99 | 1.12 | 1.40 | 18.78 | 0.257 | 0.672 | 0.440 | 0.824 |
| 0033 | 40.64 | 39.77 | 42.85 | 1.75 | 1.04 | 1.13 | 1.18 | 1.27 | 30.02 | 0.144 | 0.368 | 0.350 | 0.967 |
| 0034 | 43.90 | 43.43 | 43.63 | 1.19 | 1.00 | 1.00 | 1.09 | 1.68 | 13.45 | 0.280 | 0.787 | 0.445 | 0.740 |
| 0035 | 42.80 | 41.93 | 42.14 | 1.56 | 0.99 | 0.96 | 1.13 | 1.73 | 21.62 | 0.275 | 0.588 | 0.428 | 0.967 |

0034 beats the 0030 noise score by 1.38 dB and matches the grid-free boundary ratio. The stronger KL in 0033 hurts both linear probes.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0032 | 3.15 | 2.22 | 2.70 | 1.92 | 13.26 | 9.66 |
| 0033 | 16.08 | 2.71 | 3.49 | 2.23 | 14.27 | 16.06 |
| 0034 | 0.81 | 1.80 | 2.56 | 1.41 | 16.22 | 4.44 |
| 0035 | 0.72 | 2.04 | 2.57 | 2.36 | 13.89 | 12.68 |

The 0033 median posterior reached 16%, yet its flat RMS is 2.71. 0034 reaches the FLUX.2 flat RMS level, with lower edge and higher gray RMS. Protect against scale inflation in the next noise test.

### Perceptual gradient check

CPU fp32, raw posterior means and clamped reconstructions on the same 24 center crops
as the edge sweep. Mean VGG LPIPS and the ratio of unweighted VGG LPIPS to RGB L1
output gradient norms, with both computed on the [-1,1] scale. FLUX.2 full 0.02968 /
33.57, 0018 0.04066 / 34.90, 0030 0.05936 / 42.85, 0034 0.05688 / 43.05. On 0030
the cosine between these gradients was 0.054. The VGG coefficient 0.25 therefore gives
a weighted gradient about 10.7× greater than L1 before the critic contribution. This
comparison is on RGB, not parameter gradients.

On four separate evenly spaced 4KLSDB crops, 0030 LPIPS 0.08327 and gradient norm
0.03841. An explicit five-stage implementation matched the value with gradient difference
norm 1.4e-8. Using only the first three levels gave 0.04389 / 0.01124. Adding the first
three normalized feature Gram matrix losses with unit weight gave 0.24415 / 0.07610.
Test the influence of VGG weight, feature depth and texture supervision.

## Round 10 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0036 | 0030 | Discriminator LR ÷4 | 0.9207 | 0.1553 | 37.383 | 0.0003710 | 1.509 | 3.31 / 4.20 | 28672 | 4.66 |
| 0037 | 0030 | No discriminator | 1.0782 | 0.1396 | 37.815 | 0.0003334 | 1.396 | 3.22 / 4.18 | 30160 | 4.66 |
| 0038 | 0030 | Learned 16×16 linear skip | 0.9005 | 0.1783 | 36.423 | 0.0004518 | 1.653 | 3.39 / 4.32 | 31120 | 4.71 |
| 0039 | 0030 | Steppe two-path decoder | 1.2013 | 0.2158 | 36.799 | 0.0004110 | 1.635 | 3.29 / 5.40 | 25936 | 5.09 |

The last logged gradient norm of 0036 is 0.16 vs 4.33 on 0030, 3.99 on 0038 and 17.90 on 0039. The 0038 skip adds independent unstructured 16×16 stride-8 convolution and transposed convolution paths around the model. Select the lower critic LR 6.25e-6 and 0036 as the VGG parent. Replicate and combine changes after the loss comparison.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0036 | 42.57 | 41.82 | 43.70 | 1.25 | 1.03 | 1.05 | 1.08 | 1.95 | 8.74 | 0.469 | 0.807 | 0.472 | 0.776 |
| 0037 | 43.08 | 42.27 | 44.20 | 1.28 | 1.03 | 1.08 | 1.14 | 2.00 | 8.58 | 0.470 | 0.814 | 0.472 | 0.742 |
| 0038 | 43.05 | 38.10 | 43.45 | 1.82 | 1.10 | 1.13 | 1.32 | 4.49 | 20.82 | 0.215 | 0.677 | 0.461 | 0.815 |
| 0039 | 41.95 | 41.01 | 41.78 | 1.31 | 1.04 | 1.08 | 1.10 | 1.51 | 17.92 | 0.271 | 0.665 | 0.417 | 0.849 |

0036 is 3.71 dB more robust to per-channel perturbations than 0038 with a smaller phase spread. Its linear score is higher but rank falls to 8.74.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0036 | 0.57 | 2.15 | 2.76 | 2.11 | 14.26 | 6.51 |
| 0037 | 0.60 | 2.02 | 2.66 | 1.94 | 14.65 | 8.25 |
| 0038 | 0.76 | 3.18 | 3.57 | 3.09 | 11.88 | 6.86 |
| 0039 | 0.70 | 2.38 | 2.72 | 2.27 | 12.09 | 10.45 |

All four still add mostly diffuse errors. Continue to test noise augmentation with sensitivity measured separately from PSNR.

## Round 11 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0040 | 0036 | VGG coefficient 0.1 | 0.9691 | 0.1637 | 37.765 | 0.0003407 | 1.464 | 3.30 / 4.22 | 28648 | 4.66 |
| 0041 | 0036 | VGG coefficient 0.5 | 0.8943 | 0.1728 | 36.834 | 0.0004157 | 1.603 | 3.44 / 4.22 | 27936 | 4.66 |
| 0042 | 0036 | First 3 VGG levels | 1.0736 | 0.1724 | 37.960 | 0.0003238 | 1.426 | 3.33 / 4.22 | 33784 | 4.66 |
| 0043 | 0036 | Add Gram texture ×0.3 | 0.7922 | 0.1456 | 36.474 | 0.0004613 | 1.635 | 3.26 / 4.19 | 23744 | 4.66 |

0043 adds the mean Frobenius norm of the Gram matrix difference on channel-normalized activations from the first three of five VGG stages. Texture weight 0.3 inside the perceptual term, i.e. 0.075 overall. It moves within 0.0772 of FLUX.2 full patch_fid on a single seed. 0042 has the best PSNR here and a higher patch_fid despite taking 20% more steps than 0036. Replicate 0043 and compare lighter and stronger texture objectives after the separate DiT run.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0040 | 42.26 | 41.43 | 43.76 | 1.23 | 1.02 | 1.04 | 1.11 | 2.14 | 8.66 | 0.497 | 0.818 | 0.474 | 0.736 |
| 0041 | 42.94 | 42.35 | 43.18 | 1.20 | 1.01 | 1.03 | 1.08 | 1.62 | 12.05 | 0.370 | 0.766 | 0.450 | 0.814 |
| 0042 | 42.26 | 41.27 | 43.49 | 1.26 | 1.06 | 1.11 | 1.15 | 2.23 | 9.99 | 0.477 | 0.796 | 0.483 | 0.813 |
| 0043 | 42.23 | 41.53 | 42.40 | 1.06 | 1.01 | 1.05 | 1.15 | 1.67 | 12.87 | 0.374 | 0.725 | 0.451 | 0.849 |

0043 avoids the sharp periodic boundary jumps of 0022 and has the lowest color p99 this round. Its 10% noise score remains slightly below 0036.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0040 | 0.70 | 2.24 | 2.84 | 2.12 | 14.00 | 5.77 |
| 0041 | 0.49 | 2.04 | 2.52 | 2.04 | 13.47 | 7.96 |
| 0042 | 0.67 | 2.28 | 2.88 | 2.13 | 13.94 | 5.27 |
| 0043 | 0.55 | 2.27 | 2.61 | 2.17 | 12.20 | 8.51 |

0043 still distributes much of the error away from edges. Its shift measure is 2.0 percentage points above 0036. Track actual generation quality separately.

## Separate generation test after round 11

The user requested a small DiT comparison. Use the [fixed protocol](learnability/README.md)
with FLUX.2 full, 0022, 0031 and 0034. Four simultaneous 30-minute trainings, with full
3,925-sample generation FID every five minutes and matched class counts. The smoke tests
completed 464 matched steps, identical initial weight hash, two fingerprint checks on the
training draws, two evaluations and PNG rendering. Peak memory 4.2–4.6 GB. See the
[generation report](../../reports/vaes/ar09_generation.md) for reference scores and probes.

Separate CPU filter test before continuing VAE training. The isolated overlapping modified
DCT displaced a periodic artifact into the block, while a non-DCT 12-tap wavelet filter
showed little phase variation and still had high absolute sensitivity.
[Results and reproduction](../../reports/vaes/ar09_noise.md#2026-12-12--overlapping-shortcuts-before-training).

### Detail fidelity before the next VAE round

First 32 saved Axis 1k 1024² roundtrips as RGB PNG, standard weights and inference.
Analyze Rec.709 luma with a symmetric Hann window. P is the ratio of pooled output to
input spectral power. C is normalized real cross-power, measuring agreement with the
original amplitudes and phases. Error is pooled squared spectral error divided by
original power. Each range is in cycles per pixel. This small subset is diagnostic.

| VAE | P 0.25–0.375 | C | P 0.375–0.5 | C | Error 0.375–0.5 |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 1.043 | 0.895 | 0.991 | 0.631 | 0.734 |
| FLUX.2 small decoder | 0.974 | 0.889 | 0.907 | 0.620 | 0.727 |
| 0022 | 0.899 | 0.941 | 0.809 | 0.591 | 0.746 |
| 0036 | 0.988 | 0.944 | 0.647 | 0.518 | 0.814 |
| 0040 | 0.987 | 0.951 | 0.720 | 0.586 | 0.726 |
| 0041 | 0.971 | 0.931 | 0.464 | 0.396 | 0.925 |
| 0042 | 0.975 | 0.952 | 0.762 | 0.639 | 0.647 |
| 0043 | 1.041 | 0.904 | 0.594 | 0.358 | 1.043 |

The new clean no-DCT leader 0043 gives lower upper-band correlation than 0036
and 0042. Vary texture weighting and test lower overall perceptual strength.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10 \
    .venv/bin/python -I scripts/analysis/ar09_vae/fidelity.py flux2 flux2_small 0022 0036 0040 0041 0042 0043
```

### Paired FLUX.2 localization pilot

The generation gap motivates initializing from [FLUX.2](https://bfl.ai/techblog/representation-comparison/index.html).
The earlier [decoder-only experiment](../../reports/vaes/flux2_small_decoder_tiling.md) had to
infer the encoder's global statistics from a tile. Here both sides change together.
Use the official full encoder and small decoder. Initialize 52 pointwise affine layers
by folding GroupNorm parameters and fixed population moments from 16 evenly spaced
4KLSDB 192² crops. Replace both mid-block attention operations by attention within
non-overlapping bounded windows with edge padding. Remove the latent BatchNorm.
Neither direction uses current-image statistics. Convolutions retain their learned
weights and both quantization projections. Compression stays at 8× and 32 channels.

CPU float32, 16 different 4KLSDB 256² center crops (18 evenly spaced indices excluding
the endpoints), no fine-tuning, no HFF. Mean and posterior are mean PSNR in dB against
the source, using raw means or one posterior draw. Noise is mean PSNR of the perturbed
decode against the clean decode at 10% of the original per-channel std. Bias is the
mean absolute spatially averaged RGB error in byte units. Latent RMS is the change in
means divided per channel by the original signal std.

| Small-decoder model | Mean | Posterior | Noise | Bias | Latent RMS |
|---|---:|---:|---:|---:|---:|
| Original global | 35.172 | 34.248 | 39.130 | 0.498 | 0.000 |
| Local 4×4 | 34.875 | 33.914 | 39.308 | 0.452 | 0.349 |
| Local 8×8 | 34.996 | 34.040 | 39.386 | 0.450 | 0.306 |
| Local 16×16 | 35.034 | 34.093 | 39.449 | 0.447 | 0.276 |

A separate CPU check reloaded all 62,373,091 parameters of the local 8×8 model.
Both directions matched on a 184×120 input and all parameter gradients were finite.
The 8×8 model kept a median posterior width of 25.0% of the original signal scale.
A classifier fitted on the mean and standard deviation features of official FLUX.2
training latents scored 82.6% on 500 class-balanced Imagenette validation images
and 69.4% on local encodings of the same pixels, without refitting. Cosine 0.942,
RMS change 0.385 in standardized FLUX.2 units. This probe uses 128² inputs, CPU
local encoder against the bf16 reference cache and the same scaling for both.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=22
.venv/bin/python -I scripts/data/calibrate_ar09_flux2.py
.venv/bin/python -I scripts/analysis/ar09_vae/initial_cpu.py
.venv/bin/python -I scripts/analysis/ar09_vae/initial_cpu.py --transfer initial
```

### DiT result and next step

[Full report, sampling and artifact checks](../../reports/vaes/ar09_generation.md).
Imagenette 128², one independent 21.925M DiT per VAE, EMA 0.999, 24 uniform Euler steps,
no guidance or HFF, 3,925 generations per checkpoint. 89,344 matched updates.

| Minutes | Updates | FLUX.2 full | 0022 | 0031 | 0034 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 15,136 | 116.52 | 201.60 | 184.62 | 193.64 |
| 10 | 29,840 | 91.87 | 181.85 | 169.43 | 177.24 |
| 15 | 44,672 | 80.57 | 173.70 | 161.60 | 168.85 |
| 20 | 59,568 | 76.37 | 168.91 | 154.60 | 163.69 |
| 25 | 74,448 | 74.12 | 163.67 | 149.70 | 158.25 |
| 30 | 89,344 | 70.75 | 160.10 | 145.78 | 153.89 |

The same ranking held with another sampling seed and two changed sampling schedules.
On generated smooth patches the excess incidence of coherent color jumps at eight-pixel
boundaries was 11.26 percentage points for 0022, 0.12 for FLUX.2, 0.39 for 0031 and
0.62 for 0034. The real validation reference was 0.76. The DCT shortcut remains excluded
from primary recommendations. Spatial and channel structure matter even after standardizing
the codes. 0031 and 0034 had similar rates beyond ±3σ (1.03% and 1.11%), yet 0031 won
every checkpoint. User requested the [five-minute check](learnability/README.md#five-minute-evaluation-in-later-vae-rounds)
for future representation changes.

### Axis controls before round 12

Standard Axis 1k 1024², posterior means, raw initialization only, bf16, no sampler or HFF.
These rows are outside the 30-minute leaderboard. The [calibration](../ar09_vae/instruction.md#paired-flux2-initialization)
folds all normalization constants. Change the attention windows in encoder and decoder together.
The last column measures RMS color-error jumps at each attention window boundary divided
by the interior RMS, on the first 32 saved roundtrip residuals after average pooling by 8.
Values near one suggest little *average* jump. See the generation test for an example
where this alone missed a visible artifact.

| Model | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | Jump ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original small decoder, 64 px check | 0.6811 | 0.7805 | 36.534 | 0.0004143 | 1.628 | 65.46 / 88.88 | 1.004 |
| Local 4×4 | 1.0808 | 1.3331 | 36.047 | 0.0004343 | 1.657 | 32.46 / 46.51 | 1.004 |
| Local 8×8 | 1.0446 | 1.3044 | 36.161 | 0.0004203 | 1.635 | 32.72 / 50.74 | 1.006 |
| Local 16×16 | 1.0132 | 1.2782 | 36.209 | 0.0004143 | 1.625 | 32.21 / 47.89 | 1.017 |
| Local 32×32 | 0.9914 | 1.2556 | 36.223 | 0.0004122 | 1.623 | 33.40 / 47.70 | 1.030 |

The 8×8 initialization has 0.3635 higher patch_fid than the original. Compare fine-tuning
at 5e-6 and 1e-6, multiply KL by ten and test 16×16 windows. Keep the smaller 0043
line for a separate replicate and objective sweep.

```bash
.venv/bin/python -I scripts/analysis/ar09_vae/window_edges.py flux2_small initial_window_{4,8,16,32}
```

### Encoder and decoder compatibility before training

On CPU use 16 center crops from 4KLSDB at 256², disjoint from the 16 calibration
images. Compare FP32 posterior means without HFF or sampling. The last three columns
are PSNR in dB. Apply the specified conversion to both directions or only the named
side. GroupNorm and global attention remain research controls. Only rows with
both fixed population affine transforms and bounded attention in both directions
are eligible local architectures.

| Decoder weights | Normalization | Attention | Both | Only decoder | Only encoder |
|---|---|---|---:|---:|---:|
| FLUX.2 small | GroupNorm | Global | 35.17 | 35.17 | 35.17 |
| Small | GroupNorm | 8×8 | 35.03 | 34.81 | 34.95 |
| Small | Affine | Global | 35.05 | 25.83 | 23.61 |
| Small | Affine | 8×8 | 35.00 | 25.65 | 23.45 |
| Small | Affine | 16×16 | 35.03 | 25.73 | 23.52 |
| FLUX.2 full | GroupNorm | Global | 35.32 | 35.32 | 35.32 |
| Full | GroupNorm | 8×8 | 35.17 | 34.95 | 35.08 |
| Full | Affine | Global | 35.19 | 26.01 | 23.54 |
| Full | Affine | 8×8 | 35.14 | 25.82 | 23.38 |
| Full | Affine | 16×16 | 35.18 | 25.90 | 23.46 |

The large penalty for a one-sided conversion comes primarily from changing the
normalization. A paired conversion restores most of the PSNR even before training.
With 8×8 windows and fixed affine, small-decoder source codes and local codes have
0.956 cosine after division by the source channel standard deviations. This still
allows large changes in brightness and hue for an incompatible decoder. See
`dev/ar09_vae/images/paired-localization.png` for six fixed examples. The earlier
decoder-only failure in CONTEXT history 29 remains relevant to changing an existing
pipeline. It does not exclude using a local pair in a newly trained pipeline.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=18
.venv/bin/python -I scripts/data/calibrate_ar09_flux2.py --full
.venv/bin/python -I scripts/analysis/ar09_vae/localization.py
.venv/bin/python -I scripts/analysis/ar09_vae/localization.py --full
.venv/bin/python -I scripts/analysis/ar09_vae/paired_decoders.py
```

## Round 12 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0044 | FLUX.2 small | Local 8×8. LR 5e-6 | 0.3626 | 0.2318 | 38.422 | 0.0003006 | 1.306 | 32.48 / 47.55 | 21456 | 62.37 |
| 0045 | 0044 | LR 1e-6 | 0.3625 | 0.3192 | 38.005 | 0.0003253 | 1.359 | 32.84 / 49.67 | 20920 | 62.37 |
| 0046 | 0044 | KL ×10 | 0.3844 | 0.2337 | 38.407 | 0.0003022 | 1.306 | 32.19 / 45.45 | 22800 | 62.37 |
| 0047 | 0044 | 16×16 attention | 0.3688 | 0.2373 | 38.411 | 0.0003018 | 1.304 | 33.12 / 48.89 | 20584 | 62.37 |

Use both pretrained directions from the small decoder release. Fold group statistics into pointwise affine layers and run the original attention projections in non-overlapping local windows. Use 0043 VGG texture and GAN losses, critic LR 2.5e-5, batch 4, 256², 160-step warmup. Keep a sampled stochastic KL posterior. On Axis 1k, FLUX.2 full / original small reach 0.7150 / 0.6811 patch_fid. All four local runs pass both. The gap between 0044 and 0045 is only 0.0001, and 0044 improves full-image FID by 0.0874, PSNR by 0.42 dB and ΔE00 by 0.053. Plan to replicate and test the full decoder. The five-minute generation check is especially important given the normalization change.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0044 | 42.71 | 40.55 | 44.04 | 1.28 | 1.00 | 1.01 | 1.02 | 1.81 | 24.31 | 0.495 | 0.419 | 0.336 | 0.658 |
| 0045 | 42.35 | 40.62 | 43.74 | 1.27 | 1.00 | 1.01 | 1.02 | 1.65 | 24.58 | 0.537 | 0.456 | 0.367 | 0.611 |
| 0046 | 43.13 | 40.68 | 44.02 | 1.30 | 1.00 | 1.01 | 1.02 | 1.83 | 26.87 | 0.428 | 0.356 | 0.304 | 0.686 |
| 0047 | 42.61 | 40.57 | 44.01 | 1.27 | 1.00 | 1.01 | 1.02 | 1.77 | 24.30 | 0.500 | 0.423 | 0.341 | 0.652 |

All four local models are close to unity at stride eight under Gaussian error. Their linear 2× and whitened scores are below the FLUX.2 reference. 0045 retains the strongest linear predictability among the four.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0044 | 2.32 | 1.84 | 4.75 | 0.89 | 32.35 | 29.33 |
| 0045 | 2.66 | 1.80 | 4.76 | 0.80 | 33.11 | 30.12 |
| 0046 | 7.73 | 1.82 | 4.66 | 0.88 | 32.27 | 29.82 |
| 0047 | 2.34 | 1.83 | 4.73 | 0.86 | 32.41 | 29.54 |

The response to latent errors is concentrated on edges with similar magnitude to FLUX.2. The relative posterior widths of 2.3–7.7% remain much smaller than the original. This is one possible explanation for the trade-off in generation, though the stronger KL in 0046 alone did not help.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| initial8 | 298.7 | 129.68 | 78.47 | 57.22 | -0.06 | 80.66 | 0.602 | 0.351 |
| 0036 | 272.2 | 188.36 | 129.54 | 22.57 | 0.91 | 45.50 | 0.282 | 1.063 |
| 0043 | 300.5 | 196.99 | 138.34 | 22.29 | -0.31 | 43.75 | 0.248 | 1.245 |
| 0044 | 293.2 | 152.83 | 101.58 | 43.36 | 0.07 | 67.03 | 0.328 | 0.374 |
| 0045 | 294.6 | 143.97 | 93.57 | 46.52 | 0.10 | 71.82 | 0.392 | 0.345 |
| 0046 | 274.0 | 155.59 | 103.70 | 41.50 | 0.09 | 66.06 | 0.271 | 0.400 |
| 0047 | 301.9 | 151.28 | 100.15 | 42.14 | 0.12 | 68.36 | 0.338 | 0.372 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

An independent repeat of the five-minute FLUX.2 test took 291.4 seconds and reproduced both the EMA checkpoint and all saved Inception features bit for bit. 0045 is strongest in the round for generation and ridge accuracy and tied for reconstruction. The lack of periodic color steps and the near-reference edge response alone do not ensure good generation. All four regress relative to the zero-update local initialization despite looking roughly Gaussian in the tails. See the [five-minute controls](../../reports/vaes/ar09_generation.md#update-2026-12-12--fine-tuning-and-decoder-control).

### Image-specific gains and locality

On the 1,000 paired images 0044 improved PSNR on 999 by a mean of 1.857 dB
over FLUX.2 full across the set. ΔE00 also improved on 999. For 0045 the same
counts are 999 and 993 with a 1.439 dB average PSNR gain. The common exception
for PSNR is 0841, which has fine parallel traces. In the first 32 samples the
0.375–0.5 cycles/pixel luma correlation, power ratio and relative error were
0.631 / 0.991 / 0.734 for FLUX.2 full, 0.690 / 0.873 / 0.584 for 0044 and
0.674 / 0.863 / 0.611 for 0045. Finer details have lower power but better
agreement with the reference. The PNGs `dev/ar09_vae/images/axis-0044-vs-flux2.png`
and `axis-0045-vs-flux2.png` include the worst regression. Recomputing each batch
gave the original per-image PSNR within 1e-5 dB.

For a 256×256 central region aligned to the attention windows, trace support back
through the actual convolution kernels, upsampling, downsampling and window partitions.
All margins below are in RGB pixels, at both ends of each axis.

| Runs | Alignment | Encoder before / after | Decoder before / after | Padded margin per stage | Margin for combined roundtrip |
|---|---:|---:|---:|---:|---:|
| 0044–46 | 64 | 141 / 148 | 152 / 152 | 192 | 320 |
| 0047 | 128 | 205 / 212 | 152 / 152 | 256 | 384 |

The bf16 fixed-shape perturbation gave exact zero differences at these individual
stage margins in 0044 and 0047. Actual crops change kernel shapes and rounding.
For instance 0044's 192-pixel crop gives an RMS of 0.00507 in codes and 0.000797
in RGB in bf16. On CPU float32, the 0044, 0045 and 0047 maximum absolute crop errors
are below 5.4e-6 in raw codes, 1.2e-6 in decoded RGB and 1.4e-6 in the combined
roundtrip on image 0350. For the 0047 combined check the reference has 128 extra
pixels of reflected context on each side so the output has an independent exterior.

```bash
.venv/bin/python -I scripts/analysis/ar09_vae/paired_axis.py 0044 0045 --sheet
.venv/bin/python -I scripts/analysis/ar09_vae/tile_check.py 0044 --halo 64 128 192 256 --fixed-shape
.venv/bin/python -I scripts/analysis/ar09_vae/tile_check.py 0047 --halo 128 256 --fixed-shape
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=20 .venv/bin/python -I scripts/analysis/ar09_vae/local_support.py 0044 0045 0047 --verify
```

Omit `--fixed-shape` for actual cropped tiles. The separate [generation report](../../reports/vaes/ar09_generation.md)
includes cross-decoding and results of a pointwise linear transfer experiment.

### Planning the next representation changes

Test alignment directly on the pretrained means. Compare against just reducing
the encoder LR and against changing the decoder. [BFL](https://bfl.ai/techblog/representation-comparison/index.html)
discusses semantic regularization and spectrum. [VA-VAE](https://openaccess.thecvf.com/content/CVPR2025/papers/Yao_Reconstruction_vs._Generation_Taming_Optimization_Dilemma_in_Latent_Diffusion_Models_CVPR_2025_paper.pdf)
also motivates a margin on pairwise similarities. The [calibration](learnability/README.md#spatial-relationships)
estimates fixed weights using the median ratio of reconstruction to alignment
gradient norms with respect to the quantization projection. Based on eight
4KLSDB crops, 256², CPU fp32, one posterior sample each with KL and critic
excluded from the gradient comparison.

| Loss | Initial local 8×8 | 0044 | 0045 |
|---|---:|---:|---:|
| MSE to raw FLUX.2 means | 0.302 | 0.084 | 0.108 |
| Same with per-image spatial offsets removed | 0.971 | 0.257 | 0.270 |
| MSE after 2× pooling | 0.307 | 0.086 | 0.110 |
| Cosine on 2× pooled FLUX.2 tokens | 1.357 | 0.254 | 0.346 |
| DINOv2-S similarity matrix, margin 0.25 | 2.028 | 1.144 | 1.606 |
| DINOv2-S similarity matrix, zero margin | 1.242 | 0.619 | 0.779 |
| FLUX.2 similarity matrix, margin 0.1 | 0.877 | 0.258 | 0.271 |

For the first test use 0.02 on the raw means, about one fifth of the reconstruction
gradient scale near 0045. The initial local model has less discrepancy so it gets a
smaller contribution. The penalty is a training-only comparison with a frozen
teacher. Keep the ELBO's KL component enabled and reconstruction stochastic throughout.

## Round 13 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0048 | 0043 | Second seed | 0.7911 | 0.1583 | 36.467 | 0.0004537 | 1.637 | 3.31 / 4.21 | 24432 | 4.66 |
| 0049 | 0043 | Gram weight 0.15 | 0.8997 | 0.1506 | 36.962 | 0.0004040 | 1.600 | 3.23 / 4.19 | 23944 | 4.66 |
| 0050 | 0043 | Gram weight 0.6 | 0.7471 | 0.1657 | 36.256 | 0.0004876 | 1.684 | 3.31 / 4.23 | 26216 | 4.66 |
| 0051 | 0043 | Perceptual weight 0.1 | 0.8697 | 0.1384 | 37.210 | 0.0003886 | 1.549 | 3.28 / 4.23 | 23616 | 4.66 |

Compact, fully learned architecture with 4.66M parameters and no fixed DCT. 0043 and 0048 averaged 0.7916. The 0050 texture weight of 0.6 applies inside the 0.25 perceptual term. Its 0.7471 patch_fid is still above FLUX.2 full at 0.7150 and far above 0045. Its 4.23 ms decode is a useful speed reference compared to 49.67 ms for 0045. Return to local FLUX.2 with a second seed of 0045, reduce the encoder rate only, add raw teacher alignment and compare the full-size decoder.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0048 | 42.20 | 41.11 | 42.35 | 1.15 | 0.98 | 1.01 | 1.08 | 2.16 | 13.98 | 0.333 | 0.696 | 0.452 | 0.849 |
| 0049 | 42.48 | 41.82 | 42.75 | 1.05 | 1.02 | 1.05 | 1.09 | 1.63 | 12.74 | 0.386 | 0.738 | 0.459 | 0.848 |
| 0050 | 42.05 | 41.41 | 42.67 | 1.02 | 1.00 | 0.99 | 1.13 | 1.73 | 10.86 | 0.433 | 0.745 | 0.453 | 0.828 |
| 0051 | 42.23 | 41.42 | 43.36 | 1.06 | 1.01 | 1.02 | 1.11 | 1.87 | 9.51 | 0.473 | 0.787 | 0.469 | 0.791 |

No large stride-eight amplification. 0051 is strongest in both 2× linear metrics. None of the four have undergone a dedicated DiT check because this round concerns reconstruction losses and replication.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0048 | 0.56 | 2.38 | 2.71 | 2.27 | 12.08 | 9.37 |
| 0049 | 0.57 | 2.19 | 2.59 | 2.10 | 12.72 | 8.79 |
| 0050 | 0.51 | 2.28 | 2.67 | 2.16 | 12.52 | 8.61 |
| 0051 | 0.68 | 2.27 | 2.73 | 2.13 | 13.08 | 7.69 |

The edge energy share stays at 12–13% with flat-region RMS above 2.19, close to the scratch parent. Texture matching does little to change the pattern of the decoder response.

### Candidate leakage audit, 2026-12-12

During round 14, a [data check](../../reports/vaes/ar09_vae.md#data-audit-2026-12-12)
found seven shared photos with different stored RGB bytes between the original
4KLSDB cache and Axis v1 1k. Independent DINOv2-S and 32×32 luminance searches
found the same seven. SIFT and visual comparison confirmed them. A replay of
the original random sampler gives 10 affected crops out of 85,824 for 0044 and
10 out of 83,680 for 0045. Removing these images from both PSNR comparisons
leaves the gain for 0044 at 1.86 dB. The first 14 rounds use the same intact
training cache and sampler. Keep the 1k evaluator unchanged. Run a separate
993-image sensitivity check and a screened sampler trial in the next round.

## Round 14 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0052 | 0045 | Second seed | 0.3761 | 0.3206 | 37.999 | 0.0003247 | 1.356 | 32.61 / 49.62 | 21296 | 62.37 |
| 0053 | 0044 | Encoder LR ×0.02 | 0.4581 | 0.4118 | 37.814 | 0.0003326 | 1.381 | 32.92 / 50.98 | 20928 | 62.37 |
| 0054 | 0044 | Raw FLUX.2 MSE ×0.02 | 0.4351 | 0.3403 | 38.019 | 0.0003216 | 1.350 | 32.26 / 47.80 | 18656 | 62.37 |
| 0055 | 0044 | Full decoder | 0.3540 | 0.2221 | 38.619 | 0.0002879 | 1.282 | 33.06 / 80.82 | 16272 | 84.05 |

Each run starts from the specified external source with a local conversion. The full decoder variant uses its own calibration. 0053 separates the AdamW parameter groups, training the encoder and quantization projection at 1e-7 peak with a 5e-6 decoder. 0054 adds 0.02 times MSE to the raw means of a frozen original FLUX.2 encoder. The training-only teacher remains absent from the model. 0055 improves PSNR by 0.20 dB over 0044 but takes 80.82 vs 47.55 ms to decode. Two seeds of 0045 average 0.3693 at 38.00 dB and generation FID 144.08. All four short DiT checks ran through the optional phase hook, after successful smoke and full Axis evaluations.

The [993-image rerun](../../reports/vaes/ar09_vae.md#update-2026-12-12--round-14-and-overlap-sensitivity)
omits the seven shared photos and recomputes both FIDs. Patch_fid changed by less
than 0.0021 in all four cases, leaving 0055 at 0.3555, 0044 at 0.3642, 0054 at
0.4371 and FLUX.2 full at 0.7171. 0054 and 0055 each improve PSNR on 1,000/1,000
images vs the original FLUX.2. The next run will measure the effect of replacing
the affected training draws.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0052 | 42.34 | 40.61 | 43.73 | 1.27 | 1.00 | 1.00 | 1.02 | 1.65 | 24.58 | 0.535 | 0.453 | 0.366 | 0.612 |
| 0053 | 41.48 | 40.56 | 43.46 | 1.26 | 1.00 | 1.00 | 1.02 | 1.40 | 23.40 | 0.617 | 0.527 | 0.432 | 0.499 |
| 0054 | 41.18 | 40.36 | 43.27 | 1.27 | 1.00 | 1.00 | 1.01 | 1.41 | 21.68 | 0.639 | 0.559 | 0.453 | 0.451 |
| 0055 | 42.70 | 40.61 | 44.02 | 1.28 | 1.01 | 1.02 | 1.02 | 1.78 | 24.62 | 0.496 | 0.419 | 0.338 | 0.660 |

0054 restores much of the linear cross-resolution correspondence. On the whitened probe its R² rises from 0.336 to 0.453. Its one-pixel shift response falls to 0.451.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0052 | 2.66 | 1.80 | 4.77 | 0.80 | 33.15 | 29.85 |
| 0053 | 5.72 | 1.80 | 4.85 | 0.80 | 33.52 | 28.30 |
| 0054 | 1.86 | 1.85 | 4.91 | 0.75 | 33.13 | 27.67 |
| 0055 | 2.30 | 1.83 | 4.75 | 0.89 | 32.50 | 29.74 |

The edge energy share stays between 32.5% and 33.5%. The much stronger generation of 0054 comes despite the narrowest posterior at 1.86% and slightly worse flat-patch error. See the CPU images in the noise report.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0045 | 294.6 | 143.97 | 93.57 | 46.52 | 0.10 | 71.82 | 0.392 | 0.345 |
| 0052 | 294.8 | 144.19 | 93.18 | 46.24 | 0.09 | 71.90 | 0.389 | 0.343 |
| 0053 | 299.3 | 125.51 | 77.03 | 54.50 | 0.13 | 79.29 | 0.548 | 0.356 |
| 0054 | 277.9 | 124.13 | 77.04 | 56.97 | 0.10 | 79.54 | 0.548 | 0.369 |
| 0055 | 307.8 | 151.09 | 100.16 | 43.36 | 0.02 | 67.44 | 0.326 | 0.374 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

The two 0045 seeds differ by 0.21 FID, while preserving the original means in 0054 gains 28.69 over 0044. A pointwise map from 0054 to FLUX.2 explains 94.2% of the reference code energy. DINO and FLUX.2 token-similarity correlations are 0.550 and 0.963. 0053 ties 0054 on KID. A common FLUX.2 DiT checkpoint decoded with 0054 instead yields FID 134.37, consistent with some remaining incompatibility. Next, compare the sampler control and three ways of matching spatial structure.

## Round 15 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0056 | 0044 | Screened sampler | 0.3776 | 0.2354 | 38.400 | 0.0003026 | 1.308 | 32.63 / 48.69 | 21136 | 62.37 |
| 0057 | 0056 | DINOv2-S pairwise ×0.30 | 0.4140 | 0.2837 | 38.209 | 0.0003108 | 1.332 | 32.94 / 50.95 | 20512 | 62.37 |
| 0058 | 0056 | FLUX.2 pairwise ×0.06 | 0.4079 | 0.3077 | 38.187 | 0.0003138 | 1.334 | 32.32 / 49.55 | 18632 | 62.37 |
| 0059 | 0056 | Centered FLUX.2 ×0.065 | 0.4552 | 0.3581 | 37.863 | 0.0003300 | 1.365 | 33.14 / 51.73 | 16880 | 62.37 |

The new sampler excludes seven shared photos, with replacement draws from an independent generator. Replaying all four training streams verifies zero affected examples in 84,544, 82,048, 74,528 and 67,520 draws. The original 1k benchmark stays unchanged. Relative to 0044 the new control adds 0.0150 patch_fid and changes generation FID by −0.28. Wall-clock training also changes the step count. 0057 and 0058 match pairwise token cosine similarities with margins of 0.25 and 0.10. 0059 matches the FLUX.2 means after subtracting the spatial mean of the difference from the training residual. All teachers are frozen and training-only. Next, measure the weight dependence of direct matching on the same sampler and try the full decoder.

### Encoder moment ablation before fine-tuning

On the same 16 training crops at 256² as the localization check, the local
initialization with 8×8 windows gives 35.00 dB, with RMS deviation of 0.306
from the official encoder after scaling each channel by its observed std.
Holding the decoder at its local initialization, restoring the original
image-wide statistics in the first encoder stage reduces that deviation
to 0.264 but PSNR drops to 28.28 dB. Restoring all encoder statistics gives
0.213 and 25.75 dB. These two global controls are diagnostic only.
Reintroducing just the final encoder normalization with local 25×25 running
moments gives 0.290 and 31.57 dB. The same change on the first residual block
in the bottleneck gives 0.302 and 35.01 dB. Keep fixed affine layers for now.
An independent capacity ablation will compare costs of bypassing residual
branches before joint adaptation.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0056 | 42.70 | 40.55 | 44.03 | 1.28 | 1.00 | 1.01 | 1.02 | 1.80 | 24.32 | 0.495 | 0.419 | 0.336 | 0.656 |
| 0057 | 41.30 | 40.58 | 43.57 | 1.32 | 1.00 | 1.00 | 1.01 | 1.31 | 27.28 | 0.581 | 0.479 | 0.420 | 0.539 |
| 0058 | 41.40 | 40.63 | 43.62 | 1.26 | 1.00 | 1.01 | 1.02 | 1.32 | 22.70 | 0.596 | 0.513 | 0.408 | 0.527 |
| 0059 | 40.71 | 39.96 | 43.22 | 1.27 | 1.00 | 1.00 | 1.01 | 1.42 | 19.98 | 0.685 | 0.609 | 0.481 | 0.408 |

The centered loss in 0059 gives R² 0.609, about equal to FLUX.2 at 0.606. Whitened R² is 0.481 vs 0.490. G10 stays within 1% of unity across all four candidates.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0056 | 2.33 | 1.84 | 4.74 | 0.89 | 32.31 | 29.54 |
| 0057 | 1.97 | 1.86 | 4.63 | 0.89 | 31.23 | 27.56 |
| 0058 | 1.95 | 1.81 | 4.71 | 0.78 | 32.69 | 28.45 |
| 0059 | 1.74 | 1.89 | 5.17 | 0.71 | 33.95 | 27.08 |

0059 reaches 34.0% edge energy and 0.71 gray RMS. Its absolute error in flat image regions is slightly larger than that of 0056.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0054 | 277.9 | 124.13 | 77.04 | 56.97 | 0.10 | 79.54 | 0.548 | 0.369 |
| 0056 | 295.7 | 152.55 | 101.50 | 43.03 | 0.08 | 67.54 | 0.330 | 0.376 |
| 0057 | 301.6 | 137.72 | 88.01 | 49.20 | 0.07 | 76.33 | 0.495 | 0.322 |
| 0058 | 278.9 | 130.65 | 83.23 | 54.42 | 0.06 | 78.32 | 0.493 | 0.357 |
| 0059 | 308.7 | 123.04 | 76.92 | 56.87 | 0.08 | 79.62 | 0.587 | 0.340 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

0059 and 0054 are tied on the short generation test. Paired KID difference is −0.12 ± 0.68 in the table units, conditional on training. The high ridge score and strong correspondence across resolutions agree for 0059. 0057 and 0058 have almost the same neighboring correlations yet differ by 7.06 in generation FID. See the [spatial alignment comparison](../../reports/vaes/ar09_generation.md#update-2026-12-12--spatial-alignment-on-screened-data).

### Capacity screen before adaptation

The full local pair at initialization contains 34.42M encoder and 49.62M
decoder parameters, plus two 1×1 projections. CPU fp32, posterior means
on ten center crops of 4KLSDB at 192², no HFF. Disabling the second 512-wide
residual branch in the last encoder down block leaves 37.50 dB vs 37.40 dB
intact but moves the codes by 0.320 channel standard deviations RMS.
Bypassing the first residual branch of the first decoder up block gives
36.42 dB. Each removes 4.722M parameters. These are one-block sensitivity
checks on training crops. Use the full benchmark after joint training.
For expansion the second convolution and bias of each new residual branch
are initialized to zero. A 128×192 CPU test verified exact equality to
the initial model after saving and reloading the state dict in memory.
Adding two such branches to either side gives 93.49M parameters and
removing one gives 79.32M. Both changes use the same stride-8 resolution
so that the cost per added parameter is matched across sides.

### Scale of candidate detail losses

CPU fp32, 12 training crops of 256², one posterior sample each. Compare the
gradient norms of L1 plus 0.25 times the VGG objective and each alternative
loss at the RGB output. On 0055 the median ratios are 6.69 for mean absolute
differences of Fourier amplitudes over overlapping 16² and 32² Hann windows,
7.36 for differences of local high-pass RMS, and 7.13 for differences in local
directional derivative RMS. On the full initialization the ratios are
11.96 / 10.90 / 10.24. At the final projection these differences have cosine
0.75 / 0.06 / 0.05 with the reconstruction gradient on 0055. This motivates
trying a weight of 2 for spectra and 4 for the local texture terms after
measuring the sensitivity to GAN and Gram matching. No transforms enter
the inference graph.

## Round 16 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0060 | 0056 | FLUX.2 MSE ×0.02 | 0.4327 | 0.3419 | 37.991 | 0.0003232 | 1.355 | 32.63 / 51.36 | 17360 | 62.37 |
| 0061 | 0056 | FLUX.2 MSE ×0.005 | 0.4128 | 0.2929 | 38.165 | 0.0003131 | 1.332 | 32.95 / 49.61 | 16984 | 62.37 |
| 0062 | 0056 | FLUX.2 MSE ×0.08 | 0.4657 | 0.4221 | 37.800 | 0.0003341 | 1.377 | 32.30 / 47.14 | 18576 | 62.37 |
| 0063 | 0060 | Full decoder | 0.4216 | 0.3090 | 38.240 | 0.0003082 | 1.324 | 33.16 / 78.69 | 13840 | 84.05 |

0060 repeats 0054 with the screened sampler, differing by −0.0024 patch_fid and −0.64 generation FID. All four train on raw means with an original FLUX.2 encoder providing a frozen target, absent at inference. The full decoder in 0063 adds 0.25 dB over 0060 and takes 78.69 ms instead of 51.36. Its patch_fid gain of 0.0111 is below the 0.0136 seed gap observed in 0045/0052. 0063 is a promising balanced configuration for an independent downstream comparison. Next, isolate the contribution of the adversarial and texture terms with a screened full pair, then vary encoder and decoder capacity at matched parameter counts.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0060 | 41.19 | 40.36 | 43.28 | 1.27 | 1.00 | 1.01 | 1.01 | 1.41 | 21.66 | 0.640 | 0.560 | 0.454 | 0.450 |
| 0061 | 41.34 | 40.39 | 43.55 | 1.26 | 1.00 | 1.00 | 1.01 | 1.43 | 22.09 | 0.634 | 0.553 | 0.444 | 0.486 |
| 0062 | 41.14 | 40.37 | 43.09 | 1.26 | 1.00 | 1.00 | 1.01 | 1.40 | 21.51 | 0.640 | 0.560 | 0.455 | 0.433 |
| 0063 | 41.21 | 40.38 | 43.29 | 1.26 | 1.01 | 1.01 | 1.02 | 1.41 | 21.65 | 0.639 | 0.559 | 0.453 | 0.452 |

The stronger teacher weight makes the codes less sensitive to a one-pixel shift but changes cross-resolution R² by only 0.0004 from 0060. The larger decoder in 0063 changes the R² by −0.0011.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0060 | 1.86 | 1.84 | 4.91 | 0.75 | 33.19 | 27.42 |
| 0061 | 1.87 | 1.85 | 4.88 | 0.77 | 33.05 | 27.56 |
| 0062 | 1.87 | 1.85 | 4.92 | 0.74 | 33.17 | 27.32 |
| 0063 | 1.90 | 1.85 | 4.91 | 0.74 | 33.09 | 27.87 |

The four variants agree within 0.2 percentage points on edge energy. See the CPU noise grid at dev/ar09_vae/images/round16-errors-8x.png and the [tile verification](../../reports/vaes/ar09_vae.md#update-2026-12-12--paired-decoder-sizes-and-spatial-dependence).

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0054 | 277.9 | 124.13 | 77.04 | 56.97 | 0.10 | 79.54 | 0.548 | 0.369 |
| 0060 | 299.2 | 123.49 | 76.45 | 57.15 | 0.03 | 79.52 | 0.549 | 0.368 |
| 0061 | 304.9 | 128.62 | 80.68 | 55.62 | 0.06 | 78.42 | 0.539 | 0.358 |
| 0062 | 280.8 | 123.34 | 76.52 | 58.19 | 0.10 | 80.03 | 0.552 | 0.374 |
| 0063 | 309.9 | 121.80 | 75.28 | 57.66 | 0.06 | 79.67 | 0.547 | 0.369 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

0063 recovers 94.3% of the reference code energy with a pointwise linear map vs 94.2% for 0060. 0062 recovers 95.2% but scores worse on generation FID. Relative to 0054 the paired KID difference for 0063 is −1.76 ± 0.44, one sampling standard error with the trained DiTs fixed. This result is still 5.27 FID behind FLUX.2. The paired small/full decoder size comparisons are in the [capacity report](../../reports/vaes/ar09_vae.md#update-2026-12-12--paired-decoder-sizes-and-spatial-dependence).

## Round 17 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0064 | 0056 | Full decoder | 0.3560 | 0.2146 | 38.631 | 0.0002889 | 1.280 | 32.66 / 76.21 | 16656 | 84.05 |
| 0065 | 0064 | Adversarial weight 0 | 0.3407 | 0.2025 | 38.978 | 0.0002682 | 1.273 | 32.97 / 78.18 | 16400 | 84.05 |
| 0066 | 0064 | Gram weight 0 | 0.5003 | 0.2073 | 38.945 | 0.0002678 | 1.241 | 32.40 / 73.62 | 17832 | 84.05 |
| 0067 | 0064 | Critic LR 1e-4 | 0.3672 | 0.2488 | 38.442 | 0.0002993 | 1.301 | 33.14 / 73.70 | 16152 | 84.05 |

0064 repeats 0055 with the screened sampler, agreeing within 0.0020 patch_fid and 0.57 generation FID. 0065 keeps the discriminator updates and cost intact but disables its gradient to the autoencoder. 0066 keeps VGG LPIPS and GAN with the Gram term set to zero. 0067 quadruples critic LR. All four use the 84.05M local pair and no alignment. Against 0064 the 0065 gain only narrowly exceeds the seed spread measured on the small model. Repeat with another seed and remove the unused critic entirely. First compare encoder and decoder depth separately against 0065.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0064 | 42.72 | 40.58 | 44.00 | 1.28 | 1.01 | 1.01 | 1.02 | 1.80 | 24.58 | 0.495 | 0.418 | 0.338 | 0.662 |
| 0065 | 43.06 | 40.74 | 44.32 | 1.28 | 1.00 | 1.00 | 1.03 | 1.84 | 24.40 | 0.496 | 0.421 | 0.339 | 0.663 |
| 0066 | 43.12 | 40.65 | 44.29 | 1.29 | 1.01 | 1.01 | 1.02 | 1.89 | 24.50 | 0.482 | 0.412 | 0.330 | 0.674 |
| 0067 | 42.25 | 40.55 | 43.75 | 1.28 | 1.00 | 1.01 | 1.02 | 1.65 | 25.25 | 0.489 | 0.410 | 0.334 | 0.649 |

All boundary ratios are within 1.4% of unity. 0065 improves the 2× linear probe by only 0.0025 R². On the first 32 Axis images, power vs source at 0.375–0.5 cycles per pixel is 0.877 for 0065 vs 0.801 for 0066.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0064 | 2.28 | 1.84 | 4.76 | 0.88 | 32.40 | 29.38 |
| 0065 | 2.26 | 1.81 | 4.71 | 0.89 | 32.73 | 31.59 |
| 0066 | 2.32 | 1.85 | 4.73 | 0.92 | 32.18 | 29.41 |
| 0067 | 2.36 | 1.84 | 4.77 | 0.88 | 32.46 | 29.50 |

The shift statistic rises to 31.59% in 0065, despite its generation FID remaining above 150. It has a similar edge concentration to FLUX.2 and larger gray-field error.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0055 | 307.8 | 151.09 | 100.16 | 43.36 | 0.02 | 67.44 | 0.326 | 0.374 |
| 0064 | 299.6 | 151.66 | 100.70 | 43.44 | 0.07 | 67.11 | 0.324 | 0.375 |
| 0065 | 304.6 | 152.10 | 100.90 | 41.91 | 0.08 | 66.98 | 0.323 | 0.376 |
| 0066 | 280.9 | 155.78 | 104.62 | 41.25 | 0.10 | 65.32 | 0.313 | 0.397 |
| 0067 | 309.0 | 150.07 | 98.52 | 43.77 | 0.03 | 68.59 | 0.343 | 0.366 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

With the same generation training and sampling, zero GAN weight improves reconstruction but changes generation FID by only +0.43. Zero Gram matching worsens generation by 4.11. The much larger remaining gap to FLUX.2 suggests preserving encoder structure separately.

### Regular patterns

[Native details and synthetic gratings](../../reports/vaes/ar09_noise.md#update-2026-12-12--losing-periodic-input-detail)
show a loss of contrast for exactly periodic stripes. FLUX.2 retains 0.058
of the input amplitude at a period of eight, 0065 retains 0.027, while the
scratch 0036 retains 0.988. On natural images the corresponding transfer
over nearby Fourier bins is 0.977, 0.978 and 0.973 respectively. Keep the
synthetic case as a stress test, separate from the false seam screen.

## Round 18 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0068 | 0065 | Encoder −1 block | 0.3398 | 0.2025 | 38.980 | 0.0002683 | 1.273 | 31.75 / 77.05 | 16808 | 79.32 |
| 0069 | 0065 | Decoder −1 block | 0.3468 | 0.2085 | 38.946 | 0.0002701 | 1.278 | 32.92 / 79.47 | 16432 | 79.32 |
| 0070 | 0065 | Encoder +2 blocks | 0.3405 | 0.1996 | 38.996 | 0.0002673 | 1.271 | 34.16 / 77.39 | 17448 | 93.49 |
| 0071 | 0065 | Decoder +2 blocks | 0.3393 | 0.2026 | 38.971 | 0.0002687 | 1.274 | 33.19 / 79.66 | 15856 | 93.49 |

Each change is confined to the stride-8 stage, with the 0065 recipe and zero adversarial weight. 0068 removes the second encoder block of the last down stage. 0069 removes the first decoder block of the first up stage. 0070 and 0071 append copies of the last respective block with a zero-initialized second convolution and bias. The 79.32M and 93.49M pairs differ only in which side changes. Their patch_fid range of 0.0075 is within the available seed spread estimate. The two new decoder blocks in 0071 give the lowest single score but 0068 is only 0.0005 behind. Keep the 84.05M control for the paired seed and critic removal experiments. Test capacity at different resolutions separately.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0068 | 43.05 | 40.72 | 44.31 | 1.29 | 1.00 | 1.00 | 1.03 | 1.83 | 24.40 | 0.492 | 0.416 | 0.336 | 0.665 |
| 0069 | 43.03 | 40.66 | 44.32 | 1.30 | 1.00 | 1.00 | 1.03 | 1.84 | 24.44 | 0.486 | 0.411 | 0.332 | 0.669 |
| 0070 | 43.06 | 40.73 | 44.32 | 1.28 | 1.00 | 1.00 | 1.03 | 1.85 | 24.37 | 0.494 | 0.419 | 0.338 | 0.663 |
| 0071 | 43.05 | 40.73 | 44.31 | 1.28 | 1.00 | 1.00 | 1.03 | 1.84 | 24.43 | 0.496 | 0.421 | 0.339 | 0.662 |

All depth variants pass the false-seam test and give essentially identical linear probes. CPU crop verification gives a maximum difference below 1.5e-6 for the 0068, 0070 and 0071 roundtrips. The last model increases aligned decoder padding from 192 to 256 px and combined padding from 320 to 384 px.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0068 | 2.24 | 1.82 | 4.71 | 0.91 | 32.59 | 31.54 |
| 0069 | 2.28 | 1.83 | 4.72 | 0.95 | 32.35 | 31.62 |
| 0070 | 2.24 | 1.82 | 4.72 | 0.89 | 32.73 | 31.56 |
| 0071 | 2.26 | 1.81 | 4.72 | 0.88 | 32.74 | 31.58 |

All four have 32.4–32.7% of error energy near edges. 0069 has the highest gray-field error at 0.95.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0065 | 304.6 | 152.10 | 100.90 | 41.91 | 0.08 | 66.98 | 0.323 | 0.376 |
| 0068 | 300.3 | 153.00 | 101.98 | 41.66 | 0.07 | 66.47 | 0.319 | 0.378 |
| 0069 | 303.3 | 152.22 | 100.31 | 42.17 | 0.09 | 66.80 | 0.316 | 0.381 |
| 0070 | 281.6 | 151.70 | 100.19 | 43.03 | 0.07 | 66.80 | 0.321 | 0.378 |
| 0071 | 309.3 | 151.88 | 100.78 | 42.62 | 0.07 | 67.18 | 0.324 | 0.375 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

The 151.70–153.00 generation range offers little evidence for choosing either side. Adding two blocks gives paired KID differences of −0.71 ± 0.51 for the encoder and −0.12 ± 0.34 for the decoder vs 0065 in the table units, conditional on training. The [capacity comparison](../../reports/vaes/ar09_vae.md#update-2026-12-12--changing-loss-and-depth) gives parameter counts and latency.

### KVAE-3.0 recipe and preflight

The [paper, §3.1](https://arxiv.org/pdf/2611.36545#page=3) motivates a different
alignment test. The prior 0057 compares clean pairwise similarities. Instead
train a time-conditioned probe to recover clean DINOv2-B patch directions
from a noisy, channel-normalized posterior sample. The authors report
[FD-CLIP 12.72 vs 13.05 at 200k steps](https://arxiv.org/pdf/2611.36545#page=5)
for a 2B text-to-image system. At 100k their scores were 13.66 vs 13.63.
Our 21.925M conditional DiT measures a different regime. Use the actual KVAE
weights as a reference and keep the original [Axis result](../../reports/vaes/kvae_2d_3_0_roundtrip.md).

The auxiliary transformer uses 2×2 patches, 16 heads, width 1152, depth 8
and a 2048-wide MLP projecting to 768-dimensional DINOv2-B features.
The design uses [SiT](https://github.com/willisma/SiT) adaptive LayerNorm
and the [REPA projection layout](https://github.com/sihyun-yu/REPA/blob/main/models/sit.py).
This adds 201,145,472 trainable parameters only during optimization. A CPU
preflight with four 4KLSDB crops verifies nonzero gradients to the encoder
projection and probe. Changing Gaussian noise at t=0 and replacing the signal
at t=1 both leave predictions exactly unchanged. Before optimization,
reconstruction gradients at the sampled code and quantization projection
are 7.72 and 46.51 times the corresponding unweighted cosine gradients in
this batch. That ratio can change as the probe learns.

Separately, converting both directions of the released KVAE to fixed affine
layers and 8×8 local attention on the same initial CPU screen gives 32.37 dB
vs 35.84 dB for the original pair. Using 16×16 windows gives 32.40 dB.
Sixteen training crops at 256², fp32 and posterior means without HFF.
Cosines with the reference codes are 0.961 and 0.969 after dividing by each
channel's reference deviation. Keep the public model as an external reference
only. A local initialization requires new training.

## Round 19 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0072 | 0064 | Second seed | 0.3633 | 0.2249 | 38.602 | 0.0002912 | 1.286 | 32.69 / 81.86 | 16632 | 84.05 |
| 0073 | 0065 | Second seed | 0.3419 | 0.2027 | 38.973 | 0.0002685 | 1.273 | 32.95 / 86.18 | 16280 | 84.05 |
| 0074 | 0065 | Remove unused critic | 0.3376 | 0.1994 | 38.999 | 0.0002673 | 1.271 | 32.38 / 71.10 | 17920 | 84.05 |
| 0075 | 0063 | Remove GAN, retain alignment | 0.3981 | 0.2988 | 38.541 | 0.0002877 | 1.328 | 33.19 / 78.86 | 13800 | 84.05 |

For the same full local pair the paired GAN ablation gives means of 0.3596 vs 0.3413 patch_fid and 38.62 vs 38.98 dB. 0074 removes the unused critic entirely and completes 9.3% more updates than 0065. Different cards have different throughput, so keep the speed comparison approximate. 0075 starts from the same pretrained pair as 0063 with direct FLUX.2 weight 0.02 and no adversarial training. This improves patch_fid by 0.0235 and adds 0.30 dB relative to 0063. Next, run the released KVAE under the same benchmark and test the noise-conditioned alignment probe. The GPU training and metric files were complete before a CPU paired-report assertion on 0073. Sample 1447 had a class score gap of 3.55e-6 and float32 CPU multiplication chose the runner-up. Recomputing in float64 restores the recorded GPU count of 1,679/3,925. Future paired comparisons read saved GPU predictions when available. The score definitions and benchmark values are unchanged.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0072 | 42.64 | 40.63 | 44.02 | 1.28 | 1.01 | 1.01 | 1.03 | 1.74 | 24.81 | 0.493 | 0.417 | 0.338 | 0.659 |
| 0073 | 43.06 | 40.74 | 44.32 | 1.28 | 1.00 | 1.00 | 1.03 | 1.84 | 24.38 | 0.496 | 0.421 | 0.339 | 0.662 |
| 0074 | 43.06 | 40.73 | 44.32 | 1.28 | 1.00 | 1.00 | 1.03 | 1.85 | 24.36 | 0.494 | 0.419 | 0.337 | 0.664 |
| 0075 | 41.47 | 40.60 | 43.59 | 1.26 | 1.00 | 1.00 | 1.03 | 1.41 | 21.61 | 0.640 | 0.560 | 0.454 | 0.451 |

The direct teacher restores linear 2× R² from 0.419 in 0074 to 0.560 in 0075 and improves one-pixel shift error from 0.664 to 0.451. Neither exhibits the periodic noise amplification of hard DCT.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0072 | 2.31 | 1.83 | 4.73 | 0.89 | 32.50 | 30.15 |
| 0073 | 2.26 | 1.81 | 4.71 | 0.89 | 32.73 | 31.57 |
| 0074 | 2.24 | 1.82 | 4.71 | 0.89 | 32.67 | 31.51 |
| 0075 | 1.85 | 1.80 | 4.85 | 0.74 | 33.54 | 29.96 |

Counter to the increase in linear R², 0075 predicts a slightly narrower relative posterior than 0074. Its gray-field noise RMS falls to 0.74 and edge energy rises by 0.88 percentage points.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0065 | 304.6 | 152.10 | 100.90 | 41.91 | 0.08 | 66.98 | 0.323 | 0.376 |
| 0072 | 298.3 | 150.57 | 99.08 | 44.08 | 0.05 | 68.03 | 0.332 | 0.377 |
| 0073 | 306.5 | 151.63 | 100.30 | 42.78 | 0.06 | 67.29 | 0.323 | 0.375 |
| 0074 | 284.2 | 151.95 | 100.26 | 42.19 | 0.07 | 66.75 | 0.321 | 0.377 |
| 0075 | 312.8 | 121.40 | 74.38 | 57.20 | 0.05 | 79.69 | 0.547 | 0.369 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

0075 improves generation FID by 30.55 vs 0074 and 0.40 vs 0063. Relative to 0075, 0063 has KID +0.90 ± 0.30 and class accuracy +0.46 ± 0.39 points. FLUX.2 has KID −5.19 ± 0.77 and accuracy +4.38 ± 0.64 points. All are paired sampling SEs with training fixed. The teacher preserves 94.3% of FLUX.2 energy under a fitted pointwise linear map vs 66.0% for 0074. On the full Axis set 0074 and 0075 both exceed FLUX.2 PSNR on all images, with ΔE00 improvements on 998 and 988 images respectively.

### Released KVAE and local initialization controls

[KVAE-2D-3.0](https://huggingface.co/kandinskylab/KVAE-2D-3.0) is an external
control with spatial GroupNorm and global bottleneck attention. Run the fixed
Axis v1 1k 1024² roundtrip with raw weights, bf16 posterior means and 8-bit
RGB output. Timing is eager batch one on this 5090. The official FLUX.2
reference uses the full pair. No guidance or HFF.

| Reference | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | enc / dec MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 0.7150 | 0.7152 | 36.57 | 0.0004109 | 1.577 | 65.91 / 123.97 | 1542 / 2438 |
| KVAE | 1.7010 | 0.9308 | 37.33 | 0.0003301 | 1.407 | 74.81 / 204.21 | 2535 / 3207 |

On the same five-minute DiT protocol as above, KVAE reaches 108.88 generation FID,
67.80 KID ×1k and 65.02% class accuracy in 299.0 s. The FLUX.2 controls are
116.52, 69.19 and 61.58%. Paired KID changes by −1.39 ± 1.43 in these units,
class accuracy by +3.44 ± 0.96 points, one sampling SE with training fixed.
[Generation report](../../reports/vaes/ar09_generation.md#update-2026-12-12--released-kvae-and-local-flux2-controls)
also includes the small-decoder FLUX.2 local initializations before fine-tuning.
The 8, 16 and 32 windows give FID 129.68, 128.13 and 132.53 respectively.

The standardized KVAE code gives 85.22% validation ridge accuracy vs 81.30%,
linear 2× R² 0.649 vs 0.606, whitened R² 0.528 vs 0.490, one-pixel shift
0.379 vs 0.419 and DINO similarity correlation 0.589 vs 0.578. Even a strong
DiT result only addresses one type of downstream generation. On the fixed
24-image 1024² noise benchmark at 10% per channel, KVAE has 40.07 dB vs
39.91 dB, p99 ΔE00 1.30 vs 1.17 and a boundary ratio of 1.003 vs 0.995.
The 24 CPU crops at 256² give edge energy 35.91 vs 33.82% and posterior
σ 21.38 vs 23.15%. See `dev/ar09_vae/images/kvaecompare-channel-detail.png`
and `dev/ar09_vae/images/kvaecompare-errors-8x.png`.

For the proposed local KVAE, precompute first and second moments for 52
normalizations. The two 1×1 projections in each spatial modulation can run on
the latent grid before nearest-neighbor enlargement. The shuffle shortcut
is equivalent to nearest upsampling. With the original normalization and
attention retained on four CPU crops, the refactor preserves the encoder
and has maximum decoder error 4.1e-6. With all normalization folded, use
window width 8. The calculated aligned margins are 192, 192 and 320 RGB
pixels for encoder, decoder and roundtrip. On the center 256² of Axis 0350,
CPU float32 crop comparisons give maximum absolute differences 4.29e-6 in
codes, 6.56e-7 and 1.19e-6 in [0,1] RGB. This checks tiling before training.

A [retrospective comparison of 35 models](../../reports/vaes/ar09_generation.md#update-2026-12-12--comparing-screens-with-dit-fid)
through 0075 finds ρ +0.959 for one-pixel drift and −0.867 for error energy at
edges against matched generation FID. Check the same directions on 0076–0083,
both pooled and per initialization. Report the rank correlations and the
ordering of pairs separated by at least five FID. These results remain
secondary to the DiT evaluation.

## Round 20 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0076 | 0074 | Noisy DINO probe ×1.5 | 0.4717 | 0.3823 | 38.100 | 0.0003136 | 1.383 | 32.70 / 72.62 | 14456 | 84.05 |
| 0077 | 0076 | Probe ×0.15 | 0.3895 | 0.2682 | 38.672 | 0.0002816 | 1.311 | 32.97 / 87.06 | 14144 | 84.05 |
| 0078 | 0076 | No extra noise | 0.4784 | 0.3834 | 38.017 | 0.0003201 | 1.394 | 32.40 / 77.57 | 15360 | 84.05 |
| 0079 | 0075 | FLUX.2 + noisy probe ×1.5 | 0.4513 | 0.3722 | 38.168 | 0.0003094 | 1.375 | 33.19 / 82.44 | 12048 | 84.05 |

The [KVAE probe experiment](#kvae-30-recipe-and-preflight) starts with the pretrained local full FLUX.2 pair. The sample passed to the decoder also feeds the training-only transformer after batch standardization. The noisy versions use per-image uniform t in [0,1] and interpolate toward Gaussian noise. 0078 keeps posterior sampling but fixes t at zero. We retain the screened 4KLSDB crops, batch four, KL, L1, VGG and Gram objective, and train without a discriminator. The 201.15M auxiliary parameters and frozen DINOv2-B leave the 84.05M inference model unchanged. Peak training allocation is 10.19–10.24 GB. All runs used exactly the same VAE budget. 0078 completed 904 more optimization steps than 0076, a possible contributor to the observed generation difference. 0077 gives better reconstruction than 0076 by 0.0822 patch_fid and 0.57 dB. Adding the probe to 0075 in 0079 costs 0.0531 patch_fid and 1.55 generation FID.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0076 | 38.69 | 38.87 | 42.92 | 1.26 | 0.99 | 0.99 | 1.02 | 1.52 | 15.86 | 0.749 | 0.666 | 0.537 | 0.291 |
| 0077 | 40.71 | 40.15 | 43.90 | 1.26 | 1.00 | 1.00 | 1.03 | 1.35 | 19.05 | 0.696 | 0.608 | 0.481 | 0.426 |
| 0078 | 39.37 | 39.33 | 43.05 | 1.25 | 1.00 | 1.00 | 1.02 | 1.46 | 17.33 | 0.720 | 0.641 | 0.537 | 0.312 |
| 0079 | 40.65 | 39.87 | 43.39 | 1.25 | 1.00 | 1.00 | 1.02 | 1.39 | 18.98 | 0.703 | 0.621 | 0.503 | 0.359 |

0076 exceeds the external references on the linear 2× and one-pixel screens. Its generation FID is worse than both. The new probe can improve those properties disproportionately. All four models show G2 and G10 close to one.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0076 | 1.39 | 2.18 | 5.86 | 0.72 | 33.39 | 26.81 |
| 0077 | 1.65 | 1.90 | 5.09 | 0.77 | 33.37 | 29.22 |
| 0078 | 1.56 | 2.07 | 5.49 | 0.73 | 33.08 | 27.61 |
| 0079 | 1.97 | 1.94 | 5.27 | 0.70 | 33.81 | 29.07 |

0076 gives the largest edge and flat RMS of the four. The edge fraction remains 33–34% across the group. The [small-noise grids](../../reports/vaes/ar09_noise.md#update-2026-12-12--kvae-and-the-dino-probe) give matched images at 0, 2, 5 and 10%.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| kvae | 299.0 | 108.88 | 67.80 | 65.02 | 0.17 | 85.22 | 0.587 | 0.399 |
| 0074 | 284.2 | 151.95 | 100.26 | 42.19 | 0.07 | 66.75 | 0.321 | 0.377 |
| 0075 | 312.8 | 121.40 | 74.38 | 57.20 | 0.05 | 79.69 | 0.547 | 0.369 |
| 0076 | 303.0 | 127.37 | 81.05 | 53.10 | 0.15 | 80.54 | 0.714 | 0.292 |
| 0077 | 304.3 | 126.51 | 79.46 | 53.35 | 0.12 | 79.29 | 0.626 | 0.305 |
| 0078 | 290.4 | 125.01 | 78.30 | 56.23 | 0.16 | 81.58 | 0.671 | 0.312 |
| 0079 | 307.6 | 122.95 | 76.59 | 56.54 | 0.02 | 80.76 | 0.635 | 0.333 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

At equal probe weight, t=0 changes KID ×1k by −2.75 ± 0.73 and class accuracy by +3.13 ± 0.62 pp vs the noisy probe in 0076. The extra 904 updates in 0078 limit attribution to noise alone. 0079 vs raw teacher only in 0075 has KID +2.21 ± 0.73 and accuracy −0.66 ± 0.61 pp. These are paired sampling standard errors conditional on training. The high ridge score of 0078 also shows that class information and generation quality can diverge. See the [complete comparison](../../reports/vaes/ar09_generation.md#update-2026-12-12--a-noise-conditioned-dinov2-b-probe).

## Round 21 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0080 | KVAE | Local paired conversion | 0.3781 | 0.2153 | 38.743 | 0.0002835 | 1.293 | 67.32 / 209.24 | 8040 | 85.57 |
| 0081 | 0080 | LR 1e-6 | 0.4487 | 0.3011 | 38.397 | 0.0003011 | 1.325 | 71.23 / 211.41 | 7872 | 85.57 |
| 0082 | 0080 | Raw KVAE target ×0.05 | 0.4453 | 0.2714 | 38.445 | 0.0002983 | 1.327 | 67.55 / 186.05 | 7896 | 85.57 |
| 0083 | 0080 | Noisy DINO probe ×0.15 | 0.4364 | 0.2608 | 38.504 | 0.0002948 | 1.321 | 69.69 / 199.96 | 7120 | 85.57 |

Use [the converted KVAE pair](#released-kvae-and-local-initialization-controls) with 8×8 windows, local modulation, the 0074 objective, 256² cropped RGB and the screened sampler. 0080, 0082 and 0083 use LR 5e-6. 0082 additionally matches the original frozen KVAE encoder posterior means by squared error. The teacher retains training-crop attention and spatial GroupNorm, and is omitted from the checkpoint. 0083 uses the same auxiliary DINOv2-B probe as 0077. All four models beat the external references in reconstruction patch_fid, PSNR, MSE and ΔE00. Their 7,120–8,040 updates in the time budget compare with 12,048–17,920 for the FLUX.2 conversions in rounds 19 and 20. Although parameter counts are similar, decoding 0082 takes 186.05 ms vs 78.86 ms for 0075. For a second 30-minute generation comparison choose 0075 and 0082, the leading five-minute candidates from each local initialization. Use FLUX.2 and KVAE as references, seed 911 for DiT training, and the same sampling controls.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0080 | 42.07 | 39.84 | 44.32 | 1.44 | 1.01 | 1.01 | 1.03 | 1.86 | 22.82 | 0.581 | 0.503 | 0.394 | 0.590 |
| 0081 | 41.36 | 39.95 | 44.03 | 1.41 | 1.01 | 1.01 | 1.03 | 1.56 | 22.04 | 0.637 | 0.558 | 0.441 | 0.509 |
| 0082 | 40.57 | 39.75 | 43.75 | 1.40 | 1.00 | 1.00 | 1.03 | 1.38 | 20.41 | 0.684 | 0.608 | 0.491 | 0.418 |
| 0083 | 39.90 | 39.35 | 43.86 | 1.42 | 1.00 | 1.00 | 1.03 | 1.32 | 19.22 | 0.716 | 0.631 | 0.500 | 0.395 |

0082 matches FLUX.2 to 0.003 linear R², 0.001 whitened R² and 0.002 shift RMS. It has higher error under smooth noise, 33.20 vs 34.64 dB. CPU tile verification gives maximum roundtrip differences below 1.7e-6 for 0080, 0082 and 0075.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0080 | 2.11 | 1.99 | 5.14 | 1.22 | 33.69 | 34.32 |
| 0081 | 2.52 | 1.94 | 5.16 | 1.23 | 34.61 | 34.46 |
| 0082 | 1.62 | 1.99 | 5.26 | 1.17 | 34.32 | 32.57 |
| 0083 | 1.52 | 2.08 | 5.49 | 1.20 | 34.09 | 31.83 |

The local KVAE models have similar edge fractions to both released references. Flat and gray errors are higher than in 0075. See the [local KVAE noise results](../../reports/vaes/ar09_noise.md#update-2026-12-12--fine-tuning-a-local-kvae) and dev/ar09_vae/images/round21-errors-8x.png.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| kvae | 299.0 | 108.88 | 67.80 | 65.02 | 0.17 | 85.22 | 0.587 | 0.399 |
| 0075 | 312.8 | 121.40 | 74.38 | 57.20 | 0.05 | 79.69 | 0.547 | 0.369 |
| 0080 | 299.1 | 138.01 | 90.97 | 49.32 | 0.10 | 72.38 | 0.412 | 0.343 |
| 0081 | 302.6 | 120.69 | 75.10 | 57.15 | 0.13 | 79.44 | 0.541 | 0.369 |
| 0082 | 285.1 | 115.78 | 71.96 | 59.39 | 0.12 | 82.60 | 0.589 | 0.373 |
| 0083 | 313.1 | 120.16 | 75.22 | 57.68 | 0.12 | 82.27 | 0.646 | 0.335 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

0082 leads local 5-minute generation FID by 5.61 vs 0075. Relative to FLUX.2 its generation FID is lower by 0.74, KID ×1k higher by 2.77 ± 1.42 and class accuracy lower by 2.19 ± 0.97 pp. These are one paired sampling SE with the DiT fixed. A fitted 1×1 transform recovers 95.0% of the released KVAE latent energy on validation crops vs 72.3% for 0080 and 89.7% for 0083. The [full table](../../reports/vaes/ar09_generation.md#update-2026-12-12--kl-regularized-local-kvae-representations) includes both directions of transfer.

### Comparison with the earlier screens

[The check on 0076–0083](../../reports/vaes/ar09_generation.md#update-2026-12-12--eight-later-models-check-the-screens)
gives ρ +0.024 for one-pixel drift and −0.690 for edge energy vs five-minute
generation FID. The coefficients are −0.400 and −0.200 for the four local
FLUX.2 variants and +0.800 and −0.400 for the four local KVAE variants.
Among the 15 pairs separated by at least five FID, lower drift picks 9,
higher edge energy picks 12 and higher latent class accuracy picks 14.
All three qualified KVAE pairs are ordered correctly by all three screens.
No FLUX.2 probe pair qualifies. Keep direct DiT evaluation as the deciding
evidence for generation.

### Independent 30-minute DiT comparison

[Second comparison](../../reports/vaes/ar09_generation.md#update-2026-12-12--a-second-four-way-30-minute-comparison)
using Imagenette 128², DiT seed 911, 87,104 updates over 1,800.72 training
seconds, EMA 0.999, 3,925 generations and 24 uniform Euler steps without
guidance or HFF. This is a separate generation test after the VAE training.

| Frozen VAE | FID at 5 min | 10 | 15 | 20 | 25 | 30 | KID ×1k at 30 | Class % at 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 113.76 | 92.92 | 80.39 | 75.38 | 71.45 | 69.39 | 32.33 | 80.38 |
| KVAE-2D-3.0 | 108.15 | 87.82 | 77.70 | 73.91 | 69.85 | 67.39 | 33.20 | 80.64 |
| 0075 | 120.59 | 99.21 | 87.81 | 82.89 | 78.59 | 75.82 | 38.00 | 77.30 |
| 0082 | 116.14 | 95.80 | 86.72 | 81.40 | 75.12 | 73.35 | 37.05 | 77.86 |

The KVAE generation FID lead holds across all six times and a second sampling
seed. Its KID and class accuracy differences vs FLUX.2 fall within one paired
sampling SE at 30 minutes. 0082 gives lower FID than 0075 throughout and
higher FID than the global references. Its initial 0.74 lead over FLUX.2
in the fixed-work screen did not carry over to the independent test.

## Round 22 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0084 | 0074 | 128² crops | 0.3382 | 0.1752 | 39.094 | 0.0002613 | 1.267 | 32.83 / 75.63 | 59872 | 84.05 |
| 0085 | 0074 | 192² crops | 0.3413 | 0.1864 | 39.066 | 0.0002641 | 1.263 | 33.11 / 77.91 | 28704 | 84.05 |
| 0086 | 0074 | 384² crops | 0.3473 | 0.2327 | 38.839 | 0.0002745 | 1.289 | 32.32 / 75.99 | 7832 | 84.05 |
| 0087 | 0074 | 512² crops | 0.3607 | 0.2724 | 38.688 | 0.0002812 | 1.306 | 33.50 / 82.95 | 3960 | 84.05 |

Use the full local FLUX.2 pair with 0074 settings. Only the side of each training crop changes. These are native crops of the same cached 1024² images, without resampling. Batch stays at four, so both sample count and number of VAE updates vary. 0084 gains 0.095 dB and improves whole-image FID by 0.0242 over 0074. It has almost the same patch_fid. 0087 completes 3,960 steps compared with 59,872 in 0084. More optimizer updates on smaller crops may contribute to the greater drift in latent structure. The crop-size comparison alone cannot isolate context from update count. Keep 256² as the main reference.

### CLIP evaluation of the seed 911 generation comparison

[The 30-minute outputs](../../reports/vaes/ar09_generation.md#clip-evaluation-of-the-same-generation-draws)
give CLIP ViT-L/14 distance 120.10 for FLUX.2 full, 128.05 for KVAE,
150.69 for 0075 and 148.40 for 0082. Same 3,925 generations per VAE as
above, 24 uniform Euler steps, EMA 0.999 and no guidance or HFF. The CLIP
ranking of the two released VAEs reverses their Inception FID ordering.
Leaving out 5% of the matched draws at a time preserves the sign in each
space across all 20 omissions. For KVAE minus FLUX.2 the differences and
delete-group jackknife SEs are −2.00 ± 0.99 in Inception and +7.94 ± 1.10
in CLIP. Exact text prompts, preprocessing and secondary unit-norm distances
are recorded in the [generation report](../../reports/vaes/ar09_generation.md).

### Local KVAE inference preflight

Two changes address the latency cost. The first broadcasts latent-grid
modulation over the fine grid within each cell before the elementwise
multiply and add, eliminating two materialized nearest-neighbor maps.
The second changes padded student convolutions from replicate or reflect
to zero padding. The frozen teacher is unchanged. For broadcast alone,
the CPU float32 output of the full 0082 decoder is identical on a 248×264
crop, and the final modulation operator's output, input gradients and
parameter gradients agree at factors 1, 2, 4 and 8.

Use the 0082 weights for every row of this short timing experiment. One
1024² Axis 0350 image, raw bf16 posterior mean, eager batch one, no HFF,
20 calls after five warmups. Each variant used its own RTX 5090. The
canonical leaderboard uses full-set timings instead of these single-image medians.
For this check PSNR uses the bf16 input with no PNG step.

| Modification to 0082 | Encode ms | Decode ms | PSNR |
|---|---:|---:|---:|
| None | 71.02 | 190.54 | 42.13 |
| Broadcast | 72.52 | 177.35 | 42.13 |
| Zero padding | 31.43 | 104.72 | 39.18 |
| Both | 32.47 | 92.56 | 39.18 |

The zero-padding change visibly alters the reconstruction metric. Retrain
with it and keep the original version as the control. Use
[modulation.py](../../scripts/analysis/ar09_vae/modulation.py) on CPU for
parity and with `--gpu original`, `--gpu broadcast`, `--gpu zero` or
`--gpu both` to repeat the timing comparison.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0084 | 42.94 | 40.48 | 44.26 | 1.30 | 1.00 | 1.01 | 1.03 | 1.89 | 24.17 | 0.478 | 0.407 | 0.326 | 0.673 |
| 0085 | 43.04 | 40.65 | 44.32 | 1.29 | 1.00 | 1.00 | 1.03 | 1.86 | 24.26 | 0.488 | 0.414 | 0.332 | 0.668 |
| 0086 | 43.01 | 40.82 | 44.27 | 1.27 | 1.00 | 1.00 | 1.03 | 1.79 | 24.49 | 0.510 | 0.432 | 0.350 | 0.650 |
| 0087 | 42.89 | 40.87 | 44.20 | 1.27 | 1.00 | 1.00 | 1.03 | 1.72 | 24.53 | 0.528 | 0.448 | 0.363 | 0.631 |

The linear 2× and shift screens improve monotonically with training crop size. The seam ratios remain close to one.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0084 | 2.20 | 1.88 | 4.72 | 0.99 | 31.63 | 30.49 |
| 0085 | 2.19 | 1.84 | 4.70 | 0.93 | 32.26 | 31.12 |
| 0086 | 2.40 | 1.78 | 4.71 | 0.84 | 33.26 | 32.10 |
| 0087 | 2.60 | 1.76 | 4.73 | 0.82 | 33.66 | 32.47 |

The edge energy share rises from 31.63% to 33.66% as training crops grow. Flat and gray RMS decrease with larger crops. Edge RMS is nearly constant.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0074 | 284.2 | 151.95 | 100.26 | 42.19 | 0.07 | 66.75 | 0.321 | 0.377 |
| 0084 | 305.4 | 157.32 | 106.32 | 39.44 | 0.10 | 64.10 | 0.312 | 0.400 |
| 0085 | 302.5 | 154.01 | 102.29 | 41.48 | 0.12 | 65.66 | 0.315 | 0.386 |
| 0086 | 279.2 | 148.10 | 97.22 | 44.54 | 0.13 | 69.27 | 0.342 | 0.361 |
| 0087 | 313.8 | 143.92 | 93.32 | 46.55 | 0.12 | 70.68 | 0.374 | 0.349 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

Using 512² over 128² improves generation FID by 13.40 and class accuracy by 7.11 percentage points. Against the 256² control, the paired differences in KID ×1k are +6.06 ± 0.69 at 128² and −6.94 ± 0.80 at 512². Accuracy changes by −2.75 ± 0.58 and +4.36 ± 0.64 pp. These are one paired sampling SE with the generators fixed. Larger training crops track stronger linear scores, edge response and generation within this series. Fewer optimizer steps offer another explanation. 0084 exceeds FLUX.2 PSNR on 999 of 1,000 images. The other three do so on all 1,000.

## Round 23 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0088 | 0082 | Broadcast and zero padding | 0.4395 | 0.2813 | 38.380 | 0.0003012 | 1.334 | 31.93 / 86.73 | 11728 | 85.57 |
| 0089 | 0088 | KVAE teacher ×0.02 | 0.4160 | 0.2555 | 38.502 | 0.0002948 | 1.320 | 32.18 / 89.04 | 11624 | 85.57 |
| 0090 | 0088 | KVAE teacher ×0.10 | 0.4548 | 0.3127 | 38.287 | 0.0003064 | 1.348 | 31.55 / 81.26 | 12720 | 85.57 |
| 0091 | 0088 | KVAE teacher ×0.20 | 0.4770 | 0.3582 | 38.154 | 0.0003136 | 1.364 | 32.47 / 92.20 | 11312 | 85.57 |

Use zero padding in both student directions, plus broadcast modulation as in the [preflight](#local-kvae-inference-preflight). Keep the original frozen KVAE encoder as the target including its original padding. All four train at LR 5e-6 for 30 minutes on the screened sampler, batch four and 256². 0088 keeps 0082's raw teacher weight of 0.05. It completes 48.5% more updates than 0082. Zero padding, speed and training exposure all change together. Reducing the weight to 0.02 in 0089 gains 0.0235 patch_fid at a cost of 0.91 generation FID. Increasing it to 0.2 in 0091 costs 0.0375 patch_fid vs 0088 for a gain of 1.00 generation FID. The faster variants are useful for timing-sensitive comparisons. Retain the original 0082 as the generation reference.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0088 | 40.58 | 39.73 | 43.77 | 1.42 | 1.00 | 1.00 | 1.03 | 1.37 | 20.49 | 0.683 | 0.607 | 0.491 | 0.421 |
| 0089 | 40.74 | 39.72 | 43.95 | 1.42 | 1.01 | 1.01 | 1.03 | 1.43 | 20.76 | 0.680 | 0.603 | 0.486 | 0.444 |
| 0090 | 40.48 | 39.75 | 43.62 | 1.41 | 1.00 | 1.00 | 1.03 | 1.34 | 20.33 | 0.684 | 0.609 | 0.493 | 0.407 |
| 0091 | 40.44 | 39.79 | 43.53 | 1.40 | 1.00 | 1.00 | 1.03 | 1.32 | 20.25 | 0.684 | 0.610 | 0.494 | 0.398 |

The 10% per-channel seam ratios are near one. At fixed teacher weight the 2× linear score is essentially unchanged from 0082 at 0.608. The 1×1 transform to released KVAE codes recovers 0.919 variance in 0088 vs 0.950 in 0082. In 0089, 0090 and 0091 the fractions are 0.892, 0.932 and 0.938. For 0088, 0089 and 0091 the 320 px aligned margin again sufficed for a full roundtrip with less than 0.000002 maximum error on the central 256² of Axis 0350.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0088 | 1.51 | 2.02 | 5.24 | 0.97 | 33.72 | 32.25 |
| 0089 | 1.53 | 2.02 | 5.23 | 0.99 | 33.55 | 32.45 |
| 0090 | 1.52 | 2.01 | 5.24 | 0.98 | 33.77 | 32.07 |
| 0091 | 1.54 | 2.00 | 5.23 | 0.98 | 33.88 | 32.06 |

Across weights, flat RMS stays between 2.00 and 2.03, edge RMS between 5.23 and 5.25. The 24-tile CPU check in `dev/ar09_vae/images/round23-errors-8x.png` shows edge response without an obvious 8 px grid. See `dev/ar09_vae/images/round23-detail.png` for the same crops at 0, 2, 5 and 10% noise.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| kvae | 299.0 | 108.88 | 67.80 | 65.02 | 0.17 | 85.22 | 0.587 | 0.399 |
| 0082 | 285.1 | 115.78 | 71.96 | 59.39 | 0.12 | 82.60 | 0.589 | 0.373 |
| 0088 | 300.4 | 118.19 | 74.53 | 58.78 | 0.23 | 82.78 | 0.598 | 0.391 |
| 0089 | 305.8 | 119.10 | 73.96 | 58.50 | 0.22 | 82.65 | 0.594 | 0.390 |
| 0090 | 284.1 | 118.04 | 74.24 | 59.34 | 0.24 | 82.78 | 0.598 | 0.394 |
| 0091 | 311.8 | 117.19 | 74.10 | 60.13 | 0.21 | 82.93 | 0.598 | 0.396 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

The generation FID difference between 0088 and 0082 is +2.40. KID ×1k moves by +2.57 ± 0.60 and accuracy by −0.61 ± 0.57 pp, one paired sampling SE with the generators fixed. Increasing the teacher weight in the fast student helps FID with little change to KID or the linear scores. All four beat FLUX.2 on PSNR for all 1,000 Axis images. Try preserving the original boundary behavior with an explicit copy implementation.

### Local normalization preflight

Use [normalization.py](../../scripts/analysis/ar09_vae/normalization.py) on
CPU with `flux2` and `kvae`. For each pretrained pair, measure the effect
of moving each of the 52 affine layers infinitesimally toward its original
GroupNorm. This global operation is a training-data diagnostic only. Take the
negative derivative of log MSE against the original raw encoder mean, or
against the original RGB decoder given the same original means. Average
over 16 center crops from 4KLSDB at 256², separate from the calibration
set. The highest encoder sensitivity in both families is the last
normalization. In the decoder it is the second normalization of the middle
full-resolution residual block for FLUX.2, and the final spatial
normalization for KVAE. All four leading derivatives have the same sign
on all 16 crops.

Use 17 new 4KLSDB center crops at 256² to evaluate finite local changes.
Select the top N layers in each direction and mix their local first and
second moments with the fixed training statistics. The share shown is
the local fraction. Split the radius budget equally over those layers
at their pixel strides. Near the edge use only valid pixels. Forward
and backward agree with a per-site cropped reference at radii 0, 1, 4
and 12. All weights are original, with 8×8 local attention in both
directions, fp32 posterior means, no HFF and no fine-tuning. Latent MSE
compares with the original teacher, divided by its channel standard
deviations before squaring. Pair uses the local model in both directions.
Cross uses the original global encoder with the local decoder. Both
columns use PSNR in dB before PNG rounding.

| Source | N | Radius px | Share | Latent MSE ↓ | Pair | Cross |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0 | 0 | 0 | 0.1246 | 35.44 | 25.13 |
| FLUX.2 full | 1 | 64 | 0.75 | 0.1075 | 32.27 | 25.59 |
| FLUX.2 full | 2 | 64 | 0.25 | 0.1141 | 33.47 | 25.40 |
| FLUX.2 full | 2 | 64 | 0.75 | 0.1149 | 29.12 | 25.51 |
| FLUX.2 full | 2 | 128 | 0.75 | 0.1040 | 29.51 | 25.83 |
| FLUX.2 full | 4 | 64 | 0.75 | 0.1397 | 28.76 | 25.33 |
| FLUX.2 full | 2 | 0 | 0.75 | 0.1794 | 26.84 | 24.93 |
| KVAE-2D-3.0 | 0 | 0 | 0 | 0.1003 | 33.45 | 25.17 |
| KVAE-2D-3.0 | 1 | 64 | 0.75 | 0.0885 | 31.32 | 26.61 |
| KVAE-2D-3.0 | 2 | 64 | 0.25 | 0.0933 | 34.08 | 25.71 |
| KVAE-2D-3.0 | 2 | 64 | 0.75 | 0.1033 | 31.85 | 25.96 |
| KVAE-2D-3.0 | 2 | 128 | 0.75 | 0.0916 | 32.38 | 26.76 |
| KVAE-2D-3.0 | 4 | 64 | 0.75 | 0.1217 | 31.33 | 25.12 |
| KVAE-2D-3.0 | 2 | 0 | 0.75 | 0.1609 | 26.66 | 22.95 |

The lighter two-layer correction improves the KVAE pair by 0.63 dB
and reduces standardized latent MSE by 7%. It costs 1.97 dB on FLUX.2.
Reserve the KVAE condition for a timed test. Smaller teacher MSE alone
does not guarantee low patch_fid or downstream learnability.

### Scale of the texture losses

With raw 0074 and 0075, use 12 4KLSDB center crops at 256², stochastic
posterior seed 410, CPU fp32. Check the Gram contribution in isolation
after subtracting LPIPS. Reshaping features into 2×2 or 4×4 patches
changes the median gradient cosine on RGB vs the whole crop objective
to 0.811 / 0.570 in 0074 and 0.772 / 0.515 in 0075. The corresponding
cosines on the last decoder projection all exceed 0.97. Keeping only
the first VGG stage or using all five also changes the RGB gradient
substantially. Retain the current scalar for initial tests since median
ratios of baseline to new gradient norms on the projection stay within
0.95 to 1.14 across the four changes. The single-region three-stage
control reproduces both original values and gradients.

## Round 24 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0092 | 0074 | Gram ×0.15 | 0.3836 | 0.1906 | 39.142 | 0.0002586 | 1.248 | 32.81 / 72.26 | 16832 | 84.05 |
| 0093 | 0074 | Gram ×0.60 | 0.3082 | 0.2211 | 38.775 | 0.0002806 | 1.300 | 32.94 / 79.78 | 16544 | 84.05 |
| 0094 | 0074 | Perceptual ×0.125 | 0.3822 | 0.1885 | 39.257 | 0.0002518 | 1.244 | 32.32 / 73.19 | 17928 | 84.05 |
| 0095 | 0074 | Perceptual ×0.50 | 0.3209 | 0.2172 | 38.713 | 0.0002854 | 1.298 | 33.16 / 73.11 | 16256 | 84.05 |

Keep screened data, both full local FLUX.2 directions, batch four at 256², L1, KL, no critic and LR 5e-6 from 0074. VGG distance is LPIPS plus the sum of three Gram differences times the listed inner factor. The outer weight multiplies both terms. 0092 and 0094 have equal net Gram coefficient 0.0375. Their patch_fid scores tie. 0093 and 0095 share a net coefficient of 0.15. 0093 gives the lowest individual patch_fid at 38.775 dB. The difference of 0.0127 between the two is within the earlier seed spread of 0.0136. Whole-image FID, MSE and color error favor the smaller Gram coefficient. Compare a second seed and a wider range of coefficients before settling on a new weight.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0092 | 43.24 | 40.74 | 44.43 | 1.28 | 1.00 | 1.01 | 1.03 | 1.89 | 24.32 | 0.487 | 0.415 | 0.333 | 0.671 |
| 0093 | 42.83 | 40.73 | 44.19 | 1.28 | 1.00 | 1.00 | 1.03 | 1.77 | 24.55 | 0.507 | 0.429 | 0.347 | 0.649 |
| 0094 | 43.34 | 40.75 | 44.53 | 1.28 | 1.00 | 1.01 | 1.03 | 1.91 | 24.28 | 0.485 | 0.412 | 0.332 | 0.691 |
| 0095 | 42.81 | 40.71 | 44.12 | 1.27 | 1.00 | 1.00 | 1.03 | 1.78 | 24.55 | 0.505 | 0.428 | 0.345 | 0.637 |

At 10% per-channel noise, the four boundary ratios are 1.002 to 1.008. The stronger texture condition recovers a little more of the 2× latent variance and reduces the one-pixel shift drift.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0092 | 2.27 | 1.82 | 4.71 | 0.91 | 32.54 | 31.57 |
| 0093 | 2.26 | 1.80 | 4.71 | 0.86 | 32.90 | 31.48 |
| 0094 | 2.54 | 1.82 | 4.71 | 0.91 | 32.62 | 31.78 |
| 0095 | 1.92 | 1.81 | 4.70 | 0.86 | 32.64 | 31.12 |

The four flat RMS values span only 1.80 to 1.82. The higher texture weight slightly shifts noise energy toward edges while keeping edge RMS within 0.01 byte. These differences are small.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0074 | 284.2 | 151.95 | 100.26 | 42.19 | 0.07 | 66.75 | 0.321 | 0.377 |
| 0092 | 298.7 | 153.22 | 102.25 | 41.68 | 0.10 | 65.81 | 0.315 | 0.386 |
| 0093 | 303.3 | 148.80 | 97.24 | 43.59 | 0.06 | 68.92 | 0.337 | 0.363 |
| 0094 | 280.3 | 154.73 | 104.66 | 40.48 | 0.10 | 65.27 | 0.312 | 0.390 |
| 0095 | 306.5 | 149.31 | 97.40 | 43.77 | 0.09 | 68.54 | 0.335 | 0.365 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

Relative to 0074, the change in KID ×1k for 0093 is −3.02 ± 0.63 with +1.40 ± 0.55 pp class accuracy. For 0095 the changes are −2.85 ± 0.61 and +1.58 ± 0.54 pp. One paired sampling SE with the generators fixed. The two conditions with half the baseline Gram coefficient score worse on both generation and patch_fid. Relative to FLUX.2, 0093 improves PSNR by 2.209 dB and on every Axis image. The highest PSNR of the round comes from 0094, which loses on just the circuit board 0841. On the first 32 saved images, 0093 restores 93.7% of input power in the 0.375–0.5 band vs 87.7% in 0074, while correlation falls from 0.701 to 0.692. View the CPU details and errors in dev/ar09_vae/images/axis-{details,errors}-flux2-0074-0093-0094-0089.png.

### Preserving the original KVAE boundary behavior

Copy a one-pixel border into a channels-last tensor. Fold gradients
from the repeated rows and columns back into the appropriate positions,
including corners. Keep replicate or reflect padding at the same sites
as in 0082. In fp64, both padding rules agree with PyTorch in forward
and backward tests for five shapes in two layouts. With the new padding
and broadcast modulation together on an 80×96 input, the fp32 means
and output match 0082 exactly on CPU. Maximum discrepancy is 2.84e-10
for the input gradient and 5.96e-8 over 356 parameter tensors.

For GPU timing, give each row a separate RTX 5090 with the same 0082
weights. Inference uses the same preflight as round 23 on Axis 0350,
a bf16 mean and no HFF. Training time here covers the forward and
backward pass of the VAE alone, with mixed precision, a stochastic
posterior and pixel L1, on four 256² crops of Axis 0350–0353.
Replay 20 times in a CUDA graph with the same noise. No optimizer,
teacher, VGG, data load or training update. The norm is for the encoder
input convolution weight gradient.

| Padding | Modulation | Encode ms | Decode ms | PSNR | Training ms | L1 | Norm |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Interpolation | 71.33 | 186.49 | 42.13 | 193.15 | 0.0181374 | 0.04578 |
| Original | Broadcast | 78.47 | 177.77 | 42.13 | 177.38 | 0.0181398 | 0.04135 |
| Copy | Broadcast | 34.60 | 98.94 | 42.13 | 115.27 | 0.0181398 | 0.04135 |
| Zero | Broadcast | 31.69 | 101.31 | 39.18 | 121.01 | 0.0248468 | 0.16010 |

Copying the original boundaries and broadcasting cuts roundtrip time
by 48% in this check. Unlike zero padding it preserves the measured
PSNR before retraining. The training gradients need separate scrutiny.
The input projection gradient norm changes by about 9.7% when changing
the modulation implementation in mixed precision. Given broadcast,
changing the padding implementation further changes that norm by
0.01%. Time a full training run and retain a matched replication.

## Round 25 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0096 | 0075 | 16×16 windows | 0.3971 | 0.2947 | 38.570 | 0.0002853 | 1.323 | 32.74 / 75.28 | 14352 | 84.05 |
| 0097 | 0075 | 8×8 queries with 4-cell margin | 0.3944 | 0.2888 | 38.576 | 0.0002854 | 1.322 | 34.32 / 97.16 | 13944 | 84.05 |
| 0098 | 0075 | 384² crops | 0.3999 | 0.3184 | 38.463 | 0.0002914 | 1.335 | 32.44 / 95.63 | 6600 | 84.05 |
| 0099 | 0075 | Encoder LR ×0.1 | 0.4198 | 0.3482 | 38.376 | 0.0002967 | 1.350 | 33.40 / 83.65 | 13880 | 84.05 |

Keep the 0075 teacher loss of 0.02 and VGG with Gram, full local FLUX.2 initialization, nonzero KL, no critic, batch four and screened training samples. The 0097 margin expands the key/value area of each 8×8 query tile to 16×16 in both directions. 0096, 0097 and 0098 score within 0.004 of 0075 on patch_fid. Increasing crop size to 384² more than halves the number of updates and worsens generation by 1.35 FID. This differs from the improvement with larger crops seen for 0074 without direct teacher alignment. Retain the 256² crop, 8×8 windows without the margin and equal learning rates.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0096 | 41.55 | 40.64 | 43.62 | 1.25 | 1.00 | 1.00 | 1.03 | 1.44 | 21.78 | 0.642 | 0.562 | 0.456 | 0.449 |
| 0097 | 41.47 | 40.62 | 43.62 | 1.25 | 1.00 | 1.00 | 1.03 | 1.41 | 21.64 | 0.646 | 0.566 | 0.460 | 0.449 |
| 0098 | 41.41 | 40.58 | 43.66 | 1.26 | 1.00 | 1.00 | 1.03 | 1.41 | 21.42 | 0.652 | 0.571 | 0.460 | 0.446 |
| 0099 | 41.59 | 40.69 | 43.67 | 1.25 | 1.00 | 1.00 | 1.03 | 1.41 | 21.87 | 0.636 | 0.554 | 0.448 | 0.458 |

All four improved PSNR over full FLUX.2 on every Axis image. The smallest gain was on 0841 in each case. The combined aligned padding for 0096 and 0097 is 384 px compared with 320 px for 0093. The maximum absolute errors on the central 256² of 0350 were 1.25e-6, 1.10e-6 and 8.94e-7 respectively in fp32.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0096 | 1.85 | 1.79 | 4.85 | 0.70 | 33.67 | 29.98 |
| 0097 | 1.85 | 1.80 | 4.85 | 0.71 | 33.64 | 29.92 |
| 0098 | 2.16 | 1.81 | 4.88 | 0.74 | 33.70 | 30.22 |
| 0099 | 3.63 | 1.78 | 4.82 | 0.73 | 33.75 | 30.72 |

Neither larger windows nor the margin materially change the edge response compared with 0075. Slowing the encoder almost doubles its median posterior scale, with similar edge energy.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0075 | 312.8 | 121.40 | 74.38 | 57.20 | 0.05 | 79.69 | 0.547 | 0.369 |
| 0096 | 296.7 | 121.20 | 74.40 | 56.84 | 0.12 | 80.38 | 0.556 | 0.362 |
| 0097 | 299.4 | 121.97 | 75.33 | 56.94 | 0.12 | 80.43 | 0.550 | 0.366 |
| 0098 | 280.7 | 122.74 | 76.17 | 56.38 | 0.07 | 79.46 | 0.559 | 0.364 |
| 0099 | 311.0 | 121.37 | 74.16 | 56.54 | 0.08 | 79.46 | 0.546 | 0.361 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

On 0096 the 0.20 generation FID improvement over 0075 comes with a KID difference of +0.02 ± 0.57 in units of 1e-3, one paired sampling SE. The 384² run has a KID penalty of +1.79 ± 0.58. There is little support for spending extra spatial context here.

### CPU checks after round 25

The [noise report](../../reports/vaes/ar09_noise.md) adds two checks.
On held-out Imagenette examples, 0022 produces a boundary / interior
ratio of 2.19 at t = 0.10 with errors from the trained 30-minute DiT.
FLUX.2, 0031 and 0034 are between 1.01 and 1.04. Earlier white noise
measurements identified a failure that persists in predicted latents.
The second DiT comparison shows similar overall error to matched
white noise at t = 0.10. Edge error increases at t = 0.25.

On Axis 0841, 0089 recovers 0.887 of the signal around 8.095 px pitch
in a crop of the full reconstruction, while 0074 recovers 0.564.
All seven models suppress a pure grating at exactly 8 px in the interior.
Test learned upsampling phases. The three-stage replacement of nearest
upsampling plus convolution by a subpixel convolution matches the original
initialized decoder within 2.21e-6 in fp32. Check for phase artifacts
and the ability to preserve real high-contrast detail after training.

### Input optimization preview

Use 96 projected steps in fp32 on CPU at 128². On 0074, the strongest
of three unrestricted starts gives MSE 0.4566. Shuffling its RGB
pixels gives 0.2340. With 0075, the ±8-level portrait search lowers
PSNR to 19.06 dB from 39.48 dB. Shuffling the same RGB changes gives
30.18 dB. After rolling by 1 through 16 px and aligning to the same
central region, all four early models (0074, 0075, 0022 and 0031)
show much less relief at offsets 8 and 16 than at 7 and 9.
The [full protocol](../../reports/vaes/ar09_worst.md) includes replay
through all models, larger images and 16 additional Axis photos.
These are evaluation inputs only.

On two separate 4KLSDB crops, a training preflight takes one signed
input-gradient step after a random start. At ±2 levels, MSE increases
from 0.000084 / 0.000188 on 0093 to 0.000242 / 0.000387. Permuting
the displacement field before clipping gives 0.000134 / 0.000230.
No model parameter gradients accumulate during input optimization.
Gradients of a subsequent reconstruction loss are finite. Consider
matched training controls if this sensitivity persists more broadly.

## Round 26 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0100 | 0093 | Second seed | 0.3112 | 0.2219 | 38.783 | 0.0002799 | 1.298 | 32.65 / 80.13 | 16904 | 84.05 |
| 0101 | 0074 | Second seed | 0.3430 | 0.2023 | 38.975 | 0.0002684 | 1.273 | 32.91 / 73.99 | 16592 | 84.05 |
| 0102 | 0093 | Gram ×1.2 | 0.2885 | 0.2431 | 38.567 | 0.0002937 | 1.323 | 32.34 / 74.09 | 18016 | 84.05 |
| 0103 | 0093 | Gram ×2.4 | 0.2783 | 0.2800 | 38.297 | 0.0003112 | 1.353 | 33.18 / 78.36 | 16344 | 84.05 |

The three VGG Gram terms inside the perceptual loss have effective coefficients 0.075, 0.15, 0.30 and 0.60 after the outer weight of 0.25. At the second seed 0100 and 0101 reproduce the direction and approximate magnitude of the 0093 versus 0074 change. Doubling again gives 0102 and then 0103. Patch gains shrink from 0.0294 to 0.0197 to 0.0102. The 0103 PSNR loss vs 0074 is 0.70 dB. The full-image FID change from 0.199 to 0.280 reinforces the need to inspect actual images. Check a teacher-aligned coefficient sweep and replicate the new optimum.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0100 | 42.84 | 40.73 | 44.19 | 1.28 | 1.00 | 1.00 | 1.03 | 1.77 | 24.52 | 0.507 | 0.429 | 0.346 | 0.649 |
| 0101 | 43.06 | 40.74 | 44.31 | 1.28 | 1.00 | 1.00 | 1.03 | 1.84 | 24.37 | 0.496 | 0.421 | 0.339 | 0.662 |
| 0102 | 42.58 | 40.70 | 44.06 | 1.27 | 1.00 | 1.00 | 1.03 | 1.69 | 24.65 | 0.519 | 0.437 | 0.355 | 0.633 |
| 0103 | 42.29 | 40.66 | 43.89 | 1.27 | 1.00 | 1.00 | 1.02 | 1.61 | 24.74 | 0.541 | 0.456 | 0.370 | 0.606 |

Across these settings the 10% grid ratio stays at 1.00–1.01. Even 0103 exceeds full FLUX.2 on every Axis image in PSNR. In the 0.375–0.5 cycle/pixel band of the first 32 saved images, 0102 and 0103 have power ratios 0.985 and 1.024. Correlation with the source falls from 0.683 to 0.671. See the [texture comparison](../../reports/vaes/ar09_vae.md#where-does-the-extra-fine-detail-come-from).

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0100 | 2.24 | 1.80 | 4.72 | 0.87 | 32.89 | 31.55 |
| 0101 | 2.25 | 1.81 | 4.71 | 0.89 | 32.72 | 31.54 |
| 0102 | 2.29 | 1.80 | 4.72 | 0.85 | 32.93 | 31.35 |
| 0103 | 2.55 | 1.79 | 4.74 | 0.81 | 33.03 | 31.07 |

Flat areas and edges respond similarly in these four runs. Raising the texture weight increases the posterior scale slightly and reduces the response on uniform gray.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0074 | 284.2 | 151.95 | 100.26 | 42.19 | 0.07 | 66.75 | 0.321 | 0.377 |
| 0093 | 303.3 | 148.80 | 97.24 | 43.59 | 0.06 | 68.92 | 0.337 | 0.363 |
| 0100 | 298.9 | 148.52 | 97.01 | 43.36 | 0.07 | 68.89 | 0.336 | 0.365 |
| 0101 | 303.4 | 151.50 | 99.88 | 42.93 | 0.08 | 67.21 | 0.323 | 0.374 |
| 0102 | 284.4 | 145.52 | 94.11 | 45.99 | 0.17 | 70.32 | 0.355 | 0.356 |
| 0103 | 309.1 | 140.84 | 88.05 | 47.16 | 0.17 | 72.25 | 0.394 | 0.348 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

Moving from 0093 to 0103 improves short generation FID by 7.96, KID ×1k by 9.19 ± 0.80 and accuracy by 3.57 ± 0.63 points. Errors denote paired sampling SE for fixed weights. A 1×1 projection to FLUX.2 latents improves from R² 0.663 on 0101 to 0.771 on 0103. The latter remains well behind teacher-aligned 0075 in generation.

### CPU preflights for the next architecture and loss tests

- The [input stress test](../../reports/vaes/ar09_worst.md) confirms the
  sensitivity to position on the sampling grid. On the 256² circuit
  crop, the strongest changes to KVAE and 0082 shift the output phase
  by about half a cycle. The scratch models retain the phase. Finish
  replay of the saved examples and return the GPUs to VAE training.
- A 4×4 stride-two encoder convolution can copy the original weights
  into the lower right 3×3 taps and initialize the remaining taps to
  zero. On the decoder side a stride-two transposed convolution can
  implement nearest expansion followed by a 3×3 filter. Add four
  translated copies of the spatially reversed and channel-transposed
  filter. Test both separately, together and together with equal sums
  enforced across all four output phases. Maximum fp64 layer and
  input-gradient differences are 2.45e-15 and 4.00e-15, respectively.
  The paired model has 90.58M parameters, up from 84.05M. On a
  128² 4KLSDB crop all four preserve the original RGB output to
  6.32e-6 in fp32, with 192 px per side and 320 px combined aligned
  margins for a central 256² tile.
- Add KVAE-style latent scale and shift to both pointwise affines in
  each selected FLUX.2 decoder residual block. Initialize both branches
  to zero and add the resulting update to the original features. Test
  coarse stages, fine stages, both and both with bilinear interpolation.
  Size increases to 84.45M, 84.22M and 84.63M for either full version.
  All preserve the initial raw output and its latent gradient exactly
  on a 128² training example in CPU fp32. All learned projections have
  finite, nonzero gradients.
- On 12 4KLSDB crops use normalized VGG activations rounded to bf16 and
  compare rounding the two Gram products separately with symmetrizing
  the product of the difference and sum. In 0103, the median relative
  error vs fp32 products for the gradient with respect to the RGB
  reconstruction falls from 3.81% to 0.13%. The final convolution
  gradient error falls from 2.45% to 0.03%, with cosine above 0.9998
  in both cases. This isolates rounding of the matrix products.
- Matching local high-pass correlation has small cosine with the full
  reconstruction loss at the final convolution. The median gradient
  norm ratio of reconstruction loss to this term at the RGB output is
  25.05 for 8×8 neighborhoods and 27.05 for 32×32. Directional gradient
  matching gives 16.98 and high-pass L1 gives 11.52. Use coefficients
  near one quarter of those norms to start.

## Round 27 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0104 | 0075 | Gram ×0.6 | 0.3564 | 0.3034 | 38.408 | 0.0002975 | 1.346 | 32.65 / 79.62 | 14320 | 84.05 |
| 0105 | 0075 | Gram ×1.2 | 0.3257 | 0.3121 | 38.246 | 0.0003092 | 1.364 | 32.89 / 81.24 | 14120 | 84.05 |
| 0106 | 0075 | Gram ×2.4 | 0.3029 | 0.3185 | 38.086 | 0.0003220 | 1.379 | 32.27 / 73.18 | 15352 | 84.05 |
| 0107 | 0075 | Second seed | 0.3994 | 0.2984 | 38.541 | 0.0002876 | 1.328 | 33.06 / 79.08 | 14016 | 84.05 |

All four share the 0075 mean penalty of 0.02 and VGG weight 0.25. Only the Gram coefficient inside the VGG loss changes for 0104–0106. The 0075 repeat 0107 at weight 0.3 differs by 0.0013 patch_fid and 0.11 generation FID. Across 0.3 to 2.4 the PSNR loss is 0.46 dB. The aligned models keep stronger generation than 0074, 0093, 0102 and 0103 at the corresponding weights. The unaligned models improve their generation scores as the texture weight increases. Additional seeds would help clarify this interaction.

The user plans to combine the best architecture and training techniques in a later production VAE. Keep pretrained and random-weight effects separate. Round 28 compares two initializations of the full local architecture, two learning rates for its random start and the 0050 WiT widened to the same parameter budget. A separate compact factorial comparison tests whether the high Gram weight and critic removal transfer. Keep all VAE runs at 30 minutes until the requested mode change.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0104 | 41.41 | 40.54 | 43.54 | 1.26 | 1.00 | 1.00 | 1.03 | 1.41 | 21.67 | 0.640 | 0.559 | 0.453 | 0.452 |
| 0105 | 41.34 | 40.49 | 43.51 | 1.26 | 1.00 | 1.00 | 1.03 | 1.41 | 21.76 | 0.639 | 0.557 | 0.451 | 0.454 |
| 0106 | 41.26 | 40.42 | 43.46 | 1.26 | 1.00 | 1.00 | 1.02 | 1.40 | 21.92 | 0.637 | 0.554 | 0.448 | 0.456 |
| 0107 | 41.48 | 40.60 | 43.59 | 1.26 | 1.00 | 1.00 | 1.03 | 1.41 | 21.61 | 0.640 | 0.560 | 0.454 | 0.450 |

Every eight-pixel boundary ratio stays between 0.995 and 1.000 at both noise levels. The cross-resolution probe weakens by 0.006 R² across the sweep. The [CPU grid procedure](../../reports/vaes/ar09_noise.md) on Axis 0350 gives 42.07 and 41.98 dB for 0103 and 0106 against 42.11 dB for FLUX.2. See `dev/ar09_vae/images/round27-errors-8x.png`.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0104 | 1.99 | 1.81 | 4.87 | 0.74 | 33.50 | 29.74 |
| 0105 | 2.31 | 1.82 | 4.87 | 0.73 | 33.44 | 29.58 |
| 0106 | 2.69 | 1.83 | 4.88 | 0.73 | 33.35 | 29.23 |
| 0107 | 1.84 | 1.80 | 4.85 | 0.75 | 33.53 | 30.10 |

Increasing Gram weight from 0.3 to 2.4 raises posterior scale from 1.85% to 2.69%. The fraction of noise energy on edges remains close to one third, similar to the reference.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0075 | 312.8 | 121.40 | 74.38 | 57.20 | 0.05 | 79.69 | 0.547 | 0.369 |
| 0104 | 295.4 | 122.13 | 74.86 | 56.59 | 0.09 | 79.69 | 0.546 | 0.367 |
| 0105 | 299.0 | 123.39 | 75.34 | 56.76 | 0.13 | 79.77 | 0.545 | 0.364 |
| 0106 | 277.2 | 123.76 | 75.27 | 56.18 | 0.14 | 79.52 | 0.543 | 0.361 |
| 0107 | 309.9 | 121.51 | 74.53 | 57.25 | 0.05 | 79.69 | 0.547 | 0.369 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

At 2.4 the paired KID difference from 0075 is +0.88 ± 0.59 standard error in units of 0.001. The ridge probe remains near 80%. At this training time 0106 gives the lowest patch_fid among models below 125 generation FID. Its first 32 saved images have high-frequency power of 102.41% with 0.660 correlation to the originals, compared with 87.50% and 0.679 for 0075.

### Controls prepared between rounds 27 and 28

- Compare 0103 to the identical trainable graph initialized at random.
  Replace calibrated scales by unit per-channel scales and offsets by
  zero, with posterior log variance bias −8. A full-size version of the
  0050 window architecture has widths 192, 400, 832 and 84,176,924
  parameters, within 0.16% of 84,046,115. All four models use seed 1,
  a shared crop stream and five-minute snapshots saved on the training
  clock. A CPU check of the first 192 L1 + KL updates on small crops
  at peak LR 0.0001 gave finite gradients on both random architectures.
  The formal test includes the perceptual and Gram losses.
- The [alignment scale check](../../scripts/analysis/ar09_vae/scratch_alignment.py)
  measures raw teacher gradients on 16 uniformly spaced 4KLSDB 256²
  crops, excluding the two endpoints. FP32 CPU, four batches of four,
  VGG 0.25, Gram 2.4, KL 0.0001, stochastic posterior and no critic.
  FLUX.2 full / KVAE raw means have RMS 1.7245 / 0.9562. With the
  teacher applied to one image out of four, the median gradient norm
  ratios for unweighted direct MSE versus reconstruction on the last
  encoder convolution are 0.55 / 0.32 at random 0050 initialization
  and 4.46 / 3.13 at the trained 0050 checkpoint. At 0106 they are
  1.21 / 6.00. The same coefficient at the end of fine-tuning and
  the beginning of scratch training can exert very different pressure.
  Run with arguments `random0050 0050 0106`. Use a raw direct loss
  as a baseline for transfer, then assess larger weights.
- The earlier combined pruning check used 12 training crops at 128²,
  fp32, posterior mean, one decode and no HFF. At initialization the
  full 0103 architecture gave 34.71 dB, removal of both encoder
  stride-8 residuals gave 34.36, removal of the two shape-preserving
  residuals at decoder stride 2 gave 33.18, both cuts 33.02.
  The combined model uses 72.24M parameters and 6.36T MACs at 1024²
  against 84.05M and 7.13T before the cuts. Check after equal training.

- For the compact WiT, initialize ordinary trainable filters so 24
  orthogonal directions transmit half-resolution luma and two
  quarter-resolution color differences. The other directions use random
  projections. Bilinear or three-tap quadratic interpolation is folded
  into the existing upsampling convolutions. No hard transform, bypass
  or frozen weights remain. On 32 evenly spaced 4KLSDB 256² training
  crops (excluding endpoints), the random-seed-0 weights give 30.26 /
  31.97 dB before training at bf16, posterior mean, one decode, no HFF.
  With an eight-pixel border removed the corresponding values are
  31.67 / 33.01 dB. FP32 initial RGB agrees with independent image
  operations within 0.000003 on two rectangular crops. CPU bf16
  stochastic training over 32 updates of 128² crops, VGG 0.25,
  Gram 2.4 and KL 0.0001 gave nonzero gradients in all 160 parameter
  tensors at each checked step. Compare both variants to the unchanged
  compact architecture and test each direction separately.

## Round 28 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0108 | 0103 | Random, LR 5e−6 | 38.0241 | 25.2663 | 24.978 | 0.0051527 | 7.782 | 32.57 / 72.09 | 16400 | 84.05 |
| 0109 | 0108 | Random, LR 1e−4 | 3.4460 | 1.1188 | 32.504 | 0.0011527 | 2.382 | 32.85 / 76.88 | 16128 | 84.05 |
| 0110 | 0050 + 0109 | 84M WiT, LR 1e−4 | 0.7861 | 0.2497 | 35.628 | 0.0005508 | 1.720 | 16.60 / 20.32 | 35688 | 84.18 |
| 0111 | 0103 | Pretrained, seed 1 | 0.2793 | 0.2714 | 38.303 | 0.0003104 | 1.350 | 33.10 / 77.49 | 16400 | 84.05 |

Use seed 1, batch four, 256², L1 + 0.25 × (VGG + 2.4 × Gram) + 0.0001 × KL. Optimizer, data, schedule, latent sampling and timing match. Training checkpoints at 5, 10, 15, 20 and 25 minutes took 0.98–1.31 seconds total per run. Both 0108 and 0111 saw 65,600 crops in the same order. For the random local backbone use the ordinary diffusers initialization, identity per-channel affines and a −8 log variance bias. The pretrained control includes the pretrained posterior and folded affine constants. These are part of the initialization. The custom model scales 0050 to 192/400/832 channels, retains the same eight window blocks at stride eight and uses its usual log variance offset. The scratch models remain well behind 0111 in the time budget. These results do not determine their long-run ordering.

The 0103 / 0111 replicate pair averages 0.27876 patch_fid and 38.300 dB. The two-seed consistency at 2.4 warrants updating the canonical result. Keep the 0.7150 FLUX.2 full reference and full 1,000-image leaderboard. The compact 0050 still has lower whole-image FID than the larger versions and uses about 1/5 the latency of the large WiT. Next isolate critic removal and a 4× Gram increase on a screened compact WiT.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0108 | 45.31 | 44.14 | 48.76 | 0.81 | 0.98 | 0.91 | 1.42 | 3.47 | 4.05 | 0.722 | 0.751 | 0.376 | 0.198 |
| 0109 | 43.03 | 42.37 | 45.73 | 0.92 | 0.96 | 0.92 | 1.14 | 3.21 | 7.25 | 0.604 | 0.772 | 0.428 | 0.607 |
| 0110 | 43.46 | 42.82 | 43.60 | 0.97 | 0.97 | 0.93 | 1.23 | 1.86 | 12.41 | 0.384 | 0.702 | 0.423 | 0.853 |
| 0111 | 42.30 | 40.66 | 43.89 | 1.27 | 1.00 | 1.00 | 1.02 | 1.61 | 24.76 | 0.540 | 0.455 | 0.370 | 0.605 |

A small perturbation of a low-capacity code can look deceptively good in dB. The weak 0108 encoder has an effective rank of only 4.0 and cannot reconstruct fine detail. The pretrained pair 0103 / 0111 has nearly identical noise PSNR and boundary ratios.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0108 | 0.64 | 1.50 | 1.96 | 2.09 | 14.90 | 21.17 |
| 0109 | 0.77 | 1.77 | 2.87 | 2.12 | 19.54 | 17.08 |
| 0110 | 0.70 | 1.94 | 2.46 | 1.68 | 13.91 | 9.24 |
| 0111 | 2.56 | 1.80 | 4.74 | 0.82 | 33.03 | 31.10 |

With the same 84M architecture, 0111 puts 33.0% of perturbation energy at edges compared to 19.5% for 0109. The 84M WiT concentrates even less there at 13.9%. Test whether the same teacher works on scratch models.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0103 | 309.1 | 140.84 | 88.05 | 47.16 | 0.17 | 72.25 | 0.394 | 0.348 |
| 0108 | 297.0 | 245.32 | 202.60 | 17.53 | 2.69 | 48.66 | 0.464 | 0.735 |
| 0109 | 302.8 | 205.52 | 142.13 | 22.34 | -0.32 | 49.71 | 0.407 | 0.777 |
| 0110 | 282.3 | 194.62 | 138.08 | 24.08 | 0.20 | 43.80 | 0.238 | 1.045 |
| 0111 | 309.2 | 141.21 | 88.61 | 47.13 | 0.10 | 72.28 | 0.393 | 0.350 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

The two pretrained seeds agree within 0.4 FID, with both below the scratch results at this budget. The WiT has 24.1% generation class accuracy and 43.8% ridge accuracy. Its reconstruction advantage over 0109 has little counterpart in class generation. Test alignment independently of capacity.

### Matched learning curves

[Intermediate checkpoints](../../reports/vaes/ar09_vae.md#training-curves)
on the same 128 Axis images show 13.14 patch FID after 47,904 crops for
0110 and 15.47 after 53,856 for 0109. In the last five minutes 0110 improves
from 4.90 to 3.99. These subset scores measure progress within this test.
Use the full 1k scores above to rank final weights.

### Converting a KVAE teacher into FLUX.2 coordinates

See the [calibration commands](instruction.md#local-mapping-for-a-training-only-teacher).
CPU float32 on 32 held-out 256² training crops, 128 disjoint fitting crops,
posterior means, one decoder pass and no HFF. No Axis images were used.
The fixed input for every fitted map is the released KVAE encoder output.

| Mean passed to decoder | R² total | R² finest band | FLUX.2 full PSNR | Local FLUX.2 initial PSNR |
|---|---:|---:|---:|---:|
| Own encoder | — | — | 36.04 | 35.81 |
| Rotation and scale | 0.572 | 0.287 | 20.54 | 19.38 |
| Covariance matching | 0.579 | 0.299 | 23.28 | 21.83 |
| 1×1 linear | 0.679 | 0.462 | 24.02 | 22.40 |
| 3×3 linear | 0.818 | 0.760 | 29.49 | 24.59 |

The released KVAE roundtrip gives 36.67 dB on the same crops. Adding
neighbors to the regression improves fixed-decoder PSNR by 5.47 dB
(95% paired image bootstrap 4.76–6.21) on the released FLUX.2 decoder and
2.20 dB (1.71–2.70) on its local initialization. A local map is a viable
training target, though it leaves considerable error. It needs a timed
learnability check. See `dev/ar09_vae/images/teacher-map.png`.

## Round 29 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0112 | 0050 | Screened WiT, GAN, Gram 0.6 | 0.7633 | 0.1650 | 36.307 | 0.0004824 | 1.685 | 3.27 / 4.17 | 24088 | 4.66 |
| 0113 | 0112 | Drop critic, Gram 0.6 | 0.7280 | 0.1521 | 36.391 | 0.0004632 | 1.587 | 3.26 / 4.20 | 25400 | 4.66 |
| 0114 | 0112 | GAN, Gram 2.4 | 0.8446 | 0.2642 | 35.153 | 0.0006085 | 1.934 | 3.36 / 4.21 | 25936 | 4.66 |
| 0115 | 0113 | No critic, Gram 2.4 | 0.8194 | 0.2561 | 35.327 | 0.0005806 | 1.790 | 3.29 / 4.24 | 24944 | 4.66 |

Use seed 0, batch 16 at 256², 4.658M parameters, LR 0.0003 with 400 warmup steps, L1 + 0.25 × (VGG + Gram) and KL 0.0001. The adversarial arms retain the 0050 critic, a 0.01 generator weight ramping from 10–20% of training and critic LR 6.25e−6. Screen seven known overlaps on all four arms. The reference 0050 included these rows and completed 26,216 steps. Use 0112 as the matched reference here. The timer equalizes training duration. The small differences in update counts include effects of GPU assignment.

Each increase to Gram 2.4 reduces PSNR on all 1,000 images. Removing the critic at 0.6 improves PSNR on 742 images and color error on 998. At 2.4 it improves PSNR on 912 and color error on 999. The 0113 reference trails full FLUX.2 by 0.0130 patch_fid and 0.175 dB, with far lower whole-image FID. It is the next scratch parent for a direct teacher test. See the [transfer comparison](../../reports/vaes/ar09_vae.md#2026-12-12--which-loss-settings-transfer-to-scratch-models).

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0112 | 42.04 | 41.39 | 42.59 | 1.02 | 1.02 | 1.07 | 1.13 | 1.76 | 11.04 | 0.422 | 0.738 | 0.451 | 0.829 |
| 0113 | 42.11 | 41.44 | 42.66 | 1.03 | 0.97 | 0.98 | 1.16 | 1.77 | 11.04 | 0.427 | 0.743 | 0.456 | 0.844 |
| 0114 | 41.72 | 41.25 | 42.16 | 1.03 | 0.99 | 0.99 | 1.11 | 2.02 | 11.77 | 0.389 | 0.712 | 0.455 | 0.855 |
| 0115 | 41.66 | 41.22 | 42.02 | 1.04 | 0.96 | 0.93 | 1.24 | 2.03 | 12.28 | 0.388 | 0.702 | 0.451 | 0.868 |

The mildest departure from the 8-pixel boundary ratio of one in this group belongs to 0114, despite its weak reconstruction. For 0113, check the 1.16 max / min ratio together with actual generation. All 24 panels of the CPU Axis 0350 grid in `dev/ar09_vae/images/round29-errors-8x.png` match the source crops.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0112 | 0.48 | 2.29 | 2.66 | 2.15 | 12.38 | 8.65 |
| 0113 | 0.51 | 2.28 | 2.63 | 2.12 | 12.25 | 9.38 |
| 0114 | 0.41 | 2.32 | 2.61 | 2.22 | 11.82 | 9.04 |
| 0115 | 0.39 | 2.33 | 2.60 | 2.22 | 11.59 | 8.71 |

Dropping the critic changes little about where errors appear. The 10% noise perturbation of a uniform gray patch has RMS above two 8-bit values for all four WiTs. None approaches the pretrained control's edge concentration.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0112 | 296.7 | 194.73 | 135.29 | 23.26 | 0.59 | 43.36 | 0.267 | 1.162 |
| 0113 | 303.4 | 191.38 | 134.24 | 22.73 | 1.68 | 43.31 | 0.267 | 1.166 |
| 0114 | 280.2 | 204.61 | 141.73 | 24.00 | 0.34 | 44.31 | 0.272 | 1.243 |
| 0115 | 307.8 | 196.31 | 137.75 | 22.98 | 0.37 | 44.41 | 0.263 | 1.264 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

At Gram 0.6 the lower generation FID without a critic comes with a small KID difference, −1.05 ± 0.91 in units of 0.001 (paired standard error). All four have 22.7–24.0% class accuracy, compared with FLUX.2 at 61.6%. At 1.68 percentage points 0113 has the largest excess of coherent jumps in this round. Check it again with alignment.

The shell wrapper changed while the 0112–0115 launch was active. Its
postprocessing command exited after all four 30-minute trainings, Axis
benchmarks and DiT screens had succeeded. Re-ran the missing locality,
noise and summary stages separately. No timed jobs were retried.

[Raw gradient check](../../reports/vaes/ar09_vae.md#where-does-texture-pressure-enter-the-gradient)
on 16 training crops. At initialization the 0.6 Gram term gives 4.00×
the other gradients' norm at the scratch encoder head with cosine −0.25.
The pretrained control gives 0.87× with cosine +0.22. The signs become
positive after training. Test an early ramp if the scratch results warrant
it. This probes gradients before clipping and Adam.

### Steppe preflight

The single-GPU 47,565,288-parameter AR03 model, batch four, 128² latent
targets, static bf16 compilation, AdamW and no EMA uses 15.43 GiB in a
16-update pilot. The only recompile occurred during warmup as the first
shifted block followed the first unshifted one. On 16 Axis pairs FLUX.2
encodings matched the canonical tensors exactly. The decoder at batch eight
triggered a CUDA allocation retry in evaluation. Retain the sampler batch
of eight and split decoding into groups of four as for VAE roundtrips.
A four-process CPU test reproduced all four cache files byte for byte and
the serial population moments within 0.00000003. Check GPU sharding,
matched controls and evaluation before starting timed Steppe training.

The [40-run follow-up](../../reports/vaes/ar09_generation.md#update-2026-12-12--edge-concentration-on-40-subsequent-runs)
finds −0.935 Spearman between the edge concentration of noise and five-minute
generation FID. Across 25 local FLUX.2 fine-tunes the result is −0.904.
The seven scratch runs give +0.393, partly reflecting the two weak random
FLUX.2 controls. Continue the DiT evaluation on all new scratch models.

[WiT tile support](../../reports/vaes/ar09_vae.md#tiling-a-scratch-wit)
for 0113 and 0110 is 148 pixels per side for the encoder and 192 for
the decoder. With 64-pixel alignment use 192 for either stage and 384
for a combined tile. The CPU verification of the central 256² combined
RGB crop on Axis 0350 agrees exactly in both cases.

[Context control](../../reports/vaes/ar09_vae.md#2026-12-12--how-much-teacher-context-is-unavailable-to-a-local-student)
on 16 disjoint calibration validation crops. The 512→1024 change of context
outside the local support shifts raw FLUX.2 and KVAE codes over the central
128² by 19.29% and 17.97% RMS relative to the code variation. Local
0106, 0089 and 0113 change by less than 0.01%. Per-channel offsets explain
61.5% / 67.1% of the released models' error energy. A teacher following
this behavior across both input sizes is an imperfect target for a local
encoder. No global branch is used in the deployed models.

## Round 30 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0116 | 0113 | FLUX.2 teacher ×0.02 | 0.9741 | 0.3220 | 35.960 | 0.0004941 | 1.660 | 3.28 / 4.20 | 20344 | 4.66 |
| 0117 | 0116 | FLUX.2 teacher ×0.10 | 1.6969 | 1.0382 | 34.678 | 0.0006298 | 1.920 | 3.29 / 4.22 | 20040 | 4.66 |
| 0118 | 0113 | KVAE teacher ×0.02 | 0.8133 | 0.2000 | 36.190 | 0.0004781 | 1.610 | 3.29 / 4.23 | 21024 | 4.66 |
| 0119 | 0118 | KVAE teacher ×0.10 | 1.1632 | 0.3971 | 35.666 | 0.0005184 | 1.722 | 3.31 / 4.19 | 18888 | 4.66 |

Train each 0113 student from scratch at seed 0. Keep all other settings including the no-critic loss, Gram 0.6, KL 0.0001, LR 0.0003, batch 16 and 256² crops. Use a frozen encoder on the first four images of every batch. Add mean squared error to its raw posterior means without per-crop centering, channel normalization or a projection. The teacher cost is inside the timer. The 25,400 updates of 0113 fall to 18,888–21,024. The student architecture, parameter count and inference cost stay fixed.

On the 16 training images in the [context check](../../reports/vaes/ar09_vae.md#2026-12-12--how-much-teacher-context-is-unavailable-to-a-local-student), compare the complete 256² crop codes to the teacher in its original coordinates. Raw mean MSE to FLUX.2 is 3.4790 / 1.6133 / 0.9217 for 0113 / 0116 / 0117. The local FLUX.2 fine-tune 0106 gives 0.2275. Against KVAE the values are 1.5145 / 0.6415 / 0.4063 for 0113 / 0118 / 0119 and 0.0957 for 0089. Teacher scales differ, so compare MSE within a teacher. Run `scripts/analysis/ar09_vae/teacher_context.py` with `--teacher flux2` or `--teacher kvae` and the run IDs after generating both references.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0116 | 40.19 | 38.68 | 42.01 | 1.52 | 0.94 | 0.93 | 1.14 | 3.46 | 14.60 | 0.672 | 0.661 | 0.514 | 0.595 |
| 0117 | 41.13 | 39.55 | 42.86 | 1.57 | 1.03 | 1.06 | 1.10 | 2.07 | 19.96 | 0.661 | 0.613 | 0.488 | 0.475 |
| 0118 | 40.34 | 38.94 | 42.25 | 1.35 | 1.01 | 1.02 | 1.26 | 4.66 | 11.90 | 0.632 | 0.682 | 0.495 | 0.703 |
| 0119 | 40.24 | 38.50 | 42.83 | 1.61 | 0.98 | 1.00 | 1.21 | 2.29 | 16.39 | 0.702 | 0.662 | 0.526 | 0.511 |

At 10% noise all four are less robust in dB than 0113. The 0119 boundary ratio comes closest to one but its worst phase is 1.21 times its best. On CPU the 24 panels of the Axis 0350 grid in `dev/ar09_vae/images/round30-errors-8x.png` match the source crops.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0116 | 0.60 | 2.98 | 4.38 | 2.27 | 16.72 | 11.13 |
| 0117 | 1.29 | 2.42 | 4.63 | 1.60 | 23.19 | 21.84 |
| 0118 | 0.47 | 2.97 | 3.75 | 2.57 | 13.78 | 12.30 |
| 0119 | 0.77 | 2.91 | 4.63 | 2.15 | 18.60 | 14.48 |

FLUX.2 supervision at 0.10 raises the fraction of perturbation energy at edges to 23.2%, from 12.2% in 0113. It also brings displacement sensitivity closer to FLUX.2. The gray test remains much noisier than FLUX.2 even in this model.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0113 | 303.4 | 191.38 | 134.24 | 22.73 | 1.68 | 43.31 | 0.267 | 1.166 |
| 0116 | 294.2 | 179.71 | 115.23 | 28.10 | 0.43 | 59.41 | 0.497 | 0.583 |
| 0117 | 303.1 | 168.63 | 106.63 | 35.03 | 0.24 | 67.03 | 0.568 | 0.349 |
| 0118 | 277.7 | 180.92 | 120.01 | 26.83 | 1.95 | 54.19 | 0.431 | 0.979 |
| 0119 | 307.9 | 172.57 | 107.87 | 31.36 | 0.89 | 63.77 | 0.585 | 0.413 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

All four teachers help generation and hurt reconstruction relative to the same unaligned 0113. Relative to 0113, the change in KID ×1k for 0117 is −27.61 ± 1.50 and class accuracy improves 12.31 ± 0.83 percentage points. For 0119 the changes are −26.37 ± 1.46 and +8.64 ± 0.79. These are paired standard errors on the fixed draws. On the KVAE target, moving from 0.02 to 0.10 helps generation by 8.35 FID at a cost of 0.3500 patch_fid. Test a falling coefficient and extra parameter capacity before choosing the longer runs.

[Cross-teacher comparison](../../reports/vaes/ar09_generation.md#update-2026-12-12--aligning-local-wits-from-scratch)
includes fixed linear projections to both released references. The 0117
projection to FLUX.2 reaches R² 0.630, up from 0.145 with 0113. For 0119
to KVAE the values are 0.492 and 0.138. Use these as complementary
information to the direct loss in raw coordinates.

All four Steppe smoke runs passed 16 matched updates with FLUX.2, 0103,
0089 and 0113. With the new data sharding the 512 and 1024 training and
validation arrays for FLUX.2 all matched their single-GPU counterparts
exactly. Population statistics agreed within 3e−16. Training peak on all
ranks was 15.43 GiB. No allocation retry with decoder chunks of four.
Scores on the 16-image pilot have no role in selecting VAEs.

On 16 complete 256² 4KLSDB crops, moving the posterior mean 10% toward
the teacher at inference hurts PSNR for all examples in all six pairs
tested. With frozen local conversions 0106 and 0089, the spatial constant
has the largest effect. With 0116–0119 the variation of 2×2 block means
has the largest effect. See the [decomposition and controls](../../reports/vaes/ar09_vae.md#2026-12-12--moving-a-code-toward-the-teacher-after-training).

A [class probe invariant to linear channel mixing](../../reports/vaes/ar09_generation.md#update-2026-12-12--does-channel-mixing-explain-the-gap)
gives 90.19% with FLUX.2, 48.43% with 0113, 78.70% with 0117 and
73.96% with 0119. The difference survives whitening and use of all
channel covariances. Keep the original cheap probe and the direct DiT
test. Neither classifier measures general-purpose learnability.

## Round 31 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0120 | 0113 | Bilinear color initialization | 0.6858 | 0.1633 | 36.595 | 0.0004470 | 1.544 | 43.76 / 43.90 | 25912 | 4.66 |
| 0121 | 0120 | Quadratic color initialization | 0.6916 | 0.1445 | 36.537 | 0.0004541 | 1.542 | 3.31 / 4.23 | 25448 | 4.66 |
| 0122 | 0113 | Wider bottleneck 48/96/384 | 0.6878 | 0.1506 | 36.696 | 0.0004391 | 1.542 | 4.20 / 4.62 | 22520 | 14.55 |
| 0123 | 0122 | Wider pyramid 96/192/384 | 0.6821 | 0.1497 | 36.623 | 0.0004455 | 1.548 | 5.42 / 6.60 | 17424 | 18.44 |

Start from 0113, seed 0, batch 16 and 256². Keep all losses including Gram 0.6, KL 0.0001 and no critic. No external teacher, previous VAE weights or DCT. 0120 and 0121 initialize a subset of the ordinary trainable filters to perform a paired RGB analysis and synthesis. Use 16 half-resolution luma values and four quarter-resolution values for each of two opponent colors, placed along 24 random orthogonal directions. Upsample through overlapping filters. 0120 uses bilinear interpolation and 0121 uses a three-tap quadratic filter. The remaining directions start random. All parameters train from the start. In 0122 and 0123, keep the original random initialization and enlarge the windows' channel width from 192 to 384, keeping the head size and depth. Only 0123 also doubles the widths of both finer scales.

All four improve patch_fid over 0113 at 0.7280 and FLUX.2 full at 0.7150. Their range is only 0.0095 and these are single runs. 0120 raises mean PSNR by 0.204 ± 0.006 dB against 0113 on 942/1,000 improved photos. 0123 raises it by 0.233 ± 0.006 dB with 973 improved. The highest mean PSNR is 0122, 0.305 ± 0.015 dB above 0113. Errors are paired standard errors across photos.

Keep the unusually high latency in the original 0120 record. Three independent sets of ten synchronized calls with the standard speed routine on GPU 0 gave 3.49–3.59 ms for encoding and 4.40–4.49 ms for decoding. A simultaneous replay of 0113 gave 3.40–3.53 and 4.39–4.52 ms. 0120 and 0113 have exactly the same inference graph. The original 43.76 / 43.90 ms did not reproduce.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0120 | 42.09 | 41.52 | 42.03 | 1.13 | 1.09 | 1.16 | 1.22 | 1.68 | 14.49 | 0.337 | 0.693 | 0.435 | 0.889 |
| 0121 | 42.04 | 41.56 | 42.12 | 1.11 | 1.12 | 1.20 | 1.27 | 1.79 | 14.15 | 0.343 | 0.687 | 0.428 | 0.870 |
| 0122 | 41.68 | 40.73 | 43.03 | 1.04 | 1.01 | 1.09 | 1.17 | 2.71 | 9.80 | 0.471 | 0.763 | 0.453 | 0.792 |
| 0123 | 42.84 | 42.32 | 43.39 | 1.00 | 0.97 | 0.93 | 1.27 | 1.73 | 11.04 | 0.417 | 0.748 | 0.452 | 0.809 |

A moderate eight-pixel pattern remains in the noise response of the two color starts. Their 10% boundary ratios are 1.16/1.20 vs 0.98 for 0113, and their ratios with residual-scaled noise are 1.17/1.18. Hard DCT 0022 was much worse at 3.59 under 10% channel-scaled noise. 0123 has the best channel PSNR and p99 pooled color error, but its boundary ratio is below one and the most active gradient phase is 1.27× the least active. The CPU grid at `dev/ar09_vae/images/round31-errors-8x.png` passed the 24-tile check.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0120 | 0.52 | 2.28 | 2.62 | 2.20 | 12.15 | 10.25 |
| 0121 | 0.52 | 2.26 | 2.62 | 2.16 | 12.27 | 10.44 |
| 0122 | 0.47 | 2.44 | 2.81 | 2.24 | 12.15 | 8.09 |
| 0123 | 0.57 | 2.05 | 2.54 | 1.76 | 13.43 | 8.56 |

Noise is still diffuse. Doubling all widths slightly reduces flat and uniform gray RMS, without restoring the FLUX.2 edge response. 0123 has the largest relative posterior width in the round at just 0.57%.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0113 | 303.4 | 191.38 | 134.24 | 22.73 | 1.68 | 43.31 | 0.267 | 1.166 |
| 0120 | 294.7 | 191.55 | 134.72 | 23.13 | 2.12 | 43.57 | 0.224 | 1.297 |
| 0121 | 301.3 | 189.72 | 132.36 | 23.82 | 2.03 | 44.00 | 0.223 | 1.290 |
| 0122 | 279.0 | 193.82 | 140.07 | 22.06 | 2.10 | 45.10 | 0.290 | 1.172 |
| 0123 | 309.5 | 192.31 | 136.73 | 23.59 | 0.97 | 43.97 | 0.265 | 1.114 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

No substantial gain from changing width or initialization in this task. 0122 has the best linear prediction R² in the 2× probe but the highest measured generation FID and KID. Its KID ×1k difference to 0113 is +5.83 ± 1.54 and its class difference is −0.66 ± 0.72 percentage points. 0123 has fewer jumps and lower flat noise than 0122, so it is the larger student for the KVAE teacher test. The next short round also tests lowering the teacher weight during training in a compact student, a cross-model teacher in local FLUX.2, and further increases in texture weight.

On 20 paired omissions of 50 photos at a time, 0120, 0122 and 0123
always beat 0113. The 0123 minus 0113 difference is −0.04585 ± 0.00383
patch_fid, while 0123 minus 0120 gives −0.00366 ± 0.00417. Use the
larger model in 0127 for its better noise behavior. See [the full
results and initialization check](../../reports/vaes/ar09_vae.md#2026-12-12--color-initialization-and-channel-allocation).

### Hybrid warmup check

Pair the two halves of 0104 and 0123 in all four combinations on CPU.
The local FLUX.2 half starts from the original converted weights. The
WiT half starts random. This is a numerical test before considering a
hybrid, outside the two reconstruction leaderboards. Save no learned
weights. All combinations use 96 updates of batch two in float32 on 192
distinct screened 128² 4KLSDB crops, with 16 disjoint crops for checking.
Apply the 0104 objective including KL 0.0001, Gram 0.6 and FLUX.2 raw
mean alignment at 0.02 to every crop. Use the original learning rates
and warmups by component, 5e−6 over 160 steps for pretrained parts and
3e−4 over 400 steps for fresh parts. The networks are still warming up
at the end. Score the 16 crops with posterior means, clipping before
PSNR, no rounding or HFF.

| Encoder | Decoder | Parameters, M | Initial dB | After 96 dB | Initial teacher MSE | After 96 MSE |
|---|---|---:|---:|---:|---:|---:|
| Local FLUX.2 | Local FLUX.2 | 84.05 | 32.09 | 32.51 | 0.400 | 0.344 |
| Local FLUX.2 | WiT | 44.56 | 11.16 | 17.43 | 0.400 | 0.337 |
| WiT | Local FLUX.2 | 57.92 | 12.44 | 18.46 | 2.951 | 2.861 |
| WiT | WiT | 18.44 | 11.92 | 17.45 | 2.951 | 3.066 |

Neither hybrid has an inactive parameter tensor on the first step.
Both reproduce the results above in a second implementation that
directly joins the two existing halves. A local pretrained encoder
retains a much smaller distance to the teacher in these first updates.
The pretrained decoder has the stronger early PSNR of the two hybrids.
Test the pretrained encoder first for the potential to retain
learnability and reduce decoding cost. The pilot cannot predict the
relative performance after training.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=14 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python -I scripts/analysis/ar09_vae/hybrid_pilot.py prepare encoder decoder wit flux
```

## Round 32 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0124 | 0103 | Gram ×4.8 | 0.2675 | 0.2944 | 38.072 | 0.0003280 | 1.370 | 32.64 / 81.49 | 17016 | 84.05 |
| 0125 | 0106 | Mapped KVAE teacher | 0.2993 | 0.2755 | 38.090 | 0.0003232 | 1.377 | 32.87 / 77.61 | 13736 | 84.05 |
| 0126 | 0119 | Decay KVAE 0.1 to 0.02 | 0.9077 | 0.2576 | 36.113 | 0.0004775 | 1.640 | 3.31 / 4.22 | 21032 | 4.66 |
| 0127 | 0123 | Wide KVAE ×0.1 | 1.0313 | 0.3701 | 36.059 | 0.0004785 | 1.659 | 6.31 / 6.60 | 14168 | 18.44 |

Screened 4KLSDB crops, seed 0. At fixed time 0124 raises the Gram coefficient inside the 0.25 perceptual term from 2.4 to 4.8 and beats 0103 by 0.0107 patch_fid. PSNR falls by 0.225 dB, with 997 of 1,000 images losing. In 0125 replace the full FLUX.2 teacher of 0106 with the [calibrated 3×3 KVAE map](../../scripts/data/calibrate_ar09_teacher.py) on the training crop. It gives 0.0036 lower patch_fid and 0.004 dB higher PSNR. In 0126 keep the 0119 alignment weight at 0.10 for the first 40% of training, then linearly lower it to 0.02 by 80%. All 1,000 images gain PSNR over 0119. The 0118 constant 0.02 recipe still leads 0126 in patch_fid by 0.0944. With the constant 0.10 weight and 96/192/384 widths, 0127 improves PSNR on 991 photos over 0119. Only 22 improve over its unaligned parent 0123. Both scratch models match raw KVAE means on four of the sixteen training examples in each batch.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0124 | 42.02 | 40.57 | 43.72 | 1.26 | 1.00 | 1.00 | 1.02 | 1.56 | 24.72 | 0.555 | 0.467 | 0.379 | 0.581 |
| 0125 | 41.52 | 40.23 | 43.43 | 1.24 | 1.00 | 1.00 | 1.02 | 1.69 | 19.82 | 0.677 | 0.613 | 0.476 | 0.416 |
| 0126 | 41.12 | 38.70 | 43.12 | 1.56 | 1.00 | 1.04 | 1.27 | 2.86 | 16.28 | 0.664 | 0.641 | 0.510 | 0.637 |
| 0127 | 40.38 | 38.57 | 42.99 | 1.61 | 0.97 | 1.00 | 1.08 | 2.18 | 17.03 | 0.702 | 0.658 | 0.526 | 0.504 |

The 10% boundary ratios for the two local FLUX.2 students and the wider scratch student are within 0.006 of one. In 0126 the ratio rises from 1.002 to 1.043 as the noise increases from 2% to 10%, with a 1.27 gradient phase ratio. See `dev/ar09_vae/images/round32-errors-8x.png` for the CPU on-image comparison with FLUX.2 and 0119. All 24 tiles passed the image check.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0124 | 2.95 | 1.81 | 4.77 | 0.81 | 32.95 | 30.48 |
| 0125 | 2.61 | 1.88 | 4.97 | 0.75 | 33.02 | 28.25 |
| 0126 | 0.75 | 2.95 | 4.16 | 2.33 | 16.01 | 14.31 |
| 0127 | 0.90 | 2.86 | 4.63 | 2.06 | 19.04 | 14.98 |

The two local FLUX.2 models concentrate 33% of energy near edges, close to the 33.8% reference. KVAE alignment raises edge concentration for wide WiT from 13.4% in 0123 to 19.0% in 0127, while the error in flat regions remains high. On the first 32 saved Axis RGB images, 0124 increases power at 0.375–0.5 cycles per pixel from 102.4% in 0103 to 104.5%. The projected power in the source direction falls from 46.1% to 45.3%. See [the report](../../reports/vaes/ar09_vae.md#2026-12-13--stronger-texture-matching-and-a-wider-scratch-student).

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0103 | 309.1 | 140.84 | 88.05 | 47.16 | 0.17 | 72.25 | 0.394 | 0.348 |
| 0106 | 277.2 | 123.76 | 75.27 | 56.18 | 0.14 | 79.52 | 0.543 | 0.361 |
| 0124 | 298.9 | 137.50 | 84.90 | 49.78 | 0.16 | 74.55 | 0.427 | 0.352 |
| 0125 | 301.5 | 125.17 | 76.53 | 55.54 | 0.15 | 79.52 | 0.584 | 0.351 |
| 0118 | 277.7 | 180.92 | 120.01 | 26.83 | 1.95 | 54.19 | 0.431 | 0.979 |
| 0119 | 307.9 | 172.57 | 107.87 | 31.36 | 0.89 | 63.77 | 0.585 | 0.413 |
| 0126 | 279.1 | 176.77 | 114.86 | 28.71 | 0.94 | 60.79 | 0.514 | 0.628 |
| 0123 | 309.5 | 192.31 | 136.73 | 23.59 | 0.97 | 43.97 | 0.265 | 1.114 |
| 0127 | 304.7 | 170.35 | 106.91 | 32.79 | 0.96 | 65.27 | 0.583 | 0.401 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

The KVAE map has a similar five-minute score to direct FLUX.2 matching and identical 79.52% class probe accuracy. The falling coefficient in 0126 gives an intermediate point on both axes between the two constant coefficients. At width 384 and fixed teacher coefficient 0.10, 0127 moves 21.96 points ahead of 0123 in generation FID and gives up 0.3492 in patch_fid. Send 0124 and 0106 into the first long round along with the matched scratch pair 0123 and 0127. Start each two-hour training from its original initialization, with no free 30-minute weights.

### Where the wide scratch model differs from KVAE

Fit the [two channel groups](../../reports/vaes/ar09_generation.md#update-2026-12-13--which-kvae-channels-carry-information-about-the-image)
on 128 screened 256² 4KLSDB training crops. After whitening, the
16 KVAE directions least predictable from their 8×8 RGB tiles give
87.80% accuracy by themselves on the full covariance class probe,
compared with 92.20% overall. Predicting within-tile RGB detail from
3×3 neighborhoods of these directions reduces squared error by 4.26%
on 32 separate crops, compared with 49.57% overall. The released
nonlinear decoder needs both halves. Removing the last 16 reduces
PSNR from 36.67 to 24.82 dB.

On Imagenette, a pointwise linear map from 0123 explains 2.7% of
the variance of these 16 directions. 0127 explains 40.5%, FLUX.2
explains 60.7% and 0089 explains 87.0%. The rank correlation with
the short generation FID is −0.935 across 19 scratch models. Test
whether using these targets alone can leave more channels available
for reconstruction in the scratch WiT.

### Decoder control with optimized input codes

On 16 fixed 4KLSDB 256² training crops, 0123 leads 0127 by 0.493 dB
on their own means. After 64 L-BFGS steps changing only those codes,
the lead falls to 0.077 ± 0.045 dB. The 0127 codes gain 1.506 dB and
their MSE against the KVAE teacher rises by 3.1%. This suggests the
aligned wide decoder retains the capacity for much of the detail missing
from the feed-forward version. See the [corrected controls and
limitations](../../reports/vaes/ar09_vae.md#2026-12-13--how-much-error-can-the-decoder-remove-with-different-codes).

### Which teacher directions to prioritize

[CPU control](../../scripts/analysis/ar09_vae/subspace_pilot.py) from
the random 0127 WiT initialization. Use 1,024 fp32 updates, batch four,
128² crops and the same 400-step warmup, LR 3e−4, L1, 0.25 ×
(VGG + 0.6 × Gram), KL 1e−4, no critic. Supervise one of four samples
at weight 0.10 where applicable. Partial losses use the first K student
channels, leaving the other 32−K unconstrained by the teacher. All runs
use the same 4,096 crops and the same 192 reserved photos from screened
4KLSDB. Exclude all 160 photos from the projection fit and its test
split. Change the initialization and posterior RNG together on the
repeat. The baseline uses no teacher, the full target uses KVAE means
and all other targets use [whitened
directions](../../reports/vaes/ar09_generation.md#update-2026-12-13--which-kvae-channels-carry-information-about-the-image).

Compute PSNR after clipping RGB without rounding. Use the raw
weights after 1,024 steps, posterior means, no HFF and all 192 photos. Fit
a pointwise linear map from these means to the two groups of KVAE codes
on 96 photos and measure R² relative to the training mean on the
other 96. Accuracy uses the separate 1,280/960 Imagenette 128² class
probe. The two numbers in each cell are seeds 0 and 1.

| Supervision | First 16 R² | Last 16 R² | Accuracy % | PSNR dB |
|---|---:|---:|---:|---:|
| None | 0.236 / 0.238 | 0.000 / −0.002 | 47.92 / 46.46 | 25.97 / 26.96 |
| Raw KVAE | 0.274 / 0.274 | 0.073 / 0.073 | 51.56 / 51.88 | 26.72 / 27.43 |
| Random 16 | 0.303 / 0.305 | 0.067 / 0.064 | 49.06 / 50.31 | 23.84 / 26.11 |
| Last 16 | 0.236 / 0.236 | 0.097 / 0.103 | 51.25 / 50.52 | 26.00 / 26.33 |
| First 16 | 0.363 | 0.006 | 51.35 | 26.07 |
| Last 24 | 0.260 | 0.065 | 50.52 | 26.25 |
| All 32 whitened | 0.303 | 0.060 | 50.62 | 25.08 |
| Last 16 at 0.05 | 0.234 | 0.061 | 48.23 | 24.52 |

Supervising the last 16 increases their linear recovery most on both
seeds, with almost no change in first-half recovery versus an unaligned
WiT. Raw matching gives the best early PSNR and class accuracy. A gain
on the selected representation alone is insufficient to recommend
partial supervision. Test it directly with the full batch, crops and
budget. The CPU jobs discard their weights. The following commands
require the [KVAE projections](../../scripts/data/calibrate_ar09_subspace.py).

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TORCH_HOME="$PWD/models/torch"
pilot=scripts/analysis/ar09_vae/subspace_pilot.py
.venv/bin/python -I "$pilot" prepare
for mode in none raw random16 last16 first16 last24 white weak16; do
    .venv/bin/python -I "$pilot" "$mode"
done
for mode in none raw random16 last16; do
    .venv/bin/python -I "$pilot" "$mode" --seed 1
done
```

## Round 33 — Axis v1 1k, 120 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0128 | 0124 | 120 min · local FLUX.2 | 0.2548 | 0.2212 | 38.372 | 0.0003123 | 1.332 | 32.64 / 72.90 | 68072 | 84.05 |
| 0129 | 0106 | 120 min · FLUX.2 target | 0.2928 | 0.2576 | 38.311 | 0.0003094 | 1.353 | 33.05 / 80.76 | 56592 | 84.05 |
| 0130 | 0123 | 120 min · scratch WiT | 0.4206 | 0.1539 | 38.174 | 0.0003178 | 1.387 | 5.33 / 6.49 | 77216 | 18.44 |
| 0131 | 0127 | 120 min · KVAE target | 0.6316 | 0.3326 | 36.889 | 0.0003999 | 1.565 | 5.41 / 6.58 | 56584 | 18.44 |

[Duration audit](../../scripts/analysis/ar09_vae/duration.py). All four start afresh. Changing 1,800 to 7,200 seconds and adding the intermediate saves are the only code changes in each pair. The 30-minute checkpoints inside these runs still use peak LR. Formal 30-minute scores use the originals with their own decay. The 30-, 60- and 90-minute saves count towards the longer time budget, each taking under 0.25 s. Raw weights, posterior means, no HFF, bf16 and 1,000 Axis v1 photographs at 1024² throughout.

In matched pairs 0128, 0129, 0130 and 0131 gain 0.2998, 0.2254, 1.5505 and 0.8305 dB over their respective short parents. They win on 998, 1,000, 1,000 and 920 photos. The patch_fid improvements are 0.01277, 0.01002, 0.26149 and 0.39968. Against 0128, 0130 gives up 0.198 dB but has higher PSNR on 480 images and lower full-image FID. Its 18.44M WiT roundtrip takes 11.82 ms vs 105.54 ms for 0128 with 84.05M parameters. Relative to 0130, the strong KVAE target in 0131 costs 0.2110 patch_fid and 1.2844 dB.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0128 | 42.12 | 40.50 | 43.86 | 1.29 | 1.00 | 1.00 | 1.02 | 1.86 | 24.43 | 0.508 | 0.425 | 0.345 | 0.625 |
| 0129 | 41.19 | 40.37 | 43.37 | 1.27 | 1.00 | 1.00 | 1.02 | 1.41 | 21.83 | 0.641 | 0.560 | 0.455 | 0.451 |
| 0130 | 42.81 | 42.04 | 43.85 | 1.00 | 1.07 | 1.13 | 1.27 | 2.04 | 11.93 | 0.424 | 0.742 | 0.457 | 0.830 |
| 0131 | 39.27 | 38.18 | 42.82 | 1.73 | 0.98 | 1.04 | 1.10 | 1.55 | 18.98 | 0.691 | 0.634 | 0.513 | 0.451 |

0130 has the smallest average RMS response and a larger periodic component. Its 10% boundary ratio goes from 0.930 in 0123 to 1.128 and the max/min phase ratio remains 1.27. The boundary ratio with residual noise is 1.110. For 0131 the two boundary ratios are 1.035 and 0.999. The two local FLUX.2 recipes stay within 0.4% of one for channel-scaled noise. See the CPU example in `dev/ar09_vae/images/round33-errors-8x.png`.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0128 | 1.91 | 1.86 | 4.71 | 0.92 | 31.82 | 29.82 |
| 0129 | 1.64 | 1.85 | 4.89 | 0.78 | 33.07 | 28.59 |
| 0130 | 0.59 | 2.08 | 2.81 | 1.75 | 15.20 | 5.57 |
| 0131 | 1.20 | 2.86 | 5.18 | 1.99 | 21.76 | 20.48 |

0130 moves little at edges and responds almost as strongly in flat regions. The KVAE target in 0131 raises edge concentration by 6.57 percentage points and shift R² by 14.92 points. It also raises flat-region RMS by 0.79 byte. The two local FLUX.2 recipes have nearly the same spatial response, yet differ by 25 generation FID. Edge concentration helps distinguish some representation families and misses changes within them.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0124 | 298.9 | 137.50 | 84.90 | 49.78 | 0.16 | 74.55 | 0.427 | 0.352 |
| 0128 | 297.2 | 149.31 | 96.82 | 43.29 | 0.14 | 69.15 | 0.344 | 0.363 |
| 0106 | 277.2 | 123.76 | 75.27 | 56.18 | 0.14 | 79.52 | 0.543 | 0.361 |
| 0129 | 295.6 | 124.32 | 76.06 | 55.82 | 0.12 | 79.52 | 0.546 | 0.366 |
| 0123 | 309.5 | 192.31 | 136.73 | 23.59 | 0.97 | 43.97 | 0.265 | 1.114 |
| 0130 | 275.7 | 189.28 | 133.94 | 22.98 | 2.41 | 45.17 | 0.260 | 1.100 |
| 0127 | 304.7 | 170.35 | 106.91 | 32.79 | 0.96 | 65.27 | 0.583 | 0.401 |
| 0131 | 304.3 | 154.00 | 98.41 | 40.66 | 1.61 | 73.22 | 0.612 | 0.366 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

Paired KID ×1k differences for long minus short are +11.92 ± 0.86, +0.80 ± 0.56, −2.79 ± 1.13 and −8.50 ± 0.95 in table order. Class accuracy changes by −6.50, −0.36, −0.61 and +7.87 percentage points. For 0131 vs 0130 the KID difference is −35.53 ± 1.51 and class accuracy rises by 17.68 ± 0.84 points. Uncertainties are one paired SE across generated draws conditional on these weights. The unaligned WiT gains a great deal of reconstruction quality from longer training with little generation benefit. Compare the [matched durations](../../reports/vaes/ar09_vae.md#2026-12-13--matching-30-and-120-minute-training).

### Where does the extra reconstruction quality come from?

On the first 32 saved Axis v1 photographs at 1024², compare the
[windowed luma spectra](../../scripts/analysis/ar09_vae/fidelity.py)
in cycles per pixel. Use raw weights, bf16 posterior means and saved
byte decodes with no HFF. Each cell gives the ratio of output to input
power, then the correlation with the actual detail at those frequencies.

| Model | 0.250–0.375 | 0.375–0.500 |
|---|---:|---:|
| FLUX.2 full | 1.043 / 0.895 | 0.991 / 0.631 |
| 0124 | 1.033 / 0.903 | 1.044 / 0.658 |
| 0128 | 1.029 / 0.907 | 1.049 / 0.665 |
| 0106 | 1.039 / 0.902 | 1.024 / 0.660 |
| 0129 | 1.039 / 0.906 | 1.026 / 0.665 |
| 0123 | 1.064 / 0.901 | 0.621 / 0.364 |
| 0130 | 1.057 / 0.935 | 0.874 / 0.623 |
| 0127 | 1.103 / 0.896 | 0.523 / 0.315 |
| 0131 | 1.021 / 0.887 | 0.921 / 0.562 |

The highest band helps separate texture synthesis from reconstruction.
0131 recovers more high-band power than 0130, but its correlation
with the actual high-frequency detail is lower. The larger scratch
improvement at longer budgets includes more accurate detail.
See `dev/ar09_vae/images/texture/crops-flux2-0128-0129-0130-0131.png`
and the corresponding file beginning with `errors-`. All 60 displayed
crops passed the pixel replay checks.

[Full CPU grids and noise](../../reports/vaes/ar09_noise.md#update-2026-12-13--noise-after-two-hours-of-training)
show small periodic errors on scratch models. The
[linear 2× control](../../reports/vaes/ar09_steppe.md) fits 3×3 LR
neighborhoods to HR codes on 128 training crops and evaluates 128
Axis crops at 128→256. It explains 52.9% of standardized HR code
variance for FLUX.2, 39.2% for 0128, 53.1% for 0129, 58.1% for 0130
and 59.8% for 0131. The two scratch models merit a downstream test
even with weaker Imagenette generation. This control has no sampler.

Next compare higher Gram weight, a matched local KVAE conversion, a
pretrained local encoder with a new wide WiT decoder and a partial
KVAE target on the scratch WiT. Keep both the time and KL budget.
The next GPU block after those comparisons is the [matched Steppe
trial](steppe/README.md). Select the best clean roundtrip, a strong
generation model and a scratch candidate alongside FLUX.2 full.

```bash
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/fidelity.py" flux2 0124 0106 0123 0127 0128 0129 0130 0131
.venv/bin/python -I "$folder/texture.py" --models flux2 0128 0129 0130 0131 \
    --heading 'Local two-hour VAEs and FLUX.2 full'
```

### CPU test of late alignment strength on 0131

Use the [late alignment script](../../scripts/analysis/ar09_vae/late_alignment.py)
with the cached crops in the round 32 pilot. This is a small
intervention on the final 0131 weights, excluded from the timed
leaderboard. Each copy gets a fresh AdamW optimizer, peak 3e−5,
80 warmup updates and linear decay over the last half to a 1% floor.
Use float32, 1,024 updates, batch 4, 128² RGB, one teacher example
per batch and the usual L1 + 0.25 × (VGG + 0.6 × Gram) + 1e−4 × KL.
All copies use the same ordered 4,096 crops and paired posterior draws
within a seed. Discard the pilot weights.

Use the 192 other crops held out from this pilot for PSNR, VGG, Gram
and teacher MSE. These photos could have appeared in the original VAE
training. Use raw posterior means, a single decode, no sampler or HFF,
clipping only for PSNR. Last R² fits a pointwise map on 96 and scores
the last 16 KVAE directions on the remaining 96 as in the early CPU
pilot. Class accuracy is the balanced 1,280/960 Imagenette 128² probe
from [the checkpoint study](../../reports/vaes/ar09_generation.md#update-2026-12-13--latent-changes-during-two-hour-vae-training).

For the two partial losses, form the Euclidean orthogonal projector P
onto the span of the last 16 teacher projection vectors in raw KVAE
coordinates, using QR. Apply P or I−P to the raw error before taking
mean square over all 32 channels. The two loss components add to the
full raw MSE. This intervention preserves the learned channel order.
Run 0135 instead trains from the beginning with 16 explicitly assigned
targets. Decoder-only tests keep the encoder frozen. Their alignment
term would have zero gradient.

| Pilot seed 0 | PSNR dB | VGG ↓ | Gram ↓ | Teacher MSE | Last R² | Class % |
|---|---:|---:|---:|---:|---:|---:|
| 0131 at 120 min | 37.229 | 0.04497 | 0.05954 | 0.2117 | 0.6804 | 70.73 |
| Keep 0.10 | 37.309 | 0.04527 | 0.05613 | 0.1983 | 0.6808 | 70.21 |
| Lower to 0.02 | 37.461 | 0.04438 | 0.05502 | 0.2126 | 0.6591 | 70.00 |
| Remove | 37.540 | 0.04388 | 0.05430 | 0.2493 | 0.6205 | 67.81 |
| P at 0.10 | 37.350 | 0.04508 | 0.05580 | 0.2029 | 0.6801 | 70.21 |
| I−P at 0.10 | 37.448 | 0.04449 | 0.05515 | 0.2168 | 0.6490 | 70.00 |
| Decoder only | 37.320 | 0.04510 | 0.05555 | 0.2117 | 0.6804 | 70.73 |
| Decoder only, Gram 2.4 | 37.225 | 0.04583 | 0.05459 | 0.2117 | 0.6804 | 70.73 |

Weakening the loss to 0.02 gains 0.153 ± 0.004 dB against the matched
0.10 control. Removing it gains 0.232 ± 0.005 dB. The corresponding
accuracy changes are −0.21 ± 0.53 and −2.40 ± 0.87 percentage points.
The ± values are paired standard errors across images. Freezing the
encoder and increasing the Gram coefficient reduces the Gram
distance but worsens both PSNR and VGG. All 960 class predictions stay
unchanged when the encoder is frozen. Compare the three main
conditions on a second shuffle with new posterior noise.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=7 MKL_NUM_THREADS=7
export TORCH_HOME="$PWD/models/torch"
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/subspace_pilot.py" prepare
modes=(raw weak none last complement decoder texture)
.venv/bin/python -I "$folder/late_alignment.py" "${modes[@]}"
.venv/bin/python -I "$folder/late_alignment.py" --report-only "${modes[@]}"
.venv/bin/python -I "$folder/late_alignment.py" --seed 1 raw weak none
```

### Decoder-only robustness study

The [CPU comparison](../../reports/vaes/ar09_noise.md#update-2026-12-13--can-decoder-training-reduce-eight-pixel-steps)
uses 512 steps, 2,048 new 128² crops and identical generated codes
from each frozen five-minute DiT. Penalizing the strongest phases of
the response to a 15% perturbation cuts the smooth-region jump rate
at eight-pixel boundaries from 5.22% to 3.65% on 0130 and from 3.71%
to 1.92% on 0131. The control at four-pixel midpoints also improves.
The cost in clean PSNR against the ordinary decoder tune is 0.08 and
0.16 dB. The generated images show weaker gradients at boundaries
than midpoints when all areas are counted. The ordinary jitter
baseline has little effect on periodicity. Neither the saved VAE
checkpoints nor their scores include any pilot tuning.

### Repeat of the late teacher schedule

Rerun the three main conditions from 0131 with pilot seed 1. This
changes crop order and posterior draws, keeping the same 4,096 crops
and the starting weights. Adding the 0.02 teacher term instead of
0.10 again gains 0.153 ± 0.003 dB. The change in class accuracy is
−0.63 ± 0.53 points. Removing the term gains 0.234 ± 0.005 dB at a
cost of 2.50 ± 0.82 points. The signs match pilot seed 0. This test
does not replicate the pretraining seed or measure generation FID.

Also see the [bound on latent smoothness](../../reports/vaes/ar09_generation.md#update-2026-12-13--can-linear-channel-mixing-make-the-latent-grid-smoother).
Even allowing a singular linear channel map, 0130 cannot simultaneously
match FLUX.2's spatial smoothness and effective rank on the DiT inputs.
0131 can attain both.

### Repeat with the smooth regions held fixed

The [weaker loss](../../reports/vaes/ar09_noise.md#update-2026-12-13--weaker-penalty-fixed-masks-and-1024²-transfer)
uses 10% of the starting decoder gradient norm. Holding the measurement
sites constant, the rate of color steps across all eight positions
drops from 3.68 to 3.26% in 0130 and from 2.32 to 2.11% in 0131.
On eight full-resolution photos the 10% noise gradient ratio goes
from 1.134 to 1.061 and 1.054 to 1.008 with clean PSNR costs of
0.038 and 0.054 dB. Check the combined loss with the teacher schedule.

## Round 34 — Axis v1 1k, 120 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0132 | 0128 | Gram ×9.6 | 0.2487 | 0.2347 | 38.113 | 0.0003321 | 1.351 | 32.62 / 72.88 | 68096 | 84.05 |
| 0133 | 0089 | Gram ×2.4, 120 min | 0.3076 | 0.2311 | 38.268 | 0.0003188 | 1.345 | 32.32 / 87.29 | 46960 | 85.57 |
| 0134 | 0104 | Local FLUX.2 + WiT | 0.6663 | 0.4613 | 36.932 | 0.0004005 | 1.589 | 32.20 / 6.51 | 116008 | 44.56 |
| 0135 | 0131 | KVAE last 16 | 0.6057 | 0.2203 | 36.758 | 0.0004275 | 1.575 | 5.43 / 6.62 | 56768 | 18.44 |

All four use seed 0 on screened 256² 4KLSDB crops, posterior
sampling and KL weight 0.0001. No GAN or DCT. 0132 changes only the
Gram coefficient from 4.8 to 9.6 inside the quarter-weight VGG loss.
The −0.0061 patch_fid change costs 0.258 ± 0.002 dB on paired Axis
photos. ΔE00 worsens on 970 photos. Check sensitivity to the image
sample before recommending 9.6 for another run.

0133 uses the faster local KVAE pair with a 0.02 penalty on the
difference from the raw KVAE mean. Compare 0129 for the same
two-hour recipe using FLUX.2 initialization and teacher. 0133
gives up 0.0147 patch_fid and 0.043 ± 0.006 dB. It improves ΔE00
on 786 images. 0134 combines the localized FLUX.2 encoder from
0104 with a fresh 0123 WiT decoder. Use peak LR 5e−6 and 160
updates of warmup for the encoder, 3e−4 and 400 for the decoder.
Keep 0104's 0.02 raw mean supervision, batch four and Gram 0.6.
The hybrid takes 38.71 ms per roundtrip and scores 0.6663.
Against 0129 the hybrid loses 1.380 ± 0.022 dB. That comparison
also changes Gram weight, the number of updates and initialization.

0135 repeats 0131, changing the teacher target on four of sixteen
examples. Match only the first sixteen student channels to the
[sixteen whitened directions](instruction.md) least predictable
from same-cell RGB. The supervised mean is over these sixteen
channels, with weight 0.1. The patch_fid gain of 0.0260 comes with a
0.131 ± 0.006 dB loss and worse short generation FID. The new target
changes both scale and which directions receive gradients. Treat this
as one recipe comparison. All paired uncertainties here are standard
errors across photos with weights fixed.

Opposite-edge checks passed for all four models. [White noise at 10%](../../reports/vaes/ar09_noise.md#setup) on 24 images, 1024², pooled color p99 for channel-scaled noise. G2 and G10 are the [boundary ratios](../../reports/vaes/ar09_noise.md#periodic-seams) at 2% and 10% per-channel noise. P10 is the 10% gradient phase max / min. Same 48/16 linear probe as round 5.

| Model | Shared dB | Channel dB | Residual dB | p99 ΔE00 | G2 | G10 | P10 | Scale ratio | Rank | Cosine | R² | White R² | Shift 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 40.19 | 39.91 | 42.87 | 1.17 | 1.00 | 1.00 | 1.02 | 1.30 | 20.96 | 0.686 | 0.606 | 0.490 | 0.419 |
| 0132 | 41.93 | 40.45 | 43.73 | 1.28 | 1.00 | 1.00 | 1.02 | 1.83 | 24.62 | 0.514 | 0.429 | 0.349 | 0.608 |
| 0133 | 40.48 | 39.48 | 43.70 | 1.42 | 1.00 | 1.00 | 1.03 | 1.46 | 21.06 | 0.675 | 0.596 | 0.479 | 0.446 |
| 0134 | 40.95 | 40.03 | 43.64 | 1.42 | 1.01 | 1.01 | 1.02 | 1.37 | 21.19 | 0.642 | 0.566 | 0.462 | 0.476 |
| 0135 | 41.74 | 40.03 | 44.34 | 1.13 | 1.07 | 1.11 | 1.13 | 2.19 | 16.10 | 0.673 | 0.676 | 0.514 | 0.478 |

The local conversions and the hybrid stay close to unity at 2% and 10% noise. 0135 has G10 1.107 vs 1.128 in 0130. The checks use each model’s measured channel scales. Inspect the CPU close-ups in `dev/ar09_vae/images/round34-detail.png` and `round34-errors-8x.png`.

[Edge response](../../reports/vaes/ar09_noise.md#why-flux2-errors-concentrate-at-edges) with 10% per-channel noise, CPU float32, 24 crops at 256². Posterior is median predicted σ as a percentage of channel std. Flat, edge and gray are RGB RMS in byte units. Shift is the fractional reduction in edge error after adding gradients to local color and contrast predictors.

| Model | Posterior % | Flat | Edge | Gray | Edge energy % | Shift % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 23.15 | 1.82 | 4.93 | 0.36 | 33.82 | 28.18 |
| 0132 | 1.95 | 1.87 | 4.73 | 0.91 | 31.72 | 29.38 |
| 0133 | 1.32 | 2.08 | 5.28 | 1.04 | 32.85 | 31.05 |
| 0134 | 1.55 | 2.18 | 4.68 | 1.47 | 26.22 | 26.51 |
| 0135 | 1.03 | 2.34 | 4.00 | 1.69 | 19.93 | 13.05 |

The hybrid places 26.2% of the response energy at edges, intermediate between the local pretrained pairs at 31.7–32.9% and the partially supervised scratch student at 19.9%. Flat-field RMS rises from 0.91 on 0132 to 1.47 on 0134 and 1.69 on 0135. At a fixed noise fraction these comparisons still change both encoder and decoder.

### Short DiT evaluation

[Imagenette 128²](learnability/README.md#five-minute-evaluation-in-later-vae-rounds), 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999, 3,925 generations per VAE. Uniform 24-step Euler, no guidance or HFF. Jump is the excess rate of smooth color steps at multiples of eight, in percentage points. Reference is the first point of the original 30-minute FLUX.2 curve. Training times exclude coding and sampling.

| VAE | Seconds | Generation FID ↓ | KID ×1k ↓ | Class % | Jump pp | Ridge % | Adjacent | Beyond 3σ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 300.2 | 116.52 | 69.19 | 61.58 | — | 81.30 | 0.537 | 0.386 |
| 0128 | 297.2 | 149.31 | 96.82 | 43.29 | 0.14 | 69.15 | 0.344 | 0.363 |
| 0132 | 296.5 | 146.33 | 93.07 | 45.30 | 0.15 | 70.55 | 0.357 | 0.362 |
| 0129 | 295.6 | 124.32 | 76.06 | 55.82 | 0.12 | 79.52 | 0.546 | 0.366 |
| 0133 | 301.8 | 122.35 | 75.50 | 58.14 | 0.24 | 82.65 | 0.588 | 0.388 |
| 0134 | 276.6 | 143.82 | 90.61 | 47.85 | 0.16 | 78.96 | 0.550 | 0.381 |
| 0131 | 304.3 | 154.00 | 98.41 | 40.66 | 1.61 | 73.22 | 0.612 | 0.366 |
| 0135 | 307.2 | 158.25 | 102.66 | 37.63 | 1.47 | 70.06 | 0.538 | 0.543 |

Ridge uses frozen channel means and standard deviations for ten-way classification. Adjacent is the mean product of neighboring standardized latents. Tail frequency and adjacent correlation include all four training views.

0133 has the best generation FID among these eight two-hour runs. Versus 0129 its class accuracy increases by 2.32 ± 0.97 percentage points while its KID ×1k difference is −0.56 ± 1.46. Against 0131 the partial targets in 0135 cost 3.03 ± 0.93 class points and 4.25 ± 1.49 in KID ×1k. The hybrid 0134 still generates smooth regions with only 0.16 points of excess color steps despite using the same WiT decoder architecture as 0130 and 0131. These are sample-level errors with one trained DiT per candidate.

### Round 34 follow-up and selection for 2× upscaling

The [CPU trajectory comparison](../../reports/vaes/ar09_generation.md#update-2026-12-13--what-stayed-in-the-code-through-round-34)
shows a loss of 7.29 ± 1.13 points on the 960-photo class probe
from 30 to 120 minutes in 0132. It gains 0.29 dB on the same
16 training crops. With raw teacher supervision 0133 and 0134
stay within one point of their 30-minute class probe. 0135
improves agreement with the half of KVAE used in the loss
while losing agreement with the other half. Its generation FID
trails 0131.

In the [CPU crossed test](../../reports/vaes/ar09_noise.md#update-2026-12-13--which-half-loses-eight-pixel-stripes),
raw FLUX.2 posterior means decoded with 0134 restore 67.52% of
the contrast of an eight-pixel sinusoid. FLUX.2's own decoder
recovers 0.15%. With the 0134 encoder the corresponding numbers
are 92.01% and −0.01%. The swap creates substantial color shifts
on RGB photos. This gives direct evidence that a learned decoder
can recover a pattern stored in the encoder despite almost total
suppression in the original roundtrip. Also repeat the noise grid
for Axis 0350 with all four runs in CPU fp32. See
`dev/ar09_vae/images/long34-channel-detail.png` and
`dev/ar09_vae/images/crossed-stripes.png`.

### Matched Steppe 2× experiment

Use the [AR03 0016 protocol](steppe/README.md) with one independent
47.565M model per card. Take released FLUX.2 for reference, 0132
for the lowest 120-minute patch_fid, 0133 for the best short
generation FID among two-hour students and 0130 for the best
scratch reconstruction. Use 20,000 clean 4KLSDB 512→1024 pairs
without known Axis matches and all 1,000 canonical test pairs.
The FLUX.2 posterior means reproduce both Axis reference caches
exactly. Raw Steppe weights, two training hours and identical data
and noise draws. Use the same Axis protocol and 30 Euler steps
with shift 2, temperature 1, seed zero, no HFF.

The [linear comparison](../../reports/vaes/ar09_steppe.md#2026-12-13--full-frame-linear-controls-and-common-targets)
on 128 training and 128 Axis photos shows that the low-resolution
0130 codes allow a direct linear fit to HR RGB at 28.29 dB versus
19.34 dB from FLUX.2. The 0130 HR codes also have a strong linear fit
from the same encoder (R² 0.645). Directly using the top 32 RGB
patch principal components at low resolution gives R² 0.641 on
this same target. The analogous FLUX.2 comparison is 0.577 vs
0.102. Measure both downstream performance and sensitivity to
actual prediction errors before choosing a representation.

### Late 0131 training and noise sensitivity

In parallel with Steppe, continue 0131 six ways on CPU. Keep encoder
and decoder trainable, the same KL, the same 4,096 crops and the same
random draws. See the [128-photo native evaluation](../../reports/vaes/ar09_vae.md#2026-12-13--transferring-late-changes-to-1024²-photos).
Weakening the teacher from 0.10 to 0.02 improves native PSNR by
0.170 ± 0.004 dB. Increasing Gram to 2.4 late improves KID ×1M by
15.32 ± 2.73, while costing 0.177 ± 0.004 dB. Treat both as
candidates for schedules on a scratch VAE.

The [decoder penalty](../../reports/vaes/ar09_noise.md#update-2026-12-13--a-drop-in-color-steps-can-come-from-blur)
reduces the boundary excess on the old 0131 DiT codes but also
reduces detail across all positions. At teacher 0.02, Gram 0.6,
it leaves only 10.8% of the power of the matched continuation at
3/8–1/2 cycle per pixel on old codes. With new encodes of 640
real photos the corresponding fraction is 88.8%. Test weaker
weights and a normalization whose gradient is orthogonal to
uniform scaling of the perturbation response. Use fresh DiTs to
check the outcome with a generator trained for each encoder.

### Steppe training complete

All four models reached the same 30,720 updates, 122,880 pairs in
7,200.052 seconds. Verified the full controls dictionaries match.
The [30-minute CPU preview](../../reports/vaes/ar09_steppe.md#2026-12-13--selected-photographs-after-30-minutes)
on eight selected Axis photos shows high PSNR from scratch 0130
but an excess of 0.460 percentage points of color jumps at 8-pixel
boundaries with HR masks, versus −0.043 for FLUX.2. The uncoded
bicubic control on all 1,000 photos only recovers 1.87% of the
power in the finest frequency band at 33.97 dB. Check the full
GPU benchmark before drawing conclusions on learned upscaling.

### Steppe and continuation diagnostics

In the [matched experiment](../../reports/vaes/ar09_noise.md#update-2026-12-13--relative-normalization-and-a-matched-frozen-encoder),
relative normalization keeps the penalty value and removes the
gradient in the uniform scaling direction. At weight 17.56 with
the encoder frozen, it reduces excess on the 640 fixed codes
from 1.634 to 0.588 points while retaining 99.3% of highest-band
power on these codes and 98.5% on real validation roundtrips.
The original penalty retains 83.4% and 82.2%. With joint updates
and teacher weight 0.02, the relative loss reduces excess to
0.222 but raises the overall step rate by 0.159 points. Continue
with the standard Axis evaluation, generation from retrained
DiTs, and a separate matched test of the frozen-encoder variants
with the exact original DiT.

### Steppe 2× benchmark complete

On [Axis v1 1k](../../reports/vaes/ar09_steppe.md#2026-12-13--steppe-2-on-axis-v1-1k)
with matching VAEs, raw Steppe weights, Euler 30, shift 2, T1,
seed 0, no HFF, 0133 leads with 1.9906 patch_fid. 0132 gives
2.0135 and FLUX.2 full 2.2439. The 0133 lead over 0132 is
0.0229 with delete-group SE 0.0184. Use 0133 as the balanced
reference for now. Training replication is still needed.

Despite 30.973 dB and the best whole-image FID of 0.8425, 0130
gives 4.2246 patch_fid, and its KID shortfall grows in higher HFF
groups. At matched 0.1 latent RMS, white errors on 0130 put 16.4%
of their RGB energy at edges, but real Steppe errors put 41.4%
there. Gaussian noise is only one part of a learnability test.
The frozen VAE's ability to reconstruct, the training loss of
the generator and the two scales of FID give different rankings.

### Extra training on 0131, full Axis v1 1k

All [full-set continuation results](../../reports/vaes/ar09_vae.md#2026-12-13--late-changes-on-the-full-axis-1k-benchmark)
are diagnostics at 120 minutes plus 1,024 CPU steps. Replaying
0130 and 0131 reproduced all original metrics and every PSNR.
The matched reduction of the KVAE teacher from 0.10 to 0.02
improved patch_fid from 0.64253 to 0.61275 and PSNR by 0.186 dB,
winning on 998 photos. With this weaker teacher, increasing Gram
from 0.6 to 2.4 improved patch_fid to 0.58125 and lost 0.160 dB.
At Gram 0.6 the relative noise penalty cost 0.00352 ± 0.00141
patch_fid compared with 0.03986 ± 0.00546 for the original peaks
loss. Both the unpenalized and relative treatments retained 83.9%
of highest-band luma power. The peaks loss left 71.5%.

Use [0133 as the current pretrained reference](../../reports/vaes/ar09_vae.md#2026-12-13--choosing-a-reference-for-a-larger-pretrain)
to test scratch recipes. The late objective changes are candidates
for timed scratch training. The 1k data do not establish how much
of the gain transfers to a larger model or longer training.

### New and frozen DiTs on the extended models

The [retrained DiTs](../../reports/vaes/ar09_generation.md#update-2026-12-13--can-the-revised-loss-keep-fine-detail-with-a-new-dit)
give 155.46 FID for lateWeak, 159.33 with the original penalty,
156.02 with the relative version, and 155.79 with stronger texture.
Against lateWeak the relative penalty cuts excess from 1.575 to
0.619 points and retains 98.4% of peak-band power. With an exactly
frozen 0131 encoder and original DiT, this loss changes the excess
from 1.626 to 0.280 points, with 99.2% power retained. Test the
relative loss and late Gram changes on 0130 and during training
from scratch. All results are additional diagnostic fits.

### Paired reconstruction checks on the two-hour models

[Full replay and curves](../../reports/vaes/ar09_vae.md#2026-12-13--how-close-are-the-two-hour-results)
confirm that 0132 beats 0128 by 0.00608 ± 0.00115 patch_fid even
though the 128-photo subset ranks them the other way. Stronger Gram
costs 0.259 dB and lowers finest-band correlation from 0.743 to
0.730. The KVAE subspace target in 0135 improves patch_fid over 0131
by 0.02595 ± 0.00416 but also loses correlation. Both comparisons
held up in all 20 paired deletions. The local 0133 student improved
by 0.006 patch_fid on the subset in the final half-hour, versus
0.762 for 0135 and 0.835 for 0134. Check the custom models over a
longer horizon before deciding their production potential.

### Pointwise transforms on 0130 and 0131

The [equal-covariance DiTs](../../reports/vaes/ar09_generation.md#2026-12-13--change-spatial-emphasis-at-fixed-channel-covariance)
favor smooth over rough emphasis by 14.41 and 9.30 FID. The same
VAE and marginal covariance give materially different generation
quality. Neither weighting beats native. Retain the original
standardization. The [frozen decoder intervention](../../reports/vaes/ar09_noise.md#2026-12-13--can-the-relative-penalty-transfer-to-0130)
on 0130 reduces the excess by 1.20 points on the 640-draw test.
Recheck on the original DiT predictions and measured Steppe outputs.

### Fix the generator predictions and change only the 0130 decoder

[128 fixed Steppe predictions](../../reports/vaes/ar09_steppe.md#2026-12-13--fixed-steppe-outputs-and-a-different-decoder)
and the [3,925 DiT generations](../../reports/vaes/ar09_generation.md#2026-12-13--original-0130-dit-with-alternate-decoders)
show 74% and 50% reductions in excess color steps with the relative
penalty. Both keep finest-band power within 0.4% of matched updates.
Steppe subset patch FID changes from 16.244 to 16.228. The same
subset gives 11.676 on FLUX.2. The grid reduction alone is inadequate
to close the downstream gap. Test late teacher weakening, texture
strengthening and the relative penalty in the 30-minute scratch budget.

### Class signal at different noise levels

[Noised latent classification](../../reports/vaes/ar09_generation.md#2026-12-13--can-a-classifier-read-the-code-after-diffusion-noise)
at t = 0.75 gives 70.76% for FLUX.2, 73.99% for 0133 and
32.35% for 0130. The global KVAE teacher in 0131 raises the
scratch score to 62.41%. The equal-covariance smooth weighting
preserves more class information than rough weighting on both
scratch models. The stronger noisy classification on 0133 cannot
resolve its five-minute DiT deficit to FLUX.2. Test the four
Steppe finalists on the same 30-minute generation budget.

## Round 35 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0136 | 0123 | Gram 0.6 → 2.4 late | 0.6762 | 0.1996 | 35.991 | 0.0005094 | 1.657 | 5.34 / 6.54 | 18120 | 18.44 |
| 0137 | 0127 | KVAE 0.10 → 0.02 | 0.8453 | 0.2439 | 36.454 | 0.0004481 | 1.595 | 5.45 / 7.46 | 14432 | 18.44 |
| 0138 | 0137 | Also Gram 0.6 → 2.4 | 0.7688 | 0.3178 | 35.949 | 0.0005034 | 1.691 | 5.35 / 6.52 | 15976 | 18.44 |
| 0139 | 0137 | Relative decoder penalty | 0.8635 | 0.2462 | 36.392 | 0.0004538 | 1.603 | 5.46 / 7.12 | 13392 | 18.44 |

[Late schedules](../../reports/vaes/ar09_vae.md#2026-12-13--transferring-late-schedules-to-scratch-training) use 18.44M WiT, seed zero, screened 4KLSDB 256², batch 16 and KL 1e−4. All four train from scratch. Reduce KVAE raw target weight on the first four items from minutes 12 to 24. The optional Gram or relative peak penalty ramps from minutes 18 to 24. The relative loss acts on the decoder only. Each change has a different update count at fixed time. Paired PSNR gains for 0137 over 0127 average 0.396 ± 0.005 dB over images. Stronger late texture matching also lowers patch_fid in 0138 but costs 0.506 dB despite completing 1,544 more updates than 0137. Neither texture comparison improves PSNR on any of the 1,000 photos. Treat the 0136 vs 0123 patch_fid difference as a tie pending replication.

All four opposite-edge checks passed per VAE. **White** is PSNR of
a perturbed decode against clean, 10% channel-scaled noise on 24
4KLSDB 1024² images, posterior means, no HFF. **G10** divides RMS
gradient across 8-pixel boundaries by that across interior positions.
**Spread** is the ratio of the maximum and minimum across all eight
phases. **Jump** is the excess rate of smooth color steps at multiples
of eight in generated images, in percentage points.

For [generation](learnability/README.md), use a fresh DiT per
VAE, Imagenette 128², 15,136 updates of 192 samples, EMA 0.999,
3,925 generations, 24 uniform Euler steps, no guidance or HFF.
All six WiT runs share initial DiT weights and matched draws with
the FLUX.2 control.

| Model | White dB | G10 | Spread | Generation FID | KID ×1k | Class % | Jump pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 39.91 | 0.995 | 1.022 | 116.52 | 69.19 | 61.58 | 0.20 |
| 0123 | 42.32 | 0.930 | 1.267 | 192.31 | 136.73 | 23.59 | 0.97 |
| 0127 | 38.57 | 1.005 | 1.083 | 170.35 | 106.91 | 32.79 | 0.96 |
| 0136 | 42.14 | 0.901 | 1.291 | 194.53 | 137.59 | 23.46 | 0.72 |
| 0137 | 38.74 | 1.054 | 1.130 | 176.00 | 114.61 | 30.45 | 0.90 |
| 0138 | 38.94 | 1.038 | 1.165 | 178.65 | 116.72 | 30.90 | 0.90 |
| 0139 | 38.80 | 0.996 | 1.016 | 176.45 | 114.94 | 29.55 | 0.42 |

Weakening the teacher helps reconstruction but loses some generation
quality. Against 0127 the KID ×1k change for 0137 is +7.70 ± 0.79,
with class accuracy −2.34 ± 0.64 points, conditional on these trained
models. The relative penalty in 0139 cuts generated step excess by 53%
vs 0137. FID changes by +0.45. Compare the CPU noise grid
`dev/ar09_vae/images/round35-errors-8x.png` and the matched generations
`dev/ar09_vae/images/dit-5min/0127-0136-0137-0138-0139.png`.

Two [CPU checks](../../reports/vaes/ar09_generation.md#2026-12-13--can-a-noisy-class-probe-screen-candidates)
finished with this round. Under the 75% diffusion interpolation,
class readout ranks 70 of 72 scratch-WiT pairs separated by at least
five generation FID points correctly. Across all 72 screened short
runs through 0127 the clean readout does better. Training on a mix
of 0133 teacher and student codes improves early PSNR in one short
CPU pilot. The ordering is unstable and the test does not establish a
learnability gain. No new round was launched.

## Final recipe and open questions

**Paused on December 13 at the user's request after 35 rounds and 140 VAE runs.**
For a product that needs reconstruction, generation and upscaling,
use [0133](runs/run_0133.py) as the current reference. Use
[0132](runs/run_0132.py) to measure the cost of prioritizing
reconstruction. The evidence supports a two-hour local fine-tune.
The large scratch pretrain is still an open design question.

### Results at the stop

VAE patch_fid uses raw weights, Axis v1 1k 1024², posterior means
and no HFF. The generation column uses a fresh 21.925M conditional
DiT on Imagenette 128², 15,136 updates, EMA 0.999 and 3,925
generations with 24 uniform Euler steps, no guidance or HFF.
Steppe patch_fid uses independent 47.57M 2× models, matched 30,720
updates in two hours, raw weights, Axis v1 1k 512² → 1024², Euler
30, shift 2, temperature 1, seed 0, no HFF. Lower is better in
all three columns. Each column has its own reference.

| VAE | VAE training | Roundtrip patch_fid | DiT FID | Steppe patch_fid |
|---|---|---:|---:|---:|
| FLUX.2 full, released | reference | 0.7150 | **116.52** | 2.2439 |
| 0124 local FLUX.2 | 30 min | **0.2675** | 137.50 | — |
| 0132 local FLUX.2 | 120 min | **0.2487** | 146.33 | 2.0135 |
| 0133 local KVAE | 120 min | 0.3076 | 122.35 | **1.9906** |
| 0130 scratch WiT | 120 min | 0.4206 | 189.28 | 4.2246 |
| 0131 scratch WiT with KVAE supervision | 120 min | 0.6316 | 154.00 | — |

The two pretrained localizations both improve Steppe patch_fid by
over 10% relative to released FLUX.2. The difference between them
is small at −0.0229 ± 0.0184 for 0133 minus 0132, with a paired
image-group jackknife and a single training seed. The DiT gives
a clearer reason to prefer 0133 for general use. FLUX.2 still leads
these finalists on the five-minute DiT. A 30-minute DiT on this
specific quartet was deferred when the user stopped the search.
The earlier full-length comparison used different VAEs.

### Reference training recipe

1. Initialize both encoder and decoder from KVAE-2D-3.0. Use the
   85.57M local conversion, RGB, stride eight and 32 channels.
   Replace 52 GroupNorm layers with trainable per-channel affine
   maps calibrated on 16 training crops. Use local 8×8 bottleneck
   attention with fixed window phase, zero convolution padding and
   the existing latent modulation. Keep the inference graph free
   of global operations. See [tile support](../../reports/vaes/ar09_vae.md#local-support).
2. Use 49,691 cached 4KLSDB rows at 1024² with seven overlapping
   rows excluded. Take random 256² crops. Single 5090 batch four,
   AdamW, LR 5e−6, β = (0.9, 0.99), weight decay 0.01, gradient
   clipping at 1. Warm up 160 steps, hold through half time,
   then decay linearly to 1% of the peak. 0133 made 46,960
   updates in two hours.
3. Train with sampled codes and RGB in [−1,1]. Minimize L1 +
   0.25 × (VGG LPIPS + 2.4 × normalized Gram discrepancy on the
   first three VGG levels) + 1e−4 × mean KL + 0.02 × MSE to the
   frozen original KVAE encoder's raw posterior means on every
   crop. Only the local student supplies decoder inputs. Use means
   at evaluation. Estimate latent normalization separately on
   training data for each downstream model.
4. Keep a separate reconstruction comparison. The fastest route
   to low patch_fid in this search used pretrained local FLUX.2
   with the full decoder and no teacher. The best observed Gram
   coefficients were 4.8 at 30 minutes and 9.6 at two hours.
   At two hours 4.8 retained more texture correlated with the
   source, losing 0.0061 patch_fid and gaining 0.259 dB in PSNR.

### What transfers to a scratch model

Use 0130 as the speed and reconstruction control. Its 18.44M
pyramid uses widths 96, 192 and 384, local convolution blocks,
and four shifted-window blocks in each bottleneck. Use batch 16,
LR 3e−4 and Gram 0.6. The 11.82 ms roundtrip at 1024² is about
ten times faster than 0133. The 0130 downstream model has the
best Steppe PSNR at 30.97 dB and the worst patch_fid. Matching a
teacher can help generation, at a cost in reconstruction.
The strongest scratch 30-minute patch_fid was 0.6762 for 0136,
essentially tied with 0123 until replicated.

Omit the GAN and hard-grid DCT shortcut in the starting recipe.
A critic was unnecessary in the strong controls. Hard-grid DCT
introduces seams under small perturbations. Removing most of the
eight-pixel excess from fixed scratch Steppe outputs barely changed
their patch_fid. Noise response is useful for detecting failures
but cannot settle learnability. Use the actual downstream tasks.

**Unresolved before a large scratch pretrain.** Test whether a milder
teacher decay can retain the generation gains of 0127 over
two hours or longer. Compare a compact student trained with a
local teacher to the original KVAE teacher. Replicate the
downstream runs, test broader generation data and calibrate any
changes to batch size or schedule. The results here cover at most
two hours of VAE training per run.

[Reconstruction and training details](../../reports/vaes/ar09_vae.md) ·
[Noise](../../reports/vaes/ar09_noise.md) ·
[Generation](../../reports/vaes/ar09_generation.md) ·
[Steppe](../../reports/vaes/ar09_steppe.md) ·
[Worst cases](../../reports/vaes/ar09_worst.md)

All research weights stayed local. No production training, export
or R2 upload was performed.

## Round 36 — Axis v1 1k, 30 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0140 | KVAE-2D-3.0 | Released encoder frozen + 10M WiT | 3.1041 | 8.6048 | 29.665 | 0.0014128 | 3.774 | 75.47 / 8.51 | 24072 | 44.90 |
| 0141 | 0133 | Local encoder frozen + 10M WiT | 0.9312 | 0.9731 | 35.333 | 0.0005544 | 1.798 | 32.30 / 6.58 | 23496 | 44.90 |
| 0142 | 0140 | 30M WiT decoder | 2.5816 | 6.9796 | 30.108 | 0.0012914 | 3.589 | 72.97 / 15.25 | 17040 | 64.75 |
| 0143 | 0141 | 30M WiT decoder | 0.9808 | 1.0569 | 35.218 | 0.0005679 | 1.827 | 32.70 / 15.10 | 15304 | 64.75 |

2026-12-13. The owner allowed a global encoder in this comparison. The four WiT decoders remain strictly local. The original 0133 pair takes 32.32 / 87.29 ms and scores 0.3076 patch_fid. The released KVAE pair takes 74.81 / 204.21 ms and scores 1.7010. All rows use Axis v1 1k 1024², raw weights, posterior means, bf16 and no HFF. Timings are batch one on RTX 5090. Decoder training uses cached full-image means from the first 8,192 distinct 4KLSDB RGB images with random 256² crops, batch 16 and the same L1, VGG, Gram 0.6 and KL 1e−4. KL is constant for a frozen encoder. No teacher, GAN, DCT or noise. The initial weights within size, first RGB batch, and first latent batch within parent matched by hash. Each run finished within half a second of 1,800 seconds. The 0133 encoder already received two hours of joint training.

All 112 encoder state tensors per checkpoint matched the original.
On the 24 held-out 4KLSDB images, the 10M decoder on 0133 gained
1.44 dB over the final ten minutes and reached 34.10 dB. The 30M
decoder reached 33.99 dB. The released encoder yielded 30.19 and
30.49 dB. All four passed the decoder locality checks, with
192 or 320 pixels of aligned context for a 256² core. At 10%
per-channel white noise the 0141 error gradient ratio at the 8-pixel
boundary is 1.042, against 1.004 for 0133 and 1.025 for 0143.

Replaying the raw 120-minute 0133 Steppe weights on Axis 1k
512² → 1024², Euler 30, shift 2, temperature 1, seed 0, no HFF,
matched the two latent errors on every photo and all 158 saved
codes exactly. Patch_fid with 0133, 0141 and 0143 was 1.9906,
2.7678 and 2.8250. Fine luma power relative to the original
was 1.011, 0.674 and 0.666. The five-minute Imagenette 128² DiT
under that same encoder yielded 122.35, 134.89 and 134.44 FID
on identical draws. Released KVAE, 0140 and 0142 yielded 108.88,
130.39 and 128.62, and with the 30-minute DiT 67.39, 91.15
and 88.93. All use EMA 0.999, 3,925 generations, 24 uniform Euler
steps, no guidance or HFF.

The owner suggested checking GroupNorm and a small encoder update.
In the 12-image CPU border test, fixing the released encoder's
normalization statistics to the original photo reduced the 0140
central output change from 4.17 to 1.35 RGB levels. Fixing only
attention keys and values increased it to 4.72. Fixing both gave
0.002. Normalization therefore explains much of the tested
context sensitivity, with a contribution from attention.

A separate paired 256-update continuation used one complete
1024² image and four 256² decoder crops per step. On Axis 1k
the 0140 decoder alone at 5e−5 yielded 3.2375 patch_fid. Also
tuning the encoder at 5e−6 gave 3.0470. The same interventions
on 0141 gave 1.0071 and 0.9725. The unchanged 0141 is still the
best fast candidate in this test. Joint tuning changed codes,
so its downstream learnability has not been measured.

### Round 36 decision

Keep 0133 for quality and 0141 as the low-latency starting point.
The next test would be longer decoder training against 0133 and
gradual normalization adaptation of the released encoder as a
separate arm. See the [full report](../../reports/vaes/ar09_frozen_decoders.md)
for exact controls, paired effects, tiling and limitations. The
follow-up is paused. All research weights remain local.

## Round 37 — Axis v1 1k, 60 minutes

| Run | Parent | Change | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | enc / dec ms | steps | M params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0144 | 0141 | Frozen continuation | 0.7135 | 0.7609 | 35.783 | 0.0005146 | 1.747 | 31.71 / 6.52 | 31976 | 44.90 |
| 0145 | 0144 | Gradual unfreezing | 0.6596 | 0.6891 | 35.923 | 0.0004998 | 1.731 | 32.12 / 6.86 | 31976 | 44.90 |
| 0146 | 0145 | Matched Gaussian inputs | 0.6553 | 0.6768 | 35.916 | 0.0005014 | 1.723 | 31.46 / 6.62 | 31976 | 44.90 |
| 0147 | 0145 | Four-step Steppe inputs | 0.6701 | 0.6935 | 35.891 | 0.0005036 | 1.737 | 32.47 / 6.78 | 31976 | 44.90 |

**2026-12-13.** The owner requested four parallel one-hour
continuations of the local 0133 encoder and 0141 WiT decoder.
All four started from the identical 0141 VAE checkpoint including
the decoder. The parent column names the experimental comparison.
Each used a fresh AdamW optimizer. These runs are separate from
the joint 30- and 120-minute leaderboards. The table uses raw bf16
weights, posterior means, no HFF, 1024² RGB and 16 native patches per
image. FLUX.2 full scores 0.7150 patch_fid and 36.57 dB, local 0133
0.3076 and 38.27 dB, and the 0141 starting pair 0.9312 and 35.33 dB.

Each training batch mixed eight current encodings, four original
0133 full-photo encodings and four teacher examples from 4,096
4KLSDB photographs. The last four targets came from the original
decoder on clean, white-noise or four-step denoised codes. The
noise arms matched RMS by photo and channel. Each continuation
used 511,616 aligned 256² crops. All four clocks stopped at
3,600.79 s. At 1,200.77 s the two clean arms matched exactly
after 12,008 steps. The tuned runs released the last encoder blocks
there, then the rest at 2,400.04 s and 23,528 steps. KL was 1e−4
and the standardized mean anchor was 0.02. See the
[protocol](instruction.md#continuing-the-0133-encoder-and-0141-wit-decoder).

### Reconstruction, generation and transfer

0144 gained 0.450 dB on average over 0141, with all 1,000 images
improved. Gradual release added 0.140 dB on average and improved
999. The 0.0043 patch_fid difference between 0145 and 0146 is
a tie for this one-seed comparison. Keeping the original encoder
and swapping in the tuned decoders instead yields 0.7503, 0.7725
and 0.7664. The gain needs the tuned encoder.

The following columns use the 120-minute 0133 Steppe, raw weights
and original statistics, Axis v1 1k 512² → 1024², 30 Euler steps,
shift 2, temperature 1, seed zero, no HFF. Fixed means identical
stored predictions. Paired changes the LR encoder while keeping
Steppe fixed. The last two columns use a 21.925M class-conditional
DiT on Imagenette 128², 15,136 updates, EMA 0.999, 3,925 generations,
24 uniform Euler steps, no guidance or HFF. A fresh DiT was trained
for each changed encoder. The identical frozen encoders share 0133's
DiT. Released FLUX.2 full with its own Steppe and DiT gives 2.2439
and 116.52.

| Run | Steppe fixed patch_fid | Steppe paired patch_fid | 0133 DiT FID | Own DiT FID |
|---|---:|---:|---:|---:|
| 0133 | 1.9906 | 1.9906 | 122.35 | 122.35 |
| 0141 | 2.7678 | 2.7678 | 134.89 | 134.89 |
| 0144 | 2.5254 | 2.5254 | 134.65 | 134.65 |
| 0145 | 2.5816 | 2.4531 | 135.35 | 138.03 |
| 0146 | 2.6194 | 2.4829 | 135.73 | 137.99 |
| 0147 | 2.5732 | 2.4312 | 136.03 | 138.52 |

Changing 0146's DiT while retaining the original decoder gives
126.12 FID. Changing just the decoder gives 135.73. Replacing
0141's RGB detail with 0133's on the identical generated code
recovers 84% of its FID loss. Matching fine-band power alone
worsens FID. CLIP zero-shot accuracy stays near 39% across the
fixed DiT renders even as individual classifications change.

All four runs trained on the posterior mean. Once the encoder
was released, the KL gradient drove its predicted variance toward
one and native stochastic PSNR fell to 19.10–19.24 dB on Axis.
Restoring the 32 variance output channels of the original projection
keeps every measured mean unchanged and recovers sample PSNR to
within 0.006 dB of the mean. Use the separate local
`model_restored_variance.pt` files for sampling. The raw `model.pt`
files are unchanged.

### Round 37 crossed tests

Encoding the LR condition with the tuned VAE improves every tested
decoder without retraining the 0133 Steppe. With 0144 decoding,
0145 encoding gives 2.4207 patch_fid. Four-step training of the
encoder gives 2.4145, just 0.0062 lower. The same 0147 encoder
with the original 0133 decoder gives **1.9275** and 30.523 dB,
a gain of 0.0631 ± 0.0069 patch_fid over 0133. This uses the
exact same Steppe weights, scale, sampler and statistics as above.
The 0144 decoder leads the four WiTs with every conditioning encoder.
The 20-cell matrix is separate from the original joint benchmark.

Gaussian training improves agreement with 0133 on high-energy white
noise by 0.216 RMS byte levels versus clean 0145. At the same energy
on the real Steppe edits the change is only 0.005, with a paired
95% bootstrap interval on the reduction of [−0.003, 0.012] on
128 held-out Axis photos. On the standard calibration (256 4KLSDB
images, 24 decoded), 10% white noise per channel yields 40.04–40.11
dB against the clean renderings, versus 39.48 on 0133. The four
new decoders show 3.8–4.2% excess gradient RMS in the noise at
eight-pixel boundaries. A 192-pixel margin passes the remote-change
test in both directions. On all four WiTs, swapping in 0133's
spatially matched detail recovers 84–88% of the fixed DiT FID gap.

### Round 37 decision

In the second 20-cell matrix on Axis v1 1k reconstruction, 0144
also wins among fast decoders for every encoder. The best fast
combination 0146 → 0144 scores **0.6335** patch_fid and 35.896 dB,
versus 0.6553 and 35.916 dB with its paired decoder. Restoring
0146's variance projection gives 0.6352 and 35.891 dB when sampling
with CUDA seed 3733. The native sample gives only 19.115 dB.
With the short DiT trained on 0146, decoding with 0144 scores
136.88 FID. For an existing 0133 DiT, keep 0133 encoding and
choose decoder 0144 for speed or 0133 for quality.

For another training round, start with clean gradual unfreezing
and a sampled reconstruction path. Clean 0145 → 0144 already gave
0.6475 on reconstruction and 2.4207 on Steppe, capturing 94% of
the best fast Steppe improvement in this one-seed comparison.
To study generated-code robustness, isolate the decoder and teach
the detail change on actual final predictions. This remains a
hypothesis. Research is paused after these four runs. See the
[report, matrices and replay instructions](../../reports/vaes/ar09_responses.md).

## Round 38 — Frozen 0133, four 30-minute continuations of 0144

**2026-12-13.** Each decoder receives identical raw 0133 codes.
Use raw bf16 weights, posterior means and no HFF. Axis v1 1k
reconstruction at 1024² uses sixteen native patches per photo.
2× uses the original 120-minute 0133 Steppe, 512² → 1024²,
30 Euler steps, shift 2, temperature 1 and seed zero. The
21.925M Imagenette DiT uses 128², 15,136 updates, EMA 0.999,
24 Euler steps, no guidance and 3,925 generations with seed 810.
The original 0133 scores 0.3076, 1.9906 and 122.35, respectively,
at 87.29 ms per decode. FLUX.2 full with its own generators
scores 0.7150, 2.2439 and 116.52.

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0148 | 0144 | More clean teacher RGB | 10.136 | 22,016 | 0.6642 | 0.7128 | 35.958 | 0.0004964 | 1.722 | 7.53 | 2.4541 | 134.04 |
| 0149 | 0148 | 30-step Steppe RGB | 10.136 | 22,016 | 0.6774 | 0.7302 | 35.902 | 0.0005017 | 1.737 | 6.57 | 2.4533 | 134.86 |
| 0150 | 0149 | Signed detail change | 10.136 | 22,016 | 0.6985 | 0.7468 | 36.002 | 0.0004893 | 1.725 | 6.52 | 2.4905 | 134.77 |
| 0151 | 0149 | Three feature targets | 10.136 | 22,016 | 0.6923 | 0.7580 | 35.831 | 0.0005085 | 1.746 | 7.06 | 2.4774 | 135.74 |

The 0144 starting scores were 0.7135, 2.5254 and 134.65. Each
continuation took 1,800.54 seconds for 352,256 crops. The 10.14M
WiT and the original 0133 posterior were identical at initialization.
Every final encoder was bit-identical to 0133. Eight crops per batch
targeted real photos and eight targeted 0133 renderings, all from
4KLSDB. In 0149–0151 four teaching slots contained actual Steppe
outputs paired with the preceding clean teaching crops. Those codes
came from a fresh 30-step trajectory on the LR training condition.
Every arm received the same number of updates under shared timing.

The 0.0008 difference in 2× patch_fid between clean and generated
RGB is smaller than the paired 20-group jackknife SE of 0.0037.
Relative to 0149, adding the signed detail loss increases 2×
patch_fid by 0.0372 ± 0.0027. Hidden supervision adds
0.0240 ± 0.0037. Uncertainty here covers benchmark photos only.
Clean teaching gives the lowest short DiT FID, with a paired KID
improvement of 0.279 ± 0.119 × 10⁻³ over 0149. There is one training
seed. Treat small differences as provisional.

The hidden loss did teach the selected three PCA subspaces. On
unseen Axis crops ridge readouts from 0149 explain 51.8%, 37.7%
and 23.6% of their variance. For 0151 these reach 74.4%, 76.1% and
61.0%. The same improvement is present on the separate DiT samples.
The best correlation with the teacher's finest DiT frequencies is
0.626 on 0150 versus 0.604 on 0149 and 0.608 on 0148. Neither
improvement guarantees lower FID. Use the clean 0148 loss to compare
scratch decoders from 0.41M to 10.14M, including a narrower local
KVAE, at equal wall time and at equal updates.

## Round 39 — Scaling the decoder on unchanged 0133 codes

**2026-12-13.** Each decoder receives identical raw 0133 codes.
Use raw bf16 weights, posterior means and no HFF. Axis v1 1k
reconstruction at 1024² uses sixteen native patches per photo.
2× uses the original 120-minute 0133 Steppe, 512² → 1024²,
30 Euler steps, shift 2, temperature 1 and seed zero. The
21.925M Imagenette DiT uses 128², 15,136 updates, EMA 0.999,
24 Euler steps, no guidance and 3,925 generations with seed 810.
The original 0133 scores 0.3076, 1.9906 and 122.35, respectively,
at 87.29 ms per decode. FLUX.2 full with its own generators
scores 0.7150, 2.2439 and 116.52.

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0152 | 0148 | Clean RGB, fresh WiT | 10.136 | 23,288 | 1.0259 | 1.3059 | 34.829 | 0.0006162 | 1.915 | 6.64 | 2.8863 | 137.28 |
| 0153 | 0152 | KVAE base width 56 | 9.916 | 10,744 | 1.5355 | 1.8582 | 34.042 | 0.0007132 | 2.112 | 25.29 | 3.4426 | 141.64 |
| 0154 | 0152 | WiT depth 2, width 192 | 1.803 | 34,424 | 1.2988 | 1.8394 | 34.006 | 0.0007245 | 2.076 | 3.09 | 3.1666 | 142.95 |
| 0155 | 0152 | 3 conv at latent size | 0.406 | 36,720 | 10.7175 | 10.7951 | 28.648 | 0.0021491 | 3.459 | 0.30 | 11.7623 | 200.71 |

These are fresh decoders using 0148's 1:1 mixture of clean teacher
renders and real photos, peak LR 0.0003, batch 16 and independent
1,800 s clocks. All first batches match. The encoder hashes, 64
encodes, locality and both generator replays passed. The full
narrow KVAE has 97.8% of the parameters of WiT and 3.56× the dense
multiply-adds. At 4,096 updates it wins on 31 of 32 crop PSNRs.
It takes 682 seconds to get there versus 309 for 0152. After 30
minutes 0152 wins on all 32. The 1.8M WiT also improves both
patch scores over the narrow KVAE. These comparisons concern
the 30-minute regime. Earlier 0141 reached 0.9312 using real
photos alone with a different seed, cache and Gram weight.

The three-convolution student reaches 34.48 dB versus the 0133
renderer on 64 final 256² Steppe thumbnails. A 3×3 linear control
scores 25.25 dB. At 10% white jitter on the 24 calibration photos,
the ratio of error gradients crossing 8-pixel boundaries to the
interior reaches 1.269 for 0155 versus 1.034 for 0152. Try
progressive subpixel heads at similar sizes to reduce this effect.
Also test a 23M WiT and add raw-code affine modulation to the
10M decoder. See the [distillation study](../../reports/vaes/ar09_distillation.md)
for the reference and matched-update protocol.

## Round 40 — Repeated latent conditioning and progressive upsampling

**2026-12-13.** Each decoder receives identical raw 0133 codes.
Use raw bf16 weights, posterior means and no HFF. Axis v1 1k
reconstruction at 1024² uses sixteen native patches per photo.
2× uses the original 120-minute 0133 Steppe, 512² → 1024²,
30 Euler steps, shift 2, temperature 1 and seed zero. The
21.925M Imagenette DiT uses 128², 15,136 updates, EMA 0.999,
24 Euler steps, no guidance and 3,925 generations with seed 810.
The original 0133 scores 0.3076, 1.9906 and 122.35, respectively,
at 87.29 ms per decode. FLUX.2 full with its own generators
scores 0.7150, 2.2439 and 116.52.

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0156 | 0152 | Wider WiT at depth 6 | 23.265 | 17,648 | 1.0446 | 1.3234 | 34.795 | 0.0006199 | 1.938 | 11.78 | 2.9548 | 137.73 |
| 0157 | 0152 | Direct latent feedback | 10.155 | 22,920 | 0.8546 | 1.0559 | 35.120 | 0.0005782 | 1.901 | 6.49 | 2.6725 | 137.82 |
| 0158 | 0155 | 3 conv, shuffle 2 × 4 | 0.360 | 41,144 | 9.5096 | 10.6848 | 29.448 | 0.0017910 | 3.354 | 0.34 | 10.7614 | 194.26 |
| 0159 | 0155 | 4 conv, shuffle 2 × 2 × 2 | 0.409 | 36,368 | 6.6227 | 8.2477 | 30.373 | 0.0014933 | 3.061 | 0.47 | 8.1743 | 177.92 |

Use the round 39 seed, clean RGB stream, 16 crops per batch,
peak rate 0.0003 and 1,800 s clocks. All encoder hashes, 64
individual encodes and locality tests passed. 0157 initially
reproduces 0152 exactly. It adds 19,008 parameters for per-channel
gain and bias at 2× and 4×. On 32 crops it improves PSNR on 28
at 4,096 updates and all 32 at completion. On Steppe it gains
0.2138 ± 0.0112 patch_fid. The KID difference × 1,000 is
+0.466 ± 0.386. The wider 0156 takes 11.78 ms with little
change to reconstruction and a 0.0685 higher 2× patch_fid.

Among the three preview models 0159 gives the best thumbnails
and the smallest 8-pixel boundary excess. Compared with 0155
it gains 2.39 dB at 256² and 3.588 ± 0.128 patch_fid on full
Steppe results. On an independent 128-image Axis test, the
boundary ratio of the actual 2× output is 1.002 versus 1.220.
On 10% jitter it is 1.068 versus 1.267. The finest DiT band
correlation is still only .021. Use this model for previews.

Next, start from 0148 and independently vary texture weight
and a small full-resolution residual with the same initial
prediction. Keep 0157 as the candidate for fresh training.
A later comparison will hold the 0141 data and initialization
fixed across real, teacher and hidden objectives.

## Round 41 — More training, texture and full-resolution refinement

**2026-12-13.** Each decoder receives identical raw 0133 codes.
Use raw bf16 weights, posterior means and no HFF. Axis v1 1k
reconstruction at 1024² uses sixteen native patches per photo.
2× uses the original 120-minute 0133 Steppe, 512² → 1024²,
30 Euler steps, shift 2, temperature 1 and seed zero. The
21.925M Imagenette DiT uses 128², 15,136 updates, EMA 0.999,
24 Euler steps, no guidance and 3,925 generations with seed 810.
The original 0133 scores 0.3076, 1.9906 and 122.35, respectively,
at 87.29 ms per decode. FLUX.2 full with its own generators
scores 0.7150, 2.2439 and 116.52.

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0160 | 0148 | Continue unchanged | 10.136 | 20,992 | 0.6398 | 0.6761 | 36.078 | 0.0004844 | 1.701 | 6.54 | 2.4248 | 133.91 |
| 0161 | 0160 | Gram 4.8 | 10.136 | 20,992 | 0.6471 | 0.8101 | 35.688 | 0.0005276 | 1.770 | 6.62 | 2.4272 | 135.13 |
| 0162 | 0160 | Full-resolution correction | 10.257 | 20,992 | 0.6358 | 0.6672 | 36.083 | 0.0004840 | 1.700 | 7.85 | 2.4182 | 133.70 |
| 0163 | 0162 | Correction and Gram 4.8 | 10.257 | 20,992 | 0.6425 | 0.7968 | 35.697 | 0.0005267 | 1.770 | 8.06 | 2.4207 | 135.17 |

Start from 0148 and train 30 more minutes, 150 decoder minutes total.
All four arms completed the same 20,992 updates at 1800.69 s with
seed 160041 and peak LR 8e-5. A batch has eight photos and eight
teacher renders. The full-resolution residual is initially zero.
All encoder and input checks passed. The outer launcher exited with
a shell error after its source changed while running. All individual
workers completed and the saved benchmarks and transfers were verified.

The unchanged continuation improves Steppe patch_fid by 0.0294 ±
0.0025 over 0148. At Gram 1.2 the full-resolution head gains another
0.0066 ± 0.0021 but adds 1.31 ms per decode. These uncertainties
measure variation across images with fixed weights. Stronger Gram
costs about 0.39 dB and moves the DiT finest-band correlation from
.623 to .584. The four Axis 8-pixel jitter ratios are within .003.
Use 0160 as the speed reference and preserve 0162 for comparison.

Next, separate photo supervision, clean teacher RGB and a short
hidden alignment phase on the same 8,192 photographs from scratch.
Then test raw latent modulation and depth at fixed WiT width.

## Round 42 — What the teacher contributes from the first update

**2026-12-13.** Each decoder receives identical raw 0133 codes.
Use raw bf16 weights, posterior means and no HFF. Axis v1 1k
reconstruction at 1024² uses sixteen native patches per photo.
2× uses the original 120-minute 0133 Steppe, 512² → 1024²,
30 Euler steps, shift 2, temperature 1 and seed zero. The
21.925M Imagenette DiT uses 128², 15,136 updates, EMA 0.999,
24 Euler steps, no guidance and 3,925 generations with seed 810.
The original 0133 scores 0.3076, 1.9906 and 122.35, respectively,
at 87.29 ms per decode. FLUX.2 full with its own generators
scores 0.7150, 2.2439 and 116.52.

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0164 | 0141 | Photos only | 10.136 | 22,216 | 0.9271 | 1.0105 | 35.292 | 0.0005587 | 1.805 | 6.51 | 2.7725 | 134.97 |
| 0165 | 0164 | Teacher only | 10.136 | 22,216 | 0.8282 | 0.9995 | 35.436 | 0.0005388 | 1.810 | 6.58 | 2.6174 | 134.73 |
| 0166 | 0164 | Half and half | 10.136 | 22,216 | 0.8899 | 1.0145 | 35.344 | 0.0005502 | 1.811 | 6.51 | 2.7128 | 134.64 |
| 0167 | 0166 | Mix + early features | 10.136 | 22,216 | 0.8709 | 0.9825 | 35.463 | 0.0005375 | 1.789 | 6.64 | 2.6957 | 134.75 |

All four 30-minute trials start from 0141's seed-zero initialization.
They see corresponding crops of the first 8,192 photographs with
the same frozen means and run 22,216 updates in 1,800.65 seconds.
Use Gram 0.6, LR 3e−4 and decay over the last half. In 0165 the full
0133 decoder renders each unmodified code to supply the target.
0166 uses eight photos and eight renders. 0167 adds 0.04 hidden
matching on those renders and decays its weight to zero by halftime.

0165 wins by 0.1551 ± 0.0157 patch_fid on Steppe versus 0164.
Its PSNR against the real photograph increases on 962 of 1,000
images. The time-limited hint in 0167 gains 0.119 dB over 0166 and
0.0170 ± 0.0081 in Steppe patch_fid. Although 0167 has the best
PSNR, 0165 remains the preferred target for the main two metrics.
The four DiT FIDs are within 0.33. The finest-band correlation
on DiT samples goes from .505 on 0164 to .563 on 0165.

Next, compare two new depths with the four 384-wide blocks in
0157. Retain the same training recipe including its older 8 + 8
split so only depth changes. Also test conditioning after 0148
and five convolutions for the preview. The combination of teacher
RGB only and conditioning needs a separate experiment.

## Round 43 — depth, late conditioning and live preview

**2026-12-13.** Each decoder receives identical raw 0133 codes.
Use raw bf16 weights, posterior means and no HFF. Axis v1 1k
reconstruction at 1024² uses sixteen native patches per photo.
2× uses the original 120-minute 0133 Steppe, 512² → 1024²,
30 Euler steps, shift 2, temperature 1 and seed zero. The
21.925M Imagenette DiT uses 128², 15,136 updates, EMA 0.999,
24 Euler steps, no guidance and 3,925 generations with seed 810.
The original 0133 scores 0.3076, 1.9906 and 122.35, respectively,
at 87.29 ms per decode. FLUX.2 full with its own generators
scores 0.7150, 2.2439 and 116.52.

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0168 | 0160 | Late conditioning | 10.155 | 23,496 | 0.6364 | 0.6737 | 36.096 | 0.0004827 | 1.700 | 6.42 | 2.4216 | 133.91 |
| 0169 | 0157 | 6 × 384 + conditioning | 13.136 | 21,040 | 0.8287 | 1.0049 | 35.166 | 0.0005732 | 1.897 | 8.40 | 2.6094 | 137.80 |
| 0170 | 0159 | 5-layer preview | 0.557 | 40,416 | 4.0111 | 5.0486 | 30.923 | 0.0013867 | 2.858 | 0.56 | 5.4978 | 169.55 |
| 0171 | 0157 | 2 × 384 + conditioning | 7.174 | 24,984 | 0.9625 | 1.2586 | 34.960 | 0.0005910 | 1.922 | 5.45 | 2.8020 | 139.04 |

### Did extra depth help?

The two, four and six-block models (0171, 0157 and 0169) all
use width 384, a 192/96 head with direct latent conditioning,
the same seed, 8 photo + 8 teacher crops per batch, Gram 1.2
and 30 minutes. Four completed 22,920 updates. The matching
[depth check](../../scripts/analysis/ar09_vae/distill_depth_plot.py)
uses the same 1,000 reconstructions, 1,000 predicted 2× outputs
and 3,925 generations per checkpoint.

| Blocks | Run | Reconstruction patch FID | 2× patch FID | DiT FID | Median of pass means at 1024², ms |
|---|---|---:|---:|---:|---:|
| 2 | 0171 | 0.9625 | 2.8020 | 139.04 | 6.62 |
| 4 | 0157 | 0.8546 | 2.6725 | 137.82 | 8.69 |
| 6 | 0169 | 0.8287 | 2.6094 | 137.80 | 10.82 |

Four led on both patch scores at 2,048, 4,096 and 11,512
updates with the same learning rates. Six finished ahead after
decay. The reduction from four to six was 0.0259 ± 0.0039 on
reconstruction and 0.0631 ± 0.0086 on Steppe, with negligible
change in DiT FID. Errors are paired image sampling estimates.
Only one initialization was tested. Use four as the fast default.
The matched timing above is separate from the per-run benchmark.

### Which decoder to retain?

- **Full 0133.** Use this for maximum fidelity, especially when
  measuring generator quality. Across the 24 decoder trials the
  encoder fingerprint, Steppe predictions and DiT predictions
  match the teacher's. Generated images still lose quality after
  the swap. These tests hold the generator fixed.
- **Fast 0168.** Continue 0148 for 30 minutes, adding a zero-initialized
  affine path from raw codes into each upsampling stage. This gives
  a 150-minute student. Its reconstruction patch FID differs from
  0162 by just +0.0006 ± 0.0010. It beats plain 0160 by 0.0034
  but finished 2,504 more updates, so the late path's contribution
  is uncertain. Use 0154 for an optional smaller 1.80M WiT.
- **Preview 0170.** Five convolutions, three successive 2× shuffles.
  On the same 64 Axis trajectories, final 256² thumbnail PSNR
  to 0133 rises to 38.26 dB from 36.88 for 0159. The 8-pixel
  change ratio at 10% noise is 1.039 vs 1.068, with 1.011 for
  the teacher. Use it for composition. Fine detail is unreliable.

## Decoder distillation recipe

1. Freeze the full 0133 teacher, including its KL-trained encoder.
   Cache whole-frame 4KLSDB 1024² posterior means and rounded teacher
   RGB. Take 32² code and 256² pixel crops at 64-pixel aligned origins.
2. Start a four-block 384-wide local WiT with the 192/96 upsampler.
   The cleanest fresh comparison is 0165 with 16 teacher targets,
   no hidden loss and no generated codes. On [−1, 1] pixels use
   L1 + 0.25 × (VGG LPIPS + 0.6 × normalized Gram). Warm AdamW to
   3e−4 over 400 updates, then decay over the last half to 1%.
3. To reproduce the best fast checkpoint follow 0141 → 0144 →
   0148 → 0168. This used mixed targets during continuation.
   Combining 0165, conditioning from the start and the longer
   schedule remains untested. Measure the actual decoded generator
   outputs, jitter and aligned tiles before accepting a new student.

See [the full recipe and checks](../../reports/vaes/ar09_distillation.md).
Pause the RGB campaign here. The [RGBA draft](../ar10_rgba/instruction.md)
starts with the full KVAE and leaves the RGB benchmark intact.
Keep all checkpoints local.
