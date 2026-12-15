# AR11 · AyVAE Steppe pipeline

[Protocol and reproduction](instruction.md)

## Status

2026-12-15 · Closed after 15 rounds, 60 timed trials on four RTX 5090s.
[Final recipe](#final-recipe) · [Training handoff](../../reports/ayvae/ar11_recipe.md) · [Detailed results](../../reports/ayvae/ar11_pipeline.md).
Best measured base upscaler 0000, 2.3476 patch FID with four corrected calls.

## Key findings

- [Round 15](#round-15-results) gives a one-call fidelity
  option for FLUX.2. Direct 0058 gets .8186 patch FID and
  35.93 dB vs full RF 0022 at .7252 and 34.37 dB. Qwen
  direct 0056 loses almost a full point of patch FID to RF.
  Axis v1 1k, raw, seed 0, T0 for direct and T1 for RF, no HFF.

- [Round 14](#round-14-results) gives the best compact pair
  at 65 GPU minutes for three sizes. Prune from 0028 at
  minute five, train the compact models together for 25
  minutes, then use five minutes of paired distribution
  matching. 0053 scores 2.5551 / 2.7983 / 4.1085 vs the
  long chain's 2.5051 / 3.0809 / 4.1622. Axis v1 1k patch
  FID, raw one-call weights, T1, no HFF. Tiny loses .24 dB.
  The [training recipe](../../reports/ayvae/ar11_recipe.md)
  costs 125.93 GPU minutes including separate two-call
  translators, or 135.04 with one-call RF translators.

- [Round 12](#two-calls-with-a-shared-translator) brings the
  five-output recipe to 90.71 GPU minutes with a shared
  translator. The separate transfers cost 120.91 minutes and
  recover .65 dB on Qwen and 1.26 dB on FLUX.2. Both recipes
  take about 60 minutes with parallel placement. Axis v1 1k,
  raw weights, two fitted calls at T1, no HFF.

- [Round 13](#round-13-results) finds a FLUX.2 quality tie
  after exchanging cards. Packed vs same-grid means .7117 vs
  .7125 patch FID, with 11% faster one-call inference for
  packed. Qwen feed-forward and boundary updates get 12.7%
  more steps, .8346 vs .8065 for full tuning. Axis v1 1k,
  raw weights, 30 Euler calls, shift 2, T1, no HFF.

- [Round 11](#does-alignment-shorten-transfer) sees little benefit
  from fitting the input projection. Full 30-step Euler at shift 2
  on Axis v1 1k, raw, T1, no HFF. Qwen .8040 vs .8065, packed
  FLUX.2 .7284 vs .7299 patch FID on the same cards.
  [A constant latent bias](#round-10-follow-up--a-32-value-color-correction)
  recovers up to 1.06 dB on the earliest tiny DMD checkpoints.

- [Round 10](#early-stopping-depends-on-size) paired DMD improves
  both compact paths after 30 minutes. At five minutes, the 9.89M
  student reaches 2.8710 vs 3.2265 continued regression, but the
  2.65M path loses .54 dB in the same pair. Axis v1 1k, raw
  one-step, T1, no HFF. Test a shorter decay.

- [Two-call translator projections](#translator-distillation-by-fitting-the-output)
  take the five-output recipe to 120.91 GPU minutes with 0029.
  Axis v1 1k, raw, T1, no HFF. Qwen and FLUX.2 reach .8381 and
  .7261 patch FID vs .8371 and .7651 after five minutes of RF.
  Translation time is 14.52 and 16.63 ms vs 7.82 and 9.73 ms.
  [Decoding and re-encoding](#translator-controls-without-steppe-training)
  recovers more PSNR, with much higher latency.

- [Round 9](#round-9-results) width sharing saves up to 18.6%
  of folded storage. The best shared model scores 2.5082 / 4.0509 /
  6.7804 patch FID vs 2.4876 / 3.2083 / 4.6419 on 0029 at the
  same 60 GPU minutes. Axis v1 1k, raw one-step, T1, no HFF.
  Pruning helps the 9.89M path in the independent pair.

- [Round 8](#round-8--one-30-minute-post-training-stage-for-all-three-sizes--2026-12-15)
  halves three-size training to 60 GPU minutes. On Axis v1 1k, raw
  one-step, T1, no HFF, 0029 reaches 2.4876 / 3.2083 / 4.6419 patch
  FID vs 2.5051 / 3.0809 / 4.1622 at 120 minutes. Keep five-minute
  RF with a dedicated decay. The smallest student needs more work.
  With early translator RF the five-output recipe costs 130.02 vs
  240.06 GPU minutes. This is a quality tradeoff.

- [Fitting a 3×3 projection](#replacing-a-long-trajectory-with-a-fitted-output-projection)
  on two calls of 0000 gives 2.4220 patch FID and 1.941 FID vs
  2.4581 and 1.656 with two-step RF 0010. No extra GPU training,
  461 s CPU calibration. Axis v1 1k, raw, T1, no HFF.
  [Lowering FLUX.2 temperature](#translator-noise-temperature)
  to .65 improves PSNR by .50 dB at similar patch FID on 0022.

- [Round 7](#round-7--distribution-matching-on-a-small-student--2026-12-15)
  paired DMD at 2.65M gives 3.8313 patch FID vs 4.0949 continued RF,
  with .13 dB lower PSNR. Five synthetic updates give no clear gain
  over one. Dropping the paired loss reaches 3.7353 with worse whole
  FID and PSNR. Axis v1 1k, raw, one step, T1, no HFF. Each costs
  30 GPU minutes beyond the 90-minute 0015 baseline.

- [Folding the fixed sigma-one modulation](#fixed-time-conversion-on-full-axis)
  removes 31–40% of parameters with an absolute patch FID change below
  .002 on all three upscaler sizes. Axis v1 1k, raw bf16, T1, no HFF.
  Latency changes by only 4–6%. Five-minute translator RF from the
  full teachers saves 50 GPU minutes at a cost of .023 / .040 patch
  FID for Qwen / FLUX.2.

- [Round 6](#round-6--early-teacher-transfer-into-one-step--2026-12-15)
  one-step translator patch FID .8141 Qwen and .7252 FLUX.2 vs
  2.4406 and .6808 native. Axis v1 1k, raw, T1, no HFF. With only
  five minutes of teacher adaptation the students score 1.5164
  and 1.7045. Budget 240.06 GPU minutes for [the reference
  family](#reference-training-cost-for-the-five-deliverables).

- [Round 5](#round-5--translators-at-matched-image-size--2026-12-15)
  recommends full Qwen tuning, .8065 patch FID vs 2.4754 for the frozen
  stack and 2.4406 native. FLUX.2 same grid gives .6809 vs .7299 packed
  and .6808 native. Axis v1 1k, raw, 30 Euler / shift 2 / T1, no HFF.
  Both translators lose fidelity to native. Qwen's source GroupNorm
  reacts strongly to cropping. Measure full images.

- [Four corrected steps](#short-sampler-validation-on-full-axis)
  on 0000 match 30-step Euler at 27.80 vs 204.72 ms on the same GPU.
  Axis v1 1k, raw, T1, seed 0, no HFF. Use shift 1.25, c = .55 for
  the next tests. Patch FID 2.3476 vs 2.3533. Four plain Euler steps
  at that shift give 2.7106. [Five minutes of RF](#rechecking-the-rf-stage-length)
  on the 8-step Euler teacher gave 2.5107 vs 2.5051 at 30 minutes.
  Repeat with short decay and independent seeds.

- [Round 4](#round-4--compact-one-step-targets--2026-12-15) gives
  3.0809 / 4.1622 patch FID with 9.89M / 2.65M one-step students
  at 3.24 / 1.94 ms. Axis v1 1k, raw, T1, no HFF. 0009 scores
  2.5051 and bicubic 7.6734. Keep 0015 as the tiny initialization,
  with the head comparison unresolved due to unequal exposures.
  Training the three-size family from scratch costs 120 GPU minutes.

- [Round 3](#round-3--number-of-teacher-and-student-steps--2026-12-15).
  Prefer eight teacher steps at shift 2 for RF from 0000. Axis v1
  1k, raw, T1, no HFF. At one uniform Euler step 0009 gives 2.5051
  patch FID versus 2.5226 for the 30-step teacher's student 0008.
  At two steps both gave 2.4581. The shorter teacher has better
  FID, color and PSNR but less spread across noise draws. Use 0009
  for compact distillation. All training clocks used 30 minutes.

- [Round 2](#round-2--depth-pruning-and-recovery--2026-12-15) gives
  3.0557 pruned versus 3.0847 scratch for a 10.18M model, well ahead of
  cycling at 4.1352. No clear win for the extra parent cost. Same Axis
  v1 1k protocol as round 1. Try width scaling for the tiny student.

- Axis v1 1k, raw, 30 Euler steps / shift 2 / T1, seed 0, no HFF.
  [Round 1](#round-1--depth-sharing--2026-12-15) keeps 0000 as teacher
  (2.3533 vs 7.6734 bicubic and 0.2945 oracle). The 20-block alternative
  is slower and worse at the full budget. Joint exits keep the full model
  near that control, but both single-block paths lose to bicubic.
  Training velocity errors alone were misleading.

- The AR03 source encoder alone holds 10,882,560 of 47,565,288 parameters.
  The proposed 20-block model moves capacity to the stack, using 335,360
  source parameters. Truncating to 20, 4 and 1 blocks gives 45,866,692,
  10,175,604 and 3,483,525 active parameters respectively. These are counts,
  not measured speedups.

## Round 0 · 2026-12-15

- Python 3.12.3, PyTorch 2.14.1+cu130, CUDA 13.0. GPU 0 and 3 have 500 W
  limits and GPU 1 and 2 have 400 W limits. Record training exposure and
  swap cards for close comparisons. Each run occupies one card.
- Verified R2 manifests and SHA-256 for the teacher, joint WiT and preview
  bundles. Restored FLUX.2 small and official Qwen Image 2.1. Use RGB only
  as in [AR10](../ar10_rgba/log.md#key-findings).
- Downloaded 20,128 images. Kept the AR09 first 20,000 with 19,957 distinct
  crops. Ordered digest of RGB SHA-256 strings
  `99fb057d8e6a2eb0e94189c171500930175421695af0803df83c769de7225145`.
  No exact Axis matches. Maximum centered 32² luminance correlation to Axis
  including reflections was 0.965896, below the production threshold of
  0.975. This screen can miss different crops.
- AR03 and AR09 motivate residual flow and the learned source. AR06 and AR07
  motivate a linear translator base. AR04's Qwen decoder sensitivity makes
  native roundtrip and decoded Ay quality important. AR01 and AR02 showed
  the limitations of training loss and latency estimates from model size.
  Use the production Ay weights for every new run.
- On the 20k training set the bilinear source explains R² 0.36444 in raw
  Ay coordinates against the training HR channel means. The largest channel
  offset is 0.400 residual standard deviations. On 1,000 random training
  draws (seed 110) and all of Axis, R² was 0.36552 and 0.40546, centered
  residual RMS 1.0008 and 0.9976 and horizontal lag-one correlation 0.410
  and 0.390. The restored targets agree within 1e-5. Try explicit centering
  after the shared architecture comparisons.
- Warmed the static batch-four forward/backward paths on synthetic data.
  Ten fused AdamW updates were finite for the baseline and joint exits.
  Peak allocation 15.33 and 20.88 GiB respectively. The two attention
  shifts compiled before timing. These checks shared a card with encoding,
  so disregard their throughput. With nonzero random weights, two test
  sources and two Euler steps, CUDA graph replay and eager inference
  agreed exactly. Both extracted smaller networks matched their full
  network exits bitwise.
- [All four reference rows](instruction.md#reference-scores--2026-12-15) are
  complete. The raw RGB oracle differs by about 0.0003 patch FID from the
  archived RGBA wrapper result. Compare against this phase's references.
  Qwen has a much wider local texture gap than FLUX.2 but a better
  whole-image FID. Require a separate assessment of both.
- All four complete smoke paths passed with actual inputs, four training
  steps, checkpoint save and reload, all efforts and two-step RGB
  evaluation. Peaks 15.35, 20.49, 20.49, 20.89 GiB.
- Separate throughput test on GPU 0, batch four, four warmup and 64 timed
  updates on real training data at fixed LR 0.0005. The 12-block control
  processed 23.90 pairs/s (167.4 ms per batch, 163.1 forward/backward,
  3.0 data). The 20-block joint exits processed 18.23 pairs/s (219.4 ms,
  214.9 forward/backward, 3.3 data). Eager operators with CUDA graph
  replay at batch eight took 460 and 630 ms per sample over 30 Euler
  steps at shift 2, T1, no HFF, excluding decode, using smoke weights.
- Before freezing the protocol, tested static block compilation on GPU 1
  with the joint model, smoke weights with randomized output and gate
  parameters, 3 × 6 Euler steps, shift 2, T1, no HFF. At batch one and
  eight, ms per step per image went from 19.69 and 28.28 to 8.69 and
  15.29. The compiled and eager two-step outputs differed in relative L2
  by 0.238% and 0.231%. This is a setup probe. Use compiled blocks and
  graph replay for all scored models. Earlier native references have no
  Steppe network.
- Compiled inference smoke passed for all eight model/effort settings on
  the same saved smoke weights. The untrained short paths serve only to
  check the code.

- Setup completed with 20,000 aligned FP16 training pairs per source,
  1,000 FP32 Axis maps per source and full preflight. Fixed 3×3 projections
  in raw Ay units explain R² 0.78239 for FLUX.2 and 0.56761 for Qwen on
  training data, 0.76585 and 0.57453 on Axis. Axis normalized residual
  RMS is 1.087 and 1.026, lag-one spatial correlation 0.611 and 0.429,
  largest absolute channel means 0.407 and 0.128. The training maxima
  are 0.081 and 0.022. Check color transfer for FLUX.2 particularly.

## Round 1 · Depth sharing · 2026-12-15

All four models train on the same clean pairs with seed 0. Each has a
single shared source, stem, time projection and velocity head. Use the
AR03 residual objective with the AR09 HR standardization, batch 4, AdamW
(0.9, 0.95), weight decay 0.01, gradient clipping at 1, warmup over 1,000
updates to 0.0017, linear decay over the last half. The first architecture
comparison changes multiple dimensions together to establish a viable
size ladder. Attribute weight-sharing effects only relative to 0001.

| GPU | Run | Parent | Question |
|---|---|---|---|
| 0 | 0000 | AR03 0016 | What does the clean AR09 384 × 12 control achieve with the production VAE? |
| 1 | 0001 | 0000 | Can 320 × 20 with a 64-wide source preserve full-effort quality? |
| 2 | 0002 | 0001 | Cycle depths 20, 4, 20, 1, one gradient path per update. Does faster training compensate for fewer full updates? |
| 3 | 0003 | 0001 | Reuse a single forward with shared readout at 1, 4 and 20, loss shares 25%, 25%, 50%. Is direct supervision of all exits better? |

Measure the 30-step teacher first. Compare standalone compact students,
a pruned parent and one- or two-step RF transfers after this control.
Recheck close differences with independent seeds and card assignments.

### Pruning calibration

CPU [velocity probe](../../scripts/analysis/ar11_ayvae/velocity.py). Raw
weights, FP32, 32 deterministic training crops (seed 112, 16² source codes
to 32² target codes), matched Gaussian noise per crop, no HFF. Mean squared
error against noise minus clean normalized residual, equal weight for
sigmas 0.1, 0.3, 0.6 and 0.9. No sampler or VAE decoding. This measures
initial compatibility of the retained blocks on training examples. It does
not measure perceptual quality or predict recovery after tuning.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
script=scripts/analysis/ar11_ayvae/velocity.py
for weights in minute_05 minute_15 model; do
    python -I "$script" 0001 --checkpoint "$weights" --prune
    for run in 0000 0002 0003; do
        python -I "$script" "$run" --checkpoint "$weights"
    done
done
```

| Minutes | 0000 full | 0001 full / first 4 / first | 0002 full / first 4 / first | 0003 full / first 4 / first |
|---:|---:|---:|---:|---:|
| 5 | 1.02546 | 1.08859 / 1.78914 / 2.11704 | 1.05732 / 1.06186 / 1.12363 | 1.06830 / 1.08420 / 1.14250 |
| 15 | 0.98608 | 0.99666 / 1.68055 / 2.76828 | 1.00106 / 1.01523 / 1.08670 | 0.98542 / 1.01530 / 1.07917 |
| 30 | 0.96048 | 0.96558 / 1.65230 / 2.82721 | 0.96620 / 0.98419 / 1.05362 | 0.95795 / 0.99305 / 1.05676 |

The last four blocks of 0001 produced 1.51218 at five minutes versus
1.68145 for evenly spaced blocks 1, 8, 13 and 20 and 1.78914 for its
prefix. Of the three single unshifted blocks tested, block 19 gave the
lowest error (1.93393). Select the pruning layout on the final training
probe. The shift sequence must stay compatible with extraction.


At 15 minutes the best four-block cut of 0001 was now the two edge
pairs (1.56869 versus 1.64664 for the tail, 1.80826 spaced). Block 19
remained best among the three single blocks at 2.32243. Short paths
trained with shared weights have much lower errors on these examples.


On the final 0001 checkpoint choose blocks 1, 2, 19 and 20 for the
4-block model (MSE 1.57789, versus 1.75831 for the tail, 1.88073 spaced,
2.63766 inner, 3.28981 middle), and block 19 for the one-block model
(2.25594 versus 3.36203 for block 11). The selected extractions matched
the bypassed network bitwise on CPU using smoke weights with randomized
nonzero gates and output head. No Axis labels entered these choices.

### Training exposure

| Run | Updates | Pairs | Pairs/s per GPU | Timed seconds |
|---|---:|---:|---:|---:|
| 0000 | 10,736 | 42,944 | 23.85 | 1,800.28 |
| 0001 | 5,752 | 23,008 | 12.78 | 1,800.98 |
| 0002 | 13,064 | 52,256 | 29.02 | 1,800.51 |
| 0003 | 8,252 | 33,008 | 18.33 | 1,800.27 |

0002 used full depth for 6,532 updates, already more than 0001.
Per-card differences are material. Avoid attributing a small full-model
difference solely to sharing. 0002 and 0003 loss logs mix different
paths and cannot be ranked against the full-only losses.

### Axis v1 1k results

Raw final weights with the AyVAE high RGB decoder, seed 0, 30 Euler
steps / shift 2 / T1, no HFF. Mean synchronized batch-one GPU milliseconds,
including the source path, excluding VAE decoding. 0000 and 0003 ran on
500 W cards. 0001 and 0002 ran on 400 W cards.

| Run | Blocks | Active M | Patch FID | FID | PSNR | ΔE | 1 pass ms | Sample ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ay oracle | — | — | 0.2945 | 0.185 | 38.44 | 0.837 | — | — |
| Decoded bicubic | — | — | 7.6734 | 0.973 | 32.04 | 1.541 | — | — |
| 0000 | 12 | 47.57 | 2.3533 | 1.839 | 30.21 | 1.917 | 7.72 | 204.72 |
| 0001 | 20 | 45.87 | 2.8259 | 2.154 | 30.01 | 1.992 | 10.00 | 331.86 |
| 0002 | 20 | 45.87 | 3.3799 | 2.610 | 29.68 | 2.064 | 10.67 | 308.19 |
| 0002 | 4 | 10.18 | 4.1352 | 3.063 | 29.48 | 2.144 | 3.19 | 65.00 |
| 0002 | 1 | 3.48 | 11.3517 | 5.779 | 28.39 | 2.474 | 1.83 | 20.98 |
| 0003 | 20 | 45.87 | 2.8549 | 2.371 | 29.90 | 2.018 | 9.24 | 253.83 |
| 0003 | 4 | 10.18 | 4.5748 | 2.945 | 29.44 | 2.144 | 2.86 | 54.83 |
| 0003 | 1 | 3.48 | 11.4615 | 5.960 | 28.34 | 2.489 | 1.72 | 18.99 |

Full-depth cycling loses 0.554 patch FID to the same architecture at
similar power despite more full-depth updates. Joint supervision is
within 0.029 of that control on a faster card. Single-seed differences
of this size remain unresolved. Both traded away detail at the lowest
setting. Weak prefixes also have worse PSNR and color. The baseline
beats the full-depth alternatives on all five quality/latency columns.
Keep 0000 as the first RF teacher. Explore width and efficient sources
that leave more blocks at 5% effort. Test whether one-step distillation
avoids repeated error in the shorter paths.

### Texture check on eight saved photographs

[AR09 spectral diagnostics](../../scripts/analysis/ar11_ayvae/texture.py),
Axis images 0000–0007 only, same sampler and weights as above. In the
3/8–1/2 cycle per pixel luma band, the ratio of output to original
power was 1.074 for 0000, 1.293 and 1.271 for the single-block exits of
0002 and 0003, 0.026 for bicubic and 1.046 for the Ay oracle. Luma
correlation to the original at 1/8–1/4 cycles per pixel fell from
0.671 on 0000 to 0.495 and 0.492 on those exits (bicubic 0.786).
The shallow model has excess very fine power and less agreement
at medium frequencies in this small sample. Test a shorter sampler
before ruling it out. Do not rank full-set quality from these images.

## Round 2 · Depth pruning and recovery · 2026-12-15

Matched pairs use seed 11, identical architecture, optimizer and
schedule within each pair. The warm starts retain all non-block
parameters of 0001 and the blocks selected by the final training
probe. The cold starts have no parent cost. With an existing 0001,
recovery costs one 30-minute stage. Count 60 minutes from scratch.

| GPU | Run | Parent | Blocks | Initialization |
|---|---|---|---:|---|
| 0 | 0004 | 0001 architecture | 4 | scratch |
| 3 | 0005 | 0001 | 4 | 1, 2, 19, 20 |
| 1 | 0006 | 0001 architecture | 1 | scratch |
| 2 | 0007 | 0001 | 1 | 19 |

Test pruning as initialization at fixed compact training cost, relative
to the corresponding shared exits in round 1. Then compare RF endpoints
and shorter teachers on 0000.

### Recovery at equal time

Same [training probe](#pruning-calibration), raw FP32 weights, 32 paired
training crops, four noise levels, no decoding or HFF. The [paired
bootstrap](../../scripts/analysis/ar11_ayvae/recovery.py) resamples whole
crops 10,000 times, seed 116. Intervals reflect crop selection only.

| Minutes | 0004 scratch | 0005 pruned | 4-block Δ [95%] | 0006 scratch | 0007 pruned | 1-block Δ [95%] |
|---:|---:|---:|---|---:|---:|---|
| 5 | 1.00141 | 0.99635 | −.00506 [−.00630, −.00383] | 1.04379 | 1.04267 | −.00113 [−.00248, .00011] |
| 15 | .98528 | .98043 | −.00485 [−.00647, −.00327] | 1.03547 | 1.03186 | −.00361 [−.00532, −.00193] |
| 30 | .97361 | .96816 | −.00546 [−.00663, −.00427] | 1.02236 | 1.01957 | −.00279 [−.00377, −.00183] |

At 30 minutes 0004 and 0005 processed 86.49 and 86.56 pairs/s.
0006 and 0007 processed 202.31 and 231.54. The 14.5% exposure
difference confounds the smaller pair. A lower velocity error after
recovery alone cannot justify paying for a full parent.

### Axis v1 1k results

Raw final weights with the Ay high RGB decoder, seed 0, 30 Euler steps /
shift 2 / T1, no HFF. Mean batch-one latency excludes the decoder.

| Run | Active M | Updates | Patch FID | FID | PSNR | ΔE | 1 pass ms | Sample ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decoded bicubic | — | — | 7.6734 | .973 | 32.04 | 1.541 | — | — |
| 0001 full parent | 45.87 | 5,752 | 2.8259 | 2.154 | 30.01 | 1.992 | 10.00 | 331.86 |
| 0002 shared 4 | 10.18 | 13,064 | 4.1352 | 3.063 | 29.48 | 2.144 | 3.19 | 65.00 |
| 0004 scratch | 10.18 | 38,920 | 3.0847 | 2.288 | 29.88 | 2.015 | 2.86 | 54.21 |
| 0005 pruned | 10.18 | 38,952 | 3.0557 | 2.252 | 29.90 | 2.009 | 2.86 | 54.56 |
| 0002 shared 1 | 3.48 | 13,064 | 11.3517 | 5.779 | 28.39 | 2.474 | 1.83 | 20.98 |
| 0006 scratch | 3.48 | 91,040 | 7.0691 | 3.905 | 28.96 | 2.291 | 1.77 | 19.20 |
| 0007 pruned | 3.48 | 104,196 | 6.9517 | 3.896 | 28.99 | 2.288 | 1.79 | 20.85 |

Pruning saves no measured training stage. The 4-block model gains
0.029 patch FID at nearly matched exposure. This is too small to
establish with one seed. The 1-block gap of 0.117 includes unequal
exposure. Dedicated training beats the shared prefix by 1.05 and
4.28 respectively. Neither one-block route has a comfortable margin
over bicubic, and both are much worse on whole-image metrics. Try
retaining depth at lower width and distilling with one-step targets.

## Round 3 · Number of teacher and student steps · 2026-12-15

Take raw 0000, one GPU per independent teacher/student pair. Test
online 30 versus 8 teacher evaluations at shift 2, separately for
one- and two-step students initialized from the teacher. The unit
Gaussian and source draws are synchronized by seed 111 up to the
shorter run length. One teacher target per example. Student prediction
is velocity from the endpoint back to the initial noise on a straight
path. Train at sigma 1 only for one step. For two steps use sigma
1 and 0.5 in equal numbers and sample with uniform steps. Batch 4,
AdamW 0.0003, warm up 50 steps and decay over the last half.
Include online teacher generation in all 1,800-second budgets.

| GPU | Run | Parent | Teacher steps | Student steps |
|---|---|---|---:|---:|
| 0 | 0008 | 0000 | 30 | 1 |
| 1 | 0009 | 0000 | 8 | 1 |
| 2 | 0010 | 0000 | 8 | 2 |
| 3 | 0011 | 0000 | 30 | 2 |

Teacher length is paired with power class in this first screen,
so the shorter teacher uses the slower cards. Report actual exposures.

### Teacher sweep before distillation

Same raw models on all of Axis v1 1k, Ay high RGB, no HFF, T1,
seed 0, Euler, same benchmark with `--label` to preserve the canonical
scores. 0002 also used `--effort 1`. Latency is batch-one sample time
excluding decoding. 0000 30 and 8 steps were timed on GPU 0.

| Model | Label | Steps / shift | Patch FID | FID | PSNR | ΔE | ms |
|---|---|---|---:|---:|---:|---:|---:|
| Decoded bicubic | — | — | 7.6734 | .973 | 32.04 | 1.541 | — |
| 0000 | canonical | 30 / 2 | 2.3533 | 1.839 | 30.21 | 1.917 | 204.72 |
| 0000 | teacher8 | 8 / 2 | 2.3855 | 1.623 | 30.55 | 1.821 | 54.89 |
| 0000 | init2 | 2 / 1 | 4.0817 | 1.671 | 31.06 | 1.696 | 16.08 |
| 0000 | init1 | 1 / 1 | 8.0329 | 2.833 | 30.77 | 1.779 | 8.89 |
| 0002 single block | canonical | 30 / 2 | 11.3517 | 5.779 | 28.39 | 2.474 | 20.98 |
| 0002 single block | cycle1_short | 8 / 2 | 9.9372 | 5.011 | 28.74 | 2.348 | 5.77 |

An eight-step 0000 teacher gives up only 0.032 patch FID, improves
the secondary metrics and uses 73% fewer evaluations. Shortening
the single-block shared model helps but leaves it behind bicubic.

### Matched draws on 32 Axis crops

The [CPU diagnostic](../../scripts/analysis/ar11_ayvae/coupling.py)
takes 32 evenly spaced Axis images, the central 16² LR codes and two
unit Gaussian draws each, seed 411. Use raw FP32 models at the stated
Euler step counts, T1, no HFF. Compare 32² normalized residuals,
without decoding. Spread is the RMS difference between draws divided
by √2. Its ratio measures how much the output changes with the input
noise. Correlation is the uncentered cosine of the between-draw
differences. MSE compares matched draws. These conditional statistics
are complementary to full Axis scores. They are sensitive to crop
context and do not assess the full distribution of possible images.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
script=scripts/analysis/ar11_ayvae/coupling.py
python -I "$script" 0000 --steps 30
python -I "$script" 0000 --steps 8 --references 0000_model_30_2
for run in 0008 0009 0010 0011; do
    for checkpoint in minute_05 minute_15 model; do
        python -I "$script" "$run" --checkpoint "$checkpoint" --references 0000_model_30_2 0000_model_8_2
    done
done
```

Relative to 0000 at 30 steps, the same checkpoint at eight gives
0.00925 MSE, 86.36% spread and 0.99798 correlation. The next table
compares students to **their own** teacher trajectory.

| Run | Teacher → student steps | MSE 5 min | MSE 15 min | Spread ratio at 15 min |
|---|---|---:|---:|---:|
| 0008 | 30 → 1 | .02266 | .01601 | .9771 |
| 0009 | 8 → 1 | .01644 | .01128 | .9903 |
| 0010 | 8 → 2 | .00948 | .00744 | .9835 |
| 0011 | 30 → 2 | .01688 | .01246 | .9786 |

At 15 minutes both two-step students have lower paired error than
their one-step controls. Both shortened teachers and their students
respond less strongly to changes in the noise. Most of the spread
difference originates in the sampler.

### Final coupling and compute

| Run | Updates | Pairs | Teacher image evaluations | Seconds | Own teacher MSE | Spread ratio | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0008 | 1,712 | 6,848 | 205,440 | 1,803.0 | .01024 | .9908 | .9931 |
| 0009 | 2,968 | 11,872 | 94,976 | 1,800.8 | .00717 | .9920 | .9936 |
| 0010 | 3,832 | 15,328 | 122,624 | 1,801.4 | .00335 | .9922 | .9970 |
| 0011 | 1,712 | 6,848 | 205,440 | 1,804.1 | .00545 | .9892 | .9964 |

One teacher image evaluation is a single forward on one sample.
The clock is checked every four updates, so the final group can
overrun by several seconds. The 8-step runs had 73–124% more
student draws despite using 40–54% fewer teacher evaluations.

### Axis v1 1k results

Raw, seed 0, Ay high RGB, no HFF, Euler T1. Shift 2 for the
teachers and uniform steps for students. Mean batch-one sample latency
excludes decoding. See the [sweep](#teacher-sweep-before-distillation)
for the corresponding zero-update scores.

| Run | Teacher → student steps | Patch FID | FID | PSNR | ΔE | ms |
|---|---|---:|---:|---:|---:|---:|
| 0000 | 30 | 2.3533 | 1.839 | 30.21 | 1.917 | 204.72 |
| 0000 | 8 | 2.3855 | 1.623 | 30.55 | 1.821 | 54.89 |
| 0008 | 30 → 1 | 2.5226 | 1.971 | 30.17 | 1.934 | 7.81 |
| 0009 | 8 → 1 | 2.5051 | 1.730 | 30.50 | 1.838 | 8.68 |
| 0010 | 8 → 2 | 2.4581 | 1.656 | 30.53 | 1.829 | 16.96 |
| 0011 | 30 → 2 | 2.4581 | 1.880 | 30.21 | 1.924 | 14.53 |

Patch FID is effectively tied across teacher lengths at each student
step count. Both two-step models gain a little versus one step at about
twice the inference cost. Prefer the 8-step teacher for the secondary
metrics and query count, pending replication. Use raw 0009 as the
compact-model teacher. Score early snapshots to check whether the
fixed time budget can be shortened.

## Round 4 · Compact one-step targets · 2026-12-15

All students start from scratch. Use the same online pairs from
0009, one teacher call per example, one GPU per trial including
teacher sampling, AdamW 0.0017 with 1,000 warmup updates and half-budget
decay. Noise and sample indices follow seed 114. Train two sizes
with narrower source projections and more depth than the earlier cuts.
For the velocity students the predicted residual is noise minus
velocity. For the endpoint students the head returns the clean
residual directly. Both regress to the same teacher endpoint in
normalized coordinates and use the same noise input.

| GPU | Run | Teacher | Width × depth | Source / condition width | Target |
|---|---|---|---|---|---|
| 0 | 0012 | 0009 | 192 × 10 | 128 / 320 | velocity |
| 3 | 0013 | 0009 | 192 × 10 | 128 / 320 | endpoint |
| 1 | 0014 | 0009 | 128 × 6 | 64 / 192 | velocity |
| 2 | 0015 | 0009 | 128 × 6 | 64 / 192 | endpoint |

The separate narrow student implementation accepted the full 0009
smoke state and reproduced its CPU output bitwise when instantiated
at full width. All student variants received nonzero output gradients.

The [paired diagnostic](../../scripts/analysis/ar11_ayvae/coupling.py)
uses the same 32 Axis v1 center crops and draws as round 3. Compare raw
one-step outputs at T1, no HFF, in normalized Ay residual coordinates
to 0009 on the identical noise. After five minutes, MSE and relative
spread were .13169 / .9127 for 0012, .12572 / .8970 for 0013,
.16226 / .8913 for 0014 and .14818 / .8937 for 0015. The endpoint
head returns channels-last output. The first CPU save attempt failed
on this layout. Making it contiguous and repeating the two saves fixed
the diagnostic. Training and evaluation did not use this script.

Use the [cost calculator](../../scripts/analysis/ar11_ayvae/cost.py)
for sets of deliverables, e.g. `python -I scripts/analysis/ar11_ayvae/cost.py 0009 0012 0014`.
It charges each shared ancestor once, includes all online teacher calls
in the training clock and reports warmup separately. With an early
snapshot such as `0009@5`, it charges the nominal five minutes and
bounds calls from the two surrounding step logs. Device initialization,
data encoding, benchmark time and CPU diagnostics are separate.

### Short teacher calibration on training crops

For raw 0000, compare matched unit Gaussian draws to the 30-step
Euler teacher at shift 2, no HFF. The [calibration
script](../../scripts/analysis/ar11_ayvae/calibrate_sampler.py)
uses FP32 CPU execution on 16 training crops of 16² low codes
(seed 143) and two draws each (seed 144). No decoding or Axis
targets. Take the first Euler step normally. Subsequently replace
velocity v by `v + c * (delta / previous_delta) * (v - previous_v)`
before the Euler update. This costs storage for one velocity, no
additional teacher evaluations. For c = 0.5 this is variable-step
Adams–Bashforth of order two.

| Calls | Shift | c | T | Matched MSE | Spread ratio | Correlation |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 2 | 0 | 1 | 0 | 1 | 1 |
| 8 | 2 | 0 | 1 | .009319 | .8613 | .9979 |
| 8 | 2 | 0 | 1.15 | .003881 | 1.0235 | .9973 |
| 8 | 2 | .50 | 1 | .001355 | 1.0432 | .9994 |
| 8 | 1.25 | .40 | 1 | .000804 | 1.0108 | .9997 |
| 6 | 1.25 | .45 | 1 | .001463 | 1.0060 | .9993 |
| 4 | 2 | 0 | 1 | .043321 | .7016 | .9871 |
| 4 | 1 | 0 | 1 | .027757 | .7633 | .9951 |
| 4 | 1 | .50 | 1 | .004216 | .9683 | .9982 |
| 4 | 1.25 | .50 | 1 | .003974 | .9798 | .9975 |
| 4 | 1.25 | .55 | 1 | .003784 | 1.0038 | .9976 |
| 3 | 1 | .60 | 1 | .007413 | .9473 | .9959 |
| 2 | 1 | .50 | 1 | .034153 | .7527 | .9916 |

These selected rows come from 28 settings including the reference.
The second sweep varied shift and correction around the best first
sweep. There is little evidence for choosing .55 over .50 from
these crops alone. Check three, four and eight corrected calls on
all Axis images, with a matching four-call Euler control. The
[evaluation adapter](../../scripts/analysis/ar11_ayvae/solver_probe.py)
uses the original graph and benchmark, recording sampler metadata
under `outputs/analysis/ar11_ayvae/solver_probe/`. With FP32 CPU replay
on the first two crops, four candidate samplers reproduced the
stored residuals bitwise.

```bash
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
script=scripts/analysis/ar11_ayvae/calibrate_sampler.py
python -I "$script" --steps 30
python -I "$script" --steps 8
python -I "$script" --steps 4 --shift 1.25 --correction 0.55
python -I "$script" --summary
AR11_PARENT=0000 AR11_CORRECTION=0.55 python -I research/ar11_ayvae/benchmark.py \
    scripts/analysis/ar11_ayvae/solver_probe.py --steps 4 --shift 1.25 --label short4
```

### Compact student fidelity to the one-step teacher

Raw 0009 teacher, all students one step, T1, no HFF. Same 32 paired
Axis crops as before. Final raw MSE is in original Ay latent units
against the HR code. For comparison, bilinear low codes gave .51284
and the teacher gave .36162. Lower variation can reduce this error.
Teacher MSE uses normalized residuals and matched seeds.

| Run | Updates | Teacher image calls | Teacher MSE 15 min | Teacher MSE final | Final spread ratio | Correlation | Raw MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0009 | — | — | — | 0 | 1 | 1 | .36162 |
| 0012 | 20,176 | 80,704 | .07552 | .05110 | .9609 | .9713 | .34930 |
| 0013 | 20,164 | 80,656 | .07576 | .05128 | .9585 | .9706 | .34959 |
| 0014 | 22,812 | 91,248 | .11910 | .09563 | .9273 | .9499 | .35126 |
| 0015 | 29,520 | 118,080 | .11524 | .09059 | .9258 | .9514 | .35030 |

The larger pair is tied at nearly identical exposure. 0015 gets
29.4% more updates than 0014 at equal time, so recheck that pair
with a card swap. A 0000 → 0009 → {0012, 0014} family costs
120.02 GPU minutes and 266,928 online teacher image evaluations.
With two cards available for the last stage the dependency chain is
90.02 minutes, excluding compilation, decoding and evaluation.

### Axis v1 1k results

Raw at one step, T1, seed 0, Ay high RGB, no HFF. The two depth-pruning
references use 30 Euler steps at shift 2. Latency is synchronized
batch-one per sample excluding decoding. Gain retained is the reduction
in patch FID from bicubic divided by 0009's reduction.

| Run | Active M | Target | Patch FID | Gain retained | FID | PSNR | ΔE | ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Decoded bicubic | — | — | 7.6734 | 0% | .973 | 32.04 | 1.541 | — |
| 0009 | 47.57 | velocity | 2.5051 | 100% | 1.730 | 30.50 | 1.838 | 8.68 |
| 0005 | 10.18 | pruned flow | 3.0557 | 89.3% | 2.252 | 29.90 | 2.009 | 54.56 |
| 0012 | 9.89 | velocity | 3.0844 | 88.8% | 2.265 | 30.31 | 1.901 | 3.37 |
| 0013 | 9.89 | endpoint | 3.0809 | 88.9% | 2.215 | 30.31 | 1.898 | 3.24 |
| 0007 | 3.48 | pruned flow | 6.9517 | 14.0% | 3.896 | 28.99 | 2.288 | 20.85 |
| 0014 | 2.65 | velocity | 4.3072 | 65.1% | 3.110 | 29.92 | 2.011 | 2.03 |
| 0015 | 2.65 | endpoint | 4.1622 | 67.9% | 2.929 | 29.95 | 1.998 | 1.94 |

The medium models reach roughly the patch FID of the pruned 30-step
model with better fidelity and about 17× lower sample time. At the
smallest size the combination of more blocks, reduced width and
one-step training is much better than the one-block cuts. No individual
change can be credited with the entire gain. Keep 0015 for distribution
matching and use 0013 and 0015 for direct teacher comparisons. At
120.02 GPU minutes, 0000 → 0009 → {0013, 0015} uses 293,712 teacher
image evaluations. A combined family must beat this cost at adequate
quality.

On saved Axis photos 0000–0007, [luma power](../../scripts/analysis/ar11_ayvae/texture.py)
relative to the original at 1/4–3/8 cycles per pixel drops from .975
on 0000 to .875 on 0009, .846 on 0013 and .821 on 0015. At 3/8–1/2
it rises from 1.074 to 1.135, 1.180 and 1.211 respectively. Ay oracle
gives 1.057 and 1.046 in these two bands. A simple boost of all fine
detail could make the highest band worse. Test a distribution loss.

### Rechecking the RF stage length

All 1,000 Axis v1 photos, Ay high RGB, raw RF checkpoints, no HFF,
uniform Euler, T1, seed 0. The minutes are from the start of RF,
after the 30-minute 0000 pretrain. These early weights used the
original 30-minute schedule, still at peak learning rate.

| Run | Teacher → student steps | RF minutes | Patch FID | FID | PSNR | ΔE |
|---|---|---:|---:|---:|---:|---:|
| 0000 | teacher, 8 / shift 2 | 0 | 2.3855 | 1.623 | 30.55 | 1.821 |
| 0008 | 30 → 1 | 15 | 2.6238 | 1.965 | 30.14 | 1.933 |
| 0008 | 30 → 1 | 30 | 2.5226 | 1.971 | 30.17 | 1.934 |
| 0009 | 8 → 1 | 5 | 2.5107 | 1.770 | 30.52 | 1.845 |
| 0009 | 8 → 1 | 15 | 2.6081 | 1.751 | 30.46 | 1.842 |
| 0009 | 8 → 1 | 30 | 2.5051 | 1.730 | 30.50 | 1.838 |
| 0010 | 8 → 2 | 15 | 2.5835 | 1.708 | 30.51 | 1.832 |
| 0010 | 8 → 2 | 30 | 2.4581 | 1.656 | 30.53 | 1.829 |

Use `--checkpoint minute_05 --label early_05` or the corresponding
15-minute arguments to reproduce. The five-minute 0009 result uses
12,800–19,200 teacher image calls against 94,976 for the full run.
The intermediate result is worse. Replicate with decay to the
five-minute mark, then use the remaining 25 minutes for compact
students sharing online queries. This tests a 60-minute total route.

### Short sampler validation on full Axis

Same 0000 raw weights, Axis v1 1k, Ay high RGB, seed 0, T1,
no HFF. Labels correspond to `solver_probe.py` above. Both the 30-step
and corrected four-step samples were timed on GPU 0. GPU 1 ran the
three-call test, GPU 2 the four-call control and GPU 3 the eight-call
test. The two 400 W cards have lower throughput.

| Label | Calls / shift / c | Patch FID | FID | PSNR | ΔE | ms |
|---|---|---:|---:|---:|---:|---:|
| Canonical | 30 / 2 / 0 | 2.3533 | 1.839 | 30.21 | 1.917 | 204.72 |
| teacher8 | 8 / 2 / 0 | 2.3855 | 1.623 | 30.55 | 1.821 | 54.89 |
| euler4 | 4 / 1.25 / 0 | 2.7106 | 1.606 | 30.73 | 1.770 | 32.56 |
| short3 | 3 / 1 / .60 | 2.3658 | 1.623 | 30.34 | 1.862 | 24.40 |
| short4 | 4 / 1.25 / .55 | 2.3476 | 1.681 | 30.22 | 1.895 | 27.80 |
| short8 | 8 / 1.25 / .40 | 2.3604 | 1.782 | 30.18 | 1.916 | 55.27 |

Use short4 where a close approximation to the old teacher is important.
It eliminates 86.7% of the calls, matches patch FID and PSNR within
.01 and is 7.36× faster at batch one. The four-step Euler control
shows the importance of the correction, with a trade against PSNR.
Also retain short3 and eight-step Euler as higher fidelity alternatives.
Check teacher changes through actual distillation. A sample speedup
cannot by itself establish the reduction in training time.

## Round 5 · Translators at matched image size · 2026-12-15

Keep both sides at 1024², raw Ay high RGB targets and the fixed
training-only 3×3 residual bases. Start from the multi-step generator
0000 and reset its input projection on the source encoder. Preserve the
input for noisy HR residuals and the base. Train at batch four with
seed 115, AdamW 0.0006 after 300 warmup steps and half-budget decay.

| GPU | Run | Source | Change from full transfer |
|---|---|---|---|
| 0 | 0016 | Qwen Image 2.1, 64×64² | full tuning, keep learned 2× |
| 3 | 0017 | Qwen Image 2.1, 64×64² | freeze time embedding and all 12 transformer blocks |
| 1 | 0018 | FLUX.2 small, 32×128² | pack into 128×64² before the source encoder |
| 2 | 0019 | FLUX.2 small, 32×128² | preserve 128² throughout and average the parent's four shuffle phases |

Both Qwen paths have identical initial predictions. The boundary-only
variant trains 11.62M of 47.68M parameters but still backpropagates
through the frozen layers. The two FLUX.2 variants have different
source computation and parameter counts. The residual base always
uses unpacked features. All path shapes and gradient masks passed
CPU tests. Frozen parameters received no gradients.

### Source alignment calibration for a later transfer comparison

[Fit a pointwise map](../../scripts/analysis/ar11_ayvae/alignment.py)
from normalized translator inputs to normalized 512² Ay codes. Use
1,024 random 4KLSDB training images, 128 positions per image, seed 121,
with the 2×2 packing convention for FLUX.2. Test on a separate 64
training images. No Axis frames, sampler, decoding or HFF.

| Source | R² to LR codes | R² to 0000 raw first-layer features | CPU fit seconds |
|---|---:|---:|---:|
| Channel means | 0 | 0 | — |
| Qwen Image 2.1 | .48578 | .49431 | .28 |
| FLUX.2 small, packed | .67045 | .70966 | .65 |

A naive bias fold into the first 3×3 convolution introduced relative
L2 errors of .0261 and .0220 from padded borders. Solve for a minimum
norm input shift that realizes the fitted bias **before** padding.
The relative discrepancy to an explicit pointwise map then falls
below 8e-7 for both. Use this initialization in the later test against
random projections. No change to the round 5 controls.

### Footprint of the one-step condition

In parallel with the translator trials, tested a post-training conversion
on one-step upscalers. The [fixed-time adapter](../../scripts/analysis/ar11_ayvae/fold.py)
either stores constant sigma-one modulation vectors or absorbs them
into the corresponding projections. For a normalized vector z, a
linear map applied to `z * (1 + scale) + shift` has equivalent weights
`W * (1 + scale)` and bias `b + W @ shift`. Multiply each output row
and bias by its residual gate. This works here because neither time
nor HFF varies. A production model with adjustable HFF would need to
keep its conditioning path or fix HFF and guidance during conversion.

Raw FP32 weights, two center crops on Axis v1 photos 0000 and 0032,
two paired draws each at T1, no HFF, one step. Relative L2 of the
predicted head versus the unmodified model. No decoder or retraining.

| Runs | Original parameters | Constant | Folded into affine layers | Max relative L2 over runs and conversions |
|---|---:|---:|---:|---:|
| 0009 | 47,565,288 | 32,622,056 | 32,593,640 | 4.46e-7 |
| 0012 and 0013 | 9,892,606 | 5,898,366 | 5,886,462 | 7.21e-7 |
| 0014 and 0015 | 2,646,764 | 1,626,476 | 1,621,612 | 7.58e-7 |

This removes 31–40% of stored parameters. Quantization of the modified
affine weights in bf16 can change the output. Verify the full benchmark
and actual latency before recommending this conversion.

### Source encoder dependence on context

On the usual 32 Axis v1 center crops, the five-minute Qwen 0016 and
0017 checkpoints scored 1.449 and 1.462 raw latent MSE with four
corrected calls, worse than .355 for their linear base. Eight plain
Euler calls, shift 2, gave 1.463 and 1.447. The FLUX.2 counterparts
0018 and 0019 gave .171 and .161 for four corrected calls, .158 and
.150 at eight Euler calls vs .182 for the base. This discrepancy led
to a [matched context test](../../scripts/analysis/ar11_ayvae/context.py).

Raw five-minute weights, FP32 CPU, four calls with shift 1.25, c=.55,
T1, no HFF. Axis v1 images 0000, 0322, 0644, 0999. Same four 32²
center codes and noise in each case. Test local inference with
full-frame GroupNorm moments in the source encoder, then with full-frame
source features cropped to the same bounds. The transformer still sees
only a crop in both variants. All columns are raw latent MSE relative
to the corresponding HR codes.

| Run | Base full image | Model full image | Center from full | Center alone | Full moments | Full features |
|---|---:|---:|---:|---:|---:|---:|
| 0016 | .3141 | .2349 | .2933 | 1.5163 | .3596 | .3217 |
| 0017 | .3141 | .3242 | .3996 | 1.4510 | .4455 | .4206 |
| 0018 | .1804 | .1198 | .1453 | .1975 | .1711 | .1654 |
| 0019 | .1804 | .1223 | .1479 | .1900 | .1707 | .1668 |

Replacing only the spatial normalization statistics reduces squared
disagreement with the full-frame prediction from 1.233 to .066 for
0016 and from 1.081 to .052 for 0017. This identifies a strong
dependence on image context. The tiny crops are outside the training
distribution. Use full 1024² scores for model selection. Check the
final weights and try position-wise normalization.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6
for run in 0016 0017 0018 0019; do
    python -I scripts/analysis/ar11_ayvae/coupling.py "$run" --checkpoint minute_05 --steps 4 --shift 1.25 --correction .55 --fidelity
    python -I scripts/analysis/ar11_ayvae/context.py "$run" --checkpoint minute_05 --decompose
done
```

Final raw weights at the same four-call settings on the same four
images confirm substantial context sensitivity. In particular, the
two Qwen variants reverse order when the center is run alone. On the
32 independent crops the raw MSE at four / eight calls was
1.226 / 1.216 for 0016 and 1.006 / .971 for 0017.

| Run | Base full image | Model full image | Center from full | Center alone | Full moments | Full features |
|---|---:|---:|---:|---:|---:|---:|
| 0016 | .3141 | .1628 | .2016 | 1.1741 | .3024 | .2366 |
| 0017 | .3141 | .2896 | .3609 | 1.0087 | .4187 | .3788 |
| 0018 | .1804 | .0856 | .1061 | .1649 | .1318 | .1242 |
| 0019 | .1804 | .0816 | .1014 | .1637 | .1264 | .1197 |

### Timed exposure

| Run | Total / trainable M | Updates | Pairs/s | Training peak GiB |
|---|---|---:|---:|---:|
| 0016 | 47.68 / 47.68 | 10,692 | 23.75 | 15.36 |
| 0017 | 47.68 / 11.62 | 18,172 | 40.38 | 11.12 |
| 0018 | 47.90 / 47.90 | 7,264 | 16.14 | 15.37 |
| 0019 | 43.58 / 43.58 | 8,780 | 19.51 | 15.66 |

Freezing the transformer improves throughput by 70% on the matched
500 W cards. The FLUX.2 same-grid model saw 21% more examples than
the packed model. Card 1 also trailed card 2 in round 4. Recheck
the FLUX.2 direction after a swap.

### Axis v1 1k results

Same-size 1024², raw weights, Ay high RGB output for translators,
30 Euler calls, shift 2, T1, seed 0, no HFF. Native rows use that
source's own decoder on the same codes. Model times exclude decoding.

| Run | Source | Patch FID | FID | PSNR | ΔE | Raw Ay MSE | 1 call ms | Sample ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ay oracle | Ay | .2945 | .185 | 38.44 | .837 | 0 | — | — |
| Qwen native | Qwen | 2.4406 | .595 | 35.84 | 1.054 | — | — | — |
| 0016 | Qwen full | .8065 | 1.194 | 33.28 | 1.457 | .15518 | 7.80 | 204.49 |
| 0017 | Qwen boundaries | 2.4754 | 2.964 | 30.26 | 2.021 | .26682 | 7.81 | 205.75 |
| FLUX.2 small native | FLUX.2 | .6808 | .780 | 36.53 | 1.123 | — | — | — |
| 0018 | FLUX.2 packed | .7299 | 2.091 | 34.36 | 1.737 | .07521 | 8.48 | 275.09 |
| 0019 | FLUX.2 same grid | .6809 | 1.884 | 34.58 | 1.652 | .07234 | 9.92 | 242.30 |

Full Qwen transfer closes 76.1% of the patch FID gap from native
to the Ay oracle. The boundary-only variant loses 1.669 patch FID
and 3.02 dB to full transfer despite higher throughput. Full transfer
also costs 2.56 dB and .403 ΔE relative to native. For FLUX.2, keeping
the source grid is the better first teacher by all quality metrics,
with no gain over native patch FID and a substantial loss on global
metrics. Its source path takes longer than packing in a single pass.
Use 0016 and 0019 for the first round of translator RF.

On Axis images 0000–0007, the 3/8–1/2 cycles per pixel power ratio
of Qwen rose from .493 native to 1.055 via 0016, but correlation to
the original fell from .193 to .084. For FLUX.2 the change was .907
to 1.013 and .456 to .331 through 0019. Texture statistics can improve
as the original high-frequency structure is lost. Evaluate less
stochastic translation as well as trying to shorten the tuning stage.

### Four-call translator teachers

Full Axis v1 1k, raw, Ay high RGB, seed 0, T1, no HFF. Labels
`short4_model` and `short4_minute_05` in the same [solver
adapter](../../scripts/analysis/ar11_ayvae/solver_probe.py). Four
calls, shift 1.25, c=.55. Earlier 30-call controls use shift 2, c=0.

| Run | Tuning minutes | Calls | Patch FID | FID | PSNR | ΔE | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen native | — | — | 2.4406 | .595 | 35.84 | 1.054 | — |
| 0016 | 30 | 30 | .8065 | 1.194 | 33.28 | 1.457 | 204.49 |
| 0016 | 30 | 4 | .7774 | 1.097 | 33.40 | 1.434 | 27.62 |
| 0016 | 5 | 4 | 1.4875 | 2.142 | 31.01 | 1.875 | 28.04 |
| FLUX.2 small native | — | — | .6808 | .780 | 36.53 | 1.123 | — |
| 0019 | 30 | 30 | .6809 | 1.884 | 34.58 | 1.652 | 242.30 |
| 0019 | 30 | 4 | .7009 | 1.937 | 34.42 | 1.823 | 32.22 |
| 0019 | 5 | 4 | 1.6797 | 4.823 | 30.53 | 3.063 | 33.17 |

Five minutes of tuning leaves a substantial gap on both tasks.
The shorter solver preserves patch FID well on the final teachers,
although FLUX.2 loses some color accuracy. Measure how much one-step
RF retains of good and weak teachers.

## Round 6 · Early teacher transfer into one step · 2026-12-15

Test a shorter translator adaptation stage by using the five-minute
or full snapshot as both initialization and frozen teacher for
one-step RF. Use four corrected calls, shift 1.25, c=.55, fixed
temperature 1 and seed 116 for training draws. All weights train,
including the source. Same 30-minute clock including teacher calls.
AdamW 0.0003 after 50 warmup steps, decay over the last half.
At this stage input and output are matched 1024² as in round 5.

| GPU | Run | Teacher | Source | Parent minutes |
|---|---|---|---|---:|
| 0 | 0020 | 0016 | Qwen | 30 |
| 3 | 0021 | 0016 | Qwen | 5 |
| 1 | 0022 | 0019 | FLUX.2 same grid | 30 |
| 2 | 0023 | 0019 | FLUX.2 same grid | 5 |

All four RF networks reproduced the corresponding parent outputs
bitwise on a CPU shape check with identical weights. Their second
stage receives fresh noise and indices after warmup.

### Matched draws at full resolution

For translators use `--full` in the [coupling script](../../scripts/analysis/ar11_ayvae/coupling.py)
to avoid the crop sensitivity. Eight evenly spaced Axis v1 photos,
each with two independent 1024² output draws, FP32 CPU models, seed
411, T1, no HFF. Teacher calls use shift 1.25, c=.55 and four
steps. One-step raw RF students use the identical noise. Report
normalized MSE to matched teacher residuals, relative spread and
correlation. Raw MSE compares Ay codes to original HR codes, without
decoding. Linear base raw errors were .29407 Qwen and .16384 FLUX.2.

| Student | Parent | Teacher raw MSE | Student minutes | Matched MSE | Spread ratio | Correlation | Student raw MSE |
|---|---|---:|---:|---:|---:|---:|---:|
| 0020 | 0016 final | .15526 | 5 | .01680 | .9888 | .9924 | .15940 |
| 0021 | 0016 at 5 min | .21935 | 5 | .01346 | .9923 | .9933 | .22199 |
| 0022 | 0019 final | .07213 | 5 | .01910 | .9894 | .9918 | .07465 |
| 0023 | 0019 at 5 min | .10799 | 5 | .01181 | .9917 | .9932 | .10935 |

A student can fit a weak teacher more closely and still reproduce
its errors. Averaging the two independent draws of the full 0016
and 0019 teachers reduces raw MSE to .12004 and .05601. This
motivates a temperature test at one call and comparison to direct
regression onto the ground truth.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6
script=scripts/analysis/ar11_ayvae/coupling.py
python -I "$script" 0016 --full --steps 4 --shift 1.25 --correction .55 --fidelity
python -I "$script" 0020 --full --checkpoint minute_05 --fidelity --references 0016_model_4_1.25_c0.55
```

Final coupling against each student's own teacher, same eight full
Axis images and settings. The last column is raw Ay MSE to the
ground-truth latent. Time spent generating teacher targets is part
of every run's 30-minute clock.

| Run | Updates | Teacher image calls | Matched MSE 15 min | Matched MSE final | Spread ratio | Correlation | Raw MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0020 | 6,244 | 99,904 | .01311 | .00693 | .9954 | .9954 | .15731 |
| 0021 | 6,240 | 99,840 | .01090 | .00723 | .9946 | .9956 | .21992 |
| 0022 | 3,988 | 63,808 | .01418 | .00621 | .9967 | .9953 | .07291 |
| 0023 | 5,132 | 82,112 | .00991 | .00533 | .9965 | .9960 | .10767 |

### Axis v1 1k results

Raw students, Ay high RGB, one step, T1, seed 0, no HFF. Teachers
are the corresponding raw four-call models at shift 1.25, c=.55.
The first number of each minutes pair is translator tuning time and
the second is RF. Native references use their own VAEs on the same
images. Latency excludes VAE decoding.

| Run | Source | Minutes | Patch FID | FID | PSNR | ΔE | ms |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen native | Qwen | — | 2.4406 | .595 | 35.84 | 1.054 | — |
| 0016 | Qwen | 30 + 0 | .7774 | 1.097 | 33.40 | 1.434 | 27.62 |
| 0020 | Qwen | 30 + 30 | .8141 | 1.162 | 33.31 | 1.450 | 7.90 |
| 0021 | Qwen | 5 + 30 | 1.5164 | 2.198 | 31.01 | 1.877 | 7.91 |
| FLUX.2 small native | FLUX.2 | — | .6808 | .780 | 36.53 | 1.123 | — |
| 0019 | FLUX.2 | 30 + 0 | .7009 | 1.937 | 34.42 | 1.823 | 32.22 |
| 0022 | FLUX.2 | 30 + 30 | .7252 | 2.020 | 34.37 | 1.829 | 9.80 |
| 0023 | FLUX.2 | 5 + 30 | 1.7045 | 4.936 | 30.53 | 3.056 | 10.21 |

Most of the cost in quality comes from stopping translator training
early. The stronger students lose .0367 and .0243 patch FID to their
teachers. Keep the 30-minute teacher budget in the first route.

### Reference training cost for the five deliverables

`python -I scripts/analysis/ar11_ayvae/cost.py 0009 0013 0015 0020 0022`
gives 240.06 GPU minutes and 457,424 teacher image evaluations for
the three one-step upscaler sizes and the two one-step translators,
including the shared 0000 pretrain. Warmup adds .79 GPU minutes.
Exclude hardware setup, data preparation, CPU diagnostics and the
evaluation runs. This isolates recipe cost from the cost of the
other research trials. Each translator starts from the multi-step base.
With four GPUs the stages fit in three waves taking 90.03 training
minutes total. The first wave trains 0000, the second 0009, 0016
and 0019, and the third 0013, 0015, 0020 and 0022.

### Shortening RF instead of translator tuning

Full Axis v1 1k, same settings, comparison of raw five-minute
snapshots to final weights. These weights were still at peak LR.

| Run | Tuning minutes | Patch FID 5 → 30 | FID 5 → 30 | PSNR 5 → 30 | ΔE 5 → 30 |
|---|---:|---|---|---|---|
| 0020 | 30 | .8371 → .8141 | 1.224 → 1.162 | 33.23 → 33.31 | 1.473 → 1.450 |
| 0021 | 5 | 1.5774 → 1.5164 | 2.283 → 2.198 | 30.87 → 31.01 | 1.896 → 1.877 |
| 0022 | 30 | .7651 → .7252 | 2.194 → 2.020 | 34.15 → 34.37 | 1.927 → 1.829 |
| 0023 | 5 | 1.7715 → 1.7045 | 5.176 → 4.936 | 30.30 → 30.53 | 3.181 → 3.056 |

Choosing 0020@5 and 0022@5 for the previous family gives 190.03 GPU
minutes (319,312–325,712 teacher image calls). On four available
cards the critical path is still about 90 minutes because 0013 and
0015 continue to train for the full half hour. A dedicated short
decay or combined translator RF might reduce the secondary loss.
Retain the full-length students as quality references.

### Fixed-time conversion on full Axis

Apply the [round 5 conversion](#footprint-of-the-one-step-condition)
to raw, one-step, T1, seed 0, no HFF upscalers. Use the same bf16
Ay high decoder and full Axis v1 1k. Compare unmodified weights
to those with the time condition folded into the affine layers.
The [timing check](../../scripts/analysis/ar11_ayvae/fold_latency.py)
uses 10 warmups and 100 measured draws of a single image on the
same card for each pair. The relative L2 error is on the raw
predicted Ay codes of the first 64 photos, eight per batch.

| Run | Parameters M | Patch FID | FID | PSNR | Relative L2 | Synchronized ms |
|---|---|---|---|---|---:|---|
| 0009 | 47.57 → 32.59 | 2.5051 → 2.5037 | 1.730 → 1.733 | 30.50 → 30.50 | .00562 | 7.804 → 7.523 |
| 0013 | 9.89 → 5.89 | 3.0809 → 3.0795 | 2.215 → 2.215 | 30.31 → 30.31 | .00750 | 3.462 → 3.249 |
| 0015 | 2.65 → 1.62 | 4.1622 → 4.1606 | 2.929 → 2.930 | 29.95 → 29.95 | .00719 | 1.963 → 1.894 |

The constant-vector variant on 0015 gives 4.1622 patch FID, 2.929
FID and 29.95 PSNR. Relative L2 .00419. The folded form saves 31–40%
of weights but only about 4–6% of latency. Full benchmark peaks
include conversion temporaries and were 279, 154 and 122 MiB.
Deployment memory savings beyond the weight count are unproven.
Consider this conversion for fixed settings. Preserve the unfused
version for further training and variable conditioning.

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -I scripts/analysis/ar11_ayvae/fold.py 0009 0012 0013 0014 0015
python -I scripts/analysis/ar11_ayvae/fold_latency.py 0015
AR11_PARENT=0015 AR11_FOLD=affine python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/fold.py
```

## Round 7 · Distribution matching on a small student · 2026-12-15

All lanes start from 0015 with the same optimizer reset and matched
generator draws (seed 117, batch 4, AdamW 5e-5, 50 warmup steps and
half-budget decay). Continue paired endpoint regression to 0009 as
a time-matched control. For distribution matching freeze 0000 for
the data score and initialize another copy of 0000 to learn the score
of the compact generator's outputs. The latter uses AdamW 1e-4.
All teacher and synthetic score calls count against the 30 minutes.

Following [Yin et al. on distribution matching](https://openaccess.thecvf.com/content/CVPR2024/papers/Yin_One-step_Diffusion_with_Distribution_Matching_Distillation_CVPR_2024_paper.pdf)
and [the two time-scale update in DMD2](https://proceedings.neurips.cc/paper_files/paper/2024/hash/54dcf25318f9de5a7a01f0a4125c541e-Abstract-Conference.html),
adapt the score difference to velocity prediction in conditional
latent space. Train the synthetic score by flow matching on detached
student outputs x, with independent Gaussian noise and uniform t in
[.02,.98]. At the intermediate sample z, use the detached generator
gradient `t * (v_data - v_synthetic) / mean_abs(z - t * v_data - x)`,
normalizing per image. The denominator has a 1e-4 floor. For the
paired variants add the gradient of half the mean squared error to
the matched 0009 output. No adversarial classifier or decoder loss
is used. The auxiliary scalar loss for this gradient cannot rank
generators. Check output scores, spread and paired error.

The synthetic update and generator gradient share a sample on the
last update of each group. Additional synthetic updates get fresh
draws. A scalar sign test and CPU graph checks on small tensors
verified that the score update leaves generator gradients empty
and that the generator step supplies an output gradient.

| GPU | Run | Paired target | Synthetic updates per generator step |
|---|---|---|---:|
| 0 | 0024 | 0009 | 0 |
| 3 | 0025 | 0009 | 1 |
| 1 | 0026 | 0009 | 5 |
| 2 | 0027 | none | 5 |

The 500 W pair first tests adding the distribution gradient to
paired training. The 400 W pair tests dropping paired regression
at a higher synthetic update ratio. Changes in update ratio also
change exposure. Include counts and treat near differences cautiously.

### Exposure and conditional spread

| Run | Generator steps | Synthetic score steps | Frozen teacher image calls | Peak GiB | Seconds |
|---|---:|---:|---:|---:|---:|
| 0024 | 33,872 | 0 | 135,488 | 2.92 | 1,800.18 |
| 0025 | 7,128 | 7,128 | 57,024 | 18.19 | 1,800.45 |
| 0026 | 1,296 | 6,480 | 10,368 | 18.19 | 1,805.04 |
| 0027 | 1,752 | 8,760 | 7,008 | 18.01 | 1,800.97 |

Each update uses four examples. Frozen calls include 0009 for
paired training and 0000 for distribution matching, per generator
step. The five-update variants also generate four additional
student batches for auxiliary training each step. The training clock
is checked every four generator steps. The largest overshoot here
is 5.04 seconds. Each route totals about 120 GPU minutes including
0000, 0009 and 0015. The 0015 initialization alone costs 90.

Same [coupling diagnostic](../../scripts/analysis/ar11_ayvae/coupling.py)
as round 4. Raw FP32, 32 fixed 256² Axis v1 crops, two draws, T1,
no HFF. Compare to the same Gaussian draw from 0009 (one step,
shift 1) and 0000 (30 Euler, shift 2). MSE is in standardized
residual units between samples. Spread is the ratio of RMS changes
under the second noise draw. Final column is raw Ay MSE to the
encoded HR image. The bilinear latent base gives .51284 there.

| Run | MSE to 0009 ↓ | Spread / 0009 | MSE to 0000 ↓ | Spread / 0000 | HR MSE ↓ |
|---|---:|---:|---:|---:|---:|
| 0015 | .09059 | .926 | .11164 | .793 | .35030 |
| 0024 | .08888 | .928 | .10965 | .795 | .35109 |
| 0025 | .09556 | .999 | .10892 | .855 | .37056 |
| 0026 | .09448 | .997 | .10802 | .854 | .37013 |
| 0027 | .11685 | 1.101 | .12031 | .944 | .40318 |

By five minutes the paired distribution gradients restored .992
and .995 of 0009's spread. Unpaired 0027 already reached 1.085.
Paired variants move closer to 0000 on this diagnostic but further
from 0009 and the HR target. Using five synthetic updates shows
little extra gain in spread.

### Axis v1 1k results

Raw bf16, no HFF, T1, evaluation seed 0. 0000 uses 30 Euler steps
at shift 2, all students one call at shift 1. The four new runs
have identical architecture and start from 0015. Batch-one timing
includes source encoding and excludes VAE decoding.

| Run | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | Raw Ay MSE ↓ | ms ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Ay high | — | Native | .2945 | .185 | 38.44 | .837 | — | — |
| Bicubic | — | Decoded Ay | 7.6734 | .973 | 32.04 | 1.541 | — | — |
| 0000 | — | Flow | 2.3533 | 1.839 | 30.21 | 1.917 | .28869 | 204.72 |
| 0009 | 0000 | One-step RF | 2.5051 | 1.730 | 30.50 | 1.838 | .25321 | 8.68 |
| 0015 | 0009 | 2.65M endpoint | 4.1622 | 2.929 | 29.95 | 1.998 | .26076 | 1.94 |
| 0024 | 0015 | Continue paired | 4.0949 | 2.878 | 29.97 | 1.993 | .26048 | 1.87 |
| 0025 | 0015 | Paired DMD, one update | 3.8313 | 2.881 | 29.84 | 2.034 | .27650 | 1.85 |
| 0026 | 0015 | Paired DMD, five | 3.8253 | 2.892 | 29.84 | 2.034 | .27626 | 1.89 |
| 0027 | 0015 | Unpaired DMD, five | 3.7353 | 3.017 | 29.62 | 2.102 | .30232 | 1.95 |

Adding a distribution gradient to paired training wins .264–.270
patch FID over the time-matched 0024. The cost is .13 dB of PSNR,
.041 ΔE and .016 raw latent MSE. Whole-image FID is close. Treat
0025 and 0026 as tied. The one-update version has much better
throughput. Removing paired regression gives the strongest patch
score, at a cost of .35 dB and .139 whole-image FID vs 0024.
All runs inherit paired training from 0015, including 0027.

On the first eight saved Axis images the [luma analysis](../../scripts/analysis/ar11_ayvae/texture.py)
finds third-band relative powers .824 / .874 / .871 / .953 for
0024–0027 vs .975 on 0000 and .087 bicubic. Third-band correlations
to HR are .100 / .098 / .098 / .093 vs .116 for 0000. The patch
gain accompanies more power with no evidence of improved agreement
with exact HR detail. The highest band remains above the reference
power in all four cases, at 1.198–1.216. Use these eight images as
a diagnostic only. Test a shorter refinement and controls with no
further training. For the next round try removing time earlier in
the upscaler chain by sharing targets between compact students.

### Controls for the change in noise response

Check whether adjusting the existing 0015 student is sufficient
to recover the spread and patch FID of distribution matching.
[Fit the controls](../../scripts/analysis/ar11_ayvae/match_spread.py)
on the first 12 of the 16 paired 4KLSDB crops in the [short solver
calibration](../../scripts/analysis/ar11_ayvae/calibrate_sampler.py).
Use two independent Gaussian draws per crop. Measure variation
by differencing the two predictions for each fixed source.

- Select the initial temperature on .90 to 1.65 in .05 steps
  to bring the global RMS difference closest to the teacher.
- Alternatively, regress the student's difference on the noise
  difference in channel space. Keep the orthogonal remainder.
  Transform the linear component to match the teacher's uncentered
  second moment of differences, subtracting the remainder's moment.
  Project a nonpositive target eigenvalue to zero. At inference,
  add the resulting 32×32 linear correction applied to the same
  input Gaussian at each site. This adds 1,024 coefficients and
  leaves the conditional mean unchanged in exact arithmetic.

[Numerical checks](../../scripts/analysis/ar11_ayvae/check_diagnostics.py)
recover a known variance change with different image-dependent means and
match a dense covariance change to less than 1e-6 relative error.
A check caught and fixed a wrong difference dimension in this new
diagnostic before Axis evaluation. Use the following corrected results.
The four held-out **training** crops are a small check of the fit,
separate from Axis. Spread is relative to each teacher at T1.

| Teacher | Method | Normalized MSE ↓ | Spread | Relative second moment error ↓ |
|---|---|---:|---:|---:|
| 0009 single step | 0015 default | .10902 | .955 | .131 |
| 0009 single step | T1.05 | .10983 | 1.003 | .112 |
| 0009 single step | Projection | .11084 | 1.025 | .118 |
| 0000 Euler 30, shift 2 | 0015 default | .11996 | .812 | .343 |
| 0000 Euler 30, shift 2 | T1.25 | .11643 | 1.018 | .157 |
| 0000 Euler 30, shift 2 | Projection | .11546 | 1.026 | .125 |

The calibration reuses 960 cropped 0000 image evaluations and adds
32 of 0009 plus 512 of 0015. These crops have 1/16 of the full
token count. Fitting the projection alone uses 0015 only at T1.
Reproduce with `python -I scripts/analysis/ar11_ayvae/match_spread.py 0015`
and `AR11_TARGET=0000 AR11_METHOD=projection python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/spread_probe.py`.
Use `AR11_TARGET=0009` and `AR11_METHOD=temperature` for the other settings.

On full Axis v1 1k, raw 0015 with a single network call, shift 1,
no HFF, seed 0. T1 except the temperature rows. Both projections
include just one additional 1×1 convolution.

| Run | Control | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms ↓ |
|---|---|---:|---:|---:|---:|---:|
| Bicubic | Decoded Ay | 7.6734 | .973 | 32.04 | 1.541 | — |
| 0015 | Default | 4.1622 | 2.929 | 29.95 | 1.998 | 1.94 |
| 0015 | T1.05 to match 0009 | 4.1811 | 2.933 | 29.89 | 2.015 | 1.86 |
| 0015 | Projection to match 0009 | 4.1933 | 3.042 | 29.81 | 2.042 | 1.87 |
| 0015 | T1.25 to match 0000 | 4.5568 | 3.030 | 29.55 | 2.120 | 1.95 |
| 0015 | Projection to match 0000 | 4.7997 | 3.499 | 29.46 | 2.157 | 1.95 |
| 0025 | Paired DMD | 3.8313 | 2.881 | 29.84 | 2.034 | 1.85 |

Matching the average spread to 0009 leaves the patch score near
0015 and fails to recover the DMD improvement. Trying to reach
0000's spread this way makes all image quality measures worse,
even when the small crop comparison shows improved teacher MSE.
Keep the unmodified model while testing shorter DMD refinement.
CPU calibration for these controls took 26.7 s in addition to
reused solver targets, with no training on the student.

### Single-call checkpoint packaging

The [local converter](../../scripts/analysis/ar11_ayvae/bundle.py)
packs the folded bf16 model and FP32 residual and source statistics.
Run `python -I scripts/analysis/ar11_ayvae/bundle.py 0009 0013 0015 0020 0022`.
The original model checkpoints and calibration dataset are only
needed for conversion. At load time use `load_bundle(path, device)`
with the same checkout including the immutable run definition.
Pass FP32 source codes and independent unit Gaussian noise of shape
[B,32,128,128]. It returns FP32 raw Ay RGB means. The decoder is
separate. Files stay local under `outputs/analysis/ar11_ayvae/bundles/`.

| File | Input | Parameters | File MiB |
|---|---|---:|---:|
| 0009_12_affine.safetensors | Low Ay | 32,593,640 | 62.19 |
| 0013_10_affine.safetensors | Low Ay | 5,886,462 | 11.25 |
| 0015_6_affine.safetensors | Low Ay | 1,621,612 | 3.10 |
| 0020_12_affine.safetensors | Qwen Image 2.1 | 32,704,232 | 62.68 |
| 0022_12_affine.safetensors | FLUX.2 small | 28,611,176 | 54.63 |

All five CUDA conversions reproduced every stored tensor and the
converted prediction on the first Axis image exactly after reload.
The [full Axis conversion comparison](#fixed-time-conversion-on-full-axis)
covers the three upscalers. The reload test alone does not establish
equality to the unfused network, which uses different bf16 rounding.

### Replacing a long trajectory with a fitted output projection

One alternative to RF uses a frozen raw 0000 teacher, no HFF, T1,
shift 2 and 30 Euler calls to generate paired training residuals.
Reuse the [solver calibration](../../scripts/analysis/ar11_ayvae/calibrate_sampler.py)
with seed 143. Fit with the [least squares script](../../scripts/analysis/ar11_ayvae/fit_readout.py)
on the first 12 training crops × two draws. Select the second noise level
by lowest matched MSE on the four remaining 4KLSDB crops, never on Axis.
This is a very small screen. All calibration runs used FP32 CPU execution.

Use the unit noise and sigma-one velocity as features. With a second
call, evaluate at `noise + (sigma - 1) * first_velocity` and include
its velocity. Regress the 30-step endpoint either on the same features
at one pixel or a 3×3 neighborhood. The two-call level sigma = .6 was
best on this grid of .2 to .8 with stride .1 for all four architectures.
The scalar fit has no intercept. The channel-wise, dense and spatial fits
use an intercept and .002 times the average diagonal as a ridge penalty.

| Model | One call MSE | One call spread | Two calls MSE | Two calls spread |
|---|---:|---:|---:|---:|
| 30-step reference | 0 | 1 | 0 | 1 |
| Scalar | .07454 | .9197 | .01775 | .9820 |
| Separate channels | .05772 | .9421 | .01454 | .9818 |
| Dense 1×1 | .05542 | .9481 | .01414 | .9826 |
| Dense 3×3 | .05187 | .9606 | .01372 | .9843 |

Charge 383.5 CPU wall seconds for the reused reference trajectories,
then 77.1 for the sweep and fitting on this host. Shared only for
these tests. The original targets account for 960 cropped image
calls, and the feature collection another 256. At 1/16th of the full
area each this is 76 full-image equivalents by token count. Measured
CPU times do not predict GPU wall time. Check the [inference
adapter](../../scripts/analysis/ar11_ayvae/readout_probe.py) with
`AR11_READOUT=spatial_0.6 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/readout_probe.py`.

Full Axis v1 1k, 1024², raw weights, T1, evaluation seed 0,
no HFF. Both fitted two-call methods use sigma 1 then .6. The
first two columns distinguish generating with a fitted output
projection on 0000 from training a separate RF model.

| Model | Sampler | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms ↓ |
|---|---|---:|---:|---:|---:|---:|
| Decoded bicubic | — | 7.6734 | .973 | 32.04 | 1.541 | — |
| 0000 | Euler 30, shift 2 | 2.3533 | 1.839 | 30.21 | 1.917 | 204.72 |
| 0000 | Corrected 4, shift 1.25, c=.55 | 2.3476 | 1.681 | 30.22 | 1.895 | 27.80 |
| 0009 | RF 1 | 2.5051 | 1.730 | 30.50 | 1.838 | 8.68 |
| 0010 | RF 2 uniform | 2.4581 | 1.656 | 30.53 | 1.829 | 16.96 |
| 0011 | RF 2 uniform | 2.4581 | 1.880 | 30.21 | 1.924 | 14.53 |
| 0000 | One call, 1×1 | 3.5153 | 2.640 | 30.12 | 1.996 | 8.66 |
| 0000 | One call, 3×3 | 3.3684 | 2.353 | 30.15 | 1.969 | 7.77 |
| 0000 | Two calls, 1×1 | 2.4404 | 2.105 | 30.19 | 1.938 | 16.17 |
| 0000 | Two calls, 3×3 | 2.4220 | 1.941 | 30.20 | 1.925 | 14.52 |

The two-call 3×3 readout adds 27,680 parameters and reaches
roughly the two-step RF patch quality without a separate GPU
training stage. It also reproduces 0011's PSNR and ΔE closely.
Whole-image FID trails both RF models and 0010 has better PSNR.
One-call projections leave a substantial gap to 0009. Compare
the two-call readouts to plain Euler, corrected Euler and a
single vector of three fitted coefficients at the same time grid.

### Translator noise temperature

Rerun the same round 6 one-step RF weights on full Axis v1 1k
with `--temperature 0.65 --label temperature_0.65` or the matching
0.85 settings. Raw bf16, shift 1, no HFF, seed 0. Lower temperature
scales the initial Gaussian, leaving sigma equal to one.

| Input | Run | Temperature | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | Raw Ay MSE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen Image 2.1 | Native | — | 2.4406 | .595 | 35.84 | 1.054 | — |
| Qwen Image 2.1 | 0020 | 1 | .8141 | 1.162 | 33.31 | 1.450 | .15463 |
| Qwen Image 2.1 | 0020 | .85 | .8717 | 1.083 | 33.60 | 1.393 | .13454 |
| Qwen Image 2.1 | 0020 | .65 | 1.0440 | 1.019 | 33.93 | 1.333 | .11399 |
| FLUX.2 small | Native | — | .6808 | .780 | 36.53 | 1.123 | — |
| FLUX.2 small | 0022 | 1 | .7252 | 2.020 | 34.37 | 1.829 | .07319 |
| FLUX.2 small | 0022 | .85 | .7122 | 1.850 | 34.61 | 1.761 | .06377 |
| FLUX.2 small | 0022 | .65 | .7180 | 1.682 | 34.87 | 1.686 | .05410 |

For FLUX.2 use .65 for the fidelity tradeoff in this sweep. The
patch scores are close and the half-decibel PSNR gain and ΔE
change are meaningful. For Qwen the .62 dB gain at .65 costs
.230 patch FID, so keep T1 as the patch-quality setting. Both
remain short of the fidelity of their native decoders. Preserve
T1 as the canonical comparison across training methods.

### Sensitivity to the image mix

Use the [paired feature cache](../../scripts/analysis/ar11_ayvae/paired_features.py)
and [paired FID analysis](../../scripts/analysis/ar11_ayvae/paired_fid.py)
for the same raw models and settings as round 7. Extract all 16
ordered native patches per photo again with the same CUDA Inception
model. An initial CPU extraction differed from the cached reference
by up to .00221 in the uncentered second moment and was discarded.
Re-extracting on CUDA matched the real moments to 3.2e-14 and all
three canonical patch FIDs to 1.1e-7 absolute error.

Perturb the weight of each photo jointly on the prediction and
ground truth sides of the empirical FID. Compute the derivative
from the two covariance matrices and means in FP64 with no ridge.
Subtract image derivatives between models before taking their
sample standard deviation divided by √1000. This estimates local
sensitivity to image composition with all 16 tiles from one photo
kept together. The [numerical test](../../scripts/analysis/ar11_ayvae/check_diagnostics.py)
agrees with central differences to 4e-8 on small synthetic datasets.
No correction for finite-sample bias, training seeds or selection
on Axis. This diagnostic cannot replace repeated runs.

| Change | Patch FID difference | Local SE | PSNR difference | Paired SE | Photos gaining PSNR |
|---|---:|---:|---:|---:|---:|
| 0024 → 0025 | −.2636 | .0167 | −.1333 | .0016 | 11 / 1,000 |
| 0024 → 0027 | −.3597 | .0322 | −.3466 | .0039 | 9 / 1,000 |
| 0025 → 0027 | −.0961 | .0177 | −.2133 | .0026 | 9 / 1,000 |

The PSNR tradeoff occurs across nearly the entire validation set.
The patch score changes are large relative to these local image
composition effects. Same Axis v1 1k, one call, shift 1, T1,
seed 0, raw bf16, no HFF. Reference 0024 has 4.0949 patch FID
and 29.97 dB. Reproduction after the canonical benchmarks:

```bash
for run in real 0024 0025 0027; do
    python -I scripts/analysis/ar11_ayvae/paired_features.py "$run"
done
OPENBLAS_NUM_THREADS=9 python -I scripts/analysis/ar11_ayvae/paired_fid.py 0024 0025 0027
python -I scripts/analysis/ar11_ayvae/paired_fid.py --reuse 0025 0027
```

## Round 8 · One 30-minute post-training stage for all three sizes · 2026-12-15

Test a 60 GPU minute recipe including the shared 0000 pretrain.
The [reference chain](#reference-training-cost-for-the-five-deliverables)
uses 120 minutes for the three one-step upscalers, 90 minutes on
the critical path. This round asks how much of that can be removed.

1. For 300 seconds update a full-size, one-call velocity student
   initialized from 0000 on matching noise and the frozen 0000
   teacher. Use AdamW 3e-4, 50 warmup steps and decay over the
   second half of this stage.
2. Freeze the resulting one-call network. Load its weights into
   the existing teacher graph and require the first replay to
   agree exactly with a direct call. Train 9.89M and 2.65M endpoint
   students from scratch on the same teacher labels for the
   remaining 1,500 seconds. AdamW 1.7e-3, 1,000 warmup steps and
   half-stage decay. Use the same architecture as 0013 and 0015.
   This stage pays for one teacher evaluation per pair, shared
   across both student paths. Both students receive an update
   every step. The two calls for the transition check also take
   place on the clock.

| GPU | Run | Seed | First-stage teacher sampler | Parent |
|---|---|---:|---|---|
| 0 | 0028 | 118 | Euler 8, shift 2 | 0000 |
| 3 | 0029 | 118 | Corrected 4, shift 1.25, c=.55 | 0000 |
| 2 | 0030 | 119 | Euler 8, shift 2 | 0000 |
| 1 | 0031 | 119 | Corrected 4, shift 1.25, c=.55 | 0000 |

Pair samplers within each power class. Relative card speed remains
a source of variation. Record exposures separately for both stages.
The three outputs are independent networks in one checkpoint, with
60.10M stored parameters. Effort names 100 / 20 / 5 select complete
47.57M / 9.89M / 2.65M models. Use only the full path at minute five.
CPU tests checked identical outputs after extracting the three networks
with the 0000, 0013 and 0015 states and gradient isolation during training.

First smoke passed training in both stages on all four cards.
The third inference width exceeded the compiler's default eight
specializations per block function. The three widths, two window
alignments and two inference batch sizes need twelve. Set that
allowance in the new run constructors before timing. No changes
to the benchmark, interface or earlier runs.

All four smoke runs then passed all three inference widths.
Timed launch 15:02:50 UTC. Initial training peak 15.64 GiB per
GPU with finite losses for all four runs.

### Exposure and transfer to the second stage

Each compact update in this round trains both small models. In
the reference row the count is separate for each. Include batch
four in teacher image calls. The eight extra image calls at each
stage transition for replay verification were timed and excluded
from supervision counts. All four training peaks reached 15.64 GiB.

| Run | RF updates | 20 / 5 updates | RF teacher calls | One-step calls | Total calls | Total GPU minutes with 0000 |
|---|---:|---|---:|---:|---:|---:|
| 0009 + 0013 + 0015 | 2,968 | 20,164 / 29,520 | 94,976 | 198,736 | 293,712 | 120.02 |
| 0028 | 740 | 13,624 each | 23,680 | 54,496 | 78,176 | 60.01 |
| 0029 | 1,044 | 13,616 each | 16,704 | 54,464 | 71,168 | 60.01 |
| 0030 | 644 | 11,928 each | 20,608 | 47,712 | 68,320 | 60.01 |
| 0031 | 708 | 9,124 each | 11,328 | 36,496 | 47,824 | 60.01 |

The 500 W pair completes almost exactly the same number of compact
updates. Four corrected calls buy 41% more RF updates than eight
Euler calls. On the 400 W pair, GPU 1 again trails GPU 2, with
23.5% fewer compact updates. Separate card effects from the change
in first-stage targets. Each full-size path in the final checkpoint
reproduced its minute-five residuals exactly on all diagnostic crops.

Same raw FP32 CPU [paired diagnostic](../../scripts/analysis/ar11_ayvae/coupling.py)
on 32 fixed center crops of Axis v1 photos with two draws, T1,
seed 411, no HFF. One-call generated endpoints compared with
the 30-step Euler trajectory of 0000 at shift 2. Values in each
cell are in descending order of active parameters. MSE is in
normalized residual units. HR columns are raw latent MSE to the
encoded HR image, with .51284 for the bilinear base.

| Run | MSE to 0000 | Spread / 0000 | HR MSE |
|---|---|---|---|
| 0028 | .02092 / .07700 / .12672 | .853 / .819 / .787 | .36160 / .34849 / .35090 |
| 0029 | .01253 / .06761 / .11658 | .993 / .956 / .927 | .40636 / .39122 / .39292 |
| 0030 | .02245 / .08010 / .12850 | .852 / .814 / .784 | .36202 / .34781 / .35016 |
| 0031 | .01465 / .07570 / .12473 | .991 / .953 / .921 | .40695 / .39231 / .39243 |

The four-call target retains substantially more noise response on
both seeds. It gives lower paired error to 0000 on all three
paths and higher reconstruction error to HR. Both medium students
retain 95.5–96.2% of their own one-step teacher's spread across
the four runs. For the tiny students that range is 92.0–93.3%.

### Axis v1 1k results

Raw at one call, shift 1, T1, seed 0, no HFF. Parent 0000 for
the full models, own frozen five-minute path for the compact
models. Independent 0013 and 0015 use 0009. Compare each size
with the same number of active parameters. Model latency at
batch one, including source encoding and excluding VAE decoding.

| Run | First-stage target | Active M | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Ay high | Native | — | .2945 | .185 | 38.44 | .837 | — |
| Bicubic | Decoded Ay | — | 7.6734 | .973 | 32.04 | 1.541 | — |
| 0009 | Euler 8, 30 min RF | 47.57 | 2.5051 | 1.730 | 30.50 | 1.838 | 8.68 |
| 0028 | Euler 8 | 47.57 | 2.5551 | 1.770 | 30.48 | 1.842 | 7.83 |
| 0029 | Corrected 4 | 47.57 | 2.4876 | 1.783 | 30.19 | 1.911 | 7.87 |
| 0030 | Euler 8 | 47.57 | 2.5472 | 1.762 | 30.49 | 1.843 | 9.10 |
| 0031 | Corrected 4 | 47.57 | 2.5173 | 1.784 | 30.19 | 1.911 | 9.13 |
| 0013 | Separate, 30 min | 9.89 | 3.0809 | 2.215 | 30.31 | 1.898 | 3.24 |
| 0028 | Euler 8 | 9.89 | 3.2506 | 2.310 | 30.25 | 1.914 | 3.26 |
| 0029 | Corrected 4 | 9.89 | 3.2083 | 2.325 | 29.98 | 1.982 | 3.25 |
| 0030 | Euler 8 | 9.89 | 3.2735 | 2.365 | 30.25 | 1.918 | 3.63 |
| 0031 | Corrected 4 | 9.89 | 3.3881 | 2.494 | 29.93 | 1.998 | 3.42 |
| 0015 | Separate, 30 min | 2.65 | 4.1622 | 2.929 | 29.95 | 1.998 | 1.94 |
| 0028 | Euler 8 | 2.65 | 4.6610 | 3.272 | 29.83 | 2.032 | 1.88 |
| 0029 | Corrected 4 | 2.65 | 4.6419 | 3.300 | 29.59 | 2.097 | 1.89 |
| 0030 | Euler 8 | 2.65 | 4.6808 | 3.259 | 29.82 | 2.034 | 1.98 |
| 0031 | Corrected 4 | 2.65 | 5.0107 | 3.426 | 29.52 | 2.115 | 1.93 |

The two short corrected runs bracket 0009's patch FID while
losing .31 dB. The two short Euler runs trail by .042–.050
with essentially the same fidelity. There is little reason to
spend 30 minutes on the full RF student at this scale. The
first stage of 0029 costs 35.01 GPU minutes including pretrain.

Jointly teaching the two compact models saves time, with a large
penalty on the smallest. On the matched 500 W pair 0029 and 0028
are close on both compact patch scores. 0028 retains more fidelity.
Relative to the separate models 0029 loses .1274 and .4797 patch
FID at medium and tiny size. GPU 1's lower exposure makes the
0031 comparison ambiguous. Try sharing all three models' targets
and weights, and revisit the tiny student with more updates per
unit time. Do not equate the halved cost with matched quality.

### Packaging all three efforts

Use `python -I scripts/analysis/ar11_ayvae/family_bundle.py 0028 0029 0030 0031`.
The [family loader](../../scripts/analysis/ar11_ayvae/family_bundle.py)
takes one local `NNNN_family.safetensors` in the analysis bundles
directory. Each file stores the source normalization once, plus
40,101,714 bf16 parameters after fixed-sigma folding. File size
76.53 MiB, with 32,593,640 / 5,886,462 / 1,621,612 active parameters.
These models share a training target and file, with independent
weights for each effort. Keep the corresponding run definition
in the checkout. Use `load_family(path)` and then call
`model(source, noise, effort)` with effort 100, 20 or 5. Set the
optional `effort` in the loader to materialize only one model.
See the [one-step format](#single-call-checkpoint-packaging)
for code units and noise shape. All four exports passed both
reload modes on CUDA, with tensors and outputs exactly matching
the folded models on Axis image 0000, seed zero.

### Cost with both translators

| Upscalers | Translators | GPU minutes | Critical minutes | Teacher image calls |
|---|---|---:|---:|---:|
| 0009 + 0013 + 0015 | 0020 + 0022 | 240.06 | 90.03 | 457,424 |
| 0029 | 0020 + 0022 | 180.05 | 90.03 | 234,880 |
| 0029 | 0020 + 0022 at five minutes | 130.02 | 65.01 | 96,768–103,168 |

Count shared 0000 once. On four cards the ideal schedule after
0000 is one card for 0029 and one each for the two translators.
Exclude warmup, data, calibration and scoring. Add eight
on-clock verification image calls for 0029. The 130-minute
alternative saves 45.8% but accepts the compact quality losses
above and [early RF translator scores](#shortening-rf-instead-of-translator-tuning)
.8371 and .7651. Reproduce this accounting with
`python -I scripts/analysis/ar11_ayvae/cost.py 0029 0020@5 0022@5`.

### Shorter distribution matching

Recheck the [round 7](#round-7--distribution-matching-on-a-small-student--2026-12-15)
five-minute snapshots at `--checkpoint minute_05 --label early_05`.
Same Axis v1 1k, one step, shift 1, raw, T1, seed 0, no HFF.
These checkpoints are still at the original peak rate.

| Run | Generator updates at 5 min | Patch FID 5 / 30 min ↓ | FID 5 / 30 min ↓ | PSNR 5 / 30 min ↑ | ΔE 5 / 30 min ↓ |
|---|---:|---|---|---|---|
| 0015 start | — | 4.1622 | 2.929 | 29.95 | 1.998 |
| 0024 continued paired | 5,600–5,700 | 4.1217 / 4.0949 | 2.902 / 2.878 | 29.97 / 29.97 | 1.998 / 1.993 |
| 0025 paired DMD 1 | 1,100–1,200 | 3.6937 / 3.8313 | 2.931 / 2.881 | 29.83 / 29.84 | 2.070 / 2.034 |
| 0026 paired DMD 5 | 200–300 | 3.7360 / 3.8253 | 2.910 / 2.892 | 29.87 / 29.84 | 2.031 / 2.034 |
| 0027 unpaired DMD 5 | 200–300 | 3.6335 / 3.7353 | 3.068 / 3.017 | 29.62 / 29.62 | 2.098 / 2.102 |

The five-minute checkpoints cost 95.02 GPU minutes each including
the original RF and small student training. All three DMD variants
score better on patch FID at five minutes than at 30. The
whole-image FID is slightly worse. The time-matched regression
control gets a little better with continued training. Try a short
paired refinement on the cheaper compact family including the
9.89M student. Confirm across initializations before choosing the
stage length.

### Comparing two-call solvers on a matched time grid

Same 0000, raw, T1, seed 0, no HFF, 1024² Axis v1 1k as in
the [projection test](#replacing-a-long-trajectory-with-a-fitted-output-projection).
All two-call methods evaluate at sigma 1 then .6. Use shift 1.5
for the Euler and corrected baselines. A scalar fit uses the same
three coefficients in all channels. The diagonal fit uses three
coefficients and one intercept per channel. Both are stored as
dense 1×1 projections by the diagnostic adapter for simplicity.

| Sampler | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms ↓ |
|---|---:|---:|---:|---:|---:|
| 30 Euler, shift 2 | 2.3533 | 1.839 | 30.21 | 1.917 | 204.72 |
| Two Euler | 4.6921 | 1.735 | 31.08 | 1.690 | 16.83 |
| Two corrected, c=.55 | 2.7385 | 2.896 | 30.28 | 1.878 | 14.49 |
| Scalar | 3.3347 | 4.335 | 29.74 | 2.046 | 14.01 |
| Diagonal | 2.4293 | 2.183 | 30.17 | 1.947 | 14.90 |
| Dense 1×1 | 2.4404 | 2.105 | 30.19 | 1.938 | 16.17 |
| Dense 3×3 | 2.4220 | 1.941 | 30.20 | 1.925 | 14.52 |

The scalar fit is inadequate despite low matched residual MSE.
A per-channel fit with only 128 independent coefficients closes
most of the patch gap. The 3×3 fit has the best whole FID among
the projections. Plain Euler has the highest PSNR and worst patch
FID. Varying the relative weights of the same three inputs is
enough to give very different quality tradeoffs. Test projections
on the trained translator teachers using full-image features.

```bash
for method in scalar diagonal; do
    AR11_READOUT=${method}_0.6 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/readout_probe.py
done
AR11_CORRECTION=0 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/solver_probe.py --steps 2 --shift 1.5 --label euler2
AR11_CORRECTION=0.55 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/solver_probe.py --steps 2 --shift 1.5 --label short2
```

## Round 9 · Width sharing during one-step distillation · 2026-12-15

Train all three paths simultaneously on the same online samples
from raw 0000. Use the four-call solver at shift 1.25, c=.55,
T1. The teacher takes four calls per image regardless of the
number of students. All students predict velocity at sigma one.
This removes the intermediate RF teacher in round 8 and gives
a 60 GPU minute recipe with a different allocation of updates.

All four start the full path from 0000. Use seed 119, batch
four, AdamW at 6e-4, 250 warmup steps and half-budget decay.
Accumulate gradients using weights .5 / .25 / .25 in descending
size order, clip the combined norm to one and take one optimizer
step. Inference extracts the selected model only. Same three
sizes as round 8. The two narrow paths retain 10 and 6 blocks
and their widths are 192 and 128.

| GPU | Run | Smaller paths | Sharing with full path | Stored M |
|---|---|---|---|---:|
| 0 | 0032 | Prefixes of 0000 | All weights | 47.57 |
| 3 | 0033 | Prefixes of 0000 | Block attention and MLP, including QK norms and relative biases | 54.36 |
| 1 | 0034 | Prefixes of 0000 | None | 60.10 |
| 2 | 0035 | Random initialization | None | 60.10 |

0032 and 0033 compare sharing the source, embedding, modulation
and output layers versus leaving those private on the 500 W
cards. 0034 and 0035 compare heavy width and depth pruning with
direct learning on the 400 W cards. The slower GPU 1 is assigned
to the pruned model. A small negative result there is ambiguous.

In the shared paths, slice the first channels separately within
each group of QKV, shift, scale and gate parameters. The small
input stems use 128 and 64 hidden channels. Use functional calls
into templates of the selected size. Serialize each shared tensor
once. CPU checks verified bitwise equality between extracted
networks and the training paths after a gradient update. A gradient
from the smallest path reaches only its active portion of shared
weights and leaves later blocks unused.

All train and inference smoke tests passed. Timed launch
15:47:58 UTC, first four updates finite. Initial peak memory
15.60–15.69 GiB. Narrow prefix initialization reduced initial
medium velocity error from 1.081 to .920 but increased it on
the tiny path from 1.081 to 1.241. Check final image quality
and exposure before drawing conclusions about pruning.

### Which paths compete for the same weights?

At minute 15, recompute each path's one-step velocity MSE
gradient separately for each of 12 full 4KLSDB training images
at 1024², FP32 CPU, seed 711. No optimizer updates. Use the same
source, noise and corrected four-call target from 0000 for all
three paths, shift 1.25, c=.55, T1, no HFF. Compare gradients on
the actual intersection of shared weights, preserving QKV and
modulation groups. Report the median cosine and the median ratio
of weighted gradient norms, smaller divided by larger. Reference
cosines are zero for orthogonal and one for aligned directions.
A ratio of one gives equal norm.

| Efforts | 0032 cosine | 0032 ratio | 0033 cosine | 0033 ratio |
|---|---:|---:|---:|---:|
| 100 and 20 | .356 | 1.17 | .397 | 2.13 |
| 100 and 5 | .158 | 1.90 | .196 | 4.49 |
| 20 and 5 | .496 | 1.87 | .396 | 2.55 |

No negative aggregate cosine in the 72 paired comparisons. The
full and tiny objectives agree least. On the intersecting block
weights in 0033, the tiny path gradient is over four times larger
despite the lower loss weight. Reducing the small paths' weights
or stopping their gradient into shared blocks merits a test.
Single-image gradients before clipping or AdamW give limited
information about long-run interference.

Reproduce with
`OMP_NUM_THREADS=9 python -I scripts/analysis/ar11_ayvae/gradient_agreement.py 0032 --checkpoint minute_15`
and repeat for 0033. The [script](../../scripts/analysis/ar11_ayvae/gradient_agreement.py)
also records measurements by layer group.

### Exposure and matched teacher draws

All trials finished in 1,800.2–1,801.6 seconds plus 9.2–9.3 s warmup.
Same clock as 0029, which reserved the first five minutes for its
full path. Every step in this round updates all three paths. Teacher
calls include four image evaluations per example.

| Run | Updates per path | Examples | Teacher calls | Peak GiB |
|---|---:|---:|---:|---:|
| 0032 | 4,904 | 19,616 | 78,464 | 15.60 |
| 0033 | 4,912 | 19,648 | 78,592 | 15.65 |
| 0034 | 3,284 | 13,136 | 52,544 | 15.69 |
| 0035 | 4,284 | 17,136 | 68,544 | 15.69 |

Fixed 32 Axis center crops × two Gaussian draws, FP32 CPU, seed
411, raw one-step models vs raw 0000 at 30 Euler steps, shift 2,
T1, no HFF. MSE in normalized residual units. Spread ratio is
relative to 0000, using RMS differences across the two draws.
Order is always full / medium / tiny.

| Run | Paired MSE ↓ | Spread ratio |
|---|---|---|
| 0000 reference | 0 / 0 / 0 | 1 / 1 / 1 |
| 0032 | .01580 / .10214 / .17279 | .991 / .941 / .901 |
| 0033 | .01348 / .09983 / .16883 | .995 / .943 / .900 |
| 0034 | .01039 / .10226 / .18943 | .998 / .943 / .894 |
| 0035 | .00999 / .13304 / .19012 | .998 / .920 / .895 |

The pruned medium path has 23.1% lower MSE with 23.3% fewer
updates than its independent scratch control. The tiny MSE
difference is below 1%. Shared weights slightly impair the
largest path in these diagnostics. Keep the matched card
comparison of 0032 and 0033 separate from the independent
pair.

```bash
python -I scripts/analysis/ar11_ayvae/coupling.py 0000
python -I scripts/analysis/ar11_ayvae/coupling.py 0034 --effort 20 --references 0000_model_30_2
```

At the final checkpoint the median cosines for 100/20, 100/5 and
20/5 are .379 / .195 / .495 in 0032 and .376 / .176 / .442 in
0033. Again no negative overall cosine in 72 comparisons. The
corresponding norm ratios grow to 2.90 / 6.10 / 2.53 and
3.91 / 11.24 / 3.17 respectively. This can also reflect the
full path getting closer to convergence.

### Round 9 results

All 1,000 Axis v1 photos, Ay high RGB decoder, raw weights, one
step at sigma one, T1, seed 0, no HFF. Axes are full / medium /
tiny. Parameter counts are 47.57 / 9.89 / 2.65M active before
folding. Compare approaches at equal 60 GPU minutes including
0000, except for the first row at 120 GPU minutes.

| Runs | Patch FID ↓ | FID ↓ | PSNR ↑ |
|---|---|---|---|
| 0009 / 0013 / 0015 | 2.5051 / 3.0809 / 4.1622 | 1.730 / 2.215 / 2.929 | 30.50 / 30.31 / 29.95 |
| 0029 sequential | 2.4876 / 3.2083 / 4.6419 | 1.783 / 2.325 / 3.300 | 30.19 / 29.98 / 29.59 |
| 0032 shared | 2.5134 / 4.1387 / 6.9076 | 1.819 / 3.150 / 4.546 | 30.18 / 29.64 / 29.08 |
| 0033 private boundaries | 2.5082 / 4.0509 / 6.7804 | 1.800 / 3.070 / 4.445 | 30.18 / 29.68 / 29.11 |
| 0034 independent pruned | 2.4857 / 4.1043 / 7.8355 | 1.779 / 3.109 / 5.014 | 30.19 / 29.66 / 28.93 |
| 0035 independent scratch | 2.4643 / 5.3111 / 7.7816 | 1.773 / 3.599 / 5.079 | 30.19 / 29.51 / 28.98 |

| Run | ΔE ↓ | Sample ms ↓ | Converted bf16 MiB |
|---|---|---|---:|
| 0029 | 1.911 / 1.982 / 2.097 | 7.87 / 3.25 / 1.89 | 76.53 |
| 0032 | 1.915 / 2.081 / 2.249 | 7.82 / 3.37 / 1.99 | 62.28 |
| 0033 | 1.912 / 2.071 / 2.238 | 7.87 / 3.39 / 2.00 | 65.64 |
| 0034 | 1.910 / 2.078 / 2.296 | 8.75 / 3.57 / 2.03 | 76.53 |
| 0035 | 1.909 / 2.125 / 2.276 | 9.12 / 3.73 / 2.06 | 76.53 |

Quality and wall times above use the extracted original paths
on the training card. The [family converter](../../scripts/analysis/ar11_ayvae/family_bundle.py)
preserves shared prefixes and stores constant modulation vectors
per path for 0032 and 0033. The independent models can absorb
modulation into adjacent projections. All four switchable
archives pass CUDA reloads and individual path extraction with
exact outputs vs their corresponding converted models. The
largest size saving vs 0029 is 18.6%.

**Keep the short intermediate teacher.** The cheap target
lets 0029 fit each compact model for 13,616 updates. 0033 gives
them 4,912 updates apiece, and even with private boundaries the
quality loss is large. There are also changes in rate and
parameterization. The poor independent controls show that width
sharing alone cannot account for this difference. Test pruned
initialization under the faster teacher. Prefix pruning is
promising at 9.89M, where it gains 1.21 patch FID in the
independent pair. At 2.65M the pruned model sees fewer updates
and the final patch result is slightly worse. Avoid generalizing
a seed-specific gain across all target sizes.

### Translator distillation by fitting the output

Can the [two-call projection](#replacing-a-long-trajectory-with-a-fitted-output-projection)
replace translator RF? Source GroupNorm can make short crops
unreliable, so fit again on full 1024² frames. Use 16 random
4KLSDB training images, two paired noise draws per source, and
a 32×32 latent region per full prediction. Fit on 12 images,
select by MSE on the other four. Use FP32 regression features
from the actual CUDA sampler at bf16 network precision. Teacher
targets are the 30-step Euler trajectory at shift 2, T1, no HFF.
Use the same noise seed and state for the short trajectory.
One call uses noise and initial velocity. Two calls add the
velocity at the Euler state for sigma .4, .5, .6, .7 or .8.
Compare shared scalar, channelwise, 1×1 and 3×3 weights. Fit
and evaluate using the existing standardized residual base.
The validation MSE here refers to teacher reproduction only.

| Parent | Pick for one call | MSE | Pick for two calls | MSE | GPU reservation s |
|---|---|---:|---|---:|---:|
| 0000 | 3×3 | .04157 | 3×3 at .6 | .00860 | 30.24 |
| 0016 Qwen | 3×3 | .03565 | 3×3 at .5 | .00445 | 26.43 |
| 0018 FLUX.2 packed | 3×3 | .05257 | Channelwise at .6 | .01115 | 28.09 |
| 0019 FLUX.2 native grid | 3×3 | .04972 | Channelwise at .6 | .01001 | 26.78 |

Times include loading, warmup, sample generation, CPU solve and
checks while holding one card. 1,152 image calls per fit plus
12 for exact replay of the last batch. The replay matched the
direct computation exactly for each selected projection. No
network updates.

Axis v1 1k, same RGB decoder throughout the translator rows.
Raw weights, T1, seed 0, no HFF. Native reference rows have no
sampler. Full teacher uses 30 Euler steps at shift 2. RF uses one
step at sigma one, where 5m indicates the early snapshot. Time
covers latent translation only, one sample including the source
encoder. Separate cards, times approximate.

| Source and weights | Calls | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Qwen native decode | — | 2.4406 | .595 | 35.84 | 1.054 | — |
| 0016 full teacher | 30 | .8065 | 1.194 | 33.28 | 1.457 | 204.49 |
| 0016 projection | 1 | 1.0441 | 1.350 | 33.09 | 1.499 | 7.81 |
| 0016 projection | 2 | .8381 | 1.197 | 33.28 | 1.456 | 14.52 |
| 0020 RF 5m | 1 | .8371 | 1.224 | 33.23 | 1.473 | 7.82 |
| 0020 RF | 1 | .8141 | 1.162 | 33.31 | 1.450 | 7.90 |
| FLUX.2 small native decode | — | .6808 | .780 | 36.53 | 1.123 | — |
| 0019 full teacher | 30 | .6809 | 1.884 | 34.58 | 1.652 | 242.30 |
| 0019 projection | 1 | .9122 | 2.528 | 33.83 | 2.071 | 9.44 |
| 0019 projection | 2 | .7261 | 2.006 | 34.27 | 1.880 | 16.63 |
| 0022 RF 5m | 1 | .7651 | 2.194 | 34.15 | 1.927 | 9.73 |
| 0022 RF | 1 | .7252 | 2.020 | 34.37 | 1.829 | 9.80 |

Two network calls approach five-minute RF on Qwen and full RF
on FLUX.2 for patch FID. One call with the fitted projection is
markedly worse. With 0029, 0016 and 0019 the five-output recipe
uses 120.02 GPU minutes of training and .89 of projection fitting.
That saves 49.6% vs 240.06. The critical path is 60.45 minutes
with three workers after the base. Count 71,168 teacher image
evaluations in training plus eight checks and 2,328 more calls
for the two calibrations. This assumes two translator calls
are acceptable. Keep RF as the one-call choice.

```bash
python -I scripts/analysis/ar11_ayvae/fit_full_readout.py 0016
AR11_FULL_PARENT=0016 AR11_READOUT=2 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/readout_probe.py
python -I scripts/analysis/ar11_ayvae/recipes.py --recipe readout 0029:100 0029:20 0029:5 0016/readout2 0019/readout2
```

Repeat with 0019 and with `AR11_READOUT=1`. Operating settings
are selected from the fit summary by call count. Each calibration
checks the parent checkpoint hash.

### Translator controls without Steppe training

Use the frozen source VAE and the same frozen Ay high RGB
decoder. First predict Ay codes with only the training-set
3×3 residual base. Then try the full path of native decode,
take RGB, clip to [0,1] and re-encode with the Ay high RGB
encoder. No byte conversion between these operations. The
Qwen source uses opaque alpha. No sampler on these controls.
Axis v1 1k, same 1024² images, no HFF. Compare to the raw
one-step RF models at T1, seed 0. Translation latency ends at
the predicted Ay codes. Native rows reconstruct each source
directly and have no corresponding translation time or raw
Ay error.

| Source and path | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | Ay MSE ↓ | ms ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Qwen native | 2.4406 | .595 | 35.84 | 1.054 | — | — |
| Qwen 3×3 base | 12.1735 | 13.999 | 26.32 | 3.369 | .29975 | .096 |
| Qwen via RGB | 1.4462 | .707 | 35.82 | 1.103 | .07357 | 240.40 |
| Qwen RF 0020 | .8141 | 1.162 | 33.31 | 1.450 | .15463 | 7.90 |
| FLUX.2 small native | .6808 | .780 | 36.53 | 1.123 | — | — |
| FLUX.2 3×3 base | 14.8105 | 20.843 | 24.61 | 5.714 | .16497 | .071 |
| FLUX.2 via RGB | .8342 | .911 | 36.43 | 1.131 | .03822 | 119.50 |
| FLUX.2 RF 0022 | .7252 | 2.020 | 34.37 | 1.829 | .07319 | 9.80 |

The regression gives a useful residual base but a poor image.
Routing through RGB nearly preserves native reconstruction PSNR
and improves whole FID and color over the RF models. It is
12–30× slower. Patch FID strongly favors the generative models
on Qwen while PSNR favors RGB by 2.51 dB. Include both axes in
the deterministic translator comparison.

```bash
AR11_SOURCE=qwen AR11_METHOD=rgb python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/translation_reference.py
```

Repeat with `flux` and with `AR11_METHOD=linear`.

## Round 10 · Distribution matching on both compact paths · 2026-12-15

Can short DMD repair the 60-minute family from round 8? Both
compact students in a run get one update each step, using the same
source, noise and paired full-size prediction. The teacher and
the two student initializations are the three paths from the
specified round 8 checkpoint. The full path stays frozen and is
saved without changes for effort switching.

| GPU | Run | Family parent | Objective |
|---|---|---|---|
| 0 | 0036 | 0028 | Paired continuation |
| 3 | 0037 | 0028 | Paired + DMD |
| 2 | 0038 | 0029 | Paired continuation |
| 1 | 0039 | 0029 | Paired + DMD |

Follow [round 7](#round-7--distribution-matching-on-a-small-student--2026-12-15)
with one synthetic update per student. Each synthetic score starts
from a separate copy of the full 0000 model. Share the frozen 0000
data score and the auxiliary Gaussian and time draws, with separate
evaluations at the two students' noisy outputs. This adds two
frozen score calls per image to the single shared paired target.
Neither synthetic score is needed at inference. The 500 W pair
tests refinement of the lower-spread teacher. The 400 W pair tests
the higher-spread teacher, with distribution matching assigned
to the slower card. Compare objectives within a pair.

Batch four, seed 130, AdamW generator rate 5e-5 with 50-step
warmup and decay across the second half. Each auxiliary uses
AdamW 1e-4. Clip gradients separately at one. Save the two-, five-
and fifteen-minute marks with actual time and call counts. Score
the early DMD checkpoints to evaluate the shorter recipe, plus
canonical 30-minute endpoints. CPU tests on the actual student
initializations with reduced synthetic models verified paired
targets, finite updates, and gradient isolation from the frozen
teachers. Check the real peak memory with both full score models
on GPU.

All four training and inference smoke tests passed. Timed launch
16:37:10 UTC. First four steps finite. The continued regression
runs peak at 6.80 GiB and distribution matching at 22.61 GiB.
In each pair the initial four-step average MSE agrees within
5e-6 absolute on both outputs. Verify every saved full-path
tensor remains identical to the round 8 parent.

### Paired full-frame response at five minutes

The two- and five-minute snapshots of all four runs preserved
the entire 100% branch bit for bit. Probe eight fixed full Axis
images, two draws, FP32 CPU, seed 411, T1, no HFF. Compare to
the appropriate raw one-call full path in 0028 or 0029. Spread
ratio uses RMS variation from the two draws. Teacher MSE is in
standardized residuals and target MSE in raw Ay units. Order
is medium / tiny. Small diagnostic, no Axis model selection
from these eight images.

| Run | Spread ratio | Teacher MSE | Target MSE |
|---|---|---|---|
| 0028 full reference | 1 | 0 | .25569 |
| 0028 compact | .972 / .951 | .03025 / .06193 | .25731 / .26480 |
| 0036 regression | .971 / .952 | .02989 / .06141 | .25701 / .26475 |
| 0037 DMD | 1.051 / 1.022 | .03761 / .07075 | .27426 / .28083 |
| 0029 full reference | 1 | 0 | .29228 |
| 0029 compact | .972 / .953 | .03288 / .06730 | .29225 / .29838 |
| 0038 regression | .972 / .953 | .03261 / .06704 | .29214 / .29854 |
| 0039 DMD | 1.003 / .961 | .03976 / .07464 | .30218 / .30279 |

The student variation increases more for the 0028 teacher.
This occurs with higher error against the teacher and HR codes.
The same direction holds on separate 32 center crops, but
absolute values differ. For example, 0037 tiny goes from
.923 to .991 on the crops and .951 to 1.022 on full frames.
Rely on full Axis for decoded metrics.

```bash
python -I scripts/analysis/ar11_ayvae/coupling.py 0028 --full --effort 100 --fidelity
python -I scripts/analysis/ar11_ayvae/coupling.py 0037 --checkpoint minute_05 --effort 5 --full --references 0028_model_1_1_e100 --fidelity
```

### Measured cost of refinement

All 15-minute and final full-width tensors also passed bitwise
checks against the parent. There are 12.54M trainable generator
weights in both variants. DMD adds two separate 47.57M score
networks during training only. Each update steps both smaller
generators. Fixed calls count teacher image evaluations for both
the paired target and data scores. Each synthetic score step
processes four images.

| Run | Seconds | Warmup s | 5m updates | Final updates | Fixed calls | Synthetic updates |
|---|---:|---:|---:|---:|---:|---:|
| 0036 | 1800.3 | 8.39 | 2,728 | 16,340 | 65,360 | 0 |
| 0037 | 1801.5 | 11.54 | 592 | 3,540 | 42,480 | 7,080 |
| 0038 | 1800.1 | 8.34 | 2,404 | 14,336 | 57,344 | 0 |
| 0039 | 1803.1 | 11.58 | 408 | 2,392 | 28,704 | 4,784 |

Regression takes 4.6× as many steps as DMD on the 500 W pair.
The 400 W ratio is 6.0× and includes a slower GPU for DMD.
At the nominal five-minute point the DMD runs had used 301.15
and 302.91 seconds for 7,104 and 4,896 fixed teacher calls.

### Round 10 results

All 1,000 Axis v1 photos, Ay high RGB decoder, raw one-step
weights, sigma one, T1, seed 0, no HFF. Pairs are medium
9.89M / tiny 2.65M. The full path was frozen and scored
2.5551 patch FID in both children of 0028 and 2.4876 in
both children of 0029, matching the parents. Time is
synchronized batch one, excluding the decoder.

| Run | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | Sample ms ↓ |
|---|---|---|---|---|---|
| 0028 reference | 3.2506 / 4.6610 | 2.310 / 3.272 | 30.25 / 29.83 | 1.914 / 2.032 | 3.26 / 1.88 |
| 0036 regression | 3.2006 / 4.5459 | 2.255 / 3.193 | 30.28 / 29.86 | 1.906 / 2.022 | 3.24 / 1.88 |
| 0037 DMD | 2.9463 / 4.2661 | 2.276 / 3.203 | 30.13 / 29.72 | 1.949 / 2.067 | 3.23 / 1.86 |
| 0029 reference | 3.2083 / 4.6419 | 2.325 / 3.300 | 29.98 / 29.59 | 1.982 / 2.097 | 3.25 / 1.89 |
| 0038 regression | 3.1468 / 4.5618 | 2.274 / 3.232 | 30.00 / 29.62 | 1.976 / 2.088 | 3.65 / 1.97 |
| 0039 DMD | 2.9860 / 4.3108 | 2.308 / 3.268 | 29.95 / 29.57 | 1.995 / 2.108 | 3.44 / 1.93 |

Relative to continued regression, both DMD runs improve patch
FID at both sizes despite fewer updates. Improvements are
.2543 and .2798 for 0037, .1608 and .2510 for 0039. The
tradeoff is .05–.15 dB of PSNR and slightly worse whole
FID and ΔE. The DMD medium results beat the initial dedicated
3.0809 student 0013 in patch FID. Neither tiny endpoint
reaches the dedicated 4.1622 student 0015. These endpoints
bring the full three-size training cost to 90 GPU minutes.

### Early stopping depends on size

Same Axis v1 1k raw one-step protocol and medium / tiny order,
T1, no HFF. Early checkpoints are snapshots while the generator
rate is still 5e-5. The parent rows and final comparisons appear
in the preceding table.

| Run | Minutes | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ |
|---|---:|---|---|---|---|
| 0036 regression | 5 | 3.2265 / 4.6220 | 2.322 / 3.266 | 30.26 / 29.81 | 1.914 / 2.033 |
| 0037 DMD | 2 | 3.0312 / 4.4441 | 2.387 / 3.959 | 30.08 / 28.52 | 1.960 / 2.444 |
| 0037 DMD | 5 | 2.8710 / 4.3889 | 2.399 / 3.617 | 29.99 / 29.27 | 2.039 / 2.268 |
| 0038 regression | 5 | 3.1673 / 4.5880 | 2.307 / 3.287 | 30.00 / 29.60 | 1.979 / 2.092 |
| 0039 DMD | 2 | 2.9136 / 4.6505 | 2.422 / 4.159 | 29.89 / 28.11 | 2.037 / 2.574 |
| 0039 DMD | 5 | 2.8900 / 4.3991 | 2.485 / 3.870 | 29.81 / 29.08 | 2.103 / 2.328 |

The medium path has its best patch FID in both five-minute DMD
rows. The tiny path loses 1.31–1.48 dB vs its parent at two
minutes. Both whole-image FID and color also suffer. The
five-minute checkpoint recovers part of this and the endpoint
recovers more. This differs from [round 7](#shorter-distribution-matching),
which started at a better independently trained tiny model.
Test a dedicated decay over the last half of five minutes and
save the small students immediately before DMD for comparison.

Both early DMD families fit in 76.53 MiB after fixed-time
conversion and pass exact CUDA reload checks. With the two-call
translator projections, 0037 at five minutes gives 125.92 GPU
minutes total and 65.03 on the critical path. The equivalent
0039 recipe costs 125.96 and 65.06. The two unshortened DMD
recipes cost 150.93 and 150.96. For one-call translators, using
the five-minute 0020 / 0022 RF snapshots with 0037 at five
minutes costs 135.04. A five-minute DMD pass can finish during
the concurrent translator RF stage.

```bash
python -I research/ar11_ayvae/benchmark.py research/ar11_ayvae/runs/run_0037.py --checkpoint minute_05 --effort 20 --label early_05_e20
python -I scripts/analysis/ar11_ayvae/family_bundle.py 0037 --checkpoint minute_05
python -I scripts/analysis/ar11_ayvae/recipes.py --recipe refined 0028:100 0037:20/early_05_e20 0037:5/early_05_e5 0016/readout2 0019/readout2
```

Repeat the benchmark with effort 5 and label `early_05_e5`.
Use `minute_02` and `early_02_e5` for the two-minute DMD sample.

### Color drift during short DMD

On the eight examples stored by the benchmark, compute the
average RGB error vector over all pixels and frames. Its mean
square across the three channels is the part of global pixel
MSE due to a single additive cast. This is diagnostic only.
Raw tiny paths, one step, T1, seed 0, no HFF, 1024² Axis
images 0000–0007. Pixel MSE columns in thousandths for values
in [0,1]. The RGB differences in the last column are reported
in byte units, generated minus reference.

| Run | Minutes | Pixel MSE × 1000 | Cast MSE × 1000 | RGB mean error |
|---|---:|---:|---:|---|
| 0028 | Parent | 1.6082 | .0022 | −.20 / −.15 / −.60 |
| 0037 | 2 | 1.7897 | .1202 | 2.09 / 2.96 / 3.21 |
| 0037 | 5 | 1.7420 | .0254 | 1.00 / −.13 / −1.98 |
| 0037 | 30 | 1.6528 | .0010 | −.10 / −.02 / −.42 |
| 0029 | Parent | 1.6892 | .0009 | −.24 / −.19 / −.28 |
| 0039 | 2 | 2.0579 | .3018 | 5.14 / 4.43 / 3.59 |
| 0039 | 5 | 1.7916 | .0506 | −.04 / 1.60 / 2.71 |
| 0039 | 30 | 1.7006 | .0002 | −.12 / −.08 / −.15 |

A large fraction of the extra pixel MSE at two minutes is
consistent with uniform color drift on this small sample.
Test a correction that needs no decoder or full teacher.
Estimate one constant offset per Ay channel from the mean
difference between 96 4KLSDB targets and one-step predictions.
Use full frames, T1, seed 719 and FP32 CPU. No Axis values in
the fit. Test on a separate 32 training frames drawn by the
same procedure. This measures the MSE between spatial means
in the raw latent space.

| Tiny run | Minutes | Original | Corrected | Improved of 32 | CPU s |
|---|---:|---:|---:|---:|---:|
| 0037 | 2 | .002024 | .001088 | 31 | 129.75 |
| 0037 | 5 | .001518 | .001033 | 31 | 139.33 |
| 0039 | 2 | .002419 | .001204 | 32 | 127.13 |
| 0039 | 5 | .001981 | .001190 | 32 | 135.08 |

```bash
OMP_NUM_THREADS=7 python -I scripts/analysis/ar11_ayvae/color_shift.py 0039 --checkpoint minute_02
OMP_NUM_THREADS=7 python -I scripts/analysis/ar11_ayvae/color_shift.py 0039 --checkpoint minute_02 --fit
```

## Round 11 · Initialize translators by fitting the input projection · 2026-12-15

Test a cheaper path to a good translator by preserving the learned
source features of an Ay upscaler. Fit the [pointwise alignment
from round 5](#source-alignment-calibration-for-a-later-transfer-comparison)
using 1,024 random 4KLSDB sources and 128 positions per image. Fold
the weights into the original input convolution. A fixed per-channel
shift before the convolution preserves the bias at padded edges.
The fit, composition and weight transfer are timed as part of the
1,800 seconds. Fit seed 121. The separate 3×3 residual base for
predicting high-resolution Ay codes is unchanged.

| GPU | Run | Source | Parent | Random-projection control |
|---|---|---|---|---|
| 0 | 0040 | Qwen Image 2.1 | 0000 | 0016 on GPU 0 |
| 3 | 0041 | Qwen Image 2.1 | 0009 | — |
| 1 | 0042 | FLUX.2 small packed | 0000 | 0018 on GPU 1 |
| 2 | 0043 | FLUX.2 small packed | 0009 | — |

Use full-network flow matching with seed 115, batch four, rate
6e-4, warmup 300 steps and half-budget decay, as in round 5.
The two starting points reflect both branches of the production
plan. Starting at 0009 only makes sense if the one-step
upscaler already exists. Both return to ordinary continuous-time
training on real targets. Check at five minutes as well as the
endpoint. Use full images, including all source normalization
statistics, for the key comparisons.

The four smoke tests passed. Timed launch 17:23:22 UTC. Initial
peak allocation 15.36–15.37 GiB. First four mean training losses
were 1.9991 / 1.7728 for Qwen from 0000 / 0009 and 2.1813 /
1.8859 for packed FLUX.2. The distilled initialization starts
with lower flow loss on these few batches. Measure the endpoint
and early full-frame images before interpreting this result.

### Transfer learning curves on full-frame latents

FP32 CPU, raw weights, four corrected calls at shift 1.25,
c=.55, T1, no HFF. Eight complete Axis frames × two noise
draws, seed 411. Raw Ay MSE vs the 1024² means. Compare
within a source and use the same GPU for initialization
comparisons. The regression base needs no sampling.

| Source | Run | GPU | 5 min | 15 min | 30 min |
|---|---|---|---:|---:|---:|
| Qwen 3×3 base | — | — | .29407 | .29407 | .29407 |
| Random from 0000 | 0016 | 0 | .21935 | .17398 | .15526 |
| Fit from 0000 | 0040 | 0 | .21972 | .18320 | .15528 |
| Fit from 0009 | 0041 | 3 | .21838 | .17665 | .15525 |
| FLUX.2 3×3 base | — | — | .16384 | .16384 | .16384 |
| Random from 0000 packed | 0018 | 1 | .11348 | .09168 | .07492 |
| Random from 0000 native grid | 0019 | 2 | .10799 | .08702 | .07213 |
| Fit from 0000 packed | 0042 | 1 | .11630 | .09013 | .07484 |
| Fit from 0009 packed | 0043 | 2 | .10822 | .08777 | .07319 |

Example command, repeat for each run and checkpoint.

```bash
OMP_NUM_THREADS=8 python -I scripts/analysis/ar11_ayvae/coupling.py 0040 --checkpoint minute_15 --steps 4 --shift 1.25 --correction .55 --full --fidelity
```

### Round 11 results

Axis v1 1k, raw translator weights, 30 Euler steps at shift 2,
T1, seed 0, no HFF, Ay high RGB decoder. Native references
reconstruct directly, with no sampler. Timings are batch one,
excluding Ay decoding. The one-time fits took .91–1.36 s in
the 1,800-second training clock, with a separate 5.42–5.67 s
warmup. The two Qwen trials peak at 15.36 GiB, FLUX.2 at
15.37 GiB.

| Source and run | Updates | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | Sample ms ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Qwen native | — | 2.4406 | .595 | 35.84 | 1.054 | — |
| 0016 random from 0000 | 10,692 | .8065 | 1.194 | 33.28 | 1.457 | 204.49 |
| 0040 fit from 0000 | 10,684 | .8040 | 1.200 | 33.28 | 1.458 | 204.68 |
| 0041 fit from 0009 | 10,684 | .8027 | 1.197 | 33.28 | 1.456 | 205.81 |
| FLUX.2 small native | — | .6808 | .780 | 36.53 | 1.123 | — |
| 0018 packed random from 0000 | 7,264 | .7299 | 2.091 | 34.36 | 1.737 | 275.09 |
| 0019 same grid random from 0000 | 8,780 | .6809 | 1.884 | 34.58 | 1.652 | 242.30 |
| 0042 packed fit from 0000 | 7,248 | .7284 | 2.117 | 34.33 | 1.737 | 278.52 |
| 0043 packed fit from 0009 | 9,448 | .6959 | 1.890 | 34.59 | 1.635 | 241.77 |

Treat the same-GPU endpoint differences of .0025 and .0015
patch FID as ties. The Qwen results from both parents agree
closely with the original 0016. For FLUX.2, 0043 sees 30.4%
more batches than 0042 on a different card. A change of parent
cannot claim the improvement. The crossed replication of 0018
and 0019 should separate some of these effects.

### Does alignment shorten transfer?

Axis v1 1k, same RGB decoder and raw weights, four corrected
calls at shift 1.25, c=.55, T1, seed 0, no HFF. Compare the
saved five-minute checkpoint and the final decay endpoint.
Earlier 0016 and 0019 measurements serve as references.

| Source and run | Minutes | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ |
|---|---:|---:|---:|---:|---:|
| Qwen 0016 | 5 | 1.4876 | 2.142 | 31.01 | 1.875 |
| Qwen 0040 | 5 | 1.4446 | 2.156 | 31.15 | 1.881 |
| Qwen 0041 | 5 | 1.4618 | 2.096 | 31.29 | 1.855 |
| Qwen 0016 | 30 | .7774 | 1.097 | 33.40 | 1.434 |
| Qwen 0040 | 30 | .7736 | 1.101 | 33.40 | 1.434 |
| FLUX.2 packed 0018 | 5 | 1.8387 | 5.235 | 30.49 | 3.106 |
| FLUX.2 packed 0042 | 5 | 1.8402 | 5.139 | 30.82 | 3.166 |
| FLUX.2 packed 0043 | 5 | 1.5250 | 4.677 | 30.08 | 3.010 |
| FLUX.2 native grid 0019 | 5 | 1.6797 | 4.823 | 30.53 | 3.063 |
| FLUX.2 packed 0018 | 30 | .7602 | 2.165 | 34.17 | 1.926 |
| FLUX.2 packed 0042 | 30 | .7589 | 2.192 | 34.14 | 1.922 |
| FLUX.2 native grid 0019 | 30 | .7009 | 1.937 | 34.42 | 1.823 |

The gain of .043 patch FID at five minutes on Qwen is small
next to the .671 left to gain by completing the same run.
The packed FLUX.2 comparison on the same GPU is tied at both
checkpoints. Keep the random source projection and tune from
the undistilled parent. The fit can recover half to two-thirds
of the upscaling input variation while offering little help
with the actual high-resolution transfer objective.

```bash
AR11_PARENT=0040 AR11_CORRECTION=.55 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/solver_probe.py --steps 4 --shift 1.25 --checkpoint minute_05 --label short4_minute_05
```

### Round 10 follow-up · A 32-value color correction

Apply the [offset learned on training images](#color-drift-during-short-dmd)
to every spatial location after restoring raw Ay codes. Same
Axis v1 1k, raw tiny model, one step, T1, seed 0, no HFF.
These comparisons are paired, before / after correction.

| Run | Minutes | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ |
|---|---:|---|---|---|---|
| 0037 | 2 | 4.4441 / 4.5022 | 3.959 / 3.869 | 28.52 / 29.39 | 2.444 / 2.146 |
| 0037 | 5 | 4.3889 / 4.3362 | 3.617 / 3.581 | 29.27 / 29.48 | 2.268 / 2.122 |
| 0039 | 2 | 4.6505 / 4.5463 | 4.159 / 3.998 | 28.11 / 29.17 | 2.574 / 2.231 |
| 0039 | 5 | 4.3991 / 4.3675 | 3.870 / 3.703 | 29.08 / 29.40 | 2.328 / 2.172 |

Color, PSNR and whole-image FID improve on every checkpoint.
The two-minute patch comparison is mixed. The estimated shift
recovers .86–1.06 dB at two minutes and .21–.32 dB at five.
Keep the possibility of a bias check if short DMD retains
a cast after a dedicated learning rate decay. Prefer avoiding
the extra CPU pass if the shorter schedule already fixes this.

```bash
AR11_PARENT=0037 AR11_WEIGHTS=minute_05 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/bias_probe.py
```

## Round 12 · Share the Ay target across tasks · 2026-12-15

Can translator tuning be combined or absorbed by pretraining?
Keep the Ay target, its residual coordinates, and a single
transformer. Use a separate input convolution for each source
and a learned source-specific offset to the time embedding.
Train on one task per batch. Pack FLUX.2 into 2×2 groups at
the encoder input. The three-task cycle is upscaling, Qwen,
upscaling, FLUX.2. The two-task cycle alternates Qwen and FLUX.2.
Each task uses its own random draw stream and 3×3 regression or
bilinear base. No translation teacher is needed for this stage.

| GPU | Run | Tasks | Initialization |
|---|---|---|---|
| 0 | 0044 | Qwen and FLUX.2 | 0000 |
| 3 | 0046 | Qwen and FLUX.2 | Scratch |
| 1 | 0045 | All three | 0000 |
| 2 | 0047 | All three | Scratch |

Use seed 122, batch four. For the 0000 starts, keep the low
head where applicable, add new input convolutions and use the
round 5 rate 6e-4 with 300 warmup steps. Scratch training uses
1.7e-3 and 1,000 warmup steps as in round 1. Both decay across
the second half of 30 minutes. This compares two complete
recipes with different rates and costs. The all-task warm start
is on the slower card. Check actual sample counts per source.

Only the chosen input projection and task offset remain at
inference. Before launch, CPU tests checked gradients on the
chosen head, absence of gradients on other heads and bitwise
agreement between extracted and joint networks for each task.
The warm low path initially matches 0000 exactly. Evaluate the
first task canonically, use AR11_SOURCE and a separate benchmark
label for each other task.

The four smoke tests including all training branches passed.
Timed launch 18:11:58 UTC, first four steps finite, initial
peak memory 15.37 GiB in each run. For alternate evaluations
use `AR11_SOURCE=flux` with `--label source_flux` on all four
runs and `AR11_SOURCE=qwen` with `--label source_qwen` on 0045
and 0047. The [collector](../../scripts/analysis/ar11_ayvae/summary.py)
checks those evaluation sources and training image counts with
`--all-sources`.


### Interrupted launch

At 18:36 UTC the original terminal exited with signal 15 after
about 24 minutes of timed training. The last logged values are
finite and the host cgroup reports zero out-of-memory kills. None
of the four runs saved a 30-minute checkpoint or optimizer state.
Preserve the 5- and 15-minute snapshots separately as diagnostics.
The 15-minute point comes before decay. Repeat the same four
immutable runs from their original initializations for a matched
30-minute comparison after the already prepared round 13.
Use a separate terminal multiplexer session for launch durability.

### Joint training at 15 minutes

For the interrupted launch, the same [full-frame diagnostic](#transfer-learning-curves-on-full-frame-latents)
used in round 11 gives the following raw Ay MSE. Eight complete
Axis v1 photos with two matched draws each, seed 411, no HFF,
FP32 CPU, four corrected Euler calls at shift 1.25, c=.55 and
T1. The individual controls are 0000 / 0016 / 0018 at minute 15.
FLUX.2 uses the packed grid throughout.

| Run | Start | Low → high | Qwen | FLUX.2 |
|---|---|---:|---:|---:|
| Bilinear latent or 3×3 linear base | No flow | .42055 | .29407 | .16384 |
| Individual controls | Per task | .30829 | .17398 | .09168 |
| 0044 | 0000 | — | .20528 | .10152 |
| 0046 | Scratch | — | .22307 | .12269 |
| 0045 | 0000 | .31264 | .26779 | .12192 |
| 0047 | Scratch | .34951 | .26401 | .13758 |

The two-translator warm start looks better than the dual scratch
recipe on both tasks, with closely matched throughput. Adding the
upscaler costs both translators half their batches, with additional
hardware differences. The warm three-task model retains most of
the upscaler fidelity. Raw MSE on this small diagnostic cannot
resolve perceptual quality or establish a preferred inference
strategy. Keep the 15-minute probes and both snapshots under
`outputs/analysis/ar11_ayvae/interrupted/20261215_181158`. The
interrupted launch consumed about 97 GPU minutes of research
compute. Do not charge a failed trial to recipe reproduction.

## Round 13 · Selective Qwen tuning and FLUX.2 grid replication · 2026-12-15

### Locating the transfer changes

After round 10, [ablate the completed round 5 translators](../../scripts/analysis/ar11_ayvae/transfer_blocks.py)
by replacing selected weights with 0000 values. Keep the whole
source encoder, input convolution, output modulation and output
projection from 0016 and 0019 throughout. All layers outside
these boundaries come from 0000 except the ones named below.
Modulation means the time embedding and the adaptive shift,
scale and gate projections within the blocks. In a block-count
row the time embedding still comes from 0000. In the first row
all parameters come from the fitted translator.

CPU FP32, 16 full 4KLSDB training images, seed 717, no HFF,
one velocity prediction at each image's assigned noise level.
Four examples per sigma at .1 / .3 / .6 / .9. Equal-weight MSE
vs unit Gaussian noise minus standardized clean Ay residual.
No iterative sampler or decoding. This diagnostic took 879 s
for Qwen and 919 s for FLUX.2 on CPU, once for the study.
The selected training mask can be used without this screen.

| Retain from transfer | Qwen M | Qwen MSE ↓ | FLUX.2 M | FLUX.2 MSE ↓ |
|---|---:|---:|---:|---:|
| Full translator | 47.68 | .71036 | 43.58 | .61263 |
| Boundaries alone | 11.62 | 1.64419 | 7.53 | 1.43682 |
| Plus first four blocks | 23.51 | 1.11561 | 19.41 | 1.06456 |
| Plus last four | 23.51 | 1.47557 | 19.41 | 1.23083 |
| Plus first two and last two | 23.51 | 1.28289 | 19.41 | 1.11977 |
| Plus middle eight | 35.39 | 1.10890 | 31.30 | .81033 |
| Plus modulation | 26.20 | 1.75549 | 22.11 | 1.55517 |
| Plus attention | 18.74 | 1.53838 | 14.64 | 1.29686 |
| Plus feed-forward | 25.98 | .95382 | 21.89 | .82041 |
| Plus attention and feed-forward | 33.10 | .91108 | 29.01 | .73578 |

The feed-forward group beats the first four blocks and the
boundaries on all 16 images for each source. It loses to the
full translator in every case. This identifies changes in
adapted weights. It cannot establish the quality after
optimizing only that group from the start.

```bash
OMP_NUM_THREADS=11 python -I scripts/analysis/ar11_ayvae/transfer_blocks.py 0016
OMP_NUM_THREADS=11 python -I scripts/analysis/ar11_ayvae/transfer_blocks.py 0019
```

### Timed design

| GPU | Run | Protocol |
|---|---|---|
| 0 | 0048 | As 0016, update boundaries and feed-forward layers, 25.98M |
| 3 | 0049 | As 0016, update boundaries and first four blocks, 23.51M |
| 2 | 0050 | Repeat 0018, packed FLUX.2 on the faster 400 W card |
| 1 | 0051 | Repeat 0019, native grid on the slower 400 W card |

Use the same random projection initialization, seed 115, batch
four and 6e-4 rate with 300 warmup steps as round 5. Qwen uses
the same initial parameters as 0016 and 0017. Gradient checks
verify the two trainable masks and frozen tensors after an
optimizer update. The two FLUX.2 configurations repeat their
originals with GPU assignments exchanged. Compare only after
both directions are available.

Smoke passed for all four configurations. The timed launch was
18:39:22 UTC. Early training records after four steps are finite,
with 12.52–15.66 GiB allocated at peak. Repeated FLUX.2 training
files are byte-identical to their original round 5 definitions.

### Visual comparison of the current 2× upscaler

[Reproduce the sample set](../../scripts/analysis/ar11_ayvae/axis_examples.py)
with the following command.

```bash
CUDA_VISIBLE_DEVICES=0 python -I scripts/analysis/ar11_ayvae/axis_examples.py
```

Axis v1 1k by refine-axis, CC BY 4.0. Select one source per class
by inspecting the 512² inputs. Use 0004, 0187, 0287, 0359, 0444,
0662, 0828 and 0905. Preserve each original batch of eight and
its seed-0 noise. Run 0000, raw, T1, no HFF, four corrected Euler
calls at shift 1.25, c=.55. Verified exact RGB byte agreement
for all eight previously stored outputs in batch zero. The
baseline enlarges the actual 512² RGB input with bilinear
interpolation. The numerical bicubic reference elsewhere in this
log uses a decoded low-resolution Ay code. The gallery includes
the original 1024² targets as a second reference.

The reconstructed mane and spokes are much sharper than with
bilinear interpolation. Irregular shapes in the dunes, window
spacing and the chip markings show how high-frequency textures
can look plausible while differing from the original. These
selected examples give a visual check only. No ranking is
based on this subset.

### Five-minute selective tuning and grid diagnostic

Eight Axis v1 full images, raw weights, FP32 CPU, four
corrected Euler calls, shift 1.25, c=.55, T1, seed 411, no HFF.
Raw MSE against the 1024² Ay posterior mean. The average is
the error after averaging the two predictions for each source.
Spread is their RMS difference divided by √2.

| Run | GPU | Training recipe | MSE | Average | Spread |
|---|---:|---|---:|---:|---:|
| 0016 | 0 | Qwen full | .21935 | .16903 | .31724 |
| 0017 | 3 | Qwen boundaries | .30665 | .23800 | .37055 |
| 0048 | 0 | Qwen boundaries and feed-forward | .21421 | .16507 | .31349 |
| 0049 | 3 | Qwen boundaries and first four | .24416 | .18736 | .33704 |
| 0018 | 1 | FLUX.2 packed | .11348 | .09081 | .21297 |
| 0051 | 1 | FLUX.2 native | .11070 | .08778 | .21410 |
| 0050 | 2 | FLUX.2 packed | .10749 | .08621 | .20628 |
| 0019 | 2 | FLUX.2 native | .10799 | .08686 | .20555 |

Updating feed-forward layers gives similar early error to full
transfer. The first four blocks improve over boundaries alone.
The FLUX.2 winner by MSE changes when cards are exchanged.
Judge on the matched 30-minute benchmark.

### Round 13 results

Full Axis v1 1k, raw translator weights, 30 Euler calls, shift 2,
T1, seed 0, no HFF. All runs start from 0000. Retain the same
source initialization, optimizer and 30-minute schedule as round 5.
The 500 W cards handle Qwen. The two 400 W cards handle FLUX.2.
Native decoders use the original 1024² images with no Steppe call.
M counts trainable weights. Each Qwen run still uses 47.68M
parameters at inference. The packed FLUX.2 and native-grid
architectures use 47.90M and 43.58M respectively.

| Method | GPU | M | Updates | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | One call / 30 calls ms |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen native decoder | — | — | — | 2.4406 | .595 | 35.84 | 1.054 | — |
| 0016 full | 0 | 47.68 | 10,692 | .8065 | 1.194 | 33.28 | 1.457 | 7.80 / 204.49 |
| 0017 boundaries | 3 | 11.62 | 18,172 | 2.4754 | 2.964 | 30.26 | 2.021 | 7.81 / 205.75 |
| 0048 plus feed-forward | 0 | 25.98 | 12,052 | .8346 | 1.252 | 33.20 | 1.477 | 7.85 / 204.84 |
| 0049 plus first four | 3 | 23.51 | 14,740 | .9109 | 1.354 | 32.84 | 1.526 | 7.80 / 205.68 |
| FLUX.2 small native decoder | — | — | — | .6808 | .780 | 36.53 | 1.123 | — |
| 0018 packed | 1 | 47.90 | 7,264 | .7299 | 2.091 | 34.36 | 1.737 | 8.48 / 275.09 |
| 0051 native grid | 1 | 43.58 | 6,816 | .7441 | 2.087 | 34.28 | 1.787 | 9.48 / 280.03 |
| 0050 packed | 2 | 47.90 | 9,472 | .6935 | 1.880 | 34.61 | 1.632 | 8.85 / 241.79 |
| 0019 native grid | 2 | 43.58 | 8,780 | .6809 | 1.884 | 34.58 | 1.652 | 9.92 / 242.30 |

Feed-forward and boundary updates get closest to full Qwen
transfer, .0282 higher patch FID and .085 dB lower PSNR even
after 12.7% more updates. Peak allocation falls from 15.36 to
14.04 GiB. Tuning only the first four blocks and boundaries
reduces that to 12.52 GiB but gives up .44 dB. Full tuning
remains the quality choice. The small gap against 0048 calls
for another seed before ruling out selective training.

The FLUX.2 ranking reverses when cards are exchanged. Averaging
the **two scores per method**, packed vs native is .7117 vs
.7125 patch FID, 1.9855 vs 1.9855 FID, 34.48 vs 34.43 dB, and
.07378 vs .07370 raw Ay MSE. Treat this as a quality tie. The
two observations per method share a training seed. On each GPU
packing gets 6.6–7.9% more updates and reduces one-call latency
by about 11%. The mean 30-call latency gain shrinks to 1% because
the source encoder runs once. Prefer packing for sharing with
Qwen or short trajectories, retain the native grid if reducing
stored parameters is more important. Both take matched 1024²
images. The native grid still uses a learned projection.

### The same bilinear baseline as the visual examples

[Score all 1,000 pairs](../../scripts/analysis/ar11_ayvae/bilinear.py)
using the standard Axis v1 evaluator. Verify the eight gallery
baselines byte for byte. Raw 0000, four corrected Euler calls,
shift 1.25, c=.55, T1, seed 0, no HFF. The two pixel references
have no sampler. RGB bilinear uses the 512² benchmark input
directly. The phase's bicubic control includes a low Ay decode.
These are different paths through the input VAE.

| Method | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ |
|---|---:|---:|---:|---:|
| RGB bilinear | 7.3821 | 1.658 | 32.52 | .788 |
| Decoded low Ay + bicubic | 7.6734 | .973 | 32.04 | 1.541 |
| 0000 corrected | 2.3476 | 1.681 | 30.22 | 1.895 |

The texture result and pixel fidelity point in different
directions. The matched RGB comparison also shows almost no
gain in whole-image FID despite the large patch FID improvement.

### Can selective tuning save the first few minutes?

Axis v1 1k, raw five-minute snapshots without decay, four
corrected Euler calls, shift 1.25, c=.55, T1, seed 0, no HFF.
The full-tune controls come from round 11. No additional
training was used.

| Method | GPU | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ |
|---|---:|---:|---:|---:|---:|
| 0016 Qwen full | 0 | 1.4876 | 2.142 | 31.01 | 1.875 |
| 0048 Qwen feed-forward and boundaries | 0 | 1.3321 | 2.052 | 31.42 | 1.787 |
| 0049 Qwen first four and boundaries | 3 | 1.9374 | 2.364 | 30.59 | 1.929 |
| 0018 FLUX.2 packed | 1 | 1.8387 | 5.235 | 30.49 | 3.106 |
| 0051 FLUX.2 native | 1 | 1.7900 | 5.686 | 29.25 | 3.507 |
| 0050 FLUX.2 packed | 2 | 1.6552 | 5.554 | 30.47 | 3.227 |
| 0019 FLUX.2 native | 2 | 1.6797 | 4.823 | 30.53 | 3.063 |

The feed-forward Qwen variant outperforms full tuning early
on GPU 0. Its .1555 patch FID and .41 dB advantages disappear
by the end. A short selective warm start followed by unfreezing
is worth checking. Return to the interrupted joint comparison
before taking up the fast-teacher pruning and direct translator
tests.

## Round 12 retry · Joint training · 2026-12-15

Repeat [all four tasks and assignments](#round-12--share-the-ay-target-across-tasks--2026-12-15)
with the unmodified files and seeds. All four interrupted folders
were archived before this launch. Use only this repeat for the
30-minute results.

Smoke passed. The new timed launch was 19:22:11 UTC. All four
first training records were finite with 15.37 GiB peak allocation.

### Production-size geometry check

[Static sizing](../../scripts/analysis/ar11_ayvae/sizing.py) uses the
0029 class with empty tensors on the PyTorch meta device. It checks
that the structured pruning operation from 0032 can extract every
smaller parameter shape, including QKV groups. Shape compatibility
says nothing about quality after pruning. Count a forward pass at
512² → 1024², RGB-only Ay means, 32 channels, no HFF, one source
encoding and one transformer call. The operation count includes
convolutions and dense matrix products with two floating point
operations per multiply-add. An independent tally over modules
plus both attention matrix products matches all six counts exactly.
No optimizer, activations, VAE, performance or quality measurement.

| Model | Width × depth | Source width | Time width | M trained | M after fixed-time folding | Forward TFLOP |
|---|---|---:|---:|---:|---:|---:|
| 0029 full | 384 × 12 | 384 | 512 | 47.565 | 32.594 | .821 |
| 0029 medium | 192 × 10 | 128 | 320 | 9.893 | 5.886 | .170 |
| 0029 tiny | 128 × 6 | 64 | 192 | 2.647 | 1.622 | .048 |
| Proposed full | 1152 × 24 | 640 | 512 | 501.465 | 414.789 | 12.963 |
| Proposed medium | 576 × 16 | 320 | 512 | 101.546 | 72.194 | 2.216 |
| Proposed tiny | 256 × 14 | 192 | 256 | 19.908 | 14.119 | .409 |

The large candidate has 18 attention heads of dimension 64,
the two smaller ones nine and four. All have 4× MLP widths.
The 20M choice reuses the dimensions from the released FLUX.2
small configuration. Training the candidate RGB models with
the FLUX.2 HFF projection would increase parameter counts to
501.860M / 101.941M / 20.040M. Folding applies only to fixed
inference conditions. Dynamic HFF or guidance requires keeping
that dependence. Joint RGBA would change the channel geometry.

If the teacher costs T forward operations, and each student
training pass costs about three times its forward pass, sharing
one label per source and noise saves T / (2T + 3M + 3S) for a
medium and small student pair. The proxy estimate is 35.8% and
the large candidate estimate 38.4%. This excludes the cost of
preparing the teacher. Memory traffic, batch and device
utilization can shift elapsed time substantially.

### Measured task exposure

All four jobs completed. 30-minute training, batch four, no HFF,
one task per step. The stored count includes all heads. Only
the active head and offset are loaded by the regular benchmark.
The [summary script](../../scripts/analysis/ar11_ayvae/summary.py)
now reports the actual update count per selected source. Its
CSV records total updates and images in separate columns.

| Run | Stored M | GPU | Training s | Warmup s | Low images | Qwen images | FLUX.2 images |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0000 | 47.57 | 0 | 1800.3 | 5.51 | 42,944 | — | — |
| 0016 | 47.68 | 0 | 1800.4 | 5.48 | — | 42,768 | — |
| 0050 | 47.90 | 2 | 1800.2 | 5.68 | — | — | 37,888 |
| 0044 | 48.12 | 0 | 1800.3 | 5.93 | — | 21,400 | 21,400 |
| 0046 | 48.12 | 3 | 1800.6 | 6.06 | — | 21,376 | 21,376 |
| 0045 | 48.23 | 1 | 1800.7 | 6.26 | 14,608 | 7,304 | 7,304 |
| 0047 | 48.23 | 2 | 1800.2 | 6.31 | 18,944 | 9,472 | 9,472 |

The new 15-minute raw MSE values are .20535 / .10327 for
0044 vs .21696 / .11702 for 0046 on Qwen / FLUX.2. Same
FP32 eight-image protocol as the [interrupted comparison](#joint-training-at-15-minutes).
The warm advantage at the midpoint reproduced in both tasks.
At the endpoint the original Qwen advantage disappears, so
retain the completed comparison for the recipe decision.

### Round 12 results

Axis v1 1k, raw weights, 30 Euler calls at shift 2, T1,
seed 0, no HFF. Mean batch-one trajectory latency excludes
decoding. The single-task reference in each group uses the
same representation. 0018 and 0050 are both packed. Native
Qwen and FLUX.2 refer to direct reconstruction by those VAEs.

| Source | Run | Start | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| Low Ay | Decoded bicubic | — | 7.6734 | .973 | 32.04 | 1.541 | — |
| Low Ay | 0000 | Scratch | 2.3533 | 1.839 | 30.21 | 1.917 | 204.72 |
| Low Ay | 0045 | 0000 | 2.7237 | 2.246 | 29.97 | 2.008 | 273.14 |
| Low Ay | 0047 | Scratch | 3.6232 | 2.626 | 29.63 | 2.100 | 240.72 |
| Qwen | Native | — | 2.4406 | .595 | 35.84 | 1.054 | — |
| Qwen | 0016 | 0000 | .8065 | 1.194 | 33.28 | 1.457 | 204.49 |
| Qwen | 0044 | 0000 | .9726 | 1.541 | 32.63 | 1.587 | 204.43 |
| Qwen | 0046 | Scratch | .9585 | 1.455 | 32.82 | 1.562 | 205.73 |
| Qwen | 0045 | 0000 | 1.4331 | 2.314 | 31.22 | 1.872 | 201.79 |
| Qwen | 0047 | Scratch | 1.2113 | 1.865 | 32.07 | 1.698 | 204.05 |
| FLUX.2 | Native | — | .6808 | .780 | 36.53 | 1.123 | — |
| FLUX.2 | 0018 | 0000 | .7299 | 2.091 | 34.36 | 1.737 | 275.09 |
| FLUX.2 | 0050 | 0000 | .6935 | 1.880 | 34.61 | 1.632 | 241.79 |
| FLUX.2 | 0044 | 0000 | .9208 | 2.756 | 33.46 | 2.054 | 200.70 |
| FLUX.2 | 0046 | Scratch | 1.0128 | 3.109 | 32.48 | 2.357 | 203.61 |
| FLUX.2 | 0045 | 0000 | 1.3712 | 4.115 | 31.77 | 2.599 | 277.83 |
| FLUX.2 | 0047 | Scratch | 1.4442 | 4.279 | 30.47 | 2.935 | 234.00 |

Repeat the evaluation on all source heads with separate labels.
The source environment variable chooses a branch in the immutable
run file. The primary metric remains in the original directory.

```bash
runs=research/ar11_ayvae/runs
for run in 0044 0045 0046 0047; do
    AR11_SOURCE=flux python -I research/ar11_ayvae/benchmark.py "$runs/run_${run}.py" --label source_flux
done
for run in 0045 0047; do
    AR11_SOURCE=qwen python -I research/ar11_ayvae/benchmark.py "$runs/run_${run}.py" --label source_qwen
done
python -I scripts/analysis/ar11_ayvae/summary.py --all-sources 0000 0016 0018 0050 0044 0045 0046 0047
```

With a base checkpoint already needed, sharing the two
translators reduces additional transfer cost from 60 GPU
minutes to 30. It costs .166 patch FID and .65 dB on Qwen
vs 0016 and .191–.227 patch FID and .90–1.15 dB on
FLUX.2 vs 0018 and 0050. The warm and scratch pair sees
similar Qwen quality. FLUX.2 favors the warm model by .092
patch FID and .98 dB. Relying on one model for all three
tasks also costs .37–1.27 patch FID on upscaling. This does
not isolate interference from the smaller number of training
examples per task. Keep the two separate transfers for quality.

For the eight full-frame CPU checks above, the final raw Ay
MSE pair is .17330 / .08216 for 0044 and .17268 / .08563 for
0046. The completed 0045 and 0047 upscaler MSE drops from
.30432 / .33660 at 15 minutes to .29670 / .31139. The same
0000 control drops from .30829 to .29201.

### Two calls with a shared translator

Axis v1 1k, raw, T1, seed 0, no HFF. Fit to each teacher's
30 Euler calls at shift 2, using 12 full training frames with
two noises each. Select on four other training frames. Use
32² latent windows only for the fit and loss. Each source
needs 1,152 image calls for calibration and 12 for checking.
The sigma column gives the second evaluation time, the first
is always one. FLUX.2 uses the native grid for 0019, packed
for 0044 and 0046. The calibrated 0018 control is still pending.

| Source | Run / method | Sigma | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | 0016 spatial | .5 | .8381 | 1.197 | 33.28 | 1.456 | 14.52 |
| Qwen | 0044 spatial | .5 | 1.0013 | 1.539 | 32.63 | 1.585 | 14.46 |
| Qwen | 0046 spatial | .5 | .9880 | 1.451 | 32.80 | 1.563 | 14.55 |
| FLUX.2 | 0019 diagonal | .6 | .7261 | 2.006 | 34.27 | 1.880 | 16.63 |
| FLUX.2 | 0044 diagonal | .6 | 1.0136 | 2.977 | 33.01 | 2.343 | 14.82 |
| FLUX.2 | 0046 spatial | .7 | 1.1570 | 3.494 | 32.00 | 2.623 | 16.69 |

With 0029 supplying all three one-step upscalers, the GPU
cost drops from 120.91 minutes with separate translators to
90.71 with 0044 and 90.69 with 0046. Ideal wall time on four
GPUs stays around 60 minutes because the upscaler training
and translator fitting can overlap. Sharing saves a GPU and
storage at the expense of image quality. Test direct prediction
and then a joint one-call training stage.

```bash
for source in qwen flux; do
    AR11_SOURCE=$source python -I scripts/analysis/ar11_ayvae/fit_full_readout.py 0044
    AR11_SOURCE=$source AR11_FULL_PARENT=0044 AR11_READOUT=2 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/readout_probe.py
done
python -I scripts/analysis/ar11_ayvae/recipes.py \
    --recipe separate 0029:100 0029:20 0029:5 0016/readout2 0019/readout2 \
    --recipe shared 0029:100 0029:20 0029:5 0044/readout2 0044/readout2
```

### Deterministic one-call output without RF

Freeze 0016 and 0019. Use 96 full 4KLSDB pairs for fitting
and a disjoint 32 for selection. Fit the clean standardized Ay
residual to the velocity at time one and zero noise. Select
a scalar, diagonal, 1×1 or 3×3 linear map on raw held-out MSE.
As with the teacher fits, only the linear solve uses 32²
windows. Also generate five candidate second velocities for
a later two-call test. Each search includes 768 full-frame
velocity evaluations and 12 validation calls. Recreate the
contiguous zero start used by the evaluator before verification.
Using a channels-last zero buffer had changed numerical rounding
in the convolution. The corrected verification is bitwise exact
for both calls on all four checkpoints.

Axis v1 1k, raw, seed 0, no HFF. Compare to the fitted T1
two-call teacher projections above. FLUX.2 uses the native
grid for all six rows. Time includes the source encoder.

| Source | Teacher | Target / time | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen | 0016 | Euler result, T1 ×2 | .8381 | 1.197 | 33.28 | 1.456 | 14.52 |
| Qwen | 0016 at 5 min | True Ay, T0 ×1 | 2.1234 | 2.047 | 32.29 | 1.603 | 8.63 |
| Qwen | 0016 | True Ay, T0 ×1 | 1.7343 | 1.059 | 34.28 | 1.279 | 7.80 |
| FLUX.2 | 0019 | Euler result, T1 ×2 | .7261 | 2.006 | 34.27 | 1.880 | 16.63 |
| FLUX.2 | 0019 at 5 min | True Ay, T0 ×1 | 1.7397 | 4.723 | 31.17 | 2.889 | 9.96 |
| FLUX.2 | 0019 | True Ay, T0 ×1 | .8328 | 1.824 | 35.04 | 1.688 | 8.79 |

With 0029, both final T0 projections cost 120.71 GPU minutes
including .69 for fitting. Truncating both teachers at five
minutes costs 70.75 and hurts both metrics. At full time the
T0 adaptation gains 1.00 and .78 dB, respectively, but gives up
.90 and .11 patch FID. This comparison varies the number of
calls, noise and target at once. Check a trained T0 model next.

```bash
python -I scripts/analysis/ar11_ayvae/fit_target_readout.py 0016 --checkpoint model
AR11_PARENT=0016 AR11_WEIGHTS=model AR11_CALLS=1 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/target_probe.py
```

### Switchable two-source checkpoints

Store the two learned input branches, one transformer, both
coordinate tables and fitted output projections. Tabulate the
condition-dependent scale, shift and gate vectors at both
time points for each task. This also removes the time MLP. A
single bf16 model file with FP32 coordinates and readouts is
63.90 MiB for 0044 and 63.99 MiB for 0046. The exported weights
are for these four fixed source and time combinations.

On one real CUDA example per input the original, exported and
reloaded eager paths agree bitwise. Rerun the compiled sampler
on Axis v1 1k, raw, fitted two-call layout above, T1, seed 0,
no HFF. Compare to the unfrozen two-call evaluations.

| Run | Source | Patch FID original → exported ↓ | Exported FID ↓ | PSNR ↑ | Exported ms ↓ |
|---|---|---:|---:|---:|---:|
| 0044 | Qwen | 1.0013 → 1.0009 | 1.539 | 32.63 | 14.12 |
| 0044 | FLUX.2 | 1.0136 → 1.0140 | 2.976 | 33.01 | 16.81 |
| 0046 | Qwen | .9880 → .9874 | 1.448 | 32.80 | 14.22 |
| 0046 | FLUX.2 | 1.1570 → 1.1563 | 3.492 | 32.00 | 16.58 |

The largest change in patch FID is .00078 before rounding.
Compiling the fixed layout therefore has little impact on
these scores. The high latency spread on GPU 1 for 0044
(23.14 ms p95) makes speed comparisons there inconclusive.

```bash
python -I scripts/analysis/ar11_ayvae/task_bundle.py 0044
AR11_SOURCE=qwen AR11_PARENT=0044 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/task_probe.py
AR11_SOURCE=flux AR11_PARENT=0044 python -I research/ar11_ayvae/benchmark.py scripts/analysis/ar11_ayvae/task_probe.py
```

## Round 14 · Pruning with the fast teacher · 2026-12-15

Can the medium-size pruning gain from [round 9](#round-9-results)
carry over to the shorter, higher-update route? Use only the
five-minute checkpoint of 0028. This teacher gives favorable
PSNR after DMD in round 10. Its full path came from 0000 plus
five minutes of dedicated one-step RF with eight Euler targets
at shift 2. That checkpoint contains the two untouched random
compact networks. Keep those or copy structured prefixes from
the one-step full path. Preserve packed QKV and modulation groups
as before. Train both small paths to match the one-call teacher
from the same source and unit Gaussian. All three are velocity
predictors so the smaller ones can retain a pruned output head.
Round 8 used direct endpoint predictors.

The first 25 minutes are paired regression with 1,000 warmup
steps and second-half decay. Save that endpoint before any DMD.
Then reset the generator optimizers and apply five minutes of
the paired distribution-matching update from round 10, with
two synthetic networks initialized from 0000. Use a fresh
50-step warmup to 5e-5 and decay over the last 2.5 minutes to
test a practical short schedule. The early snapshots from
round 10 had no such decay. All trials use seed 131 and batch
four. Keep the 100% branch frozen.

| GPU | Run | Compact initialization | Paired rate |
|---|---|---|---:|
| 0 | 0052 | Scratch | .0017 |
| 3 | 0053 | Pruned | .0017 |
| 2 | 0054 | Scratch | .0006 |
| 1 | 0055 | Pruned | .0006 |

Compare initializations within a power class. The lower-rate
pruned trial is assigned to the slower GPU 1. Treat comparisons
between rates as exploratory. The 25-minute snapshots cost
60 GPU minutes for all three outputs including their ancestors,
and the endpoints cost 65. The setup checks confirmed that
student endpoint MSE computed as noise minus velocity exactly
matches velocity MSE, and both compact paths get gradients.

All four smoke tests completed and training started at 20:27:03 UTC.
Each path used 7.35 GiB for its first updates. Over steps 1–4 at
rate .0017 the regression MSE to the same teacher moved from
1.1055 to .7582 for the medium model under pruning and from
1.1055 to 1.0917 for the tiny one. The .0006 pair started
within .001 of the same values. These are training losses.

### Sensitivity of compact pruning to the examples

Use the paired CPU FP32 diagnostic on 32 Axis v1 center crops,
raw, two draws, seed 411, T1, no HFF. Each crop is one unit in
a 10,000-resample paired bootstrap, keeping both noise draws
together. Compute normalized MSE to the matched reference
trajectory. Report the change for pruned minus random, with
95% percentile intervals over image mix. The intervals exclude
training noise, card differences and model selection.

For [round 9](#round-9-results), the reference is 0000 at
30 Euler calls and shift 2. Compare 0035 to 0034, both one call.
The 9.89M student's MSE drops from .13304 to .10226, a change
of −.03078 [−.03494, −.02691], improving on all 32 crops.
The 2.65M student's MSE moves from .19012 to .18943, a change
of −.00069 [−.00197, .00043], with 19 wins. This tests the
stability across images of the size dependence seen in round 9.

```bash
python -I scripts/analysis/ar11_ayvae/paired_residuals.py 0000_model_30_2 \
    0035_model_1_1_e20 0034_model_1_1_e20 0035_model_1_1_e5 0034_model_1_1_e5
```

For round 14, use the same test with the one-call 100% path
of 0028 as reference. Five minutes into training the students
both sizes improve on every diagnostic crop under pruning.

| Rate | Runs | Effort | Random → pruned MSE ↓ | Change [image interval] |
|---|---|---:|---|---|
| .0017 | 0052 / 0053 | 20 | .13027 → .08889 | −.04138 [−.04633, −.03673] |
| .0017 | 0052 / 0053 | 5 | .17606 → .16003 | −.01604 [−.01806, −.01387] |
| .0006 | 0054 / 0055 | 20 | .17222 → .11637 | −.05585 [−.06213, −.04968] |
| .0006 | 0054 / 0055 | 5 | .22838 → .21095 | −.01743 [−.01956, −.01533] |

```bash
python -I scripts/analysis/ar11_ayvae/paired_residuals.py 0028_model_1_1_e100 \
    005{2,3,4,5}_minute_05_1_1_e20 005{2,3,4,5}_minute_05_1_1_e5
```

At 15 minutes use the same one-call teacher and paired draws.
The medium win holds on all 32 crops at both rates. The tiny
gain shrinks and the low-rate, lower-exposure pruned model now
has a disadvantage.

| Rate | Runs | Effort | Random → pruned MSE ↓ | Change [image interval] |
|---|---|---:|---|---|
| .0017 | 0052 / 0053 | 20 | .07861 → .06218 | −.01643 [−.01861, −.01444] |
| .0017 | 0052 / 0053 | 5 | .12318 → .11919 | −.00399 [−.00559, −.00243] |
| .0006 | 0054 / 0055 | 20 | .09653 → .07962 | −.01691 [−.01963, −.01419] |
| .0006 | 0054 / 0055 | 5 | .14790 → .15066 | +.00275 [.00144, .00399] |

### Can we initialize below the raw pruning error?

Test a closed-form initialization before spending any gradient
updates. This diagnostic uses training images only. For each
of 0028 and 0029 use the fixed 100% one-call teacher at minute
five, raw FP32 CPU, T1, no HFF. Choose 160 training crops with
seed 727 at 16² source latents, noise seed 728. Reserve the
last 32 crops for validation in every row. The fit uses the first
16 or all first 128 crops. Measure teacher velocity MSE, equal
to endpoint MSE when the same noise is subtracted. These values
are separate from the Axis results above.

1. Keep the structured prefix, then try spaced pairs of blocks
   with the same alternating shifts. The alignment variant adjusts
   modulation biases to match the corresponding teacher channels
   at sigma one.
2. With the time dependence folded into weights, derive an
   orthonormal projection from the input convolution, the source
   encoder's final map and the output head. Keep the mean direction
   so LayerNorm still removes it. Select complete attention heads
   and MLP channels by the norm of their projected output columns.
3. Fit the final linear head using the same teacher labels, or
   fit block by block as well. In the latter case first fit the
   last 1×1 convolution of the source encoder. Fit QKV and MLP input
   maps to the teacher's selected channels, then fit attention and
   MLP output maps to recover the next projected teacher state.
   Include any skipped blocks in that target. Use ridge .01 times
   mean diagonal in the per-block fits, including the final head.
   The head-only variant uses 1e-4.

| Initialization | 0028 medium | 0028 tiny | 0029 medium | 0029 tiny |
|---|---:|---:|---:|---:|
| Zero velocity | 1.0951 | 1.0951 | 1.0346 | 1.0346 |
| Prefix, round 14 | .7482 | 1.0983 | .7483 | 1.0921 |
| Spaced blocks | .6811 | 1.0228 | .6790 | 1.0165 |
| Spaced with aligned modulation | .6315 | .9143 | .6275 | .9080 |
| Prefix with head fit, 128 | .4146 | .5031 | .4180 | .5058 |
| Projected with head fit, 128 | .3216 | .3946 | .3304 | .3998 |
| Projected with block fits, 16 | .2624 | .3496 | .2702 | .3582 |
| Projected with block fits, 128 | .1948 | .2842 | .2018 | .2936 |

On the unreduced 47.57M architecture the projected folded model
matches the original to 2.3e-13 MSE on four crops. The 16-crop
layer fits take 8–18 seconds on CPU, and 128 take 82–129 seconds,
excluding the shared comparison setup. This includes teacher
block evaluations during the fit. The full diagnostic took
167–266 seconds per lane with six CPU threads. A separate
16-image validation sample at seed 726 gave 1.2086 → .6241
for prefix to head-only fitting on the 0028 tiny network. Retain
the larger split above for comparison. No GPU-minute saving has
been demonstrated from projection. Even at 128 crops, the
held-out MSE is above the levels seen after five minutes of
simple recovery. A controlled timed test is needed.

```bash
script=scripts/analysis/ar11_ayvae/prune_fit.py
python -I "$script" --effort 100 --fit 2 --validation 2
for teacher in 0028 0029; do
    for effort in 20 5; do
        python -I "$script" --parent "$teacher" --effort "$effort"
    done
done
python -I "$script" --parent 0028 --effort 5 --fit 16 --validation 16 --seed 726
```

### Cost projection at fixed image counts

Use [arithmetic.py](../../scripts/analysis/ar11_ayvae/arithmetic.py)
with the [candidate dimensions](#production-size-geometry-check).
Replay complete steps on PyTorch meta tensors for operation counts.
Use the same numbers of example draws, teacher queries and auxiliary
updates as the recorded small runs. Count dense matrix multiply,
attention and convolution operations in the forward and backward
graphs, with two operations per multiply-add. The source encoder
runs once per teacher trajectory. Use the actual per-group kernel
width on convolution backward. The installed default formula
omitted grouping in the weight gradient and returned more than
13 forward passes per training step. The local counter's correction
passed standalone, grouped and depthwise 3×3 convolution tests
with and without input gradients. Training costs 2.95–3.00 forward
passes under the corrected counts.

The [reference chain](#reference-training-cost-for-the-five-deliverables)
uses 0009, 0013, 0015, 0020 and 0022. Alternatives include
0000 and one full family. The separate transfers use 0016 and
0019, the shared model uses 0044. Include model calls for fitting
the two-call outputs. Exclude calibration solves, graph checks,
optimization overhead, VAE, evaluation and host work. Count the
two auxiliary score networks in the five-minute DMD variant.
All are estimates at 1024², using RGB only, no HFF, 8 × 8
attention windows and no recomputation. Units are PFLOP of work.
The scale projection does not predict quality or elapsed time.

| Upscaler / translators | Proxy PFLOP | Saved | Candidate PFLOP | Saved |
|---|---:|---:|---:|---:|
| Long reference | 862.7 | — | 13,364.5 | — |
| 0028 / separate | 417.1 | 51.7% | 6,315.2 | 52.7% |
| 0029 / separate | 415.1 | 51.9% | 6,273.6 | 53.1% |
| 0029 / shared | 315.1 | 63.5% | 4,871.5 | 63.5% |
| 0037 at 5 min / separate | 436.1 | 49.4% | 6,610.0 | 50.5% |

One other scale effect matters for FLUX.2. Native and packed
one-call forward work goes from .954 and .824 TFLOP to 13.330
and 12.968 TFLOP. The theoretical saving from packing falls
from 13.7% to 2.7% as the transformer widens. Remeasure both
before assigning production capacity. The native grid still
avoids four-phase expansion after packing.

```bash
python -I scripts/analysis/ar11_ayvae/arithmetic.py 0028 0029 0037@5
```

### Round 14 training exposure and latent results

All clocks cover 1,800.7–1,801.4 seconds after warmup. Peak
memory reached 22.61 GiB. Each regression and DMD update
updates both student paths. Each DMD update also trains two
synthetic score models. Frozen image calls count both the
one-call 0028 target and two additional 0000 velocities in
DMD, excluding 0028's own 23,680 teacher calls. The full
branch matches the five-minute parent exactly at all five
saved states on all four runs.

| Run | Start | Paired updates | DMD updates | Frozen image calls | Synthetic updates |
|---|---|---:|---:|---:|---:|
| 0052 | Scratch | 13,636 | 592 | 61,648 | 1,184 |
| 0053 | Pruned | 13,628 | 592 | 61,616 | 1,184 |
| 0054 | Scratch | 11,988 | 520 | 54,192 | 1,040 |
| 0055 | Pruned | 9,224 | 400 | 41,696 | 800 |

Same 32 paired Axis center crops and teacher as at minute
five, raw CPU FP32, T1, one call, no HFF. Arrows mark the
effect of the five-minute DMD stage. Spread is relative to
the paired one-call teacher. Each pair is medium / tiny.

| Run | MSE at 25 min → final | Spread at 25 min → final |
|---|---|---|
| 0052 | .05801 / .10286 → .06279 / .10869 | .957 / .924 → 1.033 / .986 |
| 0053 | .04966 / .10335 → .05421 / .10896 | .961 / .926 → 1.042 / .991 |
| 0054 | .07454 / .12603 → .08394 / .13486 | .943 / .916 → 1.007 / .969 |
| 0055 | .06585 / .13278 → .07223 / .13953 | .956 / .906 → 1.030 / .957 |

At .0017 the medium pruned network improves on all 32 images
both before and after DMD. The final change is −.00858
[−.00959, −.00764] compared with scratch. For the tiny student
the change is +.00028 [−.00072, .00145], a tie. Pruning helps
the medium path even at .0006 on GPU 1, with 23% fewer paired
updates. It loses on the corresponding tiny path. DMD mostly
restores the teacher's response to noise at the cost of higher
MSE to that particular teacher draw.

With separate two-call translators, 0053 costs 125.04 GPU
minutes plus .89 calibration. The dense arithmetic estimate
is 436.1 PFLOP, 49.4% below the long reference at the proxy
widths and 50.5% below it at the proposed larger widths.

### Round 14 results

Axis v1 1k, raw weights, one call, T1, seed 0, no HFF. Each
cell has medium / tiny scores at 9.89M / 2.65M. The full
branch stays at 2.5551 patch FID, 1.770 FID, 30.48 dB and
1.842 ΔE for all four candidates. Its latency is 7.84 ms in
0053. Latency is per image on the training card, without VAE.

| Runs | Parent and change | Patch FID | FID | PSNR | ΔE | ms |
|---|---|---:|---:|---:|---:|---:|
| 0013 / 0015 | 0009, separate 30 min each | 3.0809 / 4.1622 | 2.215 / 2.929 | 30.31 / 29.95 | 1.898 / 1.998 | 3.24 / 1.94 |
| 0028 | 0028 at 5 min, scratch endpoints, 25 min | 3.2506 / 4.6610 | 2.310 / 3.272 | 30.25 / 29.83 | 1.914 / 2.032 | 3.26 / 1.88 |
| 0037 | 0028, another 30 min paired DMD | 2.9463 / 4.2661 | 2.276 / 3.203 | 30.13 / 29.72 | 1.949 / 2.067 | 3.23 / 1.86 |
| 0052 | 0028 at 5 min, scratch velocity, .0017 | 2.8858 / 4.1442 | 2.349 / 3.341 | 30.16 / 29.72 | 1.947 / 2.069 | 3.35 / 1.98 |
| 0053 | 0052 design, prune both | 2.7983 / 4.1085 | 2.242 / 3.244 | 30.16 / 29.71 | 1.939 / 2.074 | 3.34 / 1.96 |
| 0054 | 0052 design, .0006 | 3.2924 / 4.9385 | 2.786 / 3.999 | 29.96 / 29.44 | 2.002 / 2.143 | 3.70 / 2.05 |
| 0055 | 0054 design, prune both | 3.0472 / 5.1463 | 2.593 / 3.978 | 30.00 / 29.43 | 1.989 / 2.144 | 3.54 / 2.04 |

The matched .0017 comparison gives −.0875 medium and −.0357
tiny patch FID with pruning. The small tiny gain is uncertain
given the other seed and device comparisons. At .0006 pruning
again helps medium, while tiny degrades on fewer updates.
Use .0017 for both. The five-minute paired DMD finish improves
the patch metric over the longer 0037 continuation at 25 fewer
GPU minutes. The velocity formulation and dedicated decay
also differ from 0037.

[0053 with separate two-call translators](../../reports/ayvae/ar11_recipe.md)
costs 125.93 GPU minutes vs 240.06 for the long reference and
65.03 elapsed vs 90.03 with ideal parallel placement. It saves
47.5% GPU time. Using five minutes of one-call RF for both
translators gives 135.04 and 65.03 minutes. The tiny path
remains weaker on whole-image FID, PSNR and ΔE even when it
edges past 0015 on patch FID. Try deterministic translators
next, then repeat the endpoint vs velocity comparison with
the two tiny model cards exchanged.

### Which stage contributes the image gains?

The same 1k Axis benchmark at 25 minutes, after the dedicated
paired decay, immediately before starting DMD. Raw weights, T1,
seed 0, one call, no HFF. Arrows join that row to the final score
on the same training path. Each cell has medium / tiny values.

| Run | Patch FID at 25 min → 30 min | FID at 25 min → 30 min | PSNR at 25 min → 30 min |
|---|---|---|---|
| 0052 | 3.2173 / 4.5923 → 2.8858 / 4.1442 | 2.351 / 3.317 → 2.349 / 3.341 | 30.26 / 29.84 → 30.16 / 29.72 |
| 0053 | 3.0886 / 4.5393 → 2.7983 / 4.1085 | 2.249 / 3.240 → 2.242 / 3.244 | 30.29 / 29.82 → 30.16 / 29.71 |
| 0054 | 3.6533 / 5.4849 → 3.2924 / 4.9385 | 2.625 / 3.790 → 2.786 / 3.999 | 30.13 / 29.61 → 29.96 / 29.44 |
| 0055 | 3.4192 / 5.7058 → 3.0472 / 5.1463 | 2.537 / 3.912 → 2.593 / 3.978 | 30.13 / 29.54 → 30.00 / 29.43 |

At .0017, pruning alone accounts for .129 medium and .053 tiny
patch FID improvement between 0052 and 0053 at minute 25.
Medium already nearly matches the long RF teacher's separate
student 0013 at that point. The final five minutes with paired
DMD on 0053 improve patch FID by a further .290 and .431 at a
cost of .13 and .11 dB. Whole-image FID hardly changes. This
within-run comparison measures adding a stage. The matched
time comparison against further regression is in round 10.

### 0053 deployment file

The same [family exporter](../../scripts/analysis/ar11_ayvae/family_bundle.py)
as round 8 verified the saved and reloaded 0053 model on CUDA.
The local file is 80,252,444 bytes with 40,101,714 stored
parameters. Efforts 100 / 20 / 5 use 32,593,640 / 5,886,462 /
1,621,612 parameters after fixing the time. This format packs
three independent models and calibration constants. Load all
three to switch at runtime, or just one to save memory. Input
and output are raw Ay posterior means. The full Axis scores
above are for the unconverted originals.

```bash
python -I scripts/analysis/ar11_ayvae/family_bundle.py 0053
```

### Can the pruned students stop after 15 minutes?

Same protocol, repeat the one-call evaluation on earlier
checkpoints. Low and high learning rates use the same second
half decay relative to their 25-minute paired stages. Only
the .0017 runs enter this comparison.

| Run | Paired time | Patch FID | Whole-image FID | PSNR | ΔE |
|---|---:|---|---|---|---|
| 0052 | 15 min | 3.6117 / 5.2641 | 2.974 / 3.851 | 30.05 / 29.56 | 1.995 / 2.153 |
| 0053 | 15 min | 3.3620 / 5.0117 | 2.515 / 3.726 | 30.10 / 29.52 | 1.956 / 2.131 |
| 0052 | 25 min | 3.2173 / 4.5923 | 2.351 / 3.317 | 30.26 / 29.84 | 1.912 / 2.031 |
| 0053 | 25 min | 3.0886 / 4.5393 | 2.249 / 3.240 | 30.29 / 29.82 | 1.901 / 2.037 |

Pruning saves more early in training. At 15 minutes patch FID
improves by .250 / .252, still trailing fully decayed scratch
at 25 minutes by .145 / .419. Simply cutting the existing
schedule short loses visible progress in the scalar metrics.
A shorter run with its own decay remains an open test.

```bash
runs=research/ar11_ayvae/runs
for run in 0052 0053; do
    for effort in 20 5; do
        for minute in 15 25; do
            python -I research/ar11_ayvae/benchmark.py "$runs/run_${run}.py" \
                --checkpoint "minute_$minute" --effort "$effort" --label "early_${minute}_e$effort"
        done
    done
done
```

The [recipe calculator](../../scripts/analysis/ar11_ayvae/recipes.py)
now checks the fingerprint of the full 100% branch against
its five-minute 0028 checkpoint before counting it as frozen.
For example, the 0053 teacher with the minute-15 or minute-25
compact checkpoints and fitted two-call translators costs
110.91 or 120.91 GPU minutes, versus 125.93 at minute 30.
Elapsed time at minute 15 would still be 60.45 minutes.

```bash
python -I scripts/analysis/ar11_ayvae/recipes.py \
    --recipe paired 0053:100 0053:20/early_25_e20 0053:5/early_25_e5 0016/readout2 0019/readout2 \
    --recipe pruned 0053:100 0053:20 0053:5 0016/readout2 0019/readout2
```

## Round 15 · Direct one-call translation · 2026-12-15

The [native decode and re-encode path](#translator-controls-without-steppe-training)
preserves more fidelity than the current generative translators.
Try predicting the actual clean Ay code from paired sources
with a deterministic network. No teacher trajectories, synthetic
scores or separate RF training. Use 0000 to initialize the same
architecture and source adaptations as round 5. Predict the
negative velocity at zero input residual, sigma one, equivalent
to one Euler call at T0. Optimize normalized residual MSE. Also
test matching the local Fourier amplitude of the standardized
residual in non-overlapping 8×8 latent patches. Use an orthonormal
2D transform and unit loss weight.

| GPU | Run | Source | Objective |
|---|---|---|---|
| 0 | 0056 | Qwen Image 2.1 | MSE |
| 3 | 0057 | Qwen Image 2.1 | MSE + amplitude MSE |
| 2 | 0058 | FLUX.2 small native grid | MSE |
| 1 | 0059 | FLUX.2 small native grid | MSE + amplitude MSE |

Batch four, seed 125, rate 6e-4, 300 warmup steps and decay
over the second half of 30 minutes. Qwen uses 2× latent
upsampling. FLUX.2 stays at 128². Compare against both ordinary
T1 RF and T0 controls, native decode, and the RGB route. Check
the number of training examples on the two 400 W cards.

### Which Axis categories are affected by downsizing?

A separate analysis of 0000 and 0053 during round 15.
Use the same 1,000 1024² images, 16 non-overlapping patches
per image, raw weights, seed 0, T1, no HFF. The base uses
four corrected calls, shift 1.25, c=.55. Each 0053 path
uses a single Euler call, shift 1. Cells show patch FID /
PSNR in dB. Compare models within each row. The much smaller
subset sizes affect FID and differ among categories.

| Axis class | Images | 0000 47.57M | 0053 47.57M | 0053 9.89M | 0053 2.65M |
|---|---:|---:|---:|---:|---:|
| Animals | 100 | 15.073 / 28.93 | 15.499 / 29.20 | 16.332 / 28.94 | 20.044 / 28.62 |
| Architecture and interiors | 100 | 13.749 / 27.67 | 13.805 / 27.96 | 14.932 / 27.73 | 18.820 / 27.44 |
| Cinematic | 100 | 16.902 / 28.33 | 17.232 / 28.59 | 18.183 / 28.34 | 22.122 / 28.02 |
| People | 100 | 11.330 / 32.34 | 11.272 / 32.59 | 11.901 / 32.24 | 14.229 / 31.76 |
| Nature and macro | 175 | 9.621 / 27.66 | 10.142 / 27.92 | 10.476 / 27.62 | 12.869 / 27.28 |
| Night and neon | 175 | 8.609 / 30.35 | 8.651 / 30.63 | 9.554 / 30.30 | 12.437 / 29.80 |
| Robotics | 100 | 10.809 / 34.50 | 10.897 / 34.73 | 11.775 / 34.25 | 14.783 / 33.56 |
| Vehicles | 150 | 7.774 / 32.61 | 8.013 / 32.86 | 8.786 / 32.48 | 11.937 / 31.88 |
| All pooled | 1,000 | 2.348 / 30.22 | 2.555 / 30.48 | 2.798 / 30.16 | 4.108 / 29.71 |

Recomputed pooled patch FID reproduces the benchmark to
9e-8. The local paired standard error of the change vs the
base is .018 / .029 / .081 for the three paths from largest
to smallest. This quantifies sensitivity to the image mix
only. PSNR improves on 993 / 508 / 77 of 1,000 images
respectively. Relative to the full 0053 path, the largest
tiny PSNR penalties are in robotics (−1.17 dB) and vehicles
(−.98 dB). All eight classes favor 0053 full over medium and
medium over tiny on both measures.

The six-way comparison uses one image per category from the
original gallery. The first benchmark batch of each model and
all eight saved four-call images reproduced pixel for pixel.
Verified 48 checksums in the archive and both selectors, swap,
keyboard controls, zoom and reset at 320, 390 and 1440 pixels.

```bash
analysis=scripts/analysis/ar11_ayvae
python -I "$analysis/paired_features.py" 0000 --effort 12 --label short4 --examples
for effort in 100 20 5; do
    python -I "$analysis/paired_features.py" 0053 --effort "$effort" --examples
done
python -I "$analysis/by_class.py" 0000_short4 0053_e100 0053_e20 0053_e5
python -I "$analysis/paired_fid.py" 0000_short4 0053_e100 0053_e20 0053_e5
python -I "$analysis/axis_variants.py" 0053:100 0053:20 0053:5
```

### Five-minute comparison and the effect of T0

CPU FP32, eight full Axis frames, two random draws at seed
411, no HFF. At T0 both outputs match exactly. Compare raw
Ay MSE to the high-resolution codes, RMS of the standardized
residual relative to the actual paired target, the relative
Frobenius distance between channel covariances, and normalized
8×8 Fourier amplitude MSE. All except raw MSE use residuals
above the same fitted linear base. These full-frame values are
a small diagnostic. Image-quality decisions use Axis v1 1k.

| Source | Run | Time | Calls | T | Raw MSE | Relative RMS | Covariance error | Amplitude MSE |
|---|---|---|---|---:|---:|---:|---:|---:|
| Qwen | 0016 | Full | Corrected 4 | 1 | .15526 | .968 | .081 | .197 |
| Qwen | 0020 | Full | RF 1 | 1 | .15731 | .963 | .089 | .199 |
| Qwen | 0020 | Full | RF 1 | 0 | .08865 | .872 | .249 | .144 |
| Qwen | 0056 | 5 min | Direct 1 | 0 | .12065 | .795 | .346 | .212 |
| Qwen | 0057 | 5 min | Direct 1 + amplitude | 0 | .12044 | .845 | .277 | .192 |
| FLUX.2 | 0019 | Full | Corrected 4 | 1 | .07213 | .939 | .183 | .204 |
| FLUX.2 | 0022 | Full | RF 1 | 1 | .07291 | .936 | .184 | .205 |
| FLUX.2 | 0022 | Full | RF 1 | 0 | .04101 | .877 | .279 | .138 |
| FLUX.2 | 0058 | 5 min | Direct 1 | 0 | .05284 | .839 | .342 | .186 |
| FLUX.2 | 0059 | 5 min | Direct 1 + amplitude | 0 | .05787 | .889 | .302 | .192 |

For 0016 and 0019 use shift 1.25 with velocity correction .55.
For all other rows use a single Euler call. T0 alone reduces
raw MSE by 44% for both RF translators while suppressing
variation. For Qwen the five-minute direct path is nearly
tied in MSE with or without the amplitude loss, which recovers
.049 of the relative RMS. The two FLUX cards have substantially
different throughput. Check actual exposure and decoded images
before preferring either loss.

```bash
analysis=scripts/analysis/ar11_ayvae
for run in 0020 0022; do
    python -I "$analysis/coupling.py" "$run" --steps 1 --shift 1 --full --temperature 0 --fidelity
done
for run in 0056 0057 0058 0059; do
    python -I "$analysis/coupling.py" "$run" --checkpoint minute_05 --steps 1 --shift 1 --full --fidelity
done
python -I "$analysis/residual_power.py" 00{16,19}_model_4_1.25_c0.55 00{20,22}_model_1_1{,_t0} 005{6,7,8,9}_minute_05_1_1_t0
```

### A zero-noise covariance control

A deterministic model trained with residual MSE may reduce
texture even when its output is more faithful to the image.
Test whether a linear output layer can trade a little fidelity
for more realistic residual statistics at negligible cost.
Fit only on 4KLSDB. Use exactly the 96 images, 32 held-out
images and 32×32 regions used in the deterministic readout
test in round 12. Run the full source image through the model
at T0. For its output velocity X and the actual normalized
Ay residual Y, fit a constant offset plus a 32×32 matrix.
With both tables centered, solve these two problems.

- Minimize squared prediction error.
- Minimize squared prediction error among maps that reproduce
  the empirical channel covariance of Y exactly. Whiten X
  and parameterize the map as a rotation followed by the
  Cholesky factor of Y's covariance. Solve the resulting
  orthogonal Procrustes problem by singular value decomposition.

The two image tests use the constrained solution and
the halfway point between these solutions. Reuse the existing
one-call readout implementation, padding the matrix with
zero weights on the initial noise. No Axis labels are used.
Synthetic tests at 1, 7 and 32 dimensions recover noiseless
linear targets, match covariance on noisy targets and agree
with an independent calculation of the optimal squared error.

```bash
analysis=scripts/analysis/ar11_ayvae
python -I "$analysis/check_diagnostics.py"
for model in 0056 0057 0058 0059; do
    python -I "$analysis/fit_covariance.py" "$model"
done
for model in 0056 0058; do
    for level in half matched; do
        AR11_PARENT="$model" AR11_COVARIANCE="$level" python -I research/ar11_ayvae/benchmark.py "$analysis/covariance_probe.py"
    done
done
```

### 15-minute deterministic estimates

Repeat the above eight-image diagnostic with the same seed,
raw weights at 15 minutes, one T0 call and no HFF. References
are the completed one-call RF translators evaluated at T0.

| Source | Run | Raw MSE | Relative RMS | Covariance error | Amplitude MSE |
|---|---|---:|---:|---:|---:|
| Qwen | 0020 | .08865 | .872 | .249 | .144 |
| Qwen | 0056 | .09569 | .835 | .295 | .163 |
| Qwen | 0057 | .09740 | .875 | .234 | .154 |
| FLUX.2 | 0022 | .04101 | .877 | .279 | .138 |
| FLUX.2 | 0058 | .04389 | .883 | .263 | .148 |
| FLUX.2 | 0059 | .04621 | .898 | .235 | .148 |

The Qwen amplitude loss keeps its residual RMS near that
of the completed RF control, with .00171 higher raw error
than the direct MSE-only version. The FLUX.2 amplitude loss
also lowers covariance error but training exposures differ.
The two MSE-only 15-minute outputs are about 7–8% behind
the full T0 RF controls in raw MSE.

### Production memory at the five-minute DMD stage

The [state budget](../../scripts/analysis/ar11_ayvae/state_budget.py)
uses the actual parameter counts and the candidate RGB shapes
from the geometry check above. Count FP32 model weights,
gradients and two Adam moments, plus BF16 fixed samplers.
Each trainable parameter has 12 bytes without its gradient
and 16 with it. Both auxiliary networks keep moments. The
first discards its gradients before the second runs. The
medium generator's gradients persist during the tiny path's
update. A two-iteration CPU AdamW check verifies the byte
accounting on a small example.

| Stage | State only, proxy GiB | Measured proxy peak GiB | State only, candidate GiB |
|---|---:|---:|---:|
| 0000 pretrain | .709 | 15.35 | 7.472 |
| 0009 full-size one-step RF | .797 | 15.54 | 8.406 |
| Paired regression with only the one-call teacher | .275 | — | 2.744 |
| 0053 regression with scores already loaded | .896 | 7.35 | 9.282 |
| 0053 DMD with all networks resident | 1.772 | 22.61 | 18.549 |
| DMD without the redundant FP32 export copy | 1.595 | — | 16.680 |
| Same with one resident auxiliary and its moments | 1.063 | — | 11.076 |

The measured peaks are the raw weights during training on
4KLSDB 1024², batch four, no HFF. No image benchmark is
involved. The candidate columns model 501.47M / 101.55M /
19.91M parameters. These are lower bounds for the stated
placements. They omit activations, autocast and compiler
buffers, CUDA graphs, optimizer scratch, EMA and any DDP
overhead. At batch four, storing even one BF16 128² tensor
per full transformer block grows from .56 to 3.38 GiB,
given the 3× width and 2× depth. The actual workspaces and
peak memory still require a scale test. Never infer a
production batch size from these numbers. Moving auxiliary
networks between host and GPU can slow training. Another
option is to learn a small residual over the real score.

```bash
python -I scripts/analysis/ar11_ayvae/state_budget.py --json
```

### Do Qwen and FLUX.2 push shared weights in opposite directions?

[Measure gradient agreement](../../scripts/analysis/ar11_ayvae/transfer_gradients.py)
on the two-source models from round 12. CPU FP32, 24 4KLSDB
training images, full 1024², seed 717, no HFF. No decoding.
Form six batches of four. Each batch contains one image at
each of σ=.1, .3, .6 and .9. The two sources use the same
images, noise and times. Use velocity MSE, with 47,454,312
shared parameters excluding the two input projections and
the two source offsets. Compute a gradient for each batch
and source before clipping or AdamW scaling. A CPU check
matched the accumulated gradients to a direct batch on
small inputs, with the unused input head receiving no
gradient. The full diagnostic took 576–674 s per CPU lane.

Median cosine of shared gradients. Compare the six aligned
cross-source pairs and the 30 pairs with different batches.
The same-source controls also use different batches. The
last column compares the two mean gradients over all 24
training images. Negative count refers to the 30 unmatched
cross-source pairs. These are dependent observations.

| Run | Snapshot | Matched | Unmatched | Negative | Qwen vs Qwen | FLUX vs FLUX | Mean gradients |
|---|---|---:|---:|---:|---:|---:|---:|
| 0044 from 0000 | 5 min | .128 | .065 | 0 | .605 | .534 | .130 |
| 0044 from 0000 | Final | .206 | .027 | 9 | .081 | .047 | .244 |
| 0046 scratch | 5 min | .346 | .264 | 0 | .513 | .391 | .502 |
| 0046 scratch | Final | .252 | .056 | 2 | .102 | .045 | .390 |

No negative cosine across the 24 matched pairs from four
checkpoints. Even at minute five, gradients of the warm
model on unrelated batches within a source align much more
than across sources. At minute five on 0044, feed-forward
and output groups account for 25.1% and 29.1% of the mean
squared gradient norm. Their median cross-source cosines on
unrelated batches are .012 and .009, versus .300 for the
shared source encoder. Near the end of training even within
a source, agreement is much weaker.

These probes show limited sharing of early updates on 0044.
They do not support general destructive interference or
exclude an effect of halving the examples per source. Test
paired-source scheduling or a private output or feed-forward
path before assuming a need for gradient projection.

```bash
for run in 0044 0046; do
    for checkpoint in minute_05 model; do
        python -I scripts/analysis/ar11_ayvae/transfer_gradients.py "$run" --checkpoint "$checkpoint" --count 24
    done
done
```

### Round 15 results

All four jobs passed smoke, trained for the full 30 minutes and
completed the original benchmark. Every row starts from 0000
and updates the entire translator. Batch four, raw weights, one
Euler call at T0, seed 0, no HFF. Axis v1 1k, same Ay high RGB
decoder. RF controls use the final one-call models at T1.
Reference rows use the native decoder without Steppe. Latency
is batch one through the predicted latents, excluding decoding.

| Source | Run / loss | Updates | Samples | Patch FID | FID | PSNR | ΔE | Ay MSE | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | Native | — | — | 2.4406 | .595 | 35.84 | 1.054 | — | — |
| Qwen | 0020 RF | 6,244 | 24,976 | .8141 | 1.162 | 33.31 | 1.450 | .15463 | 7.90 |
| Qwen | 0056 MSE | 10,708 | 42,832 | 1.8108 | 1.068 | 34.29 | 1.266 | .08335 | 7.99 |
| Qwen | 0057 + amplitude | 10,688 | 42,752 | 2.0187 | 1.026 | 34.31 | 1.266 | .08510 | 7.90 |
| FLUX.2 | Native small | — | — | .6808 | .780 | 36.53 | 1.123 | — | — |
| FLUX.2 | 0022 RF | 3,988 | 15,952 | .7252 | 2.020 | 34.37 | 1.829 | .07319 | 9.80 |
| FLUX.2 | 0058 MSE | 8,776 | 35,104 | .8186 | 1.128 | 35.93 | 1.189 | .03809 | 10.13 |
| FLUX.2 | 0059 + amplitude | 6,824 | 27,296 | .8376 | 1.229 | 35.77 | 1.222 | .04015 | 10.33 |

0020 and 0022 additionally need the preceding 30-minute
0016 and 0019 fine-tunes. On Qwen the two direct runs have
nearly identical exposure. Fourier supervision lowers the
eight-frame amplitude error from .1389 to .1305 and the
covariance gap from .244 to .183, yet worsens patch FID by
.208 on the full set. On FLUX.2 it also lowers the covariance
gap (.199 to .174), with .1205 vs .1215 amplitude error. The
slower card gave 0059 22% fewer updates than 0058, so the
difference between these losses on FLUX.2 remains unresolved.

Direct prediction improves PSNR over T1 RF by .97 dB on
Qwen and 1.57 dB on FLUX.2 using the unrounded scores. The
patch penalties are .997 and .093. For FLUX.2, 0058 also
comes close to the [RGB route](#translator-controls-without-steppe-training)
on patch FID (.8186 vs .8342) and latent MSE (.03809 vs
.03822). It loses .50 dB to that route and cuts translation
time from 119.5 to 10.1 ms. The RGB route still has lower
whole-image FID and ΔE. Comparing to native FLUX.2 decode,
all learned routes require a tradeoff to get Ay codes.

### Zero-noise controls

Run the full RF translators at T0 and compare with two T0
calls of their undistilled parents, fitted on clean training
pairs as in [round 12](#deterministic-one-call-output-without-rf).
The full-frame fit uses one 32×32 region from each of 96
4KLSDB images, with 32 different images for selection.
Qwen selected channelwise coefficients at σ=.6. FLUX.2
selected a shared scalar fit at σ=.8. They used 20.23 and
21.13 seconds including setup and verification.

Axis v1 1k, raw weights, seed 0, no HFF. Native reference
rows reconstruct the source. RF and direct use one Euler call
at shift 1. Two-call T1 projections fit 30-step Euler at
shift 2, using the corresponding [teacher fits](#translator-distillation-by-fitting-the-output).
All rows except the native references decode with Ay high.

| Source | Model | T | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | Native | — | 2.4406 | .595 | 35.84 | 1.054 | — |
| Qwen | 0016 teacher fit, two calls | 1 | .8381 | 1.197 | 33.28 | 1.456 | 14.52 |
| Qwen | 0016 true Ay fit, one call | 0 | 1.7343 | 1.059 | 34.28 | 1.279 | 7.80 |
| Qwen | 0016 true Ay fit, two calls | 0 | 1.6078 | .920 | 34.54 | 1.231 | 14.12 |
| Qwen | 0020 RF | 0 | 1.6165 | .952 | 34.44 | 1.249 | 8.70 |
| Qwen | 0056 direct | 0 | 1.8108 | 1.068 | 34.29 | 1.266 | 7.99 |
| FLUX.2 | Native small | — | .6808 | .780 | 36.53 | 1.123 | — |
| FLUX.2 | 0019 teacher fit, two calls | 1 | .7261 | 2.006 | 34.27 | 1.880 | 16.63 |
| FLUX.2 | 0019 true Ay fit, one call | 0 | .8328 | 1.824 | 35.04 | 1.688 | 8.79 |
| FLUX.2 | 0019 true Ay fit, two calls | 0 | .7572 | 1.404 | 35.23 | 1.490 | 15.02 |
| FLUX.2 | 0022 RF | 0 | .7553 | 1.471 | 35.19 | 1.586 | 10.00 |
| FLUX.2 | 0058 direct | 0 | .8186 | 1.128 | 35.93 | 1.189 | 10.13 |

A second call compensates for most of the gap between the
one-call T0 fit and full T0 RF on both sources. Those two-call
fits use no trajectory labels. Qwen's most faithful T0 fit
still trails the RGB conversion at 35.82 dB. For FLUX.2 the
direct network gains .75 dB over T0 RF and .71 dB over the
two-call T0 fit. This separates the benefit of paired training
from the effect of turning off the noise. Keep T1 fitted heads
for texture and a second set of T0 heads if fidelity control
is wanted. Both sets share the same tuned weights. Fitting all
four would add 94.57 seconds to the 125.04 GPU minutes of
training, giving 126.62 GPU minutes total.

```bash
analysis=scripts/analysis/ar11_ayvae
benchmark=research/ar11_ayvae/benchmark.py
for parent in 0016 0019; do
    python -I "$analysis/fit_target_readout.py" "$parent"
    AR11_PARENT="$parent" AR11_WEIGHTS=model AR11_CALLS=2 python -I "$benchmark" "$analysis/target_probe.py"
done
runs=research/ar11_ayvae/runs
for parent in 0020 0022; do
    python -I "$benchmark" "$runs/run_${parent}.py" --temperature 0 --label temperature_0
done
```

### Covariance correction depends on the source

Run the [linear control](#a-zero-noise-covariance-control)
on the four direct models. On the 96 fit images all four
constraints agree with the target covariance to relative
error below 7e-8. On the other 32 4KLSDB images, the
unconstrained → halfway → constrained relative errors are
.235 → .128 → .059 on 0056, .239 → .130 → .053 on 0057,
.221 → .126 → .075 on 0058 and .230 → .130 → .072 on
0059. Calibration took 9.95 / 9.88 / 10.17 / 10.03 GPU
seconds including setup. Each used 128 predictions and
12 verification calls. The held-out 4KLSDB images served
only to check the linear fit.

Full Axis v1 1k, raw fine-tunes from 0000, one call, T0,
seed 0, no HFF. Compare the original network with the two
adjusted outputs. The original prediction differs from the
unconstrained fitted output. See the [native references and
T1 RF](#round-15-results) above.

| Source | Network and output | Patch FID | FID | PSNR | ΔE | Ay MSE | ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | 0056 original | 1.8108 | 1.068 | 34.29 | 1.266 | .08335 | 7.99 |
| Qwen | 0056 half | 2.0288 | 1.049 | 34.29 | 1.275 | .08571 | 7.81 |
| Qwen | 0056 matched | 2.2175 | 1.132 | 34.13 | 1.322 | .09257 | 7.86 |
| FLUX.2 | 0058 original | .8186 | 1.128 | 35.93 | 1.189 | .03809 | 10.13 |
| FLUX.2 | 0058 half | .7944 | 1.155 | 35.91 | 1.200 | .03908 | 9.99 |
| FLUX.2 | 0058 matched | .7740 | 1.209 | 35.79 | 1.233 | .04166 | 9.68 |

Use the adjustment only for FLUX.2 when willing to lose
.14 dB for a .045 patch improvement. At .7740 patch FID
it is close to .7651 for short RF, with 1.64 dB higher
PSNR, .69 lower ΔE and fewer training stages. The training
exposure and seeds differ. Replicate before treating the
small patch gap as real. The two adjusted Qwen heads move
in the wrong direction for texture. Simple second moments
alone do not predict image quality.

```bash
python -I scripts/analysis/ar11_ayvae/recipes.py \
    --recipe mixed 0053:100 0053:20 0053:5 0020/early_05 0058/covariance_matched \
    --recipe mixed_fit 0053:100 0053:20 0053:5 0016/readout2 0058/covariance_matched
```

### Fine detail on the full Axis set

Use [AR09's luma measurement](../../scripts/analysis/ar09_vae/frequency.py)
on the 1,000 ordered Axis v1 photos with the [AR11 adapter](../../scripts/analysis/ar11_ayvae/axis_spectra.py).
RGB bytes, separable Hann window and radial frequency bands in
cycles per output pixel. Pool energy and cross-products over
images. Each cell reports power relative to the original and
correlation to its Fourier coefficients. The original itself
would give 1 / 1. Direct RGB bilinear uses the input pixels.
The raw 0000 teacher uses four corrected calls, shift 1.25
and correction .55. 0053 uses one Euler call at shift 1.
All use T1, seed 0, no HFF. Each method reproduced all eight
gallery images exactly and mean PSNR within .00001 dB.

| Model | 1/64–1/8 | 1/8–1/4 | 1/4–3/8 | 3/8–1/2 |
|---|---:|---:|---:|---:|
| Bilinear | .902 / .998 | .319 / .938 | .068 / .517 | .009 / .096 |
| 0000 | .998 / .996 | .972 / .756 | 1.007 / .263 | 1.134 / .084 |
| 0053 full | 1.003 / .996 | .968 / .776 | .887 / .281 | 1.105 / .088 |
| 0053 medium | 1.001 / .995 | .975 / .758 | .871 / .263 | 1.107 / .079 |
| 0053 tiny | .998 / .993 | .928 / .736 | .792 / .228 | 1.158 / .062 |

The tiny model has the most power and the least agreement in
the finest band. With 10,000 paired image bootstrap draws, its
correlation difference vs full 0053 is −.0255 [−.0294, −.0223]
and medium is −.0094 [−.0108, −.0082]. The tiny model also
has less energy in the band just below. The 95% intervals
describe how the result varies with the image mix, conditional
on these weights and noise. More energy alone does not mean
the details were recovered.

```bash
spectrum=scripts/analysis/ar11_ayvae/axis_spectra.py
python -I "$spectrum" --collect bilinear
python -I "$spectrum" --collect 0000 --effort 12 --label short4
for effort in 100 20 5; do
    python -I "$spectrum" --collect 0053 --effort "$effort"
done
python -I "$spectrum" --intervals 0053_e100 0053_e20 0053_e5 0000_short4 bilinear
```

### Paired image checks at close

Recompute 16 native Inception patches per image and group
by image using the [paired sensitivity analysis](../../scripts/analysis/ar11_ayvae/paired_fid.py).
Axis v1 1k, raw, T1, seed 0, no HFF. Single Euler call on
all models except 0000, which uses four corrected calls,
shift 1.25, c=.55. Bilinear is the direct RGB reference.
Values are second minus first. Local standard errors measure
sensitivity to image composition only.

| Change | Patch FID difference | Local SE | PSNR change, dB | Images with higher PSNR |
|---|---:|---:|---:|---:|
| Bilinear → 0000 | −5.0345 | .1609 | −2.303 | 94 |
| Bilinear → 0053 full | −4.8270 | .1596 | −2.044 | 122 |
| Bilinear → 0053 medium | −4.5838 | .1629 | −2.365 | 76 |
| Bilinear → 0053 tiny | −3.2736 | .1753 | −2.813 | 37 |
| 0029 → 0053 full | +.0674 | .0165 | +.291 | 1,000 |
| 0029 → 0053 tiny | −.5334 | .0313 | +.118 | 852 |
| 0025 → 0026 paired DMD, one → five auxiliary updates | −.0060 | .0040 | +.004 | 700 |
| 0026 → 0027 five auxiliary updates, drop paired loss | −.0901 | .0176 | −.218 | 8 |

0053 tiny has lower patch FID than 0029 tiny within each
of the eight categories. The pooled full-size comparison
favors 0029 even though 0053 has lower patch FID in seven
categories and has higher PSNR on all 1,000 images.
Pooling changes both sample size and the feature covariance.
FID on the pooled distribution is not an average of class
FIDs. Against bilinear all four model settings reduce patch
FID in every category, with lower mean PSNR in every category.

With five auxiliary updates, removing the paired term
improves patch FID in four categories and worsens it on
people, night, robotics and vehicles. All eight categories
lose PSNR. Card throughput and the number of student updates
differ, so this is a fixed-time recipe comparison.

```bash
analysis=scripts/analysis/ar11_ayvae
for run in 0026 bilinear; do
    python -I "$analysis/paired_features.py" "$run" --examples
done
for effort in 5 100; do
    python -I "$analysis/paired_features.py" 0029 --effort "$effort" --examples
done
python -I "$analysis/paired_fid.py" 0026 bilinear 0029_e5 0029_e100
python -I "$analysis/paired_fid.py" --reuse 0026 0027
python -I "$analysis/paired_fid.py" --reuse bilinear 0000_short4 0053_e100 0053_e20 0053_e5
python -I "$analysis/by_class.py" 0024 0025 0026 0027
python -I "$analysis/by_class.py" bilinear 0000_short4 0053_e100 0053_e20 0053_e5
python -I "$analysis/by_class.py" 0029_e100 0053_e100 0029_e5 0053_e5
```

### Export verification on the full benchmark

Re-evaluate the reloaded bf16 fixed-time models with embedded
calibration, raw weights, one call at shift 1, seed 0, no HFF.
Same Axis v1 1k RGB protocol as the originals. 0053 uses T1.
0058 uses T0 without the optional covariance adjustment.
Arrows join each original to the converted model. These are
conversion checks, with no new training.

| Model | Active M after folding | Patch FID | Whole FID | PSNR |
|---|---:|---|---|---|
| 0053 full | 32.594 | 2.5551 → 2.5567 | 1.770 → 1.771 | 30.481 → 30.481 |
| 0053 medium | 5.886 | 2.7983 → 2.7961 | 2.242 → 2.241 | 30.160 → 30.161 |
| 0053 tiny | 1.622 | 4.1085 → 4.1103 | 3.244 → 3.245 | 29.711 → 29.709 |
| 0058 FLUX.2 direct | 28.611 | .8186 → .8188 | 1.128 → 1.128 | 35.934 → 35.931 |

The largest absolute changes are .00224 patch FID and
.00285 dB. All four direct models 0056–0059 passed the
one-image save and reload check, including the zero-noise
path. The 0058 export is 54.63 MiB. The 0053 export is
76.53 MiB for all three efforts. Folding assumes a single
diffusion time and fixed condition. Revisit for HFF or
multistep inference. Keep fitted outputs with the specific
unfolded checkpoints used in calibration.

```bash
analysis=scripts/analysis/ar11_ayvae
benchmark=research/ar11_ayvae/benchmark.py
python -I "$analysis/family_bundle.py" 0053
python -I "$analysis/bundle.py" 0056 0057 0058 0059
for effort in 100 20 5; do
    AR11_PARENT=0053 python -I "$benchmark" "$analysis/bundle_probe.py" --effort "$effort" --label "effort_$effort"
done
AR11_PARENT=0058 python -I "$benchmark" "$analysis/bundle_probe.py"
```

## Final recipe

**AR11 closed on 2026-12-15 after 15 complete rounds.**
Keep one multistep base, then fork the upscaler and both
translator jobs immediately. For one high-quality 2× output
the base already works well with four model calls. For three
fast sizes use the same one-call teacher for both small
models, with a short paired distribution matching finish.
The detailed [training recipe](../../reports/ayvae/ar11_recipe.md)
and [comparisons](../../reports/ayvae/ar11_pipeline.md) give
the operational choices.

### Data and architecture

Use 20,000 fixed 4KLSDB crops, 19,957 distinct, and the
raw RGB branch of `vae_rgb_v1` at step 72,592. No exact
matches to the 1,000 Axis v1 photos were found. Upscaling
uses OpenCV bilinear 512² sources and 1024² targets.
Translate at matched 1024² with Qwen Image 2.1 or FLUX.2
small. All use AyVAE high RGB, no HFF, corruption or alpha
supervision. See [data, controls and startup](instruction.md).

Use a shifted 8×8 window transformer with 64-wide heads,
QK normalization, normalized time conditioning and a 4×
GELU feed-forward layer with a depthwise convolution.
Predict the flow of a per-channel standardized residual over
the bilinearly enlarged low codes for upscaling. Translation
uses a fitted 3×3 residual base per source. Sizes are
width × depth, followed by source width and time width.

| Upscaler | Transformer | Source | Time | Active M |
|---|---:|---:|---:|---:|
| Full | 384 × 12 | 384 | 512 | 47.57 |
| Medium | 192 × 10 | 128 | 320 | 9.89 |
| Tiny | 128 × 6 | 64 | 192 | 2.65 |

### Stage order

Batch four, AdamW (.9, .95), weight decay .01, norm clip
1, linear warmup and second-half linear decay on each
completed stage. All times are training clocks on a 5090.

1. Pretrain 0000 for 30 minutes at .0017, 1,000 warmup
   updates. For four-call inference use shift 1.25, previous
   velocity correction .55, T1. The [sampler test](#short-sampler-validation-on-full-axis)
   compares with 30 Euler calls at shift 2.
2. Run the first five minutes of 0028 from 0000, one-call
   rectified flow (RF) at .0003 with 50 warmup updates.
   Pair noise with eight Euler teacher calls at shift 2.
   Only `minute_05` is needed for the next stage.
3. Initialize the independent student networks in 0053
   with structured prefixes of the one-call teacher. Train
   both velocity predictors on the same labels for 25
   minutes, .0017 with 1,000 warmup updates. Reset optimizer
   state and use five minutes of paired distribution matching
   (DMD) at .00005 with 50 warmup updates. Keep 0000 frozen
   as the real score and update one synthetic score per
   student at .0001 on each step. Stop before DMD for the
   lighter training option. Select one effort at inference.
4. In parallel with steps 2 and 3, tune all weights from
   **0000** separately for each source at .0006 with 300
   warmup updates for 30 minutes. Use Qwen 0016 with learned
   2× spatial upsampling from 64² to 128² and FLUX.2 0019
   at native 128². Fit [two calls](#translator-distillation-by-fitting-the-output)
   to the teacher trajectory for each. Qwen uses a 3×3
   projection at σ=.5 and FLUX.2 channelwise weights at σ=.6.
5. If one call is required for every output, use 0020 at
   five minutes for Qwen. Its four-call teacher has shift
   1.25 and correction .55. Use .0003, 50 warmup updates,
   with the same early schedule as the 30-minute RF job.
   For FLUX.2 use 0058 **directly from 0000** at T0 plus
   [covariance correction](#covariance-correction-depends-on-the-source)
   or use 0022 at five minutes for the generative option.
   The 0058 branch replaces the FLUX.2 flow and RF stages.

### Five outputs and costs

Axis v1 1k validation, raw weights, seed 0, no HFF. Patch
FID ↓. All upscalers are one call at T1. Translators use
T1 except 0058 at T0. Native decoders score 2.4406 for
Qwen and .6808 for FLUX.2 small. Decoded Ay plus pixel
bicubic gives 7.6734. Ay high oracle gives .2945.

| Recipe | GPU min | Ideal min | Full | Medium | Tiny | Qwen | FLUX.2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0009, 0013, 0015 and full RF 0020 / 0022 | 240.06 | 90.03 | 2.5051 | 3.0809 | 4.1622 | .8141 | .7252 |
| 0053 + fitted two-call 0016 / 0019 | 125.93 | 65.03 | 2.5551 | 2.7983 | 4.1085 | .8381 | .7261 |
| 0053 + short RF Qwen / adjusted direct FLUX.2 | 130.21 | 65.03 | 2.5551 | 2.7983 | 4.1085 | .8371 | .7740 |
| 0053 + short RF 0020 / 0022 | 135.04 | 65.03 | 2.5551 | 2.7983 | 4.1085 | .8371 | .7651 |

Count each required stage up to its checkpoint, shared
ancestors once, and measured projection fitting. Ideal time
assumes immediate access to the four cards. The 125.93
route saves 47.5% GPU time. It uses 85,296 training teacher
image evaluations plus 2,328 fitting calls including checks,
vs 457,424 training calls in the reference. The one-call
alternatives save 45.8% and 43.7%. All exclude data setup,
training warmup, compilation, validation and unused tails
of longer trials. These are reconstructed costs for the
five outputs, distinct from the total study budget.

The 0053 medium patch gain is clear. Its PSNR falls .15 dB
vs 0013. Tiny loses .24 dB and whole FID rises from 2.929
to 3.244 despite slightly better patch FID. For stronger
texture with a larger budget, the dedicated 0015 followed
by five minutes of 0025 gives 3.6937 on the tiny path.
Unpaired 0027 at five minutes gives 3.6335 but worse fidelity.
For the lowest patch FID use the four-call 0000 at 2.3476
and 27.8 ms vs 2.3533 and 204.7 ms with 30 Euler steps.
Both are raw at T1 and exclude VAE decoding.

### Rejected shortcuts and limits

- Nested depth and width missed the compact quality target.
  The best shared width result 0033 gave 2.5082 / 4.0509 /
  6.7804. For one file with effort switching use the
  independent paths in 0053. Pruning helps medium recovery
  when a teacher already exists. The tiny gain is uncertain.
  No evidence here supports paying for a larger pretrain
  solely to prune it.
- DMD helped compact texture. Retain the paired term for
  better image fidelity. Five synthetic updates were no
  better than one within the observed variation. In the
  earlier tiny comparisons the endpoint and velocity models
  saw different amounts of data on different cards.
- Freezing the Qwen transformer was expensive in quality.
  Updating the feed-forward layers and boundaries was
  competitive, with no demonstrated final advantage. Joint
  pretraining spread the budget across tasks and hurt transfer.
  Sharing one translator reduces GPU work but costs fidelity.
  The two FLUX.2 flow layouts tied after exchanging cards.
  Packing was faster for one call in this proxy. The direct
  and fitted recipes here were measured on the native grid.
- This is a fixed-data validation search with few seeds.
  Small differences may reflect training variation. Explicit
  residual recentering, staged unfreezing, paired-source
  scheduling and private feed-forward layers in a shared
  translator remain untested. No further rounds are queued.
- Check candidate 501M / 102M / 20M dimensions and DMD
  memory in a production pilot. Re-establish training lengths,
  calibration and sampler settings with HFF, corrupted and
  generated inputs, other resolutions and native alpha. The
  [memory calculation](#production-memory-at-the-five-minute-dmd-stage)
  and fixed-exposure operation counts are planning estimates.

### Closeout checks

[Verification](../../scripts/analysis/ar11_ayvae/verify.py)
covered 60 complete clocks, finite loss histories, every model
tensor, parameter counts, code and checkpoint hashes, shared
ancestors, 96 primary Axis rows, six extra source evaluations
and four references. Completed training clocks sum to 30.012
GPU hours. That excludes the [interrupted attempt](#interrupted-launch)
at round 12, which was repeated in full, plus all setup and
diagnostic work. The [offline explorer](../../scripts/analysis/ar11_ayvae/planner.py)
combines seven upscaler families with 18 translator choices.
It checks each cost and timeline against the training records.
No AR11 checkpoint was published.
