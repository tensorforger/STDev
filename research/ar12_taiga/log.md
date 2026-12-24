# AR12 · Taiga experiment log

[Protocol](instruction.md) · [Reference inventory](references.md)

## Status

2026-12-24 · Complete. All 216 training runs and 698 full Axis measurements are recorded. [Final recipe](#final-recipe) · [Selections](../../reports/vaes/taiga.md) · [Pipeline](../../docs/pipelines/taiga.md).

## Key findings

* On Axis v1 1k both Medium decoders beat native patch FID and latency. H3 0194 raw uses one fixed call. FLUX.2 0191 raw uses three corrected calls. Both direct Low models pass patch FID 5. BF16 deployment graphs on RTX 5090, seed 917, no HFF.
* FLUX.2 Medium reduces total MSE but increases error of 32 × 32 pixel means on average on both sets. H3 Medium improves both. Seed 917, BF16 selected graphs vs eager stock, no HFF.
* The largest H3 High textile change with 512-pixel tiles drops from 70.78 levels in optimized BF16 to 4.72 in FP16 and 0.011 in FP32. Same weights and seed, each compared against its own full frame, no HFF.
* On 37 screened training crops, swapping the RGB renderers between direct and staged transfers increased LPIPS on all eight sets of 37. Choose on final RGB and export the renderer with its predictor.
* At equal one-hour cost, switching from velocity to RGB at minute 30 improves patch FID by 26.1% on H3 and 16.5% on FLUX.2 versus continuing velocity. Raw BF16, four corrected calls, seed 917, no HFF on Axis v1 1k.
* Adding 30 minutes of velocity before the same RGB adaptation improved PSNR on all 1,000 Axis images for both sources at both rates. Raw BF16 graphs, four corrected calls at shift 1.25, correction 0.55, noise 1 and no HFF.
* Tiled Medium gains 0.471 dB over H3 stock and 0.193 dB over FLUX.2 on 16 matched 4K images. Keep edge masking. Host state holds the measured 4K and 8K landscape GPU peaks equal to 0.1 MiB. BF16, selected models and no HFF.
* Learning the fitted High base during direct transfer improves PSNR on 987 H3 and 975 FLUX.2 examples. Neither route beats stock after 30 minutes. Axis v1 1k, raw optimized BF16, seed 917 and no HFF.
* Transferring a one-call Medium for 30 minutes gives patch FID 2.619 on H3 and 0.819 on FLUX.2 at about 22 ms. A frame correction helps FLUX.2 patch FID but increases color error in both spaces. Axis v1 1k, optimized raw BF16, seed 917, no HFF.
* Six locked models, 1,000 Axis v1 1k and 1,000 reserved
  4KLSDB photographs at 1024². Axis patch FID at seed 917,
  BF16 with null HFF, is 1.069 / 1.157 / 4.529 on H3 and
  0.344 / 0.367 / 4.010 on FLUX.2 for High / Medium / Low.
  Both Medium decoders beat stock on latency and patch FID.
  Mask incomplete windows at the true edge. Inspect grain
  on direct H3 generator codes.
* The long High runs reach 1.0688 on H3 and 0.3450 on
  FLUX.2. Both narrower Low runs pass at 4.5340 and 4.0098.
  Eager raw BF16 on Axis v1 1k with training samplers and no HFF.
  With optimized graphs, one-call H3 0194 beats 0190 EMA
  on PSNR for 993 of 1,000 photos. On FLUX.2 the three-call
  0191 beats the one-call 0195 on 989.
* RGB adaptation of the opposite Taiga High alone loses
  2.643 dB on H3 and 7.971 dB on FLUX.2 to using the opposite
  translator with a velocity stage. Transferred Low after
  30 minutes passes on FLUX.2 (2.5576) and misses on H3
  (5.5740). Axis v1 1k, optimized raw BF16, seed 917, no HFF.
* Increasing Low phase weight from 1 to 4 reduces grid RMS
  from 1.073 to 0.261 on H3 and 1.477 to 0.620 on FLUX.2 with
  batch reduction. The average patch FID cost is 2.12% and
  3.06% over both reductions. Raw direct BF16 optimized graphs
  on Axis v1 1k at 1024², no HFF.
* H3 0172 and FLUX.2 0179 are the fastest passing Low trials
  at 4.9216 in 0.2782 ms and 4.2588 in 0.1814 ms. A 32-channel
  stage costs 5.44% and 25.82% on the same initial models
  used for the controls, with candidates at 0.2328 and
  0.1456 ms. Five blocks on a single 5090 per encoder, raw
  fused BF16 graphs, direct with no HFF on Axis v1 1k.
* Groups of 128 DINOv2 channels slightly improve Low
  patch FID by 0.38% on H3 and 0.27% on FLUX.2. The same change
  costs 1.05–1.86% on High at the 30-minute checkpoint.
  Three-call training matches the four-call FLUX.2 midpoint
  on patch FID and gains 0.070 dB. Raw optimized BF16 on Axis
  v1 1k, unit noise for predictors, no HFF.
* Increasing the draw probability of 1024² base photos
  from 35% to 74% helps one-call Medium by 3.4% and 2.7%
  in patch FID and Low by 4.5% and 5.8%. The trade costs
  0.02–0.06 dB. Low LPIPS improves on 76% of H3 and 90% of
  FLUX.2 images. Raw optimized BF16, Axis v1 1k, no HFF.
* Shortening the Medium predictor to 12 blocks increases
  patch FID by 17–18% at equal training time. Two calls with
  eight layers are about as slow as a single full prediction
  and trail by 1.07–1.10 dB. The native input path helps
  textured LPIPS and FLUX.2 PSNR, with a small FLUX.2 patch
  FID cost. Axis v1 1k, optimized BF16 graphs, unit noise, no HFF.
* Preserve the last prediction time to shorten four calls to three.
  FLUX.2 0115 reaches 0.3672 at 313 ms, 0105 0.3937 at 108 ms.
  BF16 graphs, raw weights, seed 917, unit noise, no HFF on Axis
  v1 1k. Optional E4M3 cuts latency but increases patch FID on
  all ten tests.
* A DINOv2 token critic helps both direct WiT transfers,
  averaging 5.22% and 5.36% lower patch FID over both moment
  settings. With the critic present, moments help H3 by 0.0671
  and hurt FLUX.2 by 0.0095. Without moments, 0142/43 give
  the best LPIPS and whole FID of this family. Raw optimized
  BF16, direct, Axis v1 1k, seed 917, no HFF.
* Narrowing the stride-four features on H3 gives 4.8596 at
  0.2995 ms with two residual skips. FLUX.2 reaches 4.4097 at
  0.1913 ms with a 4× head and no residual blocks. A packed
  8× head at 0.1896 ms barely passes at 4.9957. Raw BF16 graphs,
  direct, no HFF on Axis v1 1k.
* The third call preserves four-call quality when the last
  prediction stays at time 5/17. With 0078/79 and shift 5/6,
  optimized BF16 graphs give 1.1555 and 0.4034 at 108.5 and
  114.2 ms. Retain final-call gradients and DINOv2 feature
  retention 0.97 for fixed-time training. One-call Medium
  0128/29 reaches 1.2361 and 0.4899 at about 22 ms. Axis v1 1k,
  seed 917, no HFF.
* A frozen native encoder, 512 training pairs, Ay WiT and
  40 minutes of RGB training reach 2.0558 and 0.5588 patch FID
  on H3 and FLUX.2 in under 5 ms. At equal time, 256² crops and
  base photos beat 512² and the full mix on both. Axis v1 1k,
  raw BF16 graph, no noise or HFF.
* The larger pretrained FLUX.2 flow reaches 0.3658 patch FID,
  0.692 whole FID and 36.87 dB at 414 ms on a captured graph.
  H3 keeps the smaller 103M predictor. Growing it to twice the
  width at equal time hurts patch FID on both sources.
* Two trained calls keep the four-call patch FID within
  1.2 local standard errors at 22–26% lower latency. True crop
  borders improve FLUX.2 to 0.3936 at 36.66 dB and hurt H3
  by 0.0166 patch FID. Raw BF16 graphs, Axis v1 1k, unit noise,
  no HFF. Fused input packing saves 21–23 µs on the best Low pair.
* H3 0094 improves Low latency to 0.3654 ms at patch FID
  4.8606. Retain the two residual blocks. FLUX.2 0067 still
  leads at 0.3191 ms and 3.9937. Opposite-source High starts
  at 2.0931/0.6384 after 60 minutes of velocity adaptation.
* Mixed one-call WiT training reaches 1.3162 on H3 and 0.5149 on
  FLUX.2 (0086/87). The much faster 19M direct models reach
  1.9215/0.5247 (0088/89). Raw BF16, Axis v1 1k, unit noise on
  one-call only, no HFF.
* A DINOv2-S critic improved 103M High from 1.2223 to 1.1600 on H3
  and 0.4231 to 0.4047 on FLUX.2 vs matched continuation (0076–79).
  The larger 502M flow in 0083 wins on FLUX.2 at 0.3935 and 36.87 dB.
  Axis v1 1k, raw BF16, four calls, unit noise, no HFF.
* The phase penalty reduces periodic bias on 12 examples while preserving
  patch FID on Axis v1 1k in 0070/71. A 50-minute direct Ay WiT transfer
  without a source translator scores 2.4853 on H3 and 0.6266 on FLUX.2
  (0074/75, raw BF16 direct, no HFF). The two starting budgets differ.
* The small calibrated Low 0060 passes at 4.9363 patch FID on
  H3. A Medium pixel and edge teacher increases patch FID for
  both sources. FLUX.2 still clears 5 with a direct 8× output
  head at 3.9942, H3 misses at 8.3446. Raw BF16, Axis v1 1k,
  direct, no HFF.
* Backpropagating RGB supervision through the last of four flow
  calls improves High on both sources. Axis v1 1k, raw BF16, unit
  noise, no HFF, 0056 H3 1.2400 at 197.7 ms and 0057 FLUX.2 0.4378
  at 195.5 ms. Sampling variance falls sharply. Larger velocity-only
  models improve FLUX.2 and lose on H3 at this training clock.
* Both Low efforts reach patch FID below 5 with sub-ms graph latency on
  Axis v1 1k, direct BF16 and no HFF. H3 0050 gives 3.6361 at 0.930 ms.
  FLUX.2 0047 gives 1.9989 at 0.475 ms. The larger FLUX.2 preview 0051
  scores 1.3972 at 0.827 ms. Calibrated Ay initialization wins on both.
* VGG critics plus DINOv2 moment matching lower patch FID by 12% at
  equal time on both encoders. 0044/45 direct raw BF16 reach 1.9997 at
  6.86 ms and 0.5344 at 7.02 ms on Axis v1 1k, no HFF. Phase error
  also falls by 27% on the 12 fixed examples.
* At unit noise, no HFF, joint fixed RF training wins all four comparisons
  against tuning only the RGB readout. Medium raw BF16 0032/33 reach
  1.6741 at 34.14 ms and 0.6241 at 33.90 ms on Axis v1 1k. High
  improves PSNR but loses on patch FID against the pretrained readout.
* Direct raw BF16 0028/29 beat stock on patch FID and latency on
  Axis v1 1k. H3 2.4146 at 6.895 ms, FLUX.2 0.6499 at 7.116 ms.
  Shared shifts help the main score but increase repeating phase error.
  Both trail stock on whole-image FID. No HFF.
* The 502M FLUX.2 quality flow at unit noise leads the expanded set of
  52 reference measurements at 0.5120 patch FID, 668.5 ms.
  H3 remains at 1.5839. Full Axis, four corrected calls, EMA translator
  with Ay High, no HFF, seed 917.
* Short residual blocks reduce FLUX.2 Low to 4.1775 patch FID at
  0.808 ms on Axis v1 1k (0019, raw BF16 direct, no HFF). H3 0018 at
  0.872 ms misses with 10.0017. Try capacity at the native stride.
* VGG critics outperform pure continuation on both encoders. On full Axis
  v1 1k raw BF16 direct, no HFF, 0012 reaches 4.2461 at 4.45 ms and 0013
  reaches 1.2578 at 3.87 ms. Both trade away PSNR and whole-image FID.
* A single full-frame descriptor is important for FLUX.2 tone. On the
  4KLSDB tail, center-only pooling costs 7.68 dB for raw 0005, under
  0.01 dB for raw 0004, direct, no HFF. Keep shared context across tiles.
* Window 256 (0004 and 0005) leads both 20-minute trials, at 6.1885 / 1.8314
  patch FID on Axis v1 1k, raw BF16, direct, no HFF. Gram 2.4 hurts both
  convolutional controls. FLUX.2 Conv 192 clears Low at 2.97 ms.
* Full Axis v1 1k stock results agree with previous roundtrips. Separate measurements
  below use identical input codes within each family.
* Four corrected calls through Steppe → Ay High lead both reference surveys.
  H3 1.5839 and FLUX.2 0.5425 patch FID on Axis v1 1k, released weights,
  unit initial noise, no HFF.

## Round 0 · 2026-12-23

Eight RTX 5090s, 400 W limit, PyTorch 2.14.1+cu130, driver 595.91.07. Bootstrap and
the three verified AyVAE V1 bundles succeeded. Axis RGB SHA-256
`94ccf7f80e4378a952aea5f0560eb75e7b1d4bc7f4d0ab00ccf1519ab660413b`
for both native encoder inputs. Native BF16 FLUX.2 cache took 72.1 s and native
FP32 H3 took 273.2 s on one card each. A first optimized H3 encode check failed
at relative RMS 0.00205. On two training photos, disabling cuDNN TF32 brought
the single-frame batched 2D convolution within 0.00000311 of FP32 3D convolution
vs 0.00805 with TF32. Use unmodified native H3 on Axis and optimized FP32 on
training. No fast-path benchmark measurements were retained.

Full Axis v1 1k, raw released decoder weights, native means, BF16 with pinned
FP32 layers, direct, no HFF. Batch-one medians in ms.

| Decoder | Patch FID ↓ | FID ↓ | PSNR ↑ | ms ↓ |
|---|---:|---:|---:|---:|
| H3 shipped tiles, batched | 2.4689 | 4.3671 | 29.78 | 46.27 |
| H3 Ostris | 2.9257 | 2.8466 | 31.02 | 46.80 |
| FLUX.2 stock | 0.7140 | 0.7155 | 36.57 | 172.96 |

Ostris improves whole FID and PSNR but loses texture on this reconstruction
benchmark. Keep fidelity next to patch FID in the comparisons.

### Input and decoder checks

All 64 native training shards matched the audited input digests and counts.
The exact-hash and mirrored thumbnail screen retained 19,957 unique photos,
zero collisions, maximum similarity 0.96590 at the AR11 threshold 0.975.
The second, mixed pool checks both source and target at 0.95, with the
production 4KLSDB exclusions applied before sampling. Raw inputs and labels
remain separate from the benchmark cache.

The first smoke found two implementation bugs. A singleton spatial dimension
in a channels-last 1×1 kernel needed flattening before the byte-level fingerprint.
The FP32 pooled context needed casting back to BF16 at the projection outside
autocast. Corrected before any timed run. All eight 32-update smoke runs
passed the zero-rate fingerprint check, finite gradients, parameter update,
safetensors reload and eight-image decoder check. Peak allocation 3.0–4.2 GiB.

CPU geometry check with random FP32 weights at width 64, depth 2, 688 × 784
output, 192-pixel core. All six source and architecture combinations match
whole rendering within 1.79e−7 maximum per-channel error. The descriptor is
computed once, and each tile writes only the region inside its receptive-field
margin. The attention path aligns all origins to 64 px. This tests indexing
only. Retest trained BF16 models and memory at large resolution.

### Speed control and extra validation data

A [serial check](../../scripts/analysis/ar12_taiga/validate_tiles.py) on
4KLSDB 000_0000 with identical FP16-stored native means, released BF16 decoder,
direct and no HFF, two warmups and mean of five calls on GPU 1. This is a
scheduling diagnostic. Official medians below come from Axis.

| H3 decoder | Serial ms | Batched ms | Mean difference in RGB levels |
|---|---:|---:|---:|
| Stock | 304.24 | 43.77 | 0.250 |
| Ostris | 302.32 | 43.63 | 0.233 |
| Pruna | 508.40 | 228.82 | 0.086 |

The 25 tiles and native overlap formula are shared. BF16 reductions differ
with matrix shape. Report the faster batched path for each model.

[Context probe](../../scripts/analysis/ar12_taiga/probe_context.py) uses
indices 20,000–20,127 from the concatenated prefix, all outside the training
index. None are duplicates of the first 20,000. No thumbnail exceeded 0.95
against the Axis references. Both encoders used the same RGB input digest
`14a8ceda39150b83e284148a8b5629a939746168f4f0b3d9fb5d8c416492cc2d`.
Change the descriptor alone, leaving all local features and crop positions
fixed. Report PSNR, bias and MAE at the central 256² region.

### Baseline frontier

All 46 reference evaluations completed on 2026-12-23. The full
[inventory](references.md) maps names to sources, weights and sampler
settings. [Score archive](results.json) includes dominated alternatives,
subsequent trials, seed, renderer and workspace. Axis v1 1k, native clean
means, BF16 released weights or the named project checkpoint, no HFF.
Bias is the mean absolute image channel error in RGB levels. Texture is
the horizontal gradient RMS ratio. Median latency in ms. The two additional
stock rows anchor each curve.

| Reference | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Frontier |
|---|---:|---:|---:|---:|---:|---:|---|
| h3_kijai | 40.4760 | 27.173 | 25.12 | 1.57 | 0.457 | 2.032 | yes |
| h3_taeh3 | 14.8214 | 11.519 | 28.01 | 1.33 | 0.662 | 5.664 | yes |
| h3_ay_1step_low | 4.3885 | 5.910 | 29.26 | 0.34 | 0.829 | 34.792 | yes |
| h3_ay_1step_medium | 1.9711 | 3.335 | 29.97 | 0.23 | 0.908 | 41.515 | yes |
| h3_stock | 2.4689 | 4.367 | 29.78 | 0.74 | 0.983 | 46.272 |  |
| h3_ay_1step_high | 1.7142 | 3.228 | 29.93 | 0.22 | 0.938 | 117.040 | yes |
| h3_flux_1_small | 1.6854 | 3.119 | 30.26 | 0.62 | 0.960 | 165.328 | yes |
| h3_ay_base_high | 1.5839 | 3.099 | 29.95 | 0.21 | 0.939 | 218.696 | yes |

| Reference | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Frontier |
|---|---:|---:|---:|---:|---:|---:|---|
| flux_capacitor | 5.6680 | 1.083 | 36.78 | 0.33 | 0.873 | 5.715 | yes |
| flux_taef2 | 2.2518 | 3.621 | 32.87 | 0.70 | 1.013 | 7.337 | yes |
| flux_ay_20_medium | 2.0158 | 3.694 | 32.88 | 0.89 | 0.884 | 19.023 | yes |
| flux_ay_1step_medium | 0.7318 | 1.384 | 35.22 | 0.35 | 0.927 | 41.541 | yes |
| flux_small | 0.6804 | 0.782 | 36.53 | 0.39 | 0.998 | 120.238 | yes |
| flux_ay_1step_high | 0.5543 | 1.172 | 35.81 | 0.33 | 0.955 | 121.490 | yes |
| flux_stock | 0.7140 | 0.715 | 36.57 | 0.38 | 1.014 | 172.958 |  |
| flux_ay_base_high | 0.5425 | 1.125 | 35.84 | 0.32 | 0.956 | 218.778 | yes |

The four-call Steppe → Ay High route leads both families on quality.
H3 → FLUX.2 Small at 30 calls scores 1.6007 at 1695 ms. Direct Pruna
reaches 1.9988. The fastest paths under 5 are H3 → Ay Low and TAEF2.
Low one-step parameter cost, global tone recovery and texture matching
are separate challenges. FLUX.2 ColorFix at 37.86 dB scores 2.124 patch
FID, and Mamad8's H3 at 31.98 dB reaches 16.54. PSNR alone would select
very different decoders here.

The first viewer worked from disk but Live Server inserted a reload script
inside the SVG string, showing part of the code as text. The template now
has one explicit closing body and no raw SVG closure. Verified direct file
and VS Code Live Server, desktop and phone widths, all 46 rows, CSV and
filters. The generator checks this property on every update.

## Round 1 · Whole-image descriptor

Started at 14:10 UTC. Run 0000 is the H3 baseline and 0001 the corresponding
FLUX.2 baseline. Each gets 1,200 seconds on one GPU, plus warmup and evaluation.
Compare 0002–3 stronger Gram, 0004–5 window attention with comparable parameter
counts and 0006–7 progressive preview. Keep both source and target clean.

16 RGB crops at 256² per update with full 1024² posterior means. Origins
aligned to 16 pixels, or 64 for the window model. Whole-image context
is an average of learned nonlinear stride-16 features. A two-layer MLP
maps this to one gain and offset per channel at stride 8. The local stage
upsamples through 2× pixel shuffles. L1 on signed RGB plus 0.25 ×
(VGG LPIPS + 0.6 × normalized Gram at the first three levels), with
Gram 2.4 in 0002–3. AdamW, β = (0.9, 0.99), decay 0.01, clip at 1.
Warm up over 400 updates to 3e−4, hold to halfway and decay linearly
to 1%. Sample raw weights first. Preserve half-time and EMA states.

Axis v1 1k, native means, raw end weights, direct BF16, no HFF.
Texture is gradient RMS relative to the target. Compare with the stock and
translator anchors in Round 0. Each trial started independently.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0000](runs/run_0000.py) | h3 | – | Conv 192 | 6.6655 | 6.986 | 29.06 | 0.52 | 0.698 | 3.192 | 22,232 |
| [0001](runs/run_0001.py) | flux | – | Conv 192 | 2.2737 | 4.100 | 32.46 | 0.67 | 0.835 | 2.973 | 22,344 |
| [0002](runs/run_0002.py) | h3 | 0000 | Conv 192 · Gram 2.4 | 9.2753 | 9.170 | 27.91 | 0.62 | 0.744 | 3.185 | 22,520 |
| [0003](runs/run_0003.py) | flux | 0001 | Conv 192 · Gram 2.4 | 3.0634 | 5.706 | 31.25 | 0.78 | 0.849 | 2.963 | 22,728 |
| [0004](runs/run_0004.py) | h3 | 0000 | Window 256 | 6.1885 | 6.476 | 29.20 | 0.49 | 0.703 | 4.435 | 20,760 |
| [0005](runs/run_0005.py) | flux | 0001 | Window 256 | 1.8314 | 2.850 | 33.26 | 0.54 | 0.846 | 3.853 | 21,088 |
| [0006](runs/run_0006.py) | h3 | 0000 | Preview 128 | 12.7443 | 11.126 | 27.54 | 0.59 | 0.633 | 0.656 | 26,528 |
| [0007](runs/run_0007.py) | flux | 0001 | Preview 128 | 7.3753 | 9.242 | 29.93 | 0.70 | 0.757 | 0.650 | 26,048 |

Window attention improves patch FID, PSNR and mean channel bias on both
encoders even with fewer updates. This compares specified architectures,
including width and crop alignment, and does not isolate attention itself.
The Gram increase brings slightly more gradient energy but costs 2.61
and 0.79 patch FID. The direct previews fall well outside the target
despite reaching 0.65 ms. Conv at 2.97 ms clears Low on FLUX.2. H3 needs
lower patch FID at every size. At 0.70 and 0.85 of target edge energy the
window models give a concrete texture hypothesis for the next round.

### Weight averaging

Full Axis v1 1k, BF16 direct, no HFF, same decoder and sampling. EMA decay
0.98 updated every 8 optimizer steps with 12 warmup updates. Δ is EMA minus raw.

| Run | Raw patch FID | ema patch FID | Δ | Raw dB | ema dB | ema ms |
|---|---:|---:|---:|---:|---:|---:|
| 0000 | 6.6655 | 6.6896 | +0.0241 | 29.06 | 29.06 | 3.184 |
| 0001 | 2.2737 | 2.2722 | -0.0015 | 32.46 | 32.45 | 2.960 |
| 0002 | 9.2753 | 9.3171 | +0.0418 | 27.91 | 27.91 | 3.186 |
| 0003 | 3.0634 | 3.0542 | -0.0092 | 31.25 | 31.27 | 2.955 |
| 0004 | 6.1885 | 6.1610 | -0.0276 | 29.20 | 29.20 | 4.422 |
| 0005 | 1.8314 | 1.8461 | +0.0148 | 33.26 | 33.27 | 3.836 |
| 0006 | 12.7443 | 12.7282 | -0.0161 | 27.54 | 27.54 | 0.657 |
| 0007 | 7.3753 | 7.3943 | +0.0190 | 29.93 | 29.94 | 0.663 |

Changes are small, with no consistent sign. Use the raw final checkpoint
on both for controlled continuation. No seed comparison yet.

### Does the descriptor carry global information?

On 128 additional 4KLSDB photos, raw weights, direct BF16, no HFF, measure
the same central 256² region. Analyze the full frozen native means using
the correct descriptor, a descriptor computed only from the center, or
one from the next photo, with identical main decoder inputs in all cases.
Bias is mean absolute channel error over this region, in byte levels.

| Model | Full dB | Tile dB | Other dB | Full bias | Tile bias | Other bias |
|---|---:|---:|---:|---:|---:|---:|
| 0000 | 28.406 | 28.411 | 28.376 | 0.649 | 0.673 | 0.702 |
| 0001 | 32.119 | 24.852 | 25.732 | 0.749 | 10.854 | 9.701 |
| 0002 | 27.411 | 27.404 | 27.377 | 0.735 | 0.763 | 0.824 |
| 0003 | 30.920 | 24.540 | 25.381 | 0.781 | 10.708 | 9.540 |
| 0004 | 28.554 | 28.551 | 28.526 | 0.607 | 0.633 | 0.660 |
| 0005 | 32.617 | 24.940 | 25.951 | 0.579 | 10.924 | 9.686 |
| 0006 | 26.992 | 26.989 | 26.925 | 0.746 | 0.811 | 0.967 |
| 0007 | 29.282 | 23.907 | 24.388 | 0.858 | 11.147 | 10.193 |

The FLUX.2 window decoder loses 7.68 dB with the central descriptor and
its bias rises from 0.58 to 10.92. The H3 counterpart loses only 0.003 dB.
All four paired architectures agree in direction. This measures a change
to a trained model's inference context. It does not estimate the optimum
of a separately trained local decoder. Compute the descriptor once and
reuse it across tiles. Explore a spatial version after the loss study.

### Transfer and tiling preflight

[CPU transfer check](../../scripts/analysis/ar12_taiga/check_transfer.py).
The new [conditioned readout](conditioned_v1.py) takes the native 3 × 3
ridge from the released Steppe translator, absorbs the center and scale,
and folds a constant opaque interior code into the two input biases of
AyVAE Medium. It keeps the RGB subpixel channels. The resulting native
projection can be trained without retaining the 32-channel bottleneck or
running the translator. On random non-square inputs the maximum absolute
error between the converted FP32 model and the explicit computation
using that same opacity was 0.0000051 on H3 and 0.0000011 on FLUX.2,
signed RGB. No claim of exact equivalence at actual alpha-image edges.
The global affine starts at identity. It can change both the coarsest
features and the direct modulation of the two finer scales.

Initial [Lite](lite_v1.py) checks on random 736 × 832 output with the
trained 0006/7 preview weights, FP32, direct, no HFF. Two added residual
blocks at stride 8 and one at stride 4 leave outputs exactly unchanged
when their final convolutions are zero. Across all 12 combinations of
two encoders, three block types and 2× or 4× final shuffle, maximum
tiled vs full absolute error was 0.00000051. These checks establish
initialization and tile geometry. Training is still needed.

The [4K probe](../../scripts/analysis/ar12_taiga/large_frames.py) retained
16 photos from a separate 4KLSDB shard, half in each orientation. The
maximum central square thumbnail match against the primary photos and
Axis was 0.824 at the exclusion threshold of 0.95.

### Four-photo 4K checks with the first trained window models

[Measurement](../../scripts/analysis/ar12_taiga/check_uhd.py) on the first two
photos per orientation in the separate 4K pool. Native clean means, raw
Window 256, BF16, direct, no HFF, CUDA RGB destination. The core size
excludes the 320-pixel input margin on each side. Report the maximum
allocated workspace above weights and codes in MiB. Last columns compare
with full decoding in RGB levels. The seam column is the mean absolute
change in the gradient across internal boundaries. A small difference
relative to the all-pixel gradient is consistent with rounding.

| Run | Core px | ms | MiB | dB | Bias | MAE | Gradient | Seam |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| H3 0004 | Full | 40.40 | 1228 | 30.572 | 0.625 | 0 | 0 | – |
| H3 0004 | 1024 | 75.06 | 460 | 30.572 | 0.625 | 0.068 | 0.101 | 0.105 |
| H3 0004 | 512 | 150.60 | 297 | 30.572 | 0.625 | 0.068 | 0.101 | 0.103 |
| FLUX.2 0005 | Full | 34.55 | 1234 | 34.980 | 0.402 | 0 | 0 | – |
| FLUX.2 0005 | 1024 | 63.62 | 469 | 34.980 | 0.403 | 0.064 | 0.103 | 0.105 |
| FLUX.2 0005 | 512 | 127.18 | 305 | 34.980 | 0.403 | 0.064 | 0.103 | 0.105 |

The 512-pixel cores cut temporary allocation by about 75% and increase
time by 3.7×. Numerical differences are measurable in BF16. The largest
absolute errors are 2.74 levels on H3 and 1.87 levels on FLUX.2. No
corresponding concentration at boundaries appears at this precision.

### Mixed cache

Hash verification completed at 14:42 UTC. 5,995 additional 4KLSDB crops,
17,989 ReLAION, 12,000 general-rated Danbooru images and 8,963 Prism
composites. 44,947 distinct payloads in this pool. Both encoders have
the same input digest and row layout for each shard. Some of the extra
4KLSDB crops come from a shard also used for primary training, so the
combined count includes multiple crops of some originals.

Six 48-step mixed training checks passed with all nine complete frame
shapes plus the original photo crops. Each saw the same 224 samples
from five input groups. Zero-LR capture and forward and reverse replay
matched the warmup metrics. Peak allocation 6.05 to 7.43 GiB. Additional
single-size checks for the two pretrained stems, frozen decoder teachers,
and a DINOv2-S auxiliary loss all gave finite parameter updates. A
scratch wrapper filename initially matched its command. Stopped its
subprocesses by exact PID, changed the wrapper name and added a collision
check. The affected smoke checks succeeded on retry.

For the optional semantic term, compare unit patch token directions
at blocks 3, 6, 9 and 12 on 256² training regions resized to 224².
A general precedent is [DINO Perceptual Loss](https://na-vae.github.io/dino_perceptual/).
The four-layer implementation and weighting are specific to this phase.

## Round 2 · Texture losses

All eight smoke checks passed. Continue the raw Window 256 weights from
0004 and 0005 on the original 4KLSDB sampler, 1,200 seconds per trial,
256² × 16, AdamW peak 1e−4, warmup 160, paired seed 23191. Reset optimizer
and EMA. Each comparison includes an identically initialized continuation.
The two critic variants use hinge loss with AdamW peak 2.5e−5 and a
generator weight of 0.01 phased in between 5 and 15% elapsed. One sees
RGB, the other normalized VGG levels 2, 3 and 4. The fixed loss variant
adds log Haar-energy L1 at 0.015 and projected VGG quantile L1 at 0.15.

#### Reference control 47

OpenMOSS SFT and BFL Small have the same learned decoder parameters.
On Axis v1 1k, frozen native FLUX.2 means, released BF16 direct, no HFF,
the SFT normalization gives 0.68078 patch FID, 0.78201 FID, 36.534 dB
and 119.48 ms vs Small 0.68036, 0.78223, 36.534 and 120.24 ms. Treat
these as the same option for practical purposes.

### Pretrained decoder study design

[One-call decoder](../../src/stdev/pipelines/taiga/bridge.py) initialized
by [fixed-condition transfer](bridge_v1.py). Fold the released Steppe
time-one, null-HFF affine terms into the layer norms and the residual
gates into output projections. Preserve the stride-16 group statistics
on the whole image. Use the same field of independent noise throughout
a reconstruction and render blocks in consecutive groups with exact
receptive-field halos. The raw code passes to the local RGB decoder.
Native encoder outputs remain clean and frozen.

[CPU check](../../scripts/analysis/ar12_taiga/check_bridge.py) with
the released H3 and FLUX.2 one-call weights and the same draw, FP32.
Maximum error versus explicit translation was 0.0000051 on the raw
code, and 0.000011 on unclipped unit RGB across the four combinations
of source and readout. The Medium control uses constant opaque alpha.
Non-square 688 × 784 tile check with width 64 and six transformer
blocks, 2, 4 or 6 at a time. Maximum projected code error 0.00000096,
unit RGB error 0.00000057 with the medium readout. This establishes
the conversion arithmetic and indices. BF16 and large frames require
separate verification.

### Additional validation split

At 14:57 UTC on 2026-12-23, before tuning the second-generation
architectures, froze [1,000 additional 4KLSDB images](../../scripts/analysis/ar12_taiga/holdout.py)
for a check after selection. Screened against 66,075 references covering
both AR12 training pools, the original diagnostic tail and Axis. Maximum
similarity among accepted examples was 0.9142. Training history of
third-party weights cannot be verified. The primary evaluation stays
Axis v1 1k.

### Round 2 results

Axis v1 1k, native clean means, direct BF16 raw weights, no HFF, 20 minutes
of continued training. The parent column refers to the matched comparison.
All H3 trials load 0004. All FLUX.2 trials load 0005.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0008](runs/run_0008.py) | h3 | 0004 | Continue | 5.0059 | 5.638 | 29.58 | 0.43 | 0.730 | 4.468 | 20,456 |
| [0009](runs/run_0009.py) | flux | 0005 | Continue | 1.4533 | 2.115 | 34.04 | 0.41 | 0.872 | 3.902 | 20,760 |
| [0010](runs/run_0010.py) | h3 | 0008 | Patch critic | 5.4439 | 6.003 | 29.33 | 0.45 | 0.746 | 4.443 | 19,376 |
| [0011](runs/run_0011.py) | flux | 0009 | Patch critic | 1.4423 | 2.359 | 33.68 | 0.46 | 0.860 | 3.846 | 19,760 |
| [0012](runs/run_0012.py) | h3 | 0008 | VGG critics | 4.2461 | 5.989 | 29.30 | 0.45 | 0.757 | 4.453 | 18,624 |
| [0013](runs/run_0013.py) | flux | 0009 | VGG critics | 1.2578 | 2.343 | 33.69 | 0.44 | 0.872 | 3.873 | 18,888 |
| [0014](runs/run_0014.py) | h3 | 0008 | Wavelet + quantile | 5.1703 | 5.807 | 29.39 | 0.39 | 0.755 | 4.454 | 19,888 |
| [0015](runs/run_0015.py) | flux | 0009 | Wavelet + quantile | 1.5018 | 2.285 | 33.78 | 0.45 | 0.876 | 3.927 | 19,824 |

The VGG feature critics improve patch FID by 15.2% and 13.5% over the
respective continuation controls despite 9% fewer updates. They cost
0.28 dB and 0.35 dB respectively. Whole FID rises by 0.35 and 0.23.
The plain RGB discriminator harms H3 and is close on FLUX.2 patch FID
with worse PSNR and FID. The fixed combination of log Haar energy and
quantile losses loses on both. The two parts were not tested separately.
H3 now clears Low at 4.45 ms, a 7.8× speedup over the previous fastest
qualifying Steppe → Ay Low reference. Neither direct model yet beats stock
on quality. Take the feature critic into the preview ablation.

[Fixed 12-image diagnostic](../../scripts/analysis/ar12_taiga/diagnose.py),
same weights and inputs. RMS of the mean luminance error by 16 × 16
subpixel position, after removing the DC term, in RGB levels.

| H3 / FLUX.2 methods | H3 | FLUX.2 |
|---|---:|---:|
| Native stock | 0.411 | 0.167 |
| Steppe → Ay High, four calls, unit noise | 0.090 | 0.050 |
| 0004 / 0005 first window | 1.729 | 1.291 |
| 0008 / 0009 continuation | 1.692 | 1.226 |
| 0010 / 0011 RGB discriminator | 0.313 | 0.130 |
| 0012 / 0013 VGG critics | 0.956 | 0.650 |
| 0014 / 0015 fixed texture | 1.664 | 1.198 |

The strongest suppression of this aligned error does not select the
best patch FID. Test a training-only affine correction and shifting the
feature grids relative to the output phases in a later comparison.

## Round 3 · Low-effort capacity

All six smoke checks passed. Start from the raw 0006 and 0007 previews,
train for 900 s on the initial 4KLSDB pairs, batch 16 at crop size 256²,
matched seed 12119, peak LR 1.5e−4, warmup 200. Same VGG and Gram 0.6.
Matched settings for H3 `{'alignment': 64, 'critic': 'features', 'adversarial': 0.01, 'critic_rate': 2.5e-05}`, FLUX.2 `{'alignment': 64, 'critic': 'features', 'adversarial': 0.01, 'critic_rate': 2.5e-05}`.
The unchanged previews are the continuation controls. Add two short
residual blocks with zero-initialized outputs, or two standard window
blocks, before the existing local path. Use six devices. The remaining
two measure the additional Steppe controls in the reference inventory.

### Calibration diagnostics after round 2

Two hypotheses for the texture deficit. Match horizontal gradient energy
by a scalar gain on a 3×3 high-pass luminance residual, or remove a
zero-DC RGB error pattern at the native stride. Both used the same first
128 **training** pairs to fit parameters, held fixed across all Axis
images. [Deployment tests](../../scripts/analysis/ar12_taiga/runtime.py)
use raw BF16 direct reconstructions of Axis v1 1k, no HFF. Gradient RMS
ratios measured on Axis after rounding. Last column in each group is the
resulting patch FID.

| Run | Source | Raw patch FID | Gradient RMS | Gain | Corrected RMS | Gain FID | Pattern RMS in levels | Offset FID |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0004 | h3 | 6.1885 | 0.703 | 0.781 | 0.981 | 8.2970 | 2.268 | 13.2088 |
| 0005 | flux | 1.8314 | 0.846 | 0.291 | 0.980 | 2.3365 | 1.510 | 4.2278 |
| 0006 | h3 | 12.7443 | 0.633 | 1.002 | 0.962 | 16.4130 | 2.622 | 23.9751 |
| 0007 | flux | 7.3753 | 0.757 | 0.556 | 0.975 | 9.3869 | 2.151 | 14.2561 |
| 0008 | h3 | 5.0059 | 0.730 | 0.677 | 0.984 | 6.5136 | 2.185 | 11.7907 |
| 0009 | flux | 1.4533 | 0.872 | 0.227 | 0.983 | 1.7858 | 1.382 | 3.2585 |

All twelve changes hurt patch FID. Reject both post-filters. A
[diagnostic](../../scripts/analysis/ar12_taiga/diagnose.py) on the 12 fixed
Axis samples explains a risk. The H3 0008 phase offset drops measured
periodic luma error from 1.69 to 0.83 levels but raises flat-region
high-pass RMS from 0.84 to 1.74. FLUX.2 0009 changes from 1.23 to 0.36
and 0.85 to 1.32, respectively. Original flat-region RMS is 0.83.
Straight subtraction can transfer a texture-dependent error into flat areas.
The 0012 and 0013 VGG critic runs lower the periodic error to 0.96 and 0.65
with flat-region RMS 0.86 and 0.88. Test shifting the origin of both
feature losses together as a training intervention.

Separate [CUDA graph check](../../scripts/analysis/ar12_taiga/check_replay.py)
passed for 0004–0007 in BF16 and FP16 on eight inputs across three streams.
The private memory pools are roughly 204 / 184 MiB for the H3 / FLUX.2
windows and 64 MiB for either preview. Report retained memory alongside
incremental peak when using a graph.

### Round 3 results

Full Axis v1 1k, direct raw BF16, no HFF, 15 min continued training
after 20 min on the preview. The matched pair for each comparison
starts from identical weights of the unchanged layers.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0016](runs/run_0016.py) | h3 | 0006 | Preview control | 11.5350 | 10.221 | 27.66 | 0.62 | 0.658 | 0.668 | 17,312 |
| [0017](runs/run_0017.py) | flux | 0007 | Preview control | 6.4912 | 8.901 | 30.28 | 0.66 | 0.785 | 0.683 | 17,256 |
| [0018](runs/run_0018.py) | h3 | 0016 | Preview + residual | 10.0017 | 9.320 | 27.85 | 0.59 | 0.675 | 0.872 | 17,280 |
| [0019](runs/run_0019.py) | flux | 0017 | Preview + residual | 4.1775 | 5.606 | 30.78 | 0.59 | 0.796 | 0.808 | 17,344 |
| [0020](runs/run_0020.py) | h3 | 0016 | Preview + windows | 10.9341 | 9.931 | 27.71 | 0.60 | 0.661 | 1.467 | 16,792 |
| [0021](runs/run_0021.py) | flux | 0017 | Preview + windows | 4.2985 | 5.802 | 30.68 | 0.60 | 0.791 | 1.422 | 16,816 |

Two additional residual blocks win on both quality and speed compared
with two attention blocks, and improve over continuing the smaller head.
The comparison includes the initialization choice. The residual branch
starts at zero and the attention branch uses the standard window
initialization. The FLUX residual model passes Low in 0.808 ms,
9.1× faster than TAEF2. The best H3 preview is still 10.0017.
On that more compressed source, try moving more computation to stride
16 and retaining the nonlinear processing at strides 4 and 2. The
difference between 0019 and 0021 is small enough to revisit with a
second seed. The cost difference is larger.

### Fixed-shape graph measurements and new-space calibration

Full Axis v1 1k, raw BF16 direct, no HFF. Graph replay on 1024² batch
one includes copying the normalized code to a static buffer and cloning
the result. Capture cost excluded from hot latency. The quality measure
also uses batch one here, compared with four per sub-batch above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0016](runs/run_0016.py) | h3 | 0006 | Preview control | 11.5345 | 10.220 | 27.66 | 0.62 | 0.658 | 0.473 | 17,312 |
| [0017](runs/run_0017.py) | flux | 0007 | Preview control | 6.4914 | 8.901 | 30.28 | 0.66 | 0.785 | 0.449 | 17,256 |
| [0018](runs/run_0018.py) | h3 | 0016 | Preview + residual | 10.0029 | 9.320 | 27.85 | 0.59 | 0.675 | 0.686 | 17,280 |
| [0019](runs/run_0019.py) | flux | 0017 | Preview + residual | 4.1773 | 5.607 | 30.78 | 0.59 | 0.796 | 0.594 | 17,344 |
| [0020](runs/run_0020.py) | h3 | 0016 | Preview + windows | 10.9346 | 9.931 | 27.71 | 0.60 | 0.661 | 1.044 | 16,792 |
| [0021](runs/run_0021.py) | flux | 0017 | Preview + windows | 4.2984 | 5.802 | 30.68 | 0.60 | 0.791 | 0.868 | 16,816 |

0019 reaches 0.594 ms median and 0.604 ms p95. Private pool sizes 84 MiB
for the first four and 104 MiB for the attention variants, plus 12 MiB
incremental workspace. All absolute patch FID differences vs eager are
below 0.002. Keep both options in speed comparisons.

A separate training-only linear calibration on 512 4KLSDB photos,
evaluated on the next 64, maps native means to raw Ay posterior means with
one 3×3 convolution, plus 2× pixel shuffle on H3. RMS error falls from
0.6364 using the released translator's affine to 0.6097 on H3 and from
0.4155 to 0.3983 on FLUX.2. This is a component test in raw code units.
It establishes a way to initialize a source without a previous translator.
Training the existing flow requires its own original alignment.

The [shared-context flow check](../../scripts/analysis/ar12_taiga/check_transport.py)
in CPU FP32 agrees with the explicit four-step computation to at most
4.30e−6 absolute raw code error across both released bases and the larger
FLUX.2 quality checkpoint. The small non-square geometry test differs by
at most 5.67e−7 unit RGB after stitching. The area-limited sampler passed
all ten geometries at four update budgets. Test memory on actual GPUs.

### Additional translator controls 48–52

Full Axis v1 1k native means, no HFF, BF16, seed 917. Keep the original
control weights, timesteps and noise scale beside the new controls.
The two 103M RF rows with the earlier initialization have different
weights from the released one-call model.

| Key | Weights | Sampler | Noise | Patch FID ↓ | FID ↓ | PSNR dB ↑ | ms ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| h3_stock | h3_vae | 256px tiled | – | 2.4689 | 4.367 | 29.78 | 46.272 |
| h3_ay_base_high | steppe_h3_to_ay_base + Ay high | 4 calls, shift 1.25, correction 0.55 | 1 | 1.5839 | 3.099 | 29.95 | 218.696 |
| flux_stock | flux2_vae | direct | – | 0.7140 | 0.715 | 36.57 | 172.958 |
| flux_ay_base_high | steppe_flux_to_ay_base + Ay high | 4 calls, shift 1.25, correction 0.55 | 1 | 0.5425 | 1.125 | 35.84 | 218.778 |
| flux_ay_quality_high | ayvae_flux_v1_quality + Ay high | 4 calls, shift 1.25, correction 0.55 | 0 | 0.5886 | 0.771 | 36.82 | 670.001 |
| flux_ay_quality1_high | ayvae_flux_v1_quality + Ay high | 4 calls, shift 1.25, correction 0.55 | 1 | 0.5120 | 0.971 | 36.09 | 668.468 |
| flux_ay_flow_high | ayvae_flux_v1_flow + Ay high | 4 calls, shift 1.25, correction 0.55 | 1 | 0.5402 | 1.084 | 35.94 | 702.753 |
| h3_ay_zero_high | steppe_h3_to_ay_base + Ay high | 4 calls, shift 1.25, correction 0.55 | 0 | 9.4705 | 3.401 | 31.46 | 221.358 |
| flux_ay_100_medium | ayvae_flux_v1_100 + Ay medium | RF 1 | 1 | 1.3346 | 2.706 | 33.81 | 43.944 |
| flux_ay_100_high | ayvae_flux_v1_100 + Ay high | RF 1 | 1 | 1.0821 | 2.478 | 34.15 | 125.380 |

The best reference patch FIDs are now 1.5839 in 218.70 ms on H3 and
0.5120 in 668.47 ms on FLUX.2. Using unit
initial noise lowers patch FID for both high-effort controls vs zero. Compare
whole-image FID and PSNR before trading away fidelity.

## Round 4 · Conditional upsampling and transfer

Smoke passed on all devices. Eight 1,800 s trials from the same sequence
of 4KLSDB training crops. Batch 16 × 256² at 64 px alignment with full
frame descriptor. Matched seed 12931, LR 2e−4, warmup 400 steps, VGG
0.25 with Gram 0.6 and three VGG critics as in 0012/13.

1. 0022/23 train a 384-wide four-block window baseline, upsampling via
   widths 192 and 96. The prior 256-wide 0012/13 serve as context only,
   since the 384 baseline trains from scratch on a different schedule.
2. 0024/25 add direct spatial code modulation in both upsampling stages.
3. 0026/27 import the Steppe AyVAE WiT Medium trunk and RGB readout.
   Compose the in-house 3×3 ridge mapping, affine denormalization and
   interior opaque alpha constant with the two readout input projections.
   All parameters train. There is no translator in the resulting model.
4. 0028/29 use identical initial weights and add a uniform integer shift
   per image in [−8,7] on both axes for VGG and critic losses. Reflect
   the boundaries, keep pixel loss on the original outputs.

### Compact initialization and loss checks

CPU FP32 on 720 × 896 synthetic geometry, raw 0018/0019 weights,
with extra stride-16, stride-8, stride-4 and stride-2 blocks. Growing
the networks at zero residual output changed neither result. With
nonzero residuals, 256-pixel cores matched whole rendering within
5.97e−7 absolute unit RGB. The direct 4× head agreed within 5.97e−8.
Separate test of the 512-photo ridge and opaque Ay preview projection
fold, FP32. The maximum discrepancy at the *first preactivation* is
1.44e−5 in the interior but up to 2.46 at the outermost cell from
the different padding. A 24-pixel final crop was insufficient. After
covering the 30-pixel output dependency with a 32-pixel crop, the
RGB comparison passed for both. Use this only for initialization.

The grouped feature objective's analytic gradient on synthetic terms
matched the spectral reference to at most 6.65e−18 in FP64, including
a rank-deficient case with a common ridge. Differentiating through the
eigenvectors of the singular sample covariance had produced NaNs in the
first reference. Rewrote the symmetric formula to use the fixed target
root. FP32 covariance transport residuals were below 8.87e−6 relative.
On 128² synthetic images the added VGG objective preserved the original
losses, produced finite gradients before and after running updates, and
distinguished matched from perturbed input. These are implementation
checks only.

Trial self-contained BF16 packages of 0012/13 and 0018/19 reproduce the
original rounded network exactly in CPU FP32 on 160 × 224 regions of the
4KLSDB tail. This exercise checks re-keying, metadata, singleton time,
and round-trip conversion between normalized and raw native codes.

### Training-only diagnostic for one-step compression

Greedy removal of adjacent blocks on 16 separate 192² training regions,
16 additional regions for the table, seed 25071. The full 1024² native
code provides the shared statistics. One call, released Steppe weights
with folded conditioning and Ay Medium, no HFF, guidance one, unit
internal noise, CPU BF16. RMS measures the deviation from the 16-block
velocity in normalized units. PSNR compares each unrounded clamped
reconstruction to 4KLSDB RGB. These are small training diagnostics.
They are excluded from the Axis plots.

| Layers | H3 RMS | H3 dB | FLUX.2 RMS | FLUX.2 dB |
|---:|---:|---:|---:|---:|
| 16 | 0 | 30.577 | 0 | 32.403 |
| 14 | 0.421 | 30.921 | 0.412 | 32.218 |
| 12 | 0.643 | 29.767 | 0.644 | 31.202 |
| 10 | 0.847 | 28.894 | 0.876 | 30.974 |
| 8 | 0.969 | 27.040 | 1.022 | 30.914 |
| 6 | 1.058 | 26.523 | 1.125 | 29.823 |
| 4 | 1.140 | 25.820 | 1.196 | 29.157 |

Both 6-block selections keep 0, 1, 4, 7, 14 and 15. Simply dropping
the other blocks loses 4.05 and 2.58 dB. Compare paired latent training
and tuning with supervision from RGB. A CPU check gives zero paired
error at identity, nonzero finite gradients for the reduced student
and exact agreement between the 2-call transport teacher and its
whole-frame reference at equal shape.

Export checks for 0012/13 and 0018/19 passed, with zero RGB difference
on a 160×224 input after BF16 rounding of both implementations.
The common image VAE interface also passed with the two frozen native
encoders and the 0012/13 readouts on CPU at 160×224 and 336×272.

### Round 4 results

Axis v1 1k, direct BF16, raw weights, no HFF. Native posterior means,
1,000 × 1024², 30 minutes per trial.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0022](runs/run_0022.py) | h3 | 0012 | Window 384 | 3.9770 | 5.829 | 29.33 | 0.43 | 0.771 | 7.172 | 23,584 |
| [0023](runs/run_0023.py) | flux | 0013 | Window 384 | 1.0998 | 2.540 | 33.87 | 0.52 | 0.891 | 7.178 | 23,632 |
| [0024](runs/run_0024.py) | h3 | 0022 | Code modulation | 3.8716 | 5.820 | 29.28 | 0.45 | 0.779 | 6.808 | 23,760 |
| [0025](runs/run_0025.py) | flux | 0023 | Code modulation | 1.0985 | 2.270 | 33.92 | 0.51 | 0.896 | 6.817 | 23,912 |
| [0026](runs/run_0026.py) | h3 | 0024 | Ay transfer | 2.6189 | 4.554 | 29.86 | 0.37 | 0.819 | 6.821 | 23,656 |
| [0027](runs/run_0027.py) | flux | 0025 | Ay transfer | 0.6887 | 1.426 | 35.51 | 0.37 | 0.924 | 6.878 | 23,624 |
| [0028](runs/run_0028.py) | h3 | 0026 | Ay + shared shifts | 2.4146 | 4.429 | 29.92 | 0.36 | 0.828 | 6.895 | 23,808 |
| [0029](runs/run_0029.py) | flux | 0027 | Ay + shared shifts | 0.6499 | 1.416 | 35.56 | 0.37 | 0.930 | 7.116 | 23,256 |

At equal clocks the larger model from scratch gains little from
code modulation, particularly on FLUX.2. Transferring AyVAE Medium
weights to the same modulated model cuts patch FID by 32.4% and
37.3%, with +0.58 and +1.59 dB. Shared integer shifts gain another
7.8% and 5.6% and about 0.05 dB. Both 0028/29 clear Medium on the
main axes, at 6.71× and 24.31× stock speed. FLUX.2 also beats BFL
Small (0.6804, 120.24 ms). The H3 improvement over stock is small.
Recheck sensitivity, speed and generalization before making claims
about final models.

| Source | Decoder | Patch FID | FID | PSNR dB | Gradient ratio | ms |
|---|---|---:|---:|---:|---:|---:|
| H3 | Native | 2.4689 | 4.367 | 29.78 | 0.983 | 46.27 |
| H3 | 0028 | 2.4146 | 4.429 | 29.92 | 0.828 | 6.89 |
| FLUX.2 | Native | 0.7140 | 0.715 | 36.57 | 1.014 | 172.96 |
| FLUX.2 | 0029 | 0.6499 | 1.416 | 35.56 | 0.930 | 7.12 |

Stock wins on full-image FID for both encoders and preserves
more 1-pixel gradients. The shift raises the phase error on
both sources. See the same fixed 12 images as Round 2, RMS of
phase-locked mean luma error in byte levels below.

| Source | Scratch | Modulation | Ay transfer | Ay + shift |
|---|---:|---:|---:|---:|
| H3 | 0.969 | 0.909 | 0.652 | 1.176 |
| FLUX.2 | 0.648 | 0.639 | 0.580 | 0.958 |

For 0028 and 0029, gradients on the 16-pixel boundaries average
3.9% and 2.4% above their expected share. This weighs against the
hypothesis that the shift alone suppresses grid artifacts. Test
phase penalties and separate origins for perceptual and critic losses.
Use 0028/29 for the next direct-model trials because they have the
best patch FID and PSNR at this size.

## Round 5 · Combined decoder and readout-only comparisons

All smoke checks passed. Use a fixed one-step RF time, unit internal
noise, guidance 1 and null HFF. Fold the condition into the normalization
and projection weights, including the residual gates. The 16 blocks have
width 576. The native means and the coarse global context remain clean.
The Medium readout uses Ay WiT with interior opaque alpha folded into
the input projection. The High readout uses the local RGB teacher.

[Before training](../../scripts/analysis/ar12_taiga/initialization.py),
evaluate exactly the newly composed models on Axis v1 1k in BF16, seed
917, batch split 2, unit noise, no HFF. 0030/32 and 0031/33 have the
same starting weights per source, as do 0034/36 and 0035/37.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0030](runs/run_0030.py) | h3 | – | Folded medium · readout before training | 1.9786 | 3.425 | 29.89 | 0.37 | 0.912 | 35.450 | 0 |
| [0031](runs/run_0031.py) | flux | – | Folded medium · readout before training | 0.7439 | 1.471 | 35.04 | 0.41 | 0.931 | 35.184 | 0 |

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0034](runs/run_0034.py) | h3 | – | Folded high · readout before training | 1.7185 | 3.257 | 29.90 | 0.28 | 0.940 | 109.762 | 0 |
| [0035](runs/run_0035.py) | flux | – | Folded high · readout before training | 0.5491 | 1.166 | 35.77 | 0.35 | 0.957 | 110.053 | 0 |

Compare training the readout alone with tuning the full decoder.
The readout-only trials are matched against those initial states.
Eight 1,500 s trials on 4KLSDB. Batch 8 × 256² on aligned crops
with the full image for stride-16 group statistics. Seed 12773,
AdamW 2e−5 peak rate, warmup 160, 0.25 VGG with Gram 0.6,
three feature critics at 2.5e−5 and weight 0.01.

### Independent checks after Round 4

The raw models with fixed-size CUDA graphs and fresh output tensors
retain both Medium wins. Full Axis at 1024², clean native means, direct
BF16, no HFF. Maximum change in patch FID is 0.001 after changing
the quality batch split to one.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0026](runs/run_0026.py) | h3 | 0024 | Ay transfer | 2.6185 | 4.555 | 29.86 | 0.37 | 0.819 | 6.639 | 23,656 |
| [0027](runs/run_0027.py) | flux | 0025 | Ay transfer | 0.6895 | 1.425 | 35.51 | 0.37 | 0.924 | 6.676 | 23,624 |
| [0028](runs/run_0028.py) | h3 | 0026 | Ay + shared shifts | 2.4145 | 4.431 | 29.92 | 0.36 | 0.828 | 6.643 | 23,808 |
| [0029](runs/run_0029.py) | flux | 0027 | Ay + shared shifts | 0.6495 | 1.417 | 35.56 | 0.37 | 0.930 | 6.684 | 23,256 |

For the Round 2 VGG critics, independent replays retain 16 ordered
Inception patches per image for the [paired estimate](../../scripts/analysis/ar12_taiga/paired.py).
Full Axis, raw BF16, direct, no HFF. Local standard errors use the
same image weights in the real and both decoder distributions. A
positive difference means the metric rose in the model on the right.

| Comparison | Δ patch FID | Local SE | Δ PSNR (dB) | PSNR SE | PSNR wins |
|---|---:|---:|---:|---:|---:|
| H3 native → 0008 | +2.5370 | 0.1282 | −0.204 | 0.0265 | 42.8% |
| H3 native → 0012 | +1.7772 | 0.1120 | −0.484 | 0.0264 | 26.6% |
| H3 0008 → 0012 | −0.7597 | 0.0754 | −0.280 | 0.0025 | 0.1% |
| FLUX.2 native → 0009 | +0.7393 | 0.0336 | −2.526 | 0.0388 | 0.5% |
| FLUX.2 native → 0013 | +0.5437 | 0.0279 | −2.874 | 0.0403 | 0.4% |
| FLUX.2 0009 → 0013 | −0.1955 | 0.0159 | −0.348 | 0.0035 | 0.4% |

On this set the distribution gain and fidelity loss both greatly
exceed local image-sampling variation. This calculation does not
cover training variability or multiple comparisons. The additional
1,000-photo 4KLSDB set has been encoded with the original frozen
encoders and is reserved for the final selection check.

The combined inference path in 0030/31 reduces the one-step Medium
cost by about 6 ms from the existing 41.5 ms translator route. The
High readout remains expensive at about 110 ms. Folding introduces
rounding changes and approximates opaque alpha with a constant at
the edges for Medium. Compare later results to the exact initial
states from Round 5.

### Initialization and tiling controls during Round 5

All calibrations in this section use screened training means. No
benchmark labels enter any of these fits.

* On 512 paired H3 and FLUX.2 4KLSDB photos, a 3×3 H3 input adapted
  to the 502M FLUX.2 flow's first layer explains 55.9% of its activation
  variance on the next 64 photos, RMSE 1.300. The limited fit makes
  further training important. The [large context fit](../../scripts/analysis/ar12_taiga/fit_context.py)
  uses the same H3 residual coordinates as the smaller H3 model.
* [Wide previews](swift_v2.py) preserve a narrower parent's outputs
  within 3e−8 in FP32 on eight random rectangular cases. All
  participating parameters receive gradients. A faster initialization
  [collapses](../../scripts/analysis/ar12_taiga/fit_preview.py) two
  upsamples into one. On 64 training crops held out of the 256-pair
  fit, H3 raw 0018 RGB RMS rises from 12.96 to 14.84 levels.
  FLUX.2 raw 0019 rises from 9.82 to 11.97. Retrain before evaluation.
* Progressive halo removal between attention blocks and before
  full-resolution upsampling passes [rectangular checks](../../scripts/analysis/ar12_taiga/check_margins.py).
  Maximum FP32 error below 6e−7 in unit RGB on CPU. The two compressed
  previews also agree to within 5e−7 at 352 × 512 with core 160.
* The new full-set replays also record phase-locked error, flat-region
  noise and gradient concentration on 16- and 64-pixel boundaries.
  On the 12 saved 0028 examples, the first two agree with the independent
  OpenCV calculations to within 1e−6 levels.

### Round 5 results

Axis v1 1k, raw BF16 fixed RF readout at unit noise, guidance 1, no
HFF, seed 917, same split as the initial states.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0030](runs/run_0030.py) | h3 | – | Folded medium · readout | 1.9353 | 3.827 | 30.22 | 0.31 | 0.837 | 35.553 | 26,928 |
| [0031](runs/run_0031.py) | flux | – | Folded medium · readout | 0.7208 | 1.474 | 35.06 | 0.38 | 0.911 | 35.292 | 26,968 |
| [0032](runs/run_0032.py) | h3 | 0030 | Folded medium · all | 1.6741 | 2.786 | 31.03 | 0.30 | 0.851 | 34.143 | 15,744 |
| [0033](runs/run_0033.py) | flux | 0031 | Folded medium · all | 0.6241 | 1.097 | 35.80 | 0.36 | 0.928 | 33.901 | 15,880 |
| [0034](runs/run_0034.py) | h3 | – | Folded high · readout | 2.1495 | 3.839 | 30.42 | 0.32 | 0.828 | 110.958 | 7,608 |
| [0035](runs/run_0035.py) | flux | – | Folded high · readout | 0.6872 | 1.510 | 35.53 | 0.47 | 0.928 | 109.803 | 7,648 |
| [0036](runs/run_0036.py) | h3 | 0034 | Folded high · all | 1.9138 | 2.804 | 31.17 | 0.33 | 0.850 | 111.241 | 6,264 |
| [0037](runs/run_0037.py) | flux | 0035 | Folded high · all | 0.5665 | 1.079 | 36.42 | 0.39 | 0.941 | 118.209 | 6,040 |

| Readout and source | Initial patch FID | RGB only | Joint | Δ joint vs initial | Δ joint PSNR |
|---|---:|---:|---:|---:|---:|
| Medium H3 | 1.9786 | 1.9353 | 1.6741 | −15.4% | +1.15 dB |
| Medium FLUX.2 | 0.7439 | 0.7208 | 0.6241 | −16.1% | +0.76 dB |
| High H3 | 1.7185 | 2.1495 | 1.9138 | +11.4% | +1.26 dB |
| High FLUX.2 | 0.5491 | 0.6872 | 0.5665 | +3.2% | +0.65 dB |

Tuning both parts beats training only the RGB readout on all four
patch FIDs and PSNRs. For Medium, this also wins against the starting
weights on all quality scores except fine gradient strength. Versus
native H3 (2.4689, 46.27 ms), 0032 improves both main metrics,
whole-image FID and PSNR. FLUX.2 0033 beats stock (0.7140, 172.96 ms)
on both main metrics but trails in whole-image FID and PSNR.

High reaches the best PSNR so far among the trained trials but loses on
patch FID compared with the initial state. In particular H3 gradient
RMS falls from 0.940 to 0.850 relative to the original. Joint tuning
also raises phase error on H3 High from 0.103 to 0.175 levels on the
12 saved pictures. The paired Medium phase error drops from 0.548 to
0.403 for H3 and 0.517 to 0.491 for FLUX.2. The four corrected calls
with the existing high-quality flows remain the patch FID baseline
(H3 1.5839 and FLUX.2 0.5120). Try stronger distribution objectives
and check the noise response before longer High tuning.

GPU preflights passed for VGG and DINOv2 moments and the mixed shape
one-step training. The mixed High setup at 524,288 pixels per update
reserved 29.92 GiB. Limit the local area for larger models.

On 34 warmed, consecutive single-image calls from the separate training
tail, reordering subpixel phases and fusing shuffles with activations
reduced preview CUDA graph medians for 0018 and 0019. H3 BF16
0.690 → 0.571 ms, FLUX.2 BF16 0.592 → 0.476 ms. For FP16, H3
0.666 → 0.549 ms, FLUX.2 0.569 → 0.453 ms. Repeat with the full
Axis protocol before using any such figures on the frontier.

## Round 6 · Matching distributions of training features

All eight smoke checks passed. Continue from raw 0028
and 0029. Keep the shifts at spans 16
and 16, respectively. All trials keep the
frozen VGG distance with Gram 0.6 and weight 0.25. Supervise a batch
of 16 aligned 256² regions per update with full-frame conditioning on
the same screened 4KLSDB pool. Seed 6471, 1,500 s, peak LR 6e−5,
warmup 192 updates, critic peak rate 2.5e−5.

* 0038/39 control with three VGG feature critics, hinge weight 0.01.
* 0040/41 raise only the generator adversarial coefficient to 0.03.
* 0042/43 add the RMS displacement of normalized VGG features at
  depths 2, 3 and 4 with weight 0.2 to the control loss.
* 0044/45 replace the displacement features with DINOv2-S patch
  tokens from four depths. Include the extra feature extraction
  cost in the wall-clock comparison.

[Moments](moments_v1.py) are estimated from the paired training
batches, in 64-channel groups with a forgetting factor of 0.97.
Keep the fitted transport map fixed on the backward pass. Both
covariance matrices use ridge 0.05. The identity and directional
derivative checks pass on synthetic features. Neither Inception
nor Axis enters this training objective.

### Training cache and compatibility controls

All 64,947 RGB training rows now also have verified, clean, frozen
Ay RGB posterior means. Mixed-shape training on the smaller base
flow peaked at 11.7 GiB allocated and 21.8 GiB reserved. The compact
6-block regressions also passed mixed-shape GPU checks. CUDA graph
replays of 0030/31 in both FP16 and BF16 reproduce the corresponding
seeded eager results across three streams, with a 306 MiB private pool.
The native encoder plus packaged 0028/29 path passed inference checks
on two non-square resolutions on CUDA.

A single temporal slice in the unmodified H3 video and MT weights
reconstructed four full 4KLSDB training images at about 17 dB. This
fails a compatibility check. Varying the padding on their central
256² training tiles gives the following mean PSNR, in dB. Each row
uses exactly one native image mean and the first valid frame. No HFF.

| Decoder | One slice | Two copies | Three copies | Five copies | Four trailing zeros |
|---|---:|---:|---:|---:|---:|
| Original H3 video | 16.40 | 16.06 | 18.49 | 26.00 | 24.70 |
| H3-VAE-MT | 16.79 | 16.31 | 19.19 | 26.50 | 26.16 |
| Sol-H3 | 21.41 | 25.96 | 26.30 | 26.49 | 26.19 |

Adopt the five-copy input used by CrispVAE for video-trained weights.
The image-trained forks keep their released T=1 interface. Include
the one-slice Sol reference as a separate control.

CPU checks of the joint image and flow objective pass for both sources.
At zero time the RGB path matches the supplied clean target readout.
At unit time it matches the one-call stochastic decode within 5e−7 in
signed FP32 RGB. An image-gradient multiplier of 0.25 scales the
predictor output projection gradient by exactly 0.25 and leaves the
readout gradient unchanged.

### Noise sensitivity after tuning

Independent training diagnostics on the first 32 photos of the
4KLSDB tail. Three independent unit-Gaussian draws per crop, no HFF,
seed 81814, BF16 CPU, raw weights, centered 256² crop with the outer
32 pixels excluded. Noise RMS is the root of mean sample variance
across the three predictions in 0–255 levels. Gradient share divides
the sample variance of horizontal differences by their mean squared
magnitude. The input is one identical clean mean under all draws.

| Source and readout | Initial RMS | RGB only | Joint | Initial gradient share | Joint share |
|---|---:|---:|---:|---:|---:|
| H3 Medium, 0030/32 | 9.80 | 7.84 | 3.99 | 53.8% | 14.7% |
| FLUX.2 Medium, 0031/33 | 3.50 | 3.08 | 0.75 | 8.4% | 0.4% |
| H3 High, 0034/36 | 10.35 | 7.68 | 4.35 | 57.3% | 18.1% |
| FLUX.2 High, 0035/37 | 3.94 | 3.24 | 1.00 | 10.8% | 0.7% |

Joint tuning substantially reduces noise-driven variation. The change
is especially strong on FLUX.2, where more information is already
present in the native code. This is a possible mechanism behind
the simultaneous PSNR gain and High patch FID regression. It does
not establish causation. A two-draw penalty can retain incentive
for variation without forcing a paired target image to correspond
to a particular sampled texture. The symmetric and one-sided
gradient checks agree to within 4e−10 for RGB and VGG in FP32.

A lower-memory transformer path now stores the wide feature maps
between groups of blocks on the host. It retains the full stride-16
context on device. Checks on the original and reduced H3 and FLUX.2
networks pass, on rectangular inputs with irregular edge sizes. The
largest observed FP32 absolute error on unit RGB was 2.81e−6.

### Round 6 results

Axis v1 1k, native means, direct raw BF16, no HFF, 25 minutes of
continued 4KLSDB training per model. Compare to the first pair with
the same initialization and duration.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0038](runs/run_0038.py) | h3 | 0028 | Extend | 2.2755 | 4.150 | 30.06 | 0.33 | 0.831 | 6.855 | 19,680 |
| [0039](runs/run_0039.py) | flux | 0029 | Extend | 0.6039 | 1.258 | 35.77 | 0.33 | 0.928 | 6.920 | 19,680 |
| [0040](runs/run_0040.py) | h3 | 0038 | 3× adversarial | 2.1934 | 4.163 | 29.87 | 0.33 | 0.858 | 6.804 | 20,032 |
| [0041](runs/run_0041.py) | flux | 0039 | 3× adversarial | 0.5847 | 1.293 | 35.66 | 0.33 | 0.936 | 6.820 | 20,160 |
| [0042](runs/run_0042.py) | h3 | 0038 | VGG moments | 2.2624 | 4.252 | 29.92 | 0.35 | 0.844 | 6.815 | 18,096 |
| [0043](runs/run_0043.py) | flux | 0039 | VGG moments | 0.6160 | 1.322 | 35.66 | 0.34 | 0.930 | 6.868 | 18,072 |
| [0044](runs/run_0044.py) | h3 | 0038 | DINO moments | 1.9997 | 4.054 | 29.94 | 0.33 | 0.843 | 6.858 | 17,328 |
| [0045](runs/run_0045.py) | flux | 0039 | DINO moments | 0.5344 | 1.217 | 35.66 | 0.34 | 0.934 | 7.017 | 16,976 |

Differences against 0038/39 and diagnostics on the 12 fixed examples.
Phase and flat noise are absolute RMS in 0–255 levels.
The boundary value is a relative 16-pixel gradient concentration,
where one is the share in the targets.

| Run | Δ patch FID | Δ whole FID | Δ PSNR dB | Phase | Flat noise | Boundary |
|---|---:|---:|---:|---:|---:|---:|
| 0028 | +0.1391 | +0.279 | -0.146 | 1.176 | 0.856 | 1.039 |
| 0029 | +0.0460 | +0.158 | -0.210 | 0.958 | 0.847 | 1.024 |
| 0038 | +0.0000 | +0.000 | +0.000 | 1.147 | 0.864 | 1.042 |
| 0039 | +0.0000 | +0.000 | +0.000 | 0.936 | 0.847 | 1.022 |
| 0040 | -0.0821 | +0.013 | -0.193 | 1.095 | 0.861 | 1.034 |
| 0041 | -0.0192 | +0.035 | -0.109 | 0.935 | 0.849 | 1.024 |
| 0042 | -0.0131 | +0.102 | -0.146 | 1.165 | 0.863 | 1.040 |
| 0043 | +0.0121 | +0.064 | -0.109 | 0.950 | 0.844 | 1.021 |
| 0044 | -0.2757 | -0.096 | -0.124 | 0.841 | 0.845 | 1.032 |
| 0045 | -0.0695 | -0.041 | -0.111 | 0.681 | 0.815 | 1.017 |

Both DINOv2 trials win at the same clock. Relative to the 25-minute
extension they reduce patch FID by 12.1% and 11.5%, whole-image FID
by 0.096 and 0.041, and measured phase error by 26.7% and 27.2%.
The cost is 0.12 and 0.11 dB, with 12–14% fewer training updates.
0045 also beats the 34 ms joint Medium 0033 on patch FID (0.5344
versus 0.6241), though it trails on whole-image FID and PSNR.
It comes within 0.0225 of the best FLUX.2 patch FID reference
(0.5120, 502M four calls, unit noise, null HFF) at 7.02 ms vs
668.47 ms. H3 0044 improves on stock on both FIDs and PSNR.
The earlier one-pass Medium 0032 remains better than 0044 in all
three quality measures, at 34.14 ms.

Tripling the critic weight gives 3.6% and 3.2% gains at the cost of
PSNR and whole-image FID. Matching VGG moments loses on FLUX.2 and
has only a 0.0131 patch FID advantage on H3. Retain the original
critic weight of 0.01. Use the DINOv2 moments term with coefficient
0.2 in the Low trials. Verify its effect separately on stochastic
and mixed-resolution models. Axis and the FID network remain
outside all training losses and moment estimates.

## Round 7 · Low-effort capacity and transfer

Six smokes passed. Compare paired H3 and FLUX.2 decoders at 1,800 s
per trial, 16 × 256² crops of the same 4KLSDB set, shared shifts of
span 16, seed 5785, warmup 256, peak LR 2e−4. The VGG feature critic
weight is 0.01 for H3 and 0.01
for FLUX.2 with peak LR 2.5e−5. Keep the 0.25 perceptual term with
Gram 0.6, the winning DINOv2 moment weight of 0.2 and the full
native context in all trials.

* 0046/47 continue the preview and its two residual blocks from raw
  0018/19. Use these as the budget-matched control.
* 0048/49 start from those same raw weights. Add a stride-16 branch
  with two residual blocks at width 192, one more stride-8 block and
  one stride-4 block. Expand the input kernel from 3×3 to 5×5. New
  branches start at zero so the function initially matches 0046/47.
* 0050/51 have the same capacity as 0048/49. Instead initialize the
  linear path from AyVAE Preview. Fold the affine fitted to 512
  paired training frames and interior opacity into the first 5×5
  convolution. The initialization uses the frozen encoders alone
  with the AyVAE weights, without a separate pretrained translator.

Learning curves here include different histories. 0048/49 inherit
35 minutes of training per source and 0050/51 inherit external Ay
weights. Judge the two initializations as practical starting points.

### Inference checks after Round 6

Axis v1 1k, raw weights and no HFF. Direct previews use fixed-shape
CUDA graphs. Fusing the subpixel rearrangements with the pointwise
operations keeps most of the numerical precision and saves about
0.12 ms. FP16 is converted from the complete FP32 training checkpoint,
whereas the standalone deployment exports store BF16 weights. The
FP16 row is a separate inference experiment.

| Direct low effort | H3 patch FID | H3 ms | FLUX.2 patch FID | FLUX.2 ms |
|---|---:|---:|---:|---:|
| Native, eager | 2.4689 | 46.27 | 0.7140 | 172.96 |
| 0018/19 BF16 eager | 10.0017 | 0.872 | 4.1775 | 0.808 |
| BF16 graph | 10.0029 | 0.686 | 4.1773 | 0.594 |
| BF16 fused graph | 10.0029 | 0.572 | 4.1773 | 0.475 |
| FP16 fused graph | 9.9614 | 0.561 | 4.1662 | 0.458 |

For the one-pass RF decoder, change only the standard deviation of
the initial Gaussian. Noise seed 917. All eager BF16.

| Source and raw weights | Noise 0.75 | Noise 1 | Noise 1.25 | Δ dB at 1.25 vs 1 |
|---|---:|---:|---:|---:|
| H3 Medium 0032 | 1.8438 | 1.6741 | 1.5974 | −0.126 |
| FLUX.2 Medium 0033 | 0.6210 | 0.6241 | 0.6293 | −0.029 |
| H3 High 0036 | – | 1.9138 | 1.8216 | −0.132 |
| FLUX.2 High 0037 | – | 0.5665 | 0.5677 | −0.048 |

Higher noise improves H3 on patch FID but costs PSNR and whole-image
FID. There is no such benefit here for FLUX.2. Base noise, CUDA
graph 0032/33 scored 1.6791 at 33.93 ms and 0.6243 at 33.94 ms.
The changed batch size and random draws prevent bitwise comparison
of the graph benchmark with the main eager scores.

Independent 0028/29 BF16 replays reproduce patch FID. Paired local
uncertainty with zero ridge, each whole Axis image as one sampling
unit, compares raw direct weights against the corresponding native
decoder. H3 Δ −0.0544 ± 0.0607 local SE, +0.134 dB with 62.7% wins.
FLUX.2 Δ −0.0642 ± 0.0149, −1.009 dB with only 6.6% wins. The first
H3 win is too small to distinguish from local sample variation.
Phase RMS over all images is 1.422 and 0.994 levels respectively.

#### Tiling in deployed BF16 packages

4KLSDB independent 3840×2160 photos in both orientations. Each
entry is a median time and peak temporary PyTorch allocation. GPU
output for the first four rows on four images. CPU output for the
last four on two images with seed 917 plus index. Unit noise for
0032/33 and direct for the others. No HFF. Values in ms / MiB.

| Package | Full | Core 1024 | Core 512 | Core 512 RGB MAE vs full |
|---|---:|---:|---:|---:|
| H3 0018 | 5.2 / 460 | 7.2 / 158 | 21.2 / 113 | 0.002 |
| FLUX.2 0019 | 4.5 / 467 | 7.1 / 166 | 19.9 / 120 | 0.001 |
| H3 0028 | 61.7 / 2,078 | 76.4 / 559 | 107.3 / 301 | 0.074 |
| FLUX.2 0029 | 63.1 / 2,085 | 74.0 / 567 | 103.6 / 309 | 0.063 |
| H3 0032 | 352.6 / 1,999 | 419.4 / 699 | 587.2 / 567 | 0.127 |
| H3 0032, host tokens | 346.8 / 1,999 | 612.0 / 428 | 794.8 / 199 | 0.131 |
| FLUX.2 0033 | 348.0 / 1,998 | 418.0 / 705 | 589.3 / 573 | 0.106 |
| FLUX.2 0033, host tokens | 344.9 / 1,998 | 613.4 / 434 | 799.1 / 199 | 0.109 |

MAE is in 0–255 levels on unclipped RGB. CPU token storage with core
512 reduces temporary allocation by about 90%. The mean absolute
gradient change across internal tile edges was 0.185 and 0.158
levels, compared with 0.182 and 0.155 on all horizontal gradients.
The largest individual deviations from full output were 6.16 and
2.24 levels. BF16 tiled output is close to full output but differs
numerically.

#### Mixed-resolution preflights

The large velocity-only model passed on both sources with a local
area cap of 262,144 pixels. The spatial model, independent teacher
supervision, aligned critics and two-draw training also passed.
Four mixed RGB flow preflights ran out of memory in the second
geometry's eager warmup. The first private graph pool was still
resident. Test warming all shapes before capturing any graph.
Keep the zero-rate replay and unchanged-parameter checks.

### Transfer and memory checks before Round 8

The [revised graph warmup](warmup_v1.py) first checks every eager
geometry at zero LR, releases transient allocator storage, then
records graphs in decreasing order of supervised area. It checks
forward and reverse replay against eager losses and verifies the
parameter signature at zero LR. All six H3 and FLUX.2 preflights
passed, each with ten geometries and 24 subsequent training steps.
Peak allocations in GiB, measured on one RTX 5090 per model.

| Model and objective | Max pixels | H3 allocated / reserved | FLUX.2 allocated / reserved |
|---|---:|---:|---:|
| 103M velocity + RGB, DINOv2 | 524,288 | 17.76 / 18.44 | 17.78 / 18.49 |
| 103M last gradient, DINOv2 | 524,288 | 17.73 / 18.36 | 17.76 / 18.57 |
| 502M last gradient, DINOv2 | 262,144 | 21.81 / 22.59 | 21.84 / 22.64 |

Try a larger 524,288 cap on the 502M velocity-only trials, which
do not backpropagate through the RGB readout. Mixed training draws
from 19,957 screened 4KLSDB rows and 44,947 mixed rows. The 64,947
Ay targets on disk also include 43 excluded rows of the original
20,000. The sampler can draw 64,904 rows and different rows can
originate from one photograph.

Adding pairs of window blocks and splitting each hidden channel into
two [preserves initial output](field_v2.py) to absolute error below
1.6e−6 on synthetic non-square codes with raw FP32 0044 and 0045
weights. Both simulated wider decoders passed checks for tiling and
asymmetric gradients on the copies. The [pixel distillation and
two-draw test](../../scripts/analysis/ar12_taiga/check_guidance.py)
also verified its derivatives. The trial BF16 exports of 0044 and
0045 exactly matched their original CPU evaluation paths.

### Round 7 results

Axis v1 1k. Direct raw BF16, native clean means and no HFF. Each
new stage used 30 minutes of 4KLSDB at 256². The trials share the
same VGG critics and DINOv2 statistics objective.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0046](runs/run_0046.py) | h3 | 0018 | Preview extension | 5.2711 | 7.239 | 28.18 | 0.48 | 0.730 | 0.886 | 28,632 |
| [0047](runs/run_0047.py) | flux | 0019 | Preview extension | 1.9988 | 3.591 | 31.45 | 0.55 | 0.833 | 0.811 | 28,624 |
| [0048](runs/run_0048.py) | h3 | 0046 | Coarse + middle | 4.3254 | 6.381 | 28.55 | 0.47 | 0.751 | 1.354 | 28,392 |
| [0049](runs/run_0049.py) | flux | 0047 | Coarse + middle | 1.6322 | 2.914 | 31.98 | 0.50 | 0.849 | 1.272 | 28,600 |
| [0050](runs/run_0050.py) | h3 | 0048 | Ay preview import | 3.6359 | 5.879 | 28.91 | 0.43 | 0.772 | 1.365 | 28,240 |
| [0051](runs/run_0051.py) | flux | 0049 | Ay preview import | 1.3974 | 2.759 | 32.26 | 0.52 | 0.863 | 1.256 | 28,280 |

Diagnostic sample of 12 images, including the two previous previews.
Phase RMS and flat high-pass RMS in 0–255 levels. Relative boundary
strength is one for the original target. Compare patch FID against
the two earlier previews, and match the added capacity against the
continued control.

| Run | Δ vs 0018/19 | Δ vs 0046/47 | Phase | Flat noise | Boundary 16 | Parameters M |
|---|---:|---:|---:|---:|---:|---:|
| 0018 | +0.0000 | +4.7306 | 0.693 | 0.845 | 0.982 | 1.324 |
| 0019 | +0.0000 | +2.1787 | 0.597 | 0.856 | 0.971 | 1.263 |
| 0046 | -4.7306 | +0.0000 | 1.032 | 0.825 | 1.006 | 1.324 |
| 0047 | -2.1787 | +0.0000 | 1.127 | 0.820 | 1.031 | 1.263 |
| 0048 | -5.6762 | -0.9457 | 1.024 | 0.831 | 1.001 | 3.358 |
| 0049 | -2.5454 | -0.3666 | 1.077 | 0.826 | 1.028 | 3.345 |
| 0050 | -6.3658 | -1.6352 | 0.983 | 0.837 | 0.974 | 3.358 |
| 0051 | -2.7802 | -0.6014 | 1.038 | 0.820 | 1.022 | 3.345 |

The R7 continuation almost halves the previous result. We changed
the objective and trained longer together so it cannot isolate the
gain from the objective. At the same new clock, extra capacity cuts
another 17.9% on H3 and 18.3% on FLUX.2. With the larger network
fixed, transferring from Ay Preview gains 15.9% and 14.4% on patch
FID and 0.36 and 0.28 dB respectively. It used 30 minutes of Taiga
optimization against 65 minutes on the other weight path. Both rely
on prior work. 0050/51 need only a 512-image encoder calibration
and the Ay decoder. Neither needs a pretrained translator.

The small 0046 is close to the target. Try a small Ay initialization
and quantify the impact of direct pixel distillation. Compress the
last two convolutions to one 4× projection. A ridge fit to 256 training
crops from 0046/47 has 7.61 and 6.81 levels RGB RMS error on 64 other
crops, so the projection needs training. The corresponding values
for 0050/51 are 7.09 and 6.73.

### Inference costs of the direct models

Full Axis v1 1k. Raw BF16, no HFF, single-image CUDA graphs. Include
the input copy and the output clone. Only the previews fuse the
subpixel projections. Time in ms, memory in MiB.

| Run | Eager patch FID | Graph patch FID | Eager ms | Graph ms | Ratio | Graph pool |
|---|---:|---:|---:|---:|---:|---:|
| 0044 | 1.9997 | 1.9992 | 6.858 | 6.649 | 1.03× | 304 |
| 0045 | 0.5344 | 0.5341 | 7.017 | 6.741 | 1.04× | 304 |
| 0046 | 5.2711 | 5.2705 | 0.886 | 0.573 | 1.55× | 64 |
| 0047 | 1.9988 | 1.9989 | 0.811 | 0.475 | 1.71× | 64 |
| 0048 | 4.3254 | 4.3247 | 1.354 | 0.922 | 1.47× | 64 |
| 0049 | 1.6322 | 1.6325 | 1.272 | 0.838 | 1.52× | 64 |
| 0050 | 3.6359 | 3.6361 | 1.365 | 0.930 | 1.47× | 64 |
| 0051 | 1.3974 | 1.3972 | 1.256 | 0.827 | 1.52× | 64 |

For H3 0032, fixed RF with seed 917 and no HFF, the eager BF16
noise sweep peaks at 1.25 of the five points tested. At 1.45 and
1.65, patch FID is 1.6308 and 1.7747, PSNR is 30.77 and 30.61 dB.
The improvement from raising the noise does not persist at high
temperature. Retain 1.25 as a candidate.

### Independent checks of the DINOv2 objective

All 1,000 Axis v1 images. Raw BF16, direct, null HFF. Patch FID
difference relative to the baseline, with a local standard error
computed from matched per-image influence. Wins are the fraction
of images with improved PSNR. Phase RMS, high-frequency RMS in
flat regions and the relative boundary strength at period 16 use
the full replay.

| Candidate | vs | Δ patch FID | Local SE | Δ dB | Wins | Phase | Flat noise | Boundary |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0039 | stock | -0.1101 | 0.0138 | -0.799 | 10.6% | 0.968 | 0.729 | 1.018 |
| 0045 | stock | -0.1797 | 0.0131 | -0.910 | 8.5% | 0.717 | 0.701 | 1.017 |
| 0038 | stock | -0.1935 | 0.0596 | +0.280 | 73.8% | 1.406 | 0.734 | 1.040 |
| 0044 | stock | -0.4692 | 0.0584 | +0.156 | 64.4% | 1.144 | 0.717 | 1.031 |
| 0044 | 0038 | -0.2757 | 0.0198 | -0.124 | 0.2% | 1.144 | 0.717 | 1.031 |
| 0045 | 0039 | -0.0695 | 0.0066 | -0.111 | 3.1% | 0.717 | 0.701 | 1.017 |

DINOv2 wins on patch FID by 13.9 and 10.5 times the local SE on
the two encoders. Relative to the continued control, PSNR is worse
on 99.8% and 96.9% of images. The phase RMS reduction is 18.6%
and 25.9% on the whole set. Flat noise also falls. Relative to
stock, 0044 improves both measures and 0045 still gives up PSNR.
The [viewer](../../scripts/analysis/ar12_taiga/viewer.py) now shows
these checks under Measurements.

## Round 8 · Mixed-resolution High

All eight launch smokes passed. Each decoder receives one clean
native posterior mean. Use Ay High for the local RGB readout, no
HFF, four corrected velocity calls, unit noise, shift 1.25 and
correction 0.55. Seed 917 for evaluation and 18617 for training.
Use 3,600 s per model including periodic saves. The
learning rates warm up over 256 steps and decay over the second
half of the run. Compare raw BF16 evaluations first.

Sample the mixed training pool at every step. 35% of updates use
the original 4KLSDB crops. The remaining 65% are 12% additional
4KLSDB, 30% ReLAION, 16% Danbooru and 7% Prism on the nine sizes.
Compute frame context before cropping. Choose caps separately for
each objective to keep the largest activation shapes within VRAM.
Check the recorded sample and geometry counts. These are fixed-time
recipe comparisons with different throughput and pixel budgets.

| Trials | Initialization | Training objective | Peak LR | Max local pixels |
|---|---|---|---:|---:|
| 0052/53 | Released 103M flow | Velocity on paired Ay means | 5e-05 | 1,048,576 |
| 0054/55 | Same | Velocity + endpoint RGB | 1.5e-05 | 524,288 |
| 0056/57 | Same | Sample four calls, tune last call and RGB | 6e-06 | 524,288 |
| 0058/59 | 502M quality flow | Velocity on paired Ay means | 8e-05 / 4e-05 | 524,288 |

The smaller flow uses its original source-specific calibration.
The larger one starts from the FLUX.2 quality EMA. For H3, adapt
the first convolution from the [512-pair fit](../../scripts/analysis/ar12_taiga/fit_context.py)
and use the original H3 residual coordinates. All velocity objectives
use 15% pure noise and otherwise logit-normal times. The velocity-only
pairs keep the Ay High RGB readout frozen.

Both RGB objectives use L1 × 0.65, VGG with Gram 0.6
at weight 0.25, shared shifts of span 16, DINOv2-S distribution
matching at weight 0.2 on 256² regions, feature critics with peak LR
2.5e−5 and adversarial weights 0.01 for H3
and 0.01 for FLUX.2. For
[the joint objective](joint_v1.py) scale the velocity loss by
0.2 and pass 10%
of the RGB gradient into the predictor. For last-call training,
stop the gradient through all preceding calls.

### Training-only gradient diagnostics

Measure derivatives with respect to signed RGB on central 256²
4KLSDB training crops, BF16 CPU reconstruction from raw weights.
Warm DINOv2-S statistics on 256 crops, then measure 128 different
crops in 16 batches of eight. The [probe](../../scripts/analysis/ar12_taiga/gradient_probe.py)
uses FP32 VGG at 0.25 with Gram 0.6, DINOv2 statistics at 0.2 and
L1 at 1. Exclude learned critics and optimizer effects.

Multiply gradients by the RGB element count. The first three columns
show RMS energy remaining after averaging over batch and all native
cells and removing per-channel DC. The last three show projection of
the full gradients along a unit gradient of the absolute phase
penalty on this batch. A negative value opposes reducing that penalty.
The proposed extra weight of 1 inside the VGG term contributes about
+0.25 in these units. Average the independent batch measurements.

| Run | Shifts | Pixel RMS | VGG RMS | DINOv2 RMS | Pixel dot | VGG dot | DINOv2 dot |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0044 | 0 | 0.112 | 0.919 | 0.195 | 0.084 | -0.091 | 0.017 |
| 0044 | 16 | 0.112 | 0.912 | 0.184 | 0.084 | -0.153 | -0.012 |
| 0045 | 0 | 0.139 | 0.887 | 0.069 | 0.108 | -0.157 | -0.002 |
| 0045 | 16 | 0.139 | 0.905 | 0.083 | 0.108 | -0.225 | -0.010 |
| 0050 | 0 | 0.126 | 1.122 | 0.211 | 0.091 | 0.140 | -0.001 |
| 0050 | 16 | 0.126 | 1.115 | 0.211 | 0.091 | 0.158 | -0.010 |
| 0051 | 0 | 0.174 | 1.206 | 0.176 | 0.140 | 0.591 | 0.014 |
| 0051 | 16 | 0.174 | 1.183 | 0.105 | 0.140 | 0.595 | -0.012 |

Jitter alone leaves the periodic component of VGG about the same.
At these weights it is 5–11 times the component from DINOv2 statistics.
The VGG derivative opposes lower phase error on the Medium models
and favors it on the transferred previews. Test an explicit phase
penalty on Medium before combining it with the other changes.
This local probe cannot determine the net direction of training.

### Portability of the direct initialization

The [initializer](../../scripts/pipelines/taiga/initialize.py) accepts
paired training arrays without a pretrained translator. It reproduces
the transferred Low and calibrated Medium outputs exactly on both
native layouts. Four additional synthetic layouts passed all gradient,
serialization and tiling checks. These were 4, 16 or 24 channels at
stride eight, plus 32 channels at stride sixteen. Largest synthetic
alignment RMS error 1.15e−5 and tiled maximum error 6e−8. This is a
software transfer test. It establishes no quality result on other
encoders.

### Additional readout channels

The [wider single-pass decoder](bridge_v2.py) lets the WiT readout see
64 additional features from the final normalization of the specialized
transformer and a copy of the native encoder means. Its two RGB input
projections initially ignore these channels. The [CPU test](../../scripts/analysis/ar12_taiga/check_extension.py)
reproduced the trained 0032 and 0033 outputs exactly in FP32. Perturbing
the new weights gives finite gradients on every parameter and matching
full, tiled and offloaded 384 × 528 renders. The original four-call and
one-call geometry checks passed again, maximum FP32 output discrepancy
below 3e−6 for offload. Check CUDA captures before training.

### Artificial training edges

Take the central 256² crop from each of 64 screened 4KLSDB training
images (rows 384–447 of the filtered index). Repeat the prediction with
an additional 64 or 128 pixels of true surrounding latent context per
side, scoring the same central pixels each time. Full-frame conditioning,
window alignment and any stochastic input remain fixed. [Probe](../../scripts/analysis/ar12_taiga/crop_probe.py)
uses raw BF16 models on CPU. Direct or one-call fixed RF with unit
noise, no HFF, seed 81814. The dB penalty is 10 log10 of the pooled
MSE ratio of 0 to 128 pixels of extra context. RMS changes use the
128-pixel result as reference on an unclamped 0–255 scale. The rim is
the outer 16 pixels, 23.4% of the crop area.

| Run | dB penalty | Local RMS change | 64 px RMS change | Rim share of squared change | Rim share of local MSE |
|---|---:|---:|---:|---:|---:|
| 0032 | 0.309 | 5.484 | 0.708 | 79.4% | 26.3% |
| 0033 | 0.708 | 3.356 | 0.334 | 93.9% | 32.6% |
| 0044 | 0.175 | 4.947 | 0.343 | 86.0% | 25.0% |
| 0045 | 0.885 | 3.610 | 0.188 | 95.8% | 35.3% |
| 0046 | 0.136 | 4.541 | 0.027 | 91.6% | 23.5% |
| 0047 | 0.529 | 4.425 | 0.000 | 95.9% | 29.4% |
| 0050 | 0.157 | 4.794 | 0.243 | 88.9% | 24.1% |
| 0051 | 0.544 | 4.187 | 0.173 | 95.6% | 29.9% |

FLUX.2 consistently pays more for small training crops. On both
encoders, the first extra 64 pixels resolve most of the discrepancy.
Use 512² base photo crops on Medium, reducing batch count to keep the
pixel budget fixed. This tests a recipe choice. The resulting Axis
scores alone cannot separate crop size from the change of data mixture.

### Discriminating fixed reconstructions with DINOv2-S

[Fit one head](../../scripts/analysis/ar12_taiga/token_probe.py)
for each of four frozen decoders. Use the same four DINOv2-S feature
maps as the moment loss. Concatenate tokens over depth and use
455,553 parameters including two 3 × 3 convolutions. Train on the
first 480 crops from the filtered training pool for 12 passes at
2.5e−5 with batch eight, one fixed shared shift per pair from a span
of 16 pixels, CPU BF16, AdamW and balanced hinge. Use the next 128
crops for the test. They are unseen by the head. They come from the
decoder training distribution.

Evaluate on the central 256² predictions with either 0 or 64 pixels
of surrounding context. BF16 raw 0032/33 with one fixed RF call and
unit noise, 0044/45 direct, no HFF. Seed 81814 for matched context
comparisons. The paired win measures how often the real image gets a
higher mean logit than its own reconstruction. AUC compares all real
and reconstruction combinations including different scenes. Center
is the fraction of individual scores favoring the real image among
the central 8 × 8 positions with additional context. The final column
measures RMS signed-RGB gradients times the element count for an
adversarial weight of 0.01 on shifted crops without a margin.

| Run | Pair wins, 0 | Pair wins, 64 | AUC, 0 | AUC, 64 | Center | Gradient RMS |
|---|---:|---:|---:|---:|---:|---:|
| 0032 | 100.0% | 99.2% | 0.800 | 0.764 | 97.8% | 23.74 |
| 0033 | 100.0% | 100.0% | 0.765 | 0.743 | 99.1% | 23.09 |
| 0044 | 97.7% | 97.7% | 0.754 | 0.727 | 93.2% | 22.03 |
| 0045 | 96.9% | 98.4% | 0.646 | 0.640 | 87.0% | 18.79 |

The discriminator picks up differences that persist away from crop
boundaries. Some of the variation in its scores depends on scene
content, as seen in the smaller unpaired AUC. Start with a 0.35
ratio to the VGG critic weight, giving RGB derivatives on 0044/45
of magnitude about 7.7 and 6.6, against about 16.6 and 12.9 for
VGG reconstruction. [Check](../../scripts/analysis/ar12_taiga/check_token.py)
that the added head preserves all non-adversarial losses and that
generator and discriminator gradients remain separate. It does.
The head uses the existing DINOv2 forward pass during training.
Only a controlled retrain can establish a benefit.

### Additional preview compression

Keep a prefix of zero or one out of two residual blocks from raw
0046/47. Optionally drop the last trunk convolution too. [Refit](../../scripts/analysis/ar12_taiga/fit_compact.py)
the next 3 × 3 affine transform to its original preactivations on
512 screened 4KLSDB training crops, FP32, no HFF, with ridge 1e−6.
Compare on 64 separate crops. RMS errors are in 0–255 levels.
Keep the same full-frame global descriptor. The unmodified parents
have RMS errors to real RGB of 13.94 on H3 and 10.00 on FLUX.2.

| Parent | Blocks | Last trunk conv | Parameters M | vs parent before | vs parent after | vs RGB after |
|---|---:|---|---:|---:|---:|---:|
| 0046 | 0 | keep | 0.733 | 12.52 | 7.64 | 15.33 |
| 0046 | 0 | drop | 0.586 | 63.76 | 11.20 | 16.57 |
| 0046 | 1 | keep | 1.028 | 6.92 | 4.86 | 14.45 |
| 0046 | 1 | drop | 0.881 | 63.20 | 9.24 | 15.53 |
| 0047 | 0 | keep | 0.672 | 7.84 | 7.12 | 12.02 |
| 0047 | 0 | drop | 0.525 | 80.03 | 10.91 | 14.35 |
| 0047 | 1 | keep | 0.968 | 4.67 | 4.07 | 10.69 |
| 0047 | 1 | drop | 0.820 | 80.18 | 8.54 | 12.80 |

Refitting helps all eight combinations. Removing the last trunk
convolution has a high cost even with the fit. CPU FP32 [gradient
and tile checks](../../scripts/analysis/ar12_taiga/check_compact.py)
passed, max full vs tiled discrepancy 1.79e−7. Test which variants
save enough time to warrant a full retrain.

### Round 8 results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0052](runs/run_0052.py) | h3 | – | Velocity · base | 1.5469 | 3.054 | 29.99 | 0.24 | 0.941 | 204.752 | 42,800 |
| [0053](runs/run_0053.py) | flux | – | Velocity · base | 0.5212 | 1.051 | 35.93 | 0.32 | 0.957 | 203.239 | 42,952 |
| [0054](runs/run_0054.py) | h3 | 0052 | Velocity + RGB | 1.5617 | 3.293 | 29.81 | 0.33 | 0.939 | 195.341 | 16,560 |
| [0055](runs/run_0055.py) | flux | 0053 | Velocity + RGB | 0.4643 | 1.227 | 35.61 | 0.48 | 0.960 | 195.877 | 16,760 |
| [0056](runs/run_0056.py) | h3 | 0052 | Final call + RGB | 1.2400 | 2.578 | 31.03 | 0.28 | 0.886 | 197.702 | 13,800 |
| [0057](runs/run_0057.py) | flux | 0053 | Final call + RGB | 0.4378 | 0.963 | 36.51 | 0.34 | 0.951 | 195.491 | 13,856 |
| [0058](runs/run_0058.py) | h3 | 0052 | Velocity · large | 1.7642 | 3.999 | 29.35 | 0.40 | 0.943 | 552.772 | 16,296 |
| [0059](runs/run_0059.py) | flux | 0053 | Velocity · large | 0.4683 | 0.869 | 36.17 | 0.40 | 0.963 | 592.642 | 15,560 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0052 | 0.093 | 0.803 | 0.995 | 11.7 | 8.91 | 166,905 | 10 | 152.747 |
| 0053 | 0.048 | 0.795 | 0.994 | 11.7 | 8.94 | 167,533 | 10 | 153.028 |
| 0054 | 0.071 | 0.809 | 1.008 | 17.8 | 2.09 | 61,625 | 10 | 152.747 |
| 0055 | 0.048 | 0.793 | 1.009 | 17.8 | 2.11 | 62,360 | 10 | 153.028 |
| 0056 | 0.164 | 0.816 | 0.991 | 17.7 | 1.74 | 51,357 | 10 | 152.747 |
| 0057 | 0.043 | 0.791 | 1.001 | 17.8 | 1.75 | 51,574 | 10 | 153.028 |
| 0058 | 0.097 | 0.787 | 0.997 | 23.9 | 2.23 | 58,953 | 10 | 552.644 |
| 0059 | 0.049 | 0.807 | 0.993 | 24.0 | 2.13 | 56,325 | 10 | 553.224 |

**Final-call supervision wins on both sources.** With the same
released 103M predictor and the same new training time, it beats
the velocity-only branch by 19.8% on H3 and 16.0% on FLUX.2.
Compared to the best reference configurations of 1.5839 at 218.70
ms and 0.5120 at 668.47 ms, both with four calls and unit noise,
the gains are 21.7% and 14.5%. Against stock H3 also
wins on whole-image FID and PSNR. FLUX.2 trails on whole-image
FID (0.963 vs 0.715) and PSNR (36.51 vs 36.57 dB).
These comparisons include the full cost of the RGB readout.

The auxiliary velocity plus RGB objective helps FLUX.2 patch FID
and slightly hurts H3. It loses on fidelity to velocity-only training.
In that arm the RGB objective acts on an endpoint predicted from an
intermediate time, with the gradient into the predictor reduced to
10%. The last-call treatment instead decodes the result of a real
trajectory and uses full gradient through the final velocity.
Both train the readout. This comparison changes the supervision,
learning rate, and the number and cost of updates.

The transferred large predictor recovers H3 rapidly but trails its
smaller source-specific counterpart by 0.2173. On FLUX.2 the large
branch improves patch FID and gives the best whole-image FID of
the round. It may benefit from direct RGB supervision. The counts
in the table include the RGB decoder. Every run used all ten crop
and frame combinations and all five source groups.

### Diversity of independent samples

Same 32 separate 4KLSDB diagnostic inputs, BF16 on CPU, 256²
central crops, seed 81814, three draws, unit noise, no HFF.
Score the central 192². RMS in 0–255 units. Noise share is
between-draw variance divided by total squared error. Gradient share
is variance of horizontal increments divided by their second moment.
These statistics describe the sampling path on the diagnostic photos.

| Run | Weights | Calls | Error RMS | Noise RMS | Noise share | Gradient ratio | Gradient share |
|---|---|---:|---:|---:|---:|---:|---:|
| 0052 | initial | 4 | 15.31 | 10.44 | 46.5% | 0.946 | 57.1% |
| 0052 | model | 4 | 15.04 | 10.18 | 45.8% | 0.932 | 55.7% |
| 0053 | initial | 4 | 7.40 | 4.01 | 29.3% | 0.977 | 10.9% |
| 0053 | model | 4 | 7.18 | 3.77 | 27.6% | 0.949 | 10.1% |
| 0054 | model | 4 | 15.11 | 10.17 | 45.3% | 0.921 | 56.1% |
| 0055 | model | 4 | 7.24 | 3.87 | 28.6% | 0.955 | 10.2% |
| 0056 | model | 4 | 13.18 | 5.29 | 16.1% | 0.866 | 23.6% |
| 0057 | model | 4 | 6.53 | 1.20 | 3.4% | 0.952 | 1.0% |
| 0058 | initial | 4 | 30.65 | 6.83 | 5.0% | 0.760 | 52.8% |
| 0058 | model | 4 | 15.61 | 10.62 | 46.3% | 0.933 | 58.1% |
| 0059 | initial | 4 | 7.18 | 3.62 | 25.5% | 0.975 | 8.6% |
| 0059 | model | 4 | 6.99 | 3.52 | 25.4% | 0.961 | 8.5% |

At four calls and unit noise, the reduction in noise sensitivity on
0056/57 coincides with a considerable improvement in both fidelity
and the main quality score. The improvement comes with lower
absolute horizontal gradients in H3, approaching 89% of reference
on Axis. Texture recovery and diversity are separate objectives.
Check one or two calls and noise response before choosing a final
sampler. Compare a large RGB continuation and transfer to the
one-call readout.

### Exponential averages

Same Axis protocol and sampling as the raw decoder scores.
Use a weight decay factor of 0.98 in the average every eight updates.

| Run | Raw patch FID | ema patch FID | Δ | Raw dB | ema dB | ema ms |
|---|---:|---:|---:|---:|---:|---:|
| 0052 | 1.5469 | 1.5407 | -0.0062 | 29.99 | 29.97 | 195.467 |
| 0053 | 0.5212 | 0.5185 | -0.0027 | 35.93 | 35.91 | 195.729 |
| 0054 | 1.5617 | 1.5617 | -0.0000 | 29.81 | 29.81 | 194.147 |
| 0055 | 0.4643 | 0.4631 | -0.0011 | 35.61 | 35.61 | 196.099 |
| 0056 | 1.2400 | 1.2441 | +0.0041 | 31.03 | 31.04 | 194.696 |
| 0057 | 0.4378 | 0.4378 | -0.0000 | 36.51 | 36.51 | 194.154 |
| 0058 | 1.7642 | 1.7755 | +0.0113 | 29.35 | 29.34 | 552.029 |
| 0059 | 0.4683 | 0.4668 | -0.0015 | 36.17 | 36.18 | 597.907 |

The raw and averaged results agree to within 0.012 on all eight
trials. The raw H3 0056 leads its EMA by 0.004. The FLUX.2 0057
variants differ by less than 0.0001. Continue both raw models.

### Sampler response

Axis v1 1k, raw BF16, corrected velocity calls, shift 1.25,
correction 0.55, seed 917, no HFF. Each additional setting has a
complete independent 1,000-image evaluation. Zero noise keeps
the full step schedule starting from a zero residual.

| Run | Calls | Noise | Patch FID | Whole FID | PSNR dB | Gradient ratio | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0056 | 1 | 1 | 1.8209 | 4.369 | 30.23 | 0.940 | 111.699 |
| 0056 | 2 | 1 | 1.3141 | 2.987 | 30.72 | 0.909 | 138.620 |
| 0056 | 4 | 1 | 1.2400 | 2.578 | 31.03 | 0.886 | 197.702 |
| 0056 | 4 | 0 | 1.4913 | 2.560 | 31.30 | 0.868 | 195.670 |
| 0056 | 4 | 1.25 | 1.2450 | 2.620 | 30.88 | 0.896 | 197.203 |
| 0057 | 1 | 1 | 0.5079 | 1.461 | 35.69 | 0.932 | 112.061 |
| 0057 | 2 | 1 | 0.4654 | 1.068 | 36.36 | 0.946 | 138.173 |
| 0057 | 4 | 1 | 0.4378 | 0.963 | 36.51 | 0.951 | 195.491 |
| 0057 | 4 | 0 | 0.4416 | 0.925 | 36.61 | 0.949 | 196.352 |
| 0057 | 4 | 1.25 | 0.4380 | 0.982 | 36.45 | 0.952 | 195.426 |

Four calls at unit noise retain the lowest patch FID on both
sources. The relative cost on patch FID of taking two calls is 6%
for both. A single call is much worse on H3 and its FLUX.2 score
is still competitive with the best references. A zero start at four
calls improves PSNR on both. It changes little on FLUX.2 patch FID
and costs 0.2513 on H3. Try direct endpoint supervision at two
calls and longer training with the original four-call schedule.

### Additional still-image references

Axis v1 1k, native H3 Image codes. No HFF. Five copies of one code
for the video models except the explicitly marked one-position
Sol control. Compare with the native H3 Image path. Keep their
reference runtimes separate from the Taiga training trials.

| Decoder | Patch FID | Whole FID | PSNR dB | ms | Temp MiB |
|---|---:|---:|---:|---:|---:|
| MiniMax • stock | 2.4689 | 4.367 | 29.78 | 46.27 | 270 |
| H3 video • repeat 5 | 8.4871 | 4.022 | 29.61 | 1209.93 | 2651 |
| Lovart MT • repeat 5 | 3.3541 | 4.446 | 30.22 | 1280.55 | 2651 |
| Sol-H3 • single | 8.4978 | 7.548 | 23.31 | 242.97 | 1663 |
| Sol-H3 • repeat 5 | 8.4203 | 4.777 | 29.71 | 730.75 | 4409 |
| CrispVAE • still | 9.0614 | 4.844 | 29.50 | 545.14 | 1749 |

The video controls complete the set of 57 reference evaluations.
Of these five additional models or variants, the multi-turn variant
leads on patch FID. They all lose on patch FID and latency to
native H3 Image. Sol's five-copy adaptation improves its PSNR
considerably without a comparable patch FID improvement. These
scores only cover a single image represented by H3 Image's encoder.

### Same-GPU timing validation

Axis v1 1k codes on one dedicated card per encoder, two shuffled
blocks of 31 synchronized batch-one calls each. Include the input
copy, any sampling, decoding and output clone for captured calls.
The direct previews fuse subpixel operations in the graph test.
Use the original decoder precision for stock and BF16 trial exports
from raw weights for Taiga. Fixed RF uses unit noise. No HFF.
These checks repeat timing only and have no additional Pareto rows.

| Encoder | Decoder | Eager ms | Captured ms | Eager p95 | Captured p95 |
|---|---|---:|---:|---:|---:|
| h3 | h3_stock | 44.882 | 44.275 | 45.028 | 44.370 |
| h3 | run_0018_low | 0.915 | 0.571 | 0.948 | 0.577 |
| h3 | run_0044_medium | 7.131 | 6.974 | 7.194 | 7.022 |
| h3 | run_0032_medium | 34.025 | 33.809 | 42.320 | 33.897 |
| flux | flux_stock | 172.443 | 172.196 | 172.603 | 173.031 |
| flux | run_0019_low | 0.885 | 0.481 | 0.911 | 0.486 |
| flux | run_0045_medium | 6.912 | 6.606 | 7.255 | 6.689 |
| flux | run_0033_medium | 34.160 | 33.870 | 34.257 | 34.142 |

### 4K and 8K geometry

Reloaded raw BF16 0056/57 High packages match both research paths
exactly in the non-square CPU export check. Use four calls at unit
noise, seed 917 plus the 4K frame index, no HFF, CPU RGB destination
and token offload in tiled mode. One landscape and one portrait
photograph, 3840 × 2160 or the transpose. Warm each orientation.
Report median time, peak temporary allocation and PSNR against the
real images. The remaining errors compare to the full-frame result
with identical noise. Use a 0–255 scale for RGB MAE, maximum and
mean absolute differences of adjacent-pixel gradients at seams and
over all horizontal neighbors.

| Run | Core px | Seconds | Temp MiB | PSNR | MAE | Maximum | Seam | All |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0056 | Full | 1.801 | 13171.9 | 31.6751 | – | – | – | – |
| 0056 | 512 | 3.540 | 467.2 | 31.6750 | 0.1445 | 12.9492 | 0.2030 | 0.2053 |
| 0056 | 1024 | 2.722 | 1743.0 | 31.6751 | 0.1386 | 10.4590 | 0.1979 | 0.1985 |
| 0057 | Full | 1.777 | 13178.3 | 35.9692 | – | – | – | – |
| 0057 | 512 | 3.459 | 467.2 | 35.9709 | 0.1168 | 10.4590 | 0.1767 | 0.1782 |
| 0057 | 1024 | 2.650 | 1743.0 | 35.9693 | 0.1121 | 8.0933 | 0.1723 | 0.1722 |

The [8K stress test](../../scripts/analysis/ar12_taiga/check_8k.py)
uses a landscape mosaic of four 4K codes. Warm once and time once.
CPU RGB, tile core 512 and BF16 trial packages. Use direct inference
for 0018/19 and 0044/45. Offload tokens for the one-call 0032/33 and
four-call 0056/57 paths, unit noise, seed 917, no HFF. Peak includes
weights and inputs. This is a memory and speed test.

| Run | Seconds | Temp MiB | Peak MiB |
|---|---:|---:|---:|
| 0018 | 0.208 | 164.1 | 210.5 |
| 0019 | 0.217 | 189.8 | 287.5 |
| 0044 | 0.557 | 211.0 | 276.8 |
| 0045 | 0.556 | 237.5 | 353.7 |
| 0032 | 2.974 | 543.8 | 745.4 |
| 0033 | 3.077 | 601.2 | 854.7 |
| 0056 | 13.472 | 601.6 | 937.4 |
| 0057 | 13.393 | 601.6 | 989.3 |

Matching the same noise, 512-pixel center tiles bring 4K temporary
memory down from approximately 13,175 MiB to 467 MiB at a time cost
close to 2×. The mean deviation of gradients at tile boundaries is
similar to the global mean. Occasional larger pixel deviations remain
in BF16. Repeat on the full 16-image set after choosing exports.
All 24 mixed-size future-training preflights passed, including
the additional one-call readout channels, a wide and a deeper
WiT, distillation and token critics.

## Round 9 · Smaller previews

Eight successful mixed-size preflights. Train for 2400 seconds
on the same mixture as Round 8 with up to 1,048,576
local pixels per update. Retain the global descriptor of each full
frame. Warm up the LR to 0.0002 for 256 steps. Training seed
28543, direct BF16 evaluation seed 917, no HFF. Fixed 16-pixel
feature shift span and VGG critics at 0.01.
DINOv2-S statistics weights 0.2 and
0.2. Phase penalty 0.0.

* 0060/61 have two short residual blocks at stride eight and a 5×5
  input projection. Import Ay Preview using a 512-pair calibration,
  dropping the extra stride-16 branch and stride-4 block of 0050/51.
  The mixture and training time also change against that earlier
  capacity comparison.
* 0062/63 repeat 0060/61 with matched initialization, schedules
  and teacher guidance from raw 0044
  and 0045. Train on
  0.35 L1 against true RGB and 0.65 L1 against the frozen teacher,
  plus 0.25 L1 against its horizontal and vertical gradient. The VGG,
  DINOv2 and critic targets all remain the true images.
* 0064/65 continue raw 0046/47. Replace the stride-2 layer and RGB
  readout with a 4× head fitted to images rendered by the parent.
* 0066/67 use the same parent and training time as 0064/65. Predict
  all 64 RGB values per channel with an 8× head from stride eight.
  This skips all three upsampling operations of 0046/47.

The two compressed approaches share a 3×3 kernel fit on the central
256² regions of 512 screened training images. On 64 different crops,
the RMS discrepancy against the parent in 0–255 levels was 7.91
and 7.83 for 4× and 11.33 and 10.48 for 8×. All four packed 8×
checks using 0046, 0047, 0050 and 0051 passed gradient and exact
phase-layout checks. CPU tiled vs full max error was below 4e−7.

### Paired High confirmation

Recompute all Axis v1 1k features with native stock, the direct
0044/45 controls and the four-call 0056/57 raw BF16 models at unit
noise, seed 917, no HFF. Use the matched difference in image-level
influence for a local standard error. PSNR wins count individual
images. The earlier reference features are reused.

| Decoder | Control | Δ patch FID | Local SE | Δ PSNR | PSNR wins | Phase | Flat noise |
|---|---|---:|---:|---:|---:|---:|---:|
| 0057 | Stock | -0.2762 | 0.0131 | -0.055 | 38.3% | 0.034 | 0.694 |
| 0056 | Stock | -1.2289 | 0.0494 | +1.250 | 98.6% | 0.213 | 0.706 |
| 0056 | 0044 | -0.7598 | 0.0438 | +1.094 | 98.8% | 0.213 | 0.706 |
| 0057 | 0045 | -0.0966 | 0.0083 | +0.855 | 97.1% | 0.034 | 0.694 |

Phase and flat noise are in 0–255 levels. The difference in
patch FID from stock exceeds twenty local standard errors on both
sources. PSNR improves on 98.6% of H3 images but only 38.3% of
FLUX.2 images. Each fraction counts strict improvements.

For the same four-call High vs stock comparisons,
[sort by reference detail](../../scripts/analysis/ar12_taiga/stratify.py)
using mean absolute horizontal and vertical luminance differences
in 0–255 levels. Split into five disjoint sets of 200 images.
Take the Euclidean feature distance between each Inception patch
and its matching real patch. Average within each image first.
The feature ratio is the candidate mean divided by the stock mean.
The last column gives the fraction of images closer to the real
features with the candidate. These are paired distances, a distinct
measure from the distributional patch FID.

| Run | Fifth | Detail | Δ dB | PSNR wins | Δ RGB MAE | Feature ratio | Distance wins |
|---|---|---:|---:|---:|---:|---:|---:|
| 0056 | All | 5.64 | +1.250 | 98.6% | -0.769 | 0.789 | 99.7% |
| 0056 | 1 | 1.67 | +1.814 | 100.0% | -0.567 | 0.743 | 99.5% |
| 0056 | 2 | 3.13 | +1.309 | 99.5% | -0.558 | 0.774 | 100.0% |
| 0056 | 3 | 4.51 | +1.104 | 99.5% | -0.610 | 0.792 | 100.0% |
| 0056 | 4 | 6.64 | +1.057 | 98.0% | -0.826 | 0.796 | 100.0% |
| 0056 | 5 | 12.26 | +0.965 | 96.0% | -1.283 | 0.824 | 99.0% |
| 0057 | All | 5.64 | -0.055 | 38.3% | +0.026 | 0.934 | 72.9% |
| 0057 | 1 | 1.67 | +0.067 | 47.5% | -0.021 | 0.819 | 97.0% |
| 0057 | 2 | 3.13 | +0.020 | 48.5% | -0.014 | 0.891 | 91.0% |
| 0057 | 3 | 4.51 | -0.069 | 41.5% | +0.012 | 0.942 | 80.5% |
| 0057 | 4 | 6.64 | -0.163 | 25.5% | +0.054 | 0.992 | 50.5% |
| 0057 | 5 | 12.26 | -0.131 | 28.5% | +0.101 | 1.011 | 45.5% |

FLUX.2 gains a little PSNR on smooth images as a group and loses
most on textured ones. Try supplying the original native means to
the final RGB layers, in addition to the 32 generated channels.
Zero insertion preserves the sampled starting function within
1.1e−5 in FP32 on crop tests with 0056/57. All 51 added input
paths have finite gradients. With perturbed skip weights, full
and tiled decoding including host offload agree within 1.3e−5.

### Starting High without a source-specific translator

Use [the same 512 training rows](instruction.md#high-transfer-and-native-feature-access)
as the direct alignment, then measure the donor's context projection
on the next 64 rows. Initialize with the opposite encoder's released
base translator, Ay High weights and the two new input projections.
Keep the original donor's Ay center and scale. Convert the new affine
map to those coordinates and recompute its residual deviation. Use
the paired training means to fit the first stride-16 convolution
against the donor's preactivations.

The image diagnostic below uses 32 separate 4KLSDB images. Take
central 256² crops from the full frame context and score their
inner 192². Same trained weights as the released base on the
corresponding source for the matched control. BF16 on CPU, four
corrected calls, shift 1.25, correction 0.55, unit noise, seed 81814,
no HFF. Report mean image PSNR and pooled horizontal gradient RMS
relative to the reference. Context R² and raw Ay RMSE use only
the 64 training-side check rows.

| New space | Donor | Context R² | Ay RMSE | Matched dB | Transfer dB | Matched gradient | Transfer gradient |
|---|---|---:|---:|---:|---:|---:|---:|
| H3 | FLUX.2 | 0.587 | 0.610 | 29.87 | 18.38 | 0.946 | 1.000 |
| FLUX.2 | H3 | 0.684 | 0.398 | 34.97 | 23.62 | 0.977 | 1.050 |

Although these input projections explain more than half of the
donor context variance, both initializations lose over 11 dB.
Measure recovery with velocity training before RGB tuning. The
synthetic checks on 4- and 24-channel stride-eight and 16- and
32-channel stride-16 layouts recover known affine functions with
maximum error below 1e−5. They also check gradients and non-square
tiled and streamed output. These checks address implementation,
leaving generalization to additional real encoders open.

### Round 9 results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0060](runs/run_0060.py) | h3 | 0050 | Ay compact | 4.9363 | 7.024 | 28.53 | 0.50 | 0.743 | 0.907 | 42,440 |
| [0061](runs/run_0061.py) | flux | 0051 | Ay compact | 1.9605 | 3.842 | 31.78 | 0.60 | 0.834 | 0.823 | 42,656 |
| [0062](runs/run_0062.py) | h3 | 0060 | Compact + teacher | 5.0960 | 7.034 | 28.65 | 0.52 | 0.735 | 0.894 | 37,984 |
| [0063](runs/run_0063.py) | flux | 0061 | Compact + teacher | 2.0638 | 3.938 | 31.96 | 0.62 | 0.819 | 0.820 | 38,464 |
| [0064](runs/run_0064.py) | h3 | 0046 | Direct 4× RGB | 5.8395 | 7.316 | 28.12 | 0.46 | 0.711 | 0.743 | 43,160 |
| [0065](runs/run_0065.py) | flux | 0047 | Direct 4× RGB | 2.3037 | 3.856 | 31.35 | 0.54 | 0.808 | 0.673 | 43,112 |
| [0066](runs/run_0066.py) | h3 | 0064 | Direct 8× RGB | 8.3446 | 8.970 | 27.51 | 0.51 | 0.666 | 0.685 | 43,184 |
| [0067](runs/run_0067.py) | flux | 0065 | Direct 8× RGB | 3.9942 | 5.415 | 30.17 | 0.57 | 0.738 | 0.614 | 42,920 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0060 | 1.143 | 0.812 | 1.047 | 4.4 | 16.11 | 283,957 | 10 | 1.520 |
| 0061 | 1.220 | 0.833 | 1.040 | 4.5 | 16.19 | 285,444 | 10 | 1.328 |
| 0062 | 1.114 | 0.814 | 1.058 | 4.5 | 14.41 | 254,616 | 10 | 1.520 |
| 0063 | 1.163 | 0.836 | 1.037 | 4.5 | 14.60 | 257,820 | 10 | 1.328 |
| 0064 | 1.096 | 0.818 | 1.056 | 4.4 | 16.38 | 288,751 | 10 | 1.274 |
| 0065 | 1.242 | 0.819 | 1.109 | 4.4 | 16.36 | 288,494 | 10 | 1.213 |
| 0066 | 1.442 | 0.805 | 1.149 | 4.4 | 16.39 | 288,904 | 10 | 1.172 |
| 0067 | 1.555 | 0.814 | 1.147 | 4.4 | 16.29 | 287,188 | 10 | 1.112 |

The smaller calibrated Low just clears the target on H3, with only
0.064 to spare. The matched teacher comparison costs 10.5% and
9.8% of the updates. It improves PSNR by 0.12 and 0.19 dB but
raises patch FID by 3.2% and 5.3%. The teacher itself also cost
training time. The viewer now separates weight ancestry and total
training cost including distinct teacher stages, counting shared
ancestors once. Keep true RGB supervision.

A direct 8× output head gives up 0.61 and 1.18 dB against a 4×
head, loses texture and increases periodic bias. FLUX.2 still
meets the patch FID target with either. H3 misses with both. On
the 12 saved examples, the 8× projections increase relative
boundary energy at period 16 to 1.15. Treat Low on H3 as a
capacity problem and use a different pruning budget on FLUX.2.

The shared launcher returned successful results for all eight
jobs. Editing a scratch wrapper while its job was running caused
the wrapper to exit abnormally on return. Checked all eight final
weights, training clocks and full-set score files, restored the
success signal and scheduled the skipped CUDA graph replay again
after the other tests. Keep a stable wrapper for active jobs.

### Pruning screen for Low

Fit the first convolution after the shortened trunk on 512 paired
4KLSDB training images. Evaluate 64 different central crops against
the raw parent, then time on another 37 full training codes with
the captured BF16 subpixel implementation. Median of three blocks
of 31 measured calls after six warmups. All models use the global
descriptor, no sampling and no HFF. Each cell shows median latency
in milliseconds and RMS RGB error in 0–255 levels relative to the
parent after the fit. Keep or omit the 3 × 3 trunk convolution.
This screen selects architectures for training. It contributes
no points to the Axis frontier.

| Parent | 0 blocks, omit | 0 blocks, keep | 1 block, omit | 1 block, keep |
|---|---:|---:|---:|---:|
| 0046 | 0.318 / 16.57 | 0.354 / 15.33 | 0.426 / 15.53 | 0.461 / 14.45 |
| 0047 | 0.296 / 14.35 | 0.332 / 12.02 | 0.368 / 12.80 | 0.404 / 10.69 |
| 0060 | 0.331 / 16.23 | 0.368 / 15.40 | 0.440 / 15.21 | 0.476 / 14.27 |
| 0061 | 0.311 / 14.44 | 0.347 / 12.17 | 0.382 / 12.83 | 0.418 / 10.49 |
| 0062 | 0.330 / 16.19 | 0.366 / 15.30 | 0.438 / 15.08 | 0.474 / 14.02 |
| 0063 | 0.313 / 14.35 | 0.349 / 12.10 | 0.385 / 12.75 | 0.419 / 10.34 |
| 0064 | 0.236 / 17.97 | 0.273 / 16.29 | 0.345 / 16.44 | 0.385 / 14.86 |
| 0065 | 0.211 / 16.39 | 0.247 / 13.55 | 0.282 / 13.57 | 0.318 / 11.36 |
| 0066 | 0.188 / 20.43 | 0.225 / 18.42 | 0.298 / 18.03 | 0.335 / 16.20 |
| 0067 | 0.166 / 18.92 | 0.204 / 17.13 | 0.241 / 15.57 | 0.277 / 13.38 |

All 40 reduced layouts passed finite gradient and non-square
tiled checks. Maximum absolute difference from FP32 full-frame
decoding was 1.8e-07 on a unit RGB scale. For the GPU checks,
the largest fused BF16 RMS difference on the first full example
was 0 RGB levels.

The shortest model loses considerable detail even after refitting.
Training is necessary. On the central training crops, also fit
a 4× head on the new 0060/61 sources. The 512-pair fit gives a
7.08 and 7.21 level RMS difference from the respective parents
on 64 separate crops, against 7.91 and 7.83 on 0046/47.

### Portable trainer validation

All twelve training checks passed on CUDA, including checkpoint
reload and finite weights after 24 optimizer steps. The four
synthetic tests use channel counts that differ from the two
reference layouts at each stride. Each synthetic check covers
two spatial geometries. On the real 749-shard manifests, the
preflights capture all supported geometries and sample all five
training sources. The frozen encoder means and raw Ay labels have
matching per-shard input digests.

| Portable stage | H3 peak GiB | FLUX.2 peak GiB |
|---|---:|---:|
| Low from Ay Preview | 4.46 | 4.48 |
| Medium from Ay WiT | 6.52 | 6.53 |
| High, opposite donor, velocity | 11.89 | 11.91 |
| High, opposite donor, final-call RGB | 17.34 | 17.36 |

The preflights test a pipeline, without claiming any pixel quality
after 24 steps. Both High checks start from the new 512-pair fit.
Two shapes can share a geometry label when batch sizes differ.
The capture log records the batch size for each graph.

## Round 10 · Direct Medium loss and transfer

All eight mixed-size preflights passed. Train for 3000
seconds per GPU with seed 78751. Use the Round 8 mix. On the
base 4KLSDB photos, train on 4 local crops of 512²
per update. Use at most 1,048,576 local
pixels on the other sources. Full-frame affine conditioning, 64-pixel
crop alignment, VGG critics at weight 0.01,
shared shifts of span 16 and the same RGB objective as 0044/45.
No flow sampler or HFF. Evaluate raw BF16 and captured deployment.

* 0068/69 continue raw 0044/45 with DINOv2-S statistics at 0.2.
  Peak LR 4e-05, ramp over 256 steps.
* 0070/71 change only the phase penalty, weight
  1.0 inside the VGG term (global
  coefficient 0.25).
  Penalize the mean absolute phase bias after subtracting DC,
  period 16 on H3 and 8 on FLUX.2.
* 0072/73 retain the penalty and raise the weight of DINOv2
  statistics to 0.4.
* 0074/75 start directly from the Ay WiT RGB readout with a
  training-only affine fit on 512 pairs. Same objective as 0068/69,
  higher peak LR 0.00016 and 512 steps
  of warmup. No pretrained Steppe translator or previous Taiga
  training in this arm. Compare the whole recipe and total elapsed
  training against 0044/45 and the continued 0068/69 models.

## Round 9 follow-up · CUDA graphs and kernel selection

### Captured inference

Full Axis v1 1k, raw BF16, no HFF, synchronized at batch one.
Include input copy and an independent output clone.
Fuse the subpixel transposes and nonlinearities.

| Run | Eager patch FID | Graph patch FID | Eager ms | Graph ms | Ratio | Graph pool MiB |
|---|---:|---:|---:|---:|---:|---:|
| 0060 | 4.9363 | 4.9370 | 0.907 | 0.586 | 1.55× | 64 |
| 0061 | 1.9605 | 1.9600 | 0.823 | 0.494 | 1.67× | 64 |
| 0062 | 5.0960 | 5.0946 | 0.894 | 0.585 | 1.53× | 64 |
| 0063 | 2.0638 | 2.0638 | 0.820 | 0.494 | 1.66× | 64 |
| 0064 | 5.8395 | 5.8404 | 0.743 | 0.490 | 1.52× | 44 |
| 0065 | 2.3037 | 2.3041 | 0.673 | 0.389 | 1.73× | 44 |
| 0066 | 8.3446 | 8.3440 | 0.685 | 0.446 | 1.53× | 44 |
| 0067 | 3.9942 | 3.9937 | 0.614 | 0.354 | 1.73× | 44 |

Both thresholds hold on the complete Axis replay. The capture
of 0060 on H3 is about 37% faster than 0050, at the cost of most
of its patch FID margin. The 0067 FLUX.2 variant also undercuts
the previous 0047 speed at lower quality. An edit to the scratch
shell runner stopped the first replay launch. All eight training
checkpoints and primary scores were complete. The table is from
a separate successful launch of the same replay.

### Fusing the preview layers

Compare three graph implementations at batch one with identical
BF16 model weights and 37 normalized training means at 1024².
Use five shuffled blocks. Each block includes six warmups and
31 synchronized calls. Current fuses subpixel rearrangement and
the adjacent activation or conversion to RGB. Stem also moves
the global affine and any residual input into the first subpixel
projection. Full also fuses the coarse residual blocks, the first
activation of the trunk and its last convolution's bias and SiLU.
For the shortest version fit the zero-block replacement without
a trunk convolution as above. Report median ms and RMS differences
from Current in RGB levels. Direct inference, no noise or HFF.

| Run | Current | Stem | Full | RMS full | Short current | Short full | Short RMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0060 | 0.5834 | 0.4529 | 0.4312 | 0.0000 | 0.3306 | 0.2715 | 0.0000 |
| 0061 | 0.4901 | 0.4621 | 0.4415 | 0.0000 | 0.3115 | 0.2816 | 0.0000 |
| 0062 | 0.5811 | 0.4514 | 0.4300 | 0.0000 | 0.3307 | 0.2713 | 0.0000 |
| 0063 | 0.4918 | 0.4642 | 0.4439 | 0.0000 | 0.3153 | 0.2849 | 0.0000 |
| 0064 | 0.4884 | 0.3677 | 0.3462 | 0.0000 | 0.2346 | 0.1839 | 0.0000 |
| 0065 | 0.3878 | 0.3710 | 0.3503 | 0.0000 | 0.2099 | 0.1908 | 0.0000 |
| 0066 | 0.4440 | 0.3285 | 0.3066 | 0.0000 | 0.1873 | 0.1428 | 0.0000 |
| 0067 | 0.3496 | 0.3386 | 0.3168 | 0.0000 | 0.1665 | 0.1521 | 0.0000 |

### Flow inference operations

Time the individual inference changes on 37 normalized full-frame
4KLSDB training means at 1024². Use raw BF16 trial packages, unit
noise, no HFF, batch one, six warmups and 31 synchronized CUDA
graph calls. H3 uses 0056 and FLUX.2 uses 0057 for High with four
calls. The one-call Medium checks use 0032 and 0033. Each group
includes its own timing control on the same card. For the first
five inputs hold the noise fixed between the reference decoder
and the new graph, using seed 5513 plus the input index. Compute
RMS and maximum errors in unrounded RGB levels on the 0–255
scale. This is a screening test before full Axis validation.

| GPU | Run | Change | ms | Speed ratio | RMS | Max | Pool MiB |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | 0056 | control | 202.50 | 1.00× | 0.0000 | 0.00 | 1806 |
| 0 | 0056 | spatial | 191.62 | 1.06× | 0.0000 | 0.00 | 1686 |
| 0 | 0056 | spatial+upsample | 177.55 | 1.14× | 0.1688 | 7.10 | 1306 |
| 0 | 0056 | upsample | 189.63 | 1.07× | 0.1688 | 7.10 | 1686 |
| 1 | 0057 | control | 201.05 | 1.00× | 0.0000 | 0.00 | 1806 |
| 1 | 0057 | spatial | 190.33 | 1.06× | 0.0000 | 0.00 | 1686 |
| 1 | 0057 | spatial+upsample | 176.33 | 1.14× | 0.1544 | 4.73 | 1306 |
| 1 | 0057 | upsample | 188.28 | 1.07× | 0.1544 | 4.73 | 1686 |
| 2 | 0056 | control | 192.74 | 1.00× | 0.0000 | 0.00 | 1806 |
| 2 | 0056 | attention | 163.19 | 1.18× | 0.4244 | 32.19 | 1804 |
| 2 | 0056 | attention+depthwise | 154.55 | 1.25× | 0.4277 | 26.40 | 1804 |
| 2 | 0056 | attention+depthwise+adaptive | 148.71 | 1.30× | 0.4384 | 28.89 | 1804 |
| 3 | 0057 | control | 193.25 | 1.00× | 0.0000 | 0.00 | 1806 |
| 3 | 0057 | attention | 164.00 | 1.18× | 0.2875 | 15.94 | 1804 |
| 3 | 0057 | attention+depthwise | 155.57 | 1.24× | 0.2898 | 18.18 | 1804 |
| 3 | 0057 | attention+depthwise+adaptive | 149.92 | 1.29× | 0.2943 | 16.19 | 1804 |
| 4 | 0032 | control | 33.70 | 1.00× | 0.0000 | 0.00 | 306 |
| 4 | 0032 | attention | 26.31 | 1.28× | 0.3053 | 6.23 | 306 |
| 4 | 0032 | attention+depthwise | 24.11 | 1.40× | 0.3105 | 6.11 | 306 |
| 5 | 0033 | control | 33.58 | 1.00× | 0.0000 | 0.00 | 306 |
| 5 | 0033 | attention | 26.17 | 1.28× | 0.2399 | 3.49 | 304 |
| 5 | 0033 | attention+depthwise | 23.99 | 1.40× | 0.2417 | 3.49 | 304 |
| 6 | 0056 | control | 194.16 | 1.00× | 0.0000 | 0.00 | 1806 |
| 6 | 0056 | spatial+attention+adaptive | 147.68 | 1.31× | 0.4364 | 25.40 | 1684 |
| 6 | 0056 | spatial+upsample+attention+adaptive | 133.80 | 1.45× | 0.4366 | 25.90 | 1304 |
| 6 | 0056 | spatial+upsample+attention+depthwise+adaptive | 125.12 | 1.55× | 0.4386 | 28.89 | 1304 |
| 7 | 0057 | control | 205.07 | 1.00× | 0.0000 | 0.00 | 1806 |
| 7 | 0057 | spatial+attention+adaptive | 155.49 | 1.32× | 0.2940 | 16.81 | 1684 |
| 7 | 0057 | spatial+upsample+attention+adaptive | 141.10 | 1.45× | 0.2947 | 13.07 | 1304 |
| 7 | 0057 | spatial+upsample+attention+depthwise+adaptive | 131.87 | 1.56× | 0.2961 | 17.18 | 1304 |

All fully fused preview outputs agree with the original subpixel
path on 37 inputs for each of the 16 checks. The largest speedup
comes from the progressive models. In High the full fused graph
cuts both latency and graph pool size on the same card. Mean
square error is small but the single largest RGB change approaches
29 levels. Validate complete Axis scores before using this path.
Reference rows in both screens come from the same weights.

Reproduce the training screens with
`scripts/analysis/ar12_taiga/compare_preview.py 60 --compact`
and the seven other IDs through 67. Use
`scripts/analysis/ar12_taiga/compare_flow.py 0` and slots 1–7 with
trial exports of 0032/33 and 0056/57. The individual kernels and
two larger readout variants agreed with their FP32 references on
synthetic non-square inputs in the Triton CPU interpreter. See
`scripts/analysis/ar12_taiga/check_accelerated.py`. This includes
shifted window padding and conditioned residuals. No Axis inputs
were used for this development or the layer tests.

### Valid support for RGB supervision

Repeat the [Round 8 crop test](../../scripts/analysis/ar12_taiga/crop_probe.py)
with the trained four-call High readouts. The same 64 central
4KLSDB training crops, rows 384–447, 256², comparison to the
same pixels with 128 true neighboring pixels on each side. Hold
the global context, local origin and noise fixed for each input.
Raw BF16 on CPU, seed 81814, unit noise, shift 1.25, correction
0.55, no HFF. For the new rows use batch two. Compute RMS against
the true RGB in byte levels. The last two columns give the dB
penalty relative to 128 pixels of support, pooling squared errors
before the logarithm.

| Run | No margin | 64 px | 128 px | No margin dB | 64 px dB |
|---|---:|---:|---:|---:|---:|
| 0032 H3 one call | 13.884 | 13.387 | 13.398 | 0.310 | −0.007 |
| 0033 FLUX.2 one call | 7.876 | 7.264 | 7.260 | 0.708 | 0.005 |
| 0056 H3 four calls | 14.277 | 13.567 | 13.565 | 0.444 | 0.001 |
| 0057 FLUX.2 four calls | 7.864 | 6.681 | 6.670 | 1.430 | 0.014 |

On 0057 the outer 16 pixels account for 41.9% of the total
reconstruction error and 92.8% of the squared change caused by
the crop boundary. The corresponding 0056 values are 27.9% and
78.6%. For both, 64 extra pixels eliminate over 98% of the mean
squared error increase. This measures a training input problem.
It does not tell us the cost in Axis quality.

The [training path](supported_v1.py) fetches extra native means
before the readout and uses the original output region for every
loss. Clamp the larger rectangle at the true image border and crop
each decoded sample at its corresponding offset. Preserve the
original 64-pixel window phase. In [tests](../../scripts/analysis/ar12_taiga/check_supported.py)
the outputs and input gradients of a synthetic 5 × 5 convolution
match a full-frame computation to 1e−12 in FP64 for both strides,
four crop geometries, all corners and the center. The first
bitwise comparison had a maximum FP64 difference of 2.84e−14 between
convolution layouts. With eight trained models, when the support
covered an entire 192 × 256 frame, the maximum signed FP32 error
against the corresponding region of a full decode was 9.54e−7.

### Exporting future adaptations

The [portable exporter](../../scripts/pipelines/taiga/pack.py)
verified all 12 preflight checkpoints described in Round 9,
including four synthetic layouts and both High training stages.
BF16-round the original weights, reload both implementations with
FP32 computation on CPU and supply the same synthetic 144 × 208
inputs and noise. Full outputs agreed exactly. Across all models,
128-pixel center tiles with host token offload where applicable
changed unit RGB by at most 7.16e−7. The new format accepts the
normalized codes used during training and refuses to guess
raw-posterior normalization. These checks establish portability of
the training and inference paths, without a third quality result.

### 2026-12-23 · Precision note on Round 9

The teacher comparison above subtracts PSNR values already
rounded to two decimals. Subtracting the raw Axis v1 1k metrics
before rounding gives +0.126 dB for H3 (0062 vs 0060) and
+0.180 dB for FLUX.2 (0063 vs 0061), direct BF16, no HFF.
This leaves the decision unchanged. See the
[training loss comparison](../../reports/vaes/taiga_objectives.md).

### Can the WiT readout use the tuned High representation?

[Readout probe](../../scripts/analysis/ar12_taiga/check_readout.py)
on 32 central 256² crops from 4KLSDB training images, rows 384–415.
Give each model 64 neighboring pixels on each side, the same full
native means and matched unit noise, seed 40167. Use raw BF16 0032
and 0033 for the one-call path. Use raw BF16 0056 and 0057 for the
flow at one, two or four calls, shift 1.25 and correction 0.55. No
HFF. Keep the internal features fixed across readouts. Joint means
the model's own jointly trained readout. Ay means the original WiT
with opaque alpha folded into the RGB input. Bridge means the
jointly trained one-call WiT from the same source. Clamp predictions,
then report mean image PSNR in dB, VGG LPIPS and the horizontal
gradient RMS ratio to target.

| Predictor | Readout | H3 dB | LPIPS | Ratio | FLUX.2 dB | LPIPS | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| One call | Joint | 28.35 | 0.1310 | 0.877 | 33.47 | 0.0460 | 0.937 |
| One call | Ay | 26.75 | 0.1442 | 0.989 | 31.21 | 0.0516 | 0.973 |
| Flow × 1 | Joint | 27.50 | 0.1357 | 0.967 | 33.49 | 0.0381 | 0.934 |
| Flow × 1 | Ay | 27.54 | 0.1549 | 0.944 | 32.26 | 0.0499 | 0.948 |
| Flow × 1 | Bridge | 27.45 | 0.1596 | 0.854 | 31.69 | 0.0542 | 0.917 |
| Flow × 2 | Joint | 27.99 | 0.1274 | 0.932 | 34.01 | 0.0357 | 0.951 |
| Flow × 2 | Ay | 27.74 | 0.1438 | 0.931 | 32.62 | 0.0480 | 0.965 |
| Flow × 2 | Bridge | 27.78 | 0.1460 | 0.835 | 32.21 | 0.0520 | 0.932 |
| Flow × 4 | Joint | 28.30 | 0.1247 | 0.908 | 34.14 | 0.0349 | 0.954 |
| Flow × 4 | Ay | 28.15 | 0.1388 | 0.907 | 32.67 | 0.0473 | 0.968 |
| Flow × 4 | Bridge | 27.83 | 0.1443 | 0.817 | 32.26 | 0.0515 | 0.935 |

At two calls the original Ay WiT is the better starting point
on LPIPS and gradient strength on both encoders. Only H3 gives
a small PSNR advantage to the tuned one-call readout in this
comparison. The tuned readouts have adapted to the distribution
of their respective predictors. The flow still produces a usable
32-channel representation for the original WiT. Test tuning them
together within the Medium time budget.

A [check on the two-call path](../../scripts/analysis/ar12_taiga/check_medium_flow.py)
confirmed every non-RGB tensor retains its value from 0056/57.
Gradients are finite and nonzero on both sides of the readout.
With matched noise and FP32 inference, the largest error from
full-frame on a 192 × 320 training crop was below 1.1e−6 for
128-pixel center tiles, both with and without token offload.

### Validating portable Low compression

The [direct initializer](../../scripts/pipelines/taiga/initialize.py)
now includes the shorter progressive network from 0060/61.
Its RGB output exactly matches the original training initialization
on both layouts, as do the deeper Low and Medium paths. The
[portable regressor](../../scripts/pipelines/taiga/compress.py)
uses FP64 joint sums and a ridge of 1e−6 to fit one projection
from a full training checkpoint. It needs only normalized native
training codes. The first 512 screened 4KLSDB images estimate
each map. On the next 64 training images, the RMS error against
the parent on 256² center crops matches the separate research
fits within 0.0001 RGB levels. Direct RGB, FP32, no HFF.

| Parent | Change | RMS in 0–255 levels |
|---|---|---:|
| H3 0060 | Replace last two stages by 4× | 7.077 |
| H3 0060 | Same, 64 → 96 middle channels | 7.077 |
| FLUX.2 0061 | Replace last two stages by 4× | 7.206 |
| FLUX.2 0047 | Single 8× projection | 10.480 |
| FLUX.2 0065 | Remove residual stack and trunk | 13.047 |
| FLUX.2 0067 | Remove residual stack and trunk | 15.111 |
| FLUX.2 0067 | Remove residual stack only | 12.737 |

All seven [checks](../../scripts/analysis/ar12_taiga/check_compression.py)
produced finite gradients and passed full versus tiled inference
within 2.4e−7 in unit RGB. An independent 16-pair CLI test
on the FLUX.2 Low adaptation smoke checkpoint exposed a noncontiguous
kernel at serialization. The writer now packs each tensor and
checks every reloaded weight. The compressed output passed the
portable trainer's manifest and shape checks. This validates the
fit and loader. Quality still requires training and evaluation.

### High on an existing source

The [portable initializer](../../scripts/pipelines/taiga/initialize_high.py)
can also load a matching released base. The saved FP32 H3 and
FLUX.2 initializations reproduce 528 out of 528 entries of each
model state dictionary in 0056 and 0057, respectively. All
trainable parameter names also match. This uses the matching
Steppe base, its native alignment and the original Ay High RGB
layers. The [comparison](../../scripts/analysis/ar12_taiga/check_high_transfer.py)
checks initialization before the first optimizer step.

### Round 10 results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0068](runs/run_0068.py) | h3 | 0044 | Medium continuation | 2.0465 | 3.905 | 30.12 | 0.29 | 0.835 | 6.902 | 38,552 |
| [0069](runs/run_0069.py) | flux | 0045 | Medium continuation | 0.5459 | 1.193 | 35.88 | 0.31 | 0.931 | 6.952 | 38,648 |
| [0070](runs/run_0070.py) | h3 | 0068 | Phase penalty | 2.0479 | 3.924 | 30.11 | 0.30 | 0.836 | 6.837 | 39,152 |
| [0071](runs/run_0071.py) | flux | 0069 | Phase penalty | 0.5440 | 1.195 | 35.86 | 0.30 | 0.930 | 6.847 | 39,648 |
| [0072](runs/run_0072.py) | h3 | 0070 | Stronger DINO + phase | 2.0208 | 3.921 | 30.05 | 0.30 | 0.842 | 6.849 | 38,960 |
| [0073](runs/run_0073.py) | flux | 0071 | Stronger DINO + phase | 0.5441 | 1.217 | 35.83 | 0.30 | 0.930 | 6.909 | 39,016 |
| [0074](runs/run_0074.py) | h3 | 0068 | Medium from 512 pairs | 2.4853 | 4.694 | 29.74 | 0.38 | 0.821 | 6.869 | 38,792 |
| [0075](runs/run_0075.py) | flux | 0069 | Medium from 512 pairs | 0.6266 | 1.633 | 35.24 | 0.50 | 0.926 | 7.045 | 38,192 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0068 | 0.925 | 0.832 | 1.025 | 6.5 | 11.69 | 94,831 | 10 | 11.486 |
| 0069 | 0.791 | 0.824 | 1.021 | 6.5 | 11.71 | 95,056 | 10 | 10.944 |
| 0070 | 0.368 | 0.836 | 1.019 | 6.5 | 11.87 | 96,259 | 10 | 11.486 |
| 0071 | 0.365 | 0.835 | 1.025 | 6.5 | 12.01 | 97,499 | 10 | 10.944 |
| 0072 | 0.346 | 0.835 | 1.017 | 6.5 | 11.80 | 95,779 | 10 | 11.486 |
| 0073 | 0.325 | 0.827 | 1.026 | 6.5 | 11.82 | 95,923 | 10 | 10.944 |
| 0074 | 0.884 | 0.827 | 1.035 | 6.5 | 11.76 | 95,397 | 10 | 11.486 |
| 0075 | 0.776 | 0.822 | 1.024 | 6.5 | 11.58 | 93,944 | 10 | 10.944 |

The [fixed Medium controls](runs/run_0044.py) reached 1.9997
and 0.5344 patch FID with PSNR of 29.94 and 35.66 dB, respectively.
Additional mixed training at 512² gives +0.18 and +0.22 dB
and lower whole-image FID. Patch FID increases by 0.0468 and
0.0115. The mixture, crop sizes, LR and training duration all
changed together. This is evidence about the combined recipe.

At the same point in training, the explicit phase penalty cuts
periodic error on the 12 fixed examples by 60% on H3 and 54%
on FLUX.2. The change in patch FID is +0.0014 and −0.0019.
Treat these as ties. Increasing DINOv2-S moments from 0.2 to
0.4 with the penalty improves H3 by 0.027 and moves FLUX.2
by under 0.001. It costs 0.06 and 0.03 dB respectively.
Use 0070/71 and the same 0.2 and 1.0 loss weights for Medium
capacity comparisons. This keeps the same training treatment
on both sides. Full-image diagnostics follow in the replay.

From the fresh training-only alignment, 0074 misses the
2.4689 H3 stock score by 0.0164 and 0075 beats the 0.7140
FLUX.2 stock score by 0.0874. Both have lower PSNR than stock.
Each used 50 minutes of Taiga training. 0068/69 used earlier
Taiga stages in addition. This comparison does not isolate
the calibration sample size. Larger input layers and a spatial
path remain options for transfer to another latent space.

### Captured inference

Full Axis v1 1k, raw BF16, no HFF, synchronized at batch one.
Include input copy and an independent output clone.

| Run | Eager patch FID | Graph patch FID | Eager ms | Graph ms | Ratio | Graph pool MiB |
|---|---:|---:|---:|---:|---:|---:|
| 0068 | 2.0465 | 2.0461 | 6.902 | 6.643 | 1.04× | 304 |
| 0069 | 0.5459 | 0.5462 | 6.952 | 6.702 | 1.04× | 304 |
| 0070 | 2.0479 | 2.0461 | 6.837 | 6.607 | 1.03× | 304 |
| 0071 | 0.5440 | 0.5436 | 6.847 | 6.601 | 1.04× | 304 |
| 0072 | 2.0208 | 2.0205 | 6.849 | 6.644 | 1.03× | 304 |
| 0073 | 0.5441 | 0.5439 | 6.909 | 6.659 | 1.04× | 304 |
| 0074 | 2.4853 | 2.4846 | 6.869 | 6.637 | 1.03× | 304 |
| 0075 | 0.6266 | 0.6267 | 7.045 | 6.799 | 1.04× | 324 |

Batch-one graph replay gives 3–4% lower synchronized latency in
this family. Patch FID deviations stay within 0.002. The capture
changes the quality pass to batch one as well. The next test also
specializes the projections, normalization and attention.

## Round 11 · Direct native features, adversarial training and scale

Eight mixed-size preflights passed. Train all eight for
3600 seconds each on one card, training seed 36919,
validation seed 917. Follow Round 8 for mixture and geometry.
Use four velocity calls with correction 0.55, shift 1.25, unit noise
and no HFF for training and evaluation. Supervise RGB through only
the final call. Keep the affine calibration frozen.

* 0076/77 continue raw 0056/57 with the same pixel (0.65),
  VGG (0.25, Gram 0.6), shifted feature critics (0.01) and
  DINOv2-S moment (0.2) objective. Restart both optimizers and
  critics, model peak LR 4e-06, critic LR
  2.5e-05, 256-step warmup,
  decay from halfway. Use 8 crops of 256²
  pixels on the base photos and up to
  524,288 pixels otherwise.
* 0078/79 add a [DINOv2 critic](token_v1.py) at generator weight
  0.0035.
  The four DINOv2 maps and the random shifts are identical to
  the ones used for the moment objective.
* 0080/81 change only the RGB network against 0076/77. Concatenate
  native means and generated latents in the stem and in every
  spatial scale and bias input. Repeat H3 means by two on both
  axes. [Insert zero columns](transport_v3.py) to keep the
  initial function unchanged.
* 0082/83 continue raw 0058/59 with the image objective of
  0076/77. These 502M predictors have had velocity training
  only. Use LR 6e-06, 6 base crops,
  393,216 maximum pixels to fit.
  Compare progress at fixed training time. Initial weights,
  number of examples and throughput differ.

## Round 10 follow-up · Specialized kernels and full-image statistics

### Optimized CUDA graphs

Axis v1 1k, BF16 raw, no HFF, single-image graph replay for
measurement and quality. 0032/33 use one fixed call with unit
noise. 0056/57 use four calls with unit noise, shift 1.25 and
correction 0.55. Other trials use a direct mapping. Timings
include both graph copies. The control column uses a previous
captured score if one is available, otherwise the eager path.
Changes in patch FID are relative to the eager scores. Graph
pool and total allocated memory differ. All rows use all 1,000
images and seed 917. The batch-one stream of random draws can
differ from a multi-image eager stream.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0012 | 4.2461 | 4.453 | eager | 4.453 | 4.2465 | +0.0003 | 29.30 | 2.285 | 184 |
| 0013 | 1.2578 | 3.873 | eager | 3.873 | 1.2585 | +0.0007 | 33.69 | 2.334 | 184 |
| 0018 | 10.0017 | 0.872 | subpixel | 0.572 | 10.0029 | +0.0012 | 27.85 | 0.424 | 64 |
| 0019 | 4.1775 | 0.808 | subpixel | 0.475 | 4.1773 | -0.0002 | 30.78 | 0.433 | 64 |
| 0028 | 2.4146 | 6.895 | graph | 6.643 | 2.4143 | -0.0003 | 29.92 | 4.819 | 304 |
| 0029 | 0.6499 | 7.116 | graph | 6.684 | 0.6493 | -0.0006 | 35.56 | 4.779 | 304 |
| 0032 | 1.6741 | 34.143 | graph | 33.928 | 1.6799 | +0.0059 | 31.03 | 22.153 | 264 |
| 0033 | 0.6241 | 33.901 | graph | 33.939 | 0.6240 | -0.0001 | 35.80 | 22.167 | 264 |
| 0044 | 1.9997 | 6.858 | graph | 6.649 | 2.0011 | +0.0013 | 29.94 | 4.836 | 304 |
| 0045 | 0.5344 | 7.017 | graph | 6.741 | 0.5347 | +0.0003 | 35.66 | 4.777 | 304 |
| 0046 | 5.2711 | 0.886 | subpixel | 0.573 | 5.2705 | -0.0006 | 28.18 | 0.426 | 64 |
| 0047 | 1.9988 | 0.811 | subpixel | 0.475 | 1.9989 | +0.0001 | 31.45 | 0.435 | 64 |
| 0056 | 1.2400 | 197.702 | eager | 197.702 | 1.2415 | +0.0015 | 31.04 | 129.913 | 1304 |
| 0057 | 0.4378 | 195.491 | eager | 195.491 | 0.4378 | +0.0000 | 36.51 | 129.220 | 1304 |
| 0060 | 4.9363 | 0.907 | subpixel | 0.586 | 4.9370 | +0.0006 | 28.53 | 0.441 | 64 |
| 0061 | 1.9605 | 0.823 | subpixel | 0.494 | 1.9600 | -0.0005 | 31.78 | 0.443 | 64 |
| 0062 | 5.0960 | 0.894 | subpixel | 0.585 | 5.0946 | -0.0014 | 28.65 | 0.441 | 64 |
| 0063 | 2.0638 | 0.820 | subpixel | 0.494 | 2.0638 | +0.0000 | 31.96 | 0.442 | 64 |
| 0064 | 5.8395 | 0.743 | subpixel | 0.490 | 5.8404 | +0.0009 | 28.12 | 0.354 | 44 |
| 0065 | 2.3037 | 0.673 | subpixel | 0.389 | 2.3041 | +0.0005 | 31.35 | 0.356 | 44 |
| 0066 | 8.3446 | 0.685 | subpixel | 0.446 | 8.3440 | -0.0006 | 27.51 | 0.311 | 44 |
| 0067 | 3.9942 | 0.614 | subpixel | 0.354 | 3.9937 | -0.0005 | 30.17 | 0.319 | 44 |
| 0068 | 2.0465 | 6.902 | graph | 6.643 | 2.0461 | -0.0004 | 30.12 | 4.817 | 304 |
| 0069 | 0.5459 | 6.952 | graph | 6.702 | 0.5455 | -0.0004 | 35.88 | 4.778 | 304 |
| 0070 | 2.0479 | 6.837 | graph | 6.607 | 2.0470 | -0.0009 | 30.11 | 4.821 | 304 |
| 0071 | 0.5440 | 6.847 | graph | 6.601 | 0.5435 | -0.0005 | 35.86 | 4.770 | 304 |
| 0072 | 2.0208 | 6.849 | graph | 6.644 | 2.0206 | -0.0001 | 30.05 | 4.822 | 304 |
| 0073 | 0.5441 | 6.909 | graph | 6.659 | 0.5441 | -0.0001 | 35.83 | 4.771 | 304 |
| 0074 | 2.4853 | 6.869 | graph | 6.637 | 2.4849 | -0.0004 | 29.74 | 4.825 | 304 |
| 0075 | 0.6266 | 7.045 | graph | 6.799 | 0.6264 | -0.0002 | 35.24 | 4.772 | 304 |

On the same trained weights, optimized High takes roughly a
third less time on both encoders. The Low threshold holds for
0060 and 0067 in full-set inference with the optimized kernels.
On the GPU the optional additional native path in 0048–0051
failed the channels-last check on a skip connection. No metrics
were recorded for those four. Use the same fused subpixel
projection for the native branch, repeat validation and rerun
those models. The other 30 completed with the previous path.

### Accuracy and tile checks on portable packages

[Check the same frozen decoder](../../scripts/analysis/ar12_taiga/check_specialized.py)
on each of two separate 4KLSDB diagnostic crops, 336 × 528
and 640 × 384, seeds 139 and 140. Use the same noise in each
comparison. Report the larger error of the two crops in 0–255
levels, before clamping. Compare full optimized RGB against eager
and compare 256-pixel tiled rendering against full optimized RGB.
Move intermediate tokens to the host for the flow and one-call
networks. The fixed-size captured result matched the optimized
full-frame result exactly for each shape. An unchanged eager
decoder still produced its original output after specialization.

| Run | RGB change RMS | Maximum | Tile RMS | Maximum |
|---|---:|---:|---:|---:|
| 0018 | 0.0000 | 0.0000 | 0.0718 | 0.7471 |
| 0019 | 0.0000 | 0.0000 | 0.0620 | 1.9922 |
| 0032 | 0.3237 | 4.6069 | 0.3297 | 4.1089 |
| 0033 | 0.2702 | 2.4902 | 0.2737 | 2.6147 |
| 0044 | 0.2463 | 3.7354 | 0.2479 | 3.0272 |
| 0045 | 0.2138 | 1.6187 | 0.2104 | 1.4941 |
| 0056 | 0.4415 | 13.0737 | 0.4339 | 11.2061 |
| 0057 | 0.3007 | 5.9766 | 0.3032 | 7.4707 |

### Is the phase effect present on the full set?

Use the preceding optimized graph scores on 1,000 Axis images.
Period 16 luma error, flat-region RMS and absolute channel bias
are in 0–255 levels. The two boundary columns compare relative
luma gradient energy at that spacing to the real targets. Gradient
is the ratio of horizontal RGB gradient RMS to the originals.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0044 | 2.0011 | 4.052 | 29.941 | 0.843 | 0.334 | 1.1441 | 0.717 | 1.031 | 1.021 |
| 0045 | 0.5347 | 1.215 | 35.655 | 0.934 | 0.337 | 0.7173 | 0.700 | 1.017 | 1.015 |
| 0068 | 2.0461 | 3.902 | 30.116 | 0.835 | 0.290 | 1.1875 | 0.715 | 1.026 | 1.016 |
| 0069 | 0.5455 | 1.193 | 35.883 | 0.931 | 0.306 | 0.8279 | 0.715 | 1.018 | 1.015 |
| 0070 | 2.0470 | 3.920 | 30.110 | 0.836 | 0.302 | 0.2160 | 0.720 | 1.011 | 1.000 |
| 0071 | 0.5435 | 1.194 | 35.861 | 0.930 | 0.301 | 0.2338 | 0.720 | 1.019 | 1.016 |
| 0072 | 2.0206 | 3.923 | 30.054 | 0.842 | 0.301 | 0.2121 | 0.718 | 1.010 | 1.000 |
| 0073 | 0.5440 | 1.219 | 35.831 | 0.930 | 0.300 | 0.2074 | 0.715 | 1.019 | 1.016 |
| 0074 | 2.4849 | 4.691 | 29.738 | 0.821 | 0.382 | 1.0853 | 0.719 | 1.026 | 1.014 |
| 0075 | 0.6264 | 1.632 | 35.239 | 0.926 | 0.496 | 0.8139 | 0.721 | 1.018 | 1.015 |

With full-image averaging the penalty reduces 16-phase luma bias
by 81.8% for H3 and 71.8% for FLUX.2. The gradient ratio on H3
boundaries also gets closer to one. FLUX.2 retains small excess
gradients on the same grid. The global phase change and local
boundary behavior are distinct effects.

### Paired image comparisons

All 16 patches from an Axis image stay together. Use local influence
standard errors across 1,000 images and seed 917. These estimates
do not include repeat training, initial noise draws, finite-sample
bias or model selection. References with a run_ prefix are the
eager BF16 High rechecks. Other numbered rows use optimized direct
decoders. Stock uses released weights. Positive changes in patch
FID indicate worse quality. The last column counts images on which
the candidate improves PSNR.

| Reference | Candidate | Δ patch FID | SE | Δ dB | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0044 | 0068 | +0.0450 | 0.0129 | +0.176 | 0.003 | 99.8% |
| 0045 | 0069 | +0.0108 | 0.0044 | +0.228 | 0.006 | 98.3% |
| 0068 | 0070 | +0.0010 | 0.0065 | -0.006 | 0.001 | 33.6% |
| 0069 | 0071 | -0.0020 | 0.0026 | -0.023 | 0.002 | 21.5% |
| 0070 | 0072 | -0.0264 | 0.0061 | -0.057 | 0.001 | 1.1% |
| 0071 | 0073 | +0.0006 | 0.0019 | -0.030 | 0.002 | 13.4% |
| 0068 | 0072 | -0.0254 | 0.0076 | -0.063 | 0.001 | 2.7% |
| 0069 | 0073 | -0.0015 | 0.0029 | -0.052 | 0.002 | 10.3% |
| 0068 | 0074 | +0.4389 | 0.0245 | -0.379 | 0.007 | 0.7% |
| 0069 | 0075 | +0.0809 | 0.0048 | -0.644 | 0.017 | 0.3% |
| 0044 | 0074 | +0.4838 | 0.0268 | -0.203 | 0.005 | 7.7% |
| 0045 | 0075 | +0.0917 | 0.0058 | -0.416 | 0.016 | 4.7% |
| h3_stock | 0068 | -0.4229 | 0.0593 | +0.332 | 0.016 | 78.0% |
| h3_stock | 0074 | +0.0160 | 0.0661 | -0.047 | 0.019 | 47.4% |
| run_0056 | 0056 | +0.0015 | 0.0050 | +0.002 | 0.001 | 69.3% |
| flux_stock | 0069 | -0.1685 | 0.0132 | -0.682 | 0.022 | 12.7% |
| flux_stock | 0075 | -0.0876 | 0.0144 | -1.326 | 0.028 | 2.6% |
| run_0057 | 0057 | +0.0000 | 0.0011 | +0.001 | 0.001 | 58.0% |

Both High changes are within a local standard error. The matched
phase penalty improves systematic grid bias with patch FID changes
within one local standard error, at the cost of 0.006 and 0.023 dB.
Raising the DINOv2-S weight to 0.4 helps H3 patch FID by 0.0264
(4.3 local standard errors). FLUX.2 shows no clear improvement.
The higher weight lowers average PSNR on both. From the 512-pair
calibration alone H3 is close to stock relative to image sampling
uncertainty. FLUX.2 beats stock on patch FID and loses 1.33 dB.

### Shortening the four-call trajectory

Use a [training-only fit](../../scripts/analysis/ar12_taiga/fit_schedule.py)
on the central 256² with 64 surrounding pixels. Same full native
means and unit initial noise, seed 14173, no HFF, BF16 raw
decoders. Rows 448–511 of the screened 4KLSDB training index
estimate the coefficients. Check on the next 32 training crops.
The two velocity predictions at any chosen intermediate time
are independent of the final correction. Minimize the squared
error of the final standardized 32-channel code against the
four-call teacher at each of 11 shifts. Fit only one scalar at
each shift and select the best fit. Compare the unchanged
schedule, fitting the correction at fixed shift, and changing both.
The other call counts keep the original settings. VGG LPIPS,
PSNR and horizontal gradient ratio use the true training image.
RGB RMS in byte levels and standardized latent RMS use four calls
at shift 1.25 and correction 0.55 as reference.

| Run | Schedule | Calls | Shift | Correction | Latent RMS | RGB RMS | dB | LPIPS | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0056 | one | 1 | 1.2500 | 0.5500 | 0.4077 | 8.736 | 29.999 | 0.12634 | 0.963 |
| 0056 | two | 2 | 1.2500 | 0.5500 | 0.1108 | 3.246 | 30.431 | 0.11927 | 0.931 |
| 0056 | fixed | 2 | 1.2500 | 0.5838 | 0.1100 | 3.254 | 30.415 | 0.11959 | 0.931 |
| 0056 | fit | 2 | 0.6667 | 0.8978 | 0.0964 | 2.725 | 30.476 | 0.11899 | 0.929 |
| 0056 | four | 4 | 1.2500 | 0.5500 | 0.0000 | 0.000 | 30.728 | 0.11722 | 0.909 |
| 0056 | six | 6 | 1.2500 | 0.5500 | 0.0954 | 1.939 | 30.519 | 0.12121 | 0.928 |
| 0056 | eight | 8 | 1.2500 | 0.5500 | 0.0859 | 1.942 | 30.519 | 0.12100 | 0.926 |
| 0057 | one | 1 | 1.2500 | 0.5500 | 0.1731 | 3.137 | 34.466 | 0.04167 | 0.926 |
| 0057 | two | 2 | 1.2500 | 0.5500 | 0.0650 | 1.467 | 34.973 | 0.03930 | 0.939 |
| 0057 | fixed | 2 | 1.2500 | 0.6062 | 0.0649 | 1.475 | 34.955 | 0.03941 | 0.940 |
| 0057 | fit | 2 | 0.6667 | 0.8309 | 0.0471 | 0.937 | 35.035 | 0.03903 | 0.938 |
| 0057 | four | 4 | 1.2500 | 0.5500 | 0.0000 | 0.000 | 35.072 | 0.03875 | 0.942 |
| 0057 | six | 6 | 1.2500 | 0.5500 | 0.0353 | 0.937 | 34.957 | 0.03911 | 0.940 |
| 0057 | eight | 8 | 1.2500 | 0.5500 | 0.0411 | 1.098 | 34.915 | 0.03938 | 0.940 |

Both fitted shifts are 2/3, putting the second velocity call at
time 0.4. The fitted corrections are 0.898 and 0.831. Compared
to the two-call default, RGB RMS against the teacher drops by
16% on H3 and 36% on FLUX.2. PSNR and LPIPS against the real
RGB improve slightly. Simply extending the trained network to
six or eight calls gives up both PSNR and LPIPS on this check.
Test two calls at a common 2/3 shift and 0.86 correction on Axis.

A first attempt to reuse the first velocity unconditionally
failed the numerical check on FLUX.2. For two grid entries the
FP32 shifted endpoint is 1.000000119 instead of 1. A first
velocity at exactly 1 can therefore change the BF16 prediction.
Use the actual implementation's endpoint as the cache key and
retain its factor on the initial velocity. Rechecked against the
original sampler at all eleven shifts and repeated both fits.

### Independent split check

After preparing the [portable manifests](../../scripts/analysis/ar12_taiga/adaptation_data.py),
recheck both input caches without decoding any evaluation frame.
Run `python -I scripts/analysis/ar12_taiga/audit_inputs.py`
after exporting the manifests and reserving the second set.
[Audit results](input_audit.json) cover 749 shards, 64,904 eligible
rows and 64,904 unique RGB hashes. Every training RGB digest
matches the recorded input to the H3, FLUX.2 and Ay encoders.
Both native manifests use identical row orders, photo filters
and mixture probabilities. The 19,957 base photos, 5,995 extra
4KLSDB images, 17,989 ReLAION, 12,000 Danbooru and 8,963 Prism
images have no exact RGB overlap with either evaluation split.

The highest 32² normalized luma correlation to either orientation
of the second set was 0.9142. At a 0.95 threshold for Axis, only
three distinct base photos warranted inspection. All match the
broad light-to-dark gradient of sample 0255. Across five orientations
of the three photos, the 256² Sobel cosine ranges from 0.010 to
0.077. Unflipped per-pixel differences average 42.7–60.1 levels
on a 0–255 scale. These are different images. The check screens
for the same crop and mirrors. It cannot rule out every possible
crop, transformation or relationship between source photographs.
The separate set is still unused for model selection.

### Which feature statistics give the same gradient twice?

The [spatial probe](../../scripts/analysis/ar12_taiga/spatial_probe.py)
checks the stability of a proposed loss before committing to a
training experiment. Use the first 288 screened training photos
with full frame context, a 64-pixel border around the central
256² and shared random shifts of span 16. CPU raw BF16 decoders.
0056/57 use four calls at shift 1.25, correction 0.55, unit noise
and no HFF. 0070/71 are direct with no HFF. Seed 86732 for rendering,
86733 for shifts. Use frozen DINOv2-S tokens from the usual four
blocks. Fit Gaussian transport on images 0–127, fit a second
map on 128–255 and evaluate both on the last 32 photos. Each fit
uses uniformly weighted paired moments, width 64, ridge 0.05,
double precision matrix roots. Use eight batches of four for
comparisons. Use no other images during the comparison
except these screened 4KLSDB crops.

Compare the existing 16 × 16 token field, pooled means, standard
deviations over non-overlapping blocks of 2, 4 or 16 tokens per
side, and residuals about the 2 × 2 mean. The columns give RMS
displacement averaged across the two maps, cosine between the two
feature corrections, cosine between the corresponding RGB loss
gradients, cosine with the average original token gradient and
cosine with the paired feature error. Report means over batches.

| Run | Statistic | RMS | Feature | RGB | vs token | vs pair |
|---|---|---:|---:|---:|---:|---:|
| 0056 | tokens | 0.02062 | 0.219 | 0.298 | 1.000 | 0.017 |
| 0056 | mean_2 | 0.02062 | 0.190 | 0.240 | 0.977 | 0.037 |
| 0056 | spread_2 | 0.00395 | 0.098 | 0.456 | 0.285 | -0.007 |
| 0056 | residual | 0.00826 | 0.187 | 0.393 | 0.418 | -0.011 |
| 0056 | mean_4 | 0.02054 | 0.174 | 0.199 | 0.946 | 0.059 |
| 0056 | spread_4 | 0.00433 | 0.152 | 0.446 | 0.344 | 0.009 |
| 0056 | mean_16 | 0.02039 | 0.129 | 0.116 | 0.811 | 0.103 |
| 0056 | spread_16 | 0.00523 | 0.192 | 0.402 | 0.388 | 0.057 |
| 0057 | tokens | 0.00997 | 0.189 | 0.261 | 1.000 | 0.025 |
| 0057 | mean_2 | 0.01005 | 0.170 | 0.232 | 0.973 | 0.036 |
| 0057 | spread_2 | 0.00205 | 0.032 | 0.058 | 0.179 | 0.003 |
| 0057 | residual | 0.00399 | 0.113 | 0.136 | 0.392 | 0.007 |
| 0057 | mean_4 | 0.01003 | 0.157 | 0.200 | 0.936 | 0.050 |
| 0057 | spread_4 | 0.00212 | 0.050 | -0.120 | 0.160 | 0.007 |
| 0057 | mean_16 | 0.00999 | 0.127 | 0.100 | 0.748 | 0.063 |
| 0057 | spread_16 | 0.00249 | 0.086 | 0.125 | 0.213 | 0.037 |
| 0070 | tokens | 0.02981 | 0.356 | 0.660 | 1.000 | 0.028 |
| 0070 | mean_2 | 0.02971 | 0.328 | 0.626 | 0.989 | 0.064 |
| 0070 | spread_2 | 0.00530 | 0.248 | 0.770 | 0.326 | -0.026 |
| 0070 | residual | 0.01075 | 0.271 | 0.626 | 0.538 | -0.033 |
| 0070 | mean_4 | 0.02945 | 0.311 | 0.590 | 0.975 | 0.097 |
| 0070 | spread_4 | 0.00618 | 0.325 | 0.621 | 0.466 | 0.017 |
| 0070 | mean_16 | 0.02914 | 0.271 | 0.509 | 0.895 | 0.163 |
| 0070 | spread_16 | 0.00754 | 0.346 | 0.634 | 0.530 | 0.100 |
| 0071 | tokens | 0.01189 | 0.225 | 0.329 | 1.000 | 0.026 |
| 0071 | mean_2 | 0.01197 | 0.202 | 0.320 | 0.979 | 0.042 |
| 0071 | spread_2 | 0.00231 | 0.048 | 0.011 | 0.138 | -0.002 |
| 0071 | residual | 0.00451 | 0.124 | 0.145 | 0.443 | 0.003 |
| 0071 | mean_4 | 0.01189 | 0.184 | 0.298 | 0.946 | 0.061 |
| 0071 | spread_4 | 0.00241 | 0.059 | 0.047 | 0.181 | 0.006 |
| 0071 | mean_16 | 0.01172 | 0.143 | 0.174 | 0.768 | 0.090 |
| 0071 | spread_16 | 0.00285 | 0.098 | 0.211 | 0.238 | 0.031 |

Pooling at 2 or 4 produces RGB derivatives close to the token-only
direction (cosine 0.936–0.989). The local spread direction is
distinct. It is more reproducible than the current method on H3
at 2 × 2, but almost uncorrelated on FLUX.2. No common reason
to replace the existing loss. For the original tokens, a cosine
below 0.3 on both High decoders suggests checking longer averaging.
These are diagnostic measurements of hypothetical gradients.
They cannot measure the quality effect of a training change.

### Portable Medium

The [initializer](../../scripts/pipelines/taiga/initialize_medium.py)
supports a matching fixed-time translator and another route through
a portable High adaptation. Fold a single call at time one, or retain
the dynamic predictor and use a specified integration schedule.
Install the RGB path of the original joint Ay WiT, keeping its
opaque alpha contribution. The [CPU check](../../scripts/analysis/ar12_taiga/check_medium_adapter.py)
matches all 389 starting tensors and every trainable flag of 0032
and 0033. Two synthetic layouts, 12 channels at stride eight and
48 at stride sixteen, also pass both one- and two-call forward and
gradient checks. Maximum absolute error against the original dynamic
prediction followed by the same WiT was below 5e−7 in FP32 on
256 × 320, including host-offloaded tokens and 128-pixel core tiles.
All six new initializations pass the real manifest check. These
are software checks. Quality still has to be evaluated.

### Paired checks on the 103M predictor

Replay raw BF16 0076–0081, four calls at unit noise, shift 1.25
and correction 0.55, seed 917, no HFF. Full Axis v1 1k. Use the
[ordered texture diagnostics](../../scripts/analysis/ar12_taiga/confirm.py).
Phase is the RMS of the mean 16 × 16 luma phase error after
subtracting DC. Flat RMS is high-pass energy on flat original
regions, expressed in byte levels. The final columns compare
gradient concentration on 16- and 64-pixel boundaries to truth.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0076 | 1.2223 | 2.536 | 31.093 | 0.887 | 0.284 | 0.1502 | 0.705 | 0.981 | 0.973 |
| 0077 | 0.4231 | 0.939 | 36.564 | 0.950 | 0.342 | 0.0294 | 0.695 | 1.001 | 0.998 |
| 0078 | 1.1600 | 2.555 | 31.022 | 0.897 | 0.279 | 0.1418 | 0.696 | 0.981 | 0.973 |
| 0079 | 0.4047 | 0.937 | 36.503 | 0.956 | 0.325 | 0.0311 | 0.686 | 1.002 | 0.999 |
| 0080 | 1.2189 | 2.531 | 31.097 | 0.887 | 0.280 | 0.1694 | 0.705 | 0.982 | 0.974 |
| 0081 | 0.4205 | 0.937 | 36.576 | 0.951 | 0.343 | 0.0285 | 0.694 | 1.002 | 0.999 |

Local paired standard errors use image-level influence values,
keeping 16 patches together. This comparison excludes random
training effects and selection. Positive PSNR differences favor
the candidate.

| Reference | Candidate | Δ patch FID | SE | Δ dB | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0056 | 0076 | -0.0177 | 0.0051 | +0.059 | 0.001 | 96.4% |
| 0057 | 0077 | -0.0147 | 0.0021 | +0.053 | 0.002 | 85.0% |
| 0076 | 0078 | -0.0623 | 0.0059 | -0.072 | 0.001 | 0.2% |
| 0077 | 0079 | -0.0184 | 0.0022 | -0.061 | 0.001 | 7.5% |
| 0076 | 0080 | -0.0034 | 0.0020 | +0.004 | 0.000 | 70.6% |
| 0077 | 0081 | -0.0026 | 0.0008 | +0.013 | 0.001 | 82.8% |
| h3_stock | 0076 | -1.2466 | 0.0498 | +1.309 | 0.020 | 98.7% |
| h3_stock | 0078 | -1.3089 | 0.0509 | +1.237 | 0.019 | 98.6% |
| h3_stock | 0080 | -1.2500 | 0.0498 | +1.312 | 0.020 | 98.7% |
| flux_stock | 0077 | -0.2909 | 0.0129 | -0.002 | 0.016 | 43.7% |
| flux_stock | 0079 | -0.3094 | 0.0132 | -0.063 | 0.017 | 38.0% |
| flux_stock | 0081 | -0.2936 | 0.0128 | +0.010 | 0.016 | 45.4% |

Use the [texture analysis](../../scripts/analysis/ar12_taiga/stratify.py)
to order images by mean absolute luma gradient of the original.
Patch wins count images where the mean Euclidean distance to
the 16 paired Inception features decreases. The last column
restricts this comparison to the most textured 200 images.

| Reference | Run | PSNR Δ | By increasing texture, PSNR Δ in dB | Patch wins | Most textured |
|---|---|---:|---|---:|---:|
| stock | 0076 | +1.309 | +1.903 / +1.372 / +1.158 / +1.106 / +1.005 | 99.8% | 99.5% |
| stock | 0077 | -0.002 | +0.094 / +0.068 / -0.020 / -0.092 / -0.060 | 76.9% | 50.5% |
| stock | 0078 | +1.237 | +1.814 / +1.294 / +1.085 / +1.041 / +0.950 | 99.7% | 99.0% |
| 0076 | 0078 | -0.072 | -0.089 / -0.078 / -0.072 / -0.064 / -0.055 | 59.3% | 70.0% |
| stock | 0079 | -0.063 | +0.060 / +0.010 / -0.091 / -0.166 / -0.128 | 77.6% | 54.5% |
| 0077 | 0079 | -0.061 | -0.034 / -0.058 / -0.070 / -0.074 / -0.068 | 57.9% | 73.5% |
| stock | 0080 | +1.312 | +1.911 / +1.377 / +1.161 / +1.108 / +1.006 | 99.7% | 99.0% |
| 0076 | 0080 | +0.004 | +0.008 / +0.005 / +0.003 / +0.002 / +0.001 | 52.0% | 57.5% |
| stock | 0081 | +0.010 | +0.097 / +0.079 / -0.006 / -0.075 / -0.043 | 77.0% | 51.0% |
| 0077 | 0081 | +0.013 | +0.003 / +0.011 / +0.014 / +0.017 / +0.017 | 55.0% | 63.0% |

The critic added to DINOv2 improves patch FID by 5.1% on H3
and 4.3% on FLUX.2 relative to the matched continuations,
10.6 and 8.4 paired SE. This costs 0.072 and 0.061 dB. The
improvement also appears in matched features, particularly in
the most detailed fifth. The native skip gives the smallest
gain on H3 and a 0.013 dB improvement on FLUX.2. On FLUX.2
it restores aggregate PSNR to a tie with stock. 0079 still
trails stock on PSNR, with the loss concentrated in the higher
texture groups. Use 0078/79 and generator ratio 0.35 in the
subsequent High comparisons.

### Feasibility of a two-step Medium

On 37 screened training codes, with the dynamic predictor of
0056/57 and a fresh Ay Medium WiT, the [GPU screen](../../scripts/analysis/ar12_taiga/check_medium_flow.py)
uses the same timing protocol and seed 129. Fixed weights,
shift 1.25, correction 0.55, unit noise and no HFF. Error is
RGB RMS in byte levels on one frame with identical noise.

| Source | Calls | Eager ms | Optimized graph ms | RGB RMS |
|---|---:|---:|---:|---:|
| H3 | 1 | 36.20 | 22.41 | 0.439 |
| H3 | 2 | 64.52 | 39.12 | 0.507 |
| H3 | 3 | 92.52 | 55.88 | 0.505 |
| H3 | 4 | 120.83 | 72.65 | 0.442 |
| FLUX.2 | 1 | 35.85 | 22.21 | 0.313 |
| FLUX.2 | 2 | 63.86 | 38.74 | 0.398 |
| FLUX.2 | 3 | 91.82 | 55.29 | 0.387 |
| FLUX.2 | 4 | 119.56 | 71.94 | 0.360 |

Two calls fit the 46.27 ms H3 budget only after specialization.
FLUX.2 has room for four calls even without graph capture.
All six 64-pixel margin smokes passed. Peak allocation in GiB
for H3 and FLUX.2 was 18.01/18.04 for 0056/57 with 262,144
supervised pixels, 20.87/20.89 on 0032/33 and 4.45/4.39 on
0060/67 with a 1,048,576-pixel budget. Each preflight used
24 updates and tested every training geometry before starting.

### Round 11 results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0076](runs/run_0076.py) | h3 | 0056 | High continuation | 1.2223 | 2.536 | 31.09 | 0.28 | 0.887 | 206.202 | 13,488 |
| [0077](runs/run_0077.py) | flux | 0057 | High continuation | 0.4231 | 0.939 | 36.56 | 0.34 | 0.950 | 203.916 | 13,560 |
| [0078](runs/run_0078.py) | h3 | 0076 | DINO token critic | 1.1600 | 2.555 | 31.02 | 0.28 | 0.897 | 195.432 | 13,856 |
| [0079](runs/run_0079.py) | flux | 0077 | DINO token critic | 0.4047 | 0.937 | 36.50 | 0.32 | 0.956 | 196.086 | 13,992 |
| [0080](runs/run_0080.py) | h3 | 0076 | Native skip to RGB | 1.2189 | 2.531 | 31.10 | 0.28 | 0.887 | 197.658 | 13,768 |
| [0081](runs/run_0081.py) | flux | 0077 | Native skip to RGB | 0.4205 | 0.937 | 36.58 | 0.34 | 0.951 | 195.826 | 13,840 |
| [0082](runs/run_0082.py) | h3 | 0058 | Large flow + RGB | 1.3387 | 2.951 | 30.66 | 0.37 | 0.883 | 555.821 | 8,872 |
| [0083](runs/run_0083.py) | flux | 0059 | Large flow + RGB | 0.3935 | 0.712 | 36.87 | 0.38 | 0.955 | 599.343 | 8,544 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0076 | 0.126 | 0.818 | 0.992 | 17.7 | 1.70 | 49,521 | 10 | 152.747 |
| 0077 | 0.037 | 0.792 | 1.002 | 17.8 | 1.71 | 49,800 | 10 | 153.028 |
| 0078 | 0.110 | 0.809 | 0.992 | 17.8 | 1.74 | 50,798 | 10 | 152.747 |
| 0079 | 0.036 | 0.781 | 1.003 | 17.8 | 1.76 | 51,234 | 10 | 153.028 |
| 0080 | 0.136 | 0.820 | 0.992 | 17.8 | 1.73 | 50,478 | 10 | 153.288 |
| 0081 | 0.037 | 0.790 | 1.003 | 17.8 | 1.74 | 50,716 | 10 | 153.749 |
| 0082 | 0.139 | 0.808 | 0.991 | 28.0 | 0.83 | 24,377 | 10 | 552.644 |
| 0083 | 0.035 | 0.812 | 1.002 | 28.0 | 0.80 | 23,459 | 10 | 553.224 |

The larger model was initialized from a FLUX.2 translator on
both sides. Compare 0082/83 to 0058/59 immediately before
RGB tuning, 1.7642/0.4683. The score falls 24.1% on H3 and
16.0% on FLUX.2. At the same stage the smaller model with
a source-matched translator scores 1.2400/0.4378 (0056/57).
After tuning, the transferred H3 model still trails by 0.0987.
Model size and choice of donor both change in that comparison.
The next transfer test fixes the predictor size.

0083 beats the leading 0079 by 0.0112 patch FID, 0.225
whole-image FID and 0.362 dB. It takes 3.06× as long to decode.
Against FLUX.2 stock it gains 0.300 dB with a 44.9% decrease in
patch FID. The whole-image FID difference from stock of −0.0038
is small. Keep the larger model in the High comparison on FLUX.2,
continue the 103M pair together and test speedups on both sizes.

### Low inference replay

Full Axis v1 1k using raw BF16 with no noise or HFF. Fuse
pointwise operations with subpixel rearrangement in the graph
and include the input copy and independent output in timing.

| Run | Source | Patch FID | FID | PSNR | ms |
|---|---|---:|---:|---:|---:|
| 0048 | H3 | 4.3247 | 6.3804 | 28.55 | 0.720 |
| 0049 | FLUX.2 | 1.6325 | 2.9136 | 31.98 | 0.752 |
| 0050 | H3 | 3.6361 | 5.8794 | 28.91 | 0.717 |
| 0051 | FLUX.2 | 1.3972 | 2.7582 | 32.26 | 0.756 |

The wider decoder in 0050 gives margin on the H3 quality
target. The compact 0060 already beats it for latency at
0.441 ms and 4.9370 patch FID. The wider pair is useful
if the smallest models lose too much quality at deployment.

## Round 12 · Medium context and capacity

All eight smokes passed. Train for 3600 seconds per
model with the Round 8 mixture and seed 44243. Base photo
crops 512², batch 4, maximum
1,048,576 local pixels, global native
means as context. Use L1, VGG 0.25 with Gram 0.6, shared shifts
of span 16, VGG critics at 0.01, period penalty
1.0 inside VGG and DINOv2-S moments at
0.2. Learning rates warm up for
256 steps, then decay from halfway. Evaluate raw BF16,
seed 917 and no HFF.

* 0084/85 continue raw 0032/33 at LR 1.2e-05. One fixed
  flow call, unit noise, WiT readout, all decoder layers trainable.
* 0086/87 start from the same weights. Give the WiT readout the
  native means and 64 extra transformer features in addition to
  the 32 generated channels. Both input projections start at zero
  on the new columns, preserving the initial output.
* 0088/89 extend 0070 and 0071
  with a stride-16 spatial field at width 320, initialized from
  the same source's released one-step translator. Zero the final
  spatial projection and retain pooled modulation. Direct decode
  with LR 4e-05.
* 0090/91 add the same spatial path to the same starting weights
  and double the WiT trunk width to 768 and depth to eight.
  Duplicate paired heads and blocks with split input weights and
  zero projections on the added residual branches. Keep the
  remaining upsampling layers unchanged.

### Portable adapter verification

Run the [portable trainer](../../scripts/pipelines/taiga/adapt.py)
for 24 updates with a budget of 262,144 pixels. For each source
check six configurations.

1. Two-call High with direct native features, 64-pixel context
   and the token critic at 0.35.
2. Direct Medium and Low from the calibrated input layers,
   with the same context and token critic.
3. Medium from the fixed one-call solver plus direct native
   features, 64 extra hidden features, 64-pixel context and
   the phase penalty.
4. Medium from four-call High, folded to one call, with no
   feature jitter or DINOv2 moment loss.
5. Medium from High, two dynamic calls at shift 2/3, correction
   0.86, token critic 0.35, decay 0.995 and cosine weight 0.1.

The [packer](../../scripts/pipelines/taiga/pack.py) verified all
24 raw and averaged packages on CPU at 144 × 208, using the same
fixed noise wherever applicable. BF16-rounded weights evaluated
in FP32 give exact parity in full-frame mode. Over all packages
the maximum absolute difference with a 128-pixel core and CPU
token storage was 8.35e-7 in unit RGB. These are implementation
checks on training-only data and synthetic tensors.

The [FP32 CUDA equivalence tests](../../scripts/analysis/ar12_taiga/check_accelerated.py)
also passed for shifted windows, the projection blocks and the
extra native residual branch. The separate timing script needed
the inference version of the older trained preview and two trial
exports. Repeat that comparison on a free card.

### Growth of a pretrained predictor

The 502M transfer test also changed the source of the pretraining.
Test an increase in capacity from the same starting solution.
The [initializer](transport_v6.py) keeps the 320-wide source tower
and the same conditioning, depth and RGB decoder. Increase the
predictor from width 576 to 1,152, hidden 2,304 to 4,608. Duplicate
feature coordinates and complete 64-channel heads. Divide paired
input columns in proportions sampled uniformly from 0.25 to 0.75.
Every duplicated linear projection sees the same initial input
sum, with different derivatives on the two halves.

[FP32 check](../../scripts/analysis/ar12_taiga/check_flow_growth.py)
on CPU with random rectangular inputs, seed 77139. Clean-code shapes,
time 0.5 for velocity, four calls at shift 1.25 and correction 0.55
with matched unit noise for reconstruction. Gradient separation
is the norm of the difference between the first QKV row copies'
gradients divided by the norm of the first gradient. RGB maximum
is in nominal unit range. The parent is always the corresponding
raw model before widening. No HFF.

| Parent | Total parameters | Velocity RMS Δ | Gradient separation | Max RGB Δ |
|---|---:|---:|---:|---:|
| 0078 | 373,827,459 | 2.13e-6 | 0.389 | 7.40e-6 |
| 0079 | 374,108,451 | 1.80e-6 | 0.421 | 1.32e-6 |

The new models match the parents initially to FP32 accuracy,
and the duplicate coordinates receive distinct gradients.
Non-square decoding with 128-pixel tile centers agrees with
the same enlarged model in full-frame mode, both here at
160 × 256 and in the smaller randomized tests at 352 × 464.
These checks give no evidence of gains after training.

### Larger donor for a new space

[Portable High initialization](../../scripts/pipelines/taiga/initialize_high.py)
with `--variant quality` uses the internal FLUX.2 502M predictor,
SHA-256 prefix 2c1fa1d99335. The matching initialization reproduces
all 648 tensors and the velocity-stage trainable parameter names
from 0059. The two base initializations still reproduce all 528
tensors and the RGB-stage trainable names from 0056/57.

As a second check, use the paired H3, FLUX.2 and raw Ay means
from the same 512 screened training rows as the base route.
On the following 64 held-out training rows the 640-channel context
fit gives R² 0.559 and RMSE 1.300. The raw Ay alignment has RMSE
0.610. This new initializer fits both projections from paired
means. In contrast, 0058 used the H3 translator's alignment and
a fitted 640-channel context projection. Neither the fit metrics
nor 0058 are quality measurements for the new portable layout.

The [training command](../../scripts/pipelines/taiga/adapt.py)
loads both 553M decoders with the velocity labels. It also
supports the optional width increase of a trained base model
during continuation. CPU manifests validate both 374M models,
all four synthetic layout regressions and the direct training
checks still pass. CUDA preflights follow in the available slots.

### Diversity of independent samples

Same 32 separate 4KLSDB diagnostic inputs, BF16 on CPU, 256²
central crops, seed 81814, three draws, unit noise, no HFF.
Score the central 192². RMS in 0–255 units. Noise share is
between-draw variance divided by total squared error. Gradient share
is variance of horizontal increments divided by their second moment.
These statistics describe the sampling path on the diagnostic photos.

| Run | Weights | Calls | Error RMS | Noise RMS | Noise share | Gradient ratio | Gradient share |
|---|---|---:|---:|---:|---:|---:|---:|
| 0076 | model | 4 | 13.12 | 4.71 | 12.9% | 0.866 | 19.0% |
| 0077 | model | 4 | 6.46 | 1.00 | 2.4% | 0.950 | 0.7% |
| 0078 | model | 4 | 13.25 | 4.86 | 13.5% | 0.883 | 19.7% |
| 0079 | model | 4 | 6.51 | 1.02 | 2.5% | 0.958 | 0.7% |
| 0080 | model | 4 | 13.12 | 4.70 | 12.8% | 0.866 | 18.9% |
| 0081 | model | 4 | 6.44 | 0.99 | 2.4% | 0.951 | 0.7% |
| 0082 | model | 4 | 13.41 | 5.32 | 15.7% | 0.859 | 24.1% |
| 0083 | model | 4 | 6.35 | 1.15 | 3.3% | 0.954 | 1.0% |

Raw weights, shift 1.25 and correction 0.55 for every run.
Compare 0076 to 0078 and 0077 to 0079. The token critic increases
the gradient ratio by 0.017 and 0.008 while noise RMS rises by
0.15 and 0.02 byte levels. The measured change in the random
fraction of gradient energy is under one percentage point on
both sides. Taking the native skip instead leaves the sensitivity
close to both controls.

For FLUX.2, 0083 has more variation than 0077 but the smallest
total RMS. This improvement occurs with the larger matching
predictor and the extra velocity adaptation. 0082, its H3
counterpart, has the highest noise fraction in the group.
Keep the inference seed explicit for every comparison, especially
on H3. Check multiple noise draws on the full 1,000 images.

### Shortening the four-call trajectory

Use a [training-only fit](../../scripts/analysis/ar12_taiga/fit_schedule.py)
on the central 256² with 64 surrounding pixels. Same full native
means and unit initial noise, seed 14173, no HFF, BF16 raw
decoders. Rows 448–511 of the screened 4KLSDB training index
estimate the coefficients. Check on the next 32 training crops.
The two velocity predictions at any chosen intermediate time
are independent of the final correction. Minimize the squared
error of the final standardized 32-channel code against the
four-call teacher at each of 11 shifts. Fit only one scalar at
each shift and select the best fit. Compare the unchanged
schedule, fitting the correction at fixed shift, and changing both.
The other call counts keep the original settings. VGG LPIPS,
PSNR and horizontal gradient ratio use the true training image.
RGB RMS in byte levels and standardized latent RMS use four calls
at shift 1.25 and correction 0.55 as reference.

| Run | Schedule | Calls | Shift | Correction | Latent RMS | RGB RMS | dB | LPIPS | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0078 | one | 1 | 1.2500 | 0.5500 | 0.4296 | 9.299 | 29.494 | 0.12971 | 1.010 |
| 0078 | two | 2 | 1.2500 | 0.5500 | 0.1290 | 3.863 | 30.259 | 0.11989 | 0.953 |
| 0078 | fixed | 2 | 1.2500 | 0.5386 | 0.1291 | 3.859 | 30.263 | 0.11974 | 0.953 |
| 0078 | fit | 2 | 0.6667 | 0.7698 | 0.1117 | 3.198 | 30.366 | 0.11919 | 0.951 |
| 0078 | four | 4 | 1.2500 | 0.5500 | 0.0000 | 0.000 | 30.698 | 0.11651 | 0.923 |
| 0078 | six | 6 | 1.2500 | 0.5500 | 0.1198 | 2.354 | 30.439 | 0.12073 | 0.946 |
| 0078 | eight | 8 | 1.2500 | 0.5500 | 0.1025 | 2.349 | 30.430 | 0.12045 | 0.946 |
| 0079 | one | 1 | 1.2500 | 0.5500 | 0.1888 | 3.532 | 34.119 | 0.04353 | 0.925 |
| 0079 | two | 2 | 1.2500 | 0.5500 | 0.0745 | 1.676 | 34.856 | 0.03943 | 0.942 |
| 0079 | fixed | 2 | 1.2500 | 0.5999 | 0.0745 | 1.677 | 34.841 | 0.03947 | 0.942 |
| 0079 | fit | 2 | 0.6667 | 0.7663 | 0.0523 | 1.091 | 34.978 | 0.03873 | 0.939 |
| 0079 | four | 4 | 1.2500 | 0.5500 | 0.0000 | 0.000 | 35.096 | 0.03828 | 0.944 |
| 0079 | six | 6 | 1.2500 | 0.5500 | 0.0425 | 1.113 | 34.901 | 0.03870 | 0.941 |
| 0079 | eight | 8 | 1.2500 | 0.5500 | 0.0479 | 1.273 | 34.859 | 0.03898 | 0.942 |
| 0083 | one | 1 | 1.2500 | 0.5500 | 0.1651 | 3.064 | 34.519 | 0.04080 | 0.934 |
| 0083 | two | 2 | 1.2500 | 0.5500 | 0.0636 | 1.298 | 35.243 | 0.03732 | 0.936 |
| 0083 | fixed | 2 | 1.2500 | 0.6090 | 0.0632 | 1.311 | 35.221 | 0.03743 | 0.936 |
| 0083 | fit | 2 | 0.6667 | 0.8104 | 0.0425 | 0.844 | 35.270 | 0.03695 | 0.935 |
| 0083 | four | 4 | 1.2500 | 0.5500 | 0.0000 | 0.000 | 35.338 | 0.03654 | 0.937 |
| 0083 | six | 6 | 1.2500 | 0.5500 | 0.0197 | 0.495 | 35.316 | 0.03664 | 0.937 |
| 0083 | eight | 8 | 1.2500 | 0.5500 | 0.0252 | 0.615 | 35.296 | 0.03681 | 0.938 |

The same shift of 2/3 wins all five latent fits including the
earlier 0056/57. The best correction moves from 0.898 and
0.831 to 0.770 and 0.766 with the second hour of training and
the token critic. The separate 502M FLUX.2 model prefers 0.810.
On 32 fresh crops the fit brings the two-call RGB predictions
closer to the four-call output by 17.2%, 34.9% and 35.0%
respectively. PSNR vs truth gains 0.106, 0.123 and 0.027 dB
over the original two calls. Four calls still have the highest
PSNR and lowest LPIPS across these checks.

Score two calls on Axis with the previously set shift 2/3 and
correction 0.86 and with the default parameters for both stages.
Also test correction 0.77 for 0078/79, and one call for both
pairs. Use the fitted corrections as shared recipes across
sources. There is no parameter fit on Axis.

### Round 12 results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0084](runs/run_0084.py) | h3 | 0032 | One-pass + DINO | 1.3240 | 2.583 | 31.09 | 0.34 | 0.869 | 35.745 | 21,096 |
| [0085](runs/run_0085.py) | flux | 0033 | One-pass + DINO | 0.5184 | 0.994 | 36.01 | 0.31 | 0.932 | 35.257 | 21,224 |
| [0086](runs/run_0086.py) | h3 | 0084 | Extended one-pass | 1.3162 | 2.581 | 31.09 | 0.32 | 0.868 | 34.196 | 21,648 |
| [0087](runs/run_0087.py) | flux | 0085 | Extended one-pass | 0.5149 | 0.994 | 36.08 | 0.32 | 0.933 | 34.062 | 21,888 |
| [0088](runs/run_0088.py) | h3 | 0070 | Spatial WiT | 1.9215 | 3.676 | 30.25 | 0.29 | 0.842 | 7.782 | 44,328 |
| [0089](runs/run_0089.py) | flux | 0071 | Spatial WiT | 0.5247 | 1.087 | 36.01 | 0.28 | 0.929 | 7.705 | 44,416 |
| [0090](runs/run_0090.py) | h3 | 0088 | Wide spatial WiT | 1.9139 | 3.617 | 30.32 | 0.30 | 0.839 | 22.479 | 28,792 |
| [0091](runs/run_0091.py) | flux | 0089 | Wide spatial WiT | 0.5303 | 1.097 | 36.04 | 0.29 | 0.928 | 23.240 | 28,040 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0084 | 0.127 | 0.838 | 0.968 | 15.5 | 5.34 | 52,058 | 10 | 82.391 |
| 0085 | 0.216 | 0.822 | 1.018 | 15.5 | 5.37 | 52,355 | 10 | 82.672 |
| 0086 | 0.130 | 0.838 | 0.969 | 15.5 | 5.48 | 53,428 | 10 | 82.513 |
| 0087 | 0.220 | 0.821 | 1.019 | 15.5 | 5.54 | 54,033 | 10 | 82.802 |
| 0088 | 0.299 | 0.837 | 1.015 | 6.9 | 11.22 | 109,650 | 10 | 19.242 |
| 0089 | 0.305 | 0.836 | 1.023 | 6.9 | 11.24 | 109,853 | 10 | 18.999 |
| 0090 | 0.301 | 0.834 | 1.019 | 11.6 | 7.28 | 71,121 | 10 | 64.032 |
| 0091 | 0.300 | 0.835 | 1.025 | 11.6 | 7.09 | 69,201 | 10 | 63.566 |

Continuation of the one-call WiT with the mixed objective lowers
patch FID from 1.6741 to 1.3240 in H3 and from 0.6241 to 0.5184 in
FLUX.2. Gains over 0032/33 include an additional hour of training,
the dataset change, the loss changes and a new learning rate schedule.
The native skip and extra readout features in 0086/87 further raise
PSNR by 0.008/0.067 dB with similar patch FID. Prefer these parents
for the next one-call experiment.

After adding a spatial path and training another hour, 0088/89 beat
0070/71 by 0.1265/0.0193 patch FID. The larger direct decoder changes
patch FID by −0.0076/+0.0056 at around 3× the latency of 0088/89.
Keep the smaller direct model for the fast option. The large gap
between one-call and direct on H3 makes a stronger one-call model a
better target for the next multimodel Medium comparison.

All eight training and benchmark jobs returned success. An edit
to the launcher while the terminal was open caused a quoting
error on shell exit after the Python driver closed. Kept the
terminal logs, verified all eight scores and restarted the dependent
inference jobs. No training or scoring was repeated for that recovery.

### Optimized replays · 12

Raw BF16 on Axis v1 1k at 1024². One call at unit noise for 0084–87. Direct for 0088–91. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0084 | 1.3240 | 35.745 | eager | 35.745 | 1.3242 | +0.0002 | 31.09 | 22.848 | 264 |
| 0085 | 0.5184 | 35.257 | eager | 35.257 | 0.5182 | -0.0002 | 36.01 | 22.488 | 264 |
| 0086 | 1.3162 | 34.196 | eager | 34.196 | 1.3179 | +0.0017 | 31.09 | 21.959 | 284 |
| 0087 | 0.5149 | 34.062 | eager | 34.062 | 0.5145 | -0.0004 | 36.08 | 21.900 | 284 |
| 0088 | 1.9215 | 7.782 | eager | 7.782 | 1.9204 | -0.0012 | 30.25 | 5.500 | 324 |
| 0089 | 0.5247 | 7.705 | eager | 7.705 | 0.5241 | -0.0005 | 36.01 | 5.472 | 324 |
| 0090 | 1.9139 | 22.479 | eager | 22.479 | 1.9136 | -0.0003 | 30.32 | 17.434 | 564 |
| 0091 | 0.5303 | 23.240 | eager | 23.240 | 0.5303 | +0.0001 | 36.04 | 18.217 | 564 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0084 | 1.3242 | 2.590 | 31.085 | 0.869 | 0.336 | 0.0600 | 0.723 | 0.960 | 0.954 |
| 0085 | 0.5182 | 0.997 | 36.010 | 0.932 | 0.311 | 0.1287 | 0.717 | 1.012 | 1.009 |
| 0086 | 1.3179 | 2.590 | 31.093 | 0.868 | 0.323 | 0.0606 | 0.722 | 0.960 | 0.954 |
| 0087 | 0.5145 | 0.993 | 36.077 | 0.933 | 0.323 | 0.1351 | 0.717 | 1.012 | 1.009 |
| 0088 | 1.9204 | 3.678 | 30.250 | 0.842 | 0.288 | 0.1636 | 0.719 | 1.009 | 0.999 |
| 0089 | 0.5241 | 1.086 | 36.014 | 0.929 | 0.282 | 0.1835 | 0.720 | 1.019 | 1.016 |
| 0090 | 1.9136 | 3.614 | 30.318 | 0.838 | 0.296 | 0.1643 | 0.715 | 1.010 | 1.001 |
| 0091 | 0.5303 | 1.097 | 36.038 | 0.928 | 0.295 | 0.1846 | 0.719 | 1.018 | 1.015 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0032 | 0084 | -0.3557 | 0.0205 | +0.051 | 0.003 | 80.7% |
| 0084 | 0086 | -0.0063 | 0.0023 | +0.008 | 0.000 | 85.4% |
| 0070 | 0088 | -0.1267 | 0.0095 | +0.139 | 0.003 | 98.3% |
| 0088 | 0090 | -0.0068 | 0.0085 | +0.068 | 0.001 | 97.9% |
| 0086 | 0090 | +0.5957 | 0.0356 | -0.776 | 0.015 | 1.4% |
| 0044 | 0090 | -0.0875 | 0.0160 | +0.377 | 0.005 | 100.0% |
| h3_stock | 0084 | -1.1447 | 0.0499 | +1.300 | 0.018 | 99.4% |
| h3_stock | 0086 | -1.1510 | 0.0502 | +1.308 | 0.018 | 99.5% |
| h3_stock | 0088 | -0.5486 | 0.0579 | +0.465 | 0.015 | 87.2% |
| h3_stock | 0090 | -0.5553 | 0.0566 | +0.533 | 0.015 | 90.0% |
| 0033 | 0085 | -0.1058 | 0.0074 | +0.208 | 0.005 | 99.7% |
| 0085 | 0087 | -0.0038 | 0.0013 | +0.067 | 0.001 | 93.9% |
| 0071 | 0089 | -0.0194 | 0.0022 | +0.154 | 0.005 | 97.0% |
| 0089 | 0091 | +0.0062 | 0.0024 | +0.024 | 0.003 | 77.5% |
| 0087 | 0091 | +0.0159 | 0.0047 | -0.039 | 0.008 | 49.9% |
| 0045 | 0091 | -0.0043 | 0.0040 | +0.383 | 0.008 | 99.4% |
| flux_stock | 0085 | -0.1958 | 0.0134 | -0.556 | 0.022 | 16.5% |
| flux_stock | 0087 | -0.1996 | 0.0133 | -0.489 | 0.022 | 19.3% |
| flux_stock | 0089 | -0.1899 | 0.0135 | -0.551 | 0.023 | 18.0% |
| flux_stock | 0091 | -0.1837 | 0.0135 | -0.528 | 0.023 | 17.9% |

One-call 0086/87 at 21.96/21.90 ms improves patch FID over stock
by 46.6%/27.9%. On H3 it improves PSNR on 99.5% of images,
on FLUX.2 only 19.3%. Both gains in patch FID are large relative
to the variation across images. Small differences between 0084/85
and 0086/87 need independent training seeds for confirmation.
For FLUX.2 also check the two-call tradeoff in PSNR to understand
how much of the loss relative to stock is recoverable by changing
the prediction stage.

### Diversity of independent samples

Same 32 separate 4KLSDB diagnostic inputs, BF16 on CPU, 256²
central crops, seed 81814, three draws, unit noise, no HFF.
Score the central 192². RMS in 0–255 units. Noise share is
between-draw variance divided by total squared error. Gradient share
is variance of horizontal increments divided by their second moment.
These statistics describe the sampling path on the diagnostic photos.

| Run | Weights | Calls | Error RMS | Noise RMS | Noise share | Gradient ratio | Gradient share |
|---|---|---:|---:|---:|---:|---:|---:|
| 0084 | model | 1 | 12.99 | 3.26 | 6.3% | 0.842 | 9.7% |
| 0085 | model | 1 | 7.07 | 0.67 | 0.9% | 0.927 | 0.3% |
| 0086 | model | 1 | 12.99 | 3.19 | 6.0% | 0.841 | 9.3% |
| 0087 | model | 1 | 6.99 | 0.67 | 0.9% | 0.928 | 0.3% |

Both FLUX.2 one-call models have little across-draw variance on
these 32 photo crops. Even a perfect average over independent draws
would recover just 0.9% of MSE on the crops. The H3 models retain
a larger randomized component in image gradients. Assess two calls
and the replacement WiT readout to try to improve the FLUX.2 result
without giving up the H3 patch FID gain.

## Round 13 · Preview capacity and cross-encoder flow

All eight mixed-size preflights passed. Train for 3600
seconds per GPU on the Round 8 mixture. Evaluate the raw BF16
checkpoint on all 1,000 Axis frames with seed 917, no HFF.
Every source is a frozen native mean. Only the two High runs
also read the paired frozen Ay target.

For Low use seed 82241 and the same fresh optimizer
schedule on all six arms. Peak LR 0.00016, 384
warmup steps, decay over the second half. Use VGG with Gram 0.6
at weight 0.25, its hinge generator at 0.01, a
shared 16-pixel shift range, DINOv2-S moments at
0.2 and a phase penalty at
1.0 inside the perceptual loss. On the main
photo stream use 4 crops of 512². Other
geometries use up to 1,048,576
supervised pixels. Keep the full-frame descriptor. Use direct
decoding. All fitted layers below use 512 screened training pairs.

* H3 0092 continues raw 0060, keeping the two residual blocks,
  5 × 5 stem and progressive upsampling. 0094 changes only the
  progressive tail, fitting one 4× projection in place of the last
  two 2× stages. 0096 starts from the same fit, widening the middle
  features from 64 to 96. The 32 added channels initially contribute
  zero to RGB. Compare 0094 against 0092 and 0096 against 0094.
* FLUX.2 0093 starts from raw 0065 at 4× and 0095 starts from raw
  0067 at 8×. Both lose their residual blocks and trunk convolution.
  Regress the first surviving projection against parent activations.
  0097 tests restoring one trunk convolution to 0095. It is fitted
  separately from 0067, including the original stem and 8× head.
* H3 0098 starts from the FLUX.2 base and FLUX.2 0099 from the H3
  base. Keep the velocity loss and batch sizes of 0052/53 with a
  newly fitted alignment and context input on the other predictor.
  Raise the LR from 5e−5 for the larger initialization error. Use
  seed 18617, LR 8e-05, warmup 256,
  pure noise probability 0.15, base photo
  batch 8 at 256² and a
  1,048,576-pixel cap. The RGB readout
  stays frozen. Use four calls at unit noise, shift 1.25, correction
  0.55 and Ay High. Track both the first stage and the later RGB
  tuning before judging transfer.

### Two-call confirmation · Round 12

Axis v1 1k, native means at 1024², no HFF. Raw BF16 optimized
graphs at unit noise, seed 917. Timed with an independent output.
All schedules were chosen before their full benchmark runs.
One call here uses the High predictor once with the High readout.

| Run | Calls | Shift | Correction | Patch FID | Whole | PSNR | Gradient | Bias | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0056 | 1 | 1.250 | 0.55 | 1.8193 | 4.3529 | 30.231 | 0.939 | 0.599 | 78.35 |
| 0056 | 2 | 1.250 | 0.55 | 1.3163 | 2.9950 | 30.726 | 0.908 | 0.454 | 94.92 |
| 0056 | 2 | 0.667 | 0.86 | 1.2872 | 2.8289 | 30.828 | 0.906 | 0.391 | 90.86 |
| 0056 | 4 | 1.250 | 0.55 | 1.2415 | 2.5868 | 31.036 | 0.886 | 0.283 | 129.91 |
| 0078 | 1 | 1.250 | 0.55 | 1.9924 | 5.3304 | 29.721 | 0.979 | 0.700 | 75.69 |
| 0078 | 2 | 1.250 | 0.55 | 1.3148 | 3.1190 | 30.562 | 0.925 | 0.646 | 91.52 |
| 0078 | 2 | 0.667 | 0.86 | 1.3112 | 2.9764 | 30.673 | 0.921 | 0.561 | 91.46 |
| 0078 | 2 | 0.667 | 0.77 | 1.2931 | 2.9218 | 30.712 | 0.922 | 0.551 | 92.40 |
| 0078 | 4 | 1.250 | 0.55 | 1.1607 | 2.5678 | 31.024 | 0.897 | 0.281 | 123.73 |
| 0057 | 1 | 1.250 | 0.55 | 0.5087 | 1.4688 | 35.683 | 0.932 | 0.686 | 77.64 |
| 0057 | 2 | 1.250 | 0.55 | 0.4661 | 1.0692 | 36.364 | 0.946 | 0.416 | 93.75 |
| 0057 | 2 | 0.667 | 0.86 | 0.4492 | 1.0131 | 36.429 | 0.945 | 0.370 | 91.27 |
| 0057 | 4 | 1.250 | 0.55 | 0.4378 | 0.9575 | 36.512 | 0.950 | 0.342 | 129.22 |
| 0079 | 1 | 1.250 | 0.55 | 0.5243 | 1.7336 | 35.127 | 0.937 | 0.983 | 75.07 |
| 0079 | 2 | 1.250 | 0.55 | 0.4398 | 1.0989 | 36.188 | 0.953 | 0.519 | 91.54 |
| 0079 | 2 | 0.667 | 0.86 | 0.4211 | 1.0273 | 36.317 | 0.952 | 0.422 | 96.25 |
| 0079 | 2 | 0.667 | 0.77 | 0.4197 | 1.0141 | 36.340 | 0.951 | 0.426 | 98.27 |
| 0079 | 4 | 1.250 | 0.55 | 0.4044 | 0.9319 | 36.502 | 0.956 | 0.327 | 123.15 |

Paired image differences, fixed seed and weights. The unlabeled
schedules use four calls. The 2× label on its own uses the
original schedule. A correction value means the training fit,
with shift 2/3.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0056 2× | 0056 2× 0.86 | -0.0290 | 0.0080 | +0.102 | 0.002 | 97.7% |
| 0056 | 0056 2× | +0.0748 | 0.0113 | -0.310 | 0.005 | 0.2% |
| 0056 | 0056 2× 0.86 | +0.0458 | 0.0133 | -0.208 | 0.004 | 0.3% |
| 0078 | 0078 2× 0.86 | +0.1505 | 0.0157 | -0.351 | 0.006 | 0.0% |
| 0056 | 0078 | -0.0808 | 0.0076 | -0.013 | 0.001 | 30.7% |
| 0056 2× 0.86 | 0078 2× 0.86 | +0.0240 | 0.0086 | -0.156 | 0.003 | 0.3% |
| 0078 eager | 0078 | +0.0006 | 0.0042 | +0.002 | 0.001 | 69.8% |
| 0056 1× | 0078 1× | +0.1731 | 0.0230 | -0.511 | 0.007 | 0.0% |
| 0078 | 0078 1× | +0.8317 | 0.0358 | -1.303 | 0.019 | 0.0% |
| 0078 | 0078 2× 0.77 | +0.1324 | 0.0149 | -0.312 | 0.006 | 0.1% |
| 0078 2× | 0078 2× 0.77 | -0.0217 | 0.0080 | +0.150 | 0.003 | 98.6% |
| 0078 2× 0.86 | 0078 2× 0.77 | -0.0181 | 0.0019 | +0.039 | 0.001 | 99.8% |
| 0078 2× | 0078 2× 0.86 | -0.0035 | 0.0090 | +0.111 | 0.003 | 95.1% |
| 0057 2× | 0057 2× 0.86 | -0.0168 | 0.0032 | +0.065 | 0.003 | 88.2% |
| 0057 | 0057 2× | +0.0282 | 0.0039 | -0.147 | 0.007 | 12.6% |
| 0057 | 0057 2× 0.86 | +0.0114 | 0.0016 | -0.082 | 0.004 | 17.5% |
| 0079 | 0079 2× 0.86 | +0.0167 | 0.0020 | -0.185 | 0.007 | 5.9% |
| 0057 | 0079 | -0.0334 | 0.0032 | -0.009 | 0.002 | 44.1% |
| 0057 2× 0.86 | 0079 2× 0.86 | -0.0281 | 0.0034 | -0.112 | 0.004 | 10.5% |
| 0079 eager | 0079 | -0.0002 | 0.0009 | -0.000 | 0.001 | 55.3% |
| 0057 1× | 0079 1× | +0.0157 | 0.0039 | -0.557 | 0.010 | 0.3% |
| 0079 | 0079 1× | +0.1199 | 0.0085 | -1.376 | 0.029 | 0.2% |
| 0079 | 0079 2× 0.77 | +0.0152 | 0.0020 | -0.163 | 0.007 | 9.9% |
| 0079 2× | 0079 2× 0.77 | -0.0201 | 0.0028 | +0.152 | 0.004 | 98.5% |
| 0079 2× 0.86 | 0079 2× 0.77 | -0.0014 | 0.0005 | +0.023 | 0.001 | 91.2% |
| 0079 2× | 0079 2× 0.86 | -0.0187 | 0.0030 | +0.129 | 0.004 | 95.2% |

On 0078/79, changing shift and correction at two calls to
2/3 and 0.77 improves PSNR on 98.6%/98.5% of the images. It
improves patch FID by 0.0217/0.0201 and reduces whole-image FID
by 0.197/0.085. The cost of shortening the sampler is larger
on H3. A single call on the weights tuned for four calls loses
1.30/1.38 dB. H3 0078 also loses 0.8317 patch FID. Continue
tuning the same weights with the two-call path, keeping the
same correction for both encoders, and compare with a continuation
of the four-call path from the same checkpoint.

### Low graph microbenchmarks · Round 12

Training means only. One RTX 5090 per model, no HFF, direct BF16,
37 inputs at 1024². Each entry is a median of block medians in
microseconds. Thirteen shuffled blocks compare cloning the captured
RGB tensor with creating an independent RGB tensor during the final
rearrangement (1,024 elements per block). Nine shuffled blocks
compare the optimized graph input with computing the projection,
SiLU and partial sums while transposing to channels-last, then
reducing and applying the two descriptor layers. Use 16 sites per
block and retain BF16 rounding before the bias. Shortened controls
use a fitted projection after removing the trunk. Their weights
have no additional training. RMS and maximum compare the two
input implementations on floating RGB in byte levels.

| Run | Trunk | Clone | Own RGB | Prior | Fused input | Δ µs | RMS | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0060 | full | 433.67 | 431.70 | 433.09 | 415.39 | -17.70 | 0.00000 | 0.000 |
| 0060 | shortened | 272.26 | 270.64 | 272.58 | 254.57 | -18.01 | 0.00000 | 0.000 |
| 0064 | full | 346.81 | 344.90 | 344.51 | 325.66 | -18.85 | 0.00000 | 0.000 |
| 0064 | shortened | 185.57 | 183.04 | 183.66 | 163.96 | -19.70 | 0.00000 | 0.000 |
| 0065 | full | 353.41 | 351.97 | 353.58 | 331.76 | -21.82 | 0.00000 | 0.000 |
| 0065 | shortened | 191.52 | 189.85 | 192.94 | 169.33 | -23.61 | 0.00000 | 0.000 |
| 0067 | full | 316.11 | 314.59 | 316.11 | 293.09 | -23.02 | 0.00915 | 0.996 |
| 0067 | shortened | 152.08 | 150.39 | 151.93 | 128.61 | -23.32 | 0.00129 | 0.996 |

Changing RGB ownership saved at most 3 µs and added an ungraphed
kernel. Keep the current clone. The input change saved 17.7–23.6 µs
and retained whole-frame conditioning. Six of the eight cases had
identical pixels on these samples. The remaining two had maximum
absolute error less than one byte level. Validate the input change
on Axis as a separate variant.

### Shrinking the conditioning frame

[Context probe](../../scripts/analysis/ar12_taiga/ablate_context.py).
Run the same 128 4KLSDB diagnostic pictures as the earlier descriptor
test. This uses the separate photo tail. It is independent of Axis
and of the final 1,000-photo check. Use raw BF16 on CPU, no HFF.
Hold both the local path and initial noise fixed. Decode the central
256² using context computed from the full 1024² image, its central
512² or its central 256². Score the central 192² to avoid the outer
rows. Clamp to floating unit RGB. The delta and SE are paired dB
against full context. Color is absolute mean signed channel error
averaged over channels and pictures in byte levels. RMS change is
in byte levels between unclipped outputs. 'Worse' compares PSNR
after replacing both context paths if present. Initial noise has
unit scale and seed 81814 where used. This tests the extent of the
context features, holding the border around the RGB readout fixed.

| Run | Source | Calls | Full dB | Δ 512 | SE | Δ 256 | SE | Worse 256 | Color full | Color 256 | RMS change |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0060 | h3 | 0 | 28.220 | +0.026 | 0.009 | +0.031 | 0.017 | 40.6% | 0.70 | 0.65 | 1.25 |
| 0067 | flux | 0 | 29.674 | -3.374 | 0.285 | -5.499 | 0.323 | 100.0% | 0.72 | 10.96 | 16.73 |
| 0070 | h3 | 0 | 29.691 | +0.011 | 0.004 | +0.009 | 0.005 | 46.9% | 0.46 | 0.44 | 1.07 |
| 0071 | flux | 0 | 35.083 | -6.508 | 0.376 | -9.702 | 0.390 | 100.0% | 0.40 | 10.93 | 16.44 |
| 0078 | h3 | 4 | 30.452 | -0.009 | 0.004 | -0.321 | 0.025 | 100.0% | 0.45 | 0.48 | 3.18 |
| 0079 | flux | 4 | 35.683 | -6.776 | 0.383 | -9.901 | 0.403 | 100.0% | 0.44 | 10.45 | 15.75 |
| 0086 | h3 | 1 | 30.568 | +0.008 | 0.002 | -0.131 | 0.010 | 92.2% | 0.45 | 0.46 | 2.17 |
| 0087 | flux | 1 | 35.222 | -6.421 | 0.383 | -9.452 | 0.399 | 100.0% | 0.40 | 10.41 | 15.59 |
| 0088 | h3 | 0 | 29.808 | +0.004 | 0.009 | -0.017 | 0.007 | 58.6% | 0.45 | 0.42 | 1.45 |
| 0089 | flux | 0 | 35.212 | -6.631 | 0.381 | -9.798 | 0.394 | 100.0% | 0.35 | 10.84 | 16.32 |
| 0090 | h3 | 0 | 29.876 | +0.010 | 0.004 | -0.019 | 0.007 | 57.8% | 0.44 | 0.43 | 1.40 |
| 0091 | flux | 0 | 35.241 | -6.637 | 0.380 | -9.819 | 0.394 | 100.0% | 0.37 | 10.84 | 16.38 |

For the two spatial WiT sizes, restrict the descriptor only or the
stride-16 features only, retaining the other path unchanged. In a
third test replace the full stride-16 field with its channel means,
broadcast spatially. The latter removes local detail while retaining
global features. The two paths can interact, so their effects need
not add up.

| Run | Affine 256 | SE | Spatial 256 | SE | Spatial mean | SE |
|---|---|---:|---:|---:|---:|---:|
| 0088 | +0.004 | 0.006 | -0.022 | 0.005 | -0.436 | 0.028 |
| 0089 | -9.148 | 0.386 | -0.821 | 0.088 | -0.545 | 0.055 |
| 0090 | -0.004 | 0.007 | -0.019 | 0.005 | -0.420 | 0.028 |
| 0091 | -9.217 | 0.387 | -0.731 | 0.083 | -0.527 | 0.054 |

The smallest context hurt all 128 pictures in each FLUX.2 experiment.
The color bias increased to 10.4–11.0 levels. For 0089, changing just
the pooled descriptor costs 9.15 dB. The spatial field also matters
on both sources. Eliminating spatial variation there costs 0.436 dB
on 0088 and 0.545 on 0089. The global affine is particularly important
for FLUX.2. On H3 a 512² conditioning region already covers most
of the useful context in these models. Keep the full context to use
the same inference design on both.

### Testing a discrete channel budget

[Channel equations](../../scripts/analysis/ar12_taiga/check_channels.py)
and [trained fits](../../scripts/analysis/ar12_taiga/fit_channels.py).
For a toy problem with one exact dependence among eight channels,
all seven greedy decisions, projection weights and predicted costs
agree with independent constrained least squares for every candidate
at each elimination. Twenty small H3 and FLUX.2 layouts passed
gradient and tiled checks. Fit each trained network on 512 screened
training means, measuring the resulting change from the original
on 64 disjoint training rows, 256² crops. Raw FP32 direct, whole
context, no HFF. RGB RMS in byte levels. A change of zero corresponds
to the unpruned parent. Sites count sampled 3×3 neighborhoods.

| Parent | Stage | Channels | Keep | Sites | RGB RMS |
|---|---|---:|---:|---:|---:|
| 0060 | middle | 64 | 48 | 86,528 | 4.085 |
| 0060 | middle | 64 | 32 | 86,528 | 5.624 |
| 0060 | fine | 32 | 24 | 73,728 | 0.701 |
| 0060 | fine | 32 | 16 | 73,728 | 3.859 |
| 0064 | middle | 64 | 48 | 86,528 | 1.534 |
| 0064 | middle | 64 | 32 | 86,528 | 4.092 |
| 0065 | middle | 64 | 48 | 86,528 | 1.498 |
| 0065 | middle | 64 | 32 | 86,528 | 3.591 |

All parameters have finite gradients. Maximum absolute tile
difference across these eight fits was 1.20e−6 in unit RGB with
128-pixel cores. The fine stage of 0060 permits a 25% reduction
with a 0.70-level change, but reducing the middle by the same
fraction costs 4.09. Check actual GPU latency before choosing
which layer to change. The portable narrowing command also
round-tripped both fine widths on a 64-pair H3 smoke checkpoint
test with 16 disjoint checks.

### How many calls need gradients?

[Gradient probe](../../scripts/analysis/ar12_taiga/flow_gradients.py)
on 16 screened training crops, 256², batches of two, start row
404, paired unit noise seed 32095, no HFF. Raw BF16 on CPU, four
calls, shift 1.25, correction 0.55. Keep forward computations
identical. The proxy image loss is 0.65 L1 and 0.25 VGG with
Gram 0.6. It omits critics, jitter and the running distribution
term. Apply its derivative at the input to the RGB readout
through the last one, two, three or all four calls.

Concatenate gradients of six weights across all batches. Use
the input projection, time projection, attention output at
the first, middle and last block and final output projection.
Measure the gradient of the shared conditioning map separately.
Columns compare shortened backpropagation with the four-call
gradient. The norm ratio is the shortened length divided by
the full length. All cosines and norm ratios equal one for four.

| Run | Calls with gradients | Weight cosine | Norm ratio | Time cosine | Conditioning cosine | Norm ratio |
|---|---:|---:|---:|---:|---:|---:|
| 0056 | 1 | 0.8924 | 0.7445 | 0.8159 | 0.8685 | 1.0255 |
| 0056 | 2 | 0.9776 | 0.7984 | 0.9057 | 0.9783 | 0.7970 |
| 0056 | 3 | 0.9974 | 0.9617 | 0.9903 | 0.9977 | 0.9916 |
| 0057 | 1 | 0.8891 | 0.6338 | 0.7539 | 0.9131 | 1.3624 |
| 0057 | 2 | 0.9829 | 0.7644 | 0.8853 | 0.9832 | 0.7637 |
| 0057 | 3 | 0.9982 | 0.9565 | 0.9838 | 0.9978 | 1.0145 |
| 0078 | 1 | 0.9030 | 0.8145 | 0.8172 | 0.8730 | 1.1090 |
| 0078 | 2 | 0.9800 | 0.8226 | 0.9076 | 0.9726 | 0.7956 |
| 0078 | 3 | 0.9977 | 0.9720 | 0.9916 | 0.9976 | 1.0030 |
| 0079 | 1 | 0.9022 | 0.7014 | 0.8202 | 0.9151 | 1.4565 |
| 0079 | 2 | 0.9865 | 0.7950 | 0.9170 | 0.9783 | 0.7416 |
| 0079 | 3 | 0.9987 | 0.9687 | 0.9884 | 0.9978 | 1.0285 |
| 0082 | 1 | 0.8034 | 0.5572 | 0.6880 | 0.8141 | 0.9971 |
| 0082 | 2 | 0.9396 | 0.6856 | 0.8746 | 0.9560 | 0.7545 |
| 0082 | 3 | 0.9854 | 0.9018 | 0.9712 | 0.9912 | 0.9647 |
| 0083 | 1 | 0.8693 | 0.5748 | 0.7139 | 0.8972 | 1.3696 |
| 0083 | 2 | 0.9797 | 0.7372 | 0.9025 | 0.9773 | 0.7426 |
| 0083 | 3 | 0.9973 | 0.9517 | 0.9855 | 0.9971 | 1.0166 |

The final two calls give weight gradient cosine of 0.940–0.986
instead of 0.803–0.903 with one. The time projection benefits
on both sizes. Shared conditioning gradients shrink to 74–80%
of the full norm at two calls. Compare two against one at
equal time on the smaller predictor. These calculations do
not establish that an optimizer takes a better step.

### Package compatibility check

Trial exports of 0086–89 reproduced their respective research
models on nonsquare codes. Native encoding with a frozen encoder
and a standalone decoder agreed with the combined wrapper on
both 160×224 and 336×272 images on CPU. All four exports use
the same source normalization as the initial decoder. The wrapper
does not load the original RGB decoder for inference.

### Does better patch FID imply a better match on each image?

The viewer groups paired comparisons by ground truth image content.
See the [stratification](../../scripts/analysis/ar12_taiga/stratify.py).
Axis v1 1k 1024², native means, seed 917, no HFF. Use optimized
graphs for all Taiga runs. Compare to the stock model for each
encoder. Runs 0078/79 use four calls, shift 1.25 and correction
0.55. Runs 0086/87 use one call. Both receive unit noise.
Runs 0088/89 are deterministic.

Sort all 1,000 images by mean absolute luminance change between
adjacent pixels in both directions in the original image. Use five
equal-sized groups, with no model input to the ordering. Here are
the two extremes, each 200 images, and the full set. PSNR is
the mean dB change from stock. Distance is Euclidean distance
to the corresponding Inception feature vector for the **same
patch**. Compare the mean of these distances to stock. Smaller
ratios are better. The right column counts images closer to
their original under this paired metric. Full-set patch FID
is the distributional score in the left column.

| Model | Patch FID | Group | Δ PSNR | PSNR wins | Distance ratio | Distance wins |
|---|---:|---|---:|---:|---:|---:|
| h3 stock | 2.4689 | all | 0 | — | 1 | — |
| 0078 | 1.1607 | all | +1.239 | 98.6% | 0.780 | 99.7% |
| 0078 |  | soft | +1.816 | 100.0% | 0.737 | 99.5% |
| 0078 |  | strong edges | +0.950 | 96.0% | 0.814 | 99.0% |
| 0086 | 1.3179 | all | +1.308 | 99.5% | 0.807 | 99.7% |
| 0086 |  | soft | +1.864 | 100.0% | 0.768 | 100.0% |
| 0086 |  | strong edges | +1.059 | 99.0% | 0.837 | 99.0% |
| 0088 | 1.9204 | all | +0.465 | 87.2% | 0.938 | 78.8% |
| 0088 |  | soft | +0.697 | 94.5% | 0.897 | 90.5% |
| 0088 |  | strong edges | +0.522 | 90.0% | 0.964 | 62.5% |
| flux stock | 0.7140 | all | 0 | — | 1 | — |
| 0079 | 0.4044 | all | -0.063 | 37.8% | 0.921 | 77.2% |
| 0079 |  | soft | +0.055 | 46.5% | 0.809 | 97.0% |
| 0079 |  | strong edges | -0.128 | 29.5% | 0.991 | 55.5% |
| 0087 | 0.5145 | all | -0.489 | 19.3% | 1.015 | 40.0% |
| 0087 |  | soft | -0.064 | 41.5% | 0.904 | 77.5% |
| 0087 |  | strong edges | -0.686 | 10.5% | 1.081 | 10.5% |
| 0089 | 0.5241 | all | -0.551 | 18.0% | 1.042 | 31.8% |
| 0089 |  | soft | -0.193 | 36.5% | 0.954 | 61.0% |
| 0089 |  | strong edges | -0.663 | 13.0% | 1.091 | 12.0% |

H3 0086 improves both measures of paired quality in every group.
On FLUX.2 0087 has much lower patch FID than stock, yet average
patch distance to the original across the same images increases
by 1.5%. In the most textured group it increases by 8.1%. The
four-call 0079 keeps this ratio at 0.991 in the same group.
Use the two-call WiT check to quantify the trade between keeping
a short latency and preserving the correspondence on FLUX.2.
The feature distances depend on Inception and cannot stand in
for a human preference score.

Of the first 98 paired checks, 92 retain enough information for
these groups. The six comparisons with early candidates 0008,
0009, 0012 or 0013 lack ordered edge statistics. The distribution
and PSNR results stay available for all checks. The viewer uses
the new tables on supported rows. The plot zoom preserves the
full filtered frontier line and the same panel summaries.

## Round 14 · Image tuning after transfer, context and a shorter sampler

All eight preflights passed. Unit initial noise, clean means,
no HFF and seed 917 for Axis v1 1k. Same mixed-source sampler
as Round 8. Four calls with shift 1.25 and correction 0.55
except where specified. Backpropagate through the final call,
its conditioning and the RGB readout. Freeze posterior alignment.

* 0100/01 start at 0098/99 after an hour matching velocity.
  Train the decoder for 3600 seconds, base photo
  batch 8 of 256², up to
  524,288 supervised pixels. Use
  seed 18617, LR 6e-06 and the loss from
  0056/57. Those matched-source controls began from released
  translators. This tests transfer with its additional stage,
  with unequal total time.
* 0102/03 continue raw 0078/0079 for 3600
  seconds. Seed 63517, LR 3e-06, base photo
  batch 4 of 256² and at most
  262,144 supervised pixels.
  Use L1 at 0.65, VGG at 0.25
  with Gram at 0.6, DINOv2-S moments at
  0.2, feature critics at
  0.01 and the extra DINOv2-S critic
  at 0.0035.
  Use the same shifts of span 16.
* 0104/05 share initial states and settings with 0102/03. Pass
  64 additional pixels of real context
  to every side of the local predictor and RGB layers where
  available. Keep the supervised region in the same position
  and preserve the true image boundaries. Measure throughput.
* 0106/07 start from the same pair as 0102/03 and instead use
  two steps with shift 0.66666667 and correction
  0.77 in training and sampling.
  The learning schedule uses wall time. The shorter sampler
  can process more crops.

All models use 256 warmup steps and decay over the
final half of the clock. [Timed snapshots](long_v1.py) in
0102–0107 save model and EMA at 30
minutes as well as at the end of training.

### Round 13 results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0092](runs/run_0092.py) | h3 | 0060 | Progressive continuation | 4.2504 | 6.350 | 28.84 | 0.46 | 0.752 | 0.885 | 62,400 |
| [0093](runs/run_0093.py) | flux | 0065 | 4× · no trunk | 8.9123 | 14.825 | 28.95 | 0.77 | 0.723 | 0.479 | 64,208 |
| [0094](runs/run_0094.py) | h3 | 0092 | 4× from Ay compact | 4.8613 | 6.776 | 28.58 | 0.49 | 0.726 | 0.742 | 63,752 |
| [0095](runs/run_0095.py) | flux | 0067 | 8× · no trunk | 23.6021 | 34.400 | 26.02 | 1.14 | 0.616 | 0.399 | 65,576 |
| [0096](runs/run_0096.py) | h3 | 0094 | 4× wider middle | 4.8276 | 6.756 | 28.59 | 0.50 | 0.731 | 0.802 | 63,064 |
| [0097](runs/run_0097.py) | flux | 0095 | 8× · one trunk conv | 9.7957 | 14.563 | 28.52 | 0.74 | 0.677 | 0.423 | 64,680 |
| [0098](runs/run_0098.py) | h3 | 0052 | Transfer from FLUX.2 | 2.0931 | 4.419 | 29.20 | 0.32 | 0.936 | 197.791 | 43,632 |
| [0099](runs/run_0099.py) | flux | 0053 | Transfer from H3 | 0.6384 | 1.645 | 35.10 | 0.50 | 0.957 | 210.062 | 41,800 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0092 | 0.719 | 0.818 | 1.028 | 4.4 | 15.80 | 154,016 | 10 | 1.520 |
| 0093 | 1.054 | 0.875 | 1.122 | 4.3 | 16.26 | 158,509 | 10 | 0.475 |
| 0094 | 0.763 | 0.828 | 1.072 | 4.4 | 16.15 | 157,370 | 10 | 1.471 |
| 0095 | 1.427 | 1.068 | 1.254 | 4.3 | 16.60 | 161,827 | 10 | 0.374 |
| 0096 | 0.739 | 0.824 | 1.073 | 4.4 | 15.97 | 155,649 | 10 | 1.632 |
| 0097 | 1.494 | 0.888 | 1.144 | 4.3 | 16.38 | 159,667 | 10 | 0.521 |
| 0098 | 0.118 | 0.803 | 0.996 | 11.7 | 9.08 | 170,097 | 10 | 152.747 |
| 0099 | 0.054 | 0.797 | 0.994 | 11.7 | 8.70 | 162,900 | 10 | 153.028 |


### Optimized replays · 13

Raw BF16 on Axis v1 1k at 1024². Deterministic direct models with the pointwise fusion and the original context projection. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0092 | 4.2504 | 0.885 | eager | 0.885 | 4.2499 | -0.0005 | 28.84 | 0.440 | 64 |
| 0093 | 8.9123 | 0.479 | eager | 0.479 | 8.9124 | +0.0001 | 28.95 | 0.194 | 44 |
| 0094 | 4.8613 | 0.742 | eager | 0.742 | 4.8606 | -0.0007 | 28.58 | 0.365 | 44 |
| 0095 | 23.6021 | 0.399 | eager | 0.399 | 23.6023 | +0.0002 | 26.02 | 0.161 | 44 |
| 0096 | 4.8276 | 0.802 | eager | 0.802 | 4.8276 | -0.0000 | 28.59 | 0.413 | 44 |
| 0097 | 9.7957 | 0.423 | eager | 0.423 | 9.7958 | +0.0001 | 28.52 | 0.194 | 44 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0092 | 4.2499 | 6.352 | 28.845 | 0.752 | 0.462 | 1.0623 | 0.731 | 0.999 | 0.990 |
| 0093 | 8.9124 | 14.823 | 28.949 | 0.723 | 0.773 | 1.4548 | 0.800 | 1.113 | 1.103 |
| 0094 | 4.8606 | 6.776 | 28.584 | 0.726 | 0.492 | 1.1128 | 0.734 | 1.036 | 1.027 |
| 0095 | 23.6023 | 34.387 | 26.023 | 0.616 | 1.139 | 1.8421 | 1.056 | 1.257 | 1.240 |
| 0096 | 4.8276 | 6.757 | 28.592 | 0.731 | 0.495 | 1.1061 | 0.732 | 1.039 | 1.030 |
| 0097 | 9.7958 | 14.561 | 28.519 | 0.677 | 0.743 | 1.9462 | 0.807 | 1.148 | 1.135 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0060 | 0092 | -0.6871 | 0.0345 | +0.317 | 0.004 | 99.8% |
| 0092 | 0094 | +0.6107 | 0.0411 | -0.260 | 0.006 | 0.9% |
| 0094 | 0096 | -0.0331 | 0.0129 | +0.008 | 0.001 | 64.7% |
| 0092 | 0096 | +0.5777 | 0.0447 | -0.253 | 0.005 | 1.2% |
| h3_stock | 0092 | +1.7810 | 0.1195 | -0.940 | 0.029 | 14.3% |
| h3_stock | 0094 | +2.3917 | 0.1369 | -1.201 | 0.033 | 10.3% |
| h3_stock | 0096 | +2.3587 | 0.1378 | -1.193 | 0.033 | 10.4% |
| 0065 | 0093 | +6.6082 | 0.2142 | -2.401 | 0.047 | 0.0% |
| 0067 | 0095 | +19.6084 | 0.3915 | -4.143 | 0.067 | 0.1% |
| 0095 | 0097 | -13.8064 | 0.2670 | +2.496 | 0.036 | 100.0% |
| 0067 | 0097 | +5.8020 | 0.1737 | -1.647 | 0.034 | 0.4% |
| 0093 | 0097 | +0.8834 | 0.1098 | -0.430 | 0.016 | 16.5% |
| flux_stock | 0093 | +8.1983 | 0.2242 | -7.616 | 0.077 | 0.0% |
| flux_stock | 0095 | +22.8882 | 0.4245 | -10.542 | 0.097 | 0.0% |
| flux_stock | 0097 | +9.0818 | 0.2192 | -8.047 | 0.078 | 0.0% |

The H3 progressive model 0092 gains 0.317 dB on average and
reduces patch FID from 4.9370 to 4.2499 at essentially the same
latency. Replacing the last two stages with a single 4× projection
in 0094 brings it to 0.3654 ms, 17% shorter than the previous
qualifying time, with patch FID 4.8606. 0096 adds 32 intermediate
channels and buys only 0.033 patch FID and 0.008 dB for 13%
more time. Keep 0094 as the new speed control and 0092 as
the candidate with room for more compression.

None of the three reduced FLUX.2 decoders meet the target.
Dropping the whole residual stack and trunk from 0065 raises
patch FID from 2.3041 to 8.9124. On the 8× version, removing
only the two residual blocks is already too much. Removing
the trunk convolution too pushes patch FID from 9.7958 to
23.6023. Keep 0067 for now. Test keeping a residual block
or narrowing the intermediate channels of both branches.

### Velocity stage on a different encoder

Both controls and candidates train on mixed-scale images for
60 minutes, with the frozen Ay decoder for evaluation. Compare
the raw BF16 models on all 1,000 Axis v1 1k inputs at 1024²,
four calls, shift 1.25, correction 0.55, unit noise, seed 917,
no HFF. Each Δ is from a same-source initialization to the
opposite-source initialization, which also used a higher LR.

| Reference | Candidate | Patch FID | Δ | FID | Δ | PSNR | Δ | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0052 | 0098 | 2.0931 | +0.5461 | 4.419 | +1.366 | 29.201 | -0.791 | 197.79 |
| 0053 | 0099 | 0.6384 | +0.1172 | 1.645 | +0.594 | 35.104 | -0.829 | 210.06 |

Both transferred models already beat native patch FID, 2.4689
on H3 and 0.7140 on FLUX.2. They still trail an equal hour of
tuning an existing translator by 0.546 and 0.117 respectively.
The matched controls have the benefit of source-specific
pretraining. 0100/01 test whether another hour of RGB training
can reduce the gap.

### Noise replays on the token critic models

All Axis examples, optimized captured graphs with BF16 and the same
four-call High sampler. Compare the deployment package to the raw
checkpoint at seed 917. Same weights and coefficient settings.
A paired SE uses images as sampling units.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0078 | 0078 6129 | -0.0006 | 0.0059 | -0.000 | 0.001 | 47.3% |
| 0078 | 0078 9337 | +0.0008 | 0.0057 | -0.000 | 0.001 | 47.2% |
| 0079 | 0079 6129 | +0.0015 | 0.0011 | +0.001 | 0.001 | 50.9% |
| 0079 | 0079 9337 | +0.0010 | 0.0012 | +0.001 | 0.001 | 49.6% |

At seeds 917, 6129 and 9337 the scores are 1.1607, 1.1601
and 1.1615 for H3 and 0.4044, 0.4060 and 0.4055 for FLUX.2.
Changing the reconstruction noise has little aggregate effect
relative to the observed improvements from 0056/57 to 0078/79.
This is conditional on the trained weights. It does not estimate
sensitivity to the training seed.

All eight primary jobs and the six preview replays completed.
The four additional High validations use the package export
path. The large models passed the CUDA equivalence checks, and
the portable adaptation code passed velocity and width-growth
smokes on the two native layouts.

### Using a trained decoder as the donor

The [new transfer](../../scripts/pipelines/taiga/transfer.py)
consumes a packaged Taiga decoder and paired normalized native
means from the two encoders. Fit the two input convolutions on
the first 512 4KLSDB training images, all present in the screened
index. Evaluate both mappings on the next 64 images. One fits
the donor's own stride-eight baseline in its standardized
coordinates. The other fits the output of the donor's first
stride-16 context convolution. Preserve the sampler scales, all
other predictor weights and the RGB readout. This route needs
neither raw Ay targets nor a translator checkpoint. The other
training and evaluation routes still use their original data.

| New source | Donor | Baseline R² | Context R² | Baseline RMS | Context RMS |
|---|---|---:|---:|---:|---:|
| H3 | FLUX.2 0079 | 0.40948 | 0.59182 | 0.68015 | 2.28921 |
| FLUX.2 | H3 0078 | 0.70357 | 0.69258 | 0.33774 | 0.33998 |

RMS values are in donor feature units. The models use different
feature scales. The two-way synthetic test recovered known
linear projections with R² above 0.99999 and passed tiled,
gradient and serialization checks. A dry build of both new
training runs recovered all 528 tensors and the trainable masks
from their respective portable initializations. Local image
loss reached every trainable parameter.

The [same crop diagnostic](../../scripts/analysis/ar12_taiga/check_high_transfer.py)
uses 32 separate 4KLSDB images and fixed seed 81814, central
192² of a 256² reconstruction, raw BF16 on CPU, no HFF. All rows
use four calls, unit noise, shift 1.25 and correction 0.55 with
a High RGB readout. These are initializations before any training
on the new encoder. The Steppe transfer fits its linear baseline
against aligned Ay codes. Both initializations need further work.

| Source | Start | PSNR dB | Gradient ratio |
|---|---|---:|---:|
| H3 | H3 Steppe base | 29.872 | 0.946 |
| H3 | FLUX.2 Steppe base + Ay | 18.378 | 1.000 |
| H3 | FLUX.2 Taiga 0079 | 21.962 | 0.610 |
| FLUX.2 | FLUX.2 Steppe base | 34.965 | 0.977 |
| FLUX.2 | H3 Steppe base + Ay | 23.618 | 1.050 |
| FLUX.2 | H3 Taiga 0078 | 22.169 | 0.869 |

Compare after an hour of RGB adaptation against the earlier
cross-encoder route and the matched translator. Count donor
training separately from the new encoder's adaptation clock.

### Preserve the last training time when changing call count

Compare on 32 central training crops with the exact images and
noise used for the schedule fit, seed 14173, raw BF16, no HFF.
Keep the 64-pixel border and score the central 256². Use four
calls with shift 1.25, correction 0.55 and unit noise as the
reference. At N calls and shift S, the last nonzero model
time is S / (N − 1 + S). The aligned schedule sets
S = 1.25 (N − 1) / 3 to keep the original last time 5/17.
Hold the correction fixed. RGB RMS is in byte levels against
the four-call samples. Compare PSNR and VGG LPIPS to true RGB.
The Δ columns compare aligned with original shift at the
**same** call count, with one image-level paired standard error.
This training diagnostic does not measure patch FID.

| Run | Calls | Shift | PSNR | Δ dB | SE | LPIPS | Δ LPIPS | SE | Gradient | RGB RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0056 | 4 | 1.2500 | 30.728 | +0.000 | 0.000 | 0.11722 | +0.00000 | 0.00000 | 0.909 | 0.000 |
| 0056 | 3 | 0.8333 | 30.739 | +0.130 | 0.010 | 0.11666 | -0.00156 | 0.00011 | 0.910 | 0.817 |
| 0056 | 5 | 1.6667 | 30.719 | +0.139 | 0.010 | 0.11746 | -0.00255 | 0.00016 | 0.908 | 0.528 |
| 0056 | 6 | 2.0833 | 30.713 | +0.195 | 0.011 | 0.11755 | -0.00365 | 0.00022 | 0.908 | 0.590 |
| 0056 | 8 | 2.9167 | 30.708 | +0.189 | 0.013 | 0.11764 | -0.00337 | 0.00023 | 0.906 | 0.697 |
| 0057 | 4 | 1.2500 | 35.072 | +0.000 | 0.000 | 0.03875 | +0.00000 | 0.00000 | 0.942 | 0.000 |
| 0057 | 3 | 0.8333 | 35.080 | +0.018 | 0.015 | 0.03867 | -0.00011 | 0.00005 | 0.941 | 0.349 |
| 0057 | 5 | 1.6667 | 35.066 | +0.056 | 0.025 | 0.03881 | -0.00009 | 0.00005 | 0.941 | 0.318 |
| 0057 | 6 | 2.0833 | 35.058 | +0.101 | 0.036 | 0.03882 | -0.00029 | 0.00007 | 0.943 | 0.330 |
| 0057 | 8 | 2.9167 | 35.058 | +0.143 | 0.042 | 0.03887 | -0.00051 | 0.00008 | 0.942 | 0.355 |
| 0078 | 4 | 1.2500 | 30.698 | +0.000 | 0.000 | 0.11651 | +0.00000 | 0.00000 | 0.923 | 0.000 |
| 0078 | 3 | 0.8333 | 30.698 | +0.179 | 0.015 | 0.11606 | -0.00210 | 0.00014 | 0.925 | 0.892 |
| 0078 | 5 | 1.6667 | 30.693 | +0.178 | 0.011 | 0.11659 | -0.00275 | 0.00017 | 0.922 | 0.613 |
| 0078 | 6 | 2.0833 | 30.690 | +0.251 | 0.016 | 0.11665 | -0.00408 | 0.00021 | 0.923 | 0.687 |
| 0078 | 8 | 2.9167 | 30.680 | +0.250 | 0.019 | 0.11689 | -0.00356 | 0.00024 | 0.920 | 0.828 |
| 0079 | 4 | 1.2500 | 35.096 | +0.000 | 0.000 | 0.03828 | +0.00000 | 0.00000 | 0.944 | 0.000 |
| 0079 | 3 | 0.8333 | 35.096 | +0.050 | 0.020 | 0.03825 | -0.00021 | 0.00007 | 0.944 | 0.381 |
| 0079 | 5 | 1.6667 | 35.093 | +0.112 | 0.033 | 0.03832 | -0.00016 | 0.00006 | 0.944 | 0.338 |
| 0079 | 6 | 2.0833 | 35.094 | +0.193 | 0.049 | 0.03833 | -0.00037 | 0.00008 | 0.944 | 0.352 |
| 0079 | 8 | 2.9167 | 35.087 | +0.228 | 0.054 | 0.03840 | -0.00058 | 0.00008 | 0.945 | 0.378 |
| 0082 | 4 | 1.2500 | 30.424 | +0.000 | 0.000 | 0.12250 | +0.00000 | 0.00000 | 0.905 | 0.000 |
| 0082 | 3 | 0.8333 | 30.426 | +0.036 | 0.008 | 0.12197 | -0.00121 | 0.00012 | 0.909 | 0.841 |
| 0082 | 5 | 1.6667 | 30.420 | +0.062 | 0.006 | 0.12284 | -0.00104 | 0.00011 | 0.902 | 0.450 |
| 0082 | 6 | 2.0833 | 30.416 | +0.083 | 0.008 | 0.12293 | -0.00149 | 0.00011 | 0.902 | 0.509 |
| 0082 | 8 | 2.9167 | 30.412 | +0.104 | 0.010 | 0.12308 | -0.00148 | 0.00013 | 0.902 | 0.581 |
| 0083 | 4 | 1.2500 | 35.338 | +0.000 | 0.000 | 0.03654 | +0.00000 | 0.00000 | 0.937 | 0.000 |
| 0083 | 3 | 0.8333 | 35.348 | +0.029 | 0.010 | 0.03646 | -0.00027 | 0.00003 | 0.936 | 0.326 |
| 0083 | 5 | 1.6667 | 35.334 | +0.005 | 0.006 | 0.03655 | -0.00005 | 0.00002 | 0.937 | 0.271 |
| 0083 | 6 | 2.0833 | 35.335 | +0.019 | 0.009 | 0.03653 | -0.00011 | 0.00003 | 0.936 | 0.279 |
| 0083 | 8 | 2.9167 | 35.332 | +0.036 | 0.011 | 0.03657 | -0.00024 | 0.00003 | 0.937 | 0.290 |

Keeping the same last time improved the mean PSNR and reduced
mean VGG LPIPS relative to using the original shift at every
tested call count on all six models. The gap from four calls
to three aligned calls was at most 0.012 dB on this subset.
More steps did not give a consistent further gain. Test three
calls with and without the shift change on 0078/79 using Axis,
the same optimized implementation and the original 0.55
correction. Keep both two-call schedules separate.

The BF16 CPU arithmetic in this check is sensitive to thread
count. The first 10-thread check differed from the 0056/57
controls by up to 0.001951 dB and 0.000037 VGG LPIPS for
four, six and eight calls. An 18-thread replay reproduced the
earlier 18-thread log for 0056. Repeating at the original
16 threads for 0056/57 reproduced PSNR, LPIPS and gradient
exactly and supplied the rows above. The other four models used
10 threads and matched every available prior control. 0082
had no previous schedule test. No GPU score changed.

### Dense projection precision on training crops

[Calibration](../../scripts/analysis/ar12_taiga/reduced.py) on
four 384² crops at training offsets 576–579. Each weight matrix
and input tensor receives its own fixed power-of-two scale. Use
the maximum measured over all calls and keep 320 as the target
peak. Test the central 256² with 64 pixels of context on the
next 16 training images. The baseline uses CPU BF16 on 12
threads with raw weights, a paired texture field from seed
14303, unit noise and no HFF. Use four calls on 0078–83 and
one on 0086/87. Even runs are H3, odd runs FLUX.2.

Input projections cover QKV and the feed-forward expansion.
Output projections cover the two contractions. Round both
operands of each designated dense layer to E4M3 and back
before the BF16 convolution-free projection. SE uses paired
PSNR differences. RMS compares clipped RGB on a 0–255 scale.

| Raw | BF16 dB | BF16 LPIPS | Input Δ dB | Output Δ dB | All Δ dB | SE | All Δ LPIPS | RGB RMS vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0078 | 31.354 | 0.11752 | -0.0379 | -0.0481 | -0.0749 | 0.0087 | +0.00097 | 1.543 |
| 0079 | 36.497 | 0.03268 | -0.0521 | -0.0069 | -0.0566 | 0.0168 | +0.00049 | 0.710 |
| 0082 | 30.917 | 0.12475 | -0.0163 | -0.0067 | -0.0177 | 0.0045 | +0.00020 | 0.872 |
| 0083 | 36.766 | 0.03081 | -0.0130 | -0.0117 | -0.0305 | 0.0214 | +0.00002 | 0.486 |
| 0086 | 31.470 | 0.12115 | -0.0138 | -0.0078 | -0.0170 | 0.0042 | +0.00039 | 0.930 |
| 0087 | 36.205 | 0.04071 | -0.0085 | -0.0093 | -0.0217 | 0.0159 | +0.00005 | 0.487 |

The RMS change is largest on H3 0078. Even the largest
mean PSNR loss stays below 0.08 dB, yet these crops cannot
establish a patch FID or speed benefit. Next, time actual FP8
matmuls with the same calibration. Test residual gate fusion
in BF16 as a separate control.

### Do both latent spaces respond by the same proportion?

Use the [paired estimator](../../scripts/analysis/ar12_taiga/factorial.py)
on all 1,000 Axis v1 1k images at 1024². Each original image
has a single weight that applies to its two encoders, both
comparison arms and all 16 patches. The percentage columns
use ratios of patch FID. The ratio difference compares the two
ratios, FLUX.2 divided by H3, relative to equality. Uncertainty
is one first-order image-level SE. It excludes sensitivity to
training, sample bias and the effect of repeated selection.

Compare 0076/77 → 0078/79 with raw eager BF16, four calls,
shift 1.25, correction 0.55, unit noise and seed 917. Compare
0068/69 → 0070/71 and 0070/71 → 0072/73 with raw BF16
optimized graphs and direct WiT decoding. No HFF.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Token critic | -0.0623 ± 0.0059 | -0.0184 ± 0.0022 | -5.09 ± 0.43 | -4.36 ± 0.44 | +0.78 ± 0.49 | -0.072 ± 0.001 | -0.061 ± 0.001 |
| Phase penalty | +0.0010 ± 0.0065 | -0.0020 ± 0.0026 | +0.05 ± 0.32 | -0.37 ± 0.48 | -0.41 ± 0.53 | -0.006 ± 0.001 | -0.023 ± 0.002 |
| Stronger moments | -0.0264 ± 0.0061 | +0.0006 ± 0.0019 | -1.29 ± 0.29 | +0.10 ± 0.35 | +1.41 ± 0.41 | -0.057 ± 0.001 | -0.030 ± 0.002 |

The extra DINOv2 head helps both High decoders with a small
PSNR cost. The relative gain differs by under two local standard
errors. The phase penalty has little effect on patch FID in either
space. Increasing the DINOv2 moment weight to 0.4 helps H3
but has no clear effect on FLUX.2. These measurements describe
the fitted runs. They do not establish equivalent responses on all
encoders or on repeated training seeds.

### Matched real and generated patches in the DINOv2 head

[Compare discriminators](../../scripts/analysis/ar12_taiga/compare_critics.py)
on frozen reconstructions of screened 4KLSDB training images.
For each decoder train three identical token heads, changing only
the loss on the discriminator logits. Use the usual balanced hinge,
a 50/50 average with softplus(fake − real), or the softplus ranking
alone. Keep the generator score linear. Coefficients match at zero
logits for the discriminator. The loss rewards picking the right
image within each registered pair even if the overall score range
changes across scenes.

Train on 320 images for 12 passes at batch eight, AdamW 2.5e−5,
shared 16-pixel jitter, raw BF16 weights, CPU with 18 threads.
Validate on the next 96 images with 64 pixels of additional
context at each edge of the 256² supervision region. These
images are held out from the critic fit only. Reuse the same
noise and shift for checks with and without that context.
Even runs are H3, odd runs FLUX.2. Unit initial noise, no HFF,
four calls at shift 1.25 with correction 0.55 for 0078/79, one
call for 0086/87.

Patch and image wins are the fractions where the original gets
a higher score than its own reconstruction. AUC also compares
unrelated images. Spread is the standard deviation across all
validation logits. Grad is RMS of the signed RGB derivative
times element count, with generator coefficient 0.0035.
Cosine compares the RGB derivative to balanced hinge.

| Run | Ranking | Patch wins | Image wins | AUC | Spread | Grad | Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0078 | 0% | 71.7% | 84.4% | 0.594 | 0.962 | 5.71 | 1.0000 |
| 0078 | 50% | 73.2% | 85.4% | 0.596 | 1.272 | 7.63 | 0.9957 |
| 0078 | 100% | 75.3% | 85.4% | 0.596 | 2.338 | 13.17 | 0.9523 |
| 0079 | 0% | 59.1% | 72.9% | 0.520 | 0.846 | 5.17 | 1.0000 |
| 0079 | 50% | 59.8% | 74.0% | 0.520 | 1.086 | 6.64 | 0.9949 |
| 0079 | 100% | 61.0% | 70.8% | 0.520 | 2.535 | 14.86 | 0.9267 |
| 0086 | 0% | 86.3% | 97.9% | 0.693 | 1.081 | 6.75 | 1.0000 |
| 0086 | 50% | 87.5% | 97.9% | 0.692 | 1.462 | 9.34 | 0.9957 |
| 0086 | 100% | 89.6% | 96.9% | 0.687 | 2.348 | 14.64 | 0.9613 |
| 0087 | 0% | 87.6% | 99.0% | 0.636 | 1.029 | 6.70 | 1.0000 |
| 0087 | 50% | 88.3% | 99.0% | 0.634 | 1.426 | 9.36 | 0.9960 |
| 0087 | 100% | 89.4% | 99.0% | 0.626 | 2.605 | 16.98 | 0.9546 |

Ranking modestly improves patch decisions on all four models.
Unpaired discrimination changes little. A pure ranking loss
roughly doubles or triples the generator gradient magnitude.
The half mixture raises it by 28–40% and leaves its direction
close to the control. Try the half mixture on both new-encoder
starts. A quality difference could also reflect the stronger
gradient, even at a fixed generator coefficient.

### Standalone inference checks

[Build a source archive](../../scripts/pipelines/taiga/bundle.py).
An extracted copy in a temporary directory reproduced all
decoded PNG pixels for 0078/79, 0086/87 and 0094/67.
[The test](../../scripts/analysis/ar12_taiga/check_bundle.py)
uses FP32 CPU, 160×208 outputs, seed 917, both raw and
normalized input paths. It includes a 128-pixel tiled core,
host intermediate buffers on High and independent output
files on disk. Check the final six separately.

### Round 14 results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0100](runs/run_0100.py) | h3 | 0056 | Transfer + RGB | 1.4476 | 3.341 | 30.45 | 0.36 | 0.877 | 205.321 | 13,488 |
| [0101](runs/run_0101.py) | flux | 0057 | Transfer + RGB | 0.4892 | 1.200 | 36.15 | 0.43 | 0.950 | 203.221 | 13,576 |
| [0102](runs/run_0102.py) | h3 | 0078 | High control | 1.1201 | 2.563 | 31.04 | 0.29 | 0.897 | 195.501 | 24,840 |
| [0103](runs/run_0103.py) | flux | 0079 | High control | 0.4024 | 0.936 | 36.48 | 0.34 | 0.957 | 195.851 | 25,192 |
| [0104](runs/run_0104.py) | h3 | 0102 | High with true borders | 1.1363 | 2.512 | 31.07 | 0.29 | 0.896 | 197.641 | 15,208 |
| [0105](runs/run_0105.py) | flux | 0103 | High with true borders | 0.3944 | 0.867 | 36.66 | 0.31 | 0.954 | 195.491 | 15,296 |
| [0106](runs/run_0106.py) | h3 | 0102 | High two-call tuning | 1.1113 | 2.590 | 31.02 | 0.29 | 0.899 | 141.299 | 27,672 |
| [0107](runs/run_0107.py) | flux | 0103 | High two-call tuning | 0.4018 | 0.954 | 36.44 | 0.34 | 0.958 | 150.201 | 27,192 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0100 | 0.143 | 0.819 | 0.996 | 17.7 | 1.70 | 50,237 | 10 | 152.747 |
| 0101 | 0.041 | 0.804 | 0.998 | 17.8 | 1.71 | 50,574 | 10 | 153.028 |
| 0102 | 0.153 | 0.807 | 0.990 | 10.3 | 1.61 | 53,669 | 10 | 152.747 |
| 0103 | 0.038 | 0.788 | 1.007 | 10.3 | 1.63 | 54,471 | 10 | 153.028 |
| 0104 | 0.128 | 0.813 | 0.991 | 18.0 | 0.99 | 32,936 | 10 | 152.747 |
| 0105 | 0.036 | 0.790 | 1.007 | 18.1 | 0.99 | 33,129 | 10 | 153.028 |
| 0106 | 0.131 | 0.811 | 0.991 | 10.3 | 1.79 | 59,803 | 10 | 152.747 |
| 0107 | 0.037 | 0.786 | 1.008 | 10.3 | 1.76 | 58,788 | 10 | 153.028 |


### Optimized replays · 14

Raw BF16 on Axis v1 1k at 1024². Four calls for 0100–0105, two for 0106/07. Unit noise. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0100 | 1.4476 | 205.321 | eager | 205.321 | 1.4442 | -0.0034 | 30.45 | 130.877 | 1304 |
| 0101 | 0.4892 | 203.221 | eager | 203.221 | 0.4907 | +0.0015 | 36.15 | 129.278 | 1304 |
| 0102 | 1.1201 | 195.501 | eager | 195.501 | 1.1199 | -0.0002 | 31.04 | 124.278 | 1304 |
| 0103 | 0.4024 | 195.851 | eager | 195.851 | 0.4020 | -0.0004 | 36.48 | 124.374 | 1304 |
| 0104 | 1.1363 | 197.641 | eager | 197.641 | 1.1365 | +0.0002 | 31.07 | 125.628 | 1304 |
| 0105 | 0.3944 | 195.491 | eager | 195.491 | 0.3936 | -0.0007 | 36.66 | 124.105 | 1304 |
| 0106 | 1.1113 | 141.299 | eager | 141.299 | 1.1151 | +0.0037 | 31.02 | 91.691 | 1304 |
| 0107 | 0.4018 | 150.201 | eager | 150.201 | 0.4020 | +0.0002 | 36.44 | 96.483 | 1304 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0100 | 1.4442 | 3.350 | 30.448 | 0.876 | 0.359 | 0.1921 | 0.703 | 0.987 | 0.980 |
| 0101 | 0.4907 | 1.199 | 36.152 | 0.950 | 0.429 | 0.0349 | 0.694 | 1.000 | 0.998 |
| 0102 | 1.1199 | 2.576 | 31.044 | 0.896 | 0.297 | 0.1963 | 0.694 | 0.982 | 0.976 |
| 0103 | 0.4020 | 0.933 | 36.480 | 0.957 | 0.341 | 0.0309 | 0.690 | 1.003 | 1.000 |
| 0104 | 1.1365 | 2.525 | 31.073 | 0.896 | 0.286 | 0.1640 | 0.698 | 0.980 | 0.972 |
| 0105 | 0.3936 | 0.862 | 36.660 | 0.954 | 0.308 | 0.0298 | 0.688 | 1.003 | 1.000 |
| 0106 | 1.1151 | 2.599 | 31.019 | 0.899 | 0.293 | 0.1651 | 0.696 | 0.983 | 0.976 |
| 0107 | 0.4020 | 0.949 | 36.443 | 0.958 | 0.340 | 0.0299 | 0.691 | 1.004 | 1.001 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0056 | 0100 | +0.2027 | 0.0127 | -0.588 | 0.011 | 0.8% |
| 0078 | 0102 | -0.0408 | 0.0060 | +0.020 | 0.001 | 82.7% |
| 0102 | 0104 | +0.0166 | 0.0052 | +0.029 | 0.001 | 88.4% |
| 0102 | 0106 | -0.0049 | 0.0044 | -0.025 | 0.001 | 25.0% |
| 0078 | 0106 | -0.0456 | 0.0067 | -0.005 | 0.001 | 52.6% |
| 0078 2× 0.77 | 0106 | -0.1780 | 0.0145 | +0.307 | 0.005 | 99.8% |
| h3_stock | 0100 | -1.0247 | 0.0494 | +0.663 | 0.014 | 94.5% |
| h3_stock | 0102 | -1.3490 | 0.0514 | +1.259 | 0.019 | 99.0% |
| h3_stock | 0104 | -1.3324 | 0.0510 | +1.288 | 0.019 | 99.0% |
| h3_stock | 0106 | -1.3539 | 0.0516 | +1.234 | 0.019 | 99.0% |
| 0057 | 0101 | +0.0529 | 0.0056 | -0.359 | 0.010 | 3.9% |
| 0079 | 0103 | -0.0024 | 0.0017 | -0.023 | 0.002 | 39.7% |
| 0103 | 0105 | -0.0084 | 0.0021 | +0.180 | 0.005 | 98.8% |
| 0103 | 0107 | -0.0000 | 0.0013 | -0.036 | 0.002 | 11.1% |
| 0079 | 0107 | -0.0024 | 0.0020 | -0.059 | 0.003 | 14.5% |
| 0079 2× 0.77 | 0107 | -0.0176 | 0.0025 | +0.104 | 0.008 | 74.3% |
| flux_stock | 0101 | -0.2233 | 0.0136 | -0.413 | 0.017 | 16.2% |
| flux_stock | 0103 | -0.3120 | 0.0131 | -0.086 | 0.017 | 36.6% |
| flux_stock | 0105 | -0.3204 | 0.0130 | +0.094 | 0.017 | 51.0% |
| flux_stock | 0107 | -0.3120 | 0.0131 | -0.122 | 0.017 | 33.7% |

### Shortening the trajectory and correcting the crop edges

Compare the [matched changes](../../scripts/analysis/ar12_taiga/factorial.py)
on the same Axis images. Percentages measure patch FID change.
The ratio difference compares the FLUX.2 response factor to H3.
Use one local standard error with images paired across both sets of
weights. These trials have a single training seed.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64-pixel border | +0.0166 ± 0.0052 | -0.0084 ± 0.0021 | +1.48 ± 0.46 | -2.09 ± 0.54 | -3.52 ± 0.64 | +0.029 ± 0.001 | +0.180 ± 0.005 |
| Train for two calls | -0.0049 ± 0.0044 | -0.0000 ± 0.0013 | -0.43 ± 0.39 | -0.01 ± 0.31 | +0.43 ± 0.50 | -0.025 ± 0.001 | -0.036 ± 0.002 |

Training with two calls and the fitted schedule closes most
of the gap to four calls. Just changing that schedule at inference
on 0078/79 had given 1.2931 and 0.4197. With tuning the gap to
the four-call control is under 1.2 local standard errors on each
source. The two-call graph saves 26% and 22% respectively and
costs 0.025 dB and 0.036 dB. On H3 the new weights achieve the
lowest point estimate so far. The four-call alternative has
slightly lower whole-image FID.

The 64-pixel border changes quality in opposite directions at
equal time. FLUX.2 gains 0.180 dB on average vs 0103 and has
lower patch FID. H3 gains just 0.029 dB and its patch FID
worsens. Both sources process about 39% fewer examples. This
is the cost of providing real context to the training crop.
Image-level gradients are still coherent across the original
16-pixel grid, as measured above. For the long trials favor
real borders for FLUX.2 when the model fits in memory.

| FLUX.2 vs stock | Overall Δ dB | Smoothest fifth | 2 | 3 | 4 | Strongest fifth | Patch distance wins, strongest fifth |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0087 one call | −0.489 | −0.064 | −0.411 | −0.538 | −0.745 | −0.686 | 10.5% |
| 0103 four calls | −0.086 | +0.016 | −0.036 | −0.120 | −0.170 | −0.120 | 60.0% |
| 0105 plus border | +0.094 | +0.320 | +0.185 | +0.059 | −0.053 | −0.041 | 63.0% |
| 0107 two calls | −0.122 | −0.034 | −0.064 | −0.151 | −0.206 | −0.156 | 57.5% |

The largest dB gains against stock are on smooth images. The
per-image patch comparison uses mean Euclidean feature distance
to the 16 original patches. The [strata](../../scripts/analysis/ar12_taiga/stratify.py)
use the original luminance variation, 200 images per group.
0087 also has a different readout, starting point and training
schedule. Compare 0103 and 0107 for the isolated time-matched
change from four to two velocity calls.

### Starting without a same-source translator

Raw BF16 patch FID for the opposite-source transfer drops from
2.0931/0.6384 to 1.4476/0.4892 in the hour of RGB training.
At 30.45/36.15 dB this beats both native decoders on patch FID
and H3 on PSNR. Relative to the same-source initialization
0056/57, the patch FID gap drops by about 76% and 74%.
The remaining differences exceed nine local standard errors on
both sources in the optimized replays. Keep the same-source
translator when available. Compare the additional velocity
training cost to using a fitted Taiga decoder as donor later on.

### Packing means while aggregating the full-frame descriptor

Axis v1 1k at 1024², raw BF16, direct Low, no noise or HFF.
Compare optimized graphs with and without the
[fused context](../../src/stdev/pipelines/taiga/fused_context.py)
path. No weights changed. The last columns report graph pool
size, separate from the memory needed for its live inputs.

| Run | Graph FIDₚ | Fused FIDₚ | Δ dB | Graph ms | Fused ms | Δ time | Graph MiB | Fused MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0060 | 4.9370 | 4.9371 | -0.00000 | 0.4410 | 0.4174 | -5.3% | 64.0 | 62.0 |
| 0067 | 3.9937 | 3.9938 | +0.00000 | 0.3191 | 0.2978 | -6.7% | 44.0 | 42.0 |
| 0092 | 4.2499 | 4.2499 | -0.00000 | 0.4399 | 0.4165 | -5.3% | 64.0 | 62.0 |
| 0093 | 8.9124 | 8.9125 | -0.00000 | 0.1940 | 0.1718 | -11.5% | 44.0 | 42.0 |
| 0094 | 4.8606 | 4.8607 | -0.00000 | 0.3654 | 0.3419 | -6.4% | 44.0 | 42.0 |
| 0095 | 23.6023 | 23.6024 | +0.00000 | 0.1608 | 0.1317 | -18.1% | 44.0 | 42.0 |
| 0096 | 4.8276 | 4.8275 | +0.00000 | 0.4135 | 0.3912 | -5.4% | 44.0 | 42.0 |
| 0097 | 9.7958 | 9.7959 | -0.00000 | 0.1935 | 0.1627 | -15.9% | 44.0 | 42.0 |

Speed improves on every trial. For the two fastest that pass
the quality requirement, H3 0094 and FLUX.2 0067, the latency
difference is about 23 and 21 microseconds. Absolute patch FID
changes are below 0.0002. Carry fused context into future Low
timings. Measure once more with additional repetitions before
making a final choice.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0060 | 0060 fused | +0.0001 | 0.0001 | -0.000 | 0.000 | 0.3% |
| 0092 | 0092 fused | -0.0000 | 0.0001 | -0.000 | 0.000 | 0.2% |
| 0094 | 0094 fused | +0.0001 | 0.0001 | -0.000 | 0.000 | 0.6% |
| 0096 | 0096 fused | -0.0000 | 0.0001 | -0.000 | 0.000 | 0.3% |
| 0067 | 0067 fused | +0.0001 | 0.0001 | +0.000 | 0.000 | 0.4% |
| 0093 | 0093 fused | +0.0001 | 0.0001 | -0.000 | 0.000 | 0.1% |
| 0095 | 0095 fused | +0.0001 | 0.0001 | +0.000 | 0.000 | 0.4% |
| 0097 | 0097 fused | +0.0000 | 0.0001 | -0.000 | 0.000 | 0.6% |

The two portable training smokes also passed on CUDA. One
propagated through two FLUX.2 velocity calls, the other
adapted a calibrated 24-channel H3 preview head.

## Round 15 · Width, critic balance and a lighter readout

All eight mixed-resolution preflights passed. Match 0102/03 on
the loss, schedule, data, batch and seed unless changed below.
Raw BF16 on Axis v1 1k, seed 917, unit initial noise, no HFF.
Use four calls at shift 1.25 and correction 0.55 except for
0112/13. Train for 3600 seconds, LR 3e-06,
warmup 256, seed 63517, base photo crops
256² at batch 4, at most
262,144 supervised pixels per step.
All trials keep the remaining encoder and alignment frozen.

* 0108/09 share initial checkpoints with 0102/03. Double the
  width of the velocity predictor at the transition from
  576 to 1152, preserving its initial
  function as in the [growth check](transport_v6.py). Keep
  depth 16 and a 320-wide source path. Test the equal-time
  trade of larger projections against fewer updates.
* 0110/11 change only the ratio of DINOv2-S to VGG adversarial
  weight from 0.35 to 0.7. The discriminator
  updates and feature moment settings stay fixed.
* 0112/13 match 0106/07 on starting predictor, loss and two-call
  schedule (shift 0.66666667, correction
  0.77). Replace the large RGB
  readout with the original Ay WiT, as in the training crop
  check. Train through the final call and the replacement.
* 0114/15 continue raw 0082/83. Same training procedure as
  0102/03, including token ratio 0.35, on the
  24-layer 502M predictors. This compares the available
  initialization routes with different pretraining histories.
  Only 0108/09 isolate the width change.

### Channel and RGB projection checks on screened training crops

[Channel selection](../../scripts/analysis/ar12_taiga/fit_channels.py)
uses 512 calibration rows and 64 separate check rows from the
screened 4KLSDB training pool. The 3×3 output moments determine
the removal order and a refit for each surviving convolution.
The branch trials independently select the intermediate channels
of each residual while preserving the width of the skip connection.
All candidates passed the cropped gradient and tile checks.
For the same 37 subsequent training inputs at 1024², report the
median of five timing blocks with six warmups and 31 measured
batch-one calls on RTX 5090. FP32 normalized native means to
FP32 RGB, BF16 weights, fused preview graphs with context,
direct, no HFF or noise. Even IDs are H3, odd IDs FLUX.2.

RGB RMS measures the deviation from the parent on check crops
before retraining. Replay RMS compares the graph and eager
version of each reduced candidate on one image. Units are
0–255 levels. All paired timings include the same context path.
These are screening measurements. No FID is assigned to these
uncorrected approximations.

| Parent | Stage | Retained | RGB RMS | Parent ms | Slim ms | Δ time | Replay RMS |
|---|---|---:|---:|---:|---:|---:|---:|
| 0065 | branch | 96 | 2.13 | 0.3302 | 0.3198 | -3.2% | 0.000 |
| 0065 | branch | 64 | 3.72 | 0.3302 | 0.2762 | -16.4% | 0.000 |
| 0065 | branch | 48 | 4.87 | 0.3302 | 0.2763 | -16.3% | 0.000 |
| 0065 | branch | 32 | 6.13 | 0.3302 | 0.2504 | -24.2% | 0.000 |
| 0067 | branch | 96 | 3.58 | 0.2943 | 0.2830 | -3.8% | 0.000 |
| 0067 | branch | 64 | 5.86 | 0.2943 | 0.2386 | -18.9% | 0.000 |
| 0067 | branch | 48 | 7.86 | 0.2943 | 0.2391 | -18.8% | 0.000 |
| 0067 | branch | 32 | 11.30 | 0.2943 | 0.2122 | -27.9% | 0.000 |
| 0092 | branch | 96 | 2.69 | 0.4148 | 0.4051 | -2.3% | 0.000 |
| 0092 | branch | 64 | 4.91 | 0.4148 | 0.3607 | -13.0% | 0.000 |
| 0092 | branch | 48 | 6.12 | 0.4148 | 0.3615 | -12.9% | 0.000 |
| 0092 | branch | 32 | 7.79 | 0.4148 | 0.3346 | -19.4% | 0.000 |
| 0092 | fine | 24 | 0.99 | 0.4138 | 0.4324 | +4.5% | 0.000 |
| 0092 | fine | 16 | 4.04 | 0.4138 | 0.3857 | -6.8% | 0.000 |
| 0092 | middle | 48 | 4.33 | 0.4118 | 0.4161 | +1.1% | 0.000 |
| 0092 | middle | 32 | 14.32 | 0.4118 | 0.3544 | -13.9% | 0.000 |
| 0093 | middle | 48 | 2.06 | 0.1708 | 0.1669 | -2.2% | 0.000 |
| 0093 | middle | 32 | 4.53 | 0.1708 | 0.1239 | -27.5% | 0.000 |
| 0093 | width | 96 | 6.05 | 0.1693 | 0.1542 | -8.9% | 0.000 |
| 0093 | width | 64 | 9.94 | 0.1693 | 0.1376 | -18.7% | 0.000 |
| 0094 | branch | 96 | 2.73 | 0.3391 | 0.3297 | -2.8% | 0.000 |
| 0094 | branch | 64 | 4.82 | 0.3391 | 0.2848 | -16.0% | 0.000 |
| 0094 | branch | 48 | 6.03 | 0.3391 | 0.2853 | -15.9% | 0.000 |
| 0094 | branch | 32 | 7.70 | 0.3391 | 0.2585 | -23.8% | 0.000 |
| 0094 | middle | 48 | 0.92 | 0.3435 | 0.3415 | -0.6% | 0.000 |
| 0094 | middle | 32 | 2.79 | 0.3435 | 0.2994 | -12.8% | 0.000 |
| 0095 | width | 96 | 2.19 | 0.1281 | 0.1151 | -10.1% | 0.000 |
| 0095 | width | 64 | 5.18 | 0.1281 | 0.0988 | -22.8% | 0.000 |
| 0096 | middle | 80 | 0.45 | 0.3886 | 0.3877 | -0.2% | 0.000 |
| 0096 | middle | 64 | 0.75 | 0.3886 | 0.3463 | -10.9% | 0.000 |
| 0096 | middle | 48 | 1.21 | 0.3886 | 0.3424 | -11.9% | 0.000 |

The 48-channel branches are as expensive as the 64-channel
ones, with noticeably larger RGB discrepancies. Keep the 64-
and 32-channel branches for the next test. The H3 0094 middle
layer at 32 channels yields only 2.79 levels of RGB error
and saves about 13%. Test it too. The rapid 0093/95 variants
already fail the patch FID threshold before channel removal.

### Writing FP32 pixels from the last convolution

[Compare layouts](../../scripts/analysis/ar12_taiga/check_emit.py)
on six of the same models and the same 37 images. Each
alternative is a 3×3 convolution with the output permutation,
BF16 rounding and conversion to the unit scale in one kernel.
Use a shuffled order over seven timing blocks. Each configuration
lists the spatial, output and input tile sizes, stages, warps and
an indicator for contiguous NCHW output. Compare the fastest
alternative to its original BF16 convolution followed by fused
pixel shuffle and scaling. Both versions use fused context.

| Run | Scale | Reference ms | Best alternate | ms | Δ time | RGB RMS | Max | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0092 | 2× | 0.4157 | 256_16_32_3_4_0 | 0.3971 | -4.5% | 0.0000 | 0.00 | 62.0 |
| 0093 | 4× | 0.1686 | 64_64_64_3_4_1 | 0.1575 | -6.6% | 0.0000 | 0.00 | 42.0 |
| 0094 | 4× | 0.3388 | 64_64_64_3_4_0 | 0.3284 | -3.1% | 0.0000 | 0.00 | 42.0 |
| 0095 | 8× | 0.1295 | 64_64_64_3_4_1 | 0.1084 | -16.3% | 0.0038 | 1.99 | 22.0 |
| 0096 | 4× | 0.3851 | 128_64_32_3_4_0 | 0.3802 | -1.3% | 0.0028 | 1.49 | 42.0 |
| 0097 | 8× | 0.1599 | 64_64_64_3_4_0 | 0.1376 | -13.9% | 0.0030 | 1.99 | 42.0 |

The largest improvement is on 8× projections. The two best 8×
layouts differ by less than 0.6 microseconds, so choose contiguous
NCHW. Choose channels-last for 2× and 4×. Use the smaller input
channel tile for 4× outputs with at least 96 input channels.
[CPU interpretation](../../scripts/analysis/ar12_taiga/check_rgb_projection.py)
passed on 5×7 test grids in FP32 with two batch elements,
including incomplete edge tiles, three scales and seven channel
configurations. Each candidate used for the frontier needs an
independent Axis score. In particular, several of the panels above
have two-level maximum differences despite low RMS.

### Training-only noise calibration

The original one-call RF comparison at 0032/33 found a different
response to temperature on the two native layouts. Try
0.75, 1.0, 1.125, 1.25 and 1.375 on the same Gaussian draws.
Use the raw 0032/33 as a control, 0086/87 for the current
one-call route and 0106 (H3, two calls) and 0105 (FLUX.2,
four calls) as the fast High pair. All use their trained
samplers with the prescribed noise change, BF16 on CPU, no HFF.

[Diagnostic](../../scripts/analysis/ar12_taiga/temperature.py)
on screened 4KLSDB training offsets 256–511, sample seed 25873.
The scored region is one central 256² patch per photo. Include
another 64 pixels on each side when decoding, and condition
on the full frame. Use the same byte conversion and Inception
network as Axis. The empirical FID is a small-sample estimate
based on 256 crops, with the covariance square-root trace
computed by a singular value decomposition of their centered
cross-product. It is biased at this sample size. Treat it
only as a diagnostic.

Also compare cubic kernel distances with all within-image
products removed, including matched real and generated ones.
The first-order SE is twice the standard deviation of the
difference in per-image kernel row means divided by the square
root of 256. The data here may have been seen during decoder
training. All benchmark results use the full, separate Axis set.

### Portable Axis replay

The [new command](../../scripts/pipelines/taiga/axis.py) uses the
image VAE registry and a portable Taiga package. It reuses the
native means across all candidates, with the original RGB digest
and ordering checked before scoring. [CPU checks](../../scripts/analysis/ar12_taiga/check_axis.py)
passed on both original mean arrays, all six trial packages,
two synthetic image strides and two single-frame video layouts.
It rejects the wrong encoder and incomplete cache metadata.
The [trainer](../../scripts/pipelines/taiga/adapt.py) also
supports the R16d token-only and matched-ranking objectives.
CPU checks passed on all four portable fixtures.

### Sensitivity to temperature after additional training

Use unit scale for the control in each block. Numbers are from
the [training-only noise calibration](#training-only-noise-calibration).
Estimate the SE of the change in diagnostic FID by deleting one
of 16 equal groups at a time, assigning crops to groups by row
modulo 16. The feature matrices contain all 2,048 channels.
Both kernel columns for absolute scores and changes and their
standard errors are multiplied by 1,000. Lower is better for
both distances. The edge RMS ratio compares horizontal
differences in decoded and target patches.

| Run | σ | Diagnostic FID | Δ | SE | Kernel ×10³ | Δ | SE | PSNR | Δ | Edge RMS ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0032 | 0.75 | 26.313 | +0.569 | 0.122 | 0.4635 | +0.0211 | 0.0169 | 30.080 | +0.093 | 0.861 |
| 0032 | 1 | 25.745 | +0.000 | 0.000 | 0.4424 | +0.0000 | 0.0000 | 29.987 | +0.000 | 0.869 |
| 0032 | 1.125 | 25.653 | -0.091 | 0.066 | 0.4475 | +0.0051 | 0.0099 | 29.927 | -0.060 | 0.873 |
| 0032 | 1.25 | 25.601 | -0.143 | 0.108 | 0.4347 | -0.0076 | 0.0186 | 29.859 | -0.128 | 0.877 |
| 0032 | 1.375 | 25.950 | +0.205 | 0.158 | 0.4364 | -0.0060 | 0.0292 | 29.780 | -0.207 | 0.882 |
| 0033 | 0.75 | 8.787 | -0.005 | 0.021 | 0.0531 | +0.0033 | 0.0027 | 35.226 | +0.021 | 0.935 |
| 0033 | 1 | 8.791 | +0.000 | 0.000 | 0.0498 | +0.0000 | 0.0000 | 35.205 | +0.000 | 0.936 |
| 0033 | 1.125 | 8.847 | +0.055 | 0.042 | 0.0457 | -0.0041 | 0.0018 | 35.190 | -0.015 | 0.938 |
| 0033 | 1.25 | 8.864 | +0.073 | 0.030 | 0.0434 | -0.0063 | 0.0022 | 35.171 | -0.033 | 0.939 |
| 0033 | 1.375 | 8.861 | +0.069 | 0.027 | 0.0429 | -0.0069 | 0.0027 | 35.148 | -0.056 | 0.940 |
| 0086 | 0.75 | 24.141 | +0.152 | 0.096 | 0.2314 | +0.0207 | 0.0146 | 30.081 | +0.072 | 0.876 |
| 0086 | 1 | 23.989 | +0.000 | 0.000 | 0.2107 | +0.0000 | 0.0000 | 30.009 | +0.000 | 0.882 |
| 0086 | 1.125 | 24.046 | +0.057 | 0.070 | 0.2124 | +0.0017 | 0.0076 | 29.963 | -0.046 | 0.885 |
| 0086 | 1.25 | 24.207 | +0.218 | 0.121 | 0.2161 | +0.0054 | 0.0134 | 29.909 | -0.099 | 0.889 |
| 0086 | 1.375 | 24.517 | +0.528 | 0.176 | 0.2378 | +0.0271 | 0.0200 | 29.848 | -0.161 | 0.892 |
| 0087 | 0.75 | 8.104 | -0.058 | 0.025 | 0.0176 | +0.0022 | 0.0020 | 35.409 | +0.022 | 0.941 |
| 0087 | 1 | 8.162 | +0.000 | 0.000 | 0.0154 | +0.0000 | 0.0000 | 35.387 | +0.000 | 0.943 |
| 0087 | 1.125 | 8.160 | -0.002 | 0.021 | 0.0158 | +0.0004 | 0.0015 | 35.371 | -0.016 | 0.944 |
| 0087 | 1.25 | 8.206 | +0.044 | 0.034 | 0.0150 | -0.0004 | 0.0020 | 35.352 | -0.035 | 0.945 |
| 0087 | 1.375 | 8.250 | +0.088 | 0.025 | 0.0152 | -0.0002 | 0.0028 | 35.330 | -0.058 | 0.947 |
| 0106 | 0.75 | 22.845 | -0.284 | 0.086 | 0.0922 | +0.0019 | 0.0094 | 29.995 | +0.077 | 0.910 |
| 0106 | 1 | 23.129 | +0.000 | 0.000 | 0.0903 | +0.0000 | 0.0000 | 29.918 | +0.000 | 0.914 |
| 0106 | 1.125 | 23.278 | +0.149 | 0.056 | 0.0896 | -0.0008 | 0.0066 | 29.871 | -0.047 | 0.917 |
| 0106 | 1.25 | 23.412 | +0.282 | 0.067 | 0.0992 | +0.0089 | 0.0118 | 29.818 | -0.100 | 0.919 |
| 0106 | 1.375 | 23.553 | +0.424 | 0.079 | 0.1020 | +0.0117 | 0.0163 | 29.761 | -0.157 | 0.922 |
| 0105 | 0.75 | 6.508 | +0.029 | 0.023 | 0.0145 | -0.0012 | 0.0014 | 36.052 | +0.029 | 0.963 |
| 0105 | 1 | 6.479 | +0.000 | 0.000 | 0.0157 | +0.0000 | 0.0000 | 36.023 | +0.000 | 0.964 |
| 0105 | 1.125 | 6.505 | +0.026 | 0.018 | 0.0146 | -0.0011 | 0.0015 | 36.004 | -0.019 | 0.964 |
| 0105 | 1.25 | 6.501 | +0.022 | 0.014 | 0.0145 | -0.0013 | 0.0017 | 35.984 | -0.039 | 0.965 |
| 0105 | 1.375 | 6.529 | +0.050 | 0.018 | 0.0147 | -0.0011 | 0.0017 | 35.961 | -0.061 | 0.966 |


The diagnostic FID ranks the previously tested 0.75, 1.0 and
1.25 settings for 0032 and 0033 in the same order as their
earlier Axis replays. The kernel estimate disagrees on 0033,
and its local uncertainty is often large. This small diagnostic
cannot establish the best full-resolution setting.

Raising the scale to 1.25 used to help H3 on 0032. It increases
diagnostic FID on the more recent 0086 and 0106. For 0106,
reducing the scale to 0.75 now reduces diagnostic FID by
0.284 ± 0.086 and adds 0.077 dB. FLUX.2 Medium 0087 gains
0.058 ± 0.025 on the same distance and 0.022 dB. Keep unit
noise as the reference and test 0.75 on all four stronger
models. Measure the full Axis patch distribution and the
effect on matched PSNR, keeping the calls and seeds fixed.

### Large decoder memory and speed

Test the raw 0082/83 502M predictors with Ay High in optimized
BF16, four calls at shift 1.25 and correction 0.55, unit noise,
no HFF. Use the first two [4K photos](../../scripts/analysis/ar12_taiga/large_frames.py)
in the diagnostic set. Match the full-frame reference and each
tiled result on initial noise, seed 917 plus photo index.
Use CPU output and offload predictor tokens between sweeps.
The [4K test](../../scripts/analysis/ar12_taiga/check_uhd.py)
reports median times and maximum incremental CUDA memory across
the two reconstruction passes for each mode. MAE and maximum
refer to differences against full-frame output in byte levels.
Edge Δ and seam Δ measure average differences of neighboring
pixel changes across all horizontal neighbors and along both sets of tile boundaries. PSNR
compares with each original photo.

| Run | Core | Seconds | Temporary MiB | PSNR | MAE | Max | Edge Δ | Seam Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0082 | 0 | 3.432 | 10134 | 31.587 | — | — | — | — |
| 0082 | 1024 | 10.010 | 1331 | 31.588 | 0.116 | 9.276 | 0.168 | 0.166 |
| 0082 | 512 | 7.932 | 400 | 31.587 | 0.115 | 8.716 | 0.167 | 0.165 |
| 0083 | 0 | 3.537 | 10141 | 36.145 | — | — | — | — |
| 0083 | 1024 | 10.014 | 1331 | 36.146 | 0.098 | 7.097 | 0.152 | 0.150 |
| 0083 | 512 | 8.102 | 407 | 36.145 | 0.098 | 6.910 | 0.152 | 0.151 |

At this width a 512-pixel output core is both faster and less
memory-intensive than a 1024-pixel core. Compared to full-frame
inference it uses about 4% of the temporary GPU memory and costs
about 2.3× as much time. Mean edge error stays similar on each
side of a tile seam. There are individual differences of up to
8.72 and 6.91 levels. These paths trade numerical equality for
space. Token storage also requires host RAM.

The [8K stress test](../../scripts/analysis/ar12_taiga/check_8k.py)
assembles four 4K latent frames and measures three complete
decodes to CPU after one warmup, seed 917. The mosaic has no
ground truth. Time below is a median and peak includes weights
and the input. Confirm on the final packages in both orientations.

| Run | Size | Core | Repeats | Seconds | Weights MiB | Temp MiB | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 0082 | 7680×4320 | 512 | 3 | 37.02 | 1099 | 1018 | 2129 |
| 0083 | 7680×4320 | 512 | 3 | 36.96 | 1100 | 1076 | 2239 |

### Three timing blocks on one GPU per source

Axis v1 1k, 1024², native clean means, raw BF16 decoder packages,
no HFF. 0078/79 use four calls at shift 1.25, correction 0.55,
unit noise. 0086/87 use one call and unit noise. The other
methods are deterministic. Each block shuffles the decoder order
and uses six warmups and 31 timed inputs, seed 917 plus block
index. [Timing](../../scripts/analysis/ar12_taiga/compare_time.py)
includes the copy into and out of captured graphs. Temporary
allocation is incremental during these calls, **excluding** all
resident weights and graph pools. Consult the per-model graph
pool numbers for total space planning.

| Source | Method | Median ms | p95 ms | Min block median | Max block median | Temporary MiB |
|---|---|---:|---:|---:|---:|---:|
| h3 | h3 stock | 45.398 | 45.498 | 45.347 | 45.416 | 270.1 |
| h3 | h3 stock graph | 44.741 | 44.814 | 44.717 | 44.783 | 12.0 |
| h3 | h3 taeh3 | 5.786 | 5.857 | 5.661 | 5.820 | 424.2 |
| h3 | h3 taeh3 graph | 5.662 | 5.765 | 5.620 | 5.675 | 12.0 |
| h3 | h3 kijai | 2.080 | 2.120 | 2.074 | 2.082 | 96.2 |
| h3 | h3 kijai graph | 1.501 | 1.529 | 1.485 | 1.522 | 12.0 |
| h3 | run 0078 high | 196.549 | 196.844 | 196.384 | 196.752 | 1665.2 |
| h3 | run 0078 high graph | 195.518 | 195.790 | 195.431 | 195.660 | 12.0 |
| h3 | run 0078 high optimized graph | 125.265 | 125.498 | 125.191 | 125.434 | 12.0 |
| h3 | run 0086 medium | 34.510 | 34.598 | 34.476 | 34.543 | 264.5 |
| h3 | run 0086 medium graph | 34.203 | 34.250 | 34.186 | 34.233 | 12.0 |
| h3 | run 0086 medium optimized graph | 22.423 | 22.524 | 22.394 | 22.456 | 12.0 |
| h3 | run 0092 low | 0.932 | 0.973 | 0.926 | 0.938 | 58.2 |
| h3 | run 0092 low fused graph | 0.588 | 0.600 | 0.585 | 0.596 | 12.0 |
| h3 | run 0092 low context optimized graph | 0.418 | 0.426 | 0.413 | 0.420 | 12.0 |
| flux | flux stock | 172.826 | 172.997 | 172.673 | 172.871 | 1796.0 |
| flux | flux stock graph | 172.516 | 172.738 | 172.397 | 172.612 | 12.0 |
| flux | flux taef2 | 7.332 | 7.354 | 7.326 | 7.335 | 385.0 |
| flux | flux taef2 graph | 7.109 | 7.134 | 7.098 | 7.122 | 12.0 |
| flux | flux small | 119.777 | 119.927 | 119.699 | 119.859 | 1348.0 |
| flux | flux small graph | 119.556 | 119.639 | 119.519 | 119.590 | 12.0 |
| flux | run 0079 high | 198.049 | 198.550 | 197.152 | 198.357 | 1666.0 |
| flux | run 0079 high graph | 197.586 | 197.896 | 196.910 | 197.801 | 12.0 |
| flux | run 0079 high optimized graph | 125.965 | 126.390 | 125.818 | 126.302 | 12.0 |
| flux | run 0087 medium | 34.493 | 34.611 | 34.336 | 34.552 | 261.8 |
| flux | run 0087 medium graph | 34.335 | 34.441 | 34.288 | 34.410 | 12.0 |
| flux | run 0087 medium optimized graph | 22.490 | 22.673 | 22.364 | 22.583 | 12.0 |
| flux | run 0093 low | 0.516 | 0.542 | 0.513 | 0.517 | 27.0 |
| flux | run 0093 low fused graph | 0.215 | 0.222 | 0.215 | 0.216 | 12.0 |
| flux | run 0093 low context optimized graph | 0.172 | 0.177 | 0.171 | 0.172 | 12.0 |

Against stock graphs, the one-call 0086/87 take about half
the time on H3 and 13% on FLUX.2. The Kijai H3 reference
particularly benefits from capture, dropping from 2.080 to
1.501 ms. The two Low controls illustrate why a quality cutoff
matters. FLUX.2 0093 takes 0.172 ms and misses patch FID 5 by
a large margin. This timing group uses the earlier Low kernels
with context packing and the standard output projection.

## Round 16 · Source mix and crop size for a new encoder

All eight preflights passed. Use the 0074/75 approach for a new
encoder. Import Ay WiT with a training-only affine projection from
512 pairs. Omit all pretrained source
translators. Compare the four corners of a factorial experiment,
one model per source on each. Run 2400 seconds each,
seed 78751, LR 0.00016, warmup 512,
linear decay from halfway to 1%. Use the same 0.25 perceptual
weight, Gram 0.6, shared 16-pixel shifts, the VGG critic
at 0.01 and DINOv2-S moving moments at 0.2. No phase penalty or
DINOv2 critic. Use the full conditioning frame and draw a local
square regardless of frame shape.

| Runs | Sources | Target | Batch | Comparator |
|---|---|---|---:|---|
| 0116/17 | 19,957 screened photos | 256² | 16 | calibration baseline |
| 0118/19 | same photos | 512² | 4 | 0116/17 for crop |
| 0120/21 | five sources | 256² | 16 | 0116/17 for mix |
| 0122/23 | five sources | 512² | 4 | 0118/19 for mix, 0120/21 for crop |

Use the same frame sampling probabilities as in Round 8 for the
five-source mixture. At 1,048,576
pixels per update, changing crop size also changes images per
batch, DINOv2 resampling scale, and processing time. Interpret
the result as a comparison of training recipes at equal time.
0074/75 used a different shape policy on supplementary frames
and a different training budget. The four trials per source in
this round provide the controlled comparisons. Score all 1,000
Axis validation frames at 1024², direct raw BF16, no noise or HFF.

### Round 15 results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0108](runs/run_0108.py) | h3 | 0102 | Double High width | 1.1481 | 2.556 | 31.06 | 0.29 | 0.894 | 417.158 | 16,000 |
| [0109](runs/run_0109.py) | flux | 0103 | Double High width | 0.4059 | 0.938 | 36.52 | 0.31 | 0.954 | 412.426 | 16,104 |
| [0110](runs/run_0110.py) | h3 | 0102 | Stronger token critic | 1.1124 | 2.586 | 30.99 | 0.30 | 0.903 | 195.695 | 24,808 |
| [0111](runs/run_0111.py) | flux | 0103 | Stronger token critic | 0.4023 | 0.943 | 36.44 | 0.34 | 0.960 | 196.007 | 25,144 |
| [0112](runs/run_0112.py) | h3 | 0106 | Two calls + WiT | 1.1860 | 2.745 | 30.82 | 0.31 | 0.902 | 64.420 | 57,512 |
| [0113](runs/run_0113.py) | flux | 0107 | Two calls + WiT | 0.5079 | 1.131 | 35.55 | 0.38 | 0.946 | 63.864 | 57,624 |
| [0114](runs/run_0114.py) | h3 | 0082 | Large + token critic | 1.2391 | 2.923 | 30.63 | 0.31 | 0.899 | 555.112 | 12,384 |
| [0115](runs/run_0115.py) | flux | 0083 | Large + token critic | 0.3654 | 0.696 | 36.87 | 0.34 | 0.961 | 599.817 | 12,016 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0108 | 0.153 | 0.807 | 0.989 | 16.3 | 1.04 | 34,629 | 10 | 373.827 |
| 0109 | 0.037 | 0.782 | 1.005 | 16.3 | 1.04 | 34,845 | 10 | 374.108 |
| 0110 | 0.137 | 0.801 | 0.989 | 10.3 | 1.61 | 53,597 | 10 | 152.747 |
| 0111 | 0.039 | 0.783 | 1.007 | 10.3 | 1.63 | 54,368 | 10 | 153.028 |
| 0112 | 0.360 | 0.827 | 0.959 | 6.2 | 3.73 | 124,235 | 10 | 112.100 |
| 0113 | 0.443 | 0.791 | 1.001 | 6.2 | 3.74 | 124,484 | 10 | 112.381 |
| 0114 | 0.132 | 0.808 | 0.994 | 21.8 | 0.80 | 26,904 | 10 | 552.644 |
| 0115 | 0.032 | 0.802 | 1.003 | 21.9 | 0.78 | 26,063 | 10 | 553.224 |


### Optimized replays · 15

Raw BF16 on Axis v1 1k at 1024². Four calls except for 0112/13 at two calls. Unit Gaussian noise. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0108 | 1.1481 | 417.158 | eager | 417.158 | 1.1506 | +0.0025 | 31.06 | 288.567 | 1304 |
| 0109 | 0.4059 | 412.426 | eager | 412.426 | 0.4063 | +0.0004 | 36.52 | 285.763 | 1304 |
| 0110 | 1.1124 | 195.695 | eager | 195.695 | 1.1137 | +0.0013 | 30.99 | 124.913 | 1304 |
| 0111 | 0.4023 | 196.007 | eager | 196.007 | 0.4027 | +0.0003 | 36.44 | 124.988 | 1304 |
| 0112 | 1.1860 | 64.420 | eager | 64.420 | 1.1866 | +0.0006 | 30.82 | 39.351 | 284 |
| 0113 | 0.5079 | 63.864 | eager | 63.864 | 0.5078 | -0.0001 | 35.55 | 38.902 | 284 |
| 0114 | 1.2391 | 555.112 | eager | 555.112 | 1.2376 | -0.0015 | 30.63 | 382.695 | 1304 |
| 0115 | 0.3654 | 599.817 | eager | 599.817 | 0.3658 | +0.0004 | 36.87 | 414.223 | 1304 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0108 | 1.1506 | 2.567 | 31.063 | 0.894 | 0.296 | 0.2086 | 0.693 | 0.984 | 0.977 |
| 0109 | 0.4063 | 0.933 | 36.519 | 0.954 | 0.315 | 0.0341 | 0.683 | 1.002 | 0.999 |
| 0110 | 1.1137 | 2.596 | 30.995 | 0.903 | 0.300 | 0.1811 | 0.689 | 0.982 | 0.975 |
| 0111 | 0.4027 | 0.939 | 36.441 | 0.960 | 0.340 | 0.0322 | 0.687 | 1.004 | 1.001 |
| 0112 | 1.1866 | 2.751 | 30.819 | 0.902 | 0.303 | 0.4178 | 0.714 | 0.947 | 0.942 |
| 0113 | 0.5078 | 1.127 | 35.550 | 0.946 | 0.379 | 0.4765 | 0.693 | 1.001 | 0.998 |
| 0114 | 1.2376 | 2.938 | 30.634 | 0.899 | 0.314 | 0.1814 | 0.689 | 0.985 | 0.982 |
| 0115 | 0.3658 | 0.692 | 36.870 | 0.961 | 0.342 | 0.0277 | 0.690 | 1.002 | 1.000 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0102 | 0108 | +0.0307 | 0.0046 | +0.019 | 0.001 | 84.2% |
| 0102 | 0110 | -0.0062 | 0.0024 | -0.050 | 0.000 | 0.3% |
| 0106 | 0112 | +0.0715 | 0.0090 | -0.200 | 0.004 | 0.4% |
| 0086 | 0112 | -0.1313 | 0.0126 | -0.274 | 0.003 | 0.6% |
| 0082 | 0114 | -0.0991 | 0.0072 | -0.026 | 0.002 | 20.3% |
| 0102 | 0114 | +0.1177 | 0.0133 | -0.410 | 0.008 | 0.9% |
| 0108 | 0114 | +0.0870 | 0.0127 | -0.428 | 0.008 | 0.5% |
| h3_stock | 0108 | -1.3183 | 0.0507 | +1.278 | 0.019 | 99.1% |
| h3_stock | 0110 | -1.3552 | 0.0516 | +1.210 | 0.019 | 98.5% |
| h3_stock | 0112 | -1.2823 | 0.0525 | +1.035 | 0.017 | 97.6% |
| h3_stock | 0114 | -1.2313 | 0.0494 | +0.850 | 0.015 | 97.3% |
| 0103 | 0109 | +0.0042 | 0.0016 | +0.039 | 0.002 | 86.9% |
| 0103 | 0111 | +0.0006 | 0.0010 | -0.038 | 0.001 | 2.9% |
| 0107 | 0113 | +0.1057 | 0.0053 | -0.894 | 0.013 | 0.5% |
| 0087 | 0113 | -0.0067 | 0.0051 | -0.527 | 0.005 | 0.3% |
| 0083 | 0115 | -0.0291 | 0.0029 | +0.001 | 0.003 | 33.1% |
| 0103 | 0115 | -0.0362 | 0.0039 | +0.390 | 0.010 | 96.7% |
| 0109 | 0115 | -0.0404 | 0.0033 | +0.352 | 0.010 | 95.1% |
| flux_stock | 0109 | -0.3078 | 0.0130 | -0.047 | 0.017 | 39.9% |
| flux_stock | 0111 | -0.3114 | 0.0133 | -0.124 | 0.017 | 32.9% |
| flux_stock | 0113 | -0.2063 | 0.0135 | -1.016 | 0.022 | 5.6% |
| flux_stock | 0115 | -0.3482 | 0.0126 | +0.304 | 0.017 | 78.2% |

### Interpreting the three controlled changes

For width and token ratio, compare to 0102/03. Compare the new
WiT readout to 0106/07, the same two-call schedule with Ay High.
Report full-set changes with one local, paired SE. Percentage
contrasts use the ratio of the FLUX.2 proportional response
to that on H3. A positive value means a higher relative FID
on FLUX.2. All three changes hold training time fixed, allowing
a different number of optimizer steps.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Double width | +0.0307 ± 0.0046 | +0.0042 ± 0.0016 | +2.74 ± 0.40 | +1.05 ± 0.39 | -1.65 ± 0.44 | +0.019 ± 0.001 | +0.039 ± 0.002 |
| Double token ratio | -0.0062 ± 0.0024 | +0.0006 ± 0.0010 | -0.55 ± 0.22 | +0.15 ± 0.24 | +0.71 ± 0.32 | -0.050 ± 0.000 | -0.038 ± 0.001 |
| Use WiT after two calls | +0.0715 ± 0.0090 | +0.1057 ± 0.0053 | +6.41 ± 0.86 | +26.31 ± 1.52 | +18.69 ± 1.41 | -0.200 ± 0.004 | -0.894 ± 0.013 |

The doubled predictor width produces slightly higher PSNR and
worse patch FID on both sources. It uses 16,000–16,104 updates
per hour and more than doubles inference time. Prefer the
original 16-layer predictor when starting from these weights.
Doubling the DINOv2 token critic's contribution lowers H3
patch FID by 0.55%, raises the FLUX.2 point estimate by
0.15%, and costs 0.050 and 0.038 dB. Retain a 0.35 ratio to
the VGG generator loss as the default.

The smaller WiT readout reduces two-call latency to about
39 ms on both. It fits even the H3 stock graph budget. For H3,
0112 gives 1.1866 patch FID and 30.819 dB. Compared to the
one-call 0086 it saves 0.1313 ± 0.0126 patch FID at a cost of
0.274 dB and about 17 ms. FLUX.2 0113 improves the one-call
0087 point estimate by just 0.0067 ± 0.0051 at a much larger
0.527 dB cost. Favor the one-call route for FLUX.2 Medium.
The full-set periodic bias and brightness diagnostics matter
when choosing a continuation.

### Scaling a released translator

The large model begins with different weights and a different
pretraining history. 0082/83 were the first RGB adaptations.
0114/15 continue them with the token critic. All four rows
use optimized BF16 graphs, four calls at shift 1.25, correction
0.55, unit noise, seed 917 on all 1,000 Axis examples. Use
raw weights and no HFF.

| Weights | Source | Patch FID | Whole FID | PSNR | ms |
|---|---|---:|---:|---:|---:|
| 0082 | h3 | 1.3367 | 2.9678 | 30.661 | 382.52 |
| 0114 | h3 | 1.2376 | 2.9379 | 30.634 | 382.70 |
| 0083 | flux | 0.3949 | 0.7084 | 36.869 | 376.90 |
| 0115 | flux | 0.3658 | 0.6924 | 36.870 | 414.22 |

The 502M predictor gains 7.4% patch FID on both sources after
the continuation. On H3 the larger network still trails the
same-source 0102 by 0.1177 ± 0.0133. It was originally transferred
from FLUX.2. On FLUX.2, 0115 improves on 0103 by 0.0362 ±
0.0039 and on 0083 by 0.0291 ± 0.0029. Compared to native
FLUX.2 at 0.7140 / 0.7155 / 36.566 dB, the optimized replay
is at 0.3658 / 0.6924 / 36.870 dB for patch FID, whole FID
and PSNR. Its 414 ms graph is slower than the native 173 ms
and more than three times slower than the 103M predictor.

The five columns group 200 images each by original luminance
variation. Compare to the matching native decoder and show
the fraction with lower mean Inception distance over their 16
matched patches in the highest variation group.

| Run | Mean Δ dB | Smoothest | 2 | 3 | 4 | Strongest | Patch wins in strongest |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0112 | +1.035 | +1.504 | +1.065 | +0.900 | +0.882 | +0.822 | 99.0% |
| 0113 | -1.016 | -0.690 | -0.960 | -1.063 | -1.236 | -1.131 | 8.5% |
| 0114 | +0.850 | +1.190 | +0.851 | +0.725 | +0.747 | +0.735 | 99.0% |
| 0115 | +0.304 | +0.580 | +0.431 | +0.271 | +0.134 | +0.105 | 74.5% |

The large FLUX.2 continuation has higher
average PSNR than stock even in the most detailed group.
Switching to a two-call WiT on FLUX.2 is costly there. The
strongest fifth loses 1.131 dB, even though whole-population
patch FID beats the native decoder.

### Does a midpoint score predict the end of the run?

Use the same optimized graph and Axis protocol on the raw
checkpoints just before the LR decay and at the end. Start
means the parent, prior to any new updates. All models use
four calls. Each continuation starts at a fresh optimizer and
new critics. Minutes denote time on one card in this stage.

| Weights | Relative critic | Mins | Patch FID | Whole FID | PSNR | ms |
|---|---:|---:|---:|---:|---:|---:|
| 0078 | 0.35 | Start | 1.1607 | 2.5678 | 31.024 | 123.73 |
| 0102 | 0.35 | 30 | 1.1682 | 2.5943 | 31.069 | 126.20 |
| 0102 | 0.35 | 60 | 1.1199 | 2.5761 | 31.044 | 124.28 |
| 0110 | 0.7 | 30 | 1.1679 | 2.6207 | 30.992 | 131.03 |
| 0110 | 0.7 | 60 | 1.1137 | 2.5961 | 30.995 | 124.91 |
| 0079 | 0.35 | Start | 0.4044 | 0.9319 | 36.502 | 123.15 |
| 0103 | 0.35 | 30 | 0.4164 | 0.9753 | 36.431 | 125.09 |
| 0103 | 0.35 | 60 | 0.4020 | 0.9329 | 36.480 | 124.37 |
| 0111 | 0.7 | 30 | 0.4088 | 0.9722 | 36.344 | 129.42 |
| 0111 | 0.7 | 60 | 0.4027 | 0.9389 | 36.441 | 124.99 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0102 30m | 0110 30m | -0.0003 | 0.0042 | -0.077 | 0.001 | 1.9% |
| 0078 | 0102 30m | +0.0075 | 0.0062 | +0.045 | 0.002 | 89.9% |
| 0078 | 0110 30m | +0.0073 | 0.0074 | -0.031 | 0.002 | 21.0% |
| 0102 30m | 0102 | -0.0483 | 0.0063 | -0.025 | 0.002 | 20.7% |
| 0110 30m | 0110 | -0.0542 | 0.0068 | +0.002 | 0.002 | 48.2% |
| 0103 30m | 0111 30m | -0.0077 | 0.0022 | -0.087 | 0.005 | 13.1% |
| 0079 | 0103 30m | +0.0120 | 0.0025 | -0.071 | 0.006 | 23.3% |
| 0079 | 0111 30m | +0.0043 | 0.0023 | -0.159 | 0.009 | 6.1% |
| 0103 30m | 0103 | -0.0144 | 0.0028 | +0.049 | 0.006 | 66.8% |
| 0111 30m | 0111 | -0.0061 | 0.0027 | +0.098 | 0.010 | 75.4% |

All four midpoint patch FIDs are worse than the values at
their starting points. The two H3 continuations finish well
ahead. The stronger critic improves the FLUX.2 midpoint by
0.0077 ± 0.0022 but this difference disappears after decay.
Let promising long continuations finish their decay. A plateau
at peak LR is insufficient evidence to stop early.

### Can a shortened flow be repaired without a new inference layer?

Use 0112 and 0113, two calls at shift 2/3, correction 0.77,
unit noise and no HFF, raw BF16 CPU. Fit on 16 screened
4KLSDB training photos at row 384 and check on the next 32.
Use the central 256² with full-frame coarse conditioning,
seed 114205. All student variants use the teacher's initial
noise. Latent RMS measures deviation from the intact output
in standardized residual units. PSNR and VGG LPIPS compare
the RGB output against the original. Δ columns are changes
from the matched block subset at that depth with one paired
standard error. These are training diagnostics before further
RGB optimization, separate from Axis.

* Prefix keeps the first layers. Spaced samples evenly from
  pairs of consecutive layers, including the ends. Matched
  [drops adjacent blocks](../../src/stdev/pipelines/taiga/depth.py)
  to minimize the error at the end of the flow.
* Adjusted [optimizes two gains](../../src/stdev/pipelines/taiga/gains.py)
  for each retained block, folded into the gate projections.
  Adam uses 48 steps over the fit samples, cosine decay from
  0.025, penalty 0.005 toward unit gain, range 0.5 to 1.75.
* Projection reuses the adjusted gates and
  [refits the velocity output](../../src/stdev/pipelines/taiga/trajectory.py).
  Each of four iterations holds the trajectory fixed, then
  solves for a linear map of the solver-weighted hidden states
  to the final displacement. Use ridge 0.002 toward the old
  weights and step fraction 0.8. Keep the smallest fit RMS,
  including the initial solution. An FP32 equivalence check
  verified the weighted sum at one through four calls.
* Sampled and combined leave the velocity output untouched
  after the gain fit. Instead [regress the RGB decoder inputs](../../src/stdev/pipelines/taiga/medium_inputs.py)
  against the unpruned trajectory output using ridge 0.001 toward
  identity. Sampled uses only the 32 intermediate channels.
  Combined also includes normalized native inputs at stride 8.
  Fold the same map into WiT's two pointwise projections.

| Parent | Layers | Rule | Latent RMS | PSNR | Δ dB | LPIPS | Δ LPIPS |
|---|---:|---|---:|---:|---:|---:|---:|
| 0112 | 16 | intact | 0 | 27.766 | — | 0.14224 | — |
| 0112 | 12 | prefix | 0.8109 | 25.901 | -0.021 ± 0.027 | 0.23035 | +0.02912 ± 0.00395 |
| 0112 | 12 | spaced | 0.9925 | 25.712 | -0.211 ± 0.047 | 0.22126 | +0.02003 ± 0.00155 |
| 0112 | 12 | matched | 0.7615 | 25.922 | — | 0.20123 | — |
| 0112 | 12 | adjusted | 0.6716 | 26.586 | +0.663 ± 0.059 | 0.17868 | -0.02255 ± 0.00124 |
| 0112 | 12 | projection | 0.6504 | 26.245 | +0.323 ± 0.034 | 0.18175 | -0.01948 ± 0.00145 |
| 0112 | 12 | sampled | 0.6455 | 26.682 | +0.759 ± 0.065 | 0.17567 | -0.02556 ± 0.00136 |
| 0112 | 12 | combined | 0.6469 | 26.739 | +0.816 ± 0.072 | 0.17446 | -0.02677 ± 0.00147 |
| 0112 | 8 | prefix | 1.3303 | 23.446 | +1.010 ± 0.140 | 0.35651 | +0.04400 ± 0.00261 |
| 0112 | 8 | spaced | 1.5081 | 22.695 | +0.259 ± 0.150 | 0.43200 | +0.11949 ± 0.00475 |
| 0112 | 8 | matched | 1.3191 | 22.437 | — | 0.31251 | — |
| 0112 | 8 | adjusted | 1.2474 | 22.803 | +0.366 ± 0.021 | 0.28941 | -0.02311 ± 0.00142 |
| 0112 | 8 | projection | 1.0885 | 23.803 | +1.366 ± 0.153 | 0.26823 | -0.04428 ± 0.00179 |
| 0112 | 8 | sampled | 1.1219 | 24.606 | +2.169 ± 0.079 | 0.27814 | -0.03437 ± 0.00176 |
| 0112 | 8 | combined | 1.1217 | 24.852 | +2.415 ± 0.097 | 0.27817 | -0.03434 ± 0.00201 |
| 0113 | 16 | intact | 0 | 32.365 | — | 0.05542 | — |
| 0113 | 12 | prefix | 0.6699 | 29.872 | -0.322 ± 0.056 | 0.08001 | +0.00459 ± 0.00103 |
| 0113 | 12 | spaced | 0.7040 | 30.235 | +0.042 ± 0.083 | 0.07527 | -0.00015 ± 0.00067 |
| 0113 | 12 | matched | 0.6108 | 30.194 | — | 0.07542 | — |
| 0113 | 12 | adjusted | 0.5089 | 30.896 | +0.702 ± 0.082 | 0.06882 | -0.00660 ± 0.00041 |
| 0113 | 12 | projection | 0.5331 | 30.214 | +0.020 ± 0.094 | 0.07398 | -0.00144 ± 0.00037 |
| 0113 | 12 | sampled | 0.4779 | 31.154 | +0.960 ± 0.089 | 0.06749 | -0.00792 ± 0.00048 |
| 0113 | 12 | combined | 0.4723 | 31.146 | +0.952 ± 0.086 | 0.06691 | -0.00851 ± 0.00047 |
| 0113 | 8 | prefix | 0.9916 | 28.189 | +0.362 ± 0.048 | 0.11408 | -0.00029 ± 0.00064 |
| 0113 | 8 | spaced | 1.1712 | 27.484 | -0.342 ± 0.202 | 0.13090 | +0.01653 ± 0.00253 |
| 0113 | 8 | matched | 0.9841 | 27.827 | — | 0.11437 | — |
| 0113 | 8 | adjusted | 0.8323 | 29.319 | +1.492 ± 0.163 | 0.09151 | -0.02286 ± 0.00099 |
| 0113 | 8 | projection | 0.8523 | 27.606 | -0.221 ± 0.117 | 0.10888 | -0.00549 ± 0.00103 |
| 0113 | 8 | sampled | 0.7527 | 29.964 | +2.137 ± 0.203 | 0.08449 | -0.02989 ± 0.00146 |
| 0113 | 8 | combined | 0.7382 | 29.937 | +2.110 ± 0.174 | 0.08277 | -0.03160 ± 0.00152 |

The gain fit improves LPIPS in all four cases. Refitting
the velocity output helps the eight-block H3 model, but both
FLUX.2 depths lose fidelity even though calibration RMS falls.
On FLUX.2 the second iteration more than doubles the initial
training RMS at depth eight. Prefer the simpler regression after
sampling. With the combined fit, retaining twelve layers recovers
0.82 and 0.95 dB from matched layer selection on H3 and FLUX.2.
At eight layers it recovers 2.415 and 2.110 dB. This still leaves
a large gap to the intact decoder. Use the adjusted gates and
combined readout for a timed RGB recovery test. Measure inference
cost and quality on Axis only after retraining.

[Gain fit](../../scripts/analysis/ar12_taiga/fit_gains.py) ·
[Velocity diagnostic](../../scripts/analysis/ar12_taiga/fit_velocity_output.py) ·
[Readout comparison](../../scripts/analysis/ar12_taiga/fit_medium_inputs.py).

### Round 16 results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0116](runs/run_0116.py) | h3 | 0074 | Photos at 256 | 2.0567 | 4.283 | 29.78 | 0.35 | 0.838 | 6.868 | 27,464 |
| [0117](runs/run_0117.py) | flux | 0075 | Photos at 256 | 0.5590 | 1.312 | 35.46 | 0.36 | 0.932 | 6.922 | 27,464 |
| [0118](runs/run_0118.py) | h3 | 0116 | Photos at 512 | 2.1591 | 4.477 | 29.72 | 0.34 | 0.836 | 6.816 | 27,240 |
| [0119](runs/run_0119.py) | flux | 0117 | Photos at 512 | 0.5712 | 1.474 | 35.25 | 0.44 | 0.934 | 6.845 | 27,536 |
| [0120](runs/run_0120.py) | h3 | 0116 | Mixed at 256 | 2.3605 | 4.602 | 29.75 | 0.34 | 0.831 | 6.848 | 27,752 |
| [0121](runs/run_0121.py) | flux | 0117 | Mixed at 256 | 0.6058 | 1.434 | 35.43 | 0.39 | 0.930 | 6.929 | 27,744 |
| [0122](runs/run_0122.py) | h3 | 0118 | Mixed at 512 | 2.5173 | 4.856 | 29.67 | 0.38 | 0.821 | 6.864 | 26,928 |
| [0123](runs/run_0123.py) | flux | 0119 | Mixed at 512 | 0.6593 | 1.699 | 35.16 | 0.52 | 0.926 | 7.019 | 26,512 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0116 | 0.694 | 0.833 | 1.018 | 6.6 | 12.00 | 439,424 | 1 | 11.486 |
| 0117 | 0.633 | 0.819 | 1.013 | 6.6 | 12.00 | 439,424 | 1 | 10.944 |
| 0118 | 0.703 | 0.831 | 1.029 | 6.5 | 11.90 | 108,960 | 1 | 11.486 |
| 0119 | 0.616 | 0.814 | 1.018 | 6.5 | 12.03 | 110,144 | 1 | 10.944 |
| 0120 | 0.834 | 0.836 | 1.019 | 6.7 | 12.12 | 444,032 | 9 | 11.486 |
| 0121 | 0.793 | 0.831 | 1.018 | 6.8 | 12.12 | 443,904 | 9 | 10.944 |
| 0122 | 0.846 | 0.816 | 1.036 | 6.5 | 11.76 | 107,712 | 9 | 11.486 |
| 0123 | 0.752 | 0.815 | 1.024 | 6.6 | 11.58 | 106,048 | 9 | 10.944 |


### Optimized replays · 16

Raw BF16 on Axis v1 1k at 1024². Direct WiT. No noise. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0116 | 2.0567 | 6.868 | eager | 6.868 | 2.0558 | -0.0008 | 29.78 | 4.851 | 304 |
| 0117 | 0.5590 | 6.922 | eager | 6.922 | 0.5588 | -0.0003 | 35.46 | 4.805 | 304 |
| 0118 | 2.1591 | 6.816 | eager | 6.816 | 2.1603 | +0.0012 | 29.72 | 4.810 | 304 |
| 0119 | 0.5712 | 6.845 | eager | 6.845 | 0.5715 | +0.0004 | 35.25 | 4.762 | 304 |
| 0120 | 2.3605 | 6.848 | eager | 6.848 | 2.3601 | -0.0004 | 29.75 | 4.843 | 304 |
| 0121 | 0.6058 | 6.929 | eager | 6.929 | 0.6065 | +0.0008 | 35.43 | 4.787 | 304 |
| 0122 | 2.5173 | 6.864 | eager | 6.864 | 2.5180 | +0.0006 | 29.67 | 4.850 | 304 |
| 0123 | 0.6593 | 7.019 | eager | 7.019 | 0.6591 | -0.0002 | 35.16 | 4.906 | 304 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0116 | 2.0558 | 4.285 | 29.783 | 0.838 | 0.351 | 0.9334 | 0.709 | 1.009 | 0.998 |
| 0117 | 0.5588 | 1.313 | 35.462 | 0.932 | 0.364 | 0.6716 | 0.712 | 1.015 | 1.012 |
| 0118 | 2.1603 | 4.473 | 29.717 | 0.836 | 0.344 | 0.9168 | 0.715 | 1.012 | 1.001 |
| 0119 | 0.5715 | 1.473 | 35.255 | 0.934 | 0.444 | 0.6542 | 0.708 | 1.016 | 1.012 |
| 0120 | 2.3601 | 4.602 | 29.746 | 0.831 | 0.336 | 1.0228 | 0.719 | 1.008 | 0.996 |
| 0121 | 0.6065 | 1.431 | 35.435 | 0.930 | 0.388 | 0.8339 | 0.719 | 1.015 | 1.012 |
| 0122 | 2.5180 | 4.857 | 29.668 | 0.821 | 0.380 | 1.0168 | 0.715 | 1.013 | 1.002 |
| 0123 | 0.6591 | 1.700 | 35.156 | 0.926 | 0.525 | 0.7872 | 0.711 | 1.018 | 1.014 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0116 | 0118 | +0.1044 | 0.0135 | -0.066 | 0.003 | 12.3% |
| 0116 | 0120 | +0.3042 | 0.0218 | -0.037 | 0.003 | 25.3% |
| 0118 | 0122 | +0.3577 | 0.0249 | -0.049 | 0.003 | 23.9% |
| 0120 | 0122 | +0.1579 | 0.0148 | -0.078 | 0.003 | 14.5% |
| 0074 | 0122 | +0.0331 | 0.0146 | -0.069 | 0.002 | 7.4% |
| h3_stock | 0116 | -0.4131 | 0.0592 | -0.002 | 0.018 | 50.8% |
| h3_stock | 0118 | -0.3086 | 0.0594 | -0.067 | 0.019 | 46.9% |
| h3_stock | 0120 | -0.1088 | 0.0645 | -0.038 | 0.018 | 47.3% |
| h3_stock | 0122 | +0.0491 | 0.0681 | -0.116 | 0.019 | 42.6% |
| 0117 | 0119 | +0.0128 | 0.0035 | -0.207 | 0.010 | 10.4% |
| 0117 | 0121 | +0.0478 | 0.0053 | -0.027 | 0.009 | 28.8% |
| 0119 | 0123 | +0.0876 | 0.0064 | -0.099 | 0.011 | 22.8% |
| 0121 | 0123 | +0.0525 | 0.0044 | -0.279 | 0.012 | 7.7% |
| 0075 | 0123 | +0.0327 | 0.0039 | -0.084 | 0.007 | 18.8% |
| flux_stock | 0117 | -0.1553 | 0.0136 | -1.104 | 0.025 | 5.5% |
| flux_stock | 0119 | -0.1425 | 0.0139 | -1.311 | 0.028 | 3.1% |
| flux_stock | 0121 | -0.1075 | 0.0139 | -1.131 | 0.025 | 5.2% |
| flux_stock | 0123 | -0.0549 | 0.0146 | -1.410 | 0.029 | 2.7% |

### Separating crop size from mix

Take the mean effect over both values of the other factor.
Interaction is the additional change from using both. In the
relative columns use log changes before averaging. The ratio
column compares FLUX.2 to H3, with the shared image covariance.
Report a local SE over images at fixed weights.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512² vs 256² | +0.1312 ± 0.0111 | +0.0327 ± 0.0030 | +5.88 ± 0.50 | +5.43 ± 0.55 | -0.43 ± 0.72 | -0.072 ± 0.003 | -0.243 ± 0.010 |
| Five sources vs photos | +0.3310 ± 0.0217 | +0.0677 ± 0.0053 | +15.67 ± 0.95 | +11.88 ± 0.95 | -3.28 ± 1.06 | -0.043 ± 0.003 | -0.063 ± 0.009 |
| Interaction | +0.0535 ± 0.0177 | +0.0398 ± 0.0050 | +1.53 ± 0.79 | +6.23 ± 0.86 | +4.63 ± 1.17 | -0.012 ± 0.002 | -0.072 ± 0.009 |

At this 40-minute budget both choices favor 256² crops from
the base photos for both encoders. 0116/17 reach 2.0558 and
0.5588 patch FID at 4.85 and 4.81 ms on the captured graph.
The native H3 and FLUX.2 decoders score 2.4689 and 0.7140.
The FLUX.2 reconstruction costs about 1.10 dB versus native.
This direct approach needs no flow or source-specific translator.

The large crop reduces the number of images per batch from
16 to four and changes feature resampling. Similar step counts
therefore give about four times as many image draws at 256².
The source mix also changes the resolution and the number of
distinct images. Neither effect isolates a causal property
of a single dataset. Both observations apply to direct
initialization from a 512-pair fit. Test the weighting on
existing models at all three efforts before applying it to
long training. Keep multiple image scales and all five sources.

## Round 16b · Gradient reach, history and compact readouts

All eight preflights passed. Train for 1,800 seconds per model.
As in Round 14, use the full mixture and multiscale frames,
all 1,000 Axis images for evaluation, raw BF16, seed 917 and
no HFF. High uses four calls at shift 1.25, correction 0.55
and unit noise. Medium uses one call at unit noise. Low uses no
noise.

### Compare with the first 30 minutes of 0102/03

Keep seed 63517, start from 0078/79, match LR 3e-06 and
warm up for 256 steps. Keep a constant rate thereafter.
The original 60-minute trials start decaying at 30 minutes.
Start the adversarial ramp at 180 seconds, reach full strength
at 540 seconds. Use 256² base crops with batch 4 and
a limit of 262,144 supervised pixels
per update.

* 0124/25 send gradients through the last 2 predictor
  evaluations. The 0102/03 control differentiates only the
  final call. Expect fewer updates at the same time budget.
* 0126/27 keep one gradient call and extend the DINOv2 feature
  moment history by changing the retention factor from 0.97 to
  0.995. The model weight moving average stays unchanged.

### Screen two faster efforts

0128/29 start from 0086/87 and continue at LR 6e-06,
seed 36551, crop 256² and batch 8
on the base photos. Use the DINOv2 token critic at a generator
weight ratio of 0.35 against the
VGG critic. Include a feature moment loss at 0.2 and phase loss.
Compare the entire continuation to 0086/87 and the different
readout in 0112/13. These comparisons change multiple variables.

0130 starts with H3 0094 (Low continuation).
0131 starts with FLUX.2 0067 (Low continuation).
For a channel reduction, fit the projection on 512 training
examples before fine-tuning. Use seed 36551, LR 0.00016,
crop 256² and batch 16 on base photos. Use phase
loss, a token critic weight ratio of 0.35
and feature moment loss at 0.2. The faster efforts decay LR
linearly to 1% over the second half of the run.

### Lowering the texture noise at inference

Raw BF16 optimized graph, Axis v1 1k native means at 1024².
Paired noise seed 917 and no HFF. 0086/87 use a single
prediction. 0106 uses two calls with shift 2/3 and correction
0.77. 0105 uses four with shift 1.25 and correction 0.55.
The paired change is the lower scale minus the default.

| Run | Noise | Patch FID | FID | PSNR | Gradient ratio | ms |
|---|---:|---:|---:|---:|---:|---:|
| 0086 | 1 | 1.3179 | 2.5904 | 31.093 | 0.868 | 21.96 |
| 0086 | 0.75 | 1.3754 | 2.5881 | 31.161 | 0.861 | 22.17 |
| 0106 | 1 | 1.1151 | 2.5987 | 31.019 | 0.899 | 91.69 |
| 0106 | 0.75 | 1.1332 | 2.5684 | 31.095 | 0.894 | 91.62 |
| 0087 | 1 | 0.5145 | 0.9933 | 36.077 | 0.933 | 21.90 |
| 0087 | 0.75 | 0.5124 | 0.9870 | 36.094 | 0.931 | 22.00 |
| 0105 | 1 | 0.3936 | 0.8618 | 36.660 | 0.954 | 124.11 |
| 0105 | 0.75 | 0.3934 | 0.8556 | 36.687 | 0.954 | 131.56 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0086 | 0086 σ0.75 | +0.0575 | 0.0060 | +0.068 | 0.001 | 99.5% |
| 0106 | 0106 σ0.75 | +0.0182 | 0.0037 | +0.076 | 0.001 | 99.8% |
| 0087 | 0087 σ0.75 | -0.0020 | 0.0009 | +0.017 | 0.001 | 83.5% |
| 0105 | 0105 σ0.75 | -0.0003 | 0.0006 | +0.027 | 0.000 | 98.4% |

Reducing noise to 0.75 improves PSNR on all four. On H3 it
hurts patch FID for both decoders. This reverses the small-crop
distance result for 0106. On FLUX.2 it is a near tie for 0105
and gives a small improvement on 0087. Keep unit noise for
training and continue to test the inference trade-off on FLUX.2.
A local image SE does not cover variation between runs or seeds.

### Low with the final RGB write fused

Compare the optimized direct graph with fused input packing
against the same graph with the additional RGB kernel.
Use the complete Axis v1 1k, raw BF16, seed 917, no noise or
HFF. Timed on RTX 5090. Each pair is on the same 1,000
images but timed in separate benchmark jobs.

| Run | Context ms | + RGB ms | Speed change | Patch FID | FID | PSNR |
|---|---:|---:|---:|---:|---:|---:|
| 0060 | 0.4174 | 0.3985 | +4.7% | 4.9371 | 7.0228 | 28.5280 |
| 0092 | 0.4165 | 0.3958 | +5.2% | 4.2499 | 6.3517 | 28.8445 |
| 0094 | 0.3419 | 0.3321 | +3.0% | 4.8607 | 6.7754 | 28.5841 |
| 0096 | 0.3912 | 0.3808 | +2.7% | 4.8276 | 6.7571 | 28.5916 |
| 0067 | 0.2978 | 0.2744 | +8.5% | 3.9938 | 5.4149 | 30.1659 |
| 0093 | 0.1718 | 0.1622 | +5.9% | 8.9125 | 14.8227 | 28.9494 |
| 0095 | 0.1317 | 0.1083 | +21.7% | 23.6023 | 34.3993 | 26.0232 |
| 0097 | 0.1627 | 0.1414 | +15.1% | 9.7958 | 14.5638 | 28.5189 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0060 fused | 0060 fused RGB | +0.0000 | 0.0000 | +0.000 | 0.000 | 0.0% |
| 0092 fused | 0092 fused RGB | +0.0000 | 0.0000 | +0.000 | 0.000 | 0.0% |
| 0094 fused | 0094 fused RGB | +0.0000 | 0.0000 | +0.000 | 0.000 | 0.0% |
| 0096 fused | 0096 fused RGB | +0.0000 | 0.0000 | -0.000 | 0.000 | 44.3% |
| 0067 fused | 0067 fused RGB | +0.0000 | 0.0000 | +0.000 | 0.000 | 52.4% |
| 0093 fused | 0093 fused RGB | +0.0000 | 0.0000 | +0.000 | 0.000 | 0.0% |
| 0095 fused | 0095 fused RGB | -0.0001 | 0.0001 | -0.000 | 0.000 | 18.8% |
| 0097 fused | 0097 fused RGB | -0.0001 | 0.0001 | +0.000 | 0.000 | 50.7% |

The paired PSNR changes round to zero at 0.001 dB. The patch
FID changes round to zero at 0.001. The most useful Low points
are 0094 on H3 and 0067 on FLUX.2, now at 0.332 and 0.274 ms.
Repeat the short timings after choosing the final weights.

### Measuring actual E4M3 projections

[GPU check](../../scripts/analysis/ar12_taiga/check_dense.py)
at 1024², RTX 5090. Use the 37 training inputs at positions
576–612. Time the optimized graph in shuffled order with three
blocks. Compare the last available mode in each row to BF16
using five paired images, seeds 917–921, at unit noise.
RMS and peak differences use unclipped levels on a 0–255 scale.
One call on a four-call model is a timing control. The gate
column fuses BF16 residual multiplication and addition.
For 0078–83 the E4M3 paths also use the fused gates.

| Run | Calls | BF16 ms | Gates | Input | Output | All | Latency saved | Max RMS | Max absolute |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0078 | 1 | 79.03 | 78.46 | 75.78 | 76.28 | 73.51 | 7.0% | 1.224 | 53.04 |
| 0078 | 4 | 125.95 | 124.32 | – | – | – | 1.3% | 0.415 | 16.19 |
| 0079 | 1 | 78.34 | 77.86 | 75.21 | 75.72 | 72.92 | 6.9% | 0.493 | 23.42 |
| 0079 | 4 | 133.91 | 132.15 | – | – | – | 1.3% | 0.261 | 9.42 |
| 0082 | 1 | 139.21 | 137.84 | 121.23 | 126.45 | 109.50 | 21.3% | 0.881 | 45.82 |
| 0083 | 1 | 141.30 | 139.80 | 125.06 | 127.06 | 111.89 | 20.8% | 0.452 | 16.37 |
| 0086 | 1 | 22.54 | – | 19.57 | 20.31 | 17.45 | 22.6% | 0.834 | 22.41 |
| 0087 | 1 | 22.27 | – | 19.26 | 20.10 | 17.15 | 23.0% | 0.466 | 9.21 |

Gate fusion alone on a full four-call predictor saves about
1.3%. The largest relative gains are the one-call Medium
readouts at 22–23%. Trial a portable graph with scales fitted
on full training frames and compare on all Axis images.
Continue to report BF16 timings and scores separately.

### Long training memory and command preflights

Use the 0115 and 0106 initial states, fresh optimizer and
critics. Capture each proposed shape before the 40 updates.
FLUX.2 0115 with a 64-pixel border and gradients through one
call peaks at 22.44 GiB for two 256² crops and 28.91 GiB for
three. A 512² target with this border exhausts memory in the
critic on a 31.36 GiB GPU. Choose the smaller targets. The
H3 0106 two-call gradient with eight 256² crops and no border
fits in 22.56 GiB. The new ranking objectives and the package
comparison command both passed GPU smoke tests on both sources.

### Reusing AR12 training settings

[adapt.py](../../scripts/pipelines/taiga/adapt.py) accepts a
trial number, such as `--recipe-run 0116`, together with the
new encoder's own initialization and screened manifest.
It copies the learning-rate schedule, pixel limits, loss
coefficients and solver settings. A manifest defines actual
sampling weights and crops. Compatible CLI overrides win.
[The manifest helper](../../scripts/analysis/ar12_taiga/adaptation_data.py)
reconstructs original data mixtures for the two AR12 encoders.
Only velocity training requires target Ay codes.

[check_settings.py --data](../../scripts/analysis/ar12_taiga/check_settings.py)
checked the supported plans through 0147. Of these 100 plans,
46 used a distribution objective, six a velocity objective,
two a token critic trainer, 30 the long schedule, 12 a fixed
crop mix and four the ranking trainer. Compared the ordered
training shards, shapes and sampling probabilities against
each original loader. Checked loss and optimizer settings,
gradient calls, transfer samplers and explicit overrides.
Also checked five initializations using real weights and the
four synthetic encoder layouts. This is a configuration check.
Training scores on a third encoder are still unknown.

The [viewer](../../scripts/analysis/ar12_taiga/viewer.html)
links each trained point to the commands to reconstruct its
lineage. It identifies portable schedules and compares against
the parent's same runtime variant where available. On earlier
experiments without an equivalent graph it labels the fallback.
On a 383-row snapshot, all 322 trained results opened correctly
at widths from 320 through 1,320 pixels. The 76 compatible
completed training stages exposed the recipe option.

### Matched graph replays for existing decoders

Capture deterministic references with the
[same batch-one replay path](../../scripts/analysis/ar12_taiga/reference_graph.py).
All 1,000 Axis v1 1k inputs at 1024², clean native encoder means,
direct decoding with the published weights and earlier precision,
no HFF. Time the graph with one image, including input copy and
owned RGB output. Keep the original measurements as independent
controls. Replaying one image at a time can change rounding relative
to larger batches.

| Method | Eager ms | Graph ms | Speedup | Eager patch FID | Graph patch FID | Graph FID | Graph dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniMax • stock | 46.272 | 44.965 | 1.03× | 2.4689 | 2.4689 | 4.3671 | 29.785 |
| TAEH3 | 5.664 | 5.458 | 1.04× | 14.8214 | 14.8231 | 11.5203 | 28.010 |
| Kijai • 512 preview | 2.032 | 1.490 | 1.36× | 40.4760 | 40.4609 | 27.1903 | 25.118 |
| Ostris | 46.800 | 44.843 | 1.04× | 2.9257 | 2.9257 | 2.8466 | 31.021 |
| BFL • stock | 172.958 | 172.425 | 1.00× | 0.7140 | 0.7128 | 0.7159 | 36.566 |
| BFL Small | 120.238 | 120.383 | 1.00× | 0.6804 | 0.6802 | 0.7813 | 36.534 |
| TAEF2 | 7.337 | 7.163 | 1.02× | 2.2518 | 2.2523 | 3.6215 | 32.872 |
| OpenMOSS SFT | 119.478 | 120.654 | 0.99× | 0.6808 | 0.6805 | 0.7830 | 36.534 |
| fal • tiny | 6.454 | 6.020 | 1.07× | 9.3858 | 9.3869 | 12.1615 | 27.691 |
| AcademiaSD | 6.458 | 5.894 | 1.10× | 53.0103 | 53.0260 | 19.7675 | 25.645 |

The captured stock H3 and FLUX.2 results are 2.4689 at 44.965 ms
and 0.7128 at 172.425 ms. TAEF2 at 2.2523 and 7.163 ms remains
a stronger fast external FLUX.2 alternative than its H3
counterpart. Direct WiT 0116/17 previously gave 2.0558 at
4.85 ms and 0.5588 at 4.81 ms. H3 Kijai gains the largest
proportion from replay but misses the quality target.

### Numerical preflight for optional transfer and FP8 kernels

An independent CUDA check on BF16 gates identified a rounding
change when Triton contracted a multiply followed by addition.
On the initial synthetic 128-channel input, 22.4% of values
differed from separate BF16 operations. Keep the earlier Round
16 inference timings with that implementation. Disable contraction
explicitly in the gate kernel for the upcoming FP8 tests.
[check_float8.py](../../scripts/analysis/ar12_taiga/check_float8.py)
now matches the two original operations exactly on both shapes,
both gates, with E4M3 quantization, clipping and scaled linear
layers checked separately. [check_host.py](../../scripts/analysis/ar12_taiga/check_host.py)
also passed round-trip copies on a non-default CUDA stream,
two frames, non-contiguous BF16 and FP32 regions, distinct
row pitches and unchanged exterior values.

## Round 16c · How little capacity is enough?

All eight preflights passed. 0130/31 are the continuation
controls for 0094 and 0067 respectively. Match their mixed
training procedure, rate 0.00016, warmup 384, seed
36551, crop 256² and batch 16 on base photos,
1,048,576 supervised pixels maximum and
1800 seconds per trial. Use VGG with Gram 0.6, a
16-pixel shift, phase penalty 1,
DINOv2 moments at 0.2 and a token critic at
0.35 times the VGG critic weight
of 0.01. All decoders retain full-frame affine context.
Score raw BF16 on all 1,000 Axis v1 1k images at 1024²,
direct, no sampling or HFF.

For each reduced residual block choose 3×3 input channel
groups independently in the second convolution using the
same 512 training rows. Keep the first projection of the
selected channels. The skip width stays at 128. For depth
changes instead, calibrate the first surviving convolution
from the same crops. Compare 0137/39 to 0065, acknowledging
that additional training, crop and critic also change.
Use 0093 as a zero-block, zero-trunk baseline with its original
60-minute budget.

| Run | Source | Initial | Change | Trunk depth | Trunk conv | Final scale |
|---|---|---|---|---:|---|---:|
| 0132 | h3 | 0094 | Narrow branch to 64 | 2 | keep | 4× |
| 0133 | flux | 0067 | Narrow branch to 64 | 2 | keep | 8× |
| 0134 | h3 | 0094 | Narrow branch to 32 | 2 | keep | 4× |
| 0135 | flux | 0067 | Narrow branch to 32 | 2 | keep | 8× |
| 0136 | h3 | 0094 | Narrow middle to 32 | 2 | keep | 4× |
| 0137 | flux | 0065 | 0 residual · keep trunk | 0 | keep | 4× |
| 0138 | h3 | 0094 | 1 residual · keep trunk | 1 | keep | 4× |
| 0139 | flux | 0065 | 1 residual · omit trunk | 1 | omit | 4× |

### Round 16b results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0124](runs/run_0124.py) | h3 | 0102 | Gradients through 2 calls | 1.2096 | 2.504 | 31.06 | 0.34 | 0.900 | 205.260 | 10,792 |
| [0125](runs/run_0125.py) | flux | 0103 | Gradients through 2 calls | 0.4205 | 0.944 | 36.51 | 0.35 | 0.956 | 203.188 | 10,856 |
| [0126](runs/run_0126.py) | h3 | 0102 | DINOv2 decay 0.995 | 1.1673 | 2.596 | 31.02 | 0.34 | 0.902 | 195.538 | 12,408 |
| [0127](runs/run_0127.py) | flux | 0103 | DINOv2 decay 0.995 | 0.4209 | 0.986 | 36.43 | 0.38 | 0.957 | 195.758 | 12,592 |
| [0128](runs/run_0128.py) | h3 | 0086 | One-call token critic | 1.2336 | 2.582 | 31.05 | 0.30 | 0.876 | 34.500 | 20,480 |
| [0129](runs/run_0129.py) | flux | 0087 | One-call token critic | 0.4901 | 0.974 | 36.07 | 0.33 | 0.941 | 34.233 | 20,536 |
| [0130](runs/run_0130.py) | h3 | 0094 | Low continuation | 4.6084 | 6.685 | 28.64 | 0.49 | 0.736 | 0.739 | 31,696 |
| [0131](runs/run_0131.py) | flux | 0067 | Low continuation | 3.4109 | 4.886 | 30.45 | 0.55 | 0.750 | 0.572 | 31,728 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0124 | 0.141 | 0.816 | 0.986 | 12.8 | 1.40 | 23,449 | 10 | 152.747 |
| 0125 | 0.037 | 0.773 | 1.003 | 12.8 | 1.41 | 23,602 | 10 | 153.028 |
| 0126 | 0.153 | 0.826 | 0.991 | 10.3 | 1.61 | 26,947 | 10 | 152.747 |
| 0127 | 0.045 | 0.788 | 1.003 | 10.3 | 1.63 | 27,321 | 10 | 153.028 |
| 0128 | 0.130 | 0.831 | 0.974 | 9.0 | 5.14 | 74,417 | 10 | 82.513 |
| 0129 | 0.139 | 0.803 | 1.015 | 9.0 | 5.16 | 74,635 | 10 | 82.802 |
| 0130 | 0.622 | 0.827 | 1.047 | 4.4 | 16.02 | 210,068 | 10 | 1.471 |
| 0131 | 1.403 | 0.836 | 1.169 | 4.4 | 16.04 | 210,339 | 10 | 1.112 |


### Optimized replays · 16b

Raw BF16 on Axis v1 1k at 1024². Four calls at shift 1.25 and correction 0.55 for High. Medium uses one. Both sample unit noise. Low is direct. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0124 | 1.2096 | 205.260 | eager | 205.260 | 1.2136 | +0.0039 | 31.06 | 130.499 | 1304 |
| 0125 | 0.4205 | 203.188 | eager | 203.188 | 0.4193 | -0.0012 | 36.51 | 128.833 | 1304 |
| 0126 | 1.1673 | 195.538 | eager | 195.538 | 1.1683 | +0.0010 | 31.03 | 124.105 | 1304 |
| 0127 | 0.4209 | 195.758 | eager | 195.758 | 0.4202 | -0.0007 | 36.43 | 124.238 | 1304 |
| 0128 | 1.2336 | 34.500 | eager | 34.500 | 1.2361 | +0.0025 | 31.05 | 22.393 | 284 |
| 0129 | 0.4901 | 34.233 | eager | 34.233 | 0.4899 | -0.0002 | 36.07 | 22.161 | 284 |
| 0130 | 4.6084 | 0.739 | eager | 0.739 | 4.6076 | -0.0007 | 28.64 | 0.363 | 44 |
| 0131 | 3.4109 | 0.572 | eager | 0.572 | 3.4109 | +0.0000 | 30.45 | 0.320 | 44 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0124 | 1.2136 | 2.512 | 31.062 | 0.900 | 0.336 | 0.1935 | 0.694 | 0.980 | 0.973 |
| 0125 | 0.4193 | 0.940 | 36.514 | 0.955 | 0.355 | 0.0333 | 0.680 | 1.001 | 0.998 |
| 0126 | 1.1683 | 2.610 | 31.026 | 0.901 | 0.348 | 0.2223 | 0.706 | 0.985 | 0.977 |
| 0127 | 0.4202 | 0.982 | 36.432 | 0.957 | 0.388 | 0.0380 | 0.684 | 1.000 | 0.997 |
| 0128 | 1.2361 | 2.590 | 31.053 | 0.876 | 0.305 | 0.0803 | 0.713 | 0.968 | 0.963 |
| 0129 | 0.4899 | 0.971 | 36.067 | 0.941 | 0.328 | 0.0970 | 0.701 | 1.011 | 1.008 |
| 0130 | 4.6076 | 6.687 | 28.639 | 0.736 | 0.493 | 1.0436 | 0.727 | 1.019 | 1.009 |
| 0131 | 3.4109 | 4.886 | 30.446 | 0.750 | 0.546 | 1.9798 | 0.732 | 1.177 | 1.168 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0102 30m | 0124 | +0.0453 | 0.0103 | -0.007 | 0.002 | 49.2% |
| 0102 30m | 0126 | +0.0001 | 0.0043 | -0.043 | 0.001 | 6.3% |
| 0124 | 0126 | -0.0452 | 0.0095 | -0.036 | 0.002 | 18.4% |
| 0086 | 0128 | -0.0817 | 0.0060 | -0.040 | 0.001 | 7.3% |
| 0112 | 0128 | +0.0495 | 0.0101 | +0.234 | 0.003 | 99.2% |
| 0094 | 0130 | -0.2530 | 0.0236 | +0.055 | 0.002 | 91.9% |
| h3_stock | 0128 | -1.2328 | 0.0506 | +1.269 | 0.018 | 99.3% |
| h3_stock | 0130 | +2.1388 | 0.1300 | -1.146 | 0.032 | 11.1% |
| 0103 30m | 0125 | +0.0029 | 0.0023 | +0.083 | 0.008 | 80.4% |
| 0103 30m | 0127 | +0.0038 | 0.0012 | +0.001 | 0.004 | 59.1% |
| 0125 | 0127 | +0.0009 | 0.0021 | -0.082 | 0.007 | 22.1% |
| 0087 | 0129 | -0.0246 | 0.0028 | -0.010 | 0.002 | 38.5% |
| 0113 | 0129 | -0.0179 | 0.0044 | +0.517 | 0.005 | 99.7% |
| 0067 | 0131 | -0.5828 | 0.0273 | +0.280 | 0.004 | 98.0% |
| flux_stock | 0129 | -0.2242 | 0.0130 | -0.499 | 0.022 | 18.8% |
| flux_stock | 0131 | +2.6969 | 0.1017 | -6.120 | 0.064 | 0.0% |

### Match time and schedule to the 0102/03 snapshots

Use the original raw 30-minute snapshots. These snapshots and
the comparison models are at peak LR after the same adversarial
ramp. The two changes are separate interventions, each against
the control. The reported paired SE is local to the 1,000
images with all weights and the validation draw fixed.

| Trial | Elapsed s | Steps | Patch FID | Whole FID | PSNR | ms |
|---|---:|---:|---:|---:|---:|---:|
| 0102 | 1801 | 12,432 | 1.1682 | 2.5943 | 31.069 | 126.20 |
| 0124 | 1801 | 10,792 | 1.2136 | 2.5120 | 31.062 | 130.50 |
| 0126 | 1800 | 12,408 | 1.1683 | 2.6105 | 31.026 | 124.10 |
| 0103 | 1801 | 12,608 | 0.4164 | 0.9753 | 36.431 | 125.09 |
| 0125 | 1800 | 10,856 | 0.4193 | 0.9402 | 36.514 | 128.83 |
| 0127 | 1801 | 12,592 | 0.4202 | 0.9818 | 36.432 | 124.24 |

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two gradient calls | +0.0453 ± 0.0103 | +0.0029 ± 0.0023 | +3.88 ± 0.88 | +0.69 ± 0.55 | -3.07 ± 0.97 | -0.007 ± 0.002 | +0.083 ± 0.008 |
| Moments at 0.995 | +0.0001 ± 0.0043 | +0.0038 ± 0.0012 | +0.01 ± 0.37 | +0.91 ± 0.29 | +0.90 ± 0.50 | -0.043 ± 0.001 | +0.001 ± 0.004 |

Training through two of four calls reduces update count by 13–14%.
The difference in patch FID is unfavorable on H3 by 4.4 paired
standard errors. FLUX.2 gains 0.083 dB but has no clear patch
FID gain. Both improve whole-image FID. Averaging DINOv2 features
with retention 0.995 gives a virtual tie on H3 and a 0.91% increase
in FLUX.2 patch FID. Keep the final-call gradient and 0.97
retention for RGB training at a fixed time budget. This test does
not identify which choice gives the best score per update.

### Medium and Low

The one-call Medium continuations beat 0086/87 by 0.0817 and
0.0246 patch FID with small PSNR costs. Both stay near 22 ms.
On FLUX.2 this overtakes even the two-call WiT 0113 by 0.0179
± 0.0044 and 0.517 ± 0.005 dB. It still trails the native
decoder by 0.499 dB and trails the higher capacity Taiga
models on patch FID. H3 retains a 0.0495 patch FID advantage
for the two-call path. Test a native skip and reduced depth
before choosing the longer training architecture.

Both compact previews improve on the previous starts. The
training changes include additional updates, a different LR
schedule and adversarial supervision. FLUX.2 0131 still has
measurable stride-eight structure. Retain the explicit phase
penalty for the long stage. Check narrowed and shallower networks
under identical timing and loss conventions.

### Preserve the final prediction time at three calls

With N calls and shift s, the last strictly positive time is
s / (N − 1 + s). Hold it at 5/17 by changing the shift from
5/4 at four calls to 5/6 at three. This test uses the existing
0078/79 weights, unit Gaussian noise, no HFF, raw optimized BF16
at seed 917 on Axis v1 1k. The two-call comparison uses the
previously calibrated correction and time 0.4.

| Trial | Calls | Shift | Correction | Median ms | Patch FID | Whole FID | PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0078 | 2 | 0.667 | 0.77 | 92.4 | 1.2931 | 2.9218 | 30.712 |
| 0078 | 3 | 1.250 | 0.55 | 108.9 | 1.2068 | 2.7406 | 30.870 |
| 0078 | 3 | 0.833 | 0.55 | 108.5 | 1.1555 | 2.5827 | 31.026 |
| 0078 | 4 | 1.250 | 0.55 | 123.7 | 1.1607 | 2.5678 | 31.024 |
| 0079 | 2 | 0.667 | 0.77 | 98.3 | 0.4197 | 1.0141 | 36.340 |
| 0079 | 3 | 1.250 | 0.55 | 107.9 | 0.4098 | 0.9728 | 36.388 |
| 0079 | 3 | 0.833 | 0.55 | 114.2 | 0.4034 | 0.9310 | 36.508 |
| 0079 | 4 | 1.250 | 0.55 | 123.2 | 0.4044 | 0.9319 | 36.502 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0078 | 0078 3× | +0.0462 | 0.0083 | -0.153 | 0.003 | 0.2% |
| 0078 3× | 0078 3× aligned | -0.0513 | 0.0077 | +0.156 | 0.003 | 100.0% |
| 0078 | 0078 3× aligned | -0.0051 | 0.0026 | +0.002 | 0.000 | 56.0% |
| 0078 2× 0.77 | 0078 3× aligned | -0.1375 | 0.0141 | +0.314 | 0.006 | 99.9% |
| 0079 | 0079 3× | +0.0053 | 0.0014 | -0.114 | 0.006 | 15.6% |
| 0079 3× | 0079 3× aligned | -0.0064 | 0.0013 | +0.119 | 0.005 | 92.5% |
| 0079 | 0079 3× aligned | -0.0011 | 0.0006 | +0.005 | 0.001 | 72.9% |
| 0079 2× 0.77 | 0079 3× aligned | -0.0163 | 0.0019 | +0.168 | 0.006 | 94.9% |

Keeping the original shift after shortening loses 0.153 and
0.114 dB. Matching the last time recovers both and slightly
improves the patch FID point estimates against four calls by
0.0051 ± 0.0026 and 0.0011 ± 0.0006. The main result is
preservation at lower cost. The small point improvements
could depend on the seed or weights. Check the 502M pretrained
model separately before its long training stage.

### Allocate independent Low output during the final projection

[check_projection.py](../../scripts/analysis/ar12_taiga/check_projection.py)
used 37 training images at 1024², direct BF16, 5090, nine
shuffled timing blocks per model. Compare copying a captured
RGB result to ending the graph before projection, then computing
the final convolution, shuffle and output scaling into new storage
on the same stream. Absolute times are medians of the block medians.
Change is the median of paired differences.

| Trial | Copy μs | Fresh μs | Change μs | Blocks faster | Graph pool MiB | New pool MiB |
|---|---:|---:|---:|---:|---:|---:|
| 0060 | 398.9 | 397.7 | -1.0 | 9/9 | 62 | 62 |
| 0067 | 269.5 | 268.0 | -1.8 | 9/9 | 42 | 22 |
| 0092 | 393.4 | 391.4 | -2.0 | 9/9 | 62 | 62 |
| 0093 | 160.1 | 158.0 | -2.3 | 9/9 | 42 | 42 |
| 0094 | 329.6 | 326.2 | -3.3 | 9/9 | 42 | 22 |
| 0096 | 380.5 | 379.0 | -1.5 | 9/9 | 42 | 42 |
| 0130 | 327.9 | 324.7 | -3.2 | 9/9 | 42 | 22 |
| 0131 | 270.9 | 270.0 | -1.1 | 9/9 | 42 | 22 |

The fresh projection has a lower median on all eight. The graph
pool on 0130/31 drops from 42 to 22 MiB. Call-time memory still
includes 12 MiB of result storage. All 37 images and a second
608 × 720 check with eight images per trial passed exact pixel
and stride comparisons on alternating streams with every result
kept alive. Use this path for future Low context+RGB benchmarks.
Preserve earlier graph results. The fresh allocation is recorded
with `fresh_rgb=true`.

### Three-call transfer across model sizes

Test the previous aligned shortening on the four-call
continuations 0102/03, 0104/05, 0110/11 and 0114/15 with no
weight changes. Preserve unit noise and correction 0.55, shift
from 1.25 to 5/6. For the 502M model also check the previously
calibrated two-call sampler with shift 2/3 and correction 0.77.
Compare the raw BF16 optimized graphs on Axis v1 1k, 1024²,
seed 917, no HFF. Reserve the second 1,000 image validation set
for the frozen selections.

### Numerical checks before the last short comparisons

The optional [host-resident path](../../src/stdev/pipelines/taiga/host.py)
keeps full-frame conditioning, solver updates and input
storage in CPU RAM. A [tiled CPU check](../../scripts/analysis/ar12_taiga/check_streamed.py)
on synthetic and pretrained examples with the same explicit
noise gave at most 2.81e−6 absolute error in unit RGB against
full-image FP32. Two and four blocks per transfer passed,
including true boundaries and odd tile counts, without mutating
means or noise. Six exported trial weights also passed independent
PNG comparisons from an extracted runtime package. GPU 4K and
8K memory checks are next.

The [feature objective test](../../scripts/analysis/ar12_taiga/check_moments.py)
matches the gradient of a direct eigendecomposition to less than
2e−19 maximum absolute error in FP64 on synthetic 128-channel
groups at 256 and 1,024 sites. In FP32 the largest relative
error of the reconstructed covariance is 2.23e−5 across synthetic
matrices with effective ranks 6, 32 or 256. The eight proposed
training starts through 0171 matched the reference weight
signatures. The portable training driver checked schedules,
ordered data and sampling probabilities for all 24 plans
from 0148 to 0171, including 128-channel settings.

### Round 16c results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0132](runs/run_0132.py) | h3 | 0094 | Narrow branch to 64 | 5.0089 | 7.040 | 28.51 | 0.52 | 0.729 | 0.674 | 31,776 |
| [0133](runs/run_0133.py) | flux | 0067 | Narrow branch to 64 | 4.0490 | 5.876 | 30.15 | 0.58 | 0.737 | 0.570 | 32,088 |
| [0134](runs/run_0134.py) | h3 | 0094 | Narrow branch to 32 | 5.4774 | 7.477 | 28.36 | 0.54 | 0.718 | 0.689 | 32,192 |
| [0135](runs/run_0135.py) | flux | 0067 | Narrow branch to 32 | 4.9958 | 7.148 | 29.82 | 0.59 | 0.718 | 0.562 | 32,704 |
| [0136](runs/run_0136.py) | h3 | 0094 | Narrow middle to 32 | 4.8596 | 6.792 | 28.56 | 0.50 | 0.727 | 0.670 | 32,024 |
| [0137](runs/run_0137.py) | flux | 0065 | 0 residual · keep trunk | 4.4098 | 7.907 | 30.36 | 0.63 | 0.775 | 0.508 | 32,352 |
| [0138](runs/run_0138.py) | h3 | 0094 | 1 residual · keep trunk | 5.7458 | 7.587 | 28.26 | 0.53 | 0.712 | 0.626 | 31,928 |
| [0139](runs/run_0139.py) | flux | 0065 | 1 residual · omit trunk | 3.4721 | 6.303 | 30.62 | 0.59 | 0.770 | 0.573 | 31,792 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0132 | 0.647 | 0.833 | 1.052 | 4.4 | 16.06 | 210,671 | 10 | 1.175 |
| 0133 | 1.450 | 0.847 | 1.163 | 4.4 | 16.22 | 212,989 | 10 | 0.817 |
| 0134 | 0.645 | 0.829 | 1.056 | 4.4 | 16.28 | 213,758 | 10 | 1.028 |
| 0135 | 1.435 | 0.848 | 1.164 | 4.4 | 16.53 | 217,271 | 10 | 0.669 |
| 0136 | 0.622 | 0.845 | 1.057 | 4.4 | 16.19 | 212,507 | 10 | 1.309 |
| 0137 | 1.078 | 0.835 | 1.109 | 4.4 | 16.36 | 214,844 | 10 | 0.623 |
| 0138 | 0.655 | 0.833 | 1.057 | 4.4 | 16.14 | 211,847 | 10 | 1.175 |
| 0139 | 1.085 | 0.835 | 1.108 | 4.4 | 16.07 | 210,811 | 10 | 0.770 |


### Optimized replays · 16c

Raw BF16 on Axis v1 1k at 1024². All ten preview decoders are direct and deterministic. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0132 | 5.0089 | 0.674 | eager | 0.674 | 5.0090 | +0.0001 | 28.51 | 0.305 | 44 |
| 0133 | 4.0490 | 0.570 | eager | 0.570 | 4.0493 | +0.0003 | 30.15 | 0.260 | 44 |
| 0134 | 5.4774 | 0.689 | eager | 0.689 | 5.4775 | +0.0001 | 28.36 | 0.280 | 44 |
| 0135 | 4.9958 | 0.562 | eager | 0.562 | 4.9957 | -0.0001 | 29.82 | 0.237 | 44 |
| 0136 | 4.8596 | 0.670 | eager | 0.670 | 4.8595 | -0.0001 | 28.56 | 0.321 | 44 |
| 0137 | 4.4098 | 0.508 | eager | 0.508 | 4.4098 | -0.0001 | 30.36 | 0.226 | 44 |
| 0138 | 5.7458 | 0.626 | eager | 0.626 | 5.7456 | -0.0002 | 28.26 | 0.298 | 44 |
| 0139 | 3.4721 | 0.573 | eager | 0.573 | 3.4722 | +0.0000 | 30.62 | 0.264 | 44 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0132 | 5.0090 | 7.042 | 28.506 | 0.729 | 0.519 | 1.0508 | 0.731 | 1.017 | 1.008 |
| 0133 | 4.0493 | 5.876 | 30.152 | 0.737 | 0.582 | 1.9788 | 0.739 | 1.176 | 1.166 |
| 0134 | 5.4775 | 7.478 | 28.361 | 0.718 | 0.541 | 1.0395 | 0.731 | 1.018 | 1.010 |
| 0135 | 4.9957 | 7.148 | 29.817 | 0.718 | 0.586 | 1.9554 | 0.745 | 1.174 | 1.164 |
| 0136 | 4.8595 | 6.795 | 28.564 | 0.727 | 0.504 | 1.0648 | 0.741 | 1.024 | 1.015 |
| 0137 | 4.4098 | 7.908 | 30.355 | 0.775 | 0.627 | 1.4829 | 0.735 | 1.094 | 1.085 |
| 0138 | 5.7456 | 7.588 | 28.260 | 0.712 | 0.530 | 1.0548 | 0.737 | 1.024 | 1.016 |
| 0139 | 3.4722 | 6.305 | 30.616 | 0.770 | 0.593 | 1.5168 | 0.739 | 1.093 | 1.085 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0130 | 0132 | +0.4013 | 0.0206 | -0.132 | 0.002 | 1.2% |
| 0130 | 0134 | +0.8698 | 0.0371 | -0.277 | 0.005 | 1.9% |
| 0132 | 0134 | +0.4685 | 0.0252 | -0.145 | 0.003 | 3.9% |
| 0130 | 0136 | +0.2519 | 0.0249 | -0.074 | 0.002 | 6.5% |
| 0130 | 0138 | +1.1379 | 0.0453 | -0.378 | 0.005 | 1.2% |
| 0136 | 0138 | +0.8860 | 0.0438 | -0.304 | 0.005 | 1.5% |
| h3_stock | 0132 | +2.5401 | 0.1396 | -1.278 | 0.034 | 9.5% |
| h3_stock | 0134 | +3.0086 | 0.1514 | -1.423 | 0.036 | 8.4% |
| h3_stock | 0136 | +2.3906 | 0.1382 | -1.220 | 0.034 | 10.3% |
| h3_stock | 0138 | +3.2767 | 0.1603 | -1.524 | 0.036 | 7.2% |
| 0131 | 0133 | +0.6384 | 0.0216 | -0.294 | 0.004 | 0.1% |
| 0131 | 0135 | +1.5848 | 0.0461 | -0.629 | 0.010 | 0.0% |
| 0133 | 0135 | +0.9464 | 0.0327 | -0.335 | 0.006 | 0.8% |
| 0065 | 0137 | +2.1056 | 0.0924 | -0.996 | 0.022 | 0.8% |
| 0065 | 0139 | +1.1680 | 0.0346 | -0.734 | 0.016 | 0.9% |
| 0093 | 0137 | -4.5026 | 0.1419 | +1.406 | 0.025 | 100.0% |
| 0093 | 0139 | -5.4402 | 0.1946 | +1.667 | 0.033 | 100.0% |
| 0137 | 0139 | -0.9376 | 0.0727 | +0.261 | 0.010 | 87.0% |
| flux_stock | 0133 | +3.3353 | 0.1161 | -6.414 | 0.066 | 0.0% |
| flux_stock | 0135 | +4.2817 | 0.1365 | -6.749 | 0.069 | 0.0% |
| flux_stock | 0137 | +3.6957 | 0.1169 | -6.211 | 0.063 | 0.0% |
| flux_stock | 0139 | +2.7581 | 0.0856 | -5.949 | 0.062 | 0.0% |

### Fuse the Low input and RGB projections

Use the same 1,000 Axis v1 1k reconstructions at 1024² and the
same raw BF16 weights for each implementation. The standard
optimized graph returns a clone. The fused version packs the
native means while pooling the global descriptor. Its RGB kernel
follows the graph on the calling stream and produces a fresh
output. Compare median and p95 of 31 synchronized batch-one
calls after six warmups on RTX 5090. The graph pool excludes
resident weights and the new returned pixels. No HFF or noise.

| Run | Parameters | Standard ms | Fused ms | Fused p95 | Pool MiB | Patch FID | Whole FID | PSNR | Phase RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0130 | 1,470,512 | 0.3634 | 0.3288 | 0.3417 | 22.0 | 4.6076 | 6.687 | 28.639 | 1.044 |
| 0132 | 1,175,472 | 0.3051 | 0.2748 | 0.2861 | 22.0 | 5.0089 | 7.042 | 28.506 | 1.051 |
| 0134 | 1,027,952 | 0.2802 | 0.2525 | 0.2661 | 24.0 | 5.4775 | 7.478 | 28.361 | 1.040 |
| 0136 | 1,309,104 | 0.3207 | 0.2995 | 0.3162 | 22.0 | 4.8596 | 6.795 | 28.564 | 1.065 |
| 0138 | 1,175,344 | 0.2979 | 0.2681 | 0.2806 | 22.0 | 5.7456 | 7.588 | 28.260 | 1.055 |
| 0131 | 1,111,616 | 0.3197 | 0.2702 | 0.2767 | 22.0 | 3.4108 | 4.886 | 30.446 | 1.980 |
| 0133 | 816,576 | 0.2595 | 0.2186 | 0.2347 | 22.0 | 4.0494 | 5.876 | 30.152 | 1.979 |
| 0135 | 669,056 | 0.2367 | 0.1896 | 0.2006 | 24.0 | 4.9957 | 7.148 | 29.817 | 1.955 |
| 0137 | 622,768 | 0.2261 | 0.1913 | 0.1993 | 22.0 | 4.4097 | 7.909 | 30.355 | 1.483 |
| 0139 | 770,352 | 0.2642 | 0.2248 | 0.2328 | 42.0 | 3.4721 | 6.305 | 30.616 | 1.517 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0130 | 0130 fused RGB | -0.0001 | 0.0001 | +0.000 | 0.000 | 0.5% |
| 0132 | 0132 fused RGB | -0.0001 | 0.0001 | -0.000 | 0.000 | 0.5% |
| 0134 | 0134 fused RGB | -0.0000 | 0.0001 | -0.000 | 0.000 | 0.5% |
| 0136 | 0136 fused RGB | +0.0001 | 0.0001 | +0.000 | 0.000 | 0.5% |
| 0138 | 0138 fused RGB | +0.0000 | 0.0001 | +0.000 | 0.000 | 0.5% |
| 0094 fused RGB | 0130 fused RGB | -0.2531 | 0.0236 | +0.055 | 0.002 | 91.9% |
| 0094 fused RGB | 0132 fused RGB | +0.1482 | 0.0267 | -0.078 | 0.002 | 7.1% |
| 0094 fused RGB | 0134 fused RGB | +0.6167 | 0.0375 | -0.223 | 0.005 | 2.8% |
| 0094 fused RGB | 0136 fused RGB | -0.0011 | 0.0314 | -0.020 | 0.002 | 39.3% |
| 0094 fused RGB | 0138 fused RGB | +0.8849 | 0.0426 | -0.324 | 0.005 | 1.3% |
| 0131 | 0131 fused RGB | -0.0001 | 0.0001 | +0.000 | 0.000 | 51.9% |
| 0133 | 0133 fused RGB | +0.0001 | 0.0001 | +0.000 | 0.000 | 55.7% |
| 0135 | 0135 fused RGB | +0.0000 | 0.0001 | -0.000 | 0.000 | 53.6% |
| 0137 | 0137 fused RGB | -0.0000 | 0.0000 | +0.000 | 0.000 | 0.3% |
| 0139 | 0139 fused RGB | -0.0000 | 0.0001 | +0.000 | 0.000 | 0.4% |
| 0067 fused RGB | 0131 fused RGB | -0.5831 | 0.0273 | +0.280 | 0.004 | 98.0% |
| 0067 fused RGB | 0133 fused RGB | +0.0556 | 0.0227 | -0.014 | 0.004 | 45.8% |
| 0067 fused RGB | 0135 fused RGB | +1.0019 | 0.0294 | -0.349 | 0.008 | 7.0% |
| 0067 fused RGB | 0137 fused RGB | +0.4158 | 0.1059 | +0.189 | 0.021 | 72.9% |
| 0067 fused RGB | 0139 fused RGB | -0.5217 | 0.0571 | +0.450 | 0.013 | 89.3% |

### Which layers are worth keeping?

On H3, 0136 halves the stride-four features from 64 to 32.
It nearly matches the quality of the original 0094
(−0.0011 ± 0.0314 paired patch FID) at 0.300 ms with
the new projection. Against the identically trained 0130 it
costs 0.2519 patch FID. Halving the internal channels of
both residual blocks in 0132 is 25 µs faster, at 5.0089.
Dropping one block in 0138 has almost the same latency and
gives up another 0.737 patch FID. Keep the two skips.

On FLUX.2, 0135 and 0137 differ by just 1.7 µs in the
single timing block. The latter retains the 4× final head,
keeps the trunk projection and drops both residual blocks.
It gains 0.586 patch FID and 0.538 dB over 0135. Its
whole-image FID is 0.76 higher. It has 0.590 patch FID
to spare below 5 on this set where 0135 has only 0.004.
The FLUX.2 phases still show more periodicity than H3.
0137 and 0139 descend from 0065, hence comparisons against
0131/33/35 include changes to the training path.

The fused projection shifts patch FID by about 0.0001 or
less across these ten sets of weights. Carry it forward.
Try a second channel fit on the new models, starting with
the same stage as 0136. Reserve final judgments on speed
for the shuffled repeats.

## Round 16d · Separate DINOv2 statistics from token classification

All eight preflights passed. Factor the two DINOv2 losses when
starting from Ay WiT and 512 calibration examples. Use the exact
settings of 0120/21. No source-specific translator, no HFF,
frozen clean native means, no other targets. Compare training
from the same initialization at equal time. Changes in step
count and number of examples seen are part of this comparison.
Use the five-source mix at fixed 256², batch 16, learning rate
0.00016 with 512 updates of warmup, 40 minutes,
seed 78751. Supervise with signed L1, perceptual VGG at 0.25,
Gram at 0.6, three VGG feature heads at generator weight 0.01.
The token critic weight when used is 0.35 times this value.
Use the same paired feature jitter with a 16-pixel span.

| Runs | DINOv2 moments | Token critic |
|---|---:|---|
| 0140/41 | 0 | none |
| 0120/21 | 0.2 | none |
| 0142/43 | 0 | hinge |
| 0144/45 | 0.2 | hinge |
| 0146/47 | 0.2 | 50% ranking plus 50% hinge |

For each corresponding patch token, add a
[ranking loss](paired_head_v1.py) of softplus(fake − real).
Keep the generator score linear. The discriminator derivatives
match the existing hinge at zero logits. A
[gradient test](../../scripts/analysis/ar12_taiga/check_ranking.py)
verified equality of all metrics and gradients with zero ranking.
Adjusting the ranking mix changed only the discriminator gradient
of this head, while disabling moments only changed the generator
update and moment term at fixed parameters. Check all 1,000
Axis v1 1k reconstructions at 1024² in raw BF16, direct, no noise.

### Tiled transfers and memory on 4K photos

On one real landscape and one portrait 4K photograph from the
reserved large-image test, keep one full CUDA noise field per
image and use the same clean encoder means and the same global
feature maps. Seed 917, no HFF. Use optimized, raw packaged
BF16 decoders on RTX 5090, four calls with shift 1.25 and
correction 0.55 in 0078/79 and 0083, one call in 0086/87,
unit noise, 512-pixel cores and CPU output. Compare a full
render with [moving features to CPU](../../scripts/analysis/ar12_taiga/check_host.py)
between groups of consecutive layers. Each configuration gets
one warmup. Shuffle order before timing each block. Use the
median time and highest temporary PyTorch allocation. The block
count is small, particularly for 0083.

The first comparison changes only the transfer implementation.
Page-locked memory with pitched CUDA copies gives identical
pixels to regular host buffers at four blocks in every case.
The final columns select the fastest group size from this
small screen, with MAE in RGB byte levels against full-frame.

| Run | Frame | Four blocks ms | Pinned ms | Speedup | Best group | Best ms | Best extra MiB | MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0078 | portrait | 2730.1 | 1789.1 | 1.53× | 2 | 1733.4 | 365 | 0.138 |
| 0078 | landscape | 2929.6 | 1835.6 | 1.60× | 2 | 1756.7 | 365 | 0.182 |
| 0079 | portrait | 2970.4 | 1788.4 | 1.66× | 2 | 1750.4 | 365 | 0.105 |
| 0079 | landscape | 2724.6 | 1817.5 | 1.50× | 2 | 1768.8 | 365 | 0.132 |
| 0083 | portrait | 8093.8 | 5938.8 | 1.36× | 2 | 5263.6 | 365 | 0.088 |
| 0083 | landscape | 8119.1 | 5760.4 | 1.41× | 2 | 5169.8 | 365 | 0.109 |
| 0086 | landscape | 652.4 | 410.4 | 1.59× | 2 | 407.7 | 211 | 0.139 |
| 0087 | landscape | 656.2 | 433.0 | 1.52× | 4 | 433.0 | 231 | 0.106 |

Here are all the group sizes with page-locked memory. The
maximum and MAE refer to individual unclipped RGB channel
differences on the byte scale. Seam MAE measures the change in
the across-tile gradient. PSNR change is relative to full
decoding with a common original.

| Run | Frame | Group | Calls | ms | Extra MiB | MAE | Max | Seam MAE | Δ PSNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0078 | portrait | 1 | 2 | 2010.7 | 365 | 0.138 | 10.15 | 0.203 | -0.0002 |
| 0078 | portrait | 2 | 2 | 1733.4 | 365 | 0.138 | 15.36 | 0.200 | -0.0006 |
| 0078 | portrait | 4 | 2 | 1789.1 | 365 | 0.137 | 10.65 | 0.202 | -0.0009 |
| 0078 | portrait | 6 | 2 | 1909.3 | 365 | 0.137 | 10.58 | 0.201 | -0.0002 |
| 0078 | landscape | 1 | 2 | 2055.7 | 365 | 0.182 | 14.69 | 0.249 | -0.0003 |
| 0078 | landscape | 2 | 2 | 1756.7 | 365 | 0.182 | 18.93 | 0.250 | -0.0002 |
| 0078 | landscape | 4 | 2 | 1835.6 | 365 | 0.182 | 14.07 | 0.253 | -0.0005 |
| 0078 | landscape | 6 | 2 | 1956.9 | 365 | 0.182 | 11.77 | 0.249 | -0.0002 |
| 0079 | portrait | 1 | 2 | 2073.8 | 365 | 0.105 | 6.60 | 0.163 | +0.0027 |
| 0079 | portrait | 2 | 2 | 1750.4 | 365 | 0.105 | 7.10 | 0.162 | +0.0024 |
| 0079 | portrait | 4 | 2 | 1788.4 | 365 | 0.105 | 9.46 | 0.161 | +0.0025 |
| 0079 | portrait | 6 | 2 | 1902.1 | 365 | 0.105 | 6.10 | 0.162 | +0.0024 |
| 0079 | landscape | 1 | 2 | 2095.6 | 365 | 0.132 | 8.72 | 0.194 | +0.0001 |
| 0079 | landscape | 2 | 2 | 1768.8 | 365 | 0.132 | 12.20 | 0.194 | +0.0007 |
| 0079 | landscape | 4 | 2 | 1817.5 | 365 | 0.131 | 12.45 | 0.194 | +0.0001 |
| 0079 | landscape | 6 | 2 | 1940.6 | 365 | 0.131 | 9.09 | 0.194 | +0.0003 |
| 0083 | portrait | 2 | 1 | 5263.6 | 365 | 0.088 | 5.98 | 0.138 | +0.0014 |
| 0083 | portrait | 4 | 1 | 5938.8 | 407 | 0.088 | 5.14 | 0.136 | +0.0003 |
| 0083 | landscape | 2 | 1 | 5169.8 | 365 | 0.109 | 5.48 | 0.165 | +0.0002 |
| 0083 | landscape | 4 | 1 | 5760.4 | 407 | 0.108 | 5.85 | 0.163 | +0.0001 |
| 0086 | landscape | 1 | 3 | 475.2 | 211 | 0.139 | 5.23 | 0.187 | +0.0005 |
| 0086 | landscape | 2 | 3 | 407.7 | 211 | 0.139 | 5.23 | 0.187 | +0.0005 |
| 0086 | landscape | 4 | 3 | 410.4 | 224 | 0.138 | 5.23 | 0.188 | +0.0004 |
| 0086 | landscape | 6 | 3 | 438.8 | 272 | 0.138 | 5.29 | 0.189 | +0.0004 |
| 0086 | landscape | 8 | 3 | 487.8 | 326 | 0.138 | 6.23 | 0.187 | +0.0003 |
| 0087 | landscape | 1 | 3 | 564.5 | 214 | 0.106 | 2.86 | 0.151 | +0.0007 |
| 0087 | landscape | 2 | 3 | 448.7 | 214 | 0.106 | 2.86 | 0.152 | +0.0008 |
| 0087 | landscape | 4 | 3 | 433.0 | 231 | 0.106 | 2.74 | 0.152 | +0.0004 |
| 0087 | landscape | 6 | 3 | 454.4 | 278 | 0.106 | 2.15 | 0.151 | +0.0004 |
| 0087 | landscape | 8 | 3 | 494.7 | 333 | 0.106 | 2.49 | 0.151 | +0.0007 |

Pinned transfers cut latency on all eight inputs at fixed
grouping. Two blocks per group gives the fastest time on
seven and ties or improves on four for peak allocation.
Use two and page-locked transfers for the large-image study
of the final models. Leave the public default at four and
regular memory, so inference can run without reserving
page-locked RAM. The 1,024² benchmark is full-frame.

### Keep the solver and native means in system memory

[Host-resident state](../../scripts/analysis/ar12_taiga/check_state.py)
uses the same packages, plus H3 four-call 0082 and deterministic
0088/89, 0067 and 0094. Compare to full-frame GPU inference
with an identical field at seed 917 for the 4K landscape.
Then repeat the allocation check on an 8K mosaic of four
4K native means. Set cores to 512 and use four blocks between
pinned transfers where applicable. One cold call per shape.
Times include first use of shape-specific kernels and CPU
output. The common CUDA field was copied to CPU before the
measurement for matching. It can be sampled on CPU directly
for new generations. Peak includes resident weights. Extra
memory counts only new PyTorch GPU allocations during each
call. The last four error columns are 4K only. The 8K mosaic
has no paired ground truth.

| Run | Frame | 4K peak MiB | 4K extra | 8K peak MiB | 8K extra | 4K ms | 8K ms | 4K MAE | 4K max | 4K seam MAE | 4K Δ dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0067 | landscape | 42 | 8 | 42 | 8 | 3485 | 1024 | 0.000 | 1.49 | 0.001 | +0.0000 |
| 0078 | landscape | 674 | 341 | 674 | 341 | 2631 | 9446 | 0.187 | 14.57 | 0.258 | -0.0001 |
| 0079 | landscape | 674 | 341 | 674 | 341 | 2753 | 9566 | 0.132 | 14.94 | 0.195 | +0.0001 |
| 0082 | landscape | 1440 | 341 | 1440 | 341 | 7264 | 27045 | 0.128 | 9.21 | 0.181 | +0.0000 |
| 0083 | landscape | 1441 | 341 | 1441 | 341 | 7111 | 26690 | 0.108 | 6.10 | 0.162 | +0.0001 |
| 0086 | landscape | 358 | 166 | 358 | 166 | 1123 | 6986 | 0.144 | 4.48 | 0.195 | +0.0001 |
| 0087 | landscape | 358 | 166 | 358 | 166 | 1278 | 6149 | 0.107 | 2.24 | 0.151 | +0.0004 |
| 0088 | landscape | 264 | 196 | 264 | 196 | 1330 | 1439 | 0.076 | 2.74 | 0.120 | -0.0000 |
| 0089 | landscape | 265 | 196 | 265 | 196 | 582 | 1212 | 0.066 | 1.49 | 0.109 | +0.0001 |
| 0094 | landscape | 44 | 10 | 44 | 10 | 4442 | 1163 | 0.006 | 1.49 | 0.010 | +0.0000 |

All ten tests have the same rounded MiB at 4K and 8K. The
largest allocation is 1,441 MiB in 0083, including about
1,100 MiB of weights. The largest mean change is 0.187 of
a level. Individual channel differences reach about 15 levels,
so mean agreement does not imply identity. This mode trades
host RAM and more copies for bounded GPU memory. Do not infer
end-to-end speed at steady state from these cold times.

### Before choosing Low for the long stage

Test the input width of the 4× projection. Reserve
0172–0179 ahead of the long stages. The control on H3 is
0132, just above the target, and on FLUX.2 it is 0137.
Try 32 and 16 channels, comparing at matched clocks.
Two secondary starts, 0134 and 0139, test the 32-channel
setting with different earlier layers. Fitting the projection
on 512 screened training pairs gives RGB RMS differences
of 2.80–2.84 byte levels on H3 and 4.08–4.09 on FLUX.2
for the 32-channel models on 64 held-out training examples.
At 16 channels these increase to 6.43 and 8.32 for
the main starts. Full and tiled CPU FP32 results match
within 1.61e−6 on the fitting checks. The eight training
models also passed rectangular forward and gradient checks.

### Increasing the number of predictions after two-call tuning

[Compare](../../scripts/analysis/ar12_taiga/more_calls.py) 0106/07
and 0112/13, the 103M predictor with Ay High or a WiT readout,
all trained at two calls with shift 2/3 and correction 0.77.
Raw BF16, no HFF, identical Gaussian noise with CPU seed
3812. Use 48 screened training images at rows 576–623.
Condition each 384² region on the full 1024² latent frame and
score its 256² center. Compare nine schedules using VGG LPIPS,
PSNR, absolute error, mean color bias and gradient RMS ratio.

Test a different correction alone, then add one or two
steps. For the longer trajectories, compare holding the shift
fixed with preserving the last evaluation time of 0.4. Try
corrections 0.77 and 0.55 for the latter, and include the
original four-call pretraining schedule. This diagnostic
concerns the effect on paired reconstruction, with no claims
about distribution quality. If changes look promising,
evaluate a retimed three-call schedule on all of Axis.

### Fewer corrections after training for two calls

Same 48 training crops, model weights, target, VGG LPIPS
and noise as in the preceding screen. Report mean paired
changes from each model's two-call training schedule. SE is the
standard deviation of paired changes divided by √48.

| Source | Run | Calls | Shift | Correction | PSNR | Δ dB ± SE | LPIPS | Δ LPIPS ± SE | Gradient ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H3 | 0106 | 2 | 0.6667 | 0.77 | 30.648 | +0.000 ± 0.000 | 0.11798 | +0.00000 ± 0.00000 | 0.925 |
| H3 | 0106 | 2 | 0.6667 | 0.55 | 30.691 | +0.043 ± 0.005 | 0.11678 | -0.00120 ± 0.00009 | 0.929 |
| H3 | 0106 | 3 | 0.6667 | 0.77 | 30.509 | -0.138 ± 0.010 | 0.11952 | +0.00154 ± 0.00022 | 0.935 |
| H3 | 0106 | 3 | 1.333 | 0.77 | 30.601 | -0.046 ± 0.011 | 0.11907 | +0.00109 ± 0.00023 | 0.913 |
| H3 | 0106 | 3 | 1.333 | 0.55 | 30.668 | +0.020 ± 0.009 | 0.11770 | -0.00029 ± 0.00018 | 0.918 |
| H3 | 0106 | 4 | 0.6667 | 0.77 | 30.362 | -0.285 ± 0.022 | 0.12174 | +0.00376 ± 0.00026 | 0.936 |
| H3 | 0106 | 4 | 2 | 0.77 | 30.627 | -0.021 ± 0.010 | 0.11940 | +0.00142 ± 0.00023 | 0.914 |
| H3 | 0106 | 4 | 2 | 0.55 | 30.677 | +0.029 ± 0.009 | 0.11790 | -0.00008 ± 0.00019 | 0.917 |
| H3 | 0106 | 4 | 1.25 | 0.55 | 30.645 | -0.002 ± 0.009 | 0.11838 | +0.00040 ± 0.00022 | 0.914 |
| FLUX.2 | 0107 | 2 | 0.6667 | 0.77 | 36.158 | +0.000 ± 0.000 | 0.03293 | +0.00000 ± 0.00000 | 0.961 |
| FLUX.2 | 0107 | 2 | 0.6667 | 0.55 | 36.189 | +0.031 ± 0.007 | 0.03268 | -0.00025 ± 0.00003 | 0.958 |
| FLUX.2 | 0107 | 3 | 0.6667 | 0.77 | 35.830 | -0.327 ± 0.050 | 0.03312 | +0.00019 ± 0.00005 | 0.964 |
| FLUX.2 | 0107 | 3 | 1.333 | 0.77 | 36.092 | -0.066 ± 0.013 | 0.03300 | +0.00007 ± 0.00004 | 0.969 |
| FLUX.2 | 0107 | 3 | 1.333 | 0.55 | 36.145 | -0.013 ± 0.010 | 0.03276 | -0.00017 ± 0.00004 | 0.965 |
| FLUX.2 | 0107 | 4 | 0.6667 | 0.77 | 35.524 | -0.634 ± 0.086 | 0.03356 | +0.00063 ± 0.00006 | 0.965 |
| FLUX.2 | 0107 | 4 | 2 | 0.77 | 36.090 | -0.068 ± 0.014 | 0.03312 | +0.00019 ± 0.00004 | 0.968 |
| FLUX.2 | 0107 | 4 | 2 | 0.55 | 36.146 | -0.012 ± 0.010 | 0.03281 | -0.00012 ± 0.00004 | 0.964 |
| FLUX.2 | 0107 | 4 | 1.25 | 0.55 | 36.118 | -0.040 ± 0.018 | 0.03285 | -0.00007 ± 0.00004 | 0.967 |
| H3 | 0112 | 2 | 0.6667 | 0.77 | 30.476 | +0.000 ± 0.000 | 0.12417 | +0.00000 ± 0.00000 | 0.930 |
| H3 | 0112 | 2 | 0.6667 | 0.55 | 30.544 | +0.068 ± 0.006 | 0.12260 | -0.00157 ± 0.00010 | 0.934 |
| H3 | 0112 | 3 | 0.6667 | 0.77 | 30.234 | -0.243 ± 0.013 | 0.12772 | +0.00354 ± 0.00025 | 0.953 |
| H3 | 0112 | 3 | 1.333 | 0.77 | 30.259 | -0.217 ± 0.027 | 0.12690 | +0.00272 ± 0.00029 | 0.930 |
| H3 | 0112 | 3 | 1.333 | 0.55 | 30.392 | -0.085 ± 0.017 | 0.12447 | +0.00029 ± 0.00020 | 0.932 |
| H3 | 0112 | 4 | 0.6667 | 0.77 | 30.087 | -0.389 ± 0.022 | 0.13088 | +0.00671 ± 0.00033 | 0.956 |
| H3 | 0112 | 4 | 2 | 0.77 | 30.350 | -0.127 ± 0.012 | 0.12781 | +0.00364 ± 0.00035 | 0.930 |
| H3 | 0112 | 4 | 2 | 0.55 | 30.425 | -0.051 ± 0.009 | 0.12496 | +0.00079 ± 0.00023 | 0.932 |
| H3 | 0112 | 4 | 1.25 | 0.55 | 30.457 | -0.020 ± 0.010 | 0.12475 | +0.00058 ± 0.00024 | 0.926 |
| FLUX.2 | 0113 | 2 | 0.6667 | 0.77 | 35.280 | +0.000 ± 0.000 | 0.04464 | +0.00000 ± 0.00000 | 0.955 |
| FLUX.2 | 0113 | 2 | 0.6667 | 0.55 | 35.283 | +0.003 ± 0.008 | 0.04440 | -0.00023 ± 0.00003 | 0.952 |
| FLUX.2 | 0113 | 3 | 0.6667 | 0.77 | 34.921 | -0.359 ± 0.050 | 0.04479 | +0.00015 ± 0.00007 | 0.955 |
| FLUX.2 | 0113 | 3 | 1.333 | 0.77 | 35.224 | -0.056 ± 0.014 | 0.04463 | -0.00000 ± 0.00007 | 0.957 |
| FLUX.2 | 0113 | 3 | 1.333 | 0.55 | 35.241 | -0.040 ± 0.012 | 0.04443 | -0.00021 ± 0.00005 | 0.955 |
| FLUX.2 | 0113 | 4 | 0.6667 | 0.77 | 34.591 | -0.690 ± 0.089 | 0.04536 | +0.00072 ± 0.00009 | 0.954 |
| FLUX.2 | 0113 | 4 | 2 | 0.77 | 35.243 | -0.037 ± 0.014 | 0.04470 | +0.00006 ± 0.00008 | 0.955 |
| FLUX.2 | 0113 | 4 | 2 | 0.55 | 35.254 | -0.026 ± 0.012 | 0.04447 | -0.00017 ± 0.00005 | 0.954 |
| FLUX.2 | 0113 | 4 | 1.25 | 0.55 | 35.252 | -0.028 ± 0.021 | 0.04433 | -0.00030 ± 0.00005 | 0.953 |

Going to three calls at the old shift costs 0.138–0.359 dB.
Preserving the last time recovers some of it. A smaller
correction alone, 0.55 with two calls and shift 2/3, raises
PSNR on 0106, 0107 and 0112 and ties on 0113. It reduces
VGG LPIPS by 0.00023 to 0.00157 across all four. For 0113
only, the original four-call schedule reduces LPIPS by
another 0.00007 while losing 0.031 dB against the new
two-call variant. Prioritize the two-call variant for
full-image replays. Validate on Axis v1 1k with patch FID,
whole FID, PSNR, AlexNet LPIPS and low-frequency color error.
Use matched seed 917, raw BF16 optimized graphs and no HFF.

### Resolution and near-tie checks for the long stage

The two-crop memory preflight on the large FLUX.2 decoder
exercised ten frame and batch shapes, all with 256² local
targets. Raising the cap from 131,072 to 196,608 pixels adds
256×512 and 512×256 targets for the rectangular training
frames. The three-crop preflight passed with 29.84 GiB
reserved. Use this cap if the final smoke also passes.
The 512² square with extra support remains too large.

Before choosing a short Low architecture, time 0130–0139
and 0172–0179 against the stock weights on one RTX 5090 per
encoder with the same inference code. Shuffle the execution
order five times on different 37-image blocks. This guards
against selecting between architectures based on a single
difference of a few microseconds.

Compile the [projection variants](../../scripts/analysis/ar12_taiga/emit_shapes.py)
and check numerics before using them in this timing comparison.
All 127 compiled for SM120 within the 96 KiB shared memory cap.
The CPU interpreter's maximum absolute error against the
FP32 PyTorch convolution and shuffle was below 3.3e−6,
including odd rectangular sizes, two images and partial
output tiles. Check 2× SiLU and 4× RGB timing independently on
the training-only initializations of 0172–0179 with
[check_narrow.py](../../scripts/analysis/ar12_taiga/check_narrow.py).

### Detail-dependent errors before the final preview tests

[Group by detail](../../scripts/analysis/ar12_taiga/phase_groups.py)
on all 1,000 Axis images at 1024². Sort by the mean absolute
horizontal and vertical luma gradient in the original and split
into five equal groups. At each position in a 16×16 cell,
average reconstructed minus target luma across all cells of all
images in the group. Report the standard deviation across the
256 positions in 8-bit levels. The final column gives the
correlation between each photo's original gradient and its
residual projected on the global phase pattern. This is a
diagnostic on the validation set. It does not provide training
targets, filters or fitted coefficients.

Use the raw BF16 optimized graph, seed 917 and no HFF. High
0106 uses two calls with shift 2/3 and correction 0.77.
0105 uses four calls with shift 1.25 and correction 0.55.
0128/29 are fixed-time single predictions. All four use unit
noise. Low decoders are deterministic. The stock control will
use the same source images in the full-reference supplement.

| Source | Run | All | Smoothest | Q2 | Q3 | Q4 | Most detailed | Correlation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| h3 | 0106 | 0.165 | 0.057 | 0.092 | 0.124 | 0.192 | 0.412 | 0.877 |
| flux | 0105 | 0.030 | 0.016 | 0.020 | 0.027 | 0.034 | 0.077 | 0.668 |
| h3 | 0128 | 0.080 | 0.123 | 0.112 | 0.086 | 0.072 | 0.123 | -0.194 |
| flux | 0129 | 0.097 | 0.115 | 0.120 | 0.100 | 0.086 | 0.082 | -0.114 |
| h3 | 0130 | 1.044 | 0.299 | 0.476 | 0.722 | 1.238 | 2.683 | 0.909 |
| flux | 0131 | 1.980 | 0.572 | 1.018 | 1.494 | 2.340 | 4.546 | 0.920 |
| h3 | 0132 | 1.051 | 0.307 | 0.484 | 0.734 | 1.250 | 2.693 | 0.909 |
| flux | 0135 | 1.955 | 0.561 | 1.005 | 1.480 | 2.321 | 4.505 | 0.913 |
| h3 | 0136 | 1.065 | 0.268 | 0.461 | 0.726 | 1.265 | 2.763 | 0.922 |
| flux | 0137 | 1.483 | 0.466 | 0.770 | 1.107 | 1.706 | 3.510 | 0.887 |
| flux | 0139 | 1.517 | 0.462 | 0.776 | 1.124 | 1.753 | 3.617 | 0.880 |

In the two fast candidates 0132 and 0137 the error rises
from 0.31 and 0.47 to 2.69 and 3.51 respectively. This supports
another short comparison. Subtracting a fixed phase bias was
harmful in early trials. Try a larger penalty and a per-image
version instead. The latter cannot hide biases that cancel
between images. [An exact gradient check](../../scripts/analysis/ar12_taiga/check_image_phase.py)
agrees with the average loss over single-image batches for both
periods and detects a pair of equal and opposite checkerboards.
Use 0180–0187 for the four factorial cells before the longer
runs. The initial weight signatures match across each four.
The eight portable recipes reproduce the original data buckets.

### Round 16d results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0140](runs/run_0140.py) | h3 | 0120 | VGG only | 2.5722 | 4.586 | 29.89 | 0.34 | 0.826 | 6.872 | 31,272 |
| [0141](runs/run_0141.py) | flux | 0121 | VGG only | 0.6554 | 1.432 | 35.60 | 0.36 | 0.925 | 6.940 | 31,312 |
| [0142](runs/run_0142.py) | h3 | 0140 | DINOv2 critic only | 2.3692 | 4.571 | 29.79 | 0.36 | 0.831 | 6.811 | 28,088 |
| [0143](runs/run_0143.py) | flux | 0141 | DINOv2 critic only | 0.5923 | 1.400 | 35.45 | 0.39 | 0.931 | 6.836 | 28,296 |
| [0144](runs/run_0144.py) | h3 | 0120 | Moments plus critic | 2.3030 | 4.609 | 29.69 | 0.35 | 0.835 | 6.831 | 27,552 |
| [0145](runs/run_0145.py) | flux | 0121 | Moments plus critic | 0.6022 | 1.433 | 35.36 | 0.38 | 0.932 | 6.904 | 27,552 |
| [0146](runs/run_0146.py) | h3 | 0144 | Matched ranking | 2.3373 | 4.664 | 29.59 | 0.34 | 0.840 | 6.867 | 27,416 |
| [0147](runs/run_0147.py) | flux | 0145 | Matched ranking | 0.5962 | 1.421 | 35.32 | 0.39 | 0.932 | 7.044 | 26,872 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0140 | 1.172 | 0.851 | 1.021 | 6.2 | 13.66 | 500,352 | 9 | 11.486 |
| 0141 | 0.948 | 0.841 | 1.016 | 6.3 | 13.68 | 500,992 | 9 | 10.944 |
| 0142 | 0.785 | 0.828 | 1.023 | 6.6 | 12.27 | 449,408 | 9 | 11.486 |
| 0143 | 0.565 | 0.816 | 1.020 | 6.8 | 12.36 | 452,736 | 9 | 10.944 |
| 0144 | 0.661 | 0.818 | 1.030 | 6.7 | 12.04 | 440,832 | 9 | 11.486 |
| 0145 | 0.541 | 0.813 | 1.023 | 6.8 | 12.04 | 440,832 | 9 | 10.944 |
| 0146 | 0.594 | 0.820 | 1.030 | 6.7 | 11.98 | 438,656 | 9 | 11.486 |
| 0147 | 0.522 | 0.812 | 1.021 | 6.8 | 11.74 | 429,952 | 9 | 10.944 |


### Optimized replays · 16d

Raw BF16 on Axis v1 1k at 1024². Direct WiT, no noise, fit with 512 training pairs. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0140 | 2.5722 | 6.872 | eager | 6.872 | 2.5731 | +0.0009 | 29.89 | 4.846 | 304 |
| 0141 | 0.6554 | 6.940 | eager | 6.940 | 0.6555 | +0.0001 | 35.60 | 4.802 | 304 |
| 0142 | 2.3692 | 6.811 | eager | 6.811 | 2.3694 | +0.0002 | 29.79 | 4.817 | 304 |
| 0143 | 0.5923 | 6.836 | eager | 6.836 | 0.5920 | -0.0003 | 35.45 | 4.766 | 304 |
| 0144 | 2.3030 | 6.831 | eager | 6.831 | 2.3023 | -0.0007 | 29.69 | 4.837 | 304 |
| 0145 | 0.6022 | 6.904 | eager | 6.904 | 0.6015 | -0.0007 | 35.36 | 4.777 | 304 |
| 0146 | 2.3373 | 6.867 | eager | 6.867 | 2.3378 | +0.0006 | 29.59 | 4.841 | 304 |
| 0147 | 0.5962 | 7.044 | eager | 7.044 | 0.5968 | +0.0006 | 35.32 | 4.905 | 304 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0140 | 2.5731 | 4.591 | 29.893 | 0.826 | 0.344 | 1.4095 | 0.732 | 1.021 | 1.009 |
| 0141 | 0.6555 | 1.431 | 35.605 | 0.925 | 0.359 | 0.9936 | 0.730 | 1.015 | 1.012 |
| 0142 | 2.3694 | 4.576 | 29.787 | 0.831 | 0.362 | 1.0370 | 0.712 | 1.013 | 1.001 |
| 0143 | 0.5920 | 1.400 | 35.454 | 0.931 | 0.387 | 0.6060 | 0.706 | 1.016 | 1.013 |
| 0144 | 2.3023 | 4.606 | 29.689 | 0.835 | 0.347 | 0.8951 | 0.706 | 1.011 | 0.999 |
| 0145 | 0.6015 | 1.433 | 35.357 | 0.932 | 0.382 | 0.5733 | 0.703 | 1.018 | 1.014 |
| 0146 | 2.3378 | 4.659 | 29.594 | 0.840 | 0.344 | 0.8244 | 0.711 | 1.010 | 0.999 |
| 0147 | 0.5968 | 1.421 | 35.322 | 0.932 | 0.392 | 0.5487 | 0.703 | 1.016 | 1.013 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0140 | 0120 | -0.2130 | 0.0211 | -0.147 | 0.002 | 0.8% |
| 0140 | 0142 | -0.2037 | 0.0180 | -0.106 | 0.001 | 1.7% |
| 0140 | 0144 | -0.2708 | 0.0238 | -0.204 | 0.002 | 0.3% |
| 0120 | 0144 | -0.0578 | 0.0125 | -0.057 | 0.001 | 3.5% |
| 0142 | 0144 | -0.0671 | 0.0126 | -0.098 | 0.001 | 0.7% |
| 0144 | 0146 | +0.0355 | 0.0105 | -0.095 | 0.001 | 1.0% |
| 0120 | 0146 | -0.0222 | 0.0171 | -0.152 | 0.002 | 0.2% |
| h3_stock | 0140 | +0.1042 | 0.0655 | +0.108 | 0.017 | 58.5% |
| h3_stock | 0142 | -0.0995 | 0.0642 | +0.002 | 0.017 | 49.7% |
| h3_stock | 0144 | -0.1666 | 0.0636 | -0.096 | 0.018 | 42.5% |
| h3_stock | 0146 | -0.1311 | 0.0633 | -0.190 | 0.018 | 36.3% |
| 0141 | 0121 | -0.0489 | 0.0065 | -0.170 | 0.005 | 3.2% |
| 0141 | 0143 | -0.0635 | 0.0076 | -0.151 | 0.004 | 3.4% |
| 0141 | 0145 | -0.0540 | 0.0086 | -0.248 | 0.005 | 0.9% |
| 0121 | 0145 | -0.0050 | 0.0040 | -0.078 | 0.003 | 8.1% |
| 0143 | 0145 | +0.0095 | 0.0030 | -0.097 | 0.004 | 8.5% |
| 0145 | 0147 | -0.0047 | 0.0025 | -0.035 | 0.003 | 18.9% |
| 0121 | 0147 | -0.0097 | 0.0046 | -0.113 | 0.003 | 5.9% |
| flux_stock | 0141 | -0.0586 | 0.0148 | -0.961 | 0.024 | 7.0% |
| flux_stock | 0143 | -0.1220 | 0.0139 | -1.112 | 0.024 | 5.4% |
| flux_stock | 0145 | -0.1125 | 0.0139 | -1.209 | 0.025 | 3.9% |
| flux_stock | 0147 | -0.1172 | 0.0141 | -1.244 | 0.025 | 3.8% |

### The token and moment losses overlap

Test at equal time, including their effect on the number of
optimizer updates. Each main effect averages the change with and
without the other loss. The interaction subtracts the change in
the absence of the other loss from the change in its presence.
Keep the same image weights for H3 and FLUX.2. Relative effects
use log scores. The ranking comparison uses separate weights.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| DINOv2 moments on a new encoder | -0.1401 ± 0.0147 | -0.0197 ± 0.0041 | -5.59 ± 0.55 | -3.04 ± 0.63 | +2.71 ± 0.89 | -0.122 ± 0.001 | -0.134 ± 0.004 |
| Token critic on a new encoder | -0.1307 ± 0.0125 | -0.0343 ± 0.0053 | -5.22 ± 0.48 | -5.36 ± 0.79 | -0.15 ± 0.99 | -0.082 ± 0.001 | -0.114 ± 0.002 |
| Moments × critic interaction | +0.1459 ± 0.0184 | +0.0584 ± 0.0059 | +5.94 ± 0.77 | +9.80 ± 0.97 | +3.65 ± 1.12 | +0.049 ± 0.002 | +0.073 ± 0.005 |
| Rank corresponding real and predicted tokens | +0.0355 ± 0.0105 | -0.0047 ± 0.0025 | +1.54 ± 0.46 | -0.78 ± 0.42 | -2.29 ± 0.61 | -0.095 ± 0.001 | -0.035 ± 0.003 |

On this 512-pair transfer, adding either DINOv2 loss individually
to the VGG setup helps both encoders. The positive interaction
means their gains overlap. Adding the token critic to the
VGG-only baseline reduces patch FID by 7.9% and 9.7%. The
incremental effect of adding moments to that critic differs
by encoder. H3 gains 0.0671 ± 0.0126 and FLUX.2 loses 0.0095 ±
0.0030. Both lose about 0.10 dB.

### Matched appearance

Use the same byte reconstructions and targets on Axis v1 1k for
AlexNet LPIPS and CIEDE2000 on images reduced to 32². The phase
column is RMS periodic bias in byte levels. Measurements are
from the optimized graphs, including the 0120/21 controls.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | 0140 | 31.3 | 2.5731 | 4.5910 | 29.893 | 0.06324 | 0.6483 | 1.410 | 4.8464 |
| h3 | 0120 | 27.8 | 2.3601 | 4.6024 | 29.746 | 0.06300 | 0.6551 | 1.023 | 4.8430 |
| h3 | 0142 | 28.1 | 2.3694 | 4.5757 | 29.787 | 0.06283 | 0.6535 | 1.037 | 4.8169 |
| h3 | 0144 | 27.6 | 2.3023 | 4.6064 | 29.689 | 0.06332 | 0.6539 | 0.895 | 4.8367 |
| h3 | 0146 | 27.4 | 2.3378 | 4.6586 | 29.594 | 0.06380 | 0.6560 | 0.824 | 4.8415 |
| flux | 0141 | 31.3 | 0.6555 | 1.4311 | 35.605 | 0.01796 | 0.5460 | 0.994 | 4.8018 |
| flux | 0121 | 27.7 | 0.6065 | 1.4313 | 35.435 | 0.01769 | 0.5694 | 0.834 | 4.7865 |
| flux | 0143 | 28.3 | 0.5920 | 1.3995 | 35.454 | 0.01758 | 0.5582 | 0.606 | 4.7665 |
| flux | 0145 | 27.6 | 0.6015 | 1.4331 | 35.357 | 0.01790 | 0.5691 | 0.573 | 4.7770 |
| flux | 0147 | 26.9 | 0.5968 | 1.4211 | 35.322 | 0.01795 | 0.5718 | 0.549 | 4.9046 |

All LPIPS differences below are in thousandths. Win counts refer to
lower distance on an individual image. Smooth and textured are the
lowest and highest fifths by reference gradient. The uncertainty
refers to paired images at fixed validation seed and weights.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0140 | 0120 | -0.24 ± 0.06 | 45.1% | +0.0068 ± 0.0011 | 38.7% | +0.56 | -1.78 |
| 0140 | 0142 | -0.41 ± 0.05 | 53.4% | +0.0052 ± 0.0011 | 45.7% | +0.28 | -1.58 |
| 0140 | 0144 | +0.08 ± 0.07 | 37.7% | +0.0056 ± 0.0011 | 41.5% | +0.78 | -1.30 |
| 0120 | 0144 | +0.32 ± 0.04 | 34.2% | -0.0012 ± 0.0008 | 52.3% | +0.22 | +0.48 |
| 0142 | 0144 | +0.50 ± 0.04 | 22.9% | +0.0004 ± 0.0010 | 45.6% | +0.50 | +0.28 |
| 0144 | 0146 | +0.47 ± 0.03 | 24.9% | +0.0021 ± 0.0010 | 43.0% | +0.51 | +0.31 |
| 0120 | 0146 | +0.80 ± 0.05 | 23.1% | +0.0009 ± 0.0013 | 45.4% | +0.73 | +0.79 |
| 0141 | 0121 | -0.27 ± 0.03 | 57.8% | +0.0235 ± 0.0014 | 24.4% | -0.12 | -0.36 |
| 0141 | 0143 | -0.38 ± 0.03 | 62.4% | +0.0122 ± 0.0013 | 36.8% | -0.04 | -0.61 |
| 0141 | 0145 | -0.06 ± 0.03 | 44.6% | +0.0232 ± 0.0014 | 27.7% | +0.19 | -0.27 |
| 0121 | 0145 | +0.20 ± 0.01 | 25.2% | -0.0003 ± 0.0012 | 51.1% | +0.31 | +0.08 |
| 0143 | 0145 | +0.32 ± 0.01 | 9.9% | +0.0109 ± 0.0013 | 35.0% | +0.23 | +0.34 |
| 0145 | 0147 | +0.05 ± 0.01 | 39.5% | +0.0027 ± 0.0010 | 47.3% | -0.03 | +0.13 |
| 0121 | 0147 | +0.25 ± 0.01 | 21.7% | +0.0024 ± 0.0011 | 46.6% | +0.28 | +0.21 |

Token classification alone has the lowest mean LPIPS and whole
FID on both sources within this family. Compared with VGG alone,
it reduces mean LPIPS on textured images more strongly than on
smooth ones. PSNR and average color error favor VGG alone.
Ranking corresponding patches reduces periodic bias but loses
PSNR on both sources, H3 patch FID and both LPIPS point scores.

Use the standard hinge token critic for direct WiT transfer.
When a second experiment is possible, test adding DINOv2 moments
on each source. Do not infer that a mature flow or preview needs
the same ratio as a newly transferred readout. Keep established
losses for these paths until compared directly.

### Paired original-image measurements on Axis

Supplement the reference scores with [AlexNet LPIPS and CIEDE2000](../../scripts/analysis/ar12_taiga/full_reference.py).
Use the same 1,000 rounded 1024² predictions for both. Run LPIPS
on full-resolution images, with AlexNet independent of the VGG
perceptual training features. For color, average each 32×32 sRGB
block before computing Lab and CIEDE2000. A supplementary replay
must match the original PSNR for every ordered image to within
0.00001 dB before adding measurements. The original patch FID,
PSNR and timings stay in place.

Stock native decoder and Taiga optimized raw BF16 graphs on
the same clean means, seed 917, no HFF. 0086/87 and 0128/29
use one fixed-time call. 0088/89 are direct. 0105 and 0114/15
use four calls, shift 1.25 and correction 0.55. 0106, 0112/13
and the shortened 0114/15 use two, shift 2/3 and correction
0.77. All flows use unit noise. The original four-call
0114/15 graph rows have distribution scores and PSNR only.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0086 | 21.6 | 1.3179 | 2.5904 | 31.093 | 0.04415 | 0.4400 | 0.061 | 21.9589 |
| h3 | 0088 | 44.3 | 1.9204 | 3.6784 | 30.250 | 0.05585 | 0.5400 | 0.164 | 5.4999 |
| h3 | 0112 | 57.5 | 1.1866 | 2.7513 | 30.819 | 0.04442 | 0.4830 | 0.418 | 39.3507 |
| h3 | 0128 | 20.5 | 1.2361 | 2.5898 | 31.053 | 0.04389 | 0.4354 | 0.080 | 22.3927 |
| h3 | 0106 | 27.7 | 1.1151 | 2.5987 | 31.019 | 0.04321 | 0.4646 | 0.165 | 91.6911 |
| h3 | 0114 2× 0.77 | 12.4 | 1.3551 | 3.3383 | 30.382 | 0.04907 | 0.6516 | 0.201 | 219.5528 |
| h3 | 0114 | 12.4 | 1.2376 | 2.9379 | 30.634 | — | — | 0.181 | 382.6955 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0087 | 21.9 | 0.5145 | 0.9933 | 36.077 | 0.01493 | 0.4443 | 0.135 | 21.9003 |
| flux | 0089 | 44.4 | 0.5241 | 1.0861 | 36.014 | 0.01549 | 0.4413 | 0.183 | 5.4716 |
| flux | 0113 | 57.6 | 0.5078 | 1.1270 | 35.550 | 0.01612 | 0.4833 | 0.477 | 38.9020 |
| flux | 0129 | 20.5 | 0.4899 | 0.9714 | 36.067 | 0.01476 | 0.4401 | 0.097 | 22.1606 |
| flux | 0105 | 15.3 | 0.3936 | 0.8618 | 36.660 | 0.01294 | 0.4495 | 0.030 | 124.1054 |
| flux | 0115 2× 0.77 | 12.0 | 0.3795 | 0.7515 | 36.706 | 0.01246 | 0.4576 | 0.028 | 235.5900 |
| flux | 0115 | 12.0 | 0.3658 | 0.6924 | 36.870 | — | — | 0.028 | 414.2233 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| h3_stock | 0086 | -1.1510 | 0.0502 | +1.308 | 0.018 | 99.5% |
| h3_stock | 0088 | -0.5486 | 0.0579 | +0.465 | 0.015 | 87.2% |
| h3_stock | 0112 | -1.2823 | 0.0525 | +1.035 | 0.017 | 97.6% |
| h3_stock | 0128 | -1.2328 | 0.0506 | +1.269 | 0.018 | 99.3% |
| h3_stock | 0106 | -1.3539 | 0.0516 | +1.234 | 0.019 | 99.0% |
| h3_stock | 0114 2× 0.77 | -1.1138 | 0.0503 | +0.597 | 0.013 | 92.3% |
| 0114 | 0114 2× 0.77 | +0.1175 | 0.0095 | -0.253 | 0.005 | 0.1% |
| 0106 | 0114 2× 0.77 | +0.2400 | 0.0152 | -0.637 | 0.011 | 0.5% |
| 0086 | 0128 | -0.0817 | 0.0060 | -0.040 | 0.001 | 7.3% |
| 0086 | 0112 | -0.1313 | 0.0126 | -0.274 | 0.003 | 0.6% |
| 0128 | 0112 | -0.0495 | 0.0101 | -0.234 | 0.003 | 0.8% |
| 0088 | 0128 | -0.6842 | 0.0384 | +0.803 | 0.016 | 99.1% |
| flux_stock | 0087 | -0.1996 | 0.0133 | -0.489 | 0.022 | 19.3% |
| flux_stock | 0089 | -0.1899 | 0.0135 | -0.551 | 0.023 | 18.0% |
| flux_stock | 0113 | -0.2063 | 0.0135 | -1.016 | 0.022 | 5.6% |
| flux_stock | 0129 | -0.2242 | 0.0130 | -0.499 | 0.022 | 18.8% |
| flux_stock | 0105 | -0.3204 | 0.0130 | +0.094 | 0.017 | 51.0% |
| flux_stock | 0115 2× 0.77 | -0.3345 | 0.0126 | +0.141 | 0.018 | 59.3% |
| 0115 | 0115 2× 0.77 | +0.0137 | 0.0014 | -0.164 | 0.008 | 7.7% |
| 0105 | 0115 2× 0.77 | -0.0141 | 0.0034 | +0.046 | 0.011 | 67.6% |
| 0087 | 0129 | -0.0246 | 0.0028 | -0.010 | 0.002 | 38.5% |
| 0087 | 0113 | -0.0067 | 0.0051 | -0.527 | 0.005 | 0.3% |
| 0129 | 0113 | +0.0179 | 0.0044 | -0.517 | 0.005 | 0.3% |
| 0089 | 0129 | -0.0342 | 0.0044 | +0.052 | 0.008 | 57.3% |

AlexNet LPIPS changes are in thousandths of a unit. Each
uncertainty is a paired image SE at fixed weights. The last
columns report the smoothest and most detailed fifths based on
the original image gradient, with 200 images per group.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| h3_stock | 0086 | -17.34 ± 0.28 | 99.7% | -0.2323 ± 0.0039 | 97.0% | -9.39 | -24.78 |
| h3_stock | 0088 | -5.64 ± 0.24 | 85.9% | -0.1323 ± 0.0042 | 86.9% | -3.77 | -7.30 |
| h3_stock | 0112 | -17.07 ± 0.28 | 99.9% | -0.1893 ± 0.0040 | 96.0% | -8.77 | -25.56 |
| h3_stock | 0128 | -17.60 ± 0.28 | 99.8% | -0.2370 ± 0.0039 | 97.1% | -9.41 | -25.43 |
| h3_stock | 0106 | -18.28 ± 0.29 | 99.9% | -0.2078 ± 0.0040 | 96.6% | -9.60 | -26.78 |
| h3_stock | 0114 2× 0.77 | -12.42 ± 0.23 | 99.3% | -0.0208 ± 0.0043 | 57.3% | -6.92 | -17.78 |
| 0106 | 0114 2× 0.77 | +5.86 ± 0.10 | 0.2% | +0.1870 ± 0.0025 | 1.0% | +2.69 | +9.00 |
| 0086 | 0128 | -0.26 ± 0.02 | 65.9% | -0.0047 ± 0.0006 | 65.9% | -0.02 | -0.65 |
| 0086 | 0112 | +0.27 ± 0.05 | 28.4% | +0.0430 ± 0.0014 | 11.3% | +0.62 | -0.78 |
| 0128 | 0112 | +0.54 ± 0.04 | 20.5% | +0.0476 ± 0.0013 | 8.8% | +0.64 | -0.14 |
| 0088 | 0128 | -11.96 ± 0.19 | 99.9% | -0.1046 ± 0.0021 | 96.9% | -5.64 | -18.12 |
| flux_stock | 0087 | +2.46 ± 0.11 | 23.9% | +0.0301 ± 0.0042 | 39.9% | -0.99 | +6.46 |
| flux_stock | 0089 | +3.02 ± 0.11 | 16.9% | +0.0271 ± 0.0041 | 41.1% | -0.39 | +6.89 |
| flux_stock | 0113 | +3.66 ± 0.12 | 15.4% | +0.0692 ± 0.0042 | 28.0% | -0.42 | +8.45 |
| flux_stock | 0129 | +2.29 ± 0.10 | 25.1% | +0.0260 ± 0.0042 | 41.0% | -1.03 | +6.05 |
| flux_stock | 0105 | +0.47 ± 0.07 | 43.4% | +0.0353 ± 0.0041 | 36.3% | -1.70 | +2.87 |
| flux_stock | 0115 2× 0.77 | -0.01 ± 0.07 | 53.3% | +0.0434 ± 0.0043 | 34.9% | -2.00 | +2.26 |
| 0105 | 0115 2× 0.77 | -0.48 ± 0.02 | 90.1% | +0.0081 ± 0.0030 | 51.0% | -0.30 | -0.60 |
| 0087 | 0129 | -0.17 ± 0.01 | 72.7% | -0.0041 ± 0.0008 | 58.0% | -0.04 | -0.40 |
| 0087 | 0113 | +1.20 ± 0.03 | 0.7% | +0.0390 ± 0.0014 | 12.6% | +0.57 | +1.99 |
| 0129 | 0113 | +1.37 ± 0.03 | 0.6% | +0.0432 ± 0.0013 | 9.8% | +0.60 | +2.39 |
| 0089 | 0129 | -0.73 ± 0.02 | 92.5% | -0.0011 ± 0.0025 | 55.0% | -0.64 | -0.84 |

H3 0128 has lower LPIPS than stock on 998 of 1,000 images and
lower color error on 971. It trails 0112 on patch FID by
0.0495 but wins on mean LPIPS, average color error and PSNR.
The trade changes with texture. 0112 is marginally ahead in
LPIPS on the highest-gradient fifth. Both are candidates.

FLUX.2 0129 is fast at 22.16 ms and cuts patch FID by 31.4%
versus stock. It gives up 0.499 dB, and its mean LPIPS rises
by 0.00229. It improves LPIPS on the smoothest fifth by
0.00103 but loses 0.00605 on the most textured fifth. Keep
a second candidate with the large readout. 0105 at 124.11 ms
gains 0.094 dB over stock and narrows the average LPIPS gap
to 0.00047. It remains worse on whole-image FID and color
error. Check both the 22 ms and the larger family after
multiscale training.

Reducing 0115 from four to two calls brings latency to 235.59
ms and patch FID to 0.3795 with a PSNR cost of 0.164 dB.
The corresponding H3 0114 with two calls loses on all main
metrics against the smaller 0106. Try three matched calls
before settling on the FLUX.2 High schedule.

In the [viewer](../../scripts/analysis/ar12_taiga/viewer.html),
select a measurement and open its paired checks. The same
metric selector works on all stock comparisons and specific
training pairs. The LPIPS and color options show only pairs
with a complete measurement for both methods.

### Native references for the large photo checks

Use [the native decoder](../../scripts/analysis/ar12_taiga/native_uhd.py)
on 16 distinct 4K photos split equally between the landscape
and portrait orientations. Decode cached clean means, no HFF
or random input. BF16 weights, one RTX 5090. Measure unrounded
PSNR on the CPU images and channel bias in byte units. Timing
includes returning RGB to the CPU. Report peak allocated GPU
memory and its increment above resident weights and input.
This check has a different resolution and timing boundary from
the main Axis benchmark. Use the same manifest for the 512 px
core comparisons against selected Taiga decoders.

| Source | Decode | PSNR, dB | Channel bias | Peak MiB | Temporary MiB | Median ms |
|---|---|---:|---:|---:|---:|---:|
| h3 | native tiles | 30.153 | 0.571 | 1093.25 | 287.73 | 2551.6 |
| flux | full frame | 36.394 | 0.380 | 14349.11 | 14206.64 | 2066.1 |

Manifest SHA-256 `e7169aff63b460332ef496992cb87e4f9d8b1b8fc6df97dbf6fab96ae19b165a`.

## Round 16e · Isolate native skips and reduced depth for Medium

Two-call WiT improved H3 patch FID at a cost in PSNR, especially
on the most detailed images. Check whether the readout can restore
information that the 32-channel intermediate discards. Concatenate
native clean means, aligned at stride eight by nearest replication
for H3, to both input projections of WiT. Start the additional
channels at zero in the unpruned comparison.

* 0148/49 continue 0112/13 without changing the architecture.
* 0150/51 open both native input paths, still at depth 16.
* 0152/53 and 0154/55 add the same paths, retaining 12 and
  8 predictor blocks respectively from 0112/13. Fold the 48-step
  gain adjustment and combined readout projection from the
  training-only diagnostic into the weights before RGB tuning.
  These two arms compare complete shortening procedures. They
  estimate the effect of depth reduction with calibration.

[Selection](../../scripts/analysis/ar12_taiga/fit_depth.py) uses
16 training images at row 384 and checks on the next 32. For each
256² center region, use full-image conditioning and matched noise
at seed 114205. Drop an adjacent pair that minimizes RMS deviation
of the final latent, divided by each channel's residual standard
deviation, to preserve shifted window alternation. Depth selection
uses the fit slice only. Both sources favor dropping blocks 14–15
then 5–6. Removing half the blocks changes the output by about
one residual standard deviation or more before retraining.

| Source | Layers | Original indices | Fit | Check |
|---|---:|---|---:|---:|
| 0112 | 16 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 | 0.0000 | 0.0000 |
| 0112 | 14 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 | 0.4093 | 0.3921 |
| 0112 | 12 | 0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13 | 0.7763 | 0.7615 |
| 0112 | 10 | 0, 1, 2, 3, 4, 7, 8, 9, 10, 11 | 1.0446 | 1.0509 |
| 0112 | 8 | 0, 3, 4, 7, 8, 9, 10, 11 | 1.2805 | 1.3191 |
| 0113 | 16 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 | 0.0000 | 0.0000 |
| 0113 | 14 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 | 0.4223 | 0.4025 |
| 0113 | 12 | 0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13 | 0.6239 | 0.6108 |
| 0113 | 10 | 0, 1, 2, 3, 4, 7, 8, 9, 10, 11 | 0.8335 | 0.7991 |
| 0113 | 8 | 0, 1, 2, 3, 4, 7, 8, 9 | 1.0280 | 0.9841 |

The [transfer checks](../../scripts/analysis/ar12_taiga/check_depth.py)
covered cropped training, nonzero gradients to both new paths,
a synthetic new source and streamed tiles. All eight GPU preflights
passed. Give each model 24 minutes of RGB tuning,
seed 93749, starting with 4 examples at 256² and
the five-source multiscale mix. Peak rate 1e-05, warmup
256 updates. Use pixel weight 1, VGG
0.25, Gram 0.6, phase 1,
DINOv2 moments 0.2, VGG generator weight
0.01 and token critic ratio 0.35.
Backpropagate through the last 1 of two calls.
Preserve shift 2/3, correction 0.77 and unit noise, seed 917.
No HFF. Compare the full Axis v1 1k at 1024², including results
against the one-call alternatives and each stock decoder.

### Preserving the last positive time on eight later flows

Axis v1 1k at 1024². Use the original weights, clean native
means, no HFF, optimized raw BF16 CUDA graphs and unit Gaussian
noise with seed 917. Stock rows use the original eager native
decoders. For 0102–05, 0110/11 and 0114/15, change four calls
at shift 1.25 to three at shift 5/6. Keep correction 0.55.
Two-call rows and 0106/07 use shift 2/3 and correction 0.77.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0102 | 24.8 | 1.1199 | 2.5761 | 31.044 | — | — | 0.196 | 124.2780 |
| h3 | 0102 3× aligned | 24.8 | 1.1174 | 2.6114 | 31.038 | — | — | 0.198 | 108.2282 |
| h3 | 0104 | 15.2 | 1.1365 | 2.5247 | 31.073 | — | — | 0.164 | 125.6281 |
| h3 | 0104 3× aligned | 15.2 | 1.1321 | 2.5547 | 31.068 | — | — | 0.171 | 109.3154 |
| h3 | 0110 | 24.8 | 1.1137 | 2.5961 | 30.995 | — | — | 0.181 | 124.9134 |
| h3 | 0110 3× aligned | 24.8 | 1.1101 | 2.6319 | 30.987 | — | — | 0.181 | 109.4396 |
| h3 | 0114 | 12.4 | 1.2376 | 2.9379 | 30.634 | — | — | 0.181 | 382.6955 |
| h3 | 0114 3× aligned | 12.4 | 1.2520 | 2.9731 | 30.611 | — | — | 0.189 | 317.1347 |
| h3 | 0114 2× 0.77 | 12.4 | 1.3551 | 3.3383 | 30.382 | 0.04907 | 0.6516 | 0.201 | 219.5528 |
| h3 | 0106 | 27.7 | 1.1151 | 2.5987 | 31.019 | 0.04321 | 0.4646 | 0.165 | 91.6911 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0103 | 25.2 | 0.4020 | 0.9329 | 36.480 | — | — | 0.031 | 124.3742 |
| flux | 0103 3× aligned | 25.2 | 0.4016 | 0.9345 | 36.476 | — | — | 0.033 | 108.3680 |
| flux | 0105 | 15.3 | 0.3936 | 0.8618 | 36.660 | 0.01294 | 0.4495 | 0.030 | 124.1054 |
| flux | 0105 3× aligned | 15.3 | 0.3937 | 0.8643 | 36.662 | — | — | 0.032 | 108.2803 |
| flux | 0111 | 25.1 | 0.4027 | 0.9389 | 36.441 | — | — | 0.032 | 124.9884 |
| flux | 0111 3× aligned | 25.1 | 0.4021 | 0.9408 | 36.439 | — | — | 0.035 | 116.4284 |
| flux | 0115 | 12.0 | 0.3658 | 0.6924 | 36.870 | — | — | 0.028 | 414.2233 |
| flux | 0115 3× aligned | 12.0 | 0.3672 | 0.6947 | 36.856 | — | — | 0.028 | 313.4598 |
| flux | 0115 2× 0.77 | 12.0 | 0.3795 | 0.7515 | 36.706 | 0.01246 | 0.4576 | 0.028 | 235.5900 |
| flux | 0107 | 27.2 | 0.4020 | 0.9489 | 36.443 | 0.01327 | 0.4711 | 0.030 | 96.4832 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0102 | 0102 3× aligned | -0.0025 | 0.0028 | -0.006 | 0.001 | 31.2% |
| 0104 | 0104 3× aligned | -0.0044 | 0.0028 | -0.005 | 0.001 | 33.9% |
| 0110 | 0110 3× aligned | -0.0036 | 0.0028 | -0.007 | 0.001 | 31.7% |
| 0114 | 0114 3× aligned | +0.0143 | 0.0030 | -0.024 | 0.001 | 8.7% |
| 0114 2× 0.77 | 0114 3× aligned | -0.1031 | 0.0088 | +0.229 | 0.005 | 99.8% |
| h3_stock | 0114 3× aligned | -1.2169 | 0.0497 | +0.826 | 0.015 | 96.9% |
| 0106 | 0102 3× aligned | +0.0023 | 0.0044 | +0.019 | 0.001 | 65.2% |
| 0103 | 0103 3× aligned | -0.0005 | 0.0007 | -0.004 | 0.001 | 55.9% |
| 0105 | 0105 3× aligned | +0.0001 | 0.0006 | +0.002 | 0.001 | 68.2% |
| 0111 | 0111 3× aligned | -0.0006 | 0.0006 | -0.002 | 0.001 | 58.3% |
| 0115 | 0115 3× aligned | +0.0013 | 0.0009 | -0.014 | 0.002 | 35.9% |
| 0115 2× 0.77 | 0115 3× aligned | -0.0124 | 0.0013 | +0.150 | 0.008 | 90.3% |
| flux_stock | 0115 3× aligned | -0.3469 | 0.0126 | +0.290 | 0.017 | 75.7% |
| 0107 | 0103 3× aligned | -0.0004 | 0.0013 | +0.032 | 0.002 | 84.3% |

Preserving the time of the last prediction transfers to the
small flow in each case. All six changes in patch FID remain
within 1.6 paired standard errors and the PSNR differences
stay below 0.008 dB. On 0105 this gives 0.3937 at 108.28 ms
and 36.662 dB, compared with the native FLUX.2 result of
0.7140 at 172.96 ms and 36.566 dB. Check this family as a
second Medium option beside WiT.

The large FLUX.2 decoder 0115 trades 0.0013 ± 0.0009 of patch
FID for 101 ms, retaining both whole FID and PSNR advantages
over stock. The H3 0114 transfer is less successful. It costs
0.0143 ± 0.0030 on patch FID. Continue with the smaller flow
for H3. Try directly training against the shortened schedule
before the long comparison.

### Changing only the sampler correction

Test the outcome of the training-only LPIPS calibration at
full size. Keep the original two trained prediction times at
1 and 0.4. Change correction 0.77 to 0.55. Same means, dataset,
graph, weights, precision, noise, seed and timing. Compare
AlexNet LPIPS in thousandths and CIEDE2000 color error on
32-pixel block averages, each with one paired SE. Smooth and
textured are the bottom and top fifths of image gradients.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | 0106 | 27.7 | 1.1151 | 2.5987 | 31.019 | 0.04321 | 0.4646 | 0.165 | 91.6911 |
| h3 | 0106 2× 0.55 | 27.7 | 1.1206 | 2.5616 | 31.064 | 0.04291 | 0.4585 | 0.200 | 92.6666 |
| h3 | 0112 | 57.5 | 1.1866 | 2.7513 | 30.819 | 0.04442 | 0.4830 | 0.418 | 39.3507 |
| h3 | 0112 2× 0.55 | 57.5 | 1.2233 | 2.6867 | 30.887 | 0.04404 | 0.4744 | 0.421 | 39.4198 |
| flux | 0107 | 27.2 | 0.4020 | 0.9489 | 36.443 | 0.01327 | 0.4711 | 0.030 | 96.4832 |
| flux | 0107 2× 0.55 | 27.2 | 0.3997 | 0.9330 | 36.474 | 0.01315 | 0.4726 | 0.035 | 91.8802 |
| flux | 0113 | 57.6 | 0.5078 | 1.1270 | 35.550 | 0.01612 | 0.4833 | 0.477 | 38.9020 |
| flux | 0113 2× 0.55 | 57.6 | 0.5045 | 1.1179 | 35.551 | 0.01601 | 0.4948 | 0.478 | 41.9144 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0106 | 0106 2× 0.55 | +0.0056 | 0.0034 | +0.046 | 0.001 | 98.3% |
| 0112 | 0112 2× 0.55 | +0.0368 | 0.0045 | +0.067 | 0.001 | 99.1% |
| 0107 | 0107 2× 0.55 | -0.0023 | 0.0008 | +0.031 | 0.002 | 84.8% |
| 0113 | 0113 2× 0.55 | -0.0032 | 0.0011 | +0.001 | 0.002 | 64.2% |

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0106 | 0106 2× 0.55 | -0.30 ± 0.01 | 85.0% | -0.0061 ± 0.0004 | 75.4% | -0.18 | -0.50 |
| 0112 | 0112 2× 0.55 | -0.38 ± 0.01 | 85.3% | -0.0086 ± 0.0006 | 76.8% | -0.21 | -0.58 |
| 0107 | 0107 2× 0.55 | -0.12 ± 0.00 | 93.1% | +0.0015 ± 0.0005 | 47.4% | -0.06 | -0.23 |
| 0113 | 0113 2× 0.55 | -0.11 ± 0.00 | 86.9% | +0.0115 ± 0.0007 | 30.7% | -0.04 | -0.21 |

The smaller correction improves whole FID and mean LPIPS on
all four pairs. LPIPS drops on 85–93% of images. Patch FID
moves in opposite directions, degrading on H3 by as much as
0.0368 but improving on FLUX.2 by 0.0023 and 0.0032. Keep
the original 0.77 for H3 when optimizing patch FID.

### E4M3 velocity predictor on full images

Quantize weights and incoming activations at the query-key-value,
attention output and both feed-forward layers of every block.
Keep normalization, gates, attention, residuals and RGB in their
original precision. The [inference implementation](../../src/stdev/pipelines/taiga/float8.py)
uses independent power-of-two scales fixed on eight full training
frames before benchmarking. The Axis validation data have no
role in scale estimation.

The [GPU check](../../scripts/analysis/ar12_taiga/check_float8.py)
validated exact arithmetic on manufactured projection inputs and
rejected the direct Low path. For 0086/87, 0078/79 and 0083 it
verified calibration repeatability, capture after a different
seed and execution with tiled token offload. Test one held-out
training frame at 1024² and cropped to 608×720. Maximum RMS
deviation from BF16 across these ten checks was 0.887 byte levels.
The largest mean difference between tiled and full FP8 reached
0.613 byte levels and the largest local change reached 19.74.

On Axis v1 1k, compare only the execution backend within each
pair. Same protocol as the previous comparison, with
one fixed-time call on 0086/87 and 0128/29, two calls at 2/3
and 0.77 on 0106, 0112/13 and 0114/15, four at 1.25 and 0.55
on 0105. Include quantization in synchronized decode time, and
exclude one-time weight conversion and calibration.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | 0086 | 21.6 | 1.3179 | 2.5904 | 31.093 | 0.04415 | 0.4400 | 0.061 | 21.9589 |
| h3 | 0086 FP8 | 21.6 | 1.3260 | 2.6089 | 31.075 | 0.04429 | 0.4445 | 0.062 | 17.1554 |
| h3 | 0112 | 57.5 | 1.1866 | 2.7513 | 30.819 | 0.04442 | 0.4830 | 0.418 | 39.3507 |
| h3 | 0112 FP8 | 57.5 | 1.1920 | 2.8212 | 30.772 | 0.04484 | 0.4968 | 0.416 | 28.0619 |
| h3 | 0128 | 20.5 | 1.2361 | 2.5898 | 31.053 | 0.04389 | 0.4354 | 0.080 | 22.3927 |
| h3 | 0128 FP8 | 20.5 | 1.2504 | 2.6111 | 31.042 | 0.04408 | 0.4390 | 0.083 | 18.2192 |
| h3 | 0106 | 27.7 | 1.1151 | 2.5987 | 31.019 | 0.04321 | 0.4646 | 0.165 | 91.6911 |
| h3 | 0106 FP8 | 27.7 | 1.1246 | 2.6709 | 30.971 | 0.04364 | 0.4782 | 0.168 | 84.4213 |
| h3 | 0114 2× 0.77 | 12.4 | 1.3551 | 3.3383 | 30.382 | 0.04907 | 0.6516 | 0.201 | 219.5528 |
| h3 | 0114 FP8 2× 0.77 | 12.4 | 1.3638 | 3.3716 | 30.379 | 0.04920 | 0.6521 | 0.201 | 158.2518 |
| flux | 0087 | 21.9 | 0.5145 | 0.9933 | 36.077 | 0.01493 | 0.4443 | 0.135 | 21.9003 |
| flux | 0087 FP8 | 21.9 | 0.5409 | 1.0190 | 36.045 | 0.01505 | 0.4614 | 0.137 | 17.3460 |
| flux | 0113 | 57.6 | 0.5078 | 1.1270 | 35.550 | 0.01612 | 0.4833 | 0.477 | 38.9020 |
| flux | 0113 FP8 | 57.6 | 0.5208 | 1.1567 | 35.501 | 0.01628 | 0.4959 | 0.474 | 30.9515 |
| flux | 0129 | 20.5 | 0.4899 | 0.9714 | 36.067 | 0.01476 | 0.4401 | 0.097 | 22.1606 |
| flux | 0129 FP8 | 20.5 | 0.5155 | 0.9944 | 36.046 | 0.01487 | 0.4540 | 0.100 | 17.7886 |
| flux | 0105 | 15.3 | 0.3936 | 0.8618 | 36.660 | 0.01294 | 0.4495 | 0.030 | 124.1054 |
| flux | 0105 FP8 | 15.3 | 0.4072 | 0.8932 | 36.595 | 0.01317 | 0.4604 | 0.040 | 102.8321 |
| flux | 0115 2× 0.77 | 12.0 | 0.3795 | 0.7515 | 36.706 | 0.01246 | 0.4576 | 0.028 | 235.5900 |
| flux | 0115 FP8 2× 0.77 | 12.0 | 0.3896 | 0.7670 | 36.696 | 0.01249 | 0.4597 | 0.046 | 162.7493 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0086 | 0086 FP8 | +0.0081 | 0.0025 | -0.018 | 0.001 | 16.8% |
| 0112 | 0112 FP8 | +0.0054 | 0.0042 | -0.047 | 0.001 | 2.1% |
| 0128 | 0128 FP8 | +0.0143 | 0.0030 | -0.011 | 0.001 | 32.0% |
| 0106 | 0106 FP8 | +0.0096 | 0.0032 | -0.048 | 0.001 | 3.2% |
| 0114 2× 0.77 | 0114 FP8 2× 0.77 | +0.0087 | 0.0023 | -0.003 | 0.001 | 43.0% |
| 0087 | 0087 FP8 | +0.0264 | 0.0021 | -0.032 | 0.003 | 27.2% |
| 0113 | 0113 FP8 | +0.0131 | 0.0015 | -0.049 | 0.002 | 12.5% |
| 0129 | 0129 FP8 | +0.0257 | 0.0023 | -0.020 | 0.003 | 39.5% |
| 0105 | 0105 FP8 | +0.0135 | 0.0021 | -0.065 | 0.002 | 7.2% |
| 0115 2× 0.77 | 0115 FP8 2× 0.77 | +0.0100 | 0.0011 | -0.010 | 0.002 | 45.5% |

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0086 | 0086 FP8 | +0.14 ± 0.01 | 21.0% | +0.0044 ± 0.0005 | 32.7% | +0.08 | +0.26 |
| 0112 | 0112 FP8 | +0.42 ± 0.01 | 5.0% | +0.0138 ± 0.0006 | 17.9% | +0.19 | +0.63 |
| 0128 | 0128 FP8 | +0.19 ± 0.01 | 16.7% | +0.0036 ± 0.0006 | 34.2% | +0.08 | +0.36 |
| 0106 | 0106 FP8 | +0.43 ± 0.01 | 5.4% | +0.0136 ± 0.0005 | 14.8% | +0.20 | +0.62 |
| 0114 2× 0.77 | 0114 FP8 2× 0.77 | +0.13 ± 0.01 | 22.0% | +0.0005 ± 0.0003 | 44.8% | +0.05 | +0.25 |
| 0087 | 0087 FP8 | +0.13 ± 0.01 | 21.3% | +0.0171 ± 0.0008 | 22.5% | +0.09 | +0.18 |
| 0113 | 0113 FP8 | +0.16 ± 0.01 | 11.8% | +0.0126 ± 0.0005 | 22.3% | +0.08 | +0.27 |
| 0129 | 0129 FP8 | +0.11 ± 0.01 | 30.3% | +0.0139 ± 0.0009 | 29.3% | +0.02 | +0.20 |
| 0105 | 0105 FP8 | +0.23 ± 0.01 | 3.9% | +0.0109 ± 0.0006 | 23.9% | +0.09 | +0.41 |
| 0115 2× 0.77 | 0115 FP8 2× 0.77 | +0.03 ± 0.00 | 40.9% | +0.0022 ± 0.0007 | 40.6% | -0.02 | +0.05 |

Latency fell by 8–31% across these ten trials. Patch FID,
whole FID, mean LPIPS, color and PSNR all moved in the wrong
direction at their point estimates. The two large two-call
decoders save over 60 ms. The most appealing FLUX.2 result,
0.3896 at 162.75 ms, now fits the stock latency but approaches
it closely. A cheaper and simpler option uses BF16 0105 with
three calls at 108.28 ms for 0.3937. Preserve BF16 for the
default and keep FP8 available explicitly at inference.

### Training-only timing for narrow RGB heads

For each coming Low trial, prepare its exact starting weights
and test on 37 native means from the training data. Use a
synchronized RTX 5090 and seven randomized blocks with the full
context kernel. The [kernel test](../../scripts/analysis/ar12_taiga/check_narrow.py)
measures the median of seven median latencies over 31 images
after six warmups. Keep the conventional convolution and shuffle
as a numerical reference. The RGB column changes only the final
4× projection. The 2× column is a separate screen of fusing
the preceding SiLU and shuffle on top of the fastest per-card
RGB setting. Its errors compare against the conventional path.

| Trial | Width | Original ms | RGB ms | New 2× ms | Byte RMS | Max |
|---|---:|---:|---:|---:|---:|---:|
| 0172 | 64 | 0.2722 | 0.2722 | 0.2661 | 0.00487 | 1.00 |
| 0173 | 64 | 0.1921 | 0.1921 | 0.1846 | 0.00522 | 1.49 |
| 0174 | 32 | 0.2405 | 0.2306 | 0.2288 | 0.00428 | 1.49 |
| 0175 | 32 | 0.1554 | 0.1448 | 0.1453 | 0.00468 | 1.49 |
| 0176 | 16 | 0.2293 | 0.2150 | 0.2126 | 0.00405 | 1.49 |
| 0177 | 16 | 0.1397 | 0.1238 | 0.1227 | 0.00418 | 1.99 |
| 0178 | 32 | 0.2134 | 0.2033 | 0.2029 | 0.00452 | 1.49 |
| 0179 | 32 | 0.1917 | 0.1809 | 0.1795 | 0.00447 | 1.49 |

Choose a 128 × 64 tile for 16 or 32 inputs, reduction equal
to the exact channel count, four warps and four pipeline stages.
Keep the existing 64 × 64 × 64 geometry for 64 channels.
The chosen RGB outputs match the original on all screened
examples and save 10–16 microseconds when narrowed. Keep the
2× path unchanged. Fusing it saves little at 16 or 32 channels
and shifts individual values by up to two levels. The CPU
Triton interpreter also passed the chosen geometry against
PyTorch including partial edge tiles. Previous RGB timings
on 32-channel heads, including 0136, used the older geometry.
Use a fresh shuffled comparison after the new trials.

### Predeclare a pixel stability check

The original repeat comparison measures variation of patch FID
with the noise seed. This can miss visible changes within
an individual image. Keep all three passes of the final
stochastic decoders on both datasets. Follow the
[pixel protocol](instruction.md#sampling-variation-within-an-image)
to report RMS differences and estimate the fraction of total
squared reconstruction error contributed by the random draw.
The ordered byte stream is recorded during quality evaluation
after timing. No changes to deployment or selection.

[Tests](../../scripts/analysis/ar12_taiga/check_seed_variation.py)
verified variance decomposition on individual pixels and block
means, digest equality, rejection of partial batches, repeated
image indices and accidental overwrites, and zero variation for
a deterministic reconstruction. Loading the 12 archived PNGs
of each of 0105 and 0106 and re-measuring PSNR against the
corresponding Axis RGB references matched all 24 to within
9.6e−7 dB. A dry run produces the expected 24 ordered RGB streams
and eight variance reports with four stochastic models.

### Reusing the same readout at two efforts

The smaller predictor can fit the Ay High renderer into the
FLUX.2 Medium time budget. Preserve the requested deployment tag
when transferring a paired decoder to another encoder. The
[adaptation CLI](../../scripts/pipelines/taiga/adapt.py) also
accepts `--effort medium` on a variable-time flow with the
Ay High readout. Only the deployment label changes. Adjust
the schedule separately. The implementation now accepts the
[long RGB trainer](long_v2.py) with optional per-image phase
regularization and DINOv2 token classification without moments.

The [settings comparison](../../scripts/analysis/ar12_taiga/check_settings.py)
passed all 140 supported plans through 0187, using the real
source manifests and the same ordered shard geometry, crop sizes,
batch limits and sampling probabilities. It also checks that
switching the effort leaves the flow network and training
options unchanged. Separate tests exercised initializations for
four different code shapes and synthetic decoder transfers at
both image strides.

## Round 16f · Weighting the base photos in later training

All eight preflights passed. The 40-minute supervised trial
in Round 16 favored the base photos. Test that result on
well-trained decoders at all three efforts. Use multiscale
training on the same five datasets in both conditions.
These are target probabilities per update. The number of
images and supervised pixels depends on the sampled geometry.

| Source | Round 16b | Round 16f |
|---|---:|---:|
| 4KLSDB base photos | 35% | 74% |
| 4KLSDB extra sizes | 12% | 4.8% |
| ReLAION | 30% | 12% |
| Danbooru | 16% | 6.4% |
| Prism | 7% | 2.8% |

Initialize each trial from the same checkpoint as its
comparator and verify the initial weight signature.
Other settings match their Round 16b comparator, including
1,800 seconds per model after warmup. Seed the data iterator,
decoder and critic in the same way. The two mixtures draw
different batches as intended.

| Run | Source | Effort | Comparator | Initial | Seed | Peak LR | Base batch |
|---|---|---|---|---|---:|---:|---:|
| 0156 | h3 | high | 0124 | 0078 | 63517 | 3e-06 | 4 |
| 0157 | flux | high | 0125 | 0079 | 63517 | 3e-06 | 4 |
| 0158 | h3 | high | 0126 | 0078 | 63517 | 3e-06 | 4 |
| 0159 | flux | high | 0127 | 0079 | 63517 | 3e-06 | 4 |
| 0160 | h3 | medium | 0128 | 0086 | 36551 | 6e-06 | 8 |
| 0161 | flux | medium | 0129 | 0087 | 36551 | 6e-06 | 8 |
| 0162 | h3 | low | 0130 | 0094 | 36551 | 0.00016 | 16 |
| 0163 | flux | low | 0131 | 0067 | 36551 | 0.00016 | 16 |

Use 256² crops for base photos. High uses the first half
of a 60-minute LR schedule, with two gradient calls in
0156/57 and DINOv2 moment retention 0.995 in 0158/59.
Medium and Low use full 30-minute schedules including decay.
Compare to the raw BF16 replays on all 1,000 Axis v1 1k images
at 1024². Unit noise for High and Medium, no HFF, seed 917.

### Round 16e results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0148](runs/run_0148.py) | h3 | 0112 | Two-call control | 1.2376 | 2.797 | 30.95 | 0.30 | 0.876 | 67.101 | 22,760 |
| [0149](runs/run_0149.py) | flux | 0113 | Two-call control | 0.5286 | 1.133 | 35.68 | 0.38 | 0.938 | 66.248 | 22,856 |
| [0150](runs/run_0150.py) | h3 | 0148 | Native channels | 1.2333 | 2.780 | 30.95 | 0.30 | 0.877 | 63.924 | 23,144 |
| [0151](runs/run_0151.py) | flux | 0149 | Native channels | 0.5322 | 1.126 | 35.72 | 0.38 | 0.937 | 63.677 | 23,344 |
| [0152](runs/run_0152.py) | h3 | 0150 | 12 layers + native | 1.4513 | 3.370 | 30.56 | 0.34 | 0.870 | 50.475 | 26,952 |
| [0153](runs/run_0153.py) | flux | 0151 | 12 layers + native | 0.6328 | 1.608 | 35.18 | 0.36 | 0.935 | 50.052 | 27,000 |
| [0154](runs/run_0154.py) | h3 | 0150 | 8 layers + native | 1.7700 | 4.235 | 29.98 | 0.39 | 0.857 | 36.690 | 32,280 |
| [0155](runs/run_0155.py) | flux | 0151 | 8 layers + native | 0.6553 | 1.577 | 34.97 | 0.35 | 0.934 | 38.565 | 31,984 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0148 | 0.172 | 0.825 | 1.001 | 6.2 | 3.68 | 49,417 | 10 | 112.100 |
| 0149 | 0.170 | 0.803 | 1.010 | 6.2 | 3.70 | 49,630 | 10 | 112.381 |
| 0150 | 0.176 | 0.823 | 1.002 | 6.2 | 3.75 | 50,269 | 10 | 112.123 |
| 0151 | 0.164 | 0.798 | 1.011 | 6.2 | 3.78 | 50,696 | 10 | 112.412 |
| 0152 | 0.159 | 0.819 | 1.001 | 5.3 | 4.36 | 58,425 | 10 | 88.985 |
| 0153 | 0.156 | 0.791 | 1.010 | 5.3 | 4.37 | 58,517 | 10 | 89.273 |
| 0154 | 0.190 | 0.825 | 0.987 | 4.3 | 5.22 | 69,926 | 10 | 65.846 |
| 0155 | 0.162 | 0.796 | 1.010 | 4.3 | 5.18 | 69,269 | 10 | 66.135 |


### Optimized replays · 16e

Raw BF16 on Axis v1 1k at 1024². Two calls, shift 2/3, correction 0.77 and unit noise. The 0128/29 controls use one fixed-time prediction. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0148 | 1.2376 | 67.101 | eager | 67.101 | 1.2391 | +0.0015 | 30.95 | 40.753 | 284 |
| 0149 | 0.5286 | 66.248 | eager | 66.248 | 0.5289 | +0.0002 | 35.68 | 40.270 | 284 |
| 0150 | 1.2333 | 63.924 | eager | 63.924 | 1.2367 | +0.0034 | 30.95 | 38.772 | 284 |
| 0151 | 0.5322 | 63.677 | eager | 63.677 | 0.5336 | +0.0014 | 35.72 | 38.726 | 284 |
| 0152 | 1.4513 | 50.475 | eager | 50.475 | 1.4513 | +0.0000 | 30.56 | 30.831 | 284 |
| 0153 | 0.6328 | 50.052 | eager | 50.052 | 0.6318 | -0.0010 | 35.18 | 30.482 | 284 |
| 0154 | 1.7700 | 36.690 | eager | 36.690 | 1.7787 | +0.0087 | 29.98 | 22.611 | 284 |
| 0155 | 0.6553 | 38.565 | eager | 38.565 | 0.6545 | -0.0008 | 34.97 | 23.744 | 284 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0148 | 1.2391 | 2.798 | 30.946 | 0.876 | 0.297 | 0.1114 | 0.713 | 0.992 | 0.986 |
| 0149 | 0.5289 | 1.132 | 35.681 | 0.937 | 0.382 | 0.1206 | 0.703 | 1.010 | 1.007 |
| 0150 | 1.2367 | 2.791 | 30.951 | 0.877 | 0.294 | 0.1114 | 0.713 | 0.994 | 0.988 |
| 0151 | 0.5336 | 1.125 | 35.716 | 0.937 | 0.384 | 0.1131 | 0.697 | 1.010 | 1.007 |
| 0152 | 1.4513 | 3.374 | 30.560 | 0.870 | 0.343 | 0.0983 | 0.706 | 0.990 | 0.983 |
| 0153 | 0.6318 | 1.608 | 35.177 | 0.935 | 0.357 | 0.1039 | 0.696 | 1.008 | 1.005 |
| 0154 | 1.7787 | 4.231 | 29.979 | 0.857 | 0.389 | 0.1206 | 0.716 | 0.973 | 0.966 |
| 0155 | 0.6545 | 1.569 | 34.970 | 0.934 | 0.346 | 0.1062 | 0.701 | 1.009 | 1.005 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0112 | 0148 | +0.0525 | 0.0081 | +0.127 | 0.002 | 96.6% |
| 0148 | 0150 | -0.0024 | 0.0024 | +0.005 | 0.001 | 61.9% |
| 0150 | 0152 | +0.2146 | 0.0129 | -0.391 | 0.007 | 0.1% |
| 0150 | 0154 | +0.5419 | 0.0250 | -0.972 | 0.016 | 0.0% |
| 0152 | 0154 | +0.3274 | 0.0180 | -0.582 | 0.010 | 0.5% |
| 0128 | 0154 | +0.5426 | 0.0240 | -1.074 | 0.018 | 0.0% |
| 0128 | 0152 | +0.2152 | 0.0134 | -0.493 | 0.009 | 0.0% |
| 0128 | 0150 | +0.0006 | 0.0082 | -0.102 | 0.004 | 8.0% |
| h3_stock | 0148 | -1.2298 | 0.0511 | +1.162 | 0.016 | 99.2% |
| h3_stock | 0150 | -1.2322 | 0.0510 | +1.167 | 0.016 | 99.1% |
| h3_stock | 0152 | -1.0176 | 0.0514 | +0.776 | 0.014 | 96.6% |
| h3_stock | 0154 | -0.6902 | 0.0504 | +0.194 | 0.014 | 67.0% |
| 0113 | 0149 | +0.0211 | 0.0044 | +0.131 | 0.003 | 96.7% |
| 0149 | 0151 | +0.0047 | 0.0014 | +0.035 | 0.001 | 87.8% |
| 0151 | 0153 | +0.0982 | 0.0045 | -0.539 | 0.007 | 0.3% |
| 0151 | 0155 | +0.1210 | 0.0063 | -0.746 | 0.008 | 0.1% |
| 0153 | 0155 | +0.0227 | 0.0043 | -0.207 | 0.004 | 2.4% |
| 0129 | 0155 | +0.1647 | 0.0064 | -1.097 | 0.011 | 0.1% |
| 0129 | 0153 | +0.1419 | 0.0054 | -0.890 | 0.010 | 0.0% |
| 0129 | 0151 | +0.0437 | 0.0034 | -0.351 | 0.004 | 0.2% |
| flux_stock | 0149 | -0.1852 | 0.0132 | -0.885 | 0.023 | 8.4% |
| flux_stock | 0151 | -0.1805 | 0.0132 | -0.850 | 0.022 | 8.7% |
| flux_stock | 0153 | -0.0822 | 0.0141 | -1.389 | 0.024 | 3.1% |
| flux_stock | 0155 | -0.0595 | 0.0151 | -1.596 | 0.026 | 2.5% |

### Reducing depth versus reducing calls

Within the two-call models, use 0148/49 as the references
for adding native features. Compare 0152–0155 to 0150/51 for
the complete depth-reduction procedure. All these trials
start with weights from 0112/13. Compare the gains at fixed
training time, including the higher number of updates at
lower depths.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native inputs to two-call WiT | -0.0024 ± 0.0024 | +0.0047 ± 0.0014 | -0.19 ± 0.19 | +0.89 ± 0.26 | +1.08 ± 0.32 | +0.005 ± 0.001 | +0.035 ± 0.001 |
| Retain 12 of 16 flow blocks | +0.2146 ± 0.0129 | +0.0982 ± 0.0045 | +17.35 ± 1.13 | +18.41 ± 1.00 | +0.90 ± 1.06 | -0.391 ± 0.007 | -0.539 ± 0.007 |
| Retain 8 of 16 flow blocks | +0.5419 ± 0.0250 | +0.1210 ± 0.0063 | +43.82 ± 2.05 | +22.67 ± 1.51 | -14.71 ± 1.35 | -0.972 ± 0.016 | -0.746 ± 0.008 |

The native path improves PSNR, especially on FLUX.2. Its patch
FID improvement on H3 is only one local standard error and it
slightly hurts FLUX.2. Deleting four predictor blocks costs
17–18% in patch FID and 0.39–0.54 dB. Deleting half the blocks
brings the latency of two calls close to one full call.
The corresponding loss in quality is substantial.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0112 | 57.5 | 1.1866 | 2.7513 | 30.819 | 0.04442 | 0.4830 | 0.418 | 39.3507 |
| h3 | 0148 | 22.8 | 1.2391 | 2.7982 | 30.946 | 0.04458 | 0.4971 | 0.111 | 40.7525 |
| h3 | 0150 | 23.1 | 1.2367 | 2.7915 | 30.951 | 0.04451 | 0.4945 | 0.111 | 38.7722 |
| h3 | 0152 | 27.0 | 1.4513 | 3.3742 | 30.560 | 0.04908 | 0.5646 | 0.098 | 30.8305 |
| h3 | 0154 | 32.3 | 1.7787 | 4.2308 | 29.979 | 0.05589 | 0.6897 | 0.121 | 22.6108 |
| h3 | 0128 | 20.5 | 1.2361 | 2.5898 | 31.053 | 0.04389 | 0.4354 | 0.080 | 22.3927 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0113 | 57.6 | 0.5078 | 1.1270 | 35.550 | 0.01612 | 0.4833 | 0.477 | 38.9020 |
| flux | 0149 | 22.9 | 0.5289 | 1.1318 | 35.681 | 0.01593 | 0.4813 | 0.121 | 40.2704 |
| flux | 0151 | 23.3 | 0.5336 | 1.1249 | 35.716 | 0.01577 | 0.4811 | 0.113 | 38.7260 |
| flux | 0153 | 27.0 | 0.6318 | 1.6084 | 35.177 | 0.01821 | 0.5373 | 0.104 | 30.4821 |
| flux | 0155 | 32.0 | 0.6545 | 1.5691 | 34.970 | 0.01923 | 0.5336 | 0.106 | 23.7442 |
| flux | 0129 | 20.5 | 0.4899 | 0.9714 | 36.067 | 0.01476 | 0.4401 | 0.097 | 22.1606 |

The phase column reports periodic bias in byte levels. AlexNet
LPIPS differences below are in thousandths. Count an image as a
win when the candidate's distance is strictly lower. Use the
bottom and top reference texture fifths for the final columns.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0112 | 0148 | +0.16 ± 0.03 | 47.9% | +0.0141 ± 0.0010 | 28.5% | -0.09 | +0.85 |
| 0148 | 0150 | -0.08 ± 0.01 | 67.2% | -0.0026 ± 0.0003 | 62.6% | -0.01 | -0.19 |
| 0150 | 0152 | +4.57 ± 0.07 | 0.0% | +0.0701 ± 0.0013 | 3.8% | +2.43 | +6.56 |
| 0150 | 0154 | +11.38 ± 0.16 | 0.0% | +0.1952 ± 0.0030 | 1.1% | +5.99 | +15.97 |
| 0152 | 0154 | +6.81 ± 0.10 | 0.1% | +0.1251 ± 0.0024 | 2.4% | +3.56 | +9.41 |
| 0128 | 0154 | +12.00 ± 0.16 | 0.0% | +0.2543 ± 0.0030 | 0.4% | +6.53 | +16.50 |
| 0128 | 0152 | +5.19 ± 0.07 | 0.0% | +0.1292 ± 0.0014 | 0.2% | +2.97 | +7.09 |
| 0128 | 0150 | +0.62 ± 0.03 | 17.5% | +0.0592 ± 0.0013 | 5.9% | +0.54 | +0.52 |
| 0113 | 0149 | -0.19 ± 0.01 | 82.3% | -0.0020 ± 0.0010 | 54.5% | -0.19 | -0.14 |
| 0149 | 0151 | -0.16 ± 0.01 | 84.3% | -0.0002 ± 0.0005 | 50.4% | -0.00 | -0.37 |
| 0151 | 0153 | +2.44 ± 0.04 | 0.0% | +0.0562 ± 0.0017 | 9.3% | +1.26 | +3.65 |
| 0151 | 0155 | +3.45 ± 0.05 | 0.0% | +0.0525 ± 0.0017 | 11.3% | +1.73 | +5.33 |
| 0153 | 0155 | +1.01 ± 0.02 | 1.2% | -0.0037 ± 0.0013 | 53.0% | +0.48 | +1.68 |
| 0129 | 0155 | +4.47 ± 0.07 | 0.0% | +0.0935 ± 0.0020 | 4.7% | +2.15 | +7.21 |
| 0129 | 0153 | +3.45 ± 0.06 | 0.1% | +0.0972 ± 0.0021 | 3.5% | +1.67 | +5.54 |
| 0129 | 0151 | +1.02 ± 0.02 | 0.8% | +0.0409 ± 0.0014 | 11.2% | +0.42 | +1.89 |

With extra native inputs, LPIPS declines most on the textured
fifth in both encoders. Even so, the one-call models improve
on the 16-layer two-call native-input models for mean LPIPS,
mean color error, PSNR and whole-image FID. All 1,000 H3 images
and 999 FLUX.2 images favor one call over two eight-layer
calls on LPIPS. The one-call experiments used a different
initialization, loss history and training budget.

Continuing 0112/13 without architectural changes reduces
periodic error and improves PSNR by about 0.13 dB. It raises
patch FID by 0.0525 and 0.0211 respectively. This comparison
also changes pixel weight, phase loss, learning rate, seed and
runtime. Keep the original 0112 as the two-call H3 candidate
and carry both fixed-time models into longer trials.

### Transfer a Low decoder using paired native means

Use FLUX.2 0065 as the donor for H3 with a 5×5 stem and H3
0094 as the donor for FLUX.2 with a 3×3 stem. Retain two residual
blocks of width 128, the trunk and a 4× RGB head. The new
[frame-level fit](../../reports/vaes/taiga_transfer.md#2026-12-24-update--transfer-a-preview-with-its-global-context)
uses only the first 512 paired training means and the trained
donor. Compare all gains and offsets against changing the bias
alone. Measure the center 384² from a 512² prediction with
full-image context for the next 64 training photos.

| Adjustment | Ridge factor | H3 dB | FLUX.2 dB |
|---|---:|---:|---:|
| None | — | 21.335 | 20.764 |
| Bias | 0.001 | 24.351 | 22.834 |
| Bias | 0.02 | 24.270 | 22.831 |
| Bias | 0.5 | 24.218 | 22.756 |
| Gain and bias | 0.001 | 24.983 | 22.839 |
| Gain and bias | 0.02 | 25.054 | 22.914 |
| Gain and bias | 0.5 | 24.991 | 22.836 |

Proceed with the 0.02 gain and bias correction. It costs
nothing at inference and improves average PSNR by 3.21 and
1.57 dB on 37 additional full training frames versus
refitting the two input maps alone. Both synthetic layout
tests and the two real decoder imports reproduce all expected
weights. Changing the checking slice leaves fitted weights
unchanged. Next, check a short RGB adaptation for each.

### Reusing a fixed-time decoder

A trained one-call Medium with 64 extra channels and a native
skip now transfers from FLUX.2 0129 to H3 and H3 0128 to FLUX.2
using paired training means alone. Both trial packages reproduce
the donor exactly at export. Fit three new linear maps on 512
4KLSDB training images. The [feature diagnostics](../../reports/vaes/taiga_transfer.md#2026-12-24-update--transferring-a-wit-decoder-with-a-native-input)
use another 64. The native skip has the lowest explained variance,
21% and 34%. The synthetic checks cover both directions with
fixed-time and variable-time prediction, plus a variable-time
control without this skip. At matched inputs the largest FP32
output discrepancy across the six cases is 5.25e−6. Check RGB
adaptation separately before treating this as a quality result.

### Round 16f results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0156](runs/run_0156.py) | h3 | 0124 | Two gradients · 74% photos | 1.1428 | 2.534 | 31.07 | 0.33 | 0.897 | 204.898 | 10,072 |
| [0157](runs/run_0157.py) | flux | 0125 | Two gradients · 74% photos | 0.4093 | 0.968 | 36.45 | 0.38 | 0.956 | 202.912 | 10,128 |
| [0158](runs/run_0158.py) | h3 | 0126 | Long history · 74% photos | 1.1670 | 2.601 | 31.02 | 0.31 | 0.901 | 195.536 | 11,576 |
| [0159](runs/run_0159.py) | flux | 0127 | Long history · 74% photos | 0.4201 | 1.002 | 36.40 | 0.40 | 0.952 | 195.510 | 11,736 |
| [0160](runs/run_0160.py) | h3 | 0128 | One call · 74% photos | 1.1919 | 2.566 | 31.02 | 0.31 | 0.880 | 34.497 | 18,520 |
| [0161](runs/run_0161.py) | flux | 0129 | One call · 74% photos | 0.4772 | 0.971 | 36.04 | 0.32 | 0.942 | 34.164 | 18,552 |
| [0162](runs/run_0162.py) | h3 | 0130 | Low · 74% photos | 4.3979 | 6.589 | 28.62 | 0.47 | 0.741 | 0.761 | 29,800 |
| [0163](runs/run_0163.py) | flux | 0131 | Low · 74% photos | 3.2126 | 4.728 | 30.39 | 0.53 | 0.755 | 0.597 | 29,632 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0156 | 0.146 | 0.802 | 1.000 | 12.8 | 1.40 | 33,177 | 10 | 152.747 |
| 0157 | 0.058 | 0.766 | 1.005 | 12.8 | 1.41 | 33,350 | 10 | 153.028 |
| 0158 | 0.153 | 0.815 | 0.999 | 10.3 | 1.61 | 38,008 | 10 | 152.747 |
| 0159 | 0.042 | 0.777 | 1.006 | 10.3 | 1.64 | 38,533 | 10 | 153.028 |
| 0160 | 0.122 | 0.830 | 0.976 | 9.0 | 5.09 | 116,031 | 10 | 82.513 |
| 0161 | 0.125 | 0.799 | 1.015 | 9.0 | 5.10 | 116,213 | 10 | 82.802 |
| 0162 | 0.557 | 0.824 | 1.056 | 4.4 | 16.42 | 364,191 | 10 | 1.471 |
| 0163 | 1.279 | 0.830 | 1.146 | 4.4 | 16.33 | 362,093 | 10 | 1.112 |


### Optimized replays · 16f

Raw BF16 on Axis v1 1k at 1024². High uses four calls, shift 1.25, correction 0.55. High and one-call Medium use unit noise. Low is direct. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0156 | 1.1428 | 204.898 | eager | 204.898 | 1.1452 | +0.0025 | 31.07 | 130.752 | 1304 |
| 0157 | 0.4093 | 202.912 | eager | 202.912 | 0.4087 | -0.0006 | 36.45 | 128.903 | 1304 |
| 0158 | 1.1670 | 195.536 | eager | 195.536 | 1.1681 | +0.0010 | 31.02 | 124.141 | 1304 |
| 0159 | 0.4201 | 195.510 | eager | 195.510 | 0.4196 | -0.0006 | 36.40 | 124.138 | 1304 |
| 0160 | 1.1919 | 34.497 | eager | 34.497 | 1.1938 | +0.0020 | 31.02 | 22.242 | 284 |
| 0161 | 0.4772 | 34.164 | eager | 34.164 | 0.4767 | -0.0005 | 36.04 | 22.110 | 284 |
| 0162 | 4.3979 | 0.761 | eager | 0.761 | 4.3989 | +0.0010 | 28.62 | 0.363 | 44 |
| 0163 | 3.2126 | 0.597 | eager | 0.597 | 3.2131 | +0.0005 | 30.39 | 0.322 | 44 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0156 | 1.1452 | 2.539 | 31.067 | 0.897 | 0.330 | 0.1946 | 0.687 | 0.990 | 0.984 |
| 0157 | 0.4087 | 0.965 | 36.451 | 0.956 | 0.378 | 0.0484 | 0.677 | 1.004 | 1.001 |
| 0158 | 1.1681 | 2.609 | 31.018 | 0.900 | 0.309 | 0.2105 | 0.697 | 0.988 | 0.981 |
| 0159 | 0.4196 | 0.994 | 36.395 | 0.951 | 0.405 | 0.0406 | 0.679 | 1.003 | 0.999 |
| 0160 | 1.1938 | 2.575 | 31.017 | 0.880 | 0.310 | 0.0790 | 0.711 | 0.969 | 0.964 |
| 0161 | 0.4767 | 0.970 | 36.036 | 0.942 | 0.320 | 0.0823 | 0.698 | 1.012 | 1.009 |
| 0162 | 4.3989 | 6.589 | 28.615 | 0.741 | 0.472 | 0.9762 | 0.726 | 1.027 | 1.018 |
| 0163 | 3.2131 | 4.727 | 30.389 | 0.755 | 0.529 | 1.8893 | 0.728 | 1.165 | 1.156 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0124 | 0156 | -0.0683 | 0.0092 | +0.005 | 0.002 | 50.9% |
| 0126 | 0158 | -0.0003 | 0.0090 | -0.007 | 0.002 | 41.7% |
| 0128 | 0160 | -0.0423 | 0.0061 | -0.036 | 0.001 | 4.2% |
| 0130 | 0162 | -0.2087 | 0.0234 | -0.023 | 0.002 | 24.8% |
| h3_stock | 0156 | -1.3237 | 0.0507 | +1.282 | 0.019 | 98.7% |
| h3_stock | 0158 | -1.3008 | 0.0510 | +1.234 | 0.019 | 98.8% |
| h3_stock | 0160 | -1.2751 | 0.0508 | +1.233 | 0.018 | 99.2% |
| h3_stock | 0162 | +1.9300 | 0.1262 | -1.169 | 0.033 | 10.6% |
| 0102 30m | 0156 | -0.0230 | 0.0065 | -0.002 | 0.002 | 45.8% |
| 0102 30m | 0158 | -0.0001 | 0.0067 | -0.050 | 0.002 | 10.7% |
| 0156 | 0158 | +0.0229 | 0.0080 | -0.048 | 0.002 | 11.0% |
| 0125 | 0157 | -0.0106 | 0.0030 | -0.063 | 0.005 | 27.1% |
| 0127 | 0159 | -0.0006 | 0.0032 | -0.037 | 0.007 | 40.3% |
| 0129 | 0161 | -0.0132 | 0.0018 | -0.031 | 0.002 | 12.8% |
| 0131 | 0163 | -0.1978 | 0.0181 | -0.057 | 0.004 | 20.5% |
| flux_stock | 0157 | -0.3053 | 0.0129 | -0.115 | 0.017 | 34.7% |
| flux_stock | 0159 | -0.2945 | 0.0132 | -0.170 | 0.017 | 32.5% |
| flux_stock | 0161 | -0.2374 | 0.0131 | -0.530 | 0.022 | 16.9% |
| flux_stock | 0163 | +2.4991 | 0.1026 | -6.177 | 0.064 | 0.0% |
| 0103 30m | 0157 | -0.0077 | 0.0026 | +0.020 | 0.007 | 57.8% |
| 0103 30m | 0159 | +0.0031 | 0.0031 | -0.036 | 0.007 | 44.4% |
| 0157 | 0159 | +0.0109 | 0.0024 | -0.055 | 0.008 | 33.7% |

### Photo sampling at constant time

The base source supplies a batch of 256² crops from 1024²
frames. Larger supervised regions use fewer images per
update. Compute base area as the number of base samples times
256², and use the trainer's measured pixel counts for the
denominator. Extra resolutions of the same photo collection
belong to the secondary mix.

| Run | Target per draw | Samples | Photos by count | Supervised Gpx | Photos by area |
|---|---:|---:|---:|---:|---:|
| 0124 | 35% | 23,449 | 65.2% | 2.52 | 39.8% |
| 0156 | 74% | 33,177 | 91.0% | 2.53 | 78.3% |
| 0125 | 35% | 23,602 | 65.2% | 2.54 | 39.8% |
| 0157 | 74% | 33,350 | 91.0% | 2.54 | 78.2% |
| 0126 | 35% | 26,947 | 65.2% | 2.90 | 39.8% |
| 0158 | 74% | 38,008 | 90.9% | 2.90 | 77.9% |
| 0127 | 35% | 27,321 | 65.2% | 2.94 | 39.7% |
| 0159 | 74% | 38,533 | 90.9% | 2.94 | 77.9% |
| 0128 | 35% | 74,417 | 76.2% | 9.26 | 40.1% |
| 0160 | 74% | 116,031 | 94.6% | 9.17 | 78.4% |
| 0129 | 35% | 74,635 | 76.2% | 9.28 | 40.2% |
| 0161 | 74% | 116,213 | 94.6% | 9.19 | 78.4% |
| 0130 | 35% | 210,068 | 83.8% | 28.85 | 40.0% |
| 0162 | 74% | 364,191 | 96.5% | 29.57 | 77.9% |
| 0131 | 35% | 210,339 | 83.8% | 28.88 | 40.0% |
| 0163 | 74% | 362,093 | 96.5% | 29.40 | 77.9% |

Although the higher photo probability lowers the update count
by 6–10%, total supervised pixels change by less than 3%.
The proportion of samples from base photos grows to 91–97%.
The same stream contributes 78% of supervised pixels. This
comparison changes crop frequency and content source together.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 74% photos in High with two gradient calls | -0.0683 ± 0.0092 | -0.0106 ± 0.0030 | -5.63 ± 0.69 | -2.53 ± 0.67 | +3.29 ± 0.84 | +0.005 ± 0.002 | -0.063 ± 0.005 |
| 74% photos in High with longer moment averaging | -0.0003 ± 0.0090 | -0.0006 ± 0.0032 | -0.02 ± 0.77 | -0.15 ± 0.77 | -0.13 ± 1.17 | -0.007 ± 0.002 | -0.037 ± 0.007 |
| 74% photos in one-call Medium | -0.0423 ± 0.0061 | -0.0132 ± 0.0018 | -3.42 ± 0.45 | -2.70 ± 0.36 | +0.75 ± 0.54 | -0.036 ± 0.001 | -0.031 ± 0.002 |
| 74% photos in Low | -0.2087 ± 0.0234 | -0.1978 ± 0.0181 | -4.53 ± 0.49 | -5.80 ± 0.55 | -1.33 ± 0.61 | -0.023 ± 0.002 | -0.057 ± 0.004 |

The 0.995-retention High comparison ties on patch FID. With
two gradient calls, increasing the base draw probability helps
both encoders. The new models also beat the 30-minute 0102/03
scores, but that comparison changes two factors. It does not
isolate the effect of a second gradient call at 74%.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0124 | 10.8 | 1.2136 | 2.5120 | 31.062 | — | — | 0.193 | 130.4993 |
| h3 | 0156 | 10.1 | 1.1452 | 2.5385 | 31.067 | 0.04299 | 0.4719 | 0.195 | 130.7525 |
| h3 | 0126 | 12.4 | 1.1683 | 2.6105 | 31.026 | — | — | 0.222 | 124.1045 |
| h3 | 0158 | 11.6 | 1.1681 | 2.6089 | 31.018 | 0.04382 | 0.4765 | 0.211 | 124.1414 |
| h3 | 0128 | 20.5 | 1.2361 | 2.5898 | 31.053 | 0.04389 | 0.4354 | 0.080 | 22.3927 |
| h3 | 0160 | 18.5 | 1.1938 | 2.5753 | 31.017 | 0.04384 | 0.4375 | 0.079 | 22.2423 |
| h3 | 0130 | 31.7 | 4.6076 | 6.6868 | 28.639 | 0.09244 | 0.8389 | 1.044 | 0.3634 |
| h3 | 0162 | 29.8 | 4.3989 | 6.5888 | 28.615 | 0.09138 | 0.8272 | 0.976 | 0.3630 |
| h3 | 0102 30m | 12.4 | 1.1682 | 2.5943 | 31.069 | — | — | 0.206 | 126.2016 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0125 | 10.9 | 0.4193 | 0.9402 | 36.514 | — | — | 0.033 | 128.8329 |
| flux | 0157 | 10.1 | 0.4087 | 0.9646 | 36.451 | 0.01332 | 0.5170 | 0.048 | 128.9032 |
| flux | 0127 | 12.6 | 0.4202 | 0.9818 | 36.432 | — | — | 0.038 | 124.2381 |
| flux | 0159 | 11.7 | 0.4196 | 0.9935 | 36.395 | 0.01344 | 0.5040 | 0.041 | 124.1383 |
| flux | 0129 | 20.5 | 0.4899 | 0.9714 | 36.067 | 0.01476 | 0.4401 | 0.097 | 22.1606 |
| flux | 0161 | 18.6 | 0.4767 | 0.9702 | 36.036 | 0.01478 | 0.4375 | 0.082 | 22.1098 |
| flux | 0131 | 31.7 | 3.4109 | 4.8859 | 30.446 | 0.07324 | 0.8369 | 1.980 | 0.3197 |
| flux | 0163 | 29.6 | 3.2131 | 4.7275 | 30.389 | 0.07034 | 0.8179 | 1.889 | 0.3215 |
| flux | 0103 30m | 12.6 | 0.4164 | 0.9753 | 36.431 | — | — | 0.043 | 125.0863 |

Compare matched Low and one-call Medium trials on byte
reconstructions. LPIPS differences are in thousandths and
color distances use CIEDE2000 on 32-pixel blocks. Smooth and
textured denote the bottom and top fifths by reference gradient.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0128 | 0160 | -0.04 ± 0.02 | 49.6% | +0.0021 ± 0.0006 | 44.1% | +0.03 | -0.26 |
| 0130 | 0162 | -1.06 ± 0.06 | 76.1% | -0.0117 ± 0.0016 | 61.4% | -0.42 | -2.17 |
| 0129 | 0161 | +0.02 ± 0.01 | 40.0% | -0.0027 ± 0.0007 | 56.4% | +0.03 | +0.01 |
| 0131 | 0163 | -2.90 ± 0.10 | 90.2% | -0.0190 ± 0.0019 | 71.4% | -0.65 | -6.38 |

At Low, both LPIPS and color error decline, especially on
the textured fifth for LPIPS. The one-call gains on patch FID
come with very small LPIPS changes in opposite directions.
The reduced PSNR on both encoders bears watching. Increase
the share of base photos on Low and one-call Medium in the
longer schedule while retaining all other training streams.

## Round 16g · Larger DINOv2 groups and three-call training

All eight starts matched the weight signatures of their
references. All GPU preflights passed. Use earlier control rows
from 0102/03 at 30 minutes and 0128–0131 after the 30-minute
decay schedule. Reuse the five-source multiscale distribution,
initialization, RNG and batch geometry of each control. Keep
the feature jitter, pixel, phase, VGG, DINOv2 and adversarial
weights unchanged. Compare at fixed time, allowing a throughput
effect. Use raw BF16, all 1,000 clean native means on Axis v1 1k,
1024², seed 917, no HFF. Use unit Gaussian texture noise except
for direct Low.

* The standard moment objective matches 24 independent groups
  of 64 channels across four feature depths. Try 12 groups
  of 128. Each of the four DINOv2-S layers still supplies
  384 channels. The change doubles the stored covariance
  entries, captures additional correlations, and increases
  compute per update. Keep retention 0.97, ridge 0.05 and 20
  iterations for the matrix roots. Use an unchanged token
  discriminator on the complete vectors.
* Independently, train with three calls at shift 5/6 and
  correction 0.55 on 0078/79. Preserve the last positive time
  of 5/17 and differentiate only the final call. Compare to
  four calls at shift 1.25 after the same time on the same
  starting weights.

| Trial | Source | Compare | Start | Rate | Steps to warm up | DINOv2 group | Calls |
|---|---|---|---|---:|---:|---:|---:|
| 0164 | h3 | 0102 30m | 0078 | 3e-06 | 256 | 128 | 4 |
| 0165 | flux | 0103 30m | 0079 | 3e-06 | 256 | 128 | 4 |
| 0166 | h3 | 0102 30m | 0078 | 3e-06 | 256 | 64 | 3 |
| 0167 | flux | 0103 30m | 0079 | 3e-06 | 256 | 64 | 3 |
| 0168 | h3 | 0128 | 0086 | 6e-06 | 256 | 128 | 1 |
| 0169 | flux | 0129 | 0087 | 6e-06 | 256 | 128 | 1 |
| 0170 | h3 | 0130 | 0094 | 0.00016 | 384 | 128 | direct |
| 0171 | flux | 0131 | 0067 | 0.00016 | 256 | 128 | direct |

### Which input of the fixed-time predictor matters most?

Use the other native encoder on the same 64 calibration
checks to restore a path or a combination of paths in the
new Medium. No RGB training has taken place. Use the same
unit noise within each pair and across directions, seed 2917,
no HFF. Work on CPU in FP32 with original donor parameters
loaded from BF16 weights. Condition on the complete 1024²
training grids, render the central 512² and measure the
middle 384² before byte rounding. Bias is the absolute
per-image mean error averaged over RGB channels in byte
levels. Each change is versus using only the fitted inputs.
Report one paired image SE and fraction of images gaining
PSNR.

| Donor fields | H3 dB | H3 bias | H3 Δ dB | H3 wins | FLUX.2 dB | FLUX.2 bias | FLUX.2 Δ dB | FLUX.2 wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 21.108 | 12.681 | — | — | 21.209 | 9.849 | — | — |
| Base | 29.784 | 3.892 | +8.676 ± 0.215 | 100.0% | 28.173 | 1.315 | +6.964 ± 0.360 | 100.0% |
| Native | 21.174 | 12.627 | +0.066 ± 0.003 | 96.9% | 21.313 | 9.546 | +0.104 ± 0.011 | 87.5% |
| Context | 22.137 | 9.602 | +1.029 ± 0.073 | 95.3% | 21.713 | 9.491 | +0.504 ± 0.031 | 98.4% |
| Context + native | 22.209 | 9.542 | +1.102 ± 0.073 | 96.9% | 21.818 | 9.191 | +0.609 ± 0.032 | 98.4% |
| Base + context | 35.065 | 0.375 | +13.957 ± 0.378 | 100.0% | 30.482 | 0.513 | +9.273 ± 0.423 | 100.0% |
| Base + native | 29.910 | 3.828 | +8.802 ± 0.216 | 100.0% | 28.275 | 1.078 | +7.066 ± 0.376 | 100.0% |
| All three | 35.129 | 0.354 | +14.021 ± 0.376 | 100.0% | 30.522 | 0.318 | +9.313 ± 0.432 | 100.0% |

The base alone restores 8.68 and 6.96 dB. Restoring the raw
native inputs alone gains 0.07 and 0.10 dB, despite their
poor fitted R². The value of restoring full context also
depends on the base. Its gain conditional on a restored
base is 5.28 and 2.31 dB, much larger than 1.03 and 0.50
dB when the base is fitted. These interventions require
the other encoder. Only the first row is deployable using
the new encoder alone. No Axis data were used.

### Fusing the remaining preview convolutions

Measure complete 1024² BF16 graphs on an RTX 5090. Use 37
screened training inputs with the initial, calibrated weights of
0174, 0175 and 0178. These probes run before those scheduled
trials. Direct decodes, no HFF. The initial GPU check on the
previous round exposed an unfrozen wrapper. Freeze the preview
and each replacement before capture, and repeat all eight tasks.

Reference is the existing two-operation implementation of
convolution and postprocessing. Fuse activation, residual add
or global affine into the convolution. Take the median latency
saving across seven paired, shuffled blocks. Each configuration
gives spatial sites, output channels, input channels, stages
and warps. Error is measured on unsaturated RGB in byte levels.
For a residual layer change both blocks. Show the fastest
tested replacement per layer including the cases that lose.

| Run | Layer | Variants | Fastest replacement | Original µs | Gain µs | Faster blocks | RMS error | Max error |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 0174 | stem | 11 | 128 × 128 × 32 × 2 × 4 | 228.04 | -1.60 | 0/7 | 0.00000 | 0.00 |
| 0175 | stem | 11 | 64 × 64 × 32 × 3 × 4 | 142.98 | +2.18 | 7/7 | 0.00000 | 0.00 |
| 0174 | trunk | 22 | 128 × 64 × 64 × 3 × 4 | 226.88 | -0.56 | 3/7 | 0.01116 | 1.49 |
| 0175 | trunk | 22 | 128 × 64 × 64 × 3 × 4 | 144.35 | -0.80 | 2/7 | 0.01284 | 1.49 |
| 0174 | first | 18 | 128 × 64 × 64 × 3 × 4 | 230.08 | -1.82 | 0/7 | 0.06843 | 1.49 |
| 0174 | second | 22 | 64 × 64 × 64 × 3 × 4 | 226.84 | +2.31 | 7/7 | 0.03139 | 1.49 |
| 0178 | first | 8 | 64 × 32 × 64 × 3 × 2 | 203.58 | -4.13 | 0/7 | 0.05825 | 1.49 |
| 0178 | second | 11 | 64 × 64 × 32 × 3 × 4 | 204.67 | +4.08 | 7/7 | 0.00000 | 0.00 |

Of 125 replacements, the most useful exact operations on these
inputs are the FLUX.2 stem and the second convolutions of the
narrow H3 residual blocks. The second convolutions of wider
blocks also run faster but change output values. Retest with
the final trained weights for the new architectures. No changes
to the scored implementation yet.

### Reweighting large-scale errors in the alignment

Use the same one-call donors, fitted context and fitted native
inputs as in the path check. Keep the existing 3×3 convolution.
In the regression on donor **latent** features, add a term on
spatial means for the whole frame, for each 64² image region
or for both, while retaining the local fit. Keep each phase
separate. The extra terms do not use RGB. Then check their
effect on the first RGB prediction. No decoder training.
The first 512 screened pairs supply the regression data.

First use 64 training images at indices 512–575. Same FP32
center region, noise seed 2917 and no HFF as above. Larger
numbers of dB and smaller bias in byte levels are better.
Report change from the original projection with one paired
image standard error and the fraction of PSNR wins.

| Additional terms | H3 dB | H3 bias | H3 Δ dB | H3 wins | FLUX.2 dB | FLUX.2 bias | FLUX.2 Δ dB | FLUX.2 wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 21.108 | 12.681 | — | — | 21.209 | 9.849 | — | — |
| Frame ×4 | 21.534 | 10.212 | +0.427 ± 0.129 | 65.6% | 21.276 | 7.326 | +0.067 ± 0.167 | 45.3% |
| Frame ×16 | 21.534 | 9.289 | +0.426 ± 0.188 | 54.7% | 20.723 | 6.325 | -0.486 ± 0.241 | 34.4% |
| 64² ×4 | 21.163 | 12.482 | +0.055 ± 0.011 | 78.1% | 21.462 | 8.040 | +0.253 ± 0.101 | 50.0% |
| 64² ×16 | 21.218 | 12.305 | +0.110 ± 0.018 | 87.5% | 21.478 | 7.462 | +0.269 ± 0.137 | 46.9% |
| Both ×4 | 21.373 | 11.513 | +0.265 ± 0.053 | 71.9% | 21.459 | 7.267 | +0.250 ± 0.153 | 45.3% |

The joint weight of four for each scale looks promising on
average. Check all variants on 37 separate screened training
rows at indices 576–612 with seed 2981. These are also center
regions. Do not compare absolute PSNR between the two sets.

| Additional terms | H3 dB | H3 bias | H3 Δ dB | H3 wins | FLUX.2 dB | FLUX.2 bias | FLUX.2 Δ dB | FLUX.2 wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 22.803 | 8.508 | — | — | 22.627 | 7.030 | — | — |
| Frame ×4 | 22.390 | 8.110 | -0.413 ± 0.116 | 27.0% | 21.893 | 6.575 | -0.734 ± 0.130 | 18.9% |
| Frame ×16 | 21.981 | 8.314 | -0.822 ± 0.173 | 18.9% | 21.015 | 6.581 | -1.612 ± 0.183 | 10.8% |
| 64² ×4 | 22.863 | 8.379 | +0.061 ± 0.012 | 78.4% | 22.421 | 6.493 | -0.206 ± 0.087 | 37.8% |
| 64² ×16 | 22.901 | 8.288 | +0.098 ± 0.021 | 78.4% | 22.268 | 6.383 | -0.358 ± 0.110 | 32.4% |
| Both ×4 | 22.784 | 8.091 | -0.019 ± 0.047 | 45.9% | 22.147 | 6.449 | -0.480 ± 0.121 | 21.6% |

The joint effect reverses on FLUX.2. In fact, all five
additional objectives lower PSNR there although they reduce
mean color bias. On H3 the 64² terms alone deliver small
consistent gains while the frame-level term hurts on this
slice. Keep the plain regression. These calibration checks
do not establish the effect on fully trained weights.

### Per-image quality of the retimed FLUX.2 models

Use all 1,000 byte-rounded RGB outputs on Axis v1 1k, 1024².
BF16 optimized graphs with raw weights, no HFF. Stock rows use
the original eager decoder. FLUX.2 0105 and 0115 use four calls
at shift 1.25 or three at shift 5/6. Keep correction 0.55 and
unit noise, seed 917. The four Low comparisons are direct.
Supplement the earlier records with AlexNet LPIPS and CIEDE2000
on 32² block means. The 0115 runs used three and four separate
workers for three and four calls respectively. Both reproduce
the earlier PSNR values for every image with zero drift.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0130 | 31.7 | 4.6076 | 6.6868 | 28.639 | 0.09244 | 0.8389 | 1.044 | 0.3634 |
| h3 | 0132 | 31.8 | 5.0090 | 7.0420 | 28.506 | 0.09612 | 0.8641 | 1.051 | 0.3051 |
| h3 | 0132 fused RGB | 31.8 | 5.0089 | 7.0421 | 28.506 | 0.09612 | 0.8641 | 1.051 | 0.2748 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0131 | 31.7 | 3.4109 | 4.8859 | 30.446 | 0.07324 | 0.8369 | 1.980 | 0.3197 |
| flux | 0137 | 32.4 | 4.4098 | 7.9085 | 30.355 | 0.07127 | 0.9878 | 1.483 | 0.2261 |
| flux | 0137 fused RGB | 32.4 | 4.4097 | 7.9085 | 30.355 | 0.07127 | 0.9878 | 1.483 | 0.1913 |
| flux | 0105 3× aligned | 15.3 | 0.3937 | 0.8643 | 36.662 | 0.01293 | 0.4508 | 0.032 | 108.2803 |
| flux | 0115 3× aligned | 12.0 | 0.3672 | 0.6947 | 36.856 | 0.01217 | 0.4298 | 0.028 | 313.4598 |
| flux | 0115 | 12.0 | 0.3658 | 0.6924 | 36.870 | 0.01216 | 0.4276 | 0.028 | 414.2233 |
| flux | 0105 | 15.3 | 0.3936 | 0.8618 | 36.660 | 0.01294 | 0.4495 | 0.030 | 124.1054 |

Count a win only for a strictly smaller error. Express the
LPIPS difference in thousandths, including the first and last
texture fifths. The two fused RGB rows tie their previous
implementations to the precision shown in the absolute scores.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0130 | 0132 | +3.68 ± 0.06 | 0.6% | +0.0252 ± 0.0011 | 12.3% | +2.24 | +5.07 |
| 0132 | 0132 fused RGB | +0.00 ± 0.00 | 0.5% | -0.0000 ± 0.0000 | 0.6% | +0.00 | +0.00 |
| h3_stock | 0132 fused RGB | +34.63 ± 0.71 | 0.1% | +0.1918 ± 0.0081 | 21.1% | +15.49 | +55.91 |
| 0131 | 0137 | -1.97 ± 0.31 | 49.3% | +0.1508 ± 0.0046 | 10.2% | +5.25 | -11.71 |
| 0137 | 0137 fused RGB | +0.00 ± 0.00 | 0.5% | -0.0000 ± 0.0000 | 0.5% | -0.00 | -0.00 |
| flux_stock | 0137 fused RGB | +58.80 ± 0.97 | 0.0% | +0.5736 ± 0.0075 | 0.1% | +29.81 | +96.96 |
| flux_stock | 0105 3× aligned | +0.46 ± 0.07 | 43.6% | +0.0366 ± 0.0041 | 36.5% | -1.70 | +2.84 |
| flux_stock | 0115 3× aligned | -0.30 ± 0.06 | 58.9% | +0.0156 ± 0.0041 | 44.4% | -2.13 | +1.74 |
| flux_stock | 0115 | -0.31 ± 0.06 | 59.0% | +0.0134 ± 0.0041 | 44.3% | -2.14 | +1.72 |
| 0105 | 0105 3× aligned | -0.01 ± 0.00 | 58.5% | +0.0013 ± 0.0004 | 45.4% | -0.00 | -0.03 |
| 0115 | 0115 3× aligned | +0.01 ± 0.00 | 47.7% | +0.0022 ± 0.0008 | 42.7% | +0.01 | +0.02 |
| 0105 3× aligned | 0115 3× aligned | -0.76 ± 0.02 | 96.2% | -0.0210 ± 0.0026 | 65.8% | -0.43 | -1.10 |
| 0105 | 0115 | -0.78 ± 0.02 | 96.4% | -0.0219 ± 0.0025 | 67.9% | -0.44 | -1.14 |

Removing one call changes LPIPS by about 0.00001 on either
model. Moving from 103M to 502M at three calls improves LPIPS
on 962 images and color distance on 658. The larger model
beats native FLUX.2 on both FIDs, PSNR and mean LPIPS. It has
higher mean color error and worse LPIPS on the most textured
fifth. The 103M version has a lower patch FID, higher PSNR and
lower latency than stock, with a mean LPIPS cost of 0.00046.
Both models have less LPIPS error than stock on the least
textured fifth and more on the most textured fifth.

The FLUX.2 Low result is less intuitive. Switching from 0131
to 0137 raises patch FID by about one point and color error
by 0.151, yet mean LPIPS drops 0.00197. The highest texture
fifth improves by 0.01171 and the lowest loses 0.00525.
Keep the per-image and per-texture checks in the final replay.

### Round 16g results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0164](runs/run_0164.py) | h3 | 0102 | 128-channel moments | 1.1786 | 2.566 | 31.08 | 0.26 | 0.887 | 204.363 | 12,136 |
| [0165](runs/run_0165.py) | flux | 0103 | 128-channel moments | 0.4248 | 0.962 | 36.47 | 0.40 | 0.952 | 202.958 | 12,192 |
| [0166](runs/run_0166.py) | h3 | 0102 | Three-call training | 1.1722 | 2.586 | 31.04 | 0.35 | 0.897 | 167.642 | 13,152 |
| [0167](runs/run_0167.py) | flux | 0103 | Three-call training | 0.4168 | 0.962 | 36.50 | 0.36 | 0.946 | 167.727 | 13,352 |
| [0168](runs/run_0168.py) | h3 | 0128 | 128-channel moments | 1.2282 | 2.576 | 31.05 | 0.30 | 0.876 | 34.649 | 20,464 |
| [0169](runs/run_0169.py) | flux | 0129 | 128-channel moments | 0.4903 | 0.973 | 36.07 | 0.32 | 0.941 | 34.212 | 20,544 |
| [0170](runs/run_0170.py) | h3 | 0130 | 128-channel moments | 4.5901 | 6.682 | 28.63 | 0.51 | 0.736 | 0.753 | 31,728 |
| [0171](runs/run_0171.py) | flux | 0131 | 128-channel moments | 3.4022 | 4.860 | 30.45 | 0.52 | 0.749 | 0.629 | 31,664 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0164 | 0.130 | 0.811 | 0.991 | 10.3 | 1.57 | 26,342 | 10 | 152.747 |
| 0165 | 0.044 | 0.764 | 1.001 | 10.3 | 1.58 | 26,467 | 10 | 153.028 |
| 0166 | 0.146 | 0.807 | 0.996 | 10.3 | 1.71 | 28,469 | 10 | 152.747 |
| 0167 | 0.039 | 0.788 | 1.004 | 10.3 | 1.73 | 28,897 | 10 | 153.028 |
| 0168 | 0.133 | 0.836 | 0.973 | 9.0 | 5.14 | 74,355 | 10 | 82.513 |
| 0169 | 0.138 | 0.802 | 1.016 | 9.0 | 5.16 | 74,659 | 10 | 82.802 |
| 0170 | 0.631 | 0.824 | 1.048 | 4.4 | 16.04 | 210,339 | 10 | 1.471 |
| 0171 | 1.392 | 0.833 | 1.165 | 4.4 | 16.01 | 209,783 | 10 | 1.112 |


### Optimized replays · 16g

Raw BF16 on Axis v1 1k at 1024². Use unit noise for all predictors. High uses four calls at shift 1.25, or three at shift 5/6 for 0166 and 0167. Both use correction 0.55. Medium uses one fixed-time prediction. Low is direct. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0164 | 1.1786 | 204.363 | eager | 204.363 | 1.1804 | +0.0018 | 31.08 | 129.666 | 1304 |
| 0165 | 0.4248 | 202.958 | eager | 202.958 | 0.4242 | -0.0006 | 36.47 | 128.566 | 1304 |
| 0166 | 1.1722 | 167.642 | eager | 167.642 | 1.1772 | +0.0050 | 31.04 | 107.088 | 1304 |
| 0167 | 0.4168 | 167.727 | eager | 167.727 | 0.4164 | -0.0004 | 36.50 | 107.094 | 1304 |
| 0168 | 1.2282 | 34.649 | eager | 34.649 | 1.2304 | +0.0021 | 31.05 | 22.163 | 284 |
| 0169 | 0.4903 | 34.212 | eager | 34.212 | 0.4903 | -0.0000 | 36.07 | 22.004 | 284 |
| 0170 | 4.5901 | 0.753 | eager | 0.753 | 4.5902 | +0.0000 | 28.63 | 0.380 | 44 |
| 0171 | 3.4022 | 0.629 | eager | 0.629 | 3.4017 | -0.0005 | 30.45 | 0.327 | 44 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0164 | 1.1804 | 2.577 | 31.083 | 0.887 | 0.257 | 0.1861 | 0.689 | 0.984 | 0.977 |
| 0165 | 0.4242 | 0.958 | 36.467 | 0.952 | 0.407 | 0.0386 | 0.668 | 0.999 | 0.996 |
| 0166 | 1.1772 | 2.601 | 31.039 | 0.896 | 0.353 | 0.1912 | 0.685 | 0.991 | 0.984 |
| 0167 | 0.4164 | 0.959 | 36.501 | 0.946 | 0.367 | 0.0356 | 0.692 | 1.001 | 0.998 |
| 0168 | 1.2304 | 2.588 | 31.047 | 0.876 | 0.301 | 0.0871 | 0.717 | 0.968 | 0.963 |
| 0169 | 0.4903 | 0.968 | 36.068 | 0.941 | 0.320 | 0.0967 | 0.701 | 1.011 | 1.008 |
| 0170 | 4.5902 | 6.681 | 28.631 | 0.736 | 0.509 | 1.0472 | 0.726 | 1.019 | 1.010 |
| 0171 | 3.4017 | 4.861 | 30.450 | 0.749 | 0.522 | 1.9716 | 0.729 | 1.175 | 1.167 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0102 30m | 0164 | +0.0122 | 0.0052 | +0.014 | 0.002 | 67.5% |
| 0102 30m | 0166 | +0.0090 | 0.0060 | -0.029 | 0.003 | 18.3% |
| 0128 | 0168 | -0.0057 | 0.0014 | -0.006 | 0.000 | 15.3% |
| 0130 | 0170 | -0.0175 | 0.0057 | -0.008 | 0.001 | 24.7% |
| 0078 3× aligned | 0166 | +0.0216 | 0.0069 | +0.014 | 0.002 | 74.2% |
| h3_stock | 0164 | -1.2885 | 0.0509 | +1.298 | 0.019 | 99.0% |
| h3_stock | 0166 | -1.2917 | 0.0509 | +1.255 | 0.018 | 98.9% |
| h3_stock | 0168 | -1.2385 | 0.0506 | +1.262 | 0.017 | 99.3% |
| h3_stock | 0170 | +2.1213 | 0.1289 | -1.154 | 0.032 | 11.2% |
| 0103 30m | 0165 | +0.0078 | 0.0022 | +0.036 | 0.004 | 73.5% |
| 0103 30m | 0167 | -0.0000 | 0.0022 | +0.070 | 0.007 | 76.5% |
| 0129 | 0169 | +0.0004 | 0.0008 | +0.002 | 0.001 | 37.2% |
| 0131 | 0171 | -0.0092 | 0.0036 | +0.004 | 0.001 | 59.5% |
| 0079 3× aligned | 0167 | +0.0130 | 0.0023 | -0.007 | 0.004 | 51.5% |
| flux_stock | 0165 | -0.2898 | 0.0125 | -0.099 | 0.017 | 36.1% |
| flux_stock | 0167 | -0.2976 | 0.0128 | -0.065 | 0.017 | 38.3% |
| flux_stock | 0169 | -0.2238 | 0.0130 | -0.498 | 0.022 | 18.9% |
| flux_stock | 0171 | +2.6877 | 0.1013 | -6.116 | 0.064 | 0.0% |

### Larger covariances help Low most consistently

The following changes use identical training time. The first
two comparisons use 30-minute snapshots of 0102/03 while the
others use the final 30-minute controls 0128–0131. Keep the
same schedules through this point and allow the throughput
to vary. Each uncertainty is conditional on the trained weights.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128-channel DINOv2 moments in High | +0.0122 ± 0.0052 | +0.0078 ± 0.0022 | +1.05 ± 0.45 | +1.86 ± 0.52 | +0.81 ± 0.73 | +0.014 ± 0.002 | +0.036 ± 0.004 |
| Train High with three aligned calls | +0.0090 ± 0.0060 | -0.0000 ± 0.0022 | +0.77 ± 0.52 | -0.00 ± 0.52 | -0.77 ± 0.77 | -0.029 ± 0.003 | +0.070 ± 0.007 |
| 128-channel DINOv2 moments in one-call Medium | -0.0057 ± 0.0014 | +0.0004 ± 0.0008 | -0.47 ± 0.11 | +0.08 ± 0.17 | +0.55 ± 0.21 | -0.006 ± 0.000 | +0.002 ± 0.001 |
| 128-channel DINOv2 moments in Low | -0.0175 ± 0.0057 | -0.0092 ± 0.0036 | -0.38 ± 0.12 | -0.27 ± 0.10 | +0.11 ± 0.14 | -0.008 ± 0.001 | +0.004 ± 0.001 |

For High, covariance groups of 128 channels raise PSNR by
0.014–0.036 dB but increase patch FID by 1.05–1.86%. At Low
the direction reverses for patch FID. The gains of 0.38% on H3
and 0.27% on FLUX.2 are small compared with the previous photo
mixture effect. In one-call Medium H3 benefits by 0.47% and
FLUX.2 ties. No replication over training seeds here.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0102 30m | 12.4 | 1.1682 | 2.5943 | 31.069 | — | — | 0.206 | 126.2016 |
| h3 | 0164 | 12.1 | 1.1804 | 2.5771 | 31.083 | 0.04323 | 0.4627 | 0.186 | 129.6664 |
| h3 | 0166 | 13.2 | 1.1772 | 2.6006 | 31.039 | 0.04306 | 0.4873 | 0.191 | 107.0882 |
| h3 | 0128 | 20.5 | 1.2361 | 2.5898 | 31.053 | 0.04389 | 0.4354 | 0.080 | 22.3927 |
| h3 | 0168 | 20.5 | 1.2304 | 2.5877 | 31.047 | 0.04382 | 0.4346 | 0.087 | 22.1633 |
| h3 | 0130 | 31.7 | 4.6076 | 6.6868 | 28.639 | 0.09244 | 0.8389 | 1.044 | 0.3634 |
| h3 | 0170 | 31.7 | 4.5902 | 6.6811 | 28.631 | 0.09235 | 0.8399 | 1.047 | 0.3804 |
| h3 | 0078 3× aligned | 13.9 | 1.1555 | 2.5827 | 31.026 | — | — | 0.150 | 108.4617 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0103 30m | 12.6 | 0.4164 | 0.9753 | 36.431 | — | — | 0.043 | 125.0863 |
| flux | 0165 | 12.2 | 0.4242 | 0.9583 | 36.467 | 0.01328 | 0.4950 | 0.039 | 128.5660 |
| flux | 0167 | 13.4 | 0.4164 | 0.9590 | 36.501 | 0.01335 | 0.4887 | 0.036 | 107.0941 |
| flux | 0129 | 20.5 | 0.4899 | 0.9714 | 36.067 | 0.01476 | 0.4401 | 0.097 | 22.1606 |
| flux | 0169 | 20.5 | 0.4903 | 0.9676 | 36.068 | 0.01475 | 0.4392 | 0.097 | 22.0041 |
| flux | 0131 | 31.7 | 3.4109 | 4.8859 | 30.446 | 0.07324 | 0.8369 | 1.980 | 0.3197 |
| flux | 0171 | 31.7 | 3.4017 | 4.8608 | 30.450 | 0.07273 | 0.8310 | 1.972 | 0.3270 |
| flux | 0079 3× aligned | 14.0 | 0.4034 | 0.9310 | 36.508 | — | — | 0.033 | 114.2248 |

The paired LPIPS difference below is in thousandths, including
the least and most textured fifths. Wider groups improve LPIPS
on 87% of FLUX.2 Low images. This includes an average change
of −0.00103 on the most textured fifth. Keep 64 channels on
High and try 128 on Low and one-call Medium after decay.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0128 | 0168 | -0.06 ± 0.00 | 72.7% | -0.0007 ± 0.0005 | 53.2% | -0.02 | -0.15 |
| 0130 | 0170 | -0.08 ± 0.01 | 59.6% | +0.0010 ± 0.0007 | 47.9% | -0.05 | -0.09 |
| 0129 | 0169 | -0.01 ± 0.00 | 59.8% | -0.0009 ± 0.0002 | 59.0% | -0.01 | -0.03 |
| 0131 | 0171 | -0.50 ± 0.02 | 87.1% | -0.0059 ± 0.0007 | 63.7% | -0.07 | -1.03 |

### Direct three-call training

Training with shift 5/6 allows 6% more updates. Compared
with the four-call 30-minute checkpoints the change in patch
FID is within 1.5 local standard errors on H3 and near zero
on FLUX.2. PSNR falls by 0.029 dB on H3 and improves 0.070 dB
on FLUX.2. At this point the learning rate is still at its
peak. Both trials trail their initial three-call scores on
patch FID. Avoid selecting a schedule based on a short trial
without decay alone. Test a complete three-call schedule for
both FLUX.2 predictor sizes. Retain two calls on H3.

## Round 16h · Cost of a narrower 4× output head

All eight GPU checks passed. The first six runs are two
three-way tests, each at 18 minutes. Initialize from raw
0132 for H3 and 0137 for FLUX.2. The controls continue at the
original width. The last two trials test a different initial
model for each source. On H3, keep the two skips but narrow
both residual branches to 32. On FLUX.2, keep one residual
block and drop the trunk convolution.

As in 0136, fit with crops and global descriptors from 512
training frames. Measure RGB RMS on crops from a further 64.
The [fitting code](../../scripts/analysis/ar12_taiga/fit_channels.py)
retains channel groups, then refits the following convolution.
No Axis images enter the fits. All trials train with full-frame
global affine conditioning, batch 16 at 256² on the base
photos, the same multiscale mix, seed 36551, peak rate
0.00016 and 384 warmup updates. Keep the phase
penalty, VGG features and critics, DINOv2 moments and token
critic at the settings used in 0130/31. Direct raw BF16, no
HFF or stochastic texture generation. Test Axis v1 1k at
1024², including the optimized graph with fused context and
a fresh RGB output.

| Run | Source | Start | Channels | Fit RGB RMS in levels |
|---|---|---|---:|---:|
| 0172 | h3 | 0132 | 64 | — |
| 0173 | flux | 0137 | 64 | — |
| 0174 | h3 | 0132 | 32 | 2.795 |
| 0175 | flux | 0137 | 32 | 4.089 |
| 0176 | h3 | 0132 | 16 | 6.425 |
| 0177 | flux | 0137 | 16 | 8.321 |
| 0178 | h3 | 0134 | 32 | 2.833 |
| 0179 | flux | 0139 | 32 | 4.084 |

### Gated residual and normalization fusion · 24 December 2026

Can a single kernel multiply the gated update, add it to
the residual and perform the following adaptive LayerNorm?
Use BF16 on an RTX 5090. Force a rounded BF16 multiply
in the skip path to avoid changing its value through a fused
multiply-add. On synthetic inputs shaped 2×96×128 with 576 or
1,152 channels the 4-row 4-warp version reproduces the skip
exactly. In the subsequent normalized output, 2 of 28,311,552
entries differ at width 576 and none at 1,152. Speedups in
isolation are about 18 and 46 microseconds per invocation.

Test the whole optimized CUDA Graph using three 1024² training
images with unit texture noise, seeds 917–919 and no HFF.
Report unequal unrounded output values out of 9,437,184, with
maximum absolute differences in pixel levels. Timing uses five
shuffled blocks and the median paired improvement over the
existing optimized graph. Use raw models, 0106 and 0112 on H3,
0105 and 0115 on FLUX.2. For 0115 use three calls at shift 5/6.

| Model | Calls | Rows | Warps | Changed RGB | Max error | Before ms | After ms | Gain ms | Faster blocks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0106 | 2 | 4 | 4 | 5308701 | 26.3498 | 91.25 | 90.16 | +1.09 | 5/5 |
| 0106 | 2 | 2 | 2 | 5319936 | 23.0347 | 91.25 | 90.17 | +1.08 | 5/5 |
| 0105 | 4 | 4 | 4 | 4689899 | 12.9492 | 123.23 | 121.09 | +2.11 | 5/5 |
| 0105 | 4 | 2 | 2 | 4684856 | 14.7546 | 123.23 | 121.05 | +2.22 | 5/5 |
| 0112 | 2 | 4 | 4 | 5269604 | 11.3306 | 38.48 | 37.44 | +1.03 | 5/5 |
| 0112 | 2 | 2 | 2 | 5281650 | 9.4629 | 38.48 | 37.41 | +1.02 | 5/5 |
| 0115 | 3 | 4 | 4 | 3985744 | 9.1827 | 298.72 | 294.17 | +4.64 | 5/5 |
| 0115 | 3 | 2 | 2 | 3981695 | 11.9531 | 298.72 | 294.13 | +4.59 | 5/5 |

All candidates win all five timing blocks, yet the largest
pixel deviations are 9–26 levels. A test at the scale of a
single residual is insufficient to warrant substituting the
kernel in a decoder. Keep the established inference path.

### Correct the initial one-call base per frame

Try a different strategy after observing that the bias from
the transferred 3×3 convolution depends heavily on image
content. Each calibration example supplies a per-channel
gain and offset from regressing the donor base on the new
base, or a simple difference of means for bias-only tests.
Fit a single linear map from full-frame channel means or
from the concatenation of means, standard deviations and
RMS residuals from 2×2 pooling. Center and standardize the
descriptors, use ridge strength 0.1, fit on 512 paired training
images. The last two controls calculate their parameters
directly from both encoders and would require the donor at
inference. No RGB supervision for fitting.

Use the same fixed one-call weights, noise and image areas as
above. H3 uses the FLUX.2 0129 donor, FLUX.2 uses the H3
0128 donor. Report bias in byte levels, dB changes vs the
local fit with paired SE and fraction of PSNR wins.
On 64 training images, seed 2917,

| Additional terms | H3 dB | H3 bias | H3 Δ dB | H3 wins | FLUX.2 dB | FLUX.2 bias | FLUX.2 Δ dB | FLUX.2 wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 21.108 | 12.681 | — | — | 21.209 | 9.849 | — | — |
| Means, bias | 22.921 | 7.237 | +1.813 ± 0.167 | 98.4% | 22.981 | 3.732 | +1.771 ± 0.216 | 87.5% |
| Moments, bias | 22.730 | 7.654 | +1.622 ± 0.142 | 96.9% | 22.986 | 3.838 | +1.776 ± 0.210 | 87.5% |
| Moments, gain + bias | 23.446 | 7.137 | +2.338 ± 0.158 | 98.4% | 23.405 | 3.608 | +2.196 ± 0.210 | 89.1% |
| Donor, bias | 23.170 | 6.205 | +2.063 ± 0.211 | 96.9% | 23.158 | 2.534 | +1.949 ± 0.246 | 85.9% |
| Donor, gain + bias | 24.274 | 5.169 | +3.166 ± 0.227 | 100.0% | 23.807 | 2.359 | +2.598 ± 0.268 | 89.1% |

On 37 more training images, seed 2981,

| Additional terms | H3 dB | H3 bias | H3 Δ dB | H3 wins | FLUX.2 dB | FLUX.2 bias | FLUX.2 Δ dB | FLUX.2 wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 22.803 | 8.508 | — | — | 22.627 | 7.030 | — | — |
| Means, bias | 24.004 | 5.119 | +1.201 ± 0.118 | 100.0% | 23.704 | 2.629 | +1.077 ± 0.144 | 91.9% |
| Moments, bias | 23.972 | 5.253 | +1.169 ± 0.120 | 100.0% | 23.705 | 2.806 | +1.078 ± 0.141 | 94.6% |
| Moments, gain + bias | 24.953 | 4.593 | +2.151 ± 0.185 | 97.3% | 24.187 | 2.511 | +1.560 ± 0.162 | 97.3% |
| Donor, bias | 24.116 | 5.072 | +1.314 ± 0.147 | 94.6% | 23.784 | 2.112 | +1.157 ± 0.155 | 94.6% |
| Donor, gain + bias | 25.332 | 3.963 | +2.530 ± 0.249 | 97.3% | 24.307 | 2.194 | +1.680 ± 0.184 | 94.6% |

Full-frame gain and bias recover 2.15 and 1.56 dB on the
second set, winning 36/37 cases for each source. These are
initialization gains on crops. They leave open the question
of improvement in patch FID after RGB adaptation. Plan a
matched ablation using the same schedule, keeping the
correction as a trainable part of the decoder. No Axis data
were used to fit the correction.

### Does the same input matter most on High?

Use the same 64 training images, center regions, seed 2917 and
unit noise as in the one-call experiment. Use FLUX.2 model
0079 as the donor on H3 and H3 model 0078 on FLUX.2, four
calls at shift 1.25 with correction 0.55, no HFF. Both have
no direct native connection into the RGB readout.

| Donor fields | H3 dB | H3 bias | H3 Δ dB | H3 wins | FLUX.2 dB | FLUX.2 bias | FLUX.2 Δ dB | FLUX.2 wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 21.153 | 12.397 | — | — | 21.104 | 9.604 | — | — |
| Base | 30.413 | 3.434 | +9.261 ± 0.234 | 100.0% | 27.813 | 1.486 | +6.709 ± 0.355 | 100.0% |
| Context | 21.928 | 9.872 | +0.776 ± 0.064 | 93.8% | 21.666 | 9.107 | +0.563 ± 0.039 | 98.4% |
| Base + context | 35.580 | 0.376 | +14.427 ± 0.367 | 100.0% | 30.486 | 0.310 | +9.382 ± 0.433 | 100.0% |

Restoring only the stride-8 base improves PSNR on all 64
images in each direction. Restoring context helps much more
when the base is right. Its conditional gain is 5.17 dB on H3
and 2.67 dB on FLUX.2. Only the first row can be evaluated
without having both encoders. The very high last-row H3 score
comes from using the much more informative FLUX.2 latents.

### Round 16h results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0172](runs/run_0172.py) | h3 | 0132 | Continued Low from 0132 | 4.9214 | 6.971 | 28.55 | 0.51 | 0.734 | 0.723 | 19,056 |
| [0173](runs/run_0173.py) | flux | 0137 | Continued Low from 0137 | 4.1588 | 7.519 | 30.45 | 0.60 | 0.779 | 0.592 | 19,264 |
| [0174](runs/run_0174.py) | h3 | 0132 | Low middle 32 from 0132 | 5.1890 | 7.074 | 28.48 | 0.51 | 0.722 | 0.634 | 19,376 |
| [0175](runs/run_0175.py) | flux | 0137 | Low middle 32 from 0137 | 5.2328 | 8.482 | 30.07 | 0.64 | 0.757 | 0.500 | 19,688 |
| [0176](runs/run_0176.py) | h3 | 0132 | Low middle 16 from 0132 | 7.2199 | 7.691 | 28.28 | 0.56 | 0.683 | 0.752 | 19,336 |
| [0177](runs/run_0177.py) | flux | 0137 | Low middle 16 from 0137 | 7.4711 | 9.752 | 29.38 | 0.66 | 0.703 | 0.493 | 19,552 |
| [0178](runs/run_0178.py) | h3 | 0134 | Low middle 32 from 0134 | 5.7147 | 7.511 | 28.34 | 0.54 | 0.714 | 0.681 | 19,232 |
| [0179](runs/run_0179.py) | flux | 0139 | Low middle 32 from 0139 | 4.2587 | 6.795 | 30.33 | 0.62 | 0.751 | 0.569 | 19,168 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0172 | 0.596 | 0.825 | 1.039 | 4.4 | 16.06 | 125,944 | 10 | 1.175 |
| 0173 | 1.051 | 0.843 | 1.105 | 4.4 | 16.24 | 127,382 | 10 | 0.623 |
| 0174 | 0.626 | 0.829 | 1.028 | 4.4 | 16.34 | 128,189 | 10 | 1.014 |
| 0175 | 1.194 | 0.844 | 1.134 | 4.4 | 16.60 | 130,236 | 10 | 0.461 |
| 0176 | 1.194 | 0.831 | 1.156 | 4.4 | 16.30 | 127,969 | 10 | 0.933 |
| 0177 | 1.422 | 0.860 | 1.165 | 4.4 | 16.48 | 129,300 | 10 | 0.381 |
| 0178 | 0.627 | 0.830 | 1.034 | 4.4 | 16.22 | 127,193 | 10 | 0.867 |
| 0179 | 1.248 | 0.844 | 1.071 | 4.4 | 16.16 | 126,750 | 10 | 0.609 |


### Optimized replays · 16h

Raw BF16 on Axis v1 1k at 1024². All eight Low models are deterministic with a 4× RGB head. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0172 | 4.9214 | 0.723 | eager | 0.723 | 4.9216 | +0.0001 | 28.55 | 0.310 | 44 |
| 0173 | 4.1588 | 0.592 | eager | 0.592 | 4.1588 | +0.0001 | 30.45 | 0.226 | 44 |
| 0174 | 5.1890 | 0.634 | eager | 0.634 | 5.1891 | +0.0001 | 28.48 | 0.265 | 44 |
| 0175 | 5.2328 | 0.500 | eager | 0.500 | 5.2328 | -0.0000 | 30.07 | 0.187 | 44 |
| 0176 | 7.2199 | 0.752 | eager | 0.752 | 7.2198 | -0.0001 | 28.28 | 0.258 | 44 |
| 0177 | 7.4711 | 0.493 | eager | 0.493 | 7.4714 | +0.0004 | 29.38 | 0.192 | 44 |
| 0178 | 5.7147 | 0.681 | eager | 0.681 | 5.7148 | +0.0001 | 28.34 | 0.242 | 44 |
| 0179 | 4.2587 | 0.569 | eager | 0.569 | 4.2589 | +0.0002 | 30.33 | 0.216 | 44 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0172 | 4.9216 | 6.971 | 28.550 | 0.734 | 0.510 | 1.0356 | 0.727 | 1.004 | 0.995 |
| 0173 | 4.1588 | 7.521 | 30.455 | 0.779 | 0.602 | 1.4493 | 0.742 | 1.089 | 1.081 |
| 0174 | 5.1891 | 7.075 | 28.480 | 0.722 | 0.508 | 1.0849 | 0.735 | 0.999 | 0.991 |
| 0175 | 5.2328 | 8.482 | 30.071 | 0.757 | 0.636 | 1.5459 | 0.745 | 1.111 | 1.102 |
| 0176 | 7.2198 | 7.690 | 28.279 | 0.683 | 0.565 | 1.5629 | 0.738 | 1.144 | 1.135 |
| 0177 | 7.4714 | 9.753 | 29.379 | 0.703 | 0.662 | 1.7547 | 0.762 | 1.171 | 1.161 |
| 0178 | 5.7148 | 7.511 | 28.337 | 0.714 | 0.539 | 1.0661 | 0.737 | 1.000 | 0.992 |
| 0179 | 4.2589 | 6.795 | 30.328 | 0.751 | 0.616 | 1.6189 | 0.749 | 1.082 | 1.075 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0132 | 0172 | -0.0874 | 0.0188 | +0.044 | 0.001 | 92.0% |
| 0132 | 0174 | +0.1801 | 0.0283 | -0.026 | 0.002 | 33.5% |
| 0132 | 0176 | +2.2108 | 0.0987 | -0.227 | 0.006 | 8.4% |
| 0134 | 0178 | +0.2373 | 0.0299 | -0.024 | 0.002 | 34.5% |
| 0172 | 0174 | +0.2675 | 0.0229 | -0.070 | 0.002 | 8.9% |
| 0172 | 0176 | +2.2982 | 0.1028 | -0.271 | 0.006 | 2.9% |
| 0174 | 0176 | +2.0307 | 0.0946 | -0.200 | 0.005 | 2.5% |
| 0174 | 0178 | +0.5257 | 0.0252 | -0.143 | 0.003 | 2.5% |
| h3_stock | 0172 | +2.4527 | 0.1361 | -1.235 | 0.034 | 9.8% |
| h3_stock | 0174 | +2.7202 | 0.1444 | -1.305 | 0.035 | 9.8% |
| h3_stock | 0176 | +4.7509 | 0.2117 | -1.505 | 0.039 | 8.3% |
| h3_stock | 0178 | +3.2459 | 0.1552 | -1.448 | 0.037 | 8.6% |
| 0137 | 0173 | -0.2509 | 0.0131 | +0.100 | 0.003 | 94.9% |
| 0137 | 0175 | +0.8230 | 0.0360 | -0.284 | 0.005 | 2.9% |
| 0137 | 0177 | +3.0617 | 0.1045 | -0.976 | 0.009 | 0.2% |
| 0139 | 0179 | +0.7867 | 0.0364 | -0.288 | 0.005 | 1.3% |
| 0173 | 0175 | +1.0740 | 0.0376 | -0.384 | 0.005 | 0.7% |
| 0173 | 0177 | +3.3126 | 0.1075 | -1.075 | 0.010 | 0.0% |
| 0175 | 0177 | +2.2387 | 0.0836 | -0.691 | 0.007 | 0.1% |
| 0175 | 0179 | -0.9739 | 0.0732 | +0.258 | 0.009 | 90.8% |
| flux_stock | 0173 | +3.4448 | 0.1113 | -6.111 | 0.062 | 0.0% |
| flux_stock | 0175 | +4.5187 | 0.1331 | -6.495 | 0.064 | 0.0% |
| flux_stock | 0177 | +6.7574 | 0.1920 | -7.186 | 0.068 | 0.0% |
| flux_stock | 0179 | +3.5448 | 0.1087 | -6.237 | 0.064 | 0.0% |

### Reduce the width of the last feature map

Measure changes against the controls 0172/73. Every trial
has 18 minutes of RGB training. The earlier layers differ
by native encoder, so the interaction includes the difference
between the H3 residual tower and the FLUX.2 projection.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Low 4× head with 32 input channels | +0.2675 ± 0.0229 | +1.0740 ± 0.0376 | +5.44 ± 0.45 | +25.82 ± 0.84 | +19.34 ± 0.86 | -0.070 ± 0.002 | -0.384 ± 0.005 |
| Low 4× head with 16 input channels | +2.2982 ± 0.1028 | +3.3126 ± 0.1075 | +46.70 ± 1.62 | +79.65 ± 2.26 | +22.47 ± 1.90 | -0.271 ± 0.006 | -1.075 ± 0.010 |

Halving the last feature width to 32 costs 5.44% on H3
and 25.82% on FLUX.2. The original models that retain
64 channels benefit from further training. The 16-channel
setting misses the target by more than 2 patch FID on both.
Keep 32 in the next long test. It needs gains of 3.65%
and 4.45% respectively to pass.

### Fused input and fresh RGB output

Repeat the same Axis test after fusing the input packing,
global descriptor and the output projection as in Round 16c.
Use raw BF16 weights, no sampling or HFF. In the next two
tables the standard and fused columns show the original
single-block medians, in milliseconds.

| Run | Parameters | Standard ms | Fused ms | Fused p95 | Pool MiB | Patch FID | Whole FID | PSNR | Phase RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0172 | 1,175,472 | 0.3104 | 0.2804 | 0.3030 | 22.0 | 4.9216 | 6.971 | 28.550 | 1.036 |
| 0173 | 622,768 | 0.2263 | 0.2167 | 0.2378 | 22.0 | 4.1590 | 7.521 | 30.455 | 1.449 |
| 0174 | 1,014,064 | 0.2649 | 0.2307 | 0.2468 | 22.0 | 5.1890 | 7.075 | 28.480 | 1.085 |
| 0175 | 461,360 | 0.1874 | 0.1739 | 0.1952 | 22.0 | 5.2328 | 8.482 | 30.071 | 1.546 |
| 0176 | 933,360 | 0.2583 | 0.2128 | 0.2294 | 22.0 | 7.2199 | 7.690 | 28.279 | 1.563 |
| 0177 | 380,656 | 0.1925 | 0.1290 | 0.1368 | 22.0 | 7.4714 | 9.753 | 29.379 | 1.755 |
| 0178 | 866,544 | 0.2423 | 0.2097 | 0.2434 | 24.0 | 5.7147 | 7.511 | 28.337 | 1.066 |
| 0179 | 608,944 | 0.2161 | 0.1922 | 0.1987 | 22.0 | 4.2588 | 6.795 | 30.328 | 1.619 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0172 | 0172 fused RGB | +0.0000 | 0.0001 | +0.000 | 0.000 | 0.9% |
| 0174 | 0174 fused RGB | -0.0000 | 0.0001 | +0.000 | 0.000 | 0.6% |
| 0176 | 0176 fused RGB | +0.0001 | 0.0001 | +0.000 | 0.000 | 0.6% |
| 0178 | 0178 fused RGB | -0.0001 | 0.0001 | +0.000 | 0.000 | 0.3% |
| 0132 fused RGB | 0172 fused RGB | -0.0873 | 0.0188 | +0.044 | 0.001 | 92.0% |
| 0132 fused RGB | 0174 fused RGB | +0.1802 | 0.0283 | -0.026 | 0.002 | 33.5% |
| 0132 fused RGB | 0176 fused RGB | +2.2110 | 0.0987 | -0.227 | 0.006 | 8.4% |
| 0132 fused RGB | 0178 fused RGB | +0.7058 | 0.0385 | -0.169 | 0.004 | 7.3% |
| 0173 | 0173 fused RGB | +0.0002 | 0.0002 | +0.000 | 0.000 | 0.5% |
| 0175 | 0175 fused RGB | -0.0000 | 0.0000 | -0.000 | 0.000 | 0.0% |
| 0177 | 0177 fused RGB | -0.0000 | 0.0001 | -0.000 | 0.000 | 0.5% |
| 0179 | 0179 fused RGB | -0.0000 | 0.0000 | +0.000 | 0.000 | 0.6% |
| 0137 fused RGB | 0173 fused RGB | -0.2507 | 0.0131 | +0.100 | 0.003 | 94.9% |
| 0137 fused RGB | 0175 fused RGB | +0.8231 | 0.0360 | -0.284 | 0.005 | 2.9% |
| 0137 fused RGB | 0177 fused RGB | +3.0617 | 0.1045 | -0.976 | 0.009 | 0.2% |
| 0137 fused RGB | 0179 fused RGB | -0.1509 | 0.0810 | -0.027 | 0.011 | 36.3% |

The fused graph changes patch FID by at most 0.0002 on
these models. On the fastest readout the formulation can
save more than 30% of total time. Check the repeat medians
before ranking the candidates.

| Run | FIDₚ | LPIPS | ΔE00 | dB |
|---|---:|---:|---:|---:|
| 0172 | 4.9216 | 0.09511 | 0.8509 | 28.550 |
| 0174 | 5.1890 | 0.09826 | 0.8607 | 28.480 |
| 0176 | 7.2199 | 0.10873 | 0.8950 | 28.279 |
| 0178 | 5.7147 | 0.10232 | 0.8812 | 28.337 |
| 0173 | 4.1590 | 0.06904 | 0.9814 | 30.455 |
| 0175 | 5.2328 | 0.08092 | 1.0091 | 30.071 |
| 0177 | 7.4714 | 0.10289 | 1.0614 | 29.379 |
| 0179 | 4.2588 | 0.07967 | 0.9391 | 30.328 |

Phase RMS in luminance levels, measured in each fifth
of the 1,000 images sorted by original detail. Correlation
uses each centered phase map's projection onto the common
grid versus the image's detail.

| Source | Run | All | Smoothest | Q2 | Q3 | Q4 | Most detailed | Correlation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| h3 | Stock | 0.616 | 0.204 | 0.320 | 0.471 | 0.756 | 1.531 | 0.933 |
| flux | Stock | 0.189 | 0.089 | 0.126 | 0.159 | 0.218 | 0.418 | 0.908 |
| h3 | 0172 | 1.036 | 0.291 | 0.456 | 0.710 | 1.244 | 2.715 | 0.916 |
| flux | 0173 | 1.449 | 0.459 | 0.754 | 1.080 | 1.666 | 3.433 | 0.888 |
| h3 | 0174 | 1.085 | 0.253 | 0.454 | 0.738 | 1.312 | 2.837 | 0.929 |
| flux | 0175 | 1.546 | 0.491 | 0.831 | 1.190 | 1.803 | 3.569 | 0.884 |
| h3 | 0176 | 1.563 | 0.490 | 0.845 | 1.213 | 1.865 | 3.489 | 0.915 |
| flux | 0177 | 1.755 | 0.571 | 0.980 | 1.385 | 2.065 | 3.853 | 0.878 |
| h3 | 0178 | 1.066 | 0.251 | 0.446 | 0.724 | 1.300 | 2.812 | 0.931 |
| flux | 0179 | 1.619 | 0.484 | 0.855 | 1.239 | 1.894 | 3.739 | 0.875 |

### Same-card timing across all Low variants

Repeat five shuffled blocks per encoder on a single RTX 5090,
each block using six warmups and 31 timed decodes. Eager stock
and graph stock are separate rows. The other rows use the
fused BF16 Low graphs. The median and p95 pool 155 recordings.
The change in microseconds is the median of the paired block
changes relative to 0132 for H3 and 0137 for FLUX.2.
Faster counts the winning blocks.

| Source | Run | Median ms | p95 ms | Block min–max | Δ µs | Faster | Patch FID | Whole FID | dB | Phase RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H3 | stock | 46.6608 | 47.5601 | 46.4439–46.8756 | — | — | 2.4689 | 4.367 | 29.78 | 0.616 |
| H3 | graph | 45.7515 | 46.0558 | 45.5852–45.9740 | — | — | 2.4689 | 4.367 | 29.78 | — |
| H3 | 0178 | 0.2036 | 0.2140 | 0.2032–0.2046 | -72.45 | 5/5 | 5.7147 | 7.511 | 28.34 | 1.066 |
| H3 | 0176 | 0.2165 | 0.2288 | 0.2139–0.2242 | -61.77 | 5/5 | 7.2199 | 7.690 | 28.28 | 1.563 |
| H3 | 0174 | 0.2328 | 0.2416 | 0.2307–0.2365 | -45.02 | 5/5 | 5.1890 | 7.075 | 28.48 | 1.085 |
| H3 | 0134 | 0.2529 | 0.2687 | 0.2476–0.2631 | -25.26 | 5/5 | 5.4775 | 7.478 | 28.36 | 1.040 |
| H3 | 0138 | 0.2678 | 0.2822 | 0.2630–0.2743 | -12.62 | 5/5 | 5.7456 | 7.588 | 28.26 | 1.055 |
| H3 | 0172 | 0.2782 | 0.2938 | 0.2751–0.2843 | -0.61 | 3/5 | 4.9216 | 6.971 | 28.55 | 1.036 |
| H3 | 0132 | 0.2791 | 0.3013 | 0.2754–0.2884 | — | — | 5.0089 | 7.042 | 28.51 | 1.051 |
| H3 | 0136 | 0.2902 | 0.3245 | 0.2868–0.2966 | +11.30 | 1/5 | 4.8596 | 6.795 | 28.56 | 1.065 |
| H3 | 0130 | 0.3339 | 0.3488 | 0.3299–0.3367 | +54.67 | 0/5 | 4.6076 | 6.687 | 28.64 | 1.044 |
| FLUX.2 | stock | 175.0138 | 175.6631 | 174.5446–175.2669 | — | — | 0.7140 | 0.715 | 36.57 | 0.189 |
| FLUX.2 | graph | 172.8194 | 173.0649 | 172.3855–172.9778 | — | — | 0.7128 | 0.716 | 36.57 | — |
| FLUX.2 | 0177 | 0.1265 | 0.1435 | 0.1257–0.1278 | -64.95 | 5/5 | 7.4714 | 9.753 | 29.38 | 1.755 |
| FLUX.2 | 0175 | 0.1456 | 0.1612 | 0.1447–0.1481 | -46.31 | 5/5 | 5.2328 | 8.482 | 30.07 | 1.546 |
| FLUX.2 | 0179 | 0.1814 | 0.1980 | 0.1787–0.1874 | -8.95 | 5/5 | 4.2588 | 6.795 | 30.33 | 1.619 |
| FLUX.2 | 0135 | 0.1881 | 0.2080 | 0.1869–0.1919 | -3.50 | 4/5 | 4.9957 | 7.148 | 29.82 | 1.955 |
| FLUX.2 | 0137 | 0.1916 | 0.2026 | 0.1902–0.1935 | — | — | 4.4097 | 7.909 | 30.36 | 1.483 |
| FLUX.2 | 0173 | 0.1929 | 0.2099 | 0.1897–0.1995 | +0.90 | 1/5 | 4.1590 | 7.521 | 30.45 | 1.449 |
| FLUX.2 | 0133 | 0.2154 | 0.2294 | 0.2138–0.2198 | +25.25 | 0/5 | 4.0494 | 5.876 | 30.15 | 1.979 |
| FLUX.2 | 0139 | 0.2246 | 0.2375 | 0.2232–0.2289 | +32.53 | 0/5 | 3.4721 | 6.305 | 30.62 | 1.517 |
| FLUX.2 | 0131 | 0.2718 | 0.2951 | 0.2697–0.2767 | +79.49 | 0/5 | 3.4108 | 4.886 | 30.45 | 1.980 |

The fastest eligible H3 graph is now 0172, at 0.2782 ms
and 4.9216 patch FID. On FLUX.2, 0179 beats 0137 on all five
timing blocks while offering better patch and whole FID.
Compared to the continued 0173 it wins on speed and whole
FID while losing on phase bias, LPIPS and patch FID.
It scores 4.2588 in 0.1814 ms.

Keep those alternatives. H3 0174 and FLUX.2 0175 both win
all five blocks against the earlier wider parents, at
0.2328 and 0.1456 ms. They miss the quality target on the
short schedule. Try them with the photo-heavy distribution
and a longer decay. H3 0178 is even faster but would need
a reduction of over 12% to qualify.

## Round 16i · Preserve detail without a repeated pattern in Low

All eight GPU smoke tests passed. Hold architecture, initialization,
seed 76601, five-source multiscale data, phase period, LR
0.00016, 384 warmup updates and training time
(12 minutes) fixed for each encoder. Use the
same terms as 0172/73, including feature shifts, DINOv2 moments
and the token critic. Each source uses 256² base crops in groups
of 16. Keep the native means and the full-frame descriptor.

| Run | Source | Initial | Reduction | Phase weight | Effective RGB coefficient |
|---|---|---:|---|---:|---:|
| 0180 | h3 | 0132 | batch | 1 | 0.25 |
| 0181 | flux | 0137 | batch | 1 | 0.25 |
| 0182 | h3 | 0132 | batch | 4 | 1 |
| 0183 | flux | 0137 | batch | 4 | 1 |
| 0184 | h3 | 0132 | image | 1 | 0.25 |
| 0185 | flux | 0137 | image | 1 | 0.25 |
| 0186 | h3 | 0132 | image | 4 | 1 |
| 0187 | flux | 0137 | image | 4 | 1 |

[Reduce phase bias](image_phase_v1.py) before feature shifts
either across a batch or independently for each frame. Compare
at both effective weights. The latter forces images with opposite
biases to contribute even if their average would cancel. Measure
patch FID, PSNR, per-quintile periodic errors and flat-region
energy after the same amount of training. Retain the timing and
quality targets for Low. Raw BF16 deterministic decoding of
Axis v1 1k at 1024². No HFF, seed 917.

### Convolution fusion on trained Low weights

Repeat the fastest initial layer replacements on actual tuned
weights. Use the same 37 training images per source, BF16,
direct with no HFF. Compare the complete graphs after input and
RGB fusion. The time reported is the median paired gain over
11 shuffled blocks of 31 synchronized single-image calls per
method on one RTX 5090. Each configuration gives spatial sites,
output channels, input channels, pipeline stages and warps.
Compare the two H3 residual branches or the FLUX.2 stem.
Measure errors on unclamped floating RGB in pixel levels.
Only the fastest replacement per model appears here.

| Run | Layer | Variants | Fastest replacement | Original µs | Gain µs | Faster blocks | RMS error | Max error |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 0132 | second | 4 | 128 × 64 × 32 × 3 × 4 | 282.31 | +2.59 | 6/11 | 0.03260 | 1.99 |
| 0137 | stem | 2 | 128 × 64 × 32 × 3 × 4 | 191.33 | +1.22 | 7/11 | 0.00000 | 0.00 |
| 0174 | second | 4 | 64 × 64 × 64 × 3 × 4 | 230.35 | +3.42 | 11/11 | 0.03291 | 1.49 |
| 0175 | stem | 2 | 128 × 64 × 32 × 3 × 4 | 146.57 | +2.13 | 10/11 | 0.00000 | 0.00 |
| 0176 | second | 4 | 128 × 64 × 32 × 3 × 4 | 215.20 | +2.33 | 9/11 | 0.03331 | 1.99 |
| 0177 | stem | 2 | 64 × 64 × 32 × 3 × 4 | 128.83 | +4.89 | 11/11 | 0.00000 | 0.00 |
| 0178 | second | 2 | 128 × 64 × 32 × 3 × 4 | 214.67 | +3.89 | 6/11 | 0.00000 | 0.00 |
| 0179 | stem | 2 | 128 × 64 × 32 × 3 × 4 | 182.60 | +2.58 | 11/11 | 0.00000 | 0.00 |

The FLUX.2 stem is the only replacement that preserves all
output values across all four trained models in this test.
It saves 2.13 µs on 0175 and 2.58 µs on 0179. Both are under
1.5% and within the range of block medians in the dedicated
timing test. The H3 operation consistently saves 3.42 µs on
0174 but has a 1.49-level maximum error. No change to the
scored implementation. Keep the [prototype](../../scripts/analysis/ar12_taiga/feature_projection.py)
available for profiling on other GPUs.

### Round 16i results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0180](runs/run_0180.py) | h3 | 0132 | Low batch phase ×1 | 5.0436 | 7.047 | 28.54 | 0.51 | 0.731 | 0.688 | 12,736 |
| [0181](runs/run_0181.py) | flux | 0137 | Low batch phase ×1 | 4.3001 | 7.661 | 30.42 | 0.58 | 0.783 | 0.535 | 12,864 |
| [0182](runs/run_0182.py) | h3 | 0180 | Low batch phase ×4 | 5.1237 | 7.114 | 28.56 | 0.53 | 0.718 | 0.691 | 12,888 |
| [0183](runs/run_0183.py) | flux | 0181 | Low batch phase ×4 | 4.4277 | 7.716 | 30.48 | 0.60 | 0.764 | 0.541 | 13,104 |
| [0184](runs/run_0184.py) | h3 | 0180 | Low image phase ×1 | 5.0532 | 7.039 | 28.55 | 0.51 | 0.729 | 0.690 | 12,840 |
| [0185](runs/run_0185.py) | flux | 0181 | Low image phase ×1 | 4.2977 | 7.679 | 30.43 | 0.59 | 0.780 | 0.518 | 12,984 |
| [0186](runs/run_0186.py) | h3 | 0180 | Low image phase ×4 | 5.1880 | 7.125 | 28.57 | 0.51 | 0.717 | 0.717 | 12,768 |
| [0187](runs/run_0187.py) | flux | 0181 | Low image phase ×4 | 4.4327 | 7.723 | 30.50 | 0.64 | 0.763 | 0.542 | 12,784 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0180 | 0.604 | 0.823 | 1.042 | 4.4 | 16.09 | 84,103 | 10 | 1.175 |
| 0181 | 1.061 | 0.838 | 1.109 | 4.4 | 16.25 | 84,902 | 10 | 0.623 |
| 0182 | 0.207 | 0.813 | 1.045 | 4.4 | 16.29 | 85,045 | 10 | 1.175 |
| 0183 | 0.573 | 0.831 | 1.110 | 4.4 | 16.56 | 86,560 | 10 | 0.623 |
| 0184 | 0.660 | 0.828 | 1.043 | 4.4 | 16.22 | 84,794 | 10 | 1.175 |
| 0185 | 1.066 | 0.835 | 1.105 | 4.4 | 16.40 | 85,692 | 10 | 0.623 |
| 0186 | 0.195 | 0.822 | 1.041 | 4.4 | 16.13 | 84,297 | 10 | 1.175 |
| 0187 | 0.648 | 0.841 | 1.106 | 4.4 | 16.15 | 84,428 | 10 | 0.623 |


### Optimized replays · 16i

Raw BF16 on Axis v1 1k at 1024². All eight are deterministic Low models. No HFF, seed 917.
Median synchronized time in milliseconds on RTX 5090. FIDₚ denotes
patch FID. Include input copy, sampling where used and output clone.

| Run | Eager FIDₚ | Eager ms | Control | Control ms | Optimized FIDₚ | Δ FIDₚ | PSNR | ms | Pool MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0180 | 5.0436 | 0.688 | eager | 0.688 | 5.0438 | +0.0002 | 28.54 | 0.305 | 44 |
| 0181 | 4.3001 | 0.535 | eager | 0.535 | 4.3000 | -0.0001 | 30.42 | 0.228 | 44 |
| 0182 | 5.1237 | 0.691 | eager | 0.691 | 5.1237 | -0.0000 | 28.56 | 0.306 | 44 |
| 0183 | 4.4277 | 0.541 | eager | 0.541 | 4.4280 | +0.0003 | 30.48 | 0.230 | 44 |
| 0184 | 5.0532 | 0.690 | eager | 0.690 | 5.0534 | +0.0002 | 28.55 | 0.307 | 44 |
| 0185 | 4.2977 | 0.518 | eager | 0.518 | 4.2981 | +0.0004 | 30.43 | 0.228 | 44 |
| 0186 | 5.1880 | 0.717 | eager | 0.717 | 5.1881 | +0.0000 | 28.57 | 0.311 | 44 |
| 0187 | 4.4327 | 0.542 | eager | 0.542 | 4.4333 | +0.0006 | 30.50 | 0.230 | 44 |

Full-set diagnostics using the same definitions as Round 10.
Bias, phase RMS and flat-region high-pass RMS in byte levels.

| Run | Patch FID | Whole FID | PSNR | Gradient | Bias | Phase | Flat RMS | 16 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0180 | 5.0438 | 7.049 | 28.542 | 0.731 | 0.510 | 1.0727 | 0.727 | 1.003 | 0.994 |
| 0181 | 4.3000 | 7.663 | 30.425 | 0.783 | 0.585 | 1.4773 | 0.743 | 1.089 | 1.081 |
| 0182 | 5.1237 | 7.115 | 28.555 | 0.718 | 0.528 | 0.2607 | 0.724 | 1.023 | 1.013 |
| 0183 | 4.4280 | 7.716 | 30.479 | 0.764 | 0.596 | 0.6201 | 0.737 | 1.090 | 1.082 |
| 0184 | 5.0534 | 7.040 | 28.548 | 0.729 | 0.514 | 1.1450 | 0.730 | 1.003 | 0.995 |
| 0185 | 4.2981 | 7.680 | 30.434 | 0.780 | 0.590 | 1.4906 | 0.739 | 1.089 | 1.080 |
| 0186 | 5.1881 | 7.126 | 28.573 | 0.717 | 0.511 | 0.3675 | 0.727 | 1.019 | 1.010 |
| 0187 | 4.4333 | 7.724 | 30.497 | 0.763 | 0.638 | 0.7277 | 0.747 | 1.091 | 1.083 |

Paired estimates for the optimized replays, with all patches of
each image kept together. The SE covers variation across images
at fixed weights and validation seed.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0180 | 0182 | +0.0799 | 0.0178 | +0.014 | 0.001 | 60.7% |
| 0180 | 0184 | +0.0096 | 0.0068 | +0.006 | 0.001 | 69.9% |
| 0182 | 0186 | +0.0644 | 0.0094 | +0.017 | 0.001 | 85.9% |
| 0184 | 0186 | +0.1347 | 0.0203 | +0.025 | 0.001 | 76.8% |
| 0180 | 0186 | +0.1443 | 0.0210 | +0.031 | 0.001 | 81.2% |
| h3_stock | 0180 | +2.5749 | 0.1391 | -1.243 | 0.034 | 10.2% |
| h3_stock | 0182 | +2.6548 | 0.1436 | -1.229 | 0.034 | 10.9% |
| h3_stock | 0184 | +2.5845 | 0.1402 | -1.237 | 0.034 | 10.2% |
| h3_stock | 0186 | +2.7192 | 0.1470 | -1.212 | 0.034 | 11.3% |
| 0132 | 0180 | +0.0348 | 0.0269 | +0.035 | 0.001 | 88.6% |
| 0132 | 0182 | +0.1147 | 0.0283 | +0.049 | 0.002 | 90.6% |
| 0132 | 0184 | +0.0444 | 0.0257 | +0.041 | 0.001 | 90.9% |
| 0132 | 0186 | +0.1791 | 0.0306 | +0.066 | 0.002 | 94.6% |
| 0181 | 0183 | +0.1281 | 0.0163 | +0.055 | 0.003 | 75.3% |
| 0181 | 0185 | -0.0019 | 0.0063 | +0.009 | 0.001 | 67.3% |
| 0183 | 0187 | +0.0052 | 0.0069 | +0.018 | 0.002 | 73.2% |
| 0185 | 0187 | +0.1352 | 0.0172 | +0.063 | 0.003 | 74.6% |
| 0181 | 0187 | +0.1333 | 0.0165 | +0.072 | 0.003 | 79.2% |
| flux_stock | 0181 | +3.5859 | 0.1144 | -6.141 | 0.062 | 0.0% |
| flux_stock | 0183 | +3.7140 | 0.1174 | -6.086 | 0.063 | 0.0% |
| flux_stock | 0185 | +3.5840 | 0.1156 | -6.132 | 0.062 | 0.0% |
| flux_stock | 0187 | +3.7192 | 0.1177 | -6.069 | 0.063 | 0.0% |
| 0137 | 0181 | -0.1098 | 0.0129 | +0.070 | 0.003 | 88.2% |
| 0137 | 0183 | +0.0183 | 0.0210 | +0.124 | 0.003 | 93.8% |
| 0137 | 0185 | -0.1117 | 0.0135 | +0.079 | 0.003 | 89.8% |
| 0137 | 0187 | +0.0235 | 0.0210 | +0.142 | 0.003 | 94.9% |

### Phase loss by weight and reduction

Pool the effect over the two settings of the other factor.
The final row measures whether changing the weight matters
more with a per-image reduction. Keep each image's patches
together in estimating variation. Use the 1,000-image
metrics for decisions. The smaller visual checks above
include only 12 images.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4× phase weight in Low | +0.1073 ± 0.0182 | +0.1316 ± 0.0161 | +2.12 ± 0.35 | +3.06 ± 0.37 | +0.92 ± 0.51 | +0.019 ± 0.001 | +0.059 ± 0.003 |
| Per-image phase in Low | +0.0370 ± 0.0059 | +0.0017 ± 0.0045 | +0.72 ± 0.11 | +0.04 ± 0.10 | -0.68 ± 0.15 | +0.012 ± 0.001 | +0.013 ± 0.001 |
| Weight × per-image phase | +0.0548 ± 0.0114 | +0.0071 ± 0.0096 | +1.06 ± 0.22 | +0.16 ± 0.22 | -0.89 ± 0.32 | +0.011 ± 0.001 | +0.009 ± 0.002 |

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0180 | 12.7 | 5.0438 | 7.0494 | 28.542 | 0.09563 | 0.8564 | 1.073 | 0.3045 |
| h3 | 0182 | 12.9 | 5.1237 | 7.1147 | 28.555 | 0.09605 | 0.8706 | 0.261 | 0.3058 |
| h3 | 0184 | 12.8 | 5.0534 | 7.0397 | 28.548 | 0.09569 | 0.8638 | 1.145 | 0.3075 |
| h3 | 0186 | 12.8 | 5.1881 | 7.1259 | 28.573 | 0.09575 | 0.8665 | 0.367 | 0.3110 |
| h3 | 0132 | 31.8 | 5.0090 | 7.0420 | 28.506 | 0.09612 | 0.8641 | 1.051 | 0.3051 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0181 | 12.9 | 4.3000 | 7.6629 | 30.425 | 0.06962 | 0.9811 | 1.477 | 0.2279 |
| flux | 0183 | 13.1 | 4.4280 | 7.7164 | 30.479 | 0.06688 | 0.9821 | 0.620 | 0.2302 |
| flux | 0185 | 13.0 | 4.2981 | 7.6804 | 30.434 | 0.06960 | 0.9754 | 1.491 | 0.2275 |
| flux | 0187 | 12.8 | 4.4333 | 7.7243 | 30.497 | 0.06658 | 0.9851 | 0.728 | 0.2296 |
| flux | 0137 | 32.4 | 4.4098 | 7.9085 | 30.355 | 0.07127 | 0.9878 | 1.483 | 0.2261 |

### Coherent grid bias by image detail

Measure the RMS across positions of the average luminance
error map after removing each image's mean. First column
uses the entire set. The other five use equal groups of
200 images ordered by the original image's gradient magnitude.
Last column correlates the per-image projection on the mean
grid with detail.

| Source | Run | All | Smoothest | Q2 | Q3 | Q4 | Most detailed | Correlation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| h3 | Stock | 0.616 | 0.204 | 0.320 | 0.471 | 0.756 | 1.531 | 0.933 |
| flux | Stock | 0.189 | 0.089 | 0.126 | 0.159 | 0.218 | 0.418 | 0.908 |
| h3 | 0180 | 1.073 | 0.299 | 0.461 | 0.723 | 1.290 | 2.850 | 0.916 |
| flux | 0181 | 1.477 | 0.467 | 0.767 | 1.097 | 1.699 | 3.506 | 0.889 |
| h3 | 0182 | 0.261 | 0.207 | 0.158 | 0.171 | 0.382 | 0.787 | 0.525 |
| flux | 0183 | 0.620 | 0.286 | 0.388 | 0.479 | 0.723 | 1.435 | 0.694 |
| h3 | 0184 | 1.145 | 0.309 | 0.505 | 0.788 | 1.368 | 2.950 | 0.919 |
| flux | 0185 | 1.491 | 0.462 | 0.770 | 1.105 | 1.713 | 3.538 | 0.890 |
| h3 | 0186 | 0.367 | 0.189 | 0.192 | 0.272 | 0.486 | 0.870 | 0.591 |
| flux | 0187 | 0.728 | 0.320 | 0.459 | 0.579 | 0.832 | 1.563 | 0.673 |

Going from phase weight 1 to 4 with the standard batch
reduction reduces the grid amplitude by 76% on H3 and
58% on FLUX.2. It gains PSNR but loses patch FID. The
per-image reduction leaves more coherent grid error in
all four cases, and costs extra patch FID on H3 at weight
4. LPIPS below is in thousandths. Smooth and textured refer
to the extreme fifths of the images.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0180 | 0182 | +0.41 ± 0.08 | 28.4% | +0.0142 ± 0.0009 | 29.0% | +0.47 | -0.18 |
| 0180 | 0184 | +0.06 ± 0.02 | 42.9% | +0.0074 ± 0.0007 | 34.3% | +0.01 | +0.13 |
| 0182 | 0186 | -0.29 ± 0.03 | 67.7% | -0.0042 ± 0.0010 | 55.4% | -0.08 | -0.84 |
| 0184 | 0186 | +0.06 ± 0.09 | 37.1% | +0.0027 ± 0.0009 | 45.9% | +0.38 | -1.16 |
| 0180 | 0186 | +0.12 ± 0.09 | 36.1% | +0.0101 ± 0.0009 | 34.6% | +0.38 | -1.02 |
| 0181 | 0183 | -2.74 ± 0.16 | 74.1% | +0.0010 ± 0.0013 | 49.1% | +0.00 | -8.29 |
| 0181 | 0185 | -0.02 ± 0.02 | 49.9% | -0.0057 ± 0.0011 | 55.8% | -0.08 | -0.16 |
| 0183 | 0187 | -0.29 ± 0.02 | 66.0% | +0.0030 ± 0.0012 | 44.2% | -0.06 | -0.85 |
| 0185 | 0187 | -3.01 ± 0.17 | 78.2% | +0.0097 ± 0.0013 | 40.0% | +0.02 | -8.99 |
| 0181 | 0187 | -3.04 ± 0.17 | 78.3% | +0.0040 ± 0.0010 | 44.1% | -0.06 | -9.15 |

The heavier batch weight helps LPIPS on 74.1% of FLUX.2
images, with a reduction of 0.00829 on the most detailed
fifth. On H3 it helps on 28.4%. Retain the batch reduction
and try weight 2 for the narrower Low trials. This is an
interpolation. Neither this coefficient nor the narrower
models were part of this factorial comparison.

## Round 17 · Long mixed-source continuations

The full set of preflights passed. Train from a frozen native
mean and update the selected decoder. No HFF. Draw the full
conditioning frame from the five sources in Round 8 and
supervise a local region. Every training draw is excluded from
Axis v1 1k and the reserved 4KLSDB evaluation. The primary
benchmark is the same 1,000 Axis images at 1024² with the final
raw BF16 weights and seed 917.

| Run | Source | Effort | Parent | Sampler | Minutes | LR | Warmup | Crop | Batch | Mpx cap |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 0188 | h3 | high | 0106 model | 2 calls, shift 0.66667, correction 0.77, noise 1 | 175 | 2.5e-06 | 384 | 256 | 4 | 0.262 |
| 0189 | flux | high | 0115 model | 3 calls, shift 0.83333, correction 0.55, noise 1 | 175 | 2e-06 | 384 | 256 | 3 | 0.197 |
| 0190 | h3 | medium | 0112 model | 2 calls, shift 0.66667, correction 0.77, noise 1 | 175 | 3e-06 | 384 | 256 | 4 | 0.262 |
| 0191 | flux | medium | 0105 model | 3 calls, shift 0.83333, correction 0.55, noise 1 | 175 | 2.5e-06 | 384 | 256 | 4 | 0.262 |
| 0192 | h3 | low | 0174 model | direct | 175 | 7e-05 | 384 | 256 | 16 | 1.049 |
| 0193 | flux | low | 0175 model | direct | 175 | 7e-05 | 384 | 256 | 16 | 1.049 |
| 0194 | h3 | medium | 0160 model | one-call, noise 1 | 60 | 4e-06 | 384 | 256 | 8 | 0.524 |
| 0195 | flux | medium | 0161 model | one-call, noise 1 | 60 | 4e-06 | 384 | 256 | 8 | 0.524 |

The listed batch and crop apply to the square base photos.
Use the same VGG weight 0.25, Gram coefficient 0.6, VGG
adversarial weight 0.01 and a
16-pixel feature jitter range. The token ratio multiplies the
adversarial weight. G is the number of calls through which
the RGB gradient reaches the predictor. Moments gives the DINOv2 generator weight. Decay is the DINOv2
moment retention. Support is the extra crop margin per side. Phase lists the coefficient and whether the error is averaged within each image or across a batch.
Use fresh optimizer state and a new critic at each start,
with the generator ramp beginning at minute three and ending
at minute nine. LR decays from halfway through the clock to
1% of the peak. Save simultaneous raw and EMA weights.

| Run | Label | Seed | G | Support | Moments | Token ratio | Decay | Group | Phase | Snapshot min |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0188 | High · two calls | 30109 | 1 | 0 | 0.2 | 0.35 | 0.97 | 64 | 0 | 60 |
| 0189 | High · 502M · 64 px border | 30109 | 1 | 64 | 0.2 | 0.35 | 0.97 | 64 | 0 | 60 |
| 0190 | Medium · two-call WiT | 30109 | 1 | 0 | 0.2 | 0.35 | 0.97 | 64 | 0.5 batch | 60 |
| 0191 | Medium · 103M · three calls | 30109 | 1 | 64 | 0.2 | 0.35 | 0.97 | 64 | 0 | 60 |
| 0192 | Low · 64-channel branches · 32 before 4× | 30109 | – | 0 | 0.2 | 0.35 | 0.97 | 128 | 2 batch | 60 |
| 0193 | Low · no residual blocks · 32 before 4× | 30109 | – | 0 | 0.2 | 0.35 | 0.97 | 128 | 2 batch | 60 |
| 0194 | Medium · one-call WiT | 30109 | – | 0 | 0.2 | 0.35 | 0.97 | 128 | 1 batch | 30 |
| 0195 | Medium · one-call WiT | 30109 | – | 0 | 0.2 | 0.35 | 0.97 | 128 | 1 batch | 30 |

The training mixture below gives target probabilities per update.

| Run | Photos | 4KLSDB | ReLAION | Danbooru | Prism |
|---|---:|---:|---:|---:|---:|
| 0188 | 74.0% | 4.8% | 12.0% | 6.4% | 2.8% |
| 0189 | 35.0% | 12.0% | 30.0% | 16.0% | 7.0% |
| 0190 | 74.0% | 4.8% | 12.0% | 6.4% | 2.8% |
| 0191 | 35.0% | 12.0% | 30.0% | 16.0% | 7.0% |
| 0192 | 74.0% | 4.8% | 12.0% | 6.4% | 2.8% |
| 0193 | 74.0% | 4.8% | 12.0% | 6.4% | 2.8% |
| 0194 | 74.0% | 4.8% | 12.0% | 6.4% | 2.8% |
| 0195 | 74.0% | 4.8% | 12.0% | 6.4% | 2.8% |

## Round 17b · Reuse a trained decoder without Ay targets

Both preflights passed. The two runs follow 0194/95 in their GPU
slots while the other six jobs in Round 17 continue. The RGB
comparison uses the same mixed-scale sampler
as 0100/01 with the two-layer decoder transfer described
[above](#using-a-trained-decoder-as-the-donor). Fit only on
screened training pairs. 0196 takes the packaged BF16 0079
from FLUX.2 to H3. 0197 transfers 0078 in the other direction.
Preserve the donor's RGB layers as the starting point. The
earlier route used a base translator, paired native and Ay
means, then an hour of velocity training before tuning RGB.

| Run | Source | Donor | Reference | Minutes | LR | Warmup | Seed |
|---|---|---|---|---:|---:|---:|---:|
| 0196 | h3 | 0079 | 0100 | 60 | 6e-06 | 256 | 18617 |
| 0197 | flux | 0078 | 0101 | 60 | 6e-06 | 256 | 18617 |

Run four velocity calls at unit noise, shift 1.25 and correction
0.55. Backpropagate through the final call, the context encoder
and the RGB readout. Freeze the calibrated baseline projection.
Use the VGG critics and DINOv2 moments from 0056/57, without the
extra token critic. No HFF. Compare using the same raw BF16 and
optimized replays on all 1,000 Axis v1 1k images at 1024².
Include AR12 donor cost in cumulative training time. Report
adaptation time separately.

## Round 17c · Transfer a trained Low preview

The two additional GPU preflights passed. Queue 0198/99
in the same slots after 0196/97. Check whether the
[analytic preview fit](#transfer-a-low-decoder-using-paired-native-means)
and just 30 minutes of mixed-resolution RGB tuning give
a usable improvement over the stock and tiny previews.
Use the same losses, sampler, crop shapes, seed 36551 and
30-minute LR schedule as 0130/31. Peak LR 1.6e−4, warmup
384 updates for H3 and 256 for FLUX.2, base crops 256², batch 16. Pixel and phase weights 1,
VGG 0.25 and Gram 0.6, DINOv2 moments 0.2, VGG and token
critics 0.01 and 0.0035. Train the entire decoder.

| Run | Destination | Donor | Input size | Reference |
|---|---|---|---|---|
| 0198 | H3 | FLUX.2 0065 | 5×5 | 0130, same architecture |
| 0199 | FLUX.2 | H3 0094 | 3×3 | 0131, different 8× head |

Both transferred decoders have a stride-four hidden layer
with 64 channels and a 4× RGB head. 0199 preserves the
architecture of 0065. 0131 uses one 8× RGB projection,
so its comparison includes the effect of the head as well
as the choice of initial weights. Count RGB training time
separately from the donor. Both are direct, no HFF. Use
the full Axis v1 1k at 1024². Report raw and accelerated
BF16 with packed context and direct projection to RGB.

The status writer initially assumed a shared 384-update
warmup for the Low pair. Both preflights had passed. Confirmed
that 0131 and 0199 specify 256, fixed the status check and
launched the full round as `round17main` at 08:00 UTC. No
run or optimizer settings changed. The new viewer panel reads
the committed training snapshots and separates them from
completed Axis evaluations.

### Visual check on model samples

The owner requested a visual check of performance on the outputs
of a generator, including FLUX.2 Klein. This is a separate test
from reconstruction. The source of a text-to-image sample
provides no target RGB. Stock is a reference for inspection.
Keep these generated images out of all calibration and training.

Use the four-step FLUX.2 Klein 4B and the six-step MiniMax-H3-Image.
Preserve the last normalized codes before the native decode.
Use a fixed prompt and seed list, with a mix of square frames,
rectangles and larger cases. Inspect matching crops of faces,
text, fine lines, reflections, shadows and smooth gradients. Use
the mean of a fresh native encoding of the stock result as a
control, keeping noise fixed within each generated/control pair.
This is motivated in part by the
[earlier study of H3 glitches](../../reports/h3_translator/resolution_glitches.md).

### Four-call input calibration on a new encoder

Use the same local regressions as 0196 and 0197, before their
RGB stages. Four calls, shift 1.25, correction 0.55, unit noise,
HFF off. CPU FP32 after importing BF16 packages, donor 0079 for
H3 and 0078 for FLUX.2. Keep the same 512 training pairs for
fitting. In this comparison all 3×3 kernels, the spatial
conditioner and RGB weights are frozen. Render the center
512² at native scale with the full 1024² conditioning
frame and score the inner 384². Color bias is in byte levels,
uncertainty is one paired image standard error. The additional
spatial terms use the same weights as in the fixed-time study
and the last two donor controls use the other encoder at
inference as well.

Spatially weighted alternatives to local regression on 64
training rows, seed 2917.

| Additional terms | H3 dB | H3 bias | H3 Δ dB | H3 wins | FLUX.2 dB | FLUX.2 bias | FLUX.2 Δ dB | FLUX.2 wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 21.153 | 12.397 | — | — | 21.104 | 9.604 | — | — |
| Frame ×4 | 21.595 | 9.832 | +0.443 ± 0.139 | 62.5% | 21.064 | 7.292 | -0.040 ± 0.161 | 42.2% |
| Frame ×16 | 21.574 | 8.880 | +0.422 ± 0.201 | 53.1% | 20.452 | 6.357 | -0.651 ± 0.231 | 32.8% |
| 64² ×4 | 21.210 | 12.196 | +0.058 ± 0.011 | 78.1% | 21.317 | 7.906 | +0.214 ± 0.099 | 48.4% |
| 64² ×16 | 21.270 | 12.015 | +0.117 ± 0.018 | 89.1% | 21.317 | 7.366 | +0.213 ± 0.134 | 45.3% |
| Both ×4 | 21.431 | 11.212 | +0.278 ± 0.056 | 70.3% | 21.282 | 7.195 | +0.178 ± 0.148 | 45.3% |

The frame-level penalty trades off PSNR against bias, particularly
on FLUX.2. Changing the coefficients as a function of the image
is more effective. Predict a bias or a gain and a bias using full
frame statistics. The gain can affect spatial detail independently
of a change in tone. The settings match the one-call study.

| Additional terms | H3 dB | H3 bias | H3 Δ dB | H3 wins | FLUX.2 dB | FLUX.2 bias | FLUX.2 Δ dB | FLUX.2 wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 21.153 | 12.397 | — | — | 21.104 | 9.604 | — | — |
| Means, bias | 23.027 | 6.725 | +1.874 ± 0.179 | 98.4% | 22.758 | 3.867 | +1.654 ± 0.209 | 84.4% |
| Moments, bias | 22.820 | 7.203 | +1.668 ± 0.152 | 96.9% | 22.765 | 3.981 | +1.662 ± 0.205 | 85.9% |
| Moments, gain + bias | 23.576 | 6.753 | +2.424 ± 0.164 | 100.0% | 23.243 | 3.637 | +2.140 ± 0.206 | 89.1% |
| Donor, bias | 23.276 | 5.628 | +2.123 ± 0.227 | 96.9% | 22.883 | 2.784 | +1.780 ± 0.237 | 87.5% |
| Donor, gain + bias | 24.422 | 4.575 | +3.269 ± 0.249 | 98.4% | 23.569 | 2.599 | +2.465 ± 0.259 | 89.1% |

Repeat the descriptor intervention on the further 37 screened
training rows with seed 2981.

| Additional terms | H3 dB | H3 bias | H3 Δ dB | H3 wins | FLUX.2 dB | FLUX.2 bias | FLUX.2 Δ dB | FLUX.2 wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 22.833 | 8.293 | — | — | 22.481 | 6.960 | — | — |
| Means, bias | 24.034 | 4.863 | +1.201 ± 0.121 | 97.3% | 23.490 | 2.861 | +1.009 ± 0.145 | 91.9% |
| Moments, bias | 23.996 | 4.944 | +1.163 ± 0.122 | 97.3% | 23.491 | 2.994 | +1.010 ± 0.140 | 91.9% |
| Moments, gain + bias | 25.017 | 4.301 | +2.184 ± 0.190 | 97.3% | 24.021 | 2.572 | +1.540 ± 0.164 | 97.3% |
| Donor, bias | 24.119 | 4.807 | +1.286 ± 0.152 | 94.6% | 23.563 | 2.419 | +1.082 ± 0.153 | 91.9% |
| Donor, gain + bias | 25.338 | 3.735 | +2.505 ± 0.248 | 100.0% | 24.135 | 2.398 | +1.655 ± 0.187 | 94.6% |

The affine predictor wins on 36 of these 37 frames in both
directions, as it did with the one-call decoder. This tests
initial predictions only. The schedule for 0196 and 0197
retains the original local fit without this correction.

### Transfer to other image sources and sizes

Compare the one-call Medium initializations for 0200/01 and
0202/03. Fit the linear correction on 512 square training
images. Apply it unchanged on the four other training sources
at four shapes. Draw 16 frames per combination, seed 11573.
Both encoders use the same 256 frames. The SHA-256 of the ordered
RGB targets matches. This check measures the initial decoder
before RGB tuning. These are training data diagnostics.

Use the 0129 donor for H3 and 0128 for FLUX.2, all shared
parameters identical within a pair, FP32 on CPU, null HFF
and a matched unit noise field. Render 512² in the middle
at native scale and score the inner 384² with full conditioning.
Report paired PSNR gains ± one standard error over images.
Each row gives a separate grouping of the same 256 frames.
Shapes are height × width.

| Training group | Images | H3 Δ dB | H3 wins | H3 color before → after | FLUX.2 Δ dB | FLUX.2 wins | FLUX.2 color before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4KLSDB | 64 | +1.398 ± 0.108 | 64 | 10.39 → 5.17 | +0.807 ± 0.141 | 52 | 7.95 → 2.64 |
| ReLAION | 64 | +1.662 ± 0.159 | 60 | 10.43 → 5.42 | +2.103 ± 0.253 | 58 | 13.75 → 4.03 |
| Danbooru | 64 | +2.132 ± 0.170 | 64 | 13.59 → 4.97 | +1.783 ± 0.153 | 62 | 15.92 → 5.25 |
| Prism | 64 | +2.239 ± 0.321 | 59 | 12.85 → 7.47 | +4.334 ± 0.326 | 63 | 19.03 → 6.22 |
| 512×512 | 64 | +2.112 ± 0.222 | 63 | 12.20 → 5.84 | +2.214 ± 0.301 | 59 | 13.46 → 4.03 |
| 512×768 | 64 | +1.661 ± 0.213 | 62 | 11.58 → 5.92 | +2.336 ± 0.298 | 59 | 14.24 → 4.33 |
| 768×512 | 64 | +1.888 ± 0.232 | 60 | 11.83 → 5.44 | +2.518 ± 0.287 | 61 | 16.06 → 5.40 |
| 768×768 | 64 | +1.769 ± 0.163 | 62 | 11.65 → 5.82 | +1.960 ± 0.235 | 56 | 12.89 → 4.38 |
| All | 256 | +1.858 ± 0.104 | 247 | 11.82 → 5.76 | +2.257 ± 0.140 | 235 | 14.16 → 4.54 |

The overall starting PSNR goes from 20.813 to 22.671 dB for H3
and 19.515 to 21.772 dB for FLUX.2. The correction helps on
average at every size and source. FLUX.2 has the largest spread
across sources, from 0.81 dB on 4KLSDB to 4.33 dB on Prism.
The color column is the mean of the absolute channel-mean shifts
in byte levels. Whether this improves the trained result requires
a timed comparison.

A comparison of the transferred weights caught three H3 projection
entries that differed by at most 1.9e−9 between six and eight
CPU threads during fitting. Recreated the initialization with
six threads throughout fitting. The check now requires bitwise
identity of every shared parameter and buffer. Only the per-frame
linear layer differs. Target hash
`a81d59fa6528894a92281d76916ec25486c35c048dfdad12634eefdd057aae29`.

### Pilot with the preceding H3 weights

H3 prompt `portrait`, generator seed 404, 1024². CPU BF16,
stock H3 with native 256-pixel tiling, no HFF. Both iterative
decoders use two calls, shift 2/3, correction 0.77, unit noise
at seed 917 and raw weights. Low is deterministic. The RMS
difference between the normalized generator output and its
clean re-encoding is 0.187. Use the same units and reference as
the Klein pilot. Edge ratios use horizontal first differences.

| Decoder | Bias vs stock | MAE vs stock | MAE vs stock on control | Peak smooth color | Edge RMS / stock | Same on control |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 0 | 0 | 0 | 0 | 1.000 | 1.000 |
| 0106 High | 0.328 | 5.666 | 4.472 | 5.82 | 1.230 | 1.002 |
| 0112 Medium | 0.439 | 5.786 | 4.566 | 5.93 | 1.243 | 1.013 |
| 0172 Low | 0.443 | 5.860 | 5.202 | 9.83 | 0.928 | 0.794 |

In the first portrait the face, jewelry, iris and shirt edges are
intact. There is visible extra high-frequency texture, including
a fine regular pattern in parts of the flat wall beside the
green shirt at (704, 880). It is less pronounced with the mean
control. The cloth near the lower edge gains a distinct woven
appearance. I saw no large localized color spot. Low softens
eyelashes and adds some speckle. The smooth-wall finding merits
a check on other subjects and a comparison across decoder seeds.

On the [Klein pilot](../../reports/vaes/taiga_generated.md#pilot-with-the-preceding-flux2-weights)
with 0115, 0105 and 0179, the corresponding gradient ratios
are 0.930, 0.906 and 0.876 on the generated latent and 0.927,
0.908 and 0.862 on the control. This check uses earlier packages
on CPU and is separate from all Axis scores.

### Matched seeds on model outputs

Use the fixed [crossed design](instruction.md#detail-measurements-and-the-crossed-seed-study)
with three prompts and three generator seeds at 1024² and
2048² on each family. The pilot showed a texture change on
the H3 portrait, which motivated this additional diagnostic.
The test separates shared high spatial frequencies in the
latent from local color changes and extra texture in RGB.
Check an aligned position on a different prompt, then use
the same prompt under a different generator seed. Use
independent decoder seeds. All 30 inputs per family are
strictly diagnostic, after selecting on Axis.

In the viewer Chromium sometimes sampled a canvas at
fractional display dimensions. Comparing all four panels
with the same PNG exposed a mean absolute shift as high
as 4.05 levels at a width of 320 CSS pixels. Rounded the
canvas size to integral CSS pixels and disabled resampling
of the final canvas at native zoom. Checked the center pixels
of all four panels at widths 320, 390, 1120, 1320, 1430 and
1470 with stock held. Each interior crop matched the PNG
exactly after accounting for the integer offset.

### First scores from 0194–0195

Both primary evaluations finished. Axis v1 1k at 1024², raw
BF16 before graph optimization, seed 917, unit noise, HFF
off. 0194 1.1575 at 34.49 ms · 0195 0.4606 at 36.19 ms. The two slots pass to 0196–0197. Keep the other six
long runs and their intermediate evaluations in the same order.

### When texture follows the latent

Use the first four scenes from each generator, in order,
seeds 404, 7583, 511 and 99281. Each has approximately one
megapixel. Use the same frozen native VAEs and High trial
weights as in the portrait pilots. CPU BF16, H3 0106 at
two calls with shift 2/3 and correction 0.77, Klein 0115 at
four calls with shift 1.25 and correction 0.55. Both use
unit noise unless specified and no HFF. High uses the same
draw as stock's mean control, starting at seed 917 plus
the scene index. The repeat uses seed 6129 plus the same
index.

Take the RGB of each view, rounded to bytes. Measure RMS
gradients pooled over both axes in exactly the same set
of 16 × 16 smooth cells on each frame. Require the two
stock images to have a per-cell pooled standard deviation
below six. The two stock columns use the original latent
and clean posterior mean respectively. Halfway means
an equal mixture of these normalized inputs. Only the
zero-noise column turns off decoder noise.

| Model | Scene | Stock | High | Repeat | Zero noise | Halfway | Mean | Stock mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| H3 | portrait | 3.84 | 6.93 | 6.95 | 6.91 | 5.38 | 4.22 | 3.00 |
| H3 | type | 1.03 | 1.19 | 1.18 | 1.17 | 1.08 | 1.01 | 1.02 |
| H3 | neon | 1.53 | 1.73 | 1.74 | 1.69 | 1.56 | 1.46 | 1.49 |
| H3 | fog | 1.01 | 1.17 | 1.17 | 1.14 | 1.05 | 0.99 | 0.99 |
| Klein | portrait | 4.26 | 3.61 | 3.62 | 3.56 | 3.70 | 3.94 | 4.54 |
| Klein | type | 0.98 | 0.97 | 0.97 | 0.96 | 0.90 | 0.88 | 0.95 |
| Klein | neon | 3.40 | 2.74 | 2.76 | 2.72 | 2.77 | 2.93 | 3.63 |
| Klein | fog | 1.41 | 1.24 | 1.24 | 1.24 | 1.09 | 1.05 | 1.48 |

On H3, turning noise off changes the portrait's gradient
amplitude by less than 0.04 levels. Re-encoding changes
it by 2.71 levels. The fine pattern by the shirt persists
across seeds and at zero noise. Halfway to the stock
re-encoding, it becomes less visible. This intervention
also changes what stock decodes. Some difference is
expected even in a well-behaved decoder. Klein High has
equal or weaker smooth-region gradients than stock on
all four direct samples. No corresponding strong
amplification appeared in these Klein pilots.

In a full-frame view, the tea label, overhead wires,
colored reflections and long fog gradient remain intact
on High and Medium. At 2×, Low loses tiny letters, some
pine needles and individual reflections. Its largest
smooth color shift in these four Klein frames, 16.32
levels, occurs next to the edge of a blue reflection
on wet ground. The output there looks softer. I found
no isolated patch of unrelated color on that crop.

These are the earlier weights. Keep normalized sample
inputs for deployment checks. The extra encoding pass,
partial projection and zero noise are diagnostic controls.

The [comparison](../../scripts/analysis/ar12_taiga/generated_response.py)
records all seven settings per frame, including half
noise on direct inputs and zero noise on clean means.
The [protocol](instruction.md#detail-measurements-and-the-crossed-seed-study)
describes the additional seed comparison.

### Sampling after longer training

Queue 21 additional inference comparisons on the final raw
weights of 0188–0191 and 0194–0195. Run after their training
jobs, overlapping with replays on the other cards. Use all
1,000 Axis v1 1k inputs at 1024² with seed 917 and no HFF.
Use optimized BF16 CUDA graphs. Keep the underlying trained
weights and per-image noise draws identical within a comparison.
The magnitude, shift and solver corrections can change. The
[exact commands](instruction.md#sampling-variants-on-the-long-runs)
are fixed before the 175-minute endpoints are available.

For three and four evaluations on H3 try preserving the last
prediction time of 0.4. For four and five evaluations on
FLUX.2 hold it at 5/17. Also test two calls using the earlier
0.4 and 0.77 settings, and check whether reducing the noise
improves fidelity on the FLUX.2 decoders. These compare
inference only. Keep Axis for choosing the deployment and
leave the independent 4KLSDB confirmation and generator
checks separate.

### Texture on the larger H3 pilot

Four additional H3 images cover 2.06–4.19 MP, same CPU
models as the portrait pilot, no HFF, decoder seeds
929–932. At 2048² the eyebrow, eyelashes, highlights
and iris are distinct on High and Medium. The extra texture
is visible on the gray wall and green shirt. Horizontal
gradients over the whole frame reach 1.321 and 1.341 times
stock. On the re-encoding they reach 1.109 and 1.127.
The large textile sample shows a different weave, with
more regular individual threads on High. Low loses more
of the pattern. No clear new patch of unrelated color was
visible on the inspected crops. Over these four scenes
the largest smooth color differences are 5.40, 5.64
and 8.44 levels for High, Medium and Low.

The original portrait pilots used 12 CPU threads, the other
CPU checks used ten. The repeated High decode at ten threads
had 0.227 MAE against the 12-thread H3 pilot and 0.096 for
Klein, with the same inputs, weights and seeds. The other
three shared scenes had identical High PNGs. Use only
within-experiment contrasts for small pixel differences.

### Suppressing extra grain

Three fixed diagnostic operations test what kind of
texture is present. All work on decoded RGB. They do
not change any model, native input or reported Axis score.

* **Fixed** subtracts a diagonal high-pass. Apply the
  three coefficients (−1, 2, −1)/4 on each axis. A strict
  alternating checker vanishes. Pure horizontal and vertical
  lines survive.
* **Adaptive** uses the same operation only for excess energy
  above a white noise reference. For white noise the ratio
  of diagonal energy to residual energy after a separable
  (1, 2, 1)/4 blur is 9/41. Use 7 × 7 local second moments.
  This has almost no effect on the H3 portrait. In a
  synthetic alternating pattern of zeros and ones, the
  response at interior pixels is a constant 0.5.
* **Limited** blends in at most half of the same blur in
  areas with more energy in the fine component than in
  the next coarser band. Compare the residual with the
  difference of the blurred image and its five-pixel box
  mean. Pool squared amplitudes on a 7 × 7 window across
  all channels. Use one squared byte level for stability.
  Both adaptive operations matched full rendering exactly
  in a CPU tile test with four and six pixels of context,
  respectively.

The table uses the saved 1024² pilot PNGs and the smooth
cells defined above. The last column is mean-subtracted
grayscale energy in the radial band [0.375, 0.5) cycles per
pixel. Use a separable 16 × 16 Hann window and normalize
by its squared energy. The component near two to three
pixels rises much more than a strict two-pixel checker.
See [measurement code](../../scripts/analysis/ar12_taiga/diagonal_energy.py).

| Portrait | Output | Original RMS | Adaptive | Fixed | Limited | Band energy before → limited |
|---|---|---:|---:|---:|---:|---:|
| H3 | Stock | 3.843 | 3.842 | 3.421 | 3.439 | 1.477 → 1.029 |
| H3 | 0106 | 6.936 | 6.934 | 5.588 | 4.849 | 10.061 → 4.376 |
| H3 | 0106 on mean | 4.221 | 4.221 | 3.774 | 3.723 | 2.362 → 1.610 |
| Klein | Stock | 4.261 | 4.177 | 3.103 | 3.186 | 2.740 → 1.382 |
| Klein | 0115 | 3.614 | 3.614 | 2.963 | 2.912 | 2.509 → 1.434 |
| Klein | 0115 on mean | 3.939 | 3.938 | 3.172 | 3.066 | 3.078 → 1.637 |

Check the cost on 37 screened 4KLSDB training crops with
known RGB targets. Use H3 0106 and FLUX.2 0115 as in the
pilots, BF16 raw weights and unit noise with seed 2981.
Both use High readouts, no HFF. H3 has two calls at shift
2/3 and correction 0.77. FLUX.2 uses four calls at shift
1.25 and correction 0.55. Keep full 1024² context, predict
the center 512² and score 384² after byte rounding.
Differences are relative to the original decoder on the
same draws. Uncertainty is one paired standard error.
[Training crop check](../../scripts/analysis/ar12_taiga/detail_validation.py).

| Run | RGB operation | PSNR | Δ dB | Edge ratio | LPIPS | Δ LPIPS | Higher LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|
| 0106 | Original | 31.667 | +0.000 ± 0.000 | 0.935 | 0.03724 | +0.00000 ± 0.00000 | 0/37 |
| 0106 | Adaptive | 31.668 | +0.000 ± 0.000 | 0.935 | 0.03724 | +0.00000 ± 0.00000 | 14/37 |
| 0106 | Fixed | 31.919 | +0.252 ± 0.014 | 0.879 | 0.03931 | +0.00206 ± 0.00047 | 37/37 |
| 0106 | Limited | 31.844 | +0.177 ± 0.026 | 0.906 | 0.04015 | +0.00291 ± 0.00054 | 36/37 |
| 0115 | Original | 37.026 | +0.000 ± 0.000 | 0.965 | 0.01079 | +0.00000 ± 0.00000 | 0/37 |
| 0115 | Adaptive | 37.027 | +0.000 ± 0.000 | 0.965 | 0.01079 | -0.00000 ± 0.00000 | 18/37 |
| 0115 | Fixed | 37.311 | +0.285 ± 0.017 | 0.903 | 0.01290 | +0.00211 ± 0.00037 | 37/37 |
| 0115 | Limited | 37.163 | +0.137 ± 0.022 | 0.930 | 0.01443 | +0.00364 ± 0.00069 | 37/37 |

The two operations that reduce extra grain on H3 also
remove detail on real images. The limited version worsens
AlexNet LPIPS on 73 of 74 image–decoder pairs despite
improving PSNR on the same number of pairs. The stricter
adaptive version leaves the visible grain in place.
Keep the unfiltered deployment. A generated-image user
may prefer less grain on a specific frame. These checks
do not establish that filtering generally improves quality.

### Seed dependence of the input

Test different prompts with matching generator seeds. Use the
same 3 × 3 design with portraits, lettering and fog on a lake
for each generator and size. All 36 input digests are distinct.
Use seeds 404, 7583 and 99281 with the four-step Klein 4B and
six-step H3 sampler in BF16 on CPU. No decoder is involved here.
Subtract a 3 × 3 local average of each normalized native latent
and center each channel across spatial positions. On FLUX.2,
pack each 2 × 2 region into 128 channels before centering.
Compare the resulting fields by cosine. The first column
averages the nine same-seed pairs of different prompts and
the next averages the 18 other different-prompt pairs.

| Generator | Size | Same seed | Other seeds | Difference | Rank |
|---|---:|---:|---:|---:|---:|
| MiniMax-H3-Image | 1024² | 0.6437 | 0.0050 | 0.6387 | 1/36 |
| MiniMax-H3-Image | 2048² | 0.7097 | 0.0022 | 0.7075 | 1/36 |
| FLUX.2 Klein 4B | 1024² | 0.5648 | 0.0014 | 0.5633 | 1/36 |
| FLUX.2 Klein 4B | 2048² | 0.7065 | 0.0022 | 0.7043 | 1/36 |

Both samplers leave substantial common spatial structure at a
given seed. On both sizes and generators, matching the actual
seeds maximizes the difference over 36 possible relative seed
permutations. These are descriptive ranks on three seeds. The
effect is larger at 2048² for these scenes. A decoder can
discard this structure, so this test alone says nothing about
visible errors. The next check compares local color and texture
against stock in matching smooth areas and uses an independent
Taiga noise draw on each image. Inspect the strongest shared
changes, including a second decoder seed and the native mean
control, at the same coordinates.

[Matched design](../../scripts/analysis/ar12_taiga/generated_cross.py) ·
[Spatial measures](../../scripts/analysis/ar12_taiga/seed_imprint.py)

### Larger Klein pilot

Use the same sampler and interim weights as in the first
Klein check, on the four larger canvases. Use no HFF and
decoder seeds 929–932 for High and Medium. Low is direct.
The generator calls are portrait_large (2048 × 2048, seed 404), fog_large (2048 × 1536, seed 99281), textile_large (1152 × 1792, seed 6119), neon_large (1792 × 1152, seed 511).

| Effort | MAE vs stock | MAE on control | Bias | Horizontal edge ratio | Smooth edges | Smooth on control | Peak smooth color |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | 0 | 0 | 0 | 1 | 2.73 | 3.08 | 0 |
| 0115 High | 2.59 | 2.59 | 0.90 | 0.917 | 2.26 | 2.37 | 6.26 |
| 0105 Medium | 2.58 | 2.60 | 0.97 | 0.907 | 2.25 | 2.38 | 5.47 |
| 0179 Low | 4.80 | 4.87 | 1.48 | 0.816 | 2.43 | 2.50 | 14.16 |

At 1×, the catchlight, individual lashes, freckles and eyebrow
hairs stay visible on both iterative efforts. Grain is slightly
lower. Their highest smooth-region color deviations in the night
scene are at the roof and small illuminated sign. The fog image
triggers at the sun. Neither location looks like an isolated
new color spot. Low blurs the letters and wet pavement, adds
a rim to the sun and mottles the plain blue wall behind the
man in the check jacket. Part of the cloth pattern is lost.
The second boat on the lake is already in stock.

### Two original photographs from the earlier H3 study

Use the named high-resolution Axis originals for evaluation
only. These aspect-preserving images differ from the 1024²
centered benchmark. Resize to the nearest multiple of 16
per axis with Pillow Lanczos. Use the released tiled H3
posterior mean. Compare the original RGB to the clipped
floating reconstruction without rounding. The earlier
Steppe one-step H3-to-FLUX.2 translator uses HFF 0.9, guidance
1, seed 4 and the Small decoder. The H3 Taiga trials use the
portrait pilot weights and sampler settings with seed 917 and
no HFF. This CPU BF16 check uses the STDev implementations.
It does not reproduce the original ComfyUI environment.
Report PSNR in dB.

| Photo | Width × height | Stock | Steppe | 0106 High | 0112 Medium | 0172 Low |
|---|---|---:|---:|---:|---:|---:|
| human_014 | 816 × 1232 | 37.520 | 34.726 | 38.507 | 38.025 | 36.417 |
| human_014 | 1632 × 2448 | 38.671 | 35.701 | 39.709 | 39.303 | 38.162 |
| human_073 | 896 × 1120 | 27.936 | 28.198 | 28.761 | 28.663 | 27.687 |
| human_073 | 1792 × 2240 | 27.359 | 27.743 | 28.296 | 28.112 | 26.193 |

At the inspected forehead, cheek and buckle I did not see a
large new colored patch on High or Medium. At the smaller
scale, both slightly alter the color and shape of the eye
reflection on human_073. Low introduces conspicuous yellow
edges inside the eye and more distortion of the buckle.
The historic spots are less conspicuous on this rerun of
the original translator. The check covers sensitive subjects
and does not establish a specific bug fix.
The largest smooth color deviation for these High views was
6.53 RGB levels. The corresponding maximum for stock was
5.00. These whole-image peaks include borders and natural
boundaries. Check the original photos directly.

[Photo check](../../scripts/analysis/ar12_taiga/photo_spots.py) ·
[Gallery builder](../../scripts/analysis/ar12_taiga/photo_view.py)

### First scores from 0196–0197

Both primary evaluations finished. Axis v1 1k at 1024², raw
BF16 before graph optimization, seed 917, unit noise, HFF
off. 0196 3.5074 at 198.56 ms · 0197 2.3259 at 211.39 ms. The two slots pass to 0198–0199. Keep the other six
long runs and their intermediate evaluations in the same order.

### Swapping the intermediate code and the RGB decoder

The two routes learn different intermediate representations.
Even a decoder that works better as a whole can reduce quality
when used to render another model's predictions.

Use 37 screened 4KLSDB **training** images, rows 576–612 on
shard 0. None were in the 512 fitting pairs or 64 calibration
examples. These are diagnostic crops from the training pool.
All predictors use the full 1024² frame as context, a centered
384² window of the 32-channel state, four calls, shift 1.25,
correction 0.55 and no HFF. Use the same FP32 unit noise on
each image across models, seed 2981, BF16 weights on CPU.
Score the inner 256² of byte-rounded RGB against the original.

* **Ay** is the clean intermediate target from the frozen Ay
  encoder, or its original High RGB decoder.
* **Staged** starts with the opposite encoder's base translator
  and a fit against clean Ay means. Train velocity for an hour
  in 0098/99 and then train on RGB for an hour in 0100/01.
* **Direct** uses the opposite encoder's RGB-tuned Taiga donor
  (0079 for H3 and 0078 for FLUX.2). Match its native inputs
  without Ay targets and train on RGB for an hour in 0196/97.
  Both routes use the raw weights, peak 6e−6 in the RGB stage
  and a frozen 3×3 projection. They differ in donor, calibration,
  supervision and total training time.

The error table uses the actual Ay coordinate system before
the RGB decoder. Average the RMS per crop. The first estimate
extrapolates the initial predicted velocity to zero noise.
The first and fourth predictions need not have the same
expected error as a conditional mean.

| Encoder | Predictor | Fitted base | First estimate | Four calls |
|---|---|---:|---:|---:|
| H3 | Velocity alone | 0.6540 | 0.4095 | 0.5456 |
| H3 | Staged | 0.6540 | 0.5028 | 0.5473 |
| H3 | Direct before training | 0.6746 | 0.6816 | 0.6914 |
| H3 | Direct after training | 0.6746 | 0.6614 | 0.6882 |
| FLUX.2 | Velocity alone | 0.4035 | 0.1947 | 0.2529 |
| FLUX.2 | Staged | 0.4035 | 0.2547 | 0.2450 |
| FLUX.2 | Direct before training | 0.6648 | 0.7018 | 0.8012 |
| FLUX.2 | Direct after training | 0.6648 | 0.5875 | 0.5636 |

The next table holds the four-call output fixed while swapping
the RGB decoder. The Ay reference renders the actual target.
Report mean per-image PSNR, AlexNet LPIPS and CIEDE2000 on
32-pixel block means. Lower is better on the latter two.

| Encoder | Code | RGB decoder | PSNR dB | LPIPS | Color |
|---|---|---|---:|---:|---:|
| H3 | Ay | Ay | 38.164 | 0.00723 | 0.124 |
| H3 | Ay | Staged | 34.698 | 0.04013 | 0.578 |
| H3 | Ay | Direct | 28.913 | 0.08190 | 1.950 |
| H3 | Staged | Ay | 29.964 | 0.06519 | 0.935 |
| H3 | Staged | Staged | 30.648 | 0.04344 | 0.675 |
| H3 | Staged | Direct | 27.639 | 0.09010 | 1.586 |
| H3 | Direct | Ay | 25.773 | 0.15657 | 2.497 |
| H3 | Direct | Staged | 26.313 | 0.15091 | 2.056 |
| H3 | Direct | Direct | 28.153 | 0.07404 | 1.117 |
| FLUX.2 | Ay | Ay | 38.164 | 0.00723 | 0.124 |
| FLUX.2 | Ay | Staged | 37.145 | 0.00957 | 0.412 |
| FLUX.2 | Ay | Direct | 31.144 | 0.06731 | 1.932 |
| FLUX.2 | Staged | Ay | 35.411 | 0.01399 | 0.735 |
| FLUX.2 | Staged | Staged | 36.292 | 0.01225 | 0.561 |
| FLUX.2 | Staged | Direct | 30.110 | 0.07309 | 2.292 |
| FLUX.2 | Direct | Ay | 27.583 | 0.11454 | 2.038 |
| FLUX.2 | Direct | Staged | 27.491 | 0.11196 | 2.170 |
| FLUX.2 | Direct | Direct | 28.954 | 0.06330 | 1.146 |

Change **only** the RGB renderer from each model's own to the
other trained renderer. Report one paired standard error over
images. Losses count how often the swap increases LPIPS.

| Encoder | Swap | Δ dB | Δ LPIPS | Losses |
|---|---|---:|---:|---:|
| H3 | Direct → staged | -1.840 ± 0.182 | +0.07687 ± 0.00533 | 37/37 |
| H3 | Staged → direct | -3.009 ± 0.219 | +0.04666 ± 0.00220 | 37/37 |
| FLUX.2 | Direct → staged | -1.463 ± 0.327 | +0.04866 ± 0.00494 | 37/37 |
| FLUX.2 | Staged → direct | -6.182 ± 0.407 | +0.06084 ± 0.00799 | 37/37 |

The direct predictor is farther from the clean Ay field on
both sources. On FLUX.2 the initial fit is already much less
accurate. On H3 the base errors are close, then the gap opens
during prediction. The direct RGB renderer compensates for its
own input. Each swap hurts LPIPS on all 37 crops. Training a
new native input projection while keeping a final donor head
interchangeable is a poor assumption. For a controlled test of
velocity supervision, freeze the initial fit, donor weights
at initialization and the RGB schedule across the comparison.

### Where the gains occur during transfer

Use the same 37 training crops and noise fields as the decoder
swap check. Use raw weights before the first update, at elapsed
minute 30 and at the end of each stage. Both stages include LR
decay during the second half. At each step, score the predicted
intermediate field against the clean Ay targets and compare
the RGB image with the original. The Ay head column
uses the Ay readout throughout. The full model column uses
the current RGB layers. The matching base reference is the
original input for 0052/53. The other rows use the transferred
predictor from the opposite latent space in 0098/99 and its
RGB continuation 0100/01. Use four calls with shift 1.25,
correction 0.55, unit noise at seed 2981 and no HFF.

| Target | Stage | Ay code RMS | With Ay head dB | Full model dB | LPIPS | Color |
|---|---|---:|---:|---:|---:|---:|
| H3 | Matching base | 0.5330 | 30.257 | 30.257 | 0.04551 | 0.606 |
| H3 | Opposite base after fit | 0.8509 | 19.092 | 19.092 | 0.42414 | 9.225 |
| H3 | 30 min velocity | 0.5571 | 29.051 | 29.051 | 0.05884 | 1.034 |
| H3 | 60 min velocity | 0.5456 | 29.485 | 29.485 | 0.05348 | 0.880 |
| H3 | 60 + 30 min RGB | 0.5248 | 30.194 | 30.530 | 0.04365 | 0.707 |
| H3 | 60 + 60 min RGB | 0.5473 | 29.964 | 30.648 | 0.04344 | 0.675 |
| FLUX.2 | Matching base | 0.2441 | 35.778 | 35.778 | 0.01358 | 0.612 |
| FLUX.2 | Opposite base after fit | 0.5734 | 23.474 | 23.474 | 0.15094 | 5.159 |
| FLUX.2 | 30 min velocity | 0.2662 | 34.547 | 34.547 | 0.01693 | 1.053 |
| FLUX.2 | 60 min velocity | 0.2529 | 35.302 | 35.302 | 0.01536 | 0.742 |
| FLUX.2 | 60 + 30 min RGB | 0.2335 | 35.621 | 36.149 | 0.01265 | 0.636 |
| FLUX.2 | 60 + 60 min RGB | 0.2450 | 35.411 | 36.292 | 0.01225 | 0.561 |

Change in dB between consecutive snapshots of the full model,
with one paired standard error. Wins count improved crops.

| Target | Stage | Minutes within stage | Δ dB | Wins |
|---|---|---|---:|---:|
| H3 | Velocity | 0–30 | +9.959 ± 0.534 | 37/37 |
| H3 | Velocity | 30–60 | +0.433 ± 0.038 | 36/37 |
| H3 | RGB | 0–30 | +1.045 ± 0.045 | 37/37 |
| H3 | RGB | 30–60 | +0.118 ± 0.010 | 36/37 |
| FLUX.2 | Velocity | 0–30 | +11.073 ± 0.392 | 37/37 |
| FLUX.2 | Velocity | 30–60 | +0.755 ± 0.093 | 37/37 |
| FLUX.2 | RGB | 0–30 | +0.847 ± 0.053 | 37/37 |
| FLUX.2 | RGB | 30–60 | +0.143 ± 0.035 | 33/37 |

Most of the PSNR improvement occurs in the first half of
velocity training on both targets. The second half still adds
0.43 dB on H3 and 0.76 dB on FLUX.2. During the second half
of RGB training, the original Ay head loses about 0.22 dB on
the new field while the trained head continues to improve.
A frozen readout would give the wrong sign for that change.
These midpoints do not include a shorter run's LR decay.
Check the effect of starting RGB earlier on full-frame Axis.

### Round 17b results · includes 17c

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0196](runs/run_0196.py) | h3 | 0100 | RGB from transferred Taiga | 3.5074 | 8.836 | 27.80 | 0.56 | 0.831 | 198.561 | 13,704 |
| [0197](runs/run_0197.py) | flux | 0101 | RGB from transferred Taiga | 2.3259 | 6.405 | 28.18 | 0.88 | 0.841 | 211.394 | 13,296 |
| [0198](runs/run_0198.py) | h3 | 0130 | Low from transferred Taiga | 5.5730 | 7.871 | 28.17 | 0.56 | 0.718 | 0.814 | 31,720 |
| [0199](runs/run_0199.py) | flux | 0131 | Low from transferred Taiga | 2.5579 | 4.477 | 30.90 | 0.70 | 0.797 | 0.655 | 31,528 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0196 | 0.290 | 0.789 | 0.990 | 17.7 | 1.73 | 51,001 | 10 | 152.747 |
| 0197 | 0.163 | 0.873 | 0.999 | 17.8 | 1.68 | 49,465 | 10 | 153.028 |
| 0198 | 0.733 | 0.825 | 1.087 | 4.4 | 16.04 | 210,283 | 10 | 1.471 |
| 0199 | 0.926 | 0.845 | 1.071 | 4.5 | 15.94 | 208,872 | 10 | 1.213 |


## 2026-12-24 update · Adapting a trained Taiga decoder with RGB alone

Start with weights trained for the opposite encoder. Fit input
projections from 512 paired native training means. No Ay targets
or velocity training in the new space. Count new RGB training
separately from the cost of the donor. Use five data streams
at mixed resolutions. See [the run descriptions](../../research/ar12_taiga/log.md)
for the exact training paths.

Axis v1 1k, all 1,000 images at 1024², no HFF. Use current
BF16 weights with optimized CUDA graphs, validation seed 917
and one RTX 5090. Timings include input and output copies.
The stock rows use the native decoders in eager mode.
LPIPS uses AlexNet. ΔE00 uses 32-pixel block colors.
Phase is the RMS of the phase-averaged error at stride
16 in RGB byte levels. SEs for patch FID use the paired
local approximation over images. PSNR wins count images
whose absolute PSNR increases, ignoring ties.

### Transferring High in 60 minutes

0196 uses FLUX.2 donor 0079 and 0197 uses H3 donor 0078.
Use a fixed 3×3 alignment, RGB training at 6e−6, four
calls, unit noise, shift 1.25 and correction 0.55.
0056/57 and 0078/79 are native-space comparisons with
matching translators. 0100/01 have an extra 60 minutes
of velocity training from the opposite translator
and use paired Ay targets during the initial adaptation.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0056 | 13.8 | 1.2415 | 2.5868 | 31.036 | — | — | 0.213 | 129.9133 |
| h3 | 0196 | 13.7 | 3.5057 | 8.8236 | 27.805 | 0.08707 | 1.0763 | 0.331 | 125.5819 |
| h3 | 0100 | 13.5 | 1.4442 | 3.3504 | 30.448 | — | — | 0.192 | 130.8771 |
| h3 | 0078 | 13.9 | 1.1607 | 2.5678 | 31.024 | — | — | 0.142 | 123.7288 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0057 | 13.9 | 0.4378 | 0.9575 | 36.512 | — | — | 0.034 | 129.2204 |
| flux | 0197 | 13.3 | 2.3220 | 6.4153 | 28.182 | 0.07508 | 1.2475 | 0.252 | 132.5340 |
| flux | 0101 | 13.6 | 0.4907 | 1.1993 | 36.152 | — | — | 0.035 | 129.2782 |
| flux | 0079 | 14.0 | 0.4044 | 0.9319 | 36.502 | — | — | 0.031 | 123.1543 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0056 | 0196 | +2.2643 | 0.0966 | -3.231 | 0.041 | 0.1% |
| 0100 | 0196 | +2.0616 | 0.0934 | -2.643 | 0.032 | 0.0% |
| 0078 | 0196 | +2.3451 | 0.0971 | -3.219 | 0.042 | 0.1% |
| h3_stock | 0196 | +1.0368 | 0.0935 | -1.980 | 0.032 | 1.1% |
| 0057 | 0197 | +1.8842 | 0.0772 | -8.330 | 0.057 | 0.0% |
| 0101 | 0197 | +1.8313 | 0.0749 | -7.971 | 0.056 | 0.0% |
| 0079 | 0197 | +1.9176 | 0.0778 | -8.321 | 0.057 | 0.0% |
| flux_stock | 0197 | +1.6080 | 0.0784 | -8.384 | 0.063 | 0.0% |

The RGB-only path loses to native stock and to the staged
transfer on both encoders. It loses 2.643 and 7.971 dB to
0100/01 and scores below them on PSNR for every image.
A close fit to the donor at initialization is insufficient
for this recipe. The donor, objective and training time
all differ from the staged route. Isolate the velocity
stage with the same original translator before attributing
the whole gap to it.

### Transferring Low in 30 minutes

Use the trained 4× head and its pooled conditioning as
described in the preview study. Train all parameters with
peak LR 1.6e−4. No sampling. The transferred previews
and their 0130/31 controls use fused context and direct
writes to RGB. The 0065 reference uses its earlier
optimized graph.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0094 fused RGB | 63.8 | 4.8607 | 6.7754 | 28.584 | — | — | 1.113 | 0.3321 |
| h3 | 0198 fused RGB | 31.7 | 5.5740 | 7.8706 | 28.173 | 0.10375 | 0.9125 | 1.130 | 0.3321 |
| h3 | 0130 fused RGB | 31.7 | 4.6076 | 6.6868 | 28.639 | — | — | 1.044 | 0.3288 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0065 | 43.1 | 2.3041 | 3.8560 | 31.351 | — | — | 1.705 | 0.3561 |
| flux | 0199 fused RGB | 31.5 | 2.5576 | 4.4759 | 30.901 | 0.05916 | 0.9629 | 1.388 | 0.3278 |
| flux | 0131 fused RGB | 31.7 | 3.4108 | 4.8864 | 30.446 | — | — | 1.980 | 0.2702 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0094 fused RGB | 0198 fused RGB | +0.7133 | 0.0587 | -0.411 | 0.005 | 0.2% |
| 0130 fused RGB | 0198 fused RGB | +0.9664 | 0.0596 | -0.466 | 0.005 | 0.1% |
| h3_stock | 0198 fused RGB | +3.1051 | 0.1673 | -1.612 | 0.035 | 4.7% |
| 0065 | 0199 fused RGB | +0.2535 | 0.0297 | -0.450 | 0.011 | 2.5% |
| 0131 fused RGB | 0199 fused RGB | -0.8532 | 0.0513 | +0.455 | 0.014 | 92.0% |
| flux_stock | 0199 fused RGB | +1.8436 | 0.0669 | -5.665 | 0.057 | 0.0% |

0199 reaches 2.558 on FLUX.2 in 0.328 ms with just the
30-minute RGB stage after transferring H3 0094. This is a
useful shortcut if there is no matching decoder. The 4× head
changes the comparison with 0131, which uses 8×. The
matching architecture in 0065 scores 2.304 after more training.
On H3 the reverse transfer from 0065 scores 5.574, above
the cutoff of 5 and behind 0130 with the same architecture
and new training schedule. In that direction continuing the
matched 0094 has the higher mean PSNR. Only one
image improves with the transferred weights.

## 2026-12-24 update · Starting noise and texture in the CPU pilot

H3 0106 and Klein 0115 High use the pilot settings above.
Use raw BF16 models on CPU at 1024², no HFF, and the original
generators. Their decoder seeds are 917 plus the scene index.
Use a second decoder draw at 6129 plus the scene index and an
independent generator field at the original seed plus 100003.
See [the tests](../../scripts/analysis/ar12_taiga/generator_noise.py)
and [digest checks](../../scripts/analysis/ar12_taiga/noise_summary.py).

Each row uses the final sampled code, the clipped stock image, and its
clean posterior mean. Project the change from the mean to the sampled
code onto the original initial noise field. Compare the projection
with an independent noise field scaled to the same length. The
last two controls keep just the projected component or neither
component of the change. All altered inputs are diagnostics only.

The correlations use the final code and a noise field after removing a
local 3×3 mean from each. Share is the fraction of the squared
round-trip change explained by the projection, without filtering.
The two coefficients multiply the starting noise in the sampled code
and in the change, respectively.

| Source | Scene | Correlation | Independent | Sample coefficient | Change coefficient | Share |
|---|---|---:|---:|---:|---:|---:|
| H3 | portrait | 0.623 | -0.002 | 0.235 | 0.025 | 1.77% |
| H3 | type | 0.537 | -0.003 | 0.174 | 0.042 | 9.33% |
| H3 | neon | 0.566 | -0.008 | 0.245 | 0.028 | 3.10% |
| H3 | fog | 0.646 | -0.004 | 0.191 | 0.047 | 10.81% |
| Klein | portrait | 0.713 | 0.001 | 0.451 | 0.048 | 2.88% |
| Klein | type | 0.531 | 0.001 | 0.285 | 0.094 | 11.94% |
| Klein | neon | 0.636 | -0.001 | 0.428 | 0.041 | 2.30% |
| Klein | fog | 0.754 | 0.002 | 0.420 | 0.114 | 14.30% |

Texture is the RMS of neighbor differences in the same smooth cells
of each image. The last two columns compare each decode with the
original stock output across all pixels. Use RGB byte levels and
equal image weights. Decoder noise is fixed per scene. The direct
and clean-mean PNGs match the independent decoder noise study by SHA-256.

| High run | Variant | Stock texture | High texture | Stock MAE | High MAE |
|---|---|---:|---:|---:|---:|
| H3 0106 | Original | 1.855 | 2.757 | 0.000 | 5.801 |
| H3 0106 | Remove projection | 1.860 | 2.590 | 3.112 | 6.152 |
| H3 0106 | Remove independent noise | 1.920 | 2.937 | 3.171 | 6.641 |
| H3 0106 | Keep projection only | 1.750 | 2.323 | 4.488 | 5.905 |
| H3 0106 | Clean mean | 1.623 | 1.919 | 3.419 | 4.693 |
| Klein 0115 | Original | 2.512 | 2.142 | 0.000 | 1.952 |
| Klein 0115 | Remove projection | 2.464 | 1.921 | 0.719 | 2.028 |
| Klein 0115 | Remove independent noise | 2.523 | 2.188 | 0.648 | 2.082 |
| Klein 0115 | Keep projection only | 2.712 | 2.463 | 1.527 | 2.172 |
| Klein 0115 | Clean mean | 2.650 | 2.200 | 1.384 | 1.956 |

### Changing decoder noise alone

Keep the generator code fixed. Use the same cells as above.

| Source | First seed | Second seed | Half noise | Zero noise | Halfway to mean with full noise |
|---|---:|---:|---:|---:|---:|
| H3 | 2.757 | 2.761 | 2.734 | 2.727 | 2.267 |
| Klein | 2.142 | 2.147 | 2.126 | 2.120 | 2.117 |

The high-frequency code correlates with the generator's
starting noise across all eight scenes. The part of the
round-trip change in this direction accounts for 1.77% to
14.30% of its energy. Removing this component reduces High
texture in smooth areas on all eight scenes. It also increases
the absolute pixel difference from the original stock decode
on every image. The matching stock decode itself changes.

On H3, the gray background beside the shirt keeps a fine
grain after subtracting the projection. The High texture
on the original portrait is 6.93, versus 6.47 with the
projection removed, 7.19 with an independent perturbation
and 4.22 on the re-encoded mean. In Klein the original High
texture is already lower than stock and the operation further
reduces it. Keep the original generator sample. These small
checks do not identify nonlinear effects of the starting noise.

### Round 17 results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0188](runs/run_0188.py) | h3 | 0106 | High · two calls | 1.0688 | 2.615 | 30.94 | 0.29 | 0.911 | 147.308 | 74,472 |
| [0189](runs/run_0189.py) | flux | 0115 | High · 502M · 64 px border | 0.3450 | 0.652 | 36.94 | 0.31 | 0.961 | 455.467 | 30,104 |
| [0190](runs/run_0190.py) | h3 | 0112 | Medium · two-call WiT | 1.1051 | 2.692 | 30.79 | 0.30 | 0.909 | 63.950 | 156,176 |
| [0191](runs/run_0191.py) | flux | 0105 | Medium · 103M · three calls | 0.3683 | 0.815 | 36.72 | 0.30 | 0.960 | 168.312 | 47,864 |
| [0192](runs/run_0192.py) | h3 | 0174 | Low · 64-channel branches · 32 before 4× | 4.5340 | 6.671 | 28.57 | 0.48 | 0.726 | 0.662 | 174,624 |
| [0193](runs/run_0193.py) | flux | 0175 | Low · no residual blocks · 32 before 4× | 4.0098 | 7.235 | 30.19 | 0.59 | 0.761 | 0.466 | 175,464 |
| [0194](runs/run_0194.py) | h3 | 0160 | Medium · one-call WiT | 1.1575 | 2.534 | 31.00 | 0.28 | 0.886 | 34.495 | 36,656 |
| [0195](runs/run_0195.py) | flux | 0161 | Medium · one-call WiT | 0.4606 | 0.937 | 36.06 | 0.31 | 0.946 | 36.185 | 35,888 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0188 | 0.100 | 0.813 | 0.992 | 10.3 | 1.78 | 243,394 | 10 | 152.747 |
| 0189 | 0.036 | 0.805 | 1.002 | 28.9 | 0.44 | 60,628 | 10 | 553.224 |
| 0190 | 0.147 | 0.830 | 0.981 | 6.2 | 3.73 | 510,021 | 10 | 112.100 |
| 0191 | 0.045 | 0.795 | 1.009 | 18.1 | 1.06 | 103,956 | 10 | 153.028 |
| 0192 | 0.233 | 0.838 | 1.036 | 4.4 | 16.53 | 2,142,429 | 10 | 1.014 |
| 0193 | 0.778 | 0.878 | 1.063 | 4.4 | 16.61 | 2,152,523 | 10 | 0.461 |
| 0194 | 0.111 | 0.824 | 0.986 | 9.0 | 5.05 | 229,755 | 10 | 82.513 |
| 0195 | 0.105 | 0.804 | 1.016 | 9.0 | 4.94 | 224,940 | 10 | 82.802 |

### Accuracy differences between the Medium designs

All 12 runs including the transfer tests finished.
Use optimized BF16 CUDA graphs for this comparison, Axis v1
1k at 1024², seed 917, unit noise, no HFF. Each pair uses
the same original images. Compare the iterative candidate
to the fixed-time candidate in the same row. Use a separate
image as the independent unit for each paired SE. Each end
of the texture scale covers one fifth of the images.
The PSNR column reports how often iteration improves PSNR.
The LPIPS fractions give the proportion with lower LPIPS
using iteration. Negative LPIPS and CIEDE2000 changes are
better. The iterative models trained longer in this stage
and used different RGB heads on the two encoders. This
measures the available choices as complete systems.

| Source | Single | Iterative | Δ patch FID ± SE | Δ dB | Higher PSNR | Δ LPIPS × 1k | Lower LPIPS | Smooth | Textured | ΔE00 change |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | 0194 model | 0190 model | -0.0500 ± 0.0088 | -0.214 | 0.7% | +0.493 ± 0.032 | 21.7% | 13.0% | 44.0% | +0.0482 |
| h3 | 0194 model | 0190 ema | -0.0516 ± 0.0088 | -0.214 | 0.7% | +0.489 ± 0.032 | 21.3% | 12.5% | 44.0% | +0.0475 |
| h3 | 0194 ema | 0190 model | -0.0516 ± 0.0088 | -0.216 | 0.6% | +0.474 ± 0.032 | 22.2% | 13.0% | 45.0% | +0.0502 |
| h3 | 0194 ema | 0190 ema | -0.0532 ± 0.0088 | -0.216 | 0.6% | +0.471 ± 0.032 | 22.4% | 12.5% | 46.5% | +0.0495 |
| flux | 0195 model | 0191 model | -0.0918 ± 0.0055 | +0.663 | 98.9% | -1.899 ± 0.041 | 98.8% | 96.5% | 99.0% | +0.0008 |
| flux | 0195 model | 0191 ema | -0.0920 ± 0.0055 | +0.665 | 98.9% | -1.901 ± 0.041 | 98.8% | 96.5% | 99.0% | +0.0002 |
| flux | 0195 ema | 0191 model | -0.0909 ± 0.0054 | +0.661 | 98.9% | -1.899 ± 0.041 | 98.8% | 96.5% | 99.0% | -0.0001 |
| flux | 0195 ema | 0191 ema | -0.0910 ± 0.0055 | +0.664 | 98.9% | -1.901 ± 0.041 | 98.8% | 96.5% | 99.0% | -0.0007 |

For H3 the two-call 0190 EMA leads 0194 on patch FID by
0.0516 ± 0.0088. Its PSNR is higher on just seven images.
The single prediction wins on mean LPIPS, color, whole
FID and latency. On FLUX.2 the iterative High readout
0191 beats the fixed-time 0195 on all but 12 images by
LPIPS and all but 11 by PSNR. Compare raw to raw.
The color change is very small. The high-fidelity
preference here differs across sources even though patch
FID prefers more iterations on both.

The initial scores are independent of any sampler changes.
Both Low decoders now clear patch FID 5. Check the optimized
graphs across snapshots, choose the sampler on Axis, then
freeze the six deployments and check the reserved photos.

### Local checks before choosing the six packages

With two calls on H3, reducing the predictor correction
to 0.55 improved LPIPS on the raw weights. The training
correction of 0.77 retained a slight patch FID advantage.
Use two free slots to resolve this trade on the 0188
EMA and check the remaining sensitivity to noise in the
FLUX.2 models. Compare the H3 shift at 0.60 and 0.74
with 2/3. Separately compare corrections of 0.55, 0.66
and 0.77. The one-call H3 candidate uses its original
noise at 1.0. Test raw FLUX.2 0191 at noise 0.625 and
0.30 and 0189 at noise 0.50. No additional training. All
measurements use Axis v1 1k at 1024², the native means,
BF16 optimized graphs, seed 917 and no HFF. Use the
same checkpoint as the reference in each pair. Reserve
the 4KLSDB confirmation set until selection has finished.

## Deployment choices before confirmation

Fixed at 2026-12-24T11:25:47+00:00. Use only the primary Axis v1 1k results
from the native means at 1024². Use optimized BF16 graphs with
seed 917, the listed noise scales and no HFF. The table
lists the original sweep measurements for each selected
checkpoint and eager native references. Dedicated timings with
shuffled blocks on one card follow after export.

| Encoder | Effort | Run | Checkpoint | Sampler | Noise | Patch FID | Whole | PSNR | ms |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| H3 | stock | — | native | 256px tiled | 0 | 2.4689 | 4.3671 | 29.785 | 46.2723 |
| H3 | high | 0188 | ema | 2 calls, shift 0.6666666666666666, correction 0.66 | 1 | 1.0694 | 2.5842 | 30.969 | 91.0450 |
| H3 | medium | 0194 | model | fixed RF readout | 1 | 1.1572 | 2.5319 | 31.002 | 22.6717 |
| H3 | low | 0192 | ema | direct | 0 | 4.5290 | 6.6692 | 28.569 | 0.2346 |
| FLUX.2 | stock | — | native | direct | 0 | 0.7140 | 0.7155 | 36.566 | 172.9582 |
| FLUX.2 | high | 0189 | model | 3 calls, shift 0.8333333333333334, correction 0.4 | 0.75 | 0.3444 | 0.6475 | 36.974 | 307.5361 |
| FLUX.2 | medium | 0191 | model | 3 calls, shift 0.8333333333333334, correction 0.55 | 0.3 | 0.3675 | 0.7993 | 36.763 | 108.2145 |
| FLUX.2 | low | 0193 | model | direct | 0 | 4.0099 | 7.2354 | 30.195 | 0.1475 |

H3 High uses the final EMA and two calls. The fitted 2/3
shift with correction 0.66 improves patch FID, PSNR, LPIPS
and block color over the default EMA on this draw. Three and
four calls cost more and hurt patch FID. H3 Medium prioritizes
a substantial speed gain and paired fidelity among the models
that clear both stock thresholds. The single prediction in 0194
loses 0.052 patch FID to the two-call 0190 EMA but gains
0.214 dB, wins PSNR on 993 of 1,000 images and takes about
23.7 ms versus 41.2 ms in the repeated architecture test.
Keep unit noise on both. Lower scales trade patch FID for a
small gain in PSNR on H3.

On FLUX.2 use three calls with the larger High predictor
and three with the smaller Medium predictor. Compared with
the one-call Medium, 0191 has lower LPIPS on 988 images
and higher PSNR on 989 at the training samplers. With the selected sampler its
whole-image FID still trails full stock and its LPIPS is
slightly higher. For High take the smallest measured patch FID at noise
0.75 and correction 0.4. Noise 0.5 with correction 0.55
is within 0.0005 and gives 0.011 dB more PSNR. Treat their
patch scores as tied. For Medium keep correction at 0.55
and scale noise to 0.3. Noise 0.75 ties it on patch FID,
with slightly lower PSNR and higher whole-image FID. The raw 0190/91 and 0194/95 experiments
remain available separately for the other speed tradeoffs.

Low uses the fastest architectures below 5. In five
shuffled blocks the new 32-channel projection beats the
previous qualifying H3 0172 and FLUX.2 0179 every time.
Use EMA on H3 and raw on FLUX.2 at the end of the decay.
Treat the small raw versus EMA differences as ties where
they fall within the paired uncertainty. No attempt to select
an individual image seed.

Freeze the file identities and sampler settings for all
subsequent tests. No holdout scores enter these choices.
Subsequent adaptation experiments are independent of the six
deployments.

## Round 17 · Post-training choices on Axis

Use all 1,000 Axis v1 1k images at 1024² and seed 917.
All Taiga rows below use optimized BF16 graphs. Direct Low
uses both context fusion and a single final RGB projection.
Use no HFF. Each stock row in this first table uses the
original native decoder in eager mode. Test the training
samplers for each run and replay the starting point at
those same settings. Use the current weights unless marked
EMA. The step count is local to the training stage.
For patch FID, the change from the parent includes a paired
local SE over images. Color is CIEDE2000 on 32 × 32 pooled
RGB and phase is stride-16 grid RMS in RGB levels.

| Source | Run | k updates | Patch FID | Change from start | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | — | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.272 |
| h3 | 0106 | 27.7 | 1.1151 | — | 2.5987 | 31.019 | 0.04321 | 0.4646 | 0.165 | 91.691 |
| h3 | 0188 60m | 25.6 | 1.1097 | -0.0053 ± 0.0059 | 2.6534 | 30.981 | 0.04325 | 0.4898 | 0.161 | 93.189 |
| h3 | 0188 EMA 60m | 25.6 | 1.1010 | -0.0141 ± 0.0046 | 2.6220 | 30.995 | 0.04314 | 0.4678 | 0.162 | 93.155 |
| h3 | 0188 120m | 51.1 | 1.0923 | -0.0228 ± 0.0065 | 2.6306 | 30.953 | 0.04321 | 0.4711 | 0.138 | 93.010 |
| h3 | 0188 EMA 120m | 51.1 | 1.0820 | -0.0331 ± 0.0065 | 2.6230 | 30.959 | 0.04313 | 0.4640 | 0.140 | 93.111 |
| h3 | 0188 | 74.5 | 1.0735 | -0.0416 ± 0.0073 | 2.6279 | 30.943 | 0.04309 | 0.4637 | 0.119 | 96.556 |
| h3 | 0188 EMA | 74.5 | 1.0719 | -0.0432 ± 0.0072 | 2.6253 | 30.944 | 0.04309 | 0.4624 | 0.119 | 96.469 |
| h3 | 0112 | 57.5 | 1.1866 | — | 2.7513 | 30.819 | 0.04442 | 0.4830 | 0.418 | 39.351 |
| h3 | 0190 60m | 53.5 | 1.1721 | -0.0145 ± 0.0062 | 2.7611 | 30.769 | 0.04427 | 0.5057 | 0.109 | 39.251 |
| h3 | 0190 EMA 60m | 53.5 | 1.1544 | -0.0322 ± 0.0063 | 2.7448 | 30.814 | 0.04422 | 0.4832 | 0.109 | 39.417 |
| h3 | 0190 120m | 107.0 | 1.1232 | -0.0634 ± 0.0081 | 2.7095 | 30.794 | 0.04420 | 0.4824 | 0.105 | 39.322 |
| h3 | 0190 EMA 120m | 107.0 | 1.1146 | -0.0720 ± 0.0083 | 2.7113 | 30.795 | 0.04425 | 0.4825 | 0.103 | 39.426 |
| h3 | 0190 | 156.2 | 1.1072 | -0.0794 ± 0.0086 | 2.6995 | 30.788 | 0.04412 | 0.4766 | 0.096 | 38.935 |
| h3 | 0190 EMA | 156.2 | 1.1056 | -0.0810 ± 0.0086 | 2.7012 | 30.788 | 0.04412 | 0.4759 | 0.094 | 38.821 |
| h3 | 0174 fused RGB | 19.4 | 5.1890 | — | 7.0747 | 28.480 | 0.09826 | 0.8607 | 1.085 | 0.231 |
| h3 | 0192 fused RGB 60m | 59.6 | 4.9001 | -0.2889 ± 0.0448 | 6.9616 | 28.463 | 0.09862 | 0.9492 | 0.497 | 0.234 |
| h3 | 0192 fused RGB EMA 60m | 59.6 | 4.8351 | -0.3539 ± 0.0412 | 6.8445 | 28.533 | 0.09666 | 0.8506 | 0.532 | 0.235 |
| h3 | 0192 fused RGB 120m | 119.6 | 4.7369 | -0.4522 ± 0.0485 | 6.8571 | 28.492 | 0.09531 | 0.9175 | 0.501 | 0.235 |
| h3 | 0192 fused RGB EMA 120m | 119.6 | 4.6325 | -0.5565 ± 0.0484 | 6.7128 | 28.561 | 0.09528 | 0.8402 | 0.461 | 0.236 |
| h3 | 0192 fused RGB | 174.6 | 4.5342 | -0.6548 ± 0.0491 | 6.6711 | 28.568 | 0.09480 | 0.8310 | 0.449 | 0.234 |
| h3 | 0192 fused RGB EMA | 174.6 | 4.5290 | -0.6601 ± 0.0492 | 6.6692 | 28.569 | 0.09476 | 0.8278 | 0.443 | 0.235 |
| h3 | 0160 | 18.5 | 1.1938 | — | 2.5753 | 31.017 | 0.04384 | 0.4375 | 0.079 | 22.242 |
| h3 | 0194 30m | 18.3 | 1.1990 | +0.0052 ± 0.0053 | 2.5709 | 31.020 | 0.04388 | 0.4660 | 0.084 | 22.473 |
| h3 | 0194 EMA 30m | 18.3 | 1.1958 | +0.0020 ± 0.0043 | 2.5476 | 31.025 | 0.04367 | 0.4342 | 0.079 | 22.617 |
| h3 | 0194 | 36.7 | 1.1572 | -0.0367 ± 0.0048 | 2.5319 | 31.002 | 0.04363 | 0.4284 | 0.080 | 22.672 |
| h3 | 0194 EMA | 36.7 | 1.1587 | -0.0351 ± 0.0048 | 2.5384 | 31.003 | 0.04365 | 0.4264 | 0.079 | 22.660 |
| flux | flux_stock | — | 0.7140 | — | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.958 |
| flux | 0115 3× aligned | 12.0 | 0.3672 | — | 0.6947 | 36.856 | 0.01217 | 0.4298 | 0.028 | 313.460 |
| flux | 0189 60m | 10.4 | 0.3630 | -0.0042 ± 0.0019 | 0.6768 | 36.885 | 0.01206 | 0.4407 | 0.035 | 326.012 |
| flux | 0189 EMA 60m | 10.4 | 0.3615 | -0.0057 ± 0.0016 | 0.6683 | 36.938 | 0.01193 | 0.4173 | 0.032 | 327.873 |
| flux | 0189 120m | 20.7 | 0.3508 | -0.0164 ± 0.0025 | 0.6579 | 36.932 | 0.01192 | 0.4147 | 0.035 | 325.861 |
| flux | 0189 EMA 120m | 20.7 | 0.3466 | -0.0205 ± 0.0025 | 0.6501 | 36.950 | 0.01186 | 0.4075 | 0.032 | 325.474 |
| flux | 0189 | 30.1 | 0.3458 | -0.0213 ± 0.0039 | 0.6490 | 36.943 | 0.01187 | 0.4028 | 0.034 | 314.678 |
| flux | 0189 EMA | 30.1 | 0.3452 | -0.0220 ± 0.0039 | 0.6503 | 36.944 | 0.01187 | 0.4026 | 0.034 | 314.271 |
| flux | 0105 3× aligned | 15.3 | 0.3937 | — | 0.8643 | 36.662 | 0.01293 | 0.4508 | 0.032 | 108.280 |
| flux | 0191 60m | 16.5 | 0.3944 | +0.0007 ± 0.0020 | 0.8442 | 36.694 | 0.01283 | 0.4575 | 0.027 | 115.465 |
| flux | 0191 EMA 60m | 16.5 | 0.3866 | -0.0071 ± 0.0019 | 0.8374 | 36.744 | 0.01273 | 0.4411 | 0.028 | 116.190 |
| flux | 0191 120m | 32.8 | 0.3764 | -0.0173 ± 0.0032 | 0.8266 | 36.734 | 0.01267 | 0.4373 | 0.034 | 115.445 |
| flux | 0191 EMA 120m | 32.8 | 0.3704 | -0.0233 ± 0.0030 | 0.8219 | 36.724 | 0.01265 | 0.4361 | 0.031 | 116.323 |
| flux | 0191 | 47.9 | 0.3689 | -0.0248 ± 0.0031 | 0.8118 | 36.721 | 0.01265 | 0.4299 | 0.039 | 108.480 |
| flux | 0191 EMA | 47.9 | 0.3688 | -0.0249 ± 0.0032 | 0.8123 | 36.723 | 0.01265 | 0.4293 | 0.039 | 108.197 |
| flux | 0175 fused RGB | 19.7 | 5.2328 | — | 8.4819 | 30.071 | 0.08092 | 1.0091 | 1.546 | 0.174 |
| flux | 0193 fused RGB 60m | 59.9 | 4.3952 | -0.8376 ± 0.0523 | 7.8287 | 30.031 | 0.07339 | 1.0827 | 1.225 | 0.149 |
| flux | 0193 fused RGB EMA 60m | 59.9 | 4.3236 | -0.9092 ± 0.0493 | 7.6569 | 30.099 | 0.07302 | 0.9816 | 1.212 | 0.147 |
| flux | 0193 fused RGB 120m | 120.3 | 4.1757 | -1.0571 ± 0.0565 | 7.5330 | 30.092 | 0.07012 | 1.0066 | 1.100 | 0.148 |
| flux | 0193 fused RGB EMA 120m | 120.3 | 4.0933 | -1.1395 ± 0.0574 | 7.3767 | 30.156 | 0.06965 | 0.9602 | 1.056 | 0.152 |
| flux | 0193 fused RGB | 175.5 | 4.0099 | -1.2229 ± 0.0598 | 7.2354 | 30.195 | 0.06854 | 0.9480 | 1.048 | 0.148 |
| flux | 0193 fused RGB EMA | 175.5 | 4.0112 | -1.2216 ± 0.0596 | 7.2339 | 30.194 | 0.06854 | 0.9470 | 1.041 | 0.152 |
| flux | 0161 | 18.6 | 0.4767 | — | 0.9702 | 36.036 | 0.01478 | 0.4375 | 0.082 | 22.110 |
| flux | 0195 30m | 17.9 | 0.4806 | +0.0040 ± 0.0021 | 0.9625 | 36.041 | 0.01463 | 0.4456 | 0.083 | 23.803 |
| flux | 0195 EMA 30m | 17.9 | 0.4781 | +0.0014 ± 0.0017 | 0.9478 | 36.069 | 0.01461 | 0.4356 | 0.082 | 23.840 |
| flux | 0195 | 35.9 | 0.4608 | -0.0159 ± 0.0022 | 0.9364 | 36.058 | 0.01455 | 0.4291 | 0.075 | 23.934 |
| flux | 0195 EMA | 35.9 | 0.4598 | -0.0168 ± 0.0022 | 0.9376 | 36.059 | 0.01455 | 0.4300 | 0.079 | 23.852 |

### Alter the sampling schedule on the raw weights

Use the training sampler for each default. Changes to the
number of calls include an adjustment of the time grid as
shown below. The correction also changes for some two-call
transitions. Use the raw weights after their complete decay.
A dash in the change column is the reference for that run.

| Run | Settings changed | Patch FID | Change vs default | Whole FID | dB | LPIPS | Color | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0188 | Default | 1.0735 | — | 2.6279 | 30.943 | 0.04309 | 0.4637 | 96.56 |
| 0188 | correction 0.9 | 1.0853 | +0.0118 ± 0.0021 | 2.6998 | 30.896 | 0.04353 | 0.4758 | 96.02 |
| 0188 | calls 3 · shift 1.333 · correction 0.55 | 1.1359 | +0.0624 ± 0.0101 | 2.6686 | 30.873 | 0.04308 | 0.5193 | 113.66 |
| 0188 | calls 4 · shift 2 · correction 0.55 | 1.1466 | +0.0731 ± 0.0115 | 2.6343 | 30.925 | 0.04314 | 0.4973 | 131.02 |
| 0188 | noise 1.1 | 1.0768 | +0.0033 ± 0.0015 | 2.6509 | 30.909 | 0.04324 | 0.4677 | 96.39 |
| 0188 | correction 0.55 | 1.0773 | +0.0038 ± 0.0029 | 2.5689 | 30.980 | 0.04272 | 0.4609 | 91.20 |
| 0189 | Default | 0.3458 | — | 0.6490 | 36.943 | 0.01187 | 0.4028 | 314.68 |
| 0189 | calls 4 · shift 1.25 | 0.3456 | -0.0002 ± 0.0009 | 0.6505 | 36.936 | 0.01188 | 0.4085 | 373.91 |
| 0189 | noise 0.75 | 0.3450 | -0.0008 ± 0.0005 | 0.6473 | 36.967 | 0.01182 | 0.4009 | 301.90 |
| 0189 | calls 5 · shift 1.667 | 0.3463 | +0.0005 ± 0.0011 | 0.6521 | 36.928 | 0.01189 | 0.4103 | 449.68 |
| 0189 | correction 0.4 | 0.3447 | -0.0011 ± 0.0005 | 0.6495 | 36.954 | 0.01185 | 0.4013 | 298.32 |
| 0189 | calls 2 · shift 0.6667 · correction 0.77 | 0.3616 | +0.0158 ± 0.0016 | 0.7274 | 36.687 | 0.01225 | 0.4471 | 217.32 |
| 0189 | correction 0.7 | 0.3465 | +0.0007 ± 0.0005 | 0.6567 | 36.923 | 0.01191 | 0.4078 | 303.16 |
| 0190 | Default | 1.1072 | — | 2.6995 | 30.788 | 0.04412 | 0.4766 | 38.93 |
| 0190 | correction 0.55 | 1.1453 | +0.0381 ± 0.0044 | 2.6235 | 30.835 | 0.04366 | 0.4766 | 38.73 |
| 0190 | correction 0.9 | 1.1166 | +0.0094 ± 0.0027 | 2.7965 | 30.726 | 0.04475 | 0.4942 | 38.82 |
| 0191 | Default | 0.3689 | — | 0.8118 | 36.721 | 0.01265 | 0.4299 | 108.48 |
| 0191 | noise 0.75 | 0.3675 | -0.0014 ± 0.0005 | 0.8061 | 36.741 | 0.01260 | 0.4266 | 108.25 |
| 0191 | calls 2 · shift 0.6667 · correction 0.77 | 0.3902 | +0.0212 ± 0.0020 | 0.9322 | 36.481 | 0.01316 | 0.4848 | 91.71 |
| 0191 | calls 4 · shift 1.25 | 0.3705 | +0.0016 ± 0.0007 | 0.8148 | 36.712 | 0.01268 | 0.4320 | 124.53 |
| 0191 | correction 0.4 | 0.3681 | -0.0009 ± 0.0006 | 0.8103 | 36.728 | 0.01261 | 0.4312 | 108.27 |
| 0191 | correction 0.7 | 0.3712 | +0.0023 ± 0.0007 | 0.8235 | 36.692 | 0.01273 | 0.4338 | 108.44 |
| 0191 | noise 0.5 | 0.3679 | -0.0010 ± 0.0007 | 0.8010 | 36.756 | 0.01257 | 0.4245 | 108.48 |
| 0194 | Default | 1.1572 | — | 2.5319 | 31.002 | 0.04363 | 0.4284 | 22.67 |
| 0194 | noise 1.1 | 1.1549 | -0.0022 ± 0.0019 | 2.5414 | 30.973 | 0.04372 | 0.4275 | 22.29 |
| 0195 | Default | 0.4608 | — | 0.9364 | 36.058 | 0.01455 | 0.4291 | 23.93 |
| 0195 | noise 0.75 | 0.4581 | -0.0027 ± 0.0009 | 0.9342 | 36.070 | 0.01453 | 0.4303 | 22.25 |

### Additional local comparisons

Each change below uses the same update and checkpoint on
both sides, with training settings as the baseline. The
two-call shift and correction comparisons use the EMA of
0188. The noise comparisons use raw 0189 and 0191.

| Run | Weights | Change | Patch FID | Δ ± SE | Whole | dB | LPIPS | Color | ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0188 | ema | correction 0.66 | 1.0694 | -0.0025 ± 0.0016 | 2.5842 | 30.969 | 0.04284 | 0.4580 | 91.04 |
| 0188 | ema | shift 0.6 | 1.0834 | +0.0115 ± 0.0039 | 2.6395 | 30.915 | 0.04333 | 0.4727 | 91.81 |
| 0188 | ema | shift 0.74 | 1.1025 | +0.0307 ± 0.0044 | 2.6612 | 30.895 | 0.04363 | 0.4771 | 91.83 |
| 0188 | ema | correction 0.55 | 1.0748 | +0.0030 ± 0.0030 | 2.5654 | 30.982 | 0.04272 | 0.4593 | 91.82 |
| 0191 | model | noise 0.625 | 0.3682 | -0.0007 ± 0.0006 | 0.8021 | 36.749 | 0.01259 | 0.4254 | 108.29 |
| 0191 | model | noise 0.3 | 0.3675 | -0.0015 ± 0.0009 | 0.7993 | 36.763 | 0.01256 | 0.4235 | 108.21 |
| 0189 | model | noise 0.5 | 0.3448 | -0.0010 ± 0.0007 | 0.6469 | 36.985 | 0.01179 | 0.3998 | 301.83 |

### Reduce texture noise on H3

After the first 0188 EMA correction results, use another
released slot to check whether a smaller draw helps both
H3 candidates. Compare raw 0194 and 0188 EMA with correction
0.66. Keep the other settings fixed, including seed 917.
The reference is the unit-scale draw for each model.

| Run | Noise | Patch FID | Whole FID | PSNR | LPIPS | Color | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0194 | 1.0 | 1.1572 | 2.5319 | 31.002 | 0.04363 | 0.4284 | 22.67 |
| 0194 | 0.5 | 1.2385 | 2.5356 | 31.094 | 0.04431 | 0.4513 | 23.09 |
| 0194 | 0.75 | 1.1904 | 2.5345 | 31.058 | 0.04382 | 0.4374 | 23.14 |
| 0188 | 1.0 | 1.0694 | 2.5842 | 30.969 | 0.04284 | 0.4580 | 91.04 |
| 0188 | 0.75 | 1.0807 | 2.5549 | 31.027 | 0.04287 | 0.4539 | 95.19 |
| 0188 | 0.9 | 1.0732 | 2.5710 | 30.994 | 0.04282 | 0.4561 | 94.98 |

### Reduce correction and noise together on FLUX.2

In three more replays after the single changes, cross the
lower correction of 0.4 with the 0.75 noise level on High
and with 0.75 and 0.5 on Medium. Compare with the earlier
unit-noise and 0.55 correction measurements. Use the same
raw BF16 weights, three calls and shift 5/6 throughout.

| Run | Noise | Correction | Patch FID | Whole FID | PSNR | LPIPS | Color | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0189 | 1.0 | 0.55 | 0.3458 | 0.6490 | 36.943 | 0.01187 | 0.4028 | 314.68 |
| 0189 | 1.0 | 0.4 | 0.3447 | 0.6495 | 36.954 | 0.01185 | 0.4013 | 298.32 |
| 0189 | 0.75 | 0.55 | 0.3450 | 0.6473 | 36.967 | 0.01182 | 0.4009 | 301.90 |
| 0189 | 0.75 | 0.4 | 0.3444 | 0.6475 | 36.974 | 0.01182 | 0.4005 | 307.54 |
| 0191 | 1.0 | 0.55 | 0.3689 | 0.8118 | 36.721 | 0.01265 | 0.4299 | 108.48 |
| 0191 | 1.0 | 0.4 | 0.3681 | 0.8103 | 36.728 | 0.01261 | 0.4312 | 108.27 |
| 0191 | 0.75 | 0.55 | 0.3675 | 0.8061 | 36.741 | 0.01260 | 0.4266 | 108.25 |
| 0191 | 0.75 | 0.4 | 0.3683 | 0.8079 | 36.744 | 0.01258 | 0.4291 | 107.81 |
| 0191 | 0.5 | 0.55 | 0.3679 | 0.8010 | 36.756 | 0.01257 | 0.4245 | 108.48 |
| 0191 | 0.5 | 0.4 | 0.3679 | 0.8026 | 36.755 | 0.01256 | 0.4279 | 106.47 |

### Compare Medium and Low on one card per encoder

Compare raw weights at their training samplers. Use an RTX
5090 per encoder, capture stock and each trial, then measure
five shuffled blocks of 31 batch-one decodes per method.
The median and p95 pool the 155 readings. Last two columns
give extremes of the five block medians. The final selection
has a separate timing test after export.

| Encoder | Run | Median ms | P95 ms | Minimum block | Maximum block |
|---|---|---:|---:|---:|---:|
| h3 | Stock graph | 46.7448 | 46.9055 | 46.5569 | 46.8611 |
| h3 | 0172 | 0.2748 | 0.2844 | 0.2727 | 0.2764 |
| h3 | 0174 | 0.2314 | 0.2400 | 0.2305 | 0.2323 |
| h3 | 0178 | 0.2046 | 0.2127 | 0.2032 | 0.2052 |
| h3 | 0190 | 41.2113 | 41.3808 | 40.9763 | 41.3687 |
| h3 | 0192 | 0.2310 | 0.2395 | 0.2304 | 0.2331 |
| h3 | 0194 | 23.6650 | 23.8382 | 23.5353 | 23.7598 |
| flux | Stock graph | 172.5502 | 172.6998 | 172.5179 | 172.5798 |
| flux | 0173 | 0.1893 | 0.1943 | 0.1884 | 0.1904 |
| flux | 0175 | 0.1447 | 0.1503 | 0.1446 | 0.1451 |
| flux | 0179 | 0.1781 | 0.1826 | 0.1776 | 0.1786 |
| flux | 0191 | 109.4339 | 109.6953 | 109.3325 | 109.6315 |
| flux | 0193 | 0.1448 | 0.1489 | 0.1445 | 0.1452 |
| flux | 0195 | 22.5532 | 22.7374 | 22.3456 | 22.6279 |

H3 High uses the final EMA and two calls. The fitted 2/3
shift with correction 0.66 improves patch FID, PSNR, LPIPS
and block color over the default EMA on this draw. Three and
four calls cost more and hurt patch FID. H3 Medium prioritizes
a substantial speed gain and paired fidelity among the models
that clear both stock thresholds. The single prediction in 0194
loses 0.052 patch FID to the two-call 0190 EMA but gains
0.214 dB, wins PSNR on 993 of 1,000 images and takes about
23.7 ms versus 41.2 ms in the repeated architecture test.
Keep unit noise on both. Lower scales trade patch FID for a
small gain in PSNR on H3.

On FLUX.2 use three calls with the larger High predictor
and three with the smaller Medium predictor. Compared with
the one-call Medium, 0191 has lower LPIPS on 988 images
and higher PSNR on 989 at the training samplers. With the selected sampler its
whole-image FID still trails full stock and its LPIPS is
slightly higher. For High take the smallest measured patch FID at noise
0.75 and correction 0.4. Noise 0.5 with correction 0.55
is within 0.0005 and gives 0.011 dB more PSNR. Treat their
patch scores as tied. For Medium keep correction at 0.55
and scale noise to 0.3. Noise 0.75 ties it on patch FID,
with slightly lower PSNR and higher whole-image FID. The raw 0190/91 and 0194/95 experiments
remain available separately for the other speed tradeoffs.

Low uses the fastest architectures below 5. In five
shuffled blocks the new 32-channel projection beats the
previous qualifying H3 0172 and FLUX.2 0179 every time.
Use EMA on H3 and raw on FLUX.2 at the end of the decay.
Treat the small raw versus EMA differences as ties where
they fall within the paired uncertainty. No attempt to select
an individual image seed.

## Round 17d · RGB adaptation of a transferred fixed-time Medium

The selected six deployments are already frozen. These four extra
GPU preflights passed. Use the free slots during the verification
work to test the reusable training recipe. This comparison uses
Axis for evaluation only and has no access to the held-out set.

Use the [native WiT transfer](#reusing-a-fixed-time-decoder) from
0129 to H3 and 0128 to FLUX.2. Keep all weights trainable.
Match the losses, 30-minute schedule, five training sources, seed
36551, batch 8 on 256² base crops and 256 warmup updates of
0128/29. Unit noise, one fixed-time prediction, null HFF, raw
BF16 evaluation on all 1,000 Axis v1 1k images at 1024², seed 917.

| Runs | Peak LR | Initial conditions |
|---|---:|---|
| 0128/29 | 6e−6 | Matching encoder, prior Taiga weights 0086/87 |
| 0200/01 | 2e−5 | Local transferred 3×3 base |
| 0202/03 | 2e−5 | Same transfer with trainable gain and bias from full-frame statistics |

The intervention adds a trainable affine map to the base,
initialized by linear regression on paired encoder outputs.
Both runs use the same transferred projections and draw probabilities.
The clock is fixed, so the update counts can vary.
The comparison against 0128/29 also changes the donor and the
amount of earlier training on the target encoder.

## Round 17e · Learning the fitted High projection

The other four GPU preflights passed. Start with the same
decoder transfers as 0196/97. Compare the fixed 3×3 projection
with a trainable version. In both cases initialize with the
same fitted weights on the same 512 training pairs. The native
encoder is always frozen. The loss can reach the fitted projection
through both the base sum and the last of four transformer
evaluations. No HFF, unit noise, shift 1.25, correction 0.55.

Match 0196/97 on five training sources and crop geometry,
warmup 256, seed 18617, loss and sampler. For this comparison
only, use 2e−5 peak LR and 30 minutes for each arm. The primary
evaluation is the raw BF16 model at seed 917 on all 1,000
Axis v1 1k images at 1024². The six deployments stay fixed.

| Runs | Fitted projection | Peak LR | Minutes |
|---|---|---:|---:|
| 0196/97 | Frozen | 6e−6 | 60 |
| 0204/05 | Frozen | 2e−5 | 30 |
| 0206/07 | Trainable | 2e−5 | 30 |

Only 0204/05 and 0206/07 isolate the projection choice.

## Independent package verification

Locked at 11:25:47 UTC on 2026-12-24 before opening the reserved set.
The post-lock transfer runs play no part in selection. Retain all
six BF16 files including their exact network metadata. For each
package, the four files under its private R2 prefix were downloaded
again and checked by SHA-256. The run, step and parent checkpoint
digests in the BF16 files match [the archive](artifacts.json).
No public release. The two portable kits also reproduce the 12
included generator comparisons after extraction.

Use 1,000 native clean means per set, 1024² RGB and 16,000
nonoverlapping 256² patches. Axis v1 1k was used for selection.
The second set uses reserved 4KLSDB photographs. Seed 917, null HFF.
Every median uses 155 synchronized batch-one calls on the same
RTX 5090 for that source in five shuffled blocks. Quality here uses
the captured stock graph for Axis and the original native path
for the held-out reference. The FLUX.2 eager stock score on
Axis is 0.7140. The graph gives 0.7128.

| Source | Weights | Calls / shift / correction / noise | Axis patch FID | Reserved | Axis dB | Axis whole FID | ms |
|---|---|---|---:|---:|---:|---:|---:|
| H3 | Native | Tiled stock | 2.4689 | 2.2168 | 29.785 | 4.3671 | 45.870 |
| H3 | 0188 EMA | 2 / ⅔ / 0.66 / 1 | 1.0694 | 0.9677 | 30.969 | 2.5842 | 95.479 |
| H3 | 0194 raw | Fixed single call / 1 | 1.1572 | 1.0499 | 31.002 | 2.5319 | 23.163 |
| H3 | 0192 EMA | Direct | 4.5290 | 3.1144 | 28.569 | 6.6692 | 0.230 |
| FLUX.2 | Native | Full stock | 0.7128 | 0.7659 | 36.566 | 0.7159 | 173.186 |
| FLUX.2 | 0189 raw | 3 / ⅚ / 0.40 / 0.75 | 0.3444 | 0.3612 | 36.974 | 0.6475 | 316.209 |
| FLUX.2 | 0191 raw | 3 / ⅚ / 0.55 / 0.30 | 0.3675 | 0.3799 | 36.763 | 0.7993 | 113.397 |
| FLUX.2 | 0193 raw | Direct | 4.0099 | 3.2159 | 30.195 | 7.2354 | 0.146 |

Both Medium decoders beat their respective native graphs on
latency and patch FID. On FLUX.2, Medium trails native on
whole-image FID on both sets and trails by 0.0001 AlexNet LPIPS
on Axis. On H3, Medium wins mean PSNR and whole FID even over
High, while High wins on patch FID and mean LPIPS. High beats
Medium on LPIPS on 75.7% of H3 and 96.2% of FLUX.2 Axis images.

The two additional decoder seeds 6129 and 9337 give a maximum
range of 0.0049 patch FID across the eight model-by-set tests.
The RMS change of pixels across draws on the most textured
Axis fifth is 7.543 and 6.006 levels on H3 High and Medium,
1.147 and 0.717 on FLUX.2. On 32 × 32 means over all Axis
images these numbers are 0.366, 0.169, 0.112 and 0.076. The
three seeds estimate sampling variability at the fixed weights,
excluding variation due to training. See the [paired records](paired.json)
and [timings](timing.json).

## Direct generator checks with the locked packages

Use the samplers above on actual final codes from four-step
FLUX.2 Klein 4B and six-step MiniMax-H3-Image. Each source has
12 main images near 1 MP, four larger ones, 14 extra draws to
cross prompt and seed, and six to remove the grain request.
Keep the generator code, native reconstruction and re-encoded
native mean separate. Use decoder seed 917 plus sample index
and repeat at 6129 plus index. Stock supplies a reference
rendering only. No ground-truth score is available.

Klein High and Medium differ by 2.45 levels from stock on
the 16 main images. Using the actual raw BF16 Klein VAE input
instead of the normalized sampler result changes them by 0.136
and 0.155. No gross color breakup, missing major shape or
additional lettering failure stood out on either. Low softened
edges and left mottling in gradients. A second boat in the fog
was already present in the stock reconstruction.

The H3 shirt and smooth backgrounds show more texture on
both stochastic decoders. On four large images the gradient
RMS in shared smooth cells is 2.70 for stock, 3.97 for High
and 3.78 for Medium. Rerendering with other decoder noise
has little effect on this statistic. Omitting the grain
request reduces the High excess at 2048² from 2.81 to 1.19
over three generator seeds. At 2× zoom the strongest
same-seed color pairs show no obvious repeated blemish in
Klein. H3 shows a fine texture on the shirt and fog, reduced
when re-encoding stock. See the [generated image study](../../reports/vaes/taiga_generated.md)
for controls and limitations.

## Partial windows and image edges

Eight real images in seven sizes and four extra 1056² generator
draws per source reproduce a bottom and right error when image
dimensions leave an incomplete predictor window. Compare the
same weights and inputs with masked attention and convolution
ending at the true boundary. On eight 1056² real images,
excess MAE on the bottom 16 rows relative to rows 32–63
from the edge drops from 6.42 to −0.06 on H3 Medium and
3.99 to 0.03 on FLUX.2 Medium. The analogous comparison with
stock on four generated frames falls from 9.32 to 2.21
and 2.48 to 0.31. Generator and reference can both have edge
errors. Controls aligned to 64 match pixel for pixel. This
change affects neither the 1024² benchmarks nor the 72 main
generator inputs. Low has no attention windows.

Use masking by default in the packaged runtime. CPU and
CUDA reference checks cover both shifts, rectangular grids,
two inputs per batch, eager, fused and captured paths, and
host tiling. Retain the original replicated boundary for
the old measurements. Recheck the large rectangular studies
and inspect peak tiled differences on the generator draws.

## 2026-12-24 update · Image-level outcomes after locking the weights

High and Medium beat stock on mean PSNR in all eight Axis
categories on both encoders. On H3 High, AlexNet LPIPS
improves on all 2,000 examples across both sets. On FLUX.2
Medium, PSNR improves on 614 of 1,000 Axis examples,
LPIPS improves on 508, and 387 improve on both. The
corresponding counts on the reserved set are 808, 620 and
593. On Axis, FLUX.2 Medium loses more than 1 dB on seven
images across all three decoder seeds. FLUX.2 High shares
two of these. Neither loses that much on a reserved image
at seed 917. The [per-image script](../../scripts/analysis/ar12_taiga/image_outcomes.py)
checks each difference against the fixed package record
and the category sums against the full population.

Compare with the original eager native decoder on 1,000 Axis v1 1k images and 1,000 reserved 4KLSDB photos. Each uses 1024² native posterior means, BF16 and no HFF. Use the selected graphs. H3 High is 0188 EMA at two calls, shift 2/3, correction 0.66, noise 1. Medium is 0194 raw at one call and noise 1, Low is direct 0192 EMA. FLUX.2 High 0189 and Medium 0191 use raw weights, three calls at shift 5/6 with correction 0.4 and 0.55 and noise 0.75 and 0.3 respectively. Low is direct 0193 raw.

Changes subtract stock. Use seed 917 except for the repeated losses in the last column. Count wins strictly. Both means higher PSNR and lower AlexNet LPIPS on the same image. A repeated loss means PSNR more than 1 dB below stock on each of the three draws 917, 6129 and 9337. Low is deterministic. The tail columns are empirical percentiles. A reduction in average patch FID need not improve every particular image.

| Model | Set | Mean Δ dB | Median | 5th percentile | Higher PSNR | Lower LPIPS | Both | Lose >1 dB | Repeated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H3 High | Axis | +1.185 | +1.159 | +0.272 | 983 | 1000 | 983 | 0 | 0 |
| H3 High | Reserved | +1.018 | +0.996 | +0.402 | 997 | 1000 | 997 | 0 | 0 |
| H3 Medium | Axis | +1.217 | +1.177 | +0.382 | 992 | 999 | 991 | 0 | 0 |
| H3 Medium | Reserved | +1.089 | +1.073 | +0.515 | 1000 | 1000 | 1000 | 0 | 0 |
| H3 Low | Axis | -1.215 | -1.069 | -3.317 | 99 | 5 | 1 | 526 | — |
| H3 Low | Reserved | -0.788 | -0.768 | -1.824 | 118 | 5 | 4 | 350 | — |
| FLUX.2 High | Axis | +0.408 | +0.292 | -0.151 | 875 | 676 | 619 | 2 | 2 |
| FLUX.2 High | Reserved | +0.368 | +0.366 | -0.018 | 936 | 771 | 759 | 0 | 0 |
| FLUX.2 Medium | Axis | +0.198 | +0.104 | -0.397 | 614 | 508 | 387 | 7 | 7 |
| FLUX.2 Medium | Reserved | +0.229 | +0.238 | -0.188 | 808 | 620 | 593 | 0 | 0 |
| FLUX.2 Low | Axis | -6.371 | -6.291 | -9.571 | 0 | 0 | 0 | 1000 | — |
| FLUX.2 Low | Reserved | -5.236 | -5.129 | -7.508 | 0 | 0 | 0 | 1000 | — |

### Axis categories

Each entry gives the mean PSNR change in dB and mean LPIPS change ×1,000. Positive dB and negative LPIPS favor Taiga. Categories come from the original image folders. No subgroup FID was used for model selection.

#### H3

| Category | Images | High | Medium | Low |
|---|---:|---:|---:|---:|
| Animals | 100 | +0.931 / -20.54 | +1.001 / -19.99 | -0.739 / +27.01 |
| Architecture and interiors | 100 | +1.125 / -20.57 | +1.160 / -19.41 | -0.997 / +43.04 |
| Cinematic | 100 | +1.097 / -23.34 | +1.151 / -22.42 | -0.677 / +31.77 |
| Human | 100 | +1.279 / -16.40 | +1.314 / -15.81 | -1.248 / +25.76 |
| Nature and macro | 175 | +0.753 / -21.50 | +0.835 / -20.87 | -0.893 / +37.32 |
| Night and neon | 175 | +1.441 / -18.72 | +1.406 / -17.45 | -1.635 / +42.01 |
| Robotics | 100 | +1.449 / -12.26 | +1.488 / -11.86 | -1.627 / +22.31 |
| Vehicles | 150 | +1.419 / -15.33 | +1.424 / -14.68 | -1.629 / +29.36 |

#### FLUX.2

| Category | Images | High | Medium | Low |
|---|---:|---:|---:|---:|
| Animals | 100 | +0.286 / +0.00 | +0.117 / +0.86 | -5.617 / +52.26 |
| Architecture and interiors | 100 | +0.346 / -0.34 | +0.163 / +0.42 | -6.178 / +67.53 |
| Cinematic | 100 | +0.226 / -0.11 | +0.035 / +0.68 | -5.730 / +62.36 |
| Human | 100 | +0.455 / -1.25 | +0.259 / -0.65 | -6.506 / +44.03 |
| Nature and macro | 175 | +0.311 / +0.11 | +0.152 / +1.06 | -5.462 / +69.38 |
| Night and neon | 175 | +0.432 / -0.91 | +0.137 / -0.13 | -7.165 / +62.66 |
| Robotics | 100 | +0.534 / -1.48 | +0.336 / -1.00 | -6.841 / +34.47 |
| Vehicles | 150 | +0.623 / -1.28 | +0.374 / -0.70 | -7.161 / +46.01 |

### Round 17d results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0200](runs/run_0200.py) | h3 | 0128 | Medium transfer · local base | 2.6210 | 6.177 | 28.87 | 0.38 | 0.828 | 35.927 | 20,176 |
| [0201](runs/run_0201.py) | flux | 0129 | Medium transfer · local base | 0.8785 | 2.225 | 34.26 | 0.51 | 0.927 | 35.473 | 20,232 |
| [0202](runs/run_0202.py) | h3 | 0128 | Medium transfer · frame affine | 2.6219 | 6.282 | 28.78 | 0.56 | 0.830 | 34.487 | 20,576 |
| [0203](runs/run_0203.py) | flux | 0129 | Medium transfer · frame affine | 0.8174 | 2.133 | 34.24 | 0.62 | 0.921 | 34.274 | 20,792 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0200 | 0.192 | 0.824 | 0.989 | 9.0 | 5.07 | 73,306 | 10 | 82.513 |
| 0201 | 0.133 | 0.823 | 1.014 | 9.0 | 5.08 | 73,524 | 10 | 82.802 |
| 0202 | 0.189 | 0.824 | 0.988 | 9.0 | 5.17 | 74,767 | 10 | 82.517 |
| 0203 | 0.145 | 0.822 | 1.013 | 9.0 | 5.22 | 75,570 | 10 | 82.808 |


## 2026-12-24 update · Transferring a one-call Medium decoder

Use the opposite encoder's WiT checkpoint, 0129 for H3 and
0128 for FLUX.2. Fit a 3×3 base, the full-frame conditioning
inputs and the native channels of the RGB head on the same
512 pairs of native training means. For 0202/03, fit an extra
gain and bias for the base from frame statistics. Train all
decoder parameters for 30 minutes of RGB supervision with
a peak rate of 2e−5, 256 warmup steps, seed 36551, the
five-stream mixture and unit noise. Each decoder takes one
fixed-time prediction. The earlier 0032/33 and 0128/29 already
have source-specific initialization and different training
histories. Compare 0200/01 with 0202/03 to measure the effect
of the correction.

Axis v1 1k, all 1,000 native means at 1024². Use raw BF16
optimized CUDA graphs for the learned decoders, original native
stock controls, no HFF, seed 917 and batch-one synchronized
latency on one RTX 5090. Phase measures the RMS of the
stride-16 periodic residual in RGB levels. ΔE00 compares
colors after reducing each image to 32 × 32.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0032 | 15.7 | 1.6799 | 2.7991 | 31.034 | — | — | 0.368 | 22.1529 |
| h3 | 0200 | 20.2 | 2.6187 | 6.1591 | 28.872 | 0.07199 | 0.7601 | 0.155 | 22.8149 |
| h3 | 0202 | 20.6 | 2.6205 | 6.2690 | 28.785 | 0.07280 | 0.8337 | 0.155 | 22.0094 |
| h3 | 0128 | 20.5 | 1.2361 | 2.5898 | 31.053 | 0.04389 | 0.4354 | 0.080 | 22.3927 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0033 | 15.9 | 0.6240 | 1.0968 | 35.802 | — | — | 0.564 | 22.1674 |
| flux | 0201 | 20.2 | 0.8801 | 2.2291 | 34.259 | 0.02351 | 0.7481 | 0.095 | 22.5146 |
| flux | 0203 | 20.8 | 0.8189 | 2.1369 | 34.237 | 0.02290 | 0.8428 | 0.097 | 21.8520 |
| flux | 0129 | 20.5 | 0.4899 | 0.9714 | 36.067 | 0.01476 | 0.4401 | 0.097 | 22.1606 |

Changes are candidate minus reference. Each local patch FID
standard error treats a full image as one observation. A win
counts an image with higher PSNR.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0032 | 0200 | +0.9388 | 0.0641 | -2.161 | 0.028 | 0.0% |
| 0032 | 0202 | +0.9406 | 0.0626 | -2.249 | 0.030 | 0.0% |
| 0128 | 0200 | +1.3825 | 0.0632 | -2.181 | 0.029 | 0.0% |
| 0128 | 0202 | +1.3844 | 0.0615 | -2.268 | 0.031 | 0.0% |
| 0200 | 0202 | +0.0019 | 0.0136 | -0.087 | 0.005 | 19.7% |
| h3_stock | 0200 | +0.1498 | 0.0680 | -0.912 | 0.024 | 9.8% |
| h3_stock | 0202 | +0.1516 | 0.0671 | -0.999 | 0.025 | 8.8% |
| 0033 | 0201 | +0.2561 | 0.0161 | -1.544 | 0.020 | 0.0% |
| 0033 | 0203 | +0.1949 | 0.0133 | -1.566 | 0.023 | 0.0% |
| 0129 | 0201 | +0.3902 | 0.0162 | -1.808 | 0.022 | 0.0% |
| 0129 | 0203 | +0.3290 | 0.0130 | -1.830 | 0.025 | 0.0% |
| 0201 | 0203 | -0.0612 | 0.0081 | -0.022 | 0.014 | 56.5% |
| flux_stock | 0201 | +0.1661 | 0.0213 | -2.307 | 0.031 | 0.5% |
| flux_stock | 0203 | +0.1048 | 0.0185 | -2.329 | 0.032 | 0.3% |

Use matched contrasts to isolate the interventions at a fixed
training clock. This uncertainty excludes changes in training
seed, hyperparameter selection and hardware.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frame correction for one-call Medium transfer | +0.0019 ± 0.0136 | -0.0612 ± 0.0081 | +0.07 ± 0.52 | -6.96 ± 0.84 | -7.02 ± 0.92 | -0.087 ± 0.005 | -0.022 ± 0.014 |

In the next table a win means the candidate has lower error.
LPIPS uses AlexNet, in thousandths. The first and last fifths
of target luminance detail are labeled smooth and textured.
Only pairs with both distance measurements enter this table.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0128 | 0200 | +28.11 ± 0.41 | 0.0% | +0.3247 ± 0.0044 | 0.4% | +13.37 | +41.52 |
| 0128 | 0202 | +28.92 ± 0.42 | 0.0% | +0.3983 ± 0.0058 | 0.2% | +13.94 | +42.87 |
| 0200 | 0202 | +0.81 ± 0.05 | 23.0% | +0.0736 ± 0.0037 | 11.6% | +0.57 | +1.35 |
| h3_stock | 0200 | +10.50 ± 0.32 | 7.5% | +0.0878 ± 0.0060 | 32.6% | +3.96 | +16.10 |
| h3_stock | 0202 | +11.31 ± 0.33 | 6.6% | +0.1613 ± 0.0073 | 21.0% | +4.53 | +17.45 |
| 0129 | 0201 | +8.75 ± 0.13 | 0.0% | +0.3080 ± 0.0048 | 0.7% | +4.90 | +13.26 |
| 0129 | 0203 | +8.14 ± 0.12 | 0.0% | +0.4027 ± 0.0064 | 0.1% | +4.60 | +12.30 |
| 0201 | 0203 | -0.61 ± 0.04 | 74.7% | +0.0947 ± 0.0056 | 25.9% | -0.30 | -0.96 |
| flux_stock | 0201 | +11.04 ± 0.22 | 0.6% | +0.3340 ± 0.0067 | 2.8% | +3.88 | +19.32 |
| flux_stock | 0203 | +10.43 ± 0.21 | 0.7% | +0.4287 ± 0.0079 | 1.0% | +3.58 | +18.36 |

The correction helps FLUX.2 patch FID by 0.0612 ± 0.0081
and improves LPIPS on 747 images. It increases the mean
color error ΔE00 by 0.095 and gives no clear mean PSNR gain.
On H3 the patch FID difference is a tie, while PSNR drops by
0.087 dB and LPIPS increases on 770 images. The earlier gains
on the initial fit do not predict a common improvement after
training. This comparison uses one training seed.

At about 22 ms both transfers give a fast first decoder. Neither
reaches stock in patch FID. All four have lower PSNR on all
1,000 images than their respective 0128/29 counterpart. Use
source-specific translator weights when available. With only a
donor decoder, treat this short RGB stage as an initialization.

### Round 17e results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0204](runs/run_0204.py) | h3 | 0100 | High transfer · frozen base | 3.1260 | 8.066 | 28.13 | 0.53 | 0.830 | 197.968 | 6,888 |
| [0205](runs/run_0205.py) | flux | 0101 | High transfer · frozen base | 2.0506 | 5.665 | 28.61 | 0.85 | 0.836 | 196.258 | 6,920 |
| [0206](runs/run_0206.py) | h3 | 0100 | High transfer · learned base | 3.0481 | 7.711 | 28.26 | 0.46 | 0.835 | 198.842 | 6,848 |
| [0207](runs/run_0207.py) | flux | 0101 | High transfer · learned base | 1.8866 | 5.212 | 28.82 | 0.79 | 0.841 | 211.243 | 6,648 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0204 | 0.270 | 0.785 | 0.999 | 17.7 | 1.73 | 25,449 | 10 | 152.747 |
| 0205 | 0.186 | 0.836 | 1.002 | 17.8 | 1.74 | 25,577 | 10 | 153.028 |
| 0206 | 0.292 | 0.784 | 0.992 | 17.7 | 1.72 | 25,301 | 10 | 152.747 |
| 0207 | 0.185 | 0.855 | 1.002 | 17.8 | 1.67 | 24,601 | 10 | 153.028 |


## 2026-12-24 update · Learning the fitted base of a transferred High decoder

Transfer the same trained Taiga donor as 0196/97 from the
opposite encoder. Start from a fitted 3×3 projection of native
features into the old base, with no extra velocity stage.
Compare freezing this projection to learning it through the
last prediction and the RGB head. Fit on 512 native training
pairs, then adapt for 30 minutes with a peak rate of 2e−5,
seed 18617, 256 warmup steps and the five-stream mixture.
Use four calls, shift 1.25, correction 0.55 and unit noise.
The 0196/97 rows trained for 60 minutes with a peak rate of
6e−6. Runs 0100/01 additionally change donor, calibration
and training schedule.

Axis v1 1k, all 1,000 native means at 1024². Use raw BF16
optimized CUDA graphs for the learned decoders, original native
stock controls, no HFF, seed 917 and batch-one synchronized
latency on one RTX 5090. Phase measures the RMS of the
stride-16 periodic residual in RGB levels. ΔE00 compares
colors after reducing each image to 32 × 32.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0204 | 6.9 | 3.1209 | 8.0537 | 28.135 | 0.08242 | 1.0250 | 0.307 | 125.6454 |
| h3 | 0206 | 6.8 | 3.0427 | 7.6933 | 28.265 | 0.08039 | 0.9544 | 0.356 | 125.0628 |
| h3 | 0196 | 13.7 | 3.5057 | 8.8236 | 27.805 | 0.08707 | 1.0763 | 0.331 | 125.5819 |
| h3 | 0100 | 13.5 | 1.4442 | 3.3504 | 30.448 | — | — | 0.192 | 130.8771 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0205 | 6.9 | 2.0488 | 5.6835 | 28.616 | 0.06908 | 1.1487 | 0.249 | 124.2094 |
| flux | 0207 | 6.6 | 1.8843 | 5.2332 | 28.819 | 0.06507 | 1.1096 | 0.253 | 134.6442 |
| flux | 0197 | 13.3 | 2.3220 | 6.4153 | 28.182 | 0.07508 | 1.2475 | 0.252 | 132.5340 |
| flux | 0101 | 13.6 | 0.4907 | 1.1993 | 36.152 | — | — | 0.035 | 129.2782 |

Changes are candidate minus reference. Each local patch FID
standard error treats a full image as one observation. A win
counts an image with higher PSNR.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0204 | 0206 | -0.0782 | 0.0112 | +0.131 | 0.003 | 98.7% |
| 0196 | 0204 | -0.3848 | 0.0267 | +0.330 | 0.005 | 99.9% |
| 0196 | 0206 | -0.4631 | 0.0287 | +0.460 | 0.007 | 99.8% |
| 0100 | 0204 | +1.6767 | 0.0806 | -2.313 | 0.028 | 0.0% |
| 0100 | 0206 | +1.5985 | 0.0771 | -2.183 | 0.027 | 0.0% |
| h3_stock | 0204 | +0.6520 | 0.0830 | -1.650 | 0.029 | 1.6% |
| h3_stock | 0206 | +0.5738 | 0.0799 | -1.519 | 0.028 | 2.1% |
| 0205 | 0207 | -0.1645 | 0.0137 | +0.203 | 0.004 | 97.5% |
| 0197 | 0205 | -0.2732 | 0.0220 | +0.434 | 0.009 | 99.4% |
| 0197 | 0207 | -0.4377 | 0.0281 | +0.637 | 0.011 | 99.8% |
| 0101 | 0205 | +1.5581 | 0.0656 | -7.536 | 0.055 | 0.0% |
| 0101 | 0207 | +1.3936 | 0.0574 | -7.333 | 0.054 | 0.0% |
| flux_stock | 0205 | +1.3348 | 0.0688 | -7.950 | 0.062 | 0.0% |
| flux_stock | 0207 | +1.1703 | 0.0607 | -7.747 | 0.061 | 0.0% |

Use matched contrasts to isolate the interventions at a fixed
training clock. This uncertainty excludes changes in training
seed, hyperparameter selection and hardware.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Learn the transferred High base during RGB adaptation | -0.0782 ± 0.0112 | -0.1645 ± 0.0137 | -2.51 ± 0.35 | -8.03 ± 0.53 | -5.67 ± 0.59 | +0.131 ± 0.003 | +0.203 ± 0.004 |

In the next table a win means the candidate has lower error.
LPIPS uses AlexNet, in thousandths. The first and last fifths
of target luminance detail are labeled smooth and textured.
Only pairs with both distance measurements enter this table.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0204 | 0206 | -2.04 ± 0.04 | 98.0% | -0.0706 ± 0.0012 | 97.4% | -1.15 | -2.95 |
| 0196 | 0204 | -4.65 ± 0.09 | 99.1% | -0.0513 ± 0.0020 | 91.1% | -2.46 | -6.93 |
| 0196 | 0206 | -6.68 ± 0.11 | 99.7% | -0.1219 ± 0.0022 | 98.2% | -3.60 | -9.88 |
| h3_stock | 0204 | +20.93 ± 0.41 | 0.8% | +0.3527 ± 0.0079 | 5.7% | +9.04 | +32.54 |
| h3_stock | 0206 | +18.90 ± 0.40 | 1.6% | +0.2821 ± 0.0076 | 10.0% | +7.90 | +29.58 |
| 0205 | 0207 | -4.01 ± 0.08 | 99.6% | -0.0391 ± 0.0023 | 73.2% | -1.84 | -6.23 |
| 0197 | 0205 | -6.00 ± 0.10 | 99.7% | -0.0988 ± 0.0037 | 86.1% | -3.04 | -8.61 |
| 0197 | 0207 | -10.01 ± 0.16 | 100.0% | -0.1379 ± 0.0043 | 90.2% | -4.88 | -14.84 |
| flux_stock | 0205 | +56.62 ± 1.14 | 0.1% | +0.7345 ± 0.0106 | 0.0% | +19.63 | +103.59 |
| flux_stock | 0207 | +52.60 ± 1.08 | 0.1% | +0.6955 ± 0.0101 | 0.1% | +17.79 | +97.36 |

Learn the fitted base when transferring a trained High
decoder directly. The change improves patch FID by 2.5% on
H3 and 8.0% on FLUX.2. PSNR improves on 987 and 975 Axis
images, and LPIPS on 980 and 996. The periodic residual of
the H3 reconstruction rises from 0.307 to 0.356 levels.
These are single training runs per setting.

The 30-minute schedule at the higher rate also beats the
previous 60-minute run at the lower rate with the base held
frozen. Both factors changed. Even with a learned base the
result still trails stock and the transfer route through
0098/99. To isolate the extra velocity stage, the next test
compares the same calibrated translator before and after its
minute-30 snapshot at each of two fixed RGB rates.

## Round 17f · Adding a short velocity stage to an identical fit

The decoder donor in 0196/97 and 0204–07 changed both the
predictor and the coordinates of the starting fit. To separate
the effects, start here with exactly the same calibrated
opposite-space base translator and pretrained Ay High readout as
0098/99. The 512 paired training frames and residual scaling
include the clean Ay posterior mean. Both routes use that fit.
The first two pairs go directly to RGB. The other two start
from the raw minute-30 snapshot of 0098/99, halfway through a
one-hour velocity schedule at peak 8e−5. The latter two
therefore include 30 extra GPU minutes. CPU checks confirmed
bit-identical initial parameters to the corresponding fit or
snapshot, the same frozen maps and the gradient path on a
rectangular crop. All eight launcher preflights passed.

| Runs | Earlier velocity minutes | RGB minutes | Peak RGB LR |
|---|---:|---:|---:|
| 0208/09 | 0 | 30 | 6e−6 |
| 0210/11 | 0 | 30 | 2e−5 |
| 0212/13 | 30 | 30 | 6e−6 |
| 0214/15 | 30 | 30 | 2e−5 |

Keep the 0100/01 five-stream RGB mixture, seed 18617, crop
rules, optimizer, losses, batch 8 and warmup 256. Train only
the final call and shared predictor through that call, plus the
RGB readout. Keep the native encoders and 3×3 base frozen. All
four-call settings match 0100/01, with unit noise, shift 1.25
and correction 0.55. Evaluate raw BF16 with no HFF on Axis v1
1k, 1024², seed 917. The six deployment choices remain fixed.

## 2026-12-24 update · Partial windows and deployed models at 4K and 8K

At 4K the tiled Medium decoders improve PSNR over native by
0.471 ± 0.084 dB on H3 and 0.193 ± 0.067 dB on FLUX.2. Both
gains are smaller than at 1024² on Axis. The populations and
sizes differ. The comparison uses 16 matched photographs.
The largest mean absolute deviation of any of the six tiled
outputs from its full-frame control is 0.1911 levels. The
average movement of the residual across internal joins is
within 0.003 levels of the mean over all horizontal and
vertical neighbors.

**CPU state is the bounded-memory option.** Keep the image,
coarse features and sampler on the host in addition to the
wide transformer grids. For the tested landscape pair this
keeps GPU allocation unchanged to 0.1 MiB between 4K and 8K.
The earlier method that moves just the wide features to
host RAM still needs space for the remaining full-frame
state on the GPU. The two timing tests differ in workload
and number of repeats. The 8K mosaic tests allocation and
throughput. It has no known reference image.

At sizes divisible by 16 but not 64, keep a partial final
attention window. The [runtime](../../src/stdev/pipelines/taiga/partial.py)
masks invalid keys, returns only valid queries and stops
each depthwise convolution at the real image boundary. This
replaces replication in the deployed models. All six packages
retain the same weights. Both 1024² benchmark sets and the
72 original generator samples have no partial windows.

For eight 1056² photographs, H3 Medium's excess bottom-strip
error falls from 6.42 to −0.06 levels, FLUX.2 Medium's from
3.99 to 0.03. The reference is real RGB. Agreement with stock
also improves at the bottom of the eight new generator draws.
H3 Medium retains 2.21 levels of excess bottom disagreement
there, compared to 9.32 with replication. Either decoder can
differ from an ideal result. The full-frame and tile controls
share the same edge treatment.

### Large images with 512-pixel tile centers

All large-frame measurements below use the current runtime. High and Medium mask the final partial attention windows. Low has no such windows.

The 4K test uses 16 real images in two orientations. Error is the mean absolute difference from a full-frame decode with identical noise, in 8-bit levels before clipping. Edge error compares the change in that difference across tile boundaries with adjacent-pixel differences across the full image.

The 8K stress test assembles four 4K latent maps. The 8K time and memory refer to whichever orientation used more memory. Peak allocated GPU memory includes weights and input. Extra memory excludes them. CPU output and host buffers are outside these counts.

| Decoder | 4K s | Peak MiB | Extra MiB | Error | Edge / all | 8K s | Peak MiB | Extra MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image High | 1.181 | 685 | 349 | 0.1911 | 0.2445 / 0.2465 | 4.774 | 904 | 560 |
| MiniMax-H3-Image Medium | 0.432 | 390 | 196 | 0.1537 | 0.2008 / 0.1986 | 1.679 | 937 | 734 |
| MiniMax-H3-Image Low | 0.049 | 78 | 41 | 0.0099 | 0.0164 / 0.0162 | 0.178 | 210 | 164 |
| FLUX.2 High | 4.090 | 1465 | 349 | 0.0974 | 0.1421 / 0.1437 | 16.290 | 2239 | 1076 |
| FLUX.2 Medium | 1.443 | 698 | 349 | 0.1251 | 0.1740 / 0.1761 | 5.768 | 997 | 601 |
| FLUX.2 Low | 0.042 | 96 | 48 | 0.0001 | 0.0003 / 0.0002 | 0.201 | 286 | 190 |

### Reconstruction on the 16 real 4K photographs

Compare tiled Taiga with native H3 tiles and full-frame FLUX.2 on the same clean posterior means. Average PSNR per photograph after clipping and before byte rounding. Use BF16, no HFF, and seed 917 plus the photo index for stochastic Taiga. Uncertainty is the paired standard error over these 16 photos.

| Decoder | Stock dB | Taiga dB | Δ dB ± SE | Higher PSNR |
|---|---:|---:|---:|---:|
| MiniMax-H3-Image High | 30.153 | 30.572 | +0.419 ± 0.090 | 14/16 |
| MiniMax-H3-Image Medium | 30.153 | 30.624 | +0.471 ± 0.084 | 15/16 |
| MiniMax-H3-Image Low | 30.153 | 29.465 | -0.688 ± 0.107 | 0/16 |
| FLUX.2 High | 36.394 | 36.663 | +0.269 ± 0.073 | 14/16 |
| FLUX.2 Medium | 36.394 | 36.587 | +0.193 ± 0.067 | 12/16 |
| FLUX.2 Low | 36.394 | 31.715 | -4.679 ± 0.441 | 0/16 |

### Keep the image and sampler state in CPU RAM

These measurements use the same weights, one 4K landscape photograph and an 8K mosaic. Peak memory includes the model. Extra memory counts additional GPU allocations during the call. The input and assembled output live on CPU. As in the tiled test above, the stochastic models use pinned host buffers and groups of two blocks. Prepare matched texture noise before timing. Warm up once, then take the median time and highest memory usage over two calls. Error is measured against the matching full-frame 4K reconstruction.

| Model | 4K s | Peak MiB | Extra MiB | 4K MAE | 4K max | 8K s | Peak MiB | Extra MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image High | 1.433 | 673.7 | 341.3 | 0.1964 | 13.95 | 6.030 | 673.7 | 341.3 |
| MiniMax-H3-Image Medium | 0.633 | 357.6 | 165.9 | 0.1492 | 5.10 | 2.759 | 357.6 | 165.9 |
| MiniMax-H3-Image Low | 0.052 | 42.5 | 8.6 | 0.0103 | 1.49 | 0.222 | 42.5 | 8.6 |
| FLUX.2 High | 4.474 | 1441.4 | 341.3 | 0.1008 | 6.97 | 18.820 | 1441.4 | 341.3 |
| FLUX.2 Medium | 1.768 | 674.3 | 341.3 | 0.1279 | 10.15 | 7.395 | 674.3 | 341.3 |
| FLUX.2 Low | 0.048 | 40.5 | 7.7 | 0.0001 | 1.00 | 0.181 | 40.5 | 7.7 |

## 2026-12-24 update · Where full and tiled generated samples differ

**Klein.** Across the nine inputs, all three efforts and three
tile configurations, the largest single-channel difference is
15.735 levels on the textile. The largest 16² absolute mean
difference over all these comparisons is 0.959 levels.

**H3.** On High with 512-pixel centers, 590 of 16,977,920 pixels
change by more than 16 levels in any channel. At 384 pixels the
count rises to 675. The peak occurs at the same coordinate
(523, 1148) on a fine thread in both cases. The closest join is
11 pixels away at 512 and three pixels away at 384. In a close
visual inspection I could see an isolated change in the check
pattern, with no continuous line along the join. On the amplified
residual, scattered points follow the fine texture. With host
state, the largest change moves to fog, 148 pixels from a join.

The affected pixel rate is higher close to the join in some
H3 High tests. Join location is also associated with image
content. The mean error close to the join falls just below the
interior mean with 384-pixel cores. Neither aggregate proves that
the implementation is perfectly seam-free. Keep the peak checks
as well as the average. For H3 Medium the largest block error is
2.343 levels and the single-channel peak reaches 24.467.

[Reproduce the comparison](../../scripts/analysis/ar12_taiga/generated_tiles.py)
and open `tile_crops.html` alongside the dashboard. Select any
of the 162 comparisons, show the peak and check both internal
tile joins. The diagnostic residual is amplified eightfold.


## 2026-12-24 update · What changed in the difficult cases

I reviewed all seven persistent FLUX.2 Medium losses alongside
the original, native and High crops at the worst 32² region for
the increase in Medium error. The shapes of the door panels,
masonry, window frame and drone remain recognizable. The purple
body panel of the car and the blurred color transition behind
the flower show changes in tone. Six of seven Medium outputs
still exceed 40 dB. The single vehicle image at 35.37 dB
accounts for almost half of the excess MSE across the seven.

The mean squared error calculation below attributes 98.5% of
this excess to the changes in block-mean errors. Just under
40% is accounted for by image-wide means. Matching global color
alone cannot account for the full difference. Two FLUX.2 High
losses are on the same spray and flower images. Neither H3
model had a repeated drop over 1 dB. The other difficult cases
include H3 leaves and cracked soil where fine features move,
even when the coarse pattern looks similar. The FLUX.2 circuit
board also shows local changes to individual tracks.

The [case selection and crop code](../../scripts/analysis/ar12_taiga/reconstruction_cases.py)
checks each newly decoded native PSNR and stored Taiga result
against its earlier seed-917 score. The [breakdown](../../scripts/analysis/ar12_taiga/reliability.py)
uses those saved measurements and the independent two-size
study below. In the latter, High and Medium both improve all
twelve H3 reconstructions. FLUX.2 Medium improves two of six
at 1 MP and five at 4 MP. On the backlit human_046 at 816 ×
1232 it rises from 40.33 to 43.00 dB against 42.47 for stock.
At 1632 × 2448 the corresponding values are 42.01, 44.14
and 42.88. Thin red light trails are still visibly softer
in Low on night&neon_051. These intentionally difficult
examples are separate from the standard 1024² evaluation.

The [generator tables](../../reports/vaes/taiga_generated.md)
and [per-image report](../../reports/vaes/taiga_context.md)
give the complete measurements. The visual checks used the
frozen selection. Next, move the textile peak farther from
tile joins and change arithmetic precision. Check whether
the seven PSNR regressions reflect a broader issue.

## Round 17g · Equal training budgets for transfer

The two-by-two comparison in 17f estimates the value of adding 30
minutes of velocity training at fixed RGB time. To check fixed total
compute too, replay the 30-minute and final 60-minute raw checkpoints
of 0098/99 with their original Ay High RGB decoder. The first of
these is also the initialization of 0212–15. All models start from
the same paired calibration and retain the same native-to-base
projection. Each row uses the frozen H3 or FLUX.2 encoder.
Compare four corrected evaluations at shift 1.25, correction 0.55
and noise 1 with optimized BF16 graphs and seed 917, no HFF, Axis
v1 1k at 1024². The selection remains fixed.

| Earlier velocity | Additional training | H3 run | FLUX.2 run |
|---|---|---|---|
| None | 30 min velocity, original Ay readout | 0098 at minute 30 | 0099 at minute 30 |
| None | 30 min RGB, peak 6e−6 or 2e−5 | 0208 or 0210 | 0209 or 0211 |
| 30 min | 30 min velocity, original Ay readout | 0098 final | 0099 final |
| 30 min | 30 min RGB, peak 6e−6 or 2e−5 | 0212 or 0214 | 0213 or 0215 |

The first 30 minutes of the velocity schedule do not include the
second half's learning rate decay. The 30-minute RGB schedule has
its own decay. The velocity and RGB objectives admit different
crop sizes and throughput. This comparison estimates the effect
of choosing one of the two recipes at the same scheduled GPU time.
It cannot isolate the loss independently of the batch and optimizer.
No further training runs are required.

### Additional verification after the transfer benchmarks

1. Use the exact saved High and Medium RGB at seed 917 in both
   sets. Recreate the stock RGB in the original batches. Check
   the PSNR of every image against the archived scores. Split MSE
   into frame means, variance of 32² block means, 4² block means
   within each 32² region and variance within 4². Use the same
   input ordering as for the texture fifths. The seven selected
   losses motivate the test. Treat Axis as exploratory.
2. On each generator's textile and additional line drawing, use
   the output of the same full-frame decoder as the control for
   each precision. Move the join with a 768-pixel core. Keep
   the originally reported 512-pixel peak location as an anchor.
   Repeat with standard BF16, FP16 and FP32. The latter two modes
   cast the deployed BF16 tensors before running. Disable TF32.
   The physical outer boundary stays masked. A crop preflight on
   CPU is separate from the measurements.

### Round 17f results

Full Axis v1 1k at 1024². Raw BF16, seed 917, no HFF.
Use the sampler and training settings above.

| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0208](runs/run_0208.py) | h3 | 0100 | No velocity · RGB 6e-06 | 4.6908 | 11.153 | 27.26 | 0.93 | 0.816 | 206.553 | 6,736 |
| [0209](runs/run_0209.py) | flux | 0101 | No velocity · RGB 6e-06 | 1.4735 | 5.427 | 31.33 | 1.29 | 0.915 | 204.221 | 6,768 |
| [0210](runs/run_0210.py) | h3 | 0208 | No velocity · RGB 2e-05 | 3.2575 | 7.953 | 28.19 | 0.54 | 0.825 | 195.809 | 6,928 |
| [0211](runs/run_0211.py) | flux | 0209 | No velocity · RGB 2e-05 | 1.0731 | 3.475 | 33.29 | 0.71 | 0.931 | 196.267 | 6,992 |
| [0212](runs/run_0212.py) | h3 | 0208 | 30 min velocity · RGB 6e-06 | 1.5728 | 3.706 | 30.18 | 0.39 | 0.871 | 198.051 | 6,880 |
| [0213](runs/run_0213.py) | flux | 0209 | 30 min velocity · RGB 6e-06 | 0.5533 | 1.451 | 35.77 | 0.51 | 0.947 | 196.315 | 6,904 |
| [0214](runs/run_0214.py) | h3 | 0210 | 30 min velocity · RGB 2e-05 | 1.5396 | 3.654 | 30.29 | 0.39 | 0.866 | 198.911 | 6,840 |
| [0215](runs/run_0215.py) | flux | 0211 | 30 min velocity · RGB 2e-05 | 0.5303 | 1.383 | 35.96 | 0.49 | 0.946 | 210.805 | 6,640 |

On the 12 fixed Axis images, measure phase RMS and high-frequency
RMS in flat regions in 0–255 levels. Boundary is relative gradient
strength at a period of 16 pixels. The remaining columns use the
complete training record, including all repeated draws.

| Run | Phase | Flat noise | Boundary | Peak GiB | Megapixels/s | Samples | Shapes | Parameters M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0208 | 0.268 | 0.803 | 1.005 | 17.7 | 1.69 | 24,926 | 10 | 152.747 |
| 0209 | 0.131 | 0.876 | 1.001 | 17.8 | 1.70 | 25,044 | 10 | 153.028 |
| 0210 | 0.258 | 0.816 | 0.990 | 17.7 | 1.74 | 25,600 | 10 | 152.747 |
| 0211 | 0.096 | 0.873 | 1.003 | 17.8 | 1.76 | 25,833 | 10 | 153.028 |
| 0212 | 0.149 | 0.817 | 0.995 | 17.7 | 1.73 | 25,423 | 10 | 152.747 |
| 0213 | 0.042 | 0.802 | 0.996 | 17.8 | 1.74 | 25,514 | 10 | 153.028 |
| 0214 | 0.160 | 0.823 | 0.990 | 17.7 | 1.72 | 25,284 | 10 | 152.747 |
| 0215 | 0.040 | 0.810 | 1.000 | 17.8 | 1.67 | 24,569 | 10 | 153.028 |


## 2026-12-24 update · Adapting the same predictor with and without velocity training

Use the same calibrated Steppe translator from the opposite
source. For H3 use the FLUX.2 donor. For FLUX.2 use the H3
donor. Fit the same base on 512 paired training examples and
keep it fixed. Start from that predictor or from the raw
minute-30 checkpoint of its velocity training at peak 8e−5.
Train the last prediction and the Ay High RGB decoder for
30 minutes at either 6e−6 or 2e−5 peak. Use four corrected
calls at shift 1.25, correction 0.55, noise 1. The matched
arms are 0208–0215. The other rows give earlier transfer
controls. 0100/01 used an hour each of velocity and RGB
training. The update count covers just the current stage.

Axis v1 1k, all 1,000 native means at 1024². Use raw BF16
optimized CUDA graphs for the learned decoders, original native
stock controls, no HFF, seed 917 and batch-one synchronized
latency on one RTX 5090. Phase measures the RMS of the
stride-16 periodic residual in RGB levels. ΔE00 compares
colors after reducing each image to 32 × 32.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0208 | 6.7 | 4.6836 | 11.1873 | 27.259 | 0.10107 | 1.2905 | 0.369 | 130.6708 |
| h3 | 0212 | 6.9 | 1.5689 | 3.7245 | 30.178 | 0.05345 | 0.6909 | 0.191 | 125.8091 |
| h3 | 0210 | 6.9 | 3.2562 | 7.9321 | 28.189 | 0.08288 | 0.9808 | 0.308 | 124.3790 |
| h3 | 0214 | 6.8 | 1.5397 | 3.6784 | 30.296 | 0.05231 | 0.6765 | 0.222 | 125.9635 |
| h3 | 0100 | 13.5 | 1.4442 | 3.3504 | 30.448 | — | — | 0.192 | 130.8771 |
| h3 | 0196 | 13.7 | 3.5057 | 8.8236 | 27.805 | 0.08707 | 1.0763 | 0.331 | 125.5819 |
| h3 | 0204 | 6.9 | 3.1209 | 8.0537 | 28.135 | 0.08242 | 1.0250 | 0.307 | 125.6454 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0209 | 6.8 | 1.4727 | 5.4448 | 31.331 | 0.04266 | 1.4885 | 0.121 | 129.4567 |
| flux | 0213 | 6.9 | 0.5548 | 1.4518 | 35.772 | 0.01605 | 0.7074 | 0.037 | 124.5441 |
| flux | 0211 | 7.0 | 1.0717 | 3.4848 | 33.290 | 0.03024 | 1.0476 | 0.086 | 124.6510 |
| flux | 0215 | 6.6 | 0.5312 | 1.3831 | 35.960 | 0.01555 | 0.6715 | 0.035 | 134.3887 |
| flux | 0101 | 13.6 | 0.4907 | 1.1993 | 36.152 | — | — | 0.035 | 129.2782 |
| flux | 0197 | 13.3 | 2.3220 | 6.4153 | 28.182 | 0.07508 | 1.2475 | 0.252 | 132.5340 |
| flux | 0205 | 6.9 | 2.0488 | 5.6835 | 28.616 | 0.06908 | 1.1487 | 0.249 | 124.2094 |

Changes are candidate minus reference. Each local patch FID
standard error treats a full image as one observation. A win
counts an image with higher PSNR.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0208 | 0212 | -3.1147 | 0.1267 | +2.920 | 0.037 | 100.0% |
| 0210 | 0214 | -1.7165 | 0.0858 | +2.107 | 0.025 | 100.0% |
| 0208 | 0210 | -1.4274 | 0.0715 | +0.930 | 0.014 | 100.0% |
| 0212 | 0214 | -0.0292 | 0.0107 | +0.118 | 0.002 | 98.7% |
| 0100 | 0212 | +0.1248 | 0.0116 | -0.270 | 0.004 | 1.1% |
| 0100 | 0214 | +0.0955 | 0.0111 | -0.152 | 0.004 | 4.3% |
| 0196 | 0208 | +1.1779 | 0.0697 | -0.546 | 0.012 | 0.9% |
| 0196 | 0210 | -0.2496 | 0.0360 | +0.384 | 0.005 | 99.3% |
| 0196 | 0212 | -1.9368 | 0.0888 | +2.373 | 0.028 | 100.0% |
| 0196 | 0214 | -1.9660 | 0.0897 | +2.491 | 0.029 | 100.0% |
| 0204 | 0210 | +0.1353 | 0.0293 | +0.054 | 0.004 | 78.6% |
| h3_stock | 0208 | +2.2147 | 0.1274 | -2.526 | 0.039 | 0.7% |
| h3_stock | 0210 | +0.7873 | 0.0906 | -1.596 | 0.029 | 2.0% |
| h3_stock | 0212 | -0.9000 | 0.0481 | +0.394 | 0.014 | 83.4% |
| h3_stock | 0214 | -0.9292 | 0.0486 | +0.511 | 0.014 | 89.0% |
| 0209 | 0213 | -0.9178 | 0.0470 | +4.441 | 0.044 | 100.0% |
| 0211 | 0215 | -0.5405 | 0.0261 | +2.669 | 0.028 | 100.0% |
| 0209 | 0211 | -0.4009 | 0.0263 | +1.960 | 0.026 | 100.0% |
| 0213 | 0215 | -0.0236 | 0.0030 | +0.188 | 0.005 | 96.9% |
| 0101 | 0213 | +0.0641 | 0.0040 | -0.380 | 0.009 | 0.5% |
| 0101 | 0215 | +0.0405 | 0.0032 | -0.193 | 0.007 | 8.7% |
| 0197 | 0209 | -0.8494 | 0.0589 | +3.149 | 0.052 | 95.1% |
| 0197 | 0211 | -1.2503 | 0.0627 | +5.109 | 0.045 | 100.0% |
| 0197 | 0213 | -1.7672 | 0.0735 | +7.590 | 0.055 | 100.0% |
| 0197 | 0215 | -1.7908 | 0.0738 | +7.778 | 0.055 | 100.0% |
| 0205 | 0211 | -0.9771 | 0.0561 | +4.674 | 0.048 | 99.7% |
| flux_stock | 0209 | +0.7586 | 0.0533 | -5.235 | 0.055 | 0.0% |
| flux_stock | 0211 | +0.3577 | 0.0335 | -3.275 | 0.038 | 0.1% |
| flux_stock | 0213 | -0.1592 | 0.0147 | -0.794 | 0.021 | 6.9% |
| flux_stock | 0215 | -0.1828 | 0.0143 | -0.606 | 0.019 | 11.5% |

Use matched contrasts to isolate the interventions at a fixed
training clock. This uncertainty excludes changes in training
seed, hyperparameter selection and hardware.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB rate 2e−5 instead of 6e−6 in High transfer | -0.7283 ± 0.0358 | -0.2123 ± 0.0132 | -17.40 ± 0.64 | -16.52 ± 0.57 | +1.06 ± 1.02 | +0.524 ± 0.007 | +1.074 ± 0.014 |
| 30 additional minutes of velocity training in High transfer | -2.4156 ± 0.1018 | -0.7292 ± 0.0356 | -60.20 ± 0.96 | -56.79 ± 0.89 | +8.58 ± 3.05 | +2.513 ± 0.031 | +3.555 ± 0.035 |
| RGB rate × velocity stage | +1.3982 ± 0.0731 | +0.3773 ± 0.0266 | +41.16 ± 2.46 | +31.57 ± 1.97 | -6.79 ± 2.02 | -0.812 ± 0.014 | -1.772 ± 0.025 |

In the next table a win means the candidate has lower error.
LPIPS uses AlexNet, in thousandths. The first and last fifths
of target luminance detail are labeled smooth and textured.
Only pairs with both distance measurements enter this table.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0208 | 0212 | -47.62 ± 0.63 | 99.8% | -0.5996 ± 0.0072 | 99.9% | -25.09 | -68.56 |
| 0210 | 0214 | -30.57 ± 0.46 | 100.0% | -0.3042 ± 0.0043 | 99.5% | -14.21 | -46.62 |
| 0208 | 0210 | -18.19 ± 0.23 | 99.8% | -0.3097 ± 0.0043 | 99.7% | -11.22 | -23.93 |
| 0212 | 0214 | -1.14 ± 0.04 | 93.1% | -0.0144 ± 0.0013 | 74.1% | -0.34 | -2.00 |
| 0196 | 0208 | +14.00 ± 0.19 | 0.2% | +0.2142 ± 0.0047 | 3.5% | +8.76 | +18.31 |
| 0196 | 0210 | -4.18 ± 0.11 | 96.4% | -0.0955 ± 0.0027 | 91.1% | -2.46 | -5.62 |
| 0196 | 0212 | -33.62 ± 0.49 | 99.8% | -0.3854 ± 0.0051 | 99.7% | -16.32 | -50.25 |
| 0196 | 0214 | -34.76 ± 0.50 | 100.0% | -0.3997 ± 0.0052 | 99.3% | -16.67 | -52.24 |
| 0204 | 0210 | +0.46 ± 0.08 | 45.9% | -0.0442 ± 0.0024 | 78.7% | -0.00 | +1.31 |
| h3_stock | 0208 | +39.58 ± 0.60 | 0.0% | +0.6182 ± 0.0100 | 1.6% | +20.26 | +57.78 |
| h3_stock | 0210 | +21.40 ± 0.43 | 0.5% | +0.3085 ± 0.0077 | 8.3% | +9.04 | +33.84 |
| h3_stock | 0212 | -8.04 ± 0.21 | 95.8% | +0.0186 ± 0.0058 | 48.8% | -4.82 | -10.78 |
| h3_stock | 0214 | -9.18 ± 0.22 | 96.9% | +0.0042 ± 0.0059 | 51.8% | -5.17 | -12.78 |
| 0209 | 0213 | -26.61 ± 0.45 | 100.0% | -0.7810 ± 0.0120 | 99.8% | -13.91 | -41.99 |
| 0211 | 0215 | -14.69 ± 0.27 | 100.0% | -0.3760 ± 0.0074 | 98.4% | -7.38 | -24.29 |
| 0209 | 0211 | -12.43 ± 0.21 | 99.9% | -0.4409 ± 0.0079 | 99.1% | -6.75 | -18.58 |
| 0213 | 0215 | -0.50 ± 0.01 | 93.8% | -0.0359 ± 0.0015 | 82.7% | -0.23 | -0.89 |
| 0197 | 0209 | -32.42 ± 0.75 | 99.0% | +0.2410 ± 0.0088 | 11.7% | -8.66 | -62.53 |
| 0197 | 0211 | -44.85 ± 0.88 | 100.0% | -0.1999 ± 0.0060 | 90.1% | -15.42 | -81.11 |
| 0197 | 0213 | -59.03 ± 1.11 | 100.0% | -0.5401 ± 0.0086 | 99.5% | -22.57 | -104.52 |
| 0197 | 0215 | -59.53 ± 1.12 | 100.0% | -0.5760 ± 0.0086 | 99.8% | -22.80 | -105.41 |
| 0205 | 0211 | -38.85 ± 0.82 | 99.9% | -0.1011 ± 0.0060 | 75.0% | -12.38 | -72.50 |
| flux_stock | 0209 | +30.20 ± 0.54 | 0.1% | +1.0743 ± 0.0141 | 0.0% | +14.01 | +49.68 |
| flux_stock | 0211 | +17.77 ± 0.36 | 0.3% | +0.6334 ± 0.0098 | 0.3% | +7.25 | +31.09 |
| flux_stock | 0213 | +3.58 ± 0.11 | 13.4% | +0.2933 ± 0.0062 | 4.7% | +0.10 | +7.68 |
| flux_stock | 0215 | +3.08 ± 0.10 | 16.7% | +0.2574 ± 0.0061 | 5.6% | -0.13 | +6.80 |

At each RGB learning rate, the extra velocity stage improved
PSNR on **every single image** for both sources. At 2e−5 it
also reduced LPIPS on all 1,000 images in each space, and
improved ΔE00 on 995 H3 and 984 FLUX.2 cases. Patch FID fell
from 3.2562 to 1.5397 on H3 and from 1.0717 to 0.5312 on FLUX.2.
The mean improvements over the two RGB rates were larger
than the effects of changing the rate alone.

The higher RGB rate helped most when there was no earlier
velocity training. With the earlier stage, the gain in patch
FID shrank to 0.0292 on H3 and 0.0236 on FLUX.2. The smaller
gain was accompanied by better LPIPS on 931 and 938 images.
Use 2e−5 as a starting rate for a short adaptation from this
donor. This result does not set the rate for long refinement
from a native predictor.

0214 and 0215 beat the original native controls on patch FID
but still trail the two-hour 0100 and 0101 models by 0.0955
and 0.0405. On FLUX.2, 0215 also trails native PSNR by 0.606 dB
and raises LPIPS by 0.00308. Retain per-image checks when
using the shorter transfer schedule. The next comparison
holds total training time fixed.

### Round 17g results

## 2026-12-24 update · Transfer with equal training budgets

Compare the same fitted Steppe predictor, context and fixed
native-to-base mapping. The 0098/99 checkpoints have only
received velocity supervision and use the original Ay High
renderer. Their half-hour snapshots are also the starting
point of 0212–15. At 30 minutes compare against 0208–11,
which start directly from calibration and train on images.
At 60 minutes compare against 0212–15, which change to RGB
at the halfway mark. The second stage resets the optimizer.
The update counts show the current stage only. The velocity
snapshot at minute 30 precedes the end of its schedule, while
each 30-minute RGB stage includes its decay. This matches GPU
time for the recipes. It leaves differences in the batch,
crop sizes and optimization schedules.

Axis v1 1k, 1,000 clean 1024² native means, seed 917, no HFF.
Use raw optimized BF16 CUDA graphs at four corrected calls,
shift 1.25, correction 0.55, noise 1. Measure synchronized
batch-one latency on an RTX 5090. Use the original eager
native reference. Phase is RMS bias on the encoder grid
in 8-bit levels. ΔE00 uses colors on a 32 × 32 grid.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0098 30m | 21.9 | 2.4131 | 5.1750 | 28.720 | 0.06728 | 0.9244 | 0.227 | 128.5747 |
| h3 | 0098 | 43.6 | 2.0840 | 4.4482 | 29.207 | 0.06077 | 0.7741 | 0.127 | 123.2133 |
| h3 | 0208 | 6.7 | 4.6836 | 11.1873 | 27.259 | 0.10107 | 1.2905 | 0.369 | 130.6708 |
| h3 | 0210 | 6.9 | 3.2562 | 7.9321 | 28.189 | 0.08288 | 0.9808 | 0.308 | 124.3790 |
| h3 | 0212 | 6.9 | 1.5689 | 3.7245 | 30.178 | 0.05345 | 0.6909 | 0.191 | 125.8091 |
| h3 | 0214 | 6.8 | 1.5397 | 3.6784 | 30.296 | 0.05231 | 0.6765 | 0.222 | 125.9635 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0099 30m | 21.0 | 0.7320 | 2.1902 | 34.181 | 0.02050 | 1.0695 | 0.122 | 127.0425 |
| flux | 0099 | 41.8 | 0.6358 | 1.6323 | 35.111 | 0.01803 | 0.7582 | 0.061 | 123.3382 |
| flux | 0209 | 6.8 | 1.4727 | 5.4448 | 31.331 | 0.04266 | 1.4885 | 0.121 | 129.4567 |
| flux | 0211 | 7.0 | 1.0717 | 3.4848 | 33.290 | 0.03024 | 1.0476 | 0.086 | 124.6510 |
| flux | 0213 | 6.9 | 0.5548 | 1.4518 | 35.772 | 0.01605 | 0.7074 | 0.037 | 124.5441 |
| flux | 0215 | 6.6 | 0.5312 | 1.3831 | 35.960 | 0.01555 | 0.6715 | 0.035 | 134.3887 |

Changes are candidate minus reference. Each local patch FID
standard error treats a full image as one observation. A win
counts an image with higher PSNR.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| h3_stock | 0098 30m | -0.0558 | 0.0569 | -1.064 | 0.016 | 1.5% |
| h3_stock | 0098 | -0.3849 | 0.0545 | -0.578 | 0.014 | 6.8% |
| 0098 30m | 0098 | -0.3291 | 0.0254 | +0.486 | 0.008 | 98.7% |
| 0098 30m | 0208 | +2.2705 | 0.1145 | -1.462 | 0.032 | 3.2% |
| 0098 30m | 0210 | +0.8431 | 0.0747 | -0.532 | 0.020 | 21.6% |
| 0098 | 0212 | -0.5151 | 0.0286 | +0.971 | 0.007 | 99.9% |
| 0098 | 0214 | -0.5443 | 0.0303 | +1.089 | 0.008 | 99.9% |
| flux_stock | 0099 30m | +0.0180 | 0.0184 | -2.384 | 0.034 | 0.1% |
| flux_stock | 0099 | -0.0782 | 0.0158 | -1.455 | 0.021 | 1.9% |
| 0099 30m | 0099 | -0.0962 | 0.0071 | +0.929 | 0.025 | 99.1% |
| 0099 30m | 0209 | +0.7406 | 0.0470 | -2.851 | 0.036 | 0.6% |
| 0099 30m | 0211 | +0.3397 | 0.0255 | -0.891 | 0.027 | 9.1% |
| 0099 | 0213 | -0.0810 | 0.0061 | +0.661 | 0.008 | 98.1% |
| 0099 | 0215 | -0.1046 | 0.0068 | +0.849 | 0.009 | 98.9% |

Use matched contrasts to isolate the interventions at a fixed
training clock. This uncertainty excludes changes in training
seed, hyperparameter selection and hardware.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 30 minutes of velocity vs 30 minutes of RGB at 6e−6 | +2.2705 ± 0.1145 | +0.7406 ± 0.0470 | +94.09 ± 4.56 | +101.18 ± 5.29 | +3.65 ± 3.42 | -1.462 ± 0.032 | -2.851 ± 0.036 |
| 30 minutes of velocity vs 30 minutes of RGB at 2e−5 | +0.8431 ± 0.0747 | +0.3397 ± 0.0255 | +34.94 ± 3.06 | +46.41 ± 3.02 | +8.50 ± 3.16 | -0.532 ± 0.020 | -0.891 ± 0.027 |
| 60 minutes of velocity vs switching to RGB at 6e−6 halfway | -0.5151 ± 0.0286 | -0.0810 ± 0.0061 | -24.72 ± 1.16 | -12.74 ± 0.92 | +15.90 ± 1.77 | +0.971 ± 0.007 | +0.661 ± 0.008 |
| 60 minutes of velocity vs switching to RGB at 2e−5 halfway | -0.5443 ± 0.0303 | -0.1046 ± 0.0068 | -26.12 ± 1.20 | -16.45 ± 1.03 | +13.08 ± 1.87 | +1.089 ± 0.008 | +0.849 ± 0.009 |

In the next table a win means the candidate has lower error.
LPIPS uses AlexNet, in thousandths. The first and last fifths
of target luminance detail are labeled smooth and textured.
Only pairs with both distance measurements enter this table.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| h3_stock | 0098 30m | +5.79 ± 0.23 | 16.3% | +0.2521 ± 0.0060 | 7.6% | +1.13 | +10.12 |
| h3_stock | 0098 | -0.72 ± 0.17 | 57.7% | +0.1018 ± 0.0050 | 24.5% | -1.91 | +0.21 |
| 0098 30m | 0098 | -6.51 ± 0.12 | 99.4% | -0.1503 ± 0.0025 | 99.5% | -3.05 | -9.91 |
| 0098 30m | 0208 | +33.79 ± 0.45 | 0.1% | +0.3661 ± 0.0070 | 1.4% | +19.13 | +47.66 |
| 0098 30m | 0210 | +15.60 ± 0.28 | 0.4% | +0.0564 ± 0.0047 | 33.4% | +7.91 | +23.72 |
| 0098 | 0212 | -7.32 ± 0.15 | 98.4% | -0.0832 ± 0.0033 | 87.2% | -2.91 | -10.99 |
| 0098 | 0214 | -8.46 ± 0.16 | 99.1% | -0.0976 ± 0.0038 | 89.7% | -3.25 | -12.99 |
| flux_stock | 0099 30m | +8.03 ± 0.18 | 1.9% | +0.6554 ± 0.0086 | 0.2% | +2.58 | +14.81 |
| flux_stock | 0099 | +5.56 ± 0.16 | 6.6% | +0.3440 ± 0.0060 | 2.0% | +0.74 | +11.48 |
| 0099 30m | 0099 | -2.47 ± 0.04 | 99.9% | -0.3113 ± 0.0055 | 98.5% | -1.83 | -3.33 |
| 0099 30m | 0209 | +22.16 ± 0.39 | 0.0% | +0.4190 ± 0.0114 | 7.1% | +11.43 | +34.86 |
| 0099 30m | 0211 | +9.73 ± 0.20 | 1.0% | -0.0219 ± 0.0078 | 56.9% | +4.67 | +16.28 |
| 0099 | 0213 | -1.98 ± 0.06 | 96.6% | -0.0507 ± 0.0027 | 76.2% | -0.64 | -3.80 |
| 0099 | 0215 | -2.48 ± 0.06 | 97.4% | -0.0866 ± 0.0031 | 83.6% | -0.87 | -4.68 |

At 30 minutes the velocity checkpoint wins against either
RGB-only choice by patch FID and PSNR on both encoders. The
gap in patch FID versus native stock remains within one local
standard error for both. Stock is still substantially better
on PSNR, particularly for FLUX.2.

At one hour the best tested path uses the first half on
velocity and the second on RGB at 2e−5. Against a full
hour of velocity, patch FID falls from 2.0840 to 1.5397
on H3 and from 0.6358 to 0.5312 on FLUX.2. The corresponding
PSNR gains are 1.089 and 0.849 dB, with 999 and 989 wins.
LPIPS improves on 991 and 974 images, respectively. Use
this as the starting sequence on a new latent space with a
compatible donor. The test leaves open the best switch time
and whether a longer RGB-only schedule could catch up. These
are transfer probes. No deployment choice changed.

## 2026-12-24 update · How the RGB renderer changes during transfer

Use the same 37 screened 4KLSDB training frames as the previous transfer checks. These are outside the 512 fit and 64 calibration rows. The probe uses each 1024² clean native mean as context, predicts a centered 384² area, and scores the central 256² RGB crop against the corresponding original. Use raw BF16 on CPU, no HFF, unit noise, seed 2981, four calls, shift 1.25 and correction 0.55. These crops are diagnostic. Use the full Axis measurements for comparison of decoders.

All predictors start with the fit in 0098/99. The velocity-only row uses the raw checkpoint at minute 30. The direct route adapts on RGB for 30 minutes. The staged route includes the additional 30 minutes of velocity training. In the first table, code RMS compares each intermediate field with its clean Ay target. Fixed dB always uses the initial Ay High renderer. Own dB and LPIPS use the renderer trained alongside the predictor. The Ay target row renders the true intermediate field.

| Source | Run | Training | RGB rate | Code RMS | Fixed dB | Own dB | Own LPIPS |
|---|---|---|---|---:|---:|---:|---:|
| H3 | Ay | Clean target | — | 0 | 38.164 | 38.164 | 0.00723 |
| H3 | 0098 | Initial fit | — | 0.8509 | 19.092 | 19.092 | 0.42414 |
| H3 | 0098 | Velocity only | — | 0.5571 | 29.051 | 29.051 | 0.05884 |
| H3 | 0208 | RGB only | 6e−6 | 0.8351 | 25.076 | 27.694 | 0.08550 |
| H3 | 0212 | Staged | 6e−6 | 0.5381 | 30.001 | 30.375 | 0.04591 |
| H3 | 0210 | RGB only | 2e−5 | 0.7696 | 24.956 | 28.525 | 0.06987 |
| H3 | 0214 | Staged | 2e−5 | 0.5740 | 28.860 | 30.487 | 0.04493 |
| FLUX.2 | Ay | Clean target | — | 0 | 38.164 | 38.164 | 0.00723 |
| FLUX.2 | 0099 | Initial fit | — | 0.5734 | 23.474 | 23.474 | 0.15094 |
| FLUX.2 | 0099 | Velocity only | — | 0.2662 | 34.547 | 34.547 | 0.01693 |
| FLUX.2 | 0209 | RGB only | 6e−6 | 0.5274 | 25.414 | 32.357 | 0.03359 |
| FLUX.2 | 0213 | Staged | 6e−6 | 0.2383 | 35.538 | 35.978 | 0.01336 |
| FLUX.2 | 0211 | RGB only | 2e−5 | 0.4564 | 26.732 | 33.974 | 0.02448 |
| FLUX.2 | 0215 | Staged | 2e−5 | 0.2681 | 34.268 | 36.161 | 0.01280 |

For each predictor, replace its own renderer with the other route's renderer at the same RGB learning rate. The predicted intermediate tensor is unchanged. Positive LPIPS changes and negative PSNR changes favor using the original paired renderer. Uncertainty is the paired standard error across crops. The last column counts LPIPS increases after the swap.

| Source | RGB rate | Predictor | New renderer | Δ dB | Δ LPIPS | Higher LPIPS |
|---|---|---|---|---:|---:|---:|
| H3 | 6e−6 | 0208 | 0212 | -2.245 ± 0.162 | +0.05689 ± 0.00550 | 37/37 |
| H3 | 6e−6 | 0212 | 0208 | -2.326 ± 0.220 | +0.03347 ± 0.00217 | 37/37 |
| H3 | 2e−5 | 0210 | 0214 | -2.348 ± 0.186 | +0.04592 ± 0.00397 | 37/37 |
| H3 | 2e−5 | 0214 | 0210 | -2.945 ± 0.242 | +0.03723 ± 0.00168 | 37/37 |
| FLUX.2 | 6e−6 | 0209 | 0213 | -7.157 ± 0.357 | +0.06813 ± 0.00357 | 37/37 |
| FLUX.2 | 6e−6 | 0213 | 0209 | -8.194 ± 0.390 | +0.02837 ± 0.00207 | 37/37 |
| FLUX.2 | 2e−5 | 0211 | 0215 | -7.915 ± 0.377 | +0.07176 ± 0.00470 | 37/37 |
| FLUX.2 | 2e−5 | 0215 | 0211 | -9.396 ± 0.388 | +0.03905 ± 0.00318 | 37/37 |

The velocity stage reduces the error in the predicted Ay code
even when the renderer stays fixed. Direct RGB training learns
to compensate for a larger input mismatch. On FLUX.2 at
2e−5 the direct predictor gets 26.732 dB with the initial
renderer and 33.974 with its own. The staged predictor gets
34.268 and 36.161 dB, respectively.

The stronger RGB rate in the staged models increases the
internal code RMS error on **both** sources and improves final
RGB quality. Selecting the model on that intermediate distance
would prefer the other learning rate. All 296 exchanges
increased LPIPS. These reuse the same 37 images per source
and do not constitute 296 independent examples. Keep the
renderer paired with the predictor that trained it.

## 2026-12-24 update · Precision at a sensitive pixel in a tile

Reuse two directly generated images per source from the tile study. Textile is 1152 × 1792 pixels and linework is 1056². Mask the partial attention windows. Each GPU test keeps the same deployed BF16 weight file and identical CUDA noise. Compare the optimized BF16 implementation with standard PyTorch at three precisions. FP16 and FP32 cast the same weights before computation. TF32 is disabled. These rows test arithmetic on RTX 5090. They do not measure throughput or fidelity to an original image.

Use H3 High 0188 EMA at two calls, shift 2/3, correction 0.66 and unit noise, and H3 Medium 0194 raw at one fixed call with unit noise. FLUX.2 High 0189 and Medium 0191 are raw at three calls, shift 5/6 with correction 0.4 and 0.55 and noise 0.75 and 0.3 respectively. No HFF. Keep the same seeds as in the generator gallery.

All differences use clipped RGB in 8-bit levels before rounding. Compare each tiled image to its own full frame. Peak takes the largest absolute channel change. The anchor is the original optimized BF16 peak pixel with 512-pixel cores. Reuse the same anchor for every configuration in a group. The last column compares the two full frames, using optimized BF16 as reference.

### H3 High

**Textile** uses seed 931. The anchor at (523, 1148) is 11 px from a join at 512 px and 244 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.295769 | 70.7849 | 70.7849 | 183 | 0.00000 |
| Optimized BF16 | 768 | 0.296182 | 60.5127 | 57.6489 | 221 | 0.00000 |
| BF16 | 512 | 0.304556 | 59.7656 | 6.7236 | 227 | 0.31276 |
| BF16 | 768 | 0.305198 | 49.3066 | 3.7354 | 269 | 0.31276 |
| FP16 | 512 | 0.038414 | 4.7159 | 1.1984 | 0 | 0.59714 |
| FP16 | 768 | 0.038570 | 8.0933 | 2.8171 | 0 | 0.59714 |
| FP32 | 512 | 0.000039 | 0.0107 | 0.0007 | 0 | 0.59195 |
| FP32 | 768 | 0.000034 | 0.0045 | 0.0007 | 0 | 0.59195 |

**Linework** uses seed 923. The anchor at (1010, 1049) is 13 px from a join at 512 px and 242 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.389716 | 37.7271 | 37.7271 | 256 | 0.00000 |
| Optimized BF16 | 768 | 0.313943 | 54.5361 | 17.4316 | 188 | 0.00000 |
| BF16 | 512 | 0.404897 | 87.6562 | 16.6534 | 329 | 0.42045 |
| BF16 | 768 | 0.323260 | 41.9604 | 10.0543 | 177 | 0.42045 |
| FP16 | 512 | 0.050327 | 6.0408 | 2.5525 | 0 | 0.80308 |
| FP16 | 768 | 0.040742 | 5.4785 | 1.5564 | 0 | 0.80308 |
| FP32 | 512 | 0.000038 | 0.0066 | 0.0012 | 0 | 0.79678 |
| FP32 | 768 | 0.000039 | 0.0041 | 0.0000 | 0 | 0.79678 |


### H3 Medium

**Textile** uses seed 931. The anchor at (779, 1132) is 108 px from a join at 512 px and 11 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.259503 | 16.9958 | 16.9958 | 2 | 0.00000 |
| Optimized BF16 | 768 | 0.260401 | 17.1204 | 14.8792 | 1 | 0.00000 |
| BF16 | 512 | 0.262998 | 15.1904 | 5.8521 | 0 | 0.25744 |
| BF16 | 768 | 0.263527 | 13.8831 | 5.3540 | 0 | 0.25744 |
| FP16 | 512 | 0.033155 | 2.3969 | 0.5603 | 0 | 0.46809 |
| FP16 | 768 | 0.033293 | 2.4280 | 0.3424 | 0 | 0.46809 |
| FP32 | 512 | 0.000032 | 0.0021 | 0.0001 | 0 | 0.46352 |
| FP32 | 768 | 0.000025 | 0.0015 | 0.0009 | 0 | 0.46352 |

**Linework** uses seed 923. The anchor at (1036, 809) is 12 px from a join at 512 px and 41 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.291788 | 21.5405 | 21.5405 | 9 | 0.00000 |
| Optimized BF16 | 768 | 0.176111 | 16.3110 | 2.8638 | 1 | 0.00000 |
| BF16 | 512 | 0.294107 | 24.5988 | 4.8560 | 5 | 0.32087 |
| BF16 | 768 | 0.177564 | 17.4316 | 8.0933 | 5 | 0.32087 |
| FP16 | 512 | 0.037755 | 2.2412 | 0.1245 | 0 | 0.63723 |
| FP16 | 768 | 0.023492 | 2.1167 | 0.9650 | 0 | 0.63723 |
| FP32 | 512 | 0.000030 | 0.0033 | 0.0006 | 0 | 0.62985 |
| FP32 | 768 | 0.000031 | 0.0026 | 0.0009 | 0 | 0.62985 |


### FLUX.2 High

**Textile** uses seed 931. The anchor at (869, 535) is 23 px from a join at 512 px and 101 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.124533 | 11.7041 | 11.7041 | 0 | 0.00000 |
| Optimized BF16 | 768 | 0.122814 | 10.9570 | 1.9922 | 0 | 0.00000 |
| BF16 | 512 | 0.128785 | 10.5368 | 3.2373 | 0 | 0.12957 |
| BF16 | 768 | 0.126437 | 19.6729 | 2.9883 | 1 | 0.12957 |
| FP16 | 512 | 0.016203 | 1.6809 | 0.0311 | 0 | 0.20839 |
| FP16 | 768 | 0.015922 | 1.1206 | 0.1245 | 0 | 0.20839 |
| FP32 | 512 | 0.000021 | 0.0036 | 0.0005 | 0 | 0.20972 |
| FP32 | 768 | 0.000012 | 0.0010 | 0.0000 | 0 | 0.20972 |

**Linework** uses seed 923. The anchor at (950, 83) is 73 px from a join at 512 px and 182 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.047638 | 4.5680 | 4.5680 | 0 | 0.00000 |
| Optimized BF16 | 768 | 0.047552 | 4.4980 | 4.4980 | 0 | 0.00000 |
| BF16 | 512 | 0.050813 | 5.1672 | 0.4358 | 0 | 0.05755 |
| BF16 | 768 | 0.050587 | 4.9805 | 1.3074 | 0 | 0.05755 |
| FP16 | 512 | 0.006075 | 0.6226 | 0.0642 | 0 | 0.13630 |
| FP16 | 768 | 0.006005 | 0.6469 | 0.2432 | 0 | 0.13630 |
| FP32 | 512 | 0.000006 | 0.0003 | 0.0001 | 0 | 0.14123 |
| FP32 | 768 | 0.000006 | 0.0003 | 0.0001 | 0 | 0.14123 |


### FLUX.2 Medium

**Textile** uses seed 931. The anchor at (369, 551) is 39 px from a join at 512 px and 216 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.163703 | 15.7352 | 15.7352 | 0 | 0.00000 |
| Optimized BF16 | 768 | 0.163877 | 11.8909 | 2.2879 | 0 | 0.00000 |
| BF16 | 512 | 0.168278 | 12.7625 | 6.9727 | 0 | 0.16869 |
| BF16 | 768 | 0.168636 | 19.1748 | 5.9766 | 2 | 0.16869 |
| FP16 | 512 | 0.021502 | 2.0544 | 0.5603 | 0 | 0.23547 |
| FP16 | 768 | 0.021570 | 1.6673 | 0.0389 | 0 | 0.23547 |
| FP32 | 512 | 0.000023 | 0.0022 | 0.0002 | 0 | 0.23490 |
| FP32 | 768 | 0.000021 | 0.0030 | 0.0010 | 0 | 0.23490 |

**Linework** uses seed 923. The anchor at (962, 253) is 61 px from a join at 512 px and 194 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.051223 | 6.7236 | 6.7236 | 0 | 0.00000 |
| Optimized BF16 | 768 | 0.048501 | 5.7275 | 4.9805 | 0 | 0.00000 |
| BF16 | 512 | 0.052964 | 6.4746 | 1.7432 | 0 | 0.05620 |
| BF16 | 768 | 0.050399 | 6.6614 | 4.7314 | 0 | 0.05620 |
| FP16 | 512 | 0.006452 | 0.7471 | 0.1556 | 0 | 0.12717 |
| FP16 | 768 | 0.006147 | 0.5603 | 0.1245 | 0 | 0.12717 |
| FP32 | 512 | 0.000007 | 0.0004 | 0.0001 | 0 | 0.13209 |
| FP32 | 768 | 0.000007 | 0.0004 | 0.0001 | 0 | 0.13209 |

Changing only the core from 512 to 768 pixels leaves a
57.65-level error at the same H3 High textile location.
Switching to standard BF16 changes which pixels have the
largest differences, with peaks of 59.77 and 49.31 levels.
Using the same stored weights in FP16 reduces those peaks
to 4.72 and 8.09. FP32 reduces them to 0.0107 and 0.0045.
This is consistent with numerical sensitivity of the
reconstruction. The magnitude at the original pixel does
not require a visible seam or missing spatial context.

For a suspicious difference, compare full and tiled
reconstructions again in FP32 with the same noise field.
All FP16 checks here stayed below 8.10 levels. They changed
the full frames too, so this comparison does not establish
a new quality or latency operating point. Keep the optimized
BF16 path for the published results. This measurement is
separate from the grain visible on some full-frame H3 outputs.

## 2026-12-24 update · Color and detail on all images

Compare the selected High and Medium CUDA graphs with the native eager decoder on exactly the same clean native means. Use 1,000 Axis v1 1k images and 1,000 reserved 4KLSDB photos, 1024², BF16, no HFF and seed 917. H3 High is 0188 EMA at two calls with shift 2/3, correction 0.66 and noise 1. Medium is 0194 raw, one fixed call, noise 1. FLUX.2 uses raw High 0189 and Medium 0191 at three calls with shift 5/6, correction 0.4 and 0.55, noise 0.75 and 0.3 respectively.

Subtract the target from the rounded reconstruction. For each channel, take averages on nested 4² and 32² pixel grids, then the whole frame. At each level the mean squared error equals the mean squared error of the averages plus the average within-group variance. The four terms below add exactly to the total before rounding. All errors are in squared 8-bit levels. PSNR averages separately per image and can change in the opposite direction to pooled MSE.

The signed changes compare Taiga minus stock. Regions is the variance of the 32² means. Local is the variance of the 4² means around their 32² means. Detail is the remaining variance within 4². The win count compares the squared error of 32² block averages including the frame mean. The paired standard errors use whole images at fixed model and seed. Smooth and textured select the lowest and highest fifths by the gradient of the original RGB luminance.

### H3 · Axis

| Original images | Decoder | Total | Frame | Regions | Local | Detail | Δ total ± SE | Δ block means ± SE | Block wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | Stock | 137.2455 | 0.8114 | 1.6742 | 19.6222 | 115.1377 | — | — | — |
| All | High | 109.6100 | 0.1682 | 0.8097 | 14.4009 | 94.2311 | -27.6355 ± 1.2824 | -1.5076 ± 0.0325 | 979/1000 |
| All | Medium | 107.9447 | 0.1749 | 0.6383 | 14.2834 | 92.8482 | -29.3008 ± 1.3947 | -1.6724 ± 0.0314 | 982/1000 |
| Smooth | Stock | 15.6554 | 0.8759 | 1.1328 | 3.2160 | 10.4307 | — | — | — |
| Smooth | High | 10.8173 | 0.0775 | 0.4899 | 2.1786 | 8.0713 | -4.8381 ± 0.2066 | -1.4412 ± 0.0528 | 199/200 |
| Smooth | Medium | 10.7343 | 0.0615 | 0.3562 | 2.1450 | 8.1716 | -4.9211 ± 0.1995 | -1.5911 ± 0.0499 | 200/200 |
| Textured | Stock | 408.7429 | 1.0654 | 2.1952 | 48.9686 | 356.5137 | — | — | — |
| Textured | High | 332.7945 | 0.4597 | 1.2028 | 37.1729 | 293.9590 | -75.9484 ± 4.6301 | -1.5980 ± 0.1203 | 188/200 |
| Textured | Medium | 325.8096 | 0.5196 | 1.0220 | 36.7117 | 287.5562 | -82.9334 ± 5.0612 | -1.7190 ± 0.1154 | 186/200 |

### H3 · Reserved

| Original images | Decoder | Total | Frame | Regions | Local | Detail | Δ total ± SE | Δ block means ± SE | Block wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | Stock | 120.6461 | 0.4378 | 1.7278 | 16.5731 | 101.9074 | — | — | — |
| All | High | 95.1438 | 0.0894 | 0.7451 | 11.9182 | 82.3911 | -25.5023 ± 1.1369 | -1.3311 ± 0.0196 | 997/1000 |
| All | Medium | 93.2480 | 0.0880 | 0.5388 | 11.7015 | 80.9197 | -27.3981 ± 1.2358 | -1.5389 ± 0.0198 | 997/1000 |
| Smooth | Stock | 26.5896 | 0.3488 | 1.3572 | 4.5685 | 20.3150 | — | — | — |
| Smooth | High | 20.3949 | 0.0358 | 0.4756 | 3.0257 | 16.8579 | -6.1946 ± 0.2931 | -1.1947 ± 0.0309 | 200/200 |
| Smooth | Medium | 20.0827 | 0.0237 | 0.3016 | 2.9146 | 16.8429 | -6.5068 ± 0.2785 | -1.3808 ± 0.0311 | 200/200 |
| Textured | Stock | 354.3979 | 0.7787 | 2.2805 | 44.4553 | 306.8833 | — | — | — |
| Textured | High | 280.0759 | 0.2631 | 1.1991 | 33.0006 | 245.6132 | -74.3219 ± 3.8250 | -1.5970 ± 0.0719 | 198/200 |
| Textured | Medium | 273.4328 | 0.3089 | 1.0070 | 32.5191 | 239.5978 | -80.9651 ± 4.1635 | -1.7433 ± 0.0757 | 197/200 |

### FLUX.2 · Axis

| Original images | Decoder | Total | Frame | Regions | Local | Detail | Δ total ± SE | Δ block means ± SE | Block wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | Stock | 26.7160 | 0.2704 | 0.4173 | 1.5193 | 24.5091 | — | — | — |
| All | High | 25.4223 | 0.1789 | 0.4922 | 1.6638 | 23.0875 | -1.2936 ± 0.0842 | -0.0166 ± 0.0168 | 434/1000 |
| All | Medium | 26.3626 | 0.1695 | 0.5861 | 1.8610 | 23.7459 | -0.3534 ± 0.1001 | +0.0680 ± 0.0175 | 356/1000 |
| Smooth | Stock | 4.1907 | 0.3988 | 0.4471 | 0.4874 | 2.8573 | — | — | — |
| Smooth | High | 3.5369 | 0.2239 | 0.4652 | 0.4334 | 2.4144 | -0.6538 ± 0.0619 | -0.1568 ± 0.0486 | 98/200 |
| Smooth | Medium | 3.7355 | 0.2008 | 0.5205 | 0.5069 | 2.5073 | -0.4552 ± 0.0615 | -0.1247 ± 0.0500 | 96/200 |
| Textured | Stock | 79.3934 | 0.2796 | 0.3678 | 3.3708 | 75.3752 | — | — | — |
| Textured | High | 77.1471 | 0.2508 | 0.5222 | 3.9003 | 72.4738 | -2.2463 ± 0.3738 | +0.1255 ± 0.0345 | 69/200 |
| Textured | Medium | 79.5063 | 0.2279 | 0.6669 | 4.2666 | 74.3449 | +0.1129 ± 0.4676 | +0.2474 ± 0.0368 | 44/200 |

### FLUX.2 · Reserved

| Original images | Decoder | Total | Frame | Regions | Local | Detail | Δ total ± SE | Δ block means ± SE | Block wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | Stock | 25.5974 | 0.1154 | 0.3562 | 1.2785 | 23.8472 | — | — | — |
| All | High | 24.1842 | 0.0760 | 0.3841 | 1.3933 | 22.3308 | -1.4131 ± 0.0594 | -0.0116 ± 0.0087 | 518/1000 |
| All | Medium | 24.9231 | 0.0812 | 0.4516 | 1.5543 | 22.8359 | -0.6743 ± 0.0571 | +0.0611 ± 0.0091 | 387/1000 |
| Smooth | Stock | 8.0080 | 0.1187 | 0.3391 | 0.5410 | 7.0092 | — | — | — |
| Smooth | High | 7.0220 | 0.0537 | 0.2957 | 0.5016 | 6.1710 | -0.9860 ± 0.0514 | -0.1084 ± 0.0146 | 147/200 |
| Smooth | Medium | 7.2463 | 0.0515 | 0.3284 | 0.5752 | 6.2912 | -0.7618 ± 0.0523 | -0.0779 ± 0.0152 | 133/200 |
| Textured | Stock | 66.5176 | 0.1606 | 0.3871 | 2.9477 | 63.0222 | — | — | — |
| Textured | High | 64.5566 | 0.1201 | 0.5244 | 3.4064 | 60.5057 | -1.9609 ± 0.2671 | +0.0969 ± 0.0232 | 72/200 |
| Textured | Medium | 66.5191 | 0.1368 | 0.6287 | 3.7451 | 62.0085 | +0.0015 ± 0.2510 | +0.2178 ± 0.0254 | 43/200 |

The seven repeated FLUX.2 losses pointed to a broader
tradeoff. Medium reduces squared error in the frame average
on both sets, but regional differences more than offset
that gain. Squared error of the 32 × 32 pixel block averages
increases by 0.0680 ± 0.0175 levels squared on Axis and
0.0611 ± 0.0091 on the reserved photos. On textured images
just 44 and 43 of 200 improve. FLUX.2 High has a smaller
regional penalty. Its mean changes in block error are
close to zero.

The gains within 4 × 4 pixels still reduce total MSE on both
sets for both FLUX.2 models. For H3 both models improve
every component in the full-set average. H3 Medium reduces
block error on 982 Axis images and 997 reserved photos.
For future FLUX.2 experiments measure localized color error
along with patch FID. Matching only the frame average can
miss errors of opposite signs in different regions.

The initial native replay on FLUX.2 had one Axis discrepancy
of 0.0000158 dB when computing PSNR directly in byte units.
Reproducing the benchmark's FP32 division by 255 before
subtraction matched the recorded PSNR. The decomposition
uses integer RGB differences and double-precision energies.
No benchmark score was changed.

## Final recipe

2026-12-24 · [Selection report](../../reports/vaes/taiga.md) ·
[Training stages and losses](../../reports/vaes/taiga_recipe.md) ·
[Inference and restoration](../../docs/pipelines/taiga.md)

### What to deploy

Choose Medium first for both encoders. Use High when patch FID
has priority and Low for previews. Each effort is a separate
decoder, with its own trained weights and sampler. Keep the
original encoder frozen. The decoder received clean posterior means as its native
latent training inputs.

Axis v1 1k uses the full 1,000 native means at 1024² and
16,000 nonoverlapping 256² patches. The second column of
scores uses 1,000 separate 4KLSDB photos at the same size,
reserved until all six choices were fixed at 11:25:47 UTC.
BF16 CUDA graphs, no HFF, sampling seed 917. Compare median
synchronized time across 155 batch-one calls per model on
one RTX 5090 per encoder, starting with normalized latent
tensors on the GPU and ending with float RGB on the GPU.

| Source | Model | Parameters | Sampler at inference | Axis patch FID | Reserved patch FID | Axis ms |
|---|---|---:|---|---:|---:|---:|
| H3 | Native | — | Released tiling | 2.4689 | 2.2168 | 45.870 |
| H3 | High 0188 EMA | 152.75 M | 2 calls, shift 2/3, correction 0.66, unit noise | 1.0694 | 0.9677 | 95.479 |
| H3 | Medium 0194 raw | 82.51 M | 1 fixed call, unit noise | 1.1572 | 1.0499 | 23.163 |
| H3 | Low 0192 EMA | 1.01 M | Direct | 4.5290 | 3.1144 | 0.230 |
| FLUX.2 | Native | — | Native spatial decoder | 0.7128 | 0.7659 | 173.186 |
| FLUX.2 | High 0189 raw | 553.22 M | 3 calls, shift 5/6, correction 0.40, noise 0.75 | 0.3444 | 0.3612 | 316.209 |
| FLUX.2 | Medium 0191 raw | 153.03 M | 3 calls, shift 5/6, correction 0.55, noise 0.30 | 0.3675 | 0.3799 | 113.397 |
| FLUX.2 | Low 0193 raw | 0.46 M | Direct | 4.0099 | 3.2159 | 0.146 |

The reserved comparison uses the native eager controls.
FLUX.2 eager stock on Axis gives 0.7140. Seed changes moved
patch FID by up to 0.0049 across three draws. Treat very small
differences such as the H3 High eager score of 1.0688 and
the selected graph score of 1.0694 as ties. The full scores,
uncertainties and hashes are in the
[verification tables](../../reports/vaes/taiga_verification.md).

### How to train

1. Encode entire images, preserving the native layout, normalization
   and aspect ratio. H3 gives 24 channels at stride 16. FLUX.2 gives
   32 at stride 8. Cache the full frame, then draw aligned RGB crops.
   The training inventory had 64,904 distinct images. The
   [input audit](input_audit.json) and split checks cover overlap
   and their limitations. Keep the benchmark out of fitting,
   normalization, supervision and source selection for individual images.
2. **High** starts with the source Steppe translator into Ay.
   Preserve a fitted spatial base and a separate full-frame
   conditioning path. Predict a normalized residual with 8 × 8
   shifted and unshifted windows at stride 8. Use the pretrained
   Ay High RGB renderer. H3 uses 16 predictor blocks at width 576
   and FLUX.2 uses 24 at width 1152. Run the intended trajectory.
   Backpropagate through the last call and the renderer. Inference
   can change the noise scale and the integration correction.
3. **Medium** depends on the time available. H3 uses a fixed-time
   predictor with a smaller WiT renderer, 64 extra features and
   a native skip. FLUX.2 can afford the 16-block iterative
   predictor with Ay High. Its one-call alternative lost PSNR
   to the three-call model on 989 of 1,000 images at their
   training samplers. Removing predictor blocks was costly.
4. **Low** learns a direct RGB map with pooled full-frame channel
   conditioning. Train a larger preview, narrow it, fit the next
   projection to the previous activations on training pairs, then
   tune against real RGB. Both use a 32-channel input to the 4×
   head. H3 keeps two residual blocks. FLUX.2 uses none. Fuse
   context and RGB operations for deployment. Distillation from
   Medium lost patch FID on both encoders.
5. Mix 1024² base photos, extra 4KLSDB shapes, ReLAION, Danbooru
   and Prism. Use per-update probabilities of 74 / 4.8 / 12 / 6.4 /
   2.8% for all H3 efforts and for FLUX.2 Low. FLUX.2 High and
   Medium use 35 / 12 / 30 / 16 / 7% and a 64-pixel context margin.
   Supervise 256² base crops and larger crops with smaller batches.
   The full [training path](../../scripts/analysis/ar12_taiga/training_path.py)
   lists the 28 required stages and 1,891 scheduled GPU minutes.
   This excludes external pretraining, fits, evaluation and other trials.
6. Use signed RGB L1 with weight 0.65 for iterative decoders and
   1 for the others. Add 0.25 times VGG LPIPS with a Gram penalty
   of 0.6 and a periodic bias penalty on compact models. Match
   DINOv2 patch moments with weight 0.2 and use small VGG and
   DINOv2 critics at 0.01 and 0.0035. Discard all critics at
   inference. BF16 autocast, AdamW, 384 warmup updates in the
   last stages, hold through the first half and linearly decay to
   1% of peak. Final High, Medium and Low peak rates on H3 are
   2.5e−6, 4e−6 and 7e−5. On FLUX.2 they are 2e−6, 2.5e−6 and
   7e−5. The H3 Medium last stage lasts 60 minutes. The other
   five use 175 minutes. EMA and larger predictors had different
   effects by source. Compare checkpoints on the actual runtime.

### Applying the recipe to another encoder

With a compatible Steppe donor from another encoder, fit the
base and context on 512 paired means. For a first one-hour
trial, begin with 30 minutes of velocity training at peak
8e−5, then train the final prediction and the Ay High renderer
on RGB for 30 minutes at peak 2e−5. Use the minute-30 weights
from the hour-long velocity schedule. On Axis v1 1k, 1024²,
raw optimized BF16, four calls at shift 1.25, correction 0.55,
unit noise, seed 917 and no HFF, switching halfway gave
1.5397 vs 2.0840 patch FID on H3 and 0.5312 vs 0.6358 on
FLUX.2 compared with continuing velocity to minute 60.
This is a starting schedule. The best point to switch remains
open. Keep each predictor with its own RGB renderer. Swapping
the renderers between training routes raised LPIPS in all
eight comparisons on the same 37 training crops.

For large frames use a shared global context, one noise field
and overlapping tiles whose centers align with the window grid.
Mask true outer edges. Store image-sized state in host memory
to bound GPU use. With 512-pixel centers, Medium used about
358 MiB for H3 and 674 MiB for FLUX.2, including weights, on
one 4K landscape photo and an 8K mosaic. These measurements
exclude CPU memory, CUDA context and unused allocator reservations.
Verify rare individual pixels as well as average tile error.

Check real generator outputs in addition to a clean reconstruction
test. Of 80 sampled inputs, 72 were in the main gallery and eight
were extra edge checks. Klein preserved small type and facial
features in the High and Medium examples inspected. H3 can amplify
fine grain on smooth regions and textiles. The effect can follow
the sampled code across decoder seeds. Low can smear thin lines.
FLUX.2 Medium trails stock on full-image FID and slightly on Axis
AlexNet LPIPS. Seven Axis images lost more than 1 dB of PSNR on
all three FLUX.2 Medium seeds. See the [image-level analysis](../../reports/vaes/taiga_context.md)
and the [generator comparisons](../../reports/vaes/taiga_generated.md).
Recheck transfer on a third encoder and investigate the H3 grain
before treating either choice as universal.

### Scope of the search

[Ledger check](../../scripts/analysis/ar12_taiga/check_ledger.py) ·
[Measurements](results.json) · [Training](training.json) ·
[Paired comparisons](paired.json) · [Controlled effects](effects.json)

- 216 trained trials, 108 H3 and 108 FLUX.2. The sum
  of their training clocks is 144.89 GPU hours, excluding
  warmup before timing, evaluation and data preparation.
- 698 full Axis measurements include 57 reference configurations,
  10 captured reference replays and 415 further evaluations of
  trained models in addition to each run's original benchmark.
- 747 Axis pairs and 18 reserved pairs were checked against their
  original scores. 39 matched studies give 47 controlled contrasts
  assessed in both latent spaces. Their uncertainty measures image
  sampling under fixed weights and excludes training and selection noise.
- All 216 plans matched the recorded run manifests. The portable
  adaptation settings test matched 168 supported plans with their
  data. The six selected inference files and corresponding source
  checkpoints, plans and summaries passed a 24-file readback from
  private R2. Each standalone kit reproduced all six included PNGs.
  Every PNG in the main generator archive matched the recorded
  digest for its input, decoder and mode. This covers 72 draws and
  720 renders across the native, Taiga and control conditions.
