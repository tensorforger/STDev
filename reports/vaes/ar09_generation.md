# AR09 · Learning to generate from frozen VAE latents

## 2026-12-12 · Design

This test asks how much a small diffusion transformer learns in 30 minutes on a single
RTX 5090. The four models run concurrently, each on one GPU. Use a generation task to
complement the [reconstruction benchmark](../../research/ar09_vae/log.md) and
[decoder sensitivity tests](ar09_noise.md). The [protocol and reproduction commands](../../research/ar09_vae/learnability/README.md)
specify all data transforms, hyperparameters, clock synchronization and image metrics.

Use the official [Imagenette](https://github.com/fastai/imagenette) split at 128².
A 10-class problem admits class-conditional generation, separate validation images
and enough updates to compare learning curves on a short budget. Each image gives
a 16×16×32 latent grid. Use the center and one random square crop of the 9,469 training
images plus both mirrors. The 3,925 held-out center crops are evaluation-only. No center
crop appeared verbatim in both splits. Neither split was used for AR09 VAE training,
which used 4KLSDB. FLUX.2 pretraining data overlap is unknown.

Freeze each raw VAE checkpoint and cache posterior means. Standardize per channel using
only training views. Train separate 21.925M class-conditional flow transformers using
identical initialization, sampled examples, noise and times. The sampler uses the
EMA weights, 24 uniform Euler steps, no classifier-free guidance and no HFF. Each
point compares 3,925 generated images with all 3,925 original validation images.
Match the validation class counts exactly. The FID uses the same 2,048-dimensional
Inception evaluator as Axis, on whole images. These generation scores and Axis roundtrip
patch_fid are on different scales.

A class-matched draw of 3,925 real training images against validation gives **11.689 FID**
and −0.057 KID ×1,000. The empirical FID reference depends on sample count. The unbiased
KID estimate can fall slightly below zero. The nearest-center classifier on raw validation
images is 98.01% accurate. Their mean nearest training cosine is 0.854, with p95 0.949
and 24.31% above 0.9 across the four training views. High Inception cosine alone is weak
evidence of copying.

### Before diffusion training

The models were selected before observing downstream metrics. FLUX.2 is the official full
klein-4B reference. 0022 led clean patch_fid with a DCT shortcut and two decoder branches.
0031 added DINOv2 alignment. 0034 used extra training noise. These are complete model
comparisons. The individual ingredients need controlled ablations for causal claims.

Axis scores below use raw posterior means at 1024², no sampler or HFF. The other columns
use the Imagenette latent caches. Accuracy comes from a ridge classifier on the 32 spatial
means or on those means and 32 channel standard deviations. Rank is the exponentiated
entropy of the normalized channel covariance spectrum. Adjacent is the mean horizontal
and vertical nearest-neighbor product divided by overall second moment.

| VAE | Axis patch_fid ↓ | Mean accuracy | Mean + std | Rank | Adjacent |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 70.29% | 81.30% | 23.79 | 0.535 |
| 0022 | 0.6836 | 26.32% | 50.70% | 31.31 | 0.149 |
| 0031 | 1.1371 | 45.71% | 55.67% | 22.64 | 0.348 |
| 0034 | 1.0367 | 25.12% | 44.48% | 17.18 | 0.150 |

### Image reconstruction control

Roundtrip the same 3,925 held-out images at 128² through each frozen VAE. RGB byte
quantization, posterior means, no HFF. Compare to the original images. The right
column is the RMS color difference across an eight-pixel boundary divided by the RMS
at the halfway point. The reference already has periodic structure after resizing.
The corresponding ratio is 1.014 on ground truth.

| VAE | Roundtrip FID | Nearest-center accuracy | Boundary / midpoint |
|---|---:|---:|---:|
| FLUX.2 full | 2.761 | 97.78% | 1.018 |
| 0022 | 4.565 | 97.10% | 1.034 |
| 0031 | 8.460 | 96.69% | 1.020 |
| 0034 | 7.368 | 96.64% | 1.012 |

The roundtrip reference is paired with the original images. It need not exceed the
real-train FID above. Direct generation is a separate, unpaired comparison.

### Comparing latent distributions

32 channels at stride eight establish dimensionality. For the DiT, subtract one fitted
mean and divide by one fitted standard deviation for each channel. These constants
come from the entire training cache and do not depend on the input image. The DiT
learns the distribution of posterior means. A diagonal Gaussian posterior for an
individual input and a nonzero KL loss leave open the distribution of those means
over the dataset.

The table uses all four views of 9,469 training images, 9,696,256 spatial positions
per channel. Raw mean and std pool channels and positions before any external scaling.
For FLUX.2, undo its fixed patchwise normalization on the cached bf16 data to estimate
raw statistics. Its normal wrapper output has mean 0.020 and std 0.977. The other
three wrappers already return raw codes. After the shared train-only scaling, the largest
absolute channel mean was 0.000117 and all standard deviations fell in [0.99975, 1.00012].

| VAE | Raw mean | Raw std | Range of channel stds | Beyond 3σ | Beyond 5σ | Excess kurtosis | Neighbor corr | Mean absolute channel corr |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Independent standard normal | 0 | 1 | 1 | 0.270% | 0.000057% | 0 | 0 | 0 |
| FLUX.2 full | 0.025 | 1.727 | 1.58–1.95 | 0.386% | 0.00230% | 0.159 | 0.537 | 0.123 |
| 0022 | −0.031 | 1.379 | 0.079–6.73 | 2.159% | 0.36486% | 10.032 | 0.150 | 0.015 |
| 0031 | 0.018 | 0.596 | 0.471–0.740 | 1.030% | 0.03690% | 1.699 | 0.351 | 0.137 |
| 0034 | 0.037 | 2.007 | 1.54–2.99 | 1.110% | 0.03388% | 1.651 | 0.149 | 0.196 |

Tail rates are pooled fractions of the standardized bf16 inputs, strictly beyond
each threshold in either direction. Excess kurtosis is the median across 32 channels.
Neighbor correlation averages products at horizontal and vertical neighbors in the
standardized grid. The last column averages absolute off-diagonal correlations at
the same position. Unlike the cheap classification table, this includes all four views.
The DCT variant is the least correlated across channels yet has markedly heavier tails.
The two learned variants have similar tail frequencies and different spatial structure.
Such comparisons do not isolate any one cause of the generation gap.

### Generation curves

All four models completed 89,344 optimizer updates (17,154,048 example draws) in
1,801.15 seconds of synchronized training. The small overrun comes from rounding
each segment to the next group of 16 updates. Initial state hashes, step counts
and random fingerprints matched. Under the primary sampler, FLUX.2 at five minutes
already outperformed each AR09 checkpoint after thirty minutes.

| Minutes | Updates | FLUX.2 full | 0022 | 0031 | 0034 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 15,136 | 116.52 | 201.60 | 184.62 | 193.64 |
| 10 | 29,840 | 91.87 | 181.85 | 169.43 | 177.24 |
| 15 | 44,672 | 80.57 | 173.70 | 161.60 | 168.85 |
| 20 | 59,568 | 76.37 | 168.91 | 154.60 | 163.69 |
| 25 | 74,448 | 74.12 | 163.67 | 149.70 | 158.25 |
| 30 | 89,344 | 70.75 | 160.10 | 145.78 | 153.89 |

The ordering stayed fixed at every measurement. On these four models the five-minute
check is useful for ranking. Its numerical differences cannot be projected directly
to later times. The user requested this short check for subsequent learnability trials.

At 30 minutes the nearest training cosine was below the held-out real average of
0.854 in every group. The closest FLUX.2 pairs were often different compositions
of a person holding a fish. The closest held-out pairs frequently showed golf balls.
These checks do not rule out memorization. The last column compares whole-image
RGB gradients at eight-pixel boundaries with the gradients four pixels away.

| VAE | FID ↓ | KID ×1,000 ↓ | Class accuracy ↑ | Nearest cosine | p95 | Above 0.9 | 8 / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FLUX.2 full | 70.75 | 33.54 | 79.16% | 0.772 | 0.888 | 4.08% | 1.004 |
| 0022 | 160.10 | 102.85 | 36.15% | 0.718 | 0.775 | 0.05% | 0.993 |
| 0031 | 145.78 | 83.88 | 46.60% | 0.714 | 0.790 | 0.05% | 1.016 |
| 0034 | 153.89 | 91.10 | 42.60% | 0.709 | 0.780 | 0.03% | 1.015 |

0031 wins among the short-trained AR09 models despite the weakest Axis
reconstruction of the three. On generated churches the nearest-center classifier
scores 97.3%, 91.0%, 90.7% and 88.8% in table order. On French horns it scores
60.9%, 5.8%, 9.6% and 3.8%, respectively. See the per-class chart for all ten labels.

### Sampling uncertainty and generalization

KID differences at 30 minutes, with a paired delete-one jackknife over generated
examples stratified by class. Standard errors are conditional on training and
the real validation set. Replicating training seeds is a separate check.

| VAE vs FLUX.2 | Δ KID ×1,000 | SE ×1,000 |
| --- | ---: | ---: |
| 0022 | 69.32 | 1.23 |
| 0031 | 50.34 | 1.18 |
| 0034 | 57.56 | 1.22 |

Velocity MSE on 1,000 class-balanced training center crops and 1,000 class-balanced
held-out crops at fixed noise fractions. Within each model the largest relative
train-to-validation gap is 3.0%. The loss scale depends on the latent representation.
For example, the DINO variant has lower MSE at 0.5 than FLUX.2 despite higher generation FID.

| VAE | 0.2 train / val | 0.5 train / val | 0.8 train / val |
| --- | ---: | ---: | ---: |
| FLUX.2 full | 1.1534 / 1.1665 | 0.9318 / 0.9577 | 0.8607 / 0.8866 |
| 0022 | 0.8232 / 0.8294 | 0.8459 / 0.8622 | 1.1325 / 1.1368 |
| 0031 | 0.8024 / 0.8080 | 0.7230 / 0.7340 | 0.8976 / 0.9061 |
| 0034 | 0.8701 / 0.8778 | 0.7961 / 0.8086 | 1.0140 / 1.0192 |

Use the final checkpoints without further training. Seed 811 changes initial noise
only. Shift 0.5 and 2 change Euler step placement with the original noise.
Every FID comparison below has the same ordering. A shift of 2 improved each
final result, but the uniform schedule remains the primary reported comparison.

| VAE | Main | Seed 811 | Shift 0.5 | Shift 2 |
| --- | ---: | ---: | ---: | ---: |
| FLUX.2 full | 70.75 | 71.42 | 75.93 | 67.95 |
| 0022 | 160.10 | 157.66 | 163.47 | 156.40 |
| 0031 | 145.78 | 149.01 | 153.33 | 140.98 |
| 0034 | 153.89 | 155.49 | 159.87 | 149.53 |

### A grid in otherwise smooth regions

Whole-image gradient ratios are close to one. That average can hide color jumps
in smooth areas. The [line segment test](../../research/ar09_vae/learnability/README.md#occasional-color-steps)
checks how often the color step across a smooth eight-pixel segment reaches four RGB
byte units. Compare boundaries with midpoints. SE uses paired image-level clusters.
The artificial control adds independent block offsets at standard deviation 2/255.
The last column doubles the detection threshold to eight byte units.

| Images | 8 px | Midpoint | Excess pp | SE pp | Threshold 8 excess pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| real | 4.13% | 3.36% | 0.76 | 0.04 | 0.082 |
| artificial | 20.24% | 3.36% | 16.89 | 0.11 | 0.442 |
| FLUX.2 full | 2.41% | 2.29% | 0.12 | 0.03 | 0.020 |
| 0022 | 14.49% | 3.23% | 11.26 | 0.11 | 2.226 |
| 0031 | 3.88% | 3.49% | 0.39 | 0.04 | 0.021 |
| 0034 | 3.51% | 2.89% | 0.62 | 0.03 | 0.043 |

0022 produces a marked grid under *generated* errors as well as controlled Gaussian
noise. This result reinforces the decision to avoid hard block DCT in the main line.
0034 had better white-noise PSNR and higher edge concentration than 0031 but a worse
generation FID. Edge behavior, robustness and linear probes are complementary screens.
Use measured downstream tasks to select among otherwise promising candidates.

### Local artifacts

Open PNGs under `dev/ar09_vae/images/`. Start with `dit-fid.png`, `dit-classes.png`,
`dit-distributions.png`, `dit-roundtrip.png`, `dit-05min.png` through `dit-30min.png`,
`dit-neighbors.png` and `dit-seams.png`. The latter selects images by the percentile
of excess color jumps for 0022, with a matching label and initial noise for each column.
Detailed metrics and final generated arrays are under
`outputs/research/ar09_vae/learnability/`. Checkpoints remain local.

### Update 2026-12-12 — five-minute evaluation pipeline

The first four models had the same FID ordering at all six measurements. Later
representation experiments can run the [short evaluation](../../research/ar09_vae/learnability/README.md#five-minute-evaluation-in-later-vae-rounds)
independently or immediately after the standard Axis benchmark. Use 15,136 updates
and 2,906,112 examples. Hold the original initialization, optimizer, warmup,
EMA and sampling fixed. This is a fixed-work comparison with a target near five
minutes on a 5090. The VAE training budget is unchanged.

A fresh independent FLUX.2 run reproduced the original EMA checkpoint and all
3,925 Inception features byte for byte (SHA-256 `00481397d0bc…` and `6249139be11e…`).
It reached FID 116.522514 in 291.4 training seconds. The synchronized run
took 300.2 seconds. Models with shorter durations still received the same draws.
An 80-image smoke test after 256 updates can have zero smooth segments. Its
jump statistic is then absent. This condition is distinct from measured zero excess.

| Frozen VAE | Training s | FID | KID ×1k | Class % | Ridge % | Neighbor corr | Jump excess pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full, repeat | 291.4 | 116.52 | 69.19 | 61.58 | 81.30 | 0.537 | 0.20 |
| Local initialization 8×8 | 298.7 | 129.68 | 78.47 | 57.22 | 80.66 | 0.602 | −0.06 |
| 0036, weaker critic | 272.2 | 188.36 | 129.54 | 22.57 | 45.50 | 0.282 | 0.91 |
| 0043, texture matching | 300.5 | 196.99 | 138.34 | 22.29 | 43.75 | 0.248 | −0.31 |

The local initialization combines the FLUX.2 encoder and small decoder with calibrated
pointwise affine layers and 8×8 window attention. It has had no AR09 optimization.
Ridge is fitted separately on mean and standard deviation features of each encoder.
The jump column is the excess percentage of smooth eight-pixel segments with a
four-byte color step at boundaries, compared with midpoints. See the chart
`dev/ar09_vae/images/dit-tradeoff-30min.png` and the image grids in
`dev/ar09_vae/images/dit-5min/`. Each VAE has its own decoder, which can affect
generation metrics independently of representation learning.

### Update 2026-12-12 — fine-tuning and decoder control

After 30 minutes on 4KLSDB, the local FLUX.2 pair became much better at reconstruction.
Generation worsened in all four cases. 0045 preserved the most class information
and had the best five-minute generation result within this round. Class accuracy
of a probe fitted to the new codes dropped by almost nine percentage points
relative to the initialized model.

| VAE | Axis patch_fid | Generation FID | KID ×1k | Class % | Ridge % | Neighbor corr | Jump excess pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 116.52 | 69.19 | 61.58 | 81.30 | 0.537 | 0.20 |
| Initial local 8×8 | 1.0446 | 129.68 | 78.47 | 57.22 | 80.66 | 0.602 | −0.06 |
| 0044 | 0.3626 | 152.83 | 101.58 | 43.36 | 67.03 | 0.328 | 0.07 |
| 0045, lower LR | 0.3625 | 143.97 | 93.57 | 46.52 | 71.82 | 0.392 | 0.10 |
| 0046, KL ×10 | 0.3844 | 155.59 | 103.70 | 41.50 | 66.06 | 0.271 | 0.09 |
| 0047, 16×16 | 0.3688 | 151.28 | 100.15 | 42.14 | 68.36 | 0.339 | 0.12 |

The five-minute KID difference for 0045 against the local initialization was
+15.11 ± 1.04 (×1,000, one paired sampling SE). The class accuracy difference was
−10.70 ± 0.75 percentage points. The local models are competitive with the full
reference on controlled 10% noise, both in spatial concentration of errors and
in their magnitude. Their generation scores show the limits of these proxies.

Holding the **same FLUX.2 DiT checkpoint and draws** fixed, reverse FLUX.2's
latent normalization and pass the raw codes to different decoders. This is a
cross-decoding experiment. The last two rows measure compatibility with existing
FLUX.2 codes. The matched encoder and decoder results are in the table above.

| Decoder on the original five-minute DiT | FID | KID ×1k | Class % |
|---|---:|---:|---:|
| FLUX.2 full | 116.52 | 69.19 | 61.58 |
| FLUX.2 small | 118.13 | 70.85 | 60.59 |
| Initial local 8×8 | 144.40 | 100.04 | 58.83 |
| 0045 | 138.80 | 98.20 | 58.01 |

The two official encoders have identical bf16 encoder and quantization weights.
Switching to the official small decoder costs 1.60 FID. Changing normalization
and attention can introduce a much larger mismatch. See the [CPU pairing
experiment](../../research/ar09_vae/log.md#encoder-and-decoder-compatibility-before-training).
A new encoder and its adapted decoder should be assessed jointly.

### Update 2026-12-12 — how much of FLUX.2 can a pointwise map recover?

Use [linear transfer](../../research/ar09_vae/learnability/README.md#linear-transfer-across-encoders)
on the cached center crops. The first energy column is within-2×2 variation in the
latent grid divided by total feature energy. The second is the fraction in spatial
means. R² measures the energy explained in the target representation. The same
linear map is used in each band. Transfer accuracy uses the frozen FLUX.2 probe
on the predicted codes. Native accuracy fits a fresh classifier per representation.

| VAE | Finest % | Mean % | Finest R² | Mean R² | Overall R² | Transfer % | Native % |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 35.8 | 7.1 | 1 | 1 | 1 | 81.3 | 81.3 |
| Initial local 8×8 | 30.7 | 16.4 | 0.955 | 0.687 | 0.925 | 76.9 | 80.7 |
| 0022 | 65.9 | 4.2 | 0.179 | 0.001 | 0.139 | 17.4 | 50.7 |
| 0031 | 51.1 | 12.0 | 0.178 | 0.235 | 0.208 | 21.4 | 55.7 |
| 0034 | 66.6 | 4.4 | 0.206 | 0.070 | 0.155 | 16.6 | 44.5 |
| 0036 | 56.7 | 8.7 | 0.200 | 0.048 | 0.153 | 17.0 | 45.5 |
| 0043 | 59.4 | 7.2 | 0.181 | 0.059 | 0.143 | 16.6 | 43.7 |
| 0044 | 51.9 | 10.6 | 0.775 | 0.475 | 0.663 | 38.3 | 67.0 |
| 0045 | 46.8 | 12.6 | 0.826 | 0.588 | 0.752 | 51.3 | 71.8 |
| 0046 | 56.2 | 8.5 | 0.766 | 0.480 | 0.647 | 35.9 | 66.1 |
| 0047 | 51.2 | 10.9 | 0.780 | 0.515 | 0.674 | 40.1 | 68.4 |

More local variation appears after fine-tuning. 0045 preserves more of the original
codes than 0044, especially at medium scales and in the mean component. The
discrepancy between transfer and native classification shows that the drop in
transfer performance is only partly attributable to a loss of class information.
These outcomes motivate trying smaller changes to the encoder and directly
anchoring it to frozen features. A useful new representation can also differ
substantially from FLUX.2, so the primary learnability check remains direct generation.

### Spatial relationships on 500 training crops

The [spatial relationship probe](../../research/ar09_vae/learnability/README.md#spatial-relationships)
holds the patch grid fixed and compares pairwise token similarities. The two
correlation columns give the mean within-image Pearson correlation with a
frozen reference. The last column is mean absolute deviation of pairwise
cosine scores from DINOv2-S beyond 0.25.

| Encoder | DINOv2-S correlation | FLUX.2 correlation | DINO excess ↓ |
|---|---:|---:|---:|
| FLUX.2 full | 0.578 | 1 | 0.109 |
| Initial local 8×8 | 0.581 | 0.952 | 0.068 |
| 0022 | 0.280 | 0.373 | 0.129 |
| 0031 | 0.378 | 0.456 | 0.110 |
| 0034 | 0.230 | 0.364 | 0.161 |
| 0036 | 0.294 | 0.413 | 0.168 |
| 0043 | 0.294 | 0.411 | 0.149 |
| 0044 | 0.400 | 0.725 | 0.097 |
| 0045 | 0.447 | 0.797 | 0.085 |
| 0046 | 0.358 | 0.688 | 0.106 |
| 0047 | 0.406 | 0.733 | 0.095 |

FLUX.2 full and the local initialization give very similar correlations of patch
relationships relative to DINO. The difference in the excess measure reflects
a change in their absolute scores. Fine-tuning shifts both, with 0045 preserving
the most agreement among these four runs. Small changes in these measurements
cannot replace the short DiT experiment.

### Update 2026-12-12 — measuring the cost of changing the encoder

In round 14, the opt-in check ran after all four full Axis evaluations. The
five-minute and cross-decoding columns both use 15,136 updates of the 21.925M
DiT on Imagenette 128², EMA 0.999, 3,925 generations and 24 uniform Euler steps,
with no guidance or HFF. Each matched column uses a DiT trained on that encoder.
The last column instead holds the original FLUX.2 DiT draws fixed. Axis is
the 1,000-image standard 1024² roundtrip.

| Model | Axis patch_fid | Matched FID | KID ×1k | Class % | Ridge % | FLUX.2 linear R² | Cross FID |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 116.52 | 69.19 | 61.58 | 81.30 | 1 | 116.52 |
| Initial local 8×8 | 1.0446 | 129.68 | 78.47 | 57.22 | 80.66 | 0.925 | 144.40 |
| 0044 | 0.3626 | 152.83 | 101.58 | 43.36 | 67.03 | 0.663 | — |
| 0045 | 0.3625 | 143.97 | 93.57 | 46.52 | 71.82 | 0.752 | 138.80 |
| 0052, repeat 0045 | 0.3761 | 144.19 | 93.18 | 46.24 | 71.90 | 0.750 | 139.73 |
| 0053, encoder LR 1e-7 | 0.4581 | 125.51 | 77.03 | 54.50 | 79.29 | 0.903 | 138.56 |
| 0054, raw teacher MSE | 0.4351 | 124.13 | 77.04 | 56.97 | 79.54 | 0.942 | 134.37 |
| 0055, larger decoder | 0.3540 | 151.09 | 100.16 | 43.36 | 67.44 | 0.673 | 141.02 |

0054 adds 0.02 times mean squared error to a frozen original FLUX.2 encoder's
raw posterior means. It improves generation by 28.69 FID over its parent 0044
while giving back 0.0725 of the parent's patch_fid gain. 0053 and 0054 agree on
KID to 0.01×10⁻³. 0054 has higher class accuracy. The diagonal comparison
with original FLUX.2 samples shows why decoder compatibility is a separate
decision. The teacher enters only the training loss. Direct use with a
generator trained on original FLUX.2 codes is unsupported.

Between 0045 and its second VAE seed, 0052, the five-minute FID changes by
0.21 and the paired KID difference is −0.39 ± 0.52 (×1,000, one sampling SE).
This is a replication of the VAE training. The DiT initialization and random
draws were deliberately held fixed. The two-run difference does not quantify
the variation across independently initialized DiTs.

### Update 2026-12-12 — spatial alignment on screened data

The sampler for 0056 onward excludes all seven [shared photos](ar09_vae.md#data-audit-2026-12-12)
found in the audit. A replay verified zero affected training draws for all four
models. The teacher provides a training loss only. 0057 compares pairwise token
cosines after pooling the local code to 16×16, ignoring differences below 0.25
against DINOv2-S. 0058 uses the same loss with a FLUX.2 target and a 0.10 margin.
0059 subtracts the per-channel spatial mean of the residual before computing
squared error to the FLUX.2 posterior mean.

The [short benchmark](../../research/ar09_vae/learnability/README.md#five-minute-evaluation-in-later-vae-rounds)
uses the same 21.925M conditional DiT, EMA, uniform Euler with 24 steps, no
guidance or HFF, 3,925 generations per model at 128² and 15,136 updates.
The last two columns measure within-image token similarity correlations on
500 Imagenette training crops. Axis uses 1k images at 1024², posterior means
and raw weights.

| VAE | Axis patch_fid ↓ | DiT FID ↓ | KID ×1k ↓ | Class % | Ridge % | DINO | FLUX.2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 116.52 | 69.19 | 61.58 | 81.30 | 0.578 | 1.000 |
| 0054 direct, original sampler | 0.4351 | 124.13 | 77.04 | 56.97 | 79.54 | 0.550 | 0.963 |
| 0056 control | 0.3776 | 152.55 | 101.50 | 43.03 | 67.54 | 0.401 | 0.726 |
| 0057 DINOv2-S | 0.4140 | 137.72 | 88.01 | 49.20 | 76.33 | 0.562 | 0.800 |
| 0058 FLUX.2 | 0.4079 | 130.65 | 83.23 | 54.42 | 78.32 | 0.526 | 0.937 |
| 0059 centered | 0.4552 | 123.04 | 76.92 | 56.87 | 79.62 | 0.572 | 0.960 |

0057 raises DINO agreement more than 0058 but has worse generation FID. Adjacent
correlations are almost identical at 0.495 and 0.493. Both observations show
why individual representation statistics are insufficient for ranking.
0059 improves on control by 29.51 FID while losing 0.0776 patch_fid. Relative
to 0054 its KID difference is −0.12 ± 0.68 in the table units, and its class
accuracy difference is −0.10 ± 0.58 percentage points. These are one paired
sampling standard error with training held fixed. Neither comparison isolates
centering because the weight, training draws and number of updates also differ.

### Update 2026-12-12 — released KVAE and local FLUX.2 controls

The [KVAE-3.0 authors](https://arxiv.org/pdf/2611.36545#page=5) report FD-CLIP
of 13.66 vs FLUX.2's 13.63 at 100k updates and 12.72 vs 13.05 at 200k using
a 2B text-to-image model. A lower score is better. The change with training
time warrants checking more than the first five minutes here as well. This
experiment uses a smaller, class-conditional model, a different dataset and
Inception features. It tests transfer to a separate setting.

Use the released [KVAE-2D-3.0](https://huggingface.co/kandinskylab/KVAE-2D-3.0)
and the full FLUX.2 encoder and decoder as external controls. Both have global
paths. Compare each with two localized FLUX.2 training recipes and with local
initializations before fine-tuning. Axis v1 1k uses bf16 posterior means and
8-bit roundtrips at 1024². For generation, each row uses its own encoder,
DiT EMA 0.999 after 15,136 updates, and decoder. Use 3,925 Imagenette 128²
images, 24 uniform Euler steps, no guidance and no HFF. Ridge measures accuracy
of a classifier fitted on training latent means and standard deviations.
Class measures classification of generated images using Inception features.
All generation runs share the same initial DiT weights and random draws.

| Frozen VAE | Axis patch_fid ↓ | PSNR | DiT FID ↓ | KID ×1k ↓ | Class % | Ridge % | Neighbor corr |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 36.57 | 116.52 | 69.19 | 61.58 | 81.30 | 0.537 |
| KVAE-2D-3.0 | 1.7010 | 37.33 | 108.88 | 67.80 | 65.02 | 85.22 | 0.587 |
| Local initialization 8×8 | 1.0446 | 36.16 | 129.68 | 78.47 | 57.22 | 80.66 | 0.602 |
| Local initialization 16×16 | 1.0132 | 36.21 | 128.13 | 76.20 | 57.32 | 80.84 | 0.607 |
| Local initialization 32×32 | 0.9914 | 36.22 | 132.53 | 80.36 | 55.24 | 78.11 | 0.632 |
| 0063, FLUX.2 target | 0.4216 | 38.24 | 121.80 | 75.28 | 57.66 | 79.67 | 0.547 |
| 0074, no critic | 0.3376 | 39.00 | 151.95 | 100.26 | 42.19 | 66.75 | 0.321 |
| 0075, no critic and FLUX.2 target | 0.3981 | 38.54 | 121.40 | 74.38 | 57.20 | 79.69 | 0.547 |

KVAE's 7.64 point generation FID advantage over FLUX.2 comes with a class
accuracy gain of 3.44 ± 0.96 percentage points and a KID change of −1.39 ± 1.43
in table units. Uncertainties are one paired sampling standard error with the
class counts, validation features and trained networks fixed. The KID result
alone is inconclusive. The [earlier roundtrip](kvae_2d_3_0_roundtrip.md)
reproduces to its published precision. KVAE's poor reconstruction patch_fid
is compatible with strong five-minute generation. Its higher ridge score also
holds without running the decoder. These comparisons cannot isolate the effect
of its training loss from pretraining data or architecture.

The three initializations use the same calibrated local FLUX.2 pair with
the small decoder. At 128² the latent grid is only 16×16, so a 16×16 window
spans the image and a 32×32 window adds replicated border tokens. That limits
interpretation of context-size effects. The three fine-tunes use the full-size
decoder and 8×8 windows for both directions. 0074 and 0075 use the same screened
4KLSDB sampler, backbone, LR schedule and 30-minute cap. Adding the frozen
FLUX.2 raw-mean target at weight 0.02 in 0075 reduces generation FID by 30.55
and raises class accuracy by 15.01 ± 0.82 points. The share of standardized
code energy within 2×2 tiles drops from 52.4% to 35.0%. A fitted 1×1 projection
to FLUX.2 improves from R² 0.660 to 0.943. The cost is +0.0605 patch_fid and
4,120 fewer updates. Generation FID remains 4.87 above FLUX.2.

For the generated examples see `dev/ar09_vae/images/dit-5min/0075-kvae-0063-0074.png`.
The [AR09 phase log](../../research/ar09_vae/log.md) gives the per-run settings.

### Update 2026-12-12 — comparing screens with DiT FID

Use every fully trained AR09 run through 0075 with a matched five-minute DiT
and both external controls. This gives five from-scratch models including
the DCT control, 28 local FLUX.2 fine-tunes, FLUX.2 full and KVAE-2D-3.0.
The target is the Imagenette 128² generation FID after 15,136 updates with
the same EMA and 24 uniform Euler steps, no guidance or HFF. References,
samples and selection are those described above. Exclude local initializations
with no training. Some variants share almost all their weights, and the set
was selected through iterative research. Use these as descriptive Spearman
correlations. Negative coefficients mean that higher measurements accompany
better generation FID.

| Diagnostic | All 35 | 28 local FLUX.2 |
|---|---:|---:|
| Code drift from a one-pixel horizontal translation | +0.959 | +0.923 |
| Noise energy fraction near edges | −0.867 | −0.744 |
| Gain from gradient features at edges | −0.078 | +0.598 |
| Noise RMS on a uniform gray field | +0.787 | +0.825 |
| Predicted posterior width | −0.204 | +0.546 |
| Linear 2× prediction R² | −0.266 | −0.859 |
| Whitened linear 2× R² | −0.383 | −0.914 |
| Neighbor correlation on standardized latents | −0.911 | −0.927 |
| DINOv2-S token similarity agreement | −0.954 | −0.914 |
| 10-class latent ridge accuracy | −0.978 | −0.960 |
| Axis v1 1k roundtrip patch_fid | −0.097 | −0.568 |

For the translation screen use 16 fixed Axis crops at 256², CPU float32.
Compare posterior means from two crops one pixel apart, keeping the central
24×24 grid. Divide the difference by the per-channel standard deviation on
the unshifted crops and take RMS over all entries. No extra downstream
training is needed. FLUX.2 full gives 0.419, KVAE 0.379, 0074 0.664 and
0075 0.451. The [noise study](ar09_noise.md#why-flux2-errors-concentrate-at-edges)
measures how the decoder responds to independent 10% noise, using separate
crops for the edge analysis. Greater concentration near edges is associated
with better generation. The more specific statistic for a possible edge
displacement, based on a regression on gradients, is inconsistent.

Among 450 pairs separated by at least five FID, the lower one-pixel drift
picks the better generator in 446 and higher edge energy in 418. These
are overlapping comparisons. For example, 0074 and 0075 have similar
edge energy, 32.67% and 33.54%, despite a generation FID difference of 30.55.
The ridge screen uses labels from the same benchmark, giving it a task-specific
advantage. Freezing the first cohort through 0075 lets us separately check drift
and edge energy on the next eight fine-tunes. Explicitly optimizing a proxy
can change its relationship to downstream results.

```bash
.venv/bin/python -I scripts/analysis/ar09_vae/results.py
.venv/bin/python -I scripts/analysis/ar09_vae/predictors.py --through 75
```

Open `dev/ar09_vae/images/dit-predictors-0075.png`. With a later cutoff the
JSON in `outputs/analysis/ar09_vae/` adds results for subsequent models,
including separate groups by initialization. The historical table stays fixed.

#### Different crops and directions

Repeat the encoder screen with one-pixel translations right and down. Use
16 4KLSDB crops at 256² and 64 Imagenette validation photos cropped to 112².
The former come from the VAE training population. The latter are held out of
DiT training. Use the same CPU weights and re-estimate per-channel deviations
on the unshifted crops in each set. Discard four latent rows and columns per
side for 256² and three per side for 112². DiT FID comes from the same five-minute
Imagenette test as above. The Axis column repeats horizontal drift from the
original 16 photos. All drift columns report RMS in channel standard deviations.

| Encoder | DiT FID | Axis | 4KLSDB → | 4KLSDB ↓ | Imagenette → | Imagenette ↓ |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 116.52 | 0.419 | 0.344 | 0.368 | 0.381 | 0.383 |
| KVAE | 108.88 | 0.379 | 0.314 | 0.326 | 0.336 | 0.335 |
| 0022 | 201.60 | 0.886 | 0.831 | 0.876 | 0.810 | 0.807 |
| 0031 | 184.62 | 0.674 | 0.581 | 0.632 | 0.682 | 0.666 |
| 0034 | 193.64 | 0.740 | 0.641 | 0.713 | 0.663 | 0.675 |
| 0044 | 152.83 | 0.658 | 0.605 | 0.652 | 0.625 | 0.627 |
| 0054 | 124.13 | 0.451 | 0.372 | 0.398 | 0.399 | 0.400 |
| 0057 | 137.72 | 0.539 | 0.478 | 0.509 | 0.507 | 0.508 |
| 0059 | 123.04 | 0.408 | 0.343 | 0.369 | 0.370 | 0.373 |
| 0063 | 121.80 | 0.452 | 0.373 | 0.398 | 0.400 | 0.400 |
| 0074 | 151.95 | 0.664 | 0.610 | 0.658 | 0.629 | 0.634 |
| 0075 | 121.40 | 0.451 | 0.372 | 0.398 | 0.398 | 0.399 |
| Rank correlation with FID | — | +0.916 | +0.895 | +0.937 | +0.930 | +0.937 |

This checks whether the association survives changing the image content and
direction for the same models. Both 0059 and 0031 illustrate reversals.
0059 has less drift than FLUX.2 on Imagenette. 0031 has less than 0044 on
4KLSDB. FID favors FLUX.2 and 0044 respectively. Fitting a scalar displacement
toward the neighboring latent explains only 8–10% of one-pixel shift energy
for the two official references. That leaves substantial changes inside each
code beyond what simple linear interpolation accounts for.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10
.venv/bin/python -I scripts/analysis/ar09_vae/translations.py flux2 kvae 0022 0031 0034 0044 0054 0057 0059 0063 0074 0075
```

### Update 2026-12-12 — a noise-conditioned DINOv2-B probe

Use the [probe design in KVAE-3.0 §§3.1–3.3](https://arxiv.org/pdf/2611.36545#page=4).
A separate time-conditioned transformer maps the same stochastic sample as the
decoder to patch directions from a frozen DINOv2-B/14. Standardize the sample
across each training batch by channel, then interpolate toward Gaussian noise
by t drawn uniformly per example. The comparison at t=0 keeps posterior noise
and removes the extra interpolation. Optimize negative cosine similarity
jointly in the encoder and probe. Training omits a diffusion velocity target.

These runs start from the calibrated local full FLUX.2 pair with 8×8 windows.
Train on 4KLSDB for 30 minutes at batch four, 256². Keep 0074's L1, VGG,
Gram and mean KL objective and no adversarial training. 0079 adds the frozen
FLUX.2 mean target with weight 0.02 as in 0075. The 201.15M probe uses width
1152, depth eight, 16 heads, 2×2 patches, adaptive LayerNorm, a two-hidden-layer
projection and its own AdamW at 1e-4. The paper's pretraining budget, data and
VAE objective differ. This is a fixed-time fine-tuning ablation.

Axis uses 1k 1024² roundtrips with raw posterior means. Imagenette uses the same
15,136 updates of the 21.925M conditional DiT, EMA 0.999 and 3,925 generations,
24 uniform Euler steps, no guidance or HFF. DINO is the independent DINOv2-S
spatial agreement on 500 training crops. Ridge is fitted on latent statistics
and class accuracy is evaluated on generations.

| Model | Axis patch_fid ↓ | PSNR | DiT FID ↓ | KID ×1k ↓ | Class % | Ridge % | DINO |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 36.57 | 116.52 | 69.19 | 61.58 | 81.30 | 0.578 |
| KVAE-2D-3.0 | 1.7010 | 37.33 | 108.88 | 67.80 | 65.02 | 85.22 | 0.589 |
| 0074 no alignment | 0.3376 | 39.00 | 151.95 | 100.26 | 42.19 | 66.75 | 0.397 |
| 0075 FLUX.2 target | 0.3981 | 38.54 | 121.40 | 74.38 | 57.20 | 79.69 | 0.550 |
| 0076 noisy, 1.5 | 0.4717 | 38.10 | 127.37 | 81.05 | 53.10 | 80.54 | 0.619 |
| 0077 noisy, 0.15 | 0.3895 | 38.67 | 126.51 | 79.46 | 53.35 | 79.29 | 0.597 |
| 0078 t=0, 1.5 | 0.4784 | 38.02 | 125.01 | 78.30 | 56.23 | 81.58 | 0.605 |
| 0079 both targets, 1.5 | 0.4513 | 38.17 | 122.95 | 76.59 | 56.54 | 80.76 | 0.592 |

The probe improves generation over unaligned 0074 in each trial. Reducing
its weight tenfold improves patch_fid by 0.0822 while retaining the improvement
in generation. At equal weight 1.5, removing the added noise changes KID ×1k
by −2.75 ± 0.73 and class accuracy by +3.13 ± 0.62 percentage points. Those
are paired sampling uncertainties only. The t=0 run also completes 6.3%
more VAE updates. Combining the probe with the raw teacher in 0079 loses
0.0531 patch_fid and 1.55 generation FID vs 0075.

0076 has the highest DINO similarity and adjacent correlation (0.714), but
the largest generation FID of the probe variants. Its finest spatial band holds
22.1% of code energy, down from 52.4% for 0074 and 35.8% for the original
FLUX.2. 0078 exceeds FLUX.2's ridge accuracy by 0.28 percentage points but
has generation FID 8.49 higher. These observations limit the use of any one
of the screens as an optimization target.

Open `dev/ar09_vae/images/dit-5min/0075-0076-0077-0078-0079.png` for the
matched samples. The probe and the training teachers are excluded from all
exported model states and from the inference counts.

### Update 2026-12-12 — KL-regularized local KVAE representations

[Round 21](ar09_vae.md#update-2026-12-12--changing-the-kvae-encoder-and-decoder-together)
tests four local fine-tunes initialized from the published KVAE-2D-3.0.
The two R² columns use a separate pointwise linear fit on training center
crops to predict the specified reference codes. Evaluate explained variance
on 3,925 Imagenette validation images. Ridge uses the model's own codes.
Compare the same 15,136-update DiT, EMA 0.999, 3,925 generations at 128²,
24 uniform Euler steps, no guidance or HFF. Axis v1 1k uses bf16 raw weights
and posterior means at 1024².

| Model | Axis patch_fid ↓ | DiT FID ↓ | KID ×1k ↓ | Class % | Ridge % | R² to FLUX.2 | R² to KVAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 116.52 | 69.19 | 61.58 | 81.30 | 1 | 0.691 |
| KVAE-2D-3.0 | 1.7010 | 108.88 | 67.80 | 65.02 | 85.22 | 0.694 | 1 |
| 0074 local FLUX.2 | 0.3376 | 151.95 | 100.26 | 42.19 | 66.75 | 0.660 | 0.454 |
| 0075 FLUX.2 target | 0.3981 | 121.40 | 74.38 | 57.20 | 79.69 | 0.943 | 0.669 |
| 0080 local KVAE | 0.3781 | 138.01 | 90.97 | 49.32 | 72.38 | 0.509 | 0.723 |
| 0081 lower LR | 0.4487 | 120.69 | 75.10 | 57.15 | 79.44 | 0.604 | 0.876 |
| 0082 KVAE target | 0.4453 | 115.78 | 71.96 | 59.39 | 82.60 | 0.663 | 0.950 |
| 0083 DINO probe | 0.4364 | 120.16 | 75.22 | 57.68 | 82.27 | 0.632 | 0.897 |

The first local result below FLUX.2 in both FIDs is 0082. Relative to FLUX.2
full, its generation FID is lower by 0.74 but KID ×1k is higher by 2.77 ± 1.42
and class accuracy is lower by 2.19 ± 0.97 percentage points. All uncertainty
estimates here are one sampling SE with the generators fixed. Against the
original KVAE, its KID ×1k is higher by 4.16 ± 0.73 and its class accuracy is
lower by 5.63 ± 0.63 points. The 0082 gains over 0080 come with worse
roundtrip patch_fid and a lower reconstruction PSNR. In both families
preserving the corresponding encoder's codes helps the short generator.
A common 1×1 transform across the two reference families explains less of
their finest spatial band (R² 0.506 to KVAE and 0.520 to FLUX.2) than their coarser bands.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12
.venv/bin/python -I research/ar09_vae/learnability/transfer.py --target kvae kvae flux2 0074 0075 0080 0081 0082 0083
.venv/bin/python -I research/ar09_vae/learnability/quick_report.py --compare-to 0082 kvae 0075 0083
```

Open `dev/ar09_vae/images/dit-5min/0082-kvae-0075-0083.png`. A separate
30-minute four-way run changes DiT initialization and training draws to
test whether the 0075 and 0082 ordering persists.

### Update 2026-12-12 — eight later models check the screens

Freeze the [first 35-model comparison](#update-2026-12-12--comparing-screens-with-dit-fid)
through 0075. Repeat the same measurements for 0076–0079, FLUX.2 conversions
with a DINOv2-B probe, and 0080–0083, local KVAE conversions. Generation is the
matched 15,136-update Imagenette 128² DiT test with 3,925 generations per
model, EMA 0.999 and 24 uniform Euler steps, no guidance or HFF.
The table reports Spearman correlation with generation FID. For the last
column, restrict to model pairs separated by at least five FID and count how
often the stated direction picks the lower generation FID.

| Screen | First 35 | Later 8 | 0076–79 | 0080–83 | Correct of 15 |
|---|---:|---:|---:|---:|---:|
| One-pixel drift ↓ | +0.959 | +0.024 | −0.400 | +0.800 | 9 |
| Error energy near edges ↑ | −0.867 | −0.690 | −0.200 | −0.400 | 12 |
| Latent class ridge ↑ | −0.978 | −0.786 | −0.600 | −1.000 | 14 |
| Axis v1 1k patch_fid ↓ | −0.097 | −0.095 | 0.000 | −0.400 | 5 |

On the later models, one-pixel drift loses its previous strong association
with DiT quality. 0076 has the smallest drift (0.291 vs FLUX.2 0.419) and
higher linear 2× R² (0.666 vs 0.606), yet its generation FID is 127.37 vs
116.52. 0082 has drift 0.418 and R² 0.608. The edge-energy and class screens
retain some association across the eight. Twelve of the 15 qualifying pairs
span the two initialization families. The other three are all within the
KVAE group. No pair within the DINO probe group is five FID apart.
The two subgroups have only four models each, so avoid extrapolating their
coefficients. Retain all three diagnostics and prioritize direct evaluations.

```bash
.venv/bin/python -I scripts/analysis/ar09_vae/predictors.py --through 83
```

Open `dev/ar09_vae/images/dit-predictors-0083.png` for the two cohorts.

### Update 2026-12-12 — a second four-way 30-minute comparison

Select 0075 and 0082, the strongest short generation FID from each local
initialization through round 21. Compare with the released full FLUX.2 and
KVAE-2D-3.0. All models use their own encoder and decoder. Repeat the
[original Imagenette protocol](#2026-12-12--design) with DiT training seed
911. All four initial weight hashes match (`0bf3e3910247e7…`). Each checkpoint
agrees across the four runs on update count, elapsed training seconds, and
a fingerprint of the random draws. With 87,104 matched updates of batch 192
they see 16,723,968 training examples in 1,800.72 training seconds.
Validation uses the same class counts, seed 810 and 3,925 generations per
checkpoint, EMA 0.999 and 24 uniform Euler steps, no guidance or HFF.

The first time point in this comparison has 14,624 updates. Earlier fixed-work
runs used 15,136 and a different training seed. Compare the four rows within
each protocol. The elapsed-time experiment gives this **generation FID** curve.

| VAE | 5 min | 10 min | 15 min | 20 min | 25 min | 30 min |
|---|---:|---:|---:|---:|---:|---:|
| Updates | 14,624 | 29,088 | 43,568 | 58,176 | 72,688 | 87,104 |
| FLUX.2 full | 113.76 | 92.92 | 80.39 | 75.38 | 71.45 | 69.39 |
| KVAE-2D-3.0 | 108.15 | 87.82 | 77.70 | 73.91 | 69.85 | 67.39 |
| 0075 | 120.59 | 99.21 | 87.81 | 82.89 | 78.59 | 75.82 |
| 0082 | 116.14 | 95.80 | 86.72 | 81.40 | 75.12 | 73.35 |

The original KVAE leads this FID comparison at all six time points.
Its final difference from FLUX.2 is −2.00. KID and class accuracy are
close. 0082 leads 0075 by 2.47 at the end and trails FLUX.2 by 3.96.
Its earlier small FID advantage over FLUX.2 did not repeat. The two
local models both have markedly lower Axis roundtrip patch_fid than
either official model. That advantage also holds on whole-image
Imagenette roundtrip FID for this pair of local candidates.

At 30 minutes, compare KID and class-accuracy changes against the same
FLUX.2 draws. The ± values give one paired sampling standard error with
training and the real features fixed. Roundtrip is Imagenette validation
FID at 128². Jump measures excess coherent steps on smooth regions, in
percentage points. The held-out real data has 0.764 points of excess.

| VAE | Roundtrip | KID ×1k | ΔKID ×1k | Class % | Δclass pp | Jump pp | Nearest train cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 2.761 | 32.33 | — | 80.38 | — | 0.220 | 0.774 |
| KVAE-2D-3.0 | 3.420 | 33.20 | +0.87 ± 1.10 | 80.64 | +0.25 ± 0.83 | 0.089 | 0.779 |
| 0075 | 2.630 | 38.00 | +5.67 ± 0.60 | 77.30 | −3.08 ± 0.58 | 0.001 | 0.771 |
| 0082 | 2.724 | 37.05 | +4.72 ± 1.10 | 77.86 | −2.52 ± 0.85 | 0.027 | 0.774 |

With a new sampling seed and two time-shift settings the FID order is
unchanged. All scores below use the same trained EMA at 30 minutes and
24 Euler steps with the same labels.

| VAE | Uniform 810 | Uniform 811 | Shift 0.5 | Shift 2 |
|---|---:|---:|---:|---:|
| FLUX.2 full | 69.39 | 70.25 | 72.48 | 66.08 |
| KVAE-2D-3.0 | 67.39 | 66.77 | 72.04 | 64.01 |
| 0075 | 75.82 | 76.56 | 80.24 | 72.04 |
| 0082 | 73.35 | 72.51 | 78.22 | 69.77 |

Use the [separate comparison directory option](../../research/ar09_vae/learnability/README.md#repeating-the-30-minute-comparison).
All data for seed 910 stay in their original locations.

```bash
export AR09_DIT_COMPARISON=flux2,kvae,0075,0082 AR09_DIT_SEED=911
bash research/ar09_vae/learnability/run.sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10
for task in analyze classes edges; do
    .venv/bin/python -I "research/ar09_vae/learnability/$task.py"
done
```

Open `dev/ar09_vae/images/dit-comparisons/flux2-kvae-0075-0082-seed911/` for
`dit-fid.png`, `dit-05min.png` through `dit-30min.png`, `dit-roundtrip.png`,
`dit-classes.png` and `dit-neighbors.png`.

#### CLIP evaluation of the same generation draws

Use the [OpenAI CLIP ViT-L/14 checkpoint](https://huggingface.co/openai/clip-vit-large-patch14)
and the [documented CPU calculation](../../research/ar09_vae/learnability/README.md#comparing-with-clip-features).
The generated inputs are the exact saved 8-bit RGB images from the seed 911
comparison. Use all 3,925 generations per model at 30 minutes, EMA, 24 uniform
Euler steps and no guidance or HFF. Distance uses 768-dimensional projected
vectors, and unit distance repeats it after normalizing each vector to unit
length. Class prediction uses one fixed text prompt per class. These distances
are specific to Imagenette and this feature convention. The paper's
[2B text-to-image comparison](https://arxiv.org/pdf/2611.36545#page=5)
uses a different dataset and setting.

| Model | Inception FID ↓ | CLIP distance ↓ | Unit distance ↓ | CLIP class % | Δclass pp vs FLUX.2 |
|---|---:|---:|---:|---:|---:|
| Class-matched real training images | 11.69 | 5.02 | 0.0152 | 99.59 | — |
| FLUX.2 full | 69.39 | 120.10 | 0.3314 | 70.57 | — |
| KVAE-2D-3.0 | 67.39 | 128.05 | 0.3608 | 70.37 | −0.20 ± 0.91 |
| 0075 | 75.82 | 150.69 | 0.4299 | 64.82 | −5.76 ± 0.67 |
| 0082 | 73.35 | 148.40 | 0.4251 | 64.74 | −5.83 ± 0.92 |

FLUX.2 has a lower CLIP distance in both conventions. KVAE leads in
Inception FID. The class accuracies of the two released models are within
one paired sampling SE. CLIP validation accuracy on the real photos is
99.46%. 0082 has better generation distance than 0075 under both feature
extractors while giving very similar CLIP class accuracy. This small
experiment supports retaining both released references. The inference time
of 0075, reconstruction quality of 0074, and generation performance of
0082 each matter for different downstream uses.

Open `dev/ar09_vae/images/dit-comparisons/flux2-kvae-0075-0082-seed911/dit-clip.png`.

##### Stability to leaving out groups of samples

The [paired omission test](../../research/ar09_vae/learnability/README.md#comparing-with-clip-features)
divides the draws into 20 approximately equal groups stratified by the ten
classes. Recompute each distance after removing the same one group from all
models. Validate the calculation on the full sample against the original
numbers first. The following differences use the same fixed real validation
set. The ± values give an approximate delete-group jackknife standard error.
They concern generated draws conditional on these weights and sample size.
Neither additional training seeds nor a new validation dataset are included.

| Difference | Inception FID | Range after omission | CLIP distance | Range after omission |
|---|---:|---:|---:|---:|
| KVAE minus FLUX.2 | −2.00 ± 0.99 | −2.54 to −1.70 | +7.94 ± 1.10 | +7.41 to +8.50 |
| 0075 minus FLUX.2 | +6.43 ± 0.92 | +5.93 to +6.83 | +30.58 ± 0.48 | +30.40 to +30.77 |
| 0082 minus FLUX.2 | +3.96 ± 1.21 | +3.26 to +4.36 | +28.30 ± 0.95 | +27.90 to +28.75 |
| 0082 minus 0075 | −2.47 ± 1.29 | −2.96 to −1.91 | −2.29 ± 0.90 | −2.61 to −1.89 |

All 20 omissions preserve the original ranking in each space. The reversal
between the two reference models persists, even after normalizing vectors
for the full CLIP check. These dependent omissions cannot quantify how
often the ordering would repeat in a fresh training run.

### Update 2026-12-12 — edge concentration on 40 subsequent runs

Keep the [original group](#update-2026-12-12--comparing-screens-with-dit-fid)
through 0075 fixed. Repeat the comparisons on every run from 0076 through
0115. The target is generation FID from the 21.925M Imagenette DiT after
15,136 updates, EMA 0.999 and 3,925 generations using 24 uniform Euler steps
without guidance or HFF. FLUX.2 full and KVAE-2D-3.0 score 116.52 and 108.88.
The [noise test](ar09_noise.md#why-flux2-errors-concentrate-at-edges) uses
24 training crops and 10% channel-scaled noise. Reconstruction uses the raw
VAE, posterior mean on Axis v1 1k at 1024², one decode and no HFF.

Spearman correlations with generation FID are shown below. A negative value
means a higher measurement accompanies a better generation score. The last
column counts pairs where higher edge concentration accompanies lower FID,
among pairs differing by at least five FID. Models can share both their
initialization and most of their training recipe, and pairs overlap.

| Group | Count | Edge energy | One-pixel drift | Ridge accuracy | patch_fid | Pairs |
|---|---:|---:|---:|---:|---:|---:|
| Original group | 35 | −0.867 | +0.959 | −0.978 | −0.097 | 418 / 450 |
| Later group | 40 | −0.935 | +0.719 | −0.945 | +0.064 | 575 / 607 |
| Later with patch_fid below 1 | 38 | −0.932 | +0.873 | −0.943 | −0.092 | 508 / 531 |
| Later local FLUX.2 fine-tunes | 25 | −0.904 | +0.822 | −0.873 | −0.468 | 194 / 205 |
| Later local KVAE fine-tunes | 8 | −0.190 | +0.571 | −0.755 | −0.619 | 6 / 7 |
| Later scratch, all | 7 | +0.393 | −0.429 | +0.893 | +0.964 | 4 / 14 |
| Later scratch, WiT only | 5 | −0.600 | +0.600 | +0.800 | +0.900 | 3 / 4 |

The edge response distinguishes large changes of representation and tracks
the FLUX.2 fine-tunes well. It is less decisive within narrower comparisons.
The two weak random FLUX.2 controls concentrate more error at edges than
the WiTs and generate worse images. Excluding them barely changes the
aggregate coefficient, even though their inclusion reverses the association
within the seven scratch runs. Keep direct tests for new architectures.

```bash
.venv/bin/python -I scripts/analysis/ar09_vae/results.py --minutes 30
.venv/bin/python -I scripts/analysis/ar09_vae/predictors.py --through 115
```

The chart is `dev/ar09_vae/images/dit-predictors-0115.png`.

### Update 2026-12-12 — aligning local WiTs from scratch

Four direct distillation tests start with the 4.658M WiT from 0113, batch
16, seed 0, 256² 4KLSDB crops, LR 0.0003, L1 + 0.25 × (VGG + 0.6 × Gram),
KL 0.0001 and no critic or DCT. On the first four training images in each
batch, match the teacher's raw posterior means by squared error. The frozen
encoder contributes to the 30-minute clock. The resulting models have no
teacher at inference. The untreated parent takes 25,400 VAE steps, compared
with 18,888–21,024 for the four variants.

The reconstruction measure is Axis v1 1k patch_fid at 1024², raw VAE
weights, bf16 posterior mean, one decode and no HFF. Generation uses the
21.925M Imagenette DiT at 128², 15,136 updates, EMA 0.999 and 3,925
generations with 24 uniform Euler steps, no guidance or HFF. Class is
nearest-center accuracy on generated images. Ridge uses the channel means
and standard deviations of real codes. Edge is the fraction of noise
energy at high-contrast pixels in the [10% test](ar09_noise.md#why-flux2-errors-concentrate-at-edges).
R² uses a fitted 1×1 affine projection to each reference on Imagenette.

| VAE | Teacher | Weight | patch_fid ↓ | DiT FID ↓ | Class % | Ridge % | Edge % | R² to FLUX.2 | R² to KVAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | — | — | 0.7150 | 116.52 | 61.58 | 81.30 | 33.82 | 1.000 | 0.691 |
| KVAE-2D-3.0 | — | — | 1.7010 | 108.88 | 65.02 | 85.22 | 35.91 | 0.694 | 1.000 |
| 0113 | — | — | 0.7280 | 191.38 | 22.73 | 43.31 | 12.25 | 0.145 | 0.138 |
| 0116 | FLUX.2 | 0.02 | 0.9741 | 179.71 | 28.10 | 59.41 | 16.72 | 0.400 | 0.363 |
| 0117 | FLUX.2 | 0.10 | 1.6969 | 168.63 | 35.03 | 67.03 | 23.19 | 0.630 | 0.500 |
| 0118 | KVAE | 0.02 | 0.8133 | 180.92 | 26.83 | 54.19 | 13.78 | 0.274 | 0.292 |
| 0119 | KVAE | 0.10 | 1.1632 | 172.57 | 31.36 | 63.77 | 18.60 | 0.415 | 0.492 |
| 0106 local fine-tune | FLUX.2 | 0.02 | 0.3029 | 123.76 | 56.18 | 79.52 | 33.35 | 0.935 | 0.664 |
| 0089 local fine-tune | KVAE | 0.02 | 0.4160 | 119.10 | 58.50 | 82.65 | 33.55 | 0.631 | 0.892 |

All four interventions improve generation and hurt reconstruction relative
to 0113. At 0.10, the change in KID ×1k compared to 0113 is −27.61 ± 1.50
for FLUX.2 and −26.37 ± 1.46 for KVAE (paired standard errors). The weaker
KVAE loss gives up the least reconstruction quality. A coefficient of 0.10
is a stronger penalty in absolute terms for FLUX.2 because the teachers
have different signal scales. The last two rows also change architecture,
initialization, batch size, learning rate, teacher coverage and texture
weight. They show how much progress is still needed on scratch models.

The [context test](ar09_vae.md#2026-12-12--how-much-teacher-context-is-unavailable-to-a-local-student)
gives a separate direct error measurement without fitting new coordinates.
The CPU noise comparison is `dev/ar09_vae/images/round30-errors-8x.png`.
Matched generations are in
`dev/ar09_vae/images/dit-5min/0113-0116-0117-0118-0119.png`.

### Update 2026-12-12 — Does channel mixing explain the gap?

A classifier using one standard deviation per channel is sensitive to
rotations. A rotation can move signal into correlations between channels
that the classifier never sees. Repeat the Imagenette 128² experiment
with a probe that keeps every channel pair.

Use the same frozen VAEs and center-crop codes as the original probe.
Use 9,469 training and 3,925 validation images. Fit one whitening matrix
from the training set's 32×32 covariance over all latent sites. For each
photo, compute its mean vector and the covariance across its 256 sites.
Pack the symmetric matrix into 528 coefficients with the off-diagonal
entries scaled by √2 to preserve Frobenius inner products. Center both
feature blocks using training-set values, and divide each block by a
single training RMS. Fit ten ridge outputs from all 560 features with
the same 0.01 penalty on the mean squared objective. No teacher or labels
enter the whitening or the VAE during this check.

After whitening, any common invertible linear change of channel
coordinates reduces to an orthogonal change. The mean vectors rotate
and the covariance matrices transform by orthogonal conjugation. Both
preserve inner products and ridge scores. As a numerical check, rotate
each model and rescale by factors between 0.1 and 10 before repeating
the entire fit. The largest score change over 79 VAEs was 1.1e−12 in
float64. This argument concerns a common pointwise change of channels.
It does not cover nonlinear changes, mixing spatial sites, or rounding
in any new latent cache.

The two half-width probes use separate sets of 16 directions. Sort the
whitened directions by the variance of their per-image spatial means,
using the training split alone. Fit a separate covariance classifier
on each half. All class results are top-1 percentages on the same
validation photos. The last column is a different task, 3,925 samples
from each model's 21.925M DiT, EMA 0.999 after 15,136 updates, 24 uniform
Euler steps, no guidance or HFF.

| VAE | Original probe | Full covariance | First 16 | Last 16 | DiT FID ↓ |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 81.30 | 90.19 | 83.06 | 73.04 | 116.52 |
| KVAE-2D-3.0 | 85.22 | 92.20 | 86.62 | 71.69 | 108.88 |
| 0103 local FLUX.2 | 72.25 | 83.82 | 79.31 | 61.76 | 140.84 |
| 0106 local FLUX.2 + teacher | 79.52 | 88.10 | 83.75 | 67.72 | 123.76 |
| 0089 local KVAE + teacher | 82.65 | 90.60 | 84.10 | 69.63 | 119.10 |
| 0113 WiT | 43.31 | 48.43 | 46.83 | 35.44 | 191.38 |
| 0117 WiT + FLUX.2 | 67.03 | 78.70 | 73.58 | 59.36 | 168.63 |
| 0119 WiT + KVAE | 63.77 | 73.96 | 69.04 | 54.06 | 172.57 |

An invertible linear change alone cannot close 0113's 41.76 ± 0.84
percentage point deficit to FLUX.2 on this probe. FLUX.2 supervision
reduces it to 11.49 ± 0.59. The uncertainty is one paired standard error
over validation photos, conditional on the trained weights. With 0089
the measured difference is +0.41 ± 0.41 points. The difference in
generation FID still favors the released FLUX.2 reference by 2.58.
A classification tie does not establish a generation tie.

Across the 77 numbered AR09 runs through 0119 with measured generation
FID, Spearman correlation with the original and new class probes is
−0.974 and −0.975. Among the 44 numbered runs from 0076 through 0119
it is −0.957 and −0.967. With only 13 scratch models excluding DCT
and random FLUX.2 controls, it is −0.808 and −0.588. Keep the faster
original probe and use the new one when changing the latent basis or
diagnosing a large gap. Neither probe directly tests another dataset.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/channel_probe.py" --check flux2 kvae 0103 0106 0089 0113 0117 0119
.venv/bin/python -I "$folder/channel_comparison.py"
```

The chart is `dev/ar09_vae/images/channel-probe-30min.png`. To reproduce
the rank coefficients, pass all the VAE names with `dit_fid_5min` in
`results_30min.csv` through 0119 to the first command.

## Update 2026-12-13 — which KVAE channels carry information about the image?

We wanted a training target that preserves KVAE's advantage in generation,
while leaving more freedom for the scratch VAE to reconstruct detail.
Two complementary linear combinations of its channels have very different
properties. Both still matter for decoding.

**Defining the two halves.** Use raw posterior means of the released
KVAE-2D-3.0 at 256² on CPU, fp32. Center and whiten 32 channels using
the same 128 screened 4KLSDB crops as the
[teacher map](../../research/ar09_vae/instruction.md#local-mapping-for-a-training-only-teacher).
Predict the whitened code at each site by ridge regression from the
corresponding 8×8 RGB tile, regularization 1e−6 on mean squared error.
Rotate the whitened channels to the eigenvectors of the covariance
of the predictions. Sort by decreasing eigenvalue. The first 16 directions
are the easiest to predict this way. The last 16 are the hardest. This
is a change of basis, with no spatial mixing. The two halves are
uncorrelated on the calibration data. The split uses no class labels,
Imagenette photos or Axis samples.

Repeating the fit on two random, disjoint halves of 64 training crops
gives 90.2% overlap of the two 16-dimensional subspaces. This is the
mean squared cosine of their principal angles, in the joint 128-crop
covariance metric. The last 24 directions give 97.3% overlap.
The CPU teacher means agree with a separate encoding on 16 crops to a
relative RMS of 1.4e−6.

**Linear readouts.** Fit a map back to 8×8 RGB on the 128 training crops.
On 32 other 4KLSDB crops, score the reduction in squared error of the
within-tile detail, subtracting each channel's tile mean. The baseline
always predicts the training-set average RGB tile. A neighborhood of
3×3 codes can use the neighbors to reconstruct the center tile. The
95% intervals resample all pixels of a photo together, 5,000 replicates,
seed 4137. Separately fit the [full covariance class
probe](#update-2026-12-12--does-channel-mixing-explain-the-gap) on
Imagenette 128² from the selected channels, after accounting for the
wrapper scale and DiT standardization. The all-channel result reproduces
every original prediction on the 3,925 validation photos.

| KVAE directions | Class accuracy % | Detail reduction %, 1×1 | Detail reduction %, 3×3 | 95% interval, 3×3 |
|---|---:|---:|---:|---:|
| All 32 | 92.20 | 30.30 | 49.57 | 45.09 to 53.69 |
| First 16 | 73.32 | 30.16 | 48.13 | 43.67 to 52.24 |
| Last 16 | 87.80 | 0.18 | 4.26 | 3.17 to 5.50 |
| Random 16 | — | 13.65 | 32.35 | 28.70 to 35.89 |
| First 8 | 50.34 | 28.46 | 45.31 | 40.83 to 49.42 |
| Last 24 | 91.06 | 1.91 | 8.98 | 7.17 to 10.87 |

**What the actual decoder does.** Feed back modified codes after
inverting the transformation. Zero a half by setting it to its fitted
mean. Swap it by using the preceding photo in the 32-photo list, with
wraparound. Apply independent Gaussian noise at 10% of the training
standard deviation in whitened coordinates. The two isolated noise
tests use the same draw. Use raw KVAE weights, posterior means, a
single decode, no sampler or HFF. Clamp RGB to [0,1] before scoring
without byte rounding. Source PSNR compares against the original.
Response RMS pools squared changes against the unmodified decode
over the 32 images and is in byte units.

| KVAE intervention | Source PSNR dB | Raw latent change RMS | Response RMS |
|---|---:|---:|---:|
| None | 36.67 | 0 | 0 |
| First 16 noisy | 35.17 | 0.0524 | 2.50 |
| Last 16 noisy | 36.35 | 0.0782 | 1.44 |
| Both noisy | 34.96 | 0.0941 | 2.86 |
| Keep only first 16 | 24.82 | 0.7717 | 15.79 |
| Keep only last 16 | 11.99 | 0.5369 | 68.82 |
| Swap last 16 | 23.20 | 1.0765 | 18.67 |

Noise in the last 16 changes RGB less in all 32 cases, even though its
RMS in the raw latent coordinates is larger. Both groups put about
29–30% of the perturbation energy near edges. The first 16 alone give
a coarse version of the scene. The last 16 alone give mostly gray
images with outlines. Removing either group damages the image. In
particular, poor linear recovery of pixels from the last 16 coexists
with a large contribution to nonlinear decoding. These interventions
also change the joint distribution of the channels. They cannot
establish an exclusive semantic or texture role.

**Transfer into local students.** Fit a single affine map per site from
each frozen VAE on Imagenette training codes to standardized KVAE codes.
Project into the same directions, accounting for the original channel
scales. R² here normalizes by validation variance about the validation
mean. Normalizing by the second moment about the training mean instead
reproduces existing [transfer](../../research/ar09_vae/learnability/transfer.py)
results within 2e−6. Include the same 30-minute VAE checkpoints and
15,136-update EMA DiTs as the other short tests, 24 uniform Euler steps,
no guidance or HFF. FLUX.2 and KVAE are the released references.

| Source VAE | First 16 R² | Last 16 R² | DiT FID ↓ |
|---|---:|---:|---:|
| KVAE | 1.000 | 1.000 | 108.88 |
| FLUX.2 | 0.525 | 0.607 | 116.52 |
| 0089 local KVAE | 0.920 | 0.870 | 119.10 |
| 0103 local FLUX.2 | 0.509 | 0.415 | 140.84 |
| 0106 aligned local FLUX.2 | 0.516 | 0.574 | 123.76 |
| 0124 stronger texture | 0.509 | 0.452 | 137.50 |
| 0125 mapped teacher | 0.531 | 0.594 | 125.17 |
| 0123 wide WiT | 0.362 | 0.027 | 192.31 |
| 0127 wide WiT + KVAE | 0.606 | 0.405 | 170.35 |

Over 85 numbered runs with a five-minute result through 0127,
Spearman correlations with DiT FID were −0.779 on the first half,
−0.953 on the last half and −0.958 on the full whitened representation.
Among 55 local FLUX.2 students they were −0.467, −0.949 and −0.963.
Among 19 scratch models excluding DCT and random local FLUX.2 they were
−0.868, −0.935 and −0.925. These are exploratory associations within
one benchmark. In particular 0127 already beats FLUX.2 at predicting
the first half and is much worse at generating images. Test partial
alignment directly before recommending it.

The workspace PNGs are `dev/ar09_vae/images/kvae-subspaces.png`
and `dev/ar09_vae/images/kvae-directions-30min.png`.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=14 MKL_NUM_THREADS=14
folder=scripts/analysis/ar09_vae
.venv/bin/python -I scripts/data/calibrate_ar09_subspace.py
.venv/bin/python -I "$folder/channel_probe.py" --check kvae
.venv/bin/python -I "$folder/teacher_subspace.py"
.venv/bin/python -I "$folder/subspace_context.py"
.venv/bin/python -I "$folder/subspace_decode.py"
.venv/bin/python -I "$folder/subspace_transfer.py" --minutes 30
.venv/bin/python -I "$folder/subspace_chart.py" --minutes 30
```

## Update 2026-12-13 — latent changes during two-hour VAE training

Use the raw VAE snapshots from the [matched duration study](ar09_vae.md#2026-12-13--matching-30-and-120-minute-training).
The following probes use CPU float32 posterior means with no sampler or HFF.
Four entries denote 30, 60, 90 and 120 minutes of the **same** training
run. The first point still uses the maximum learning rate. The reference
VAEs retain their released weights.

* Fit the same channel-mean and standard-deviation ridge classifier at
  each snapshot on a smaller balanced subset of Imagenette 128². Use
  128 training and 96 validation photos per class, with generator seed
  272 and a ridge of 0.01 times the number of training photos on
  standardized features. This subset has 960 validation images, distinct
  from the full diagnostic and the generation FID.
* On 4KLSDB 256², fit a pointwise map from the student to raw KVAE
  means on the 128 training crops used for the channel projections.
  Use an intercept and a ridge of 1e−5 times the diagonal of the
  centered cross-product matrix. Score explained variance relative to
  the training mean on the 32 crops held out from the fit, after
  projection into the [last 16 KVAE directions](#update-2026-12-13--which-kvae-channels-carry-information-about-the-image).
  These are training data for the VAE. The split holds out photos for
  the map and channel selection only. No class labels enter this fit.
* The final column uses the full five-minute Imagenette DiT test on
  the finished VAEs, as specified in the duration study.

| VAE | Class probe % | Last 16 R² | DiT FID ↓ |
|---|---|---|---:|
| FLUX.2 full | 77.40 | 0.593 | 116.52 |
| KVAE-2D-3.0 | 82.92 | 1.000 | 108.88 |
| 0128 | 70.31 / 66.88 / 65.62 / 65.73 | 0.403 / 0.362 / 0.337 / 0.328 | 149.31 |
| 0129 | 75.31 / 75.10 / 75.00 / 75.21 | 0.550 / 0.552 / 0.554 / 0.555 | 124.32 |
| 0130 | 41.77 / 42.81 / 42.29 / 42.60 | 0.014 / 0.014 / 0.014 / 0.014 | 189.28 |
| 0131 | 63.23 / 65.83 / 68.96 / 70.73 | 0.453 / 0.581 / 0.661 / 0.700 | 154.00 |

From 30 to 120 minutes, paired changes in classification accuracy are
−4.58 ± 0.98, −0.10 ± 0.40, +0.83 ± 1.19 and +7.50 ± 1.36
percentage points in run order. The ± values give one SE over the
960 validation images. In 0128 the first 16 directions retain almost
the same R² throughout, from 0.465 to 0.465. Much of the decline is
specific to the other half. In 0131 both halves improve, with first-half
R² increasing from 0.621 to 0.782.

The matched short parents 0124, 0106, 0123 and 0127 score 0.410,
0.550, 0.013 and 0.458 on the same last-16 test. A separate pointwise
fit on the full Imagenette crops at the long endpoints gives R² of
0.354, 0.576, 0.029 and 0.639. See
`dev/ar09_vae/images/kvae-directions-120min.png`. On this second
dataset 0131 again recovers more of the selected KVAE features than
0129 and FLUX.2, yet has worse generation FID than either.
Supervising a teacher can raise a score that tests agreement with that
teacher. Use independent downstream tests to decide how useful the
representation is.

The trajectory chart `dev/ar09_vae/images/curves/latents-0128-0129-0130-0131.png`
adds the same 16 fixed 4KLSDB crops used for the context check. In
0130 the eight-pixel error-gradient boundary ratio rises from 0.970
through 1.028 and 1.092 to 1.121 at 10% per-channel noise. In 0131 the
corresponding ratios are 1.030, 1.070, 1.055 and 1.026. These subsets
agree in direction with the [independent 1024² check](../../research/ar09_vae/log.md#round-33--axis-v1-1k-120-minutes).
They use different crops and noise draws.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
folder=scripts/analysis/ar09_vae
models=(0128 0129 0130 0131)
.venv/bin/python -I "$folder/latent_curve.py" flux2 kvae "${models[@]}"
.venv/bin/python -I "$folder/subspace_checkpoints.py" flux2 kvae "${models[@]}"
.venv/bin/python -I "$folder/subspace_checkpoints.py" 0124 0106 0123 0127 --minutes 30
.venv/bin/python -I "$folder/latent_progress.py" "${models[@]}" \
    --labels 'Local FLUX.2' 'Local + FLUX.2' 'Wide WiT' 'Wide + KVAE'
.venv/bin/python -I "$folder/subspace_transfer.py" --minutes 120
.venv/bin/python -I "$folder/subspace_chart.py" --minutes 120
```

## Update 2026-12-13 — can linear channel mixing make the latent grid smoother?

The smoothness of a latent grid compares neighboring **latent sites**.
It differs from measuring the seams in a decoded RGB image. Define D
as the average squared difference between horizontal or vertical
neighbors, divided by the average site variance. A constant
offset does not change D. Measure on the 37,876 fixed training views
of Imagenette 128², posterior means with the channel scaling from the
[short DiT experiment](../../research/ar09_vae/learnability/README.md).
Use the cached bf16 codes, no sampling or HFF. References are released
weights, AR09 models are the raw weights at 120 minutes.

How low can D go under a linear map applied identically at every
site? A map can concentrate almost all signal power into one
direction. Limit this by requiring an effective rank of at least
the FLUX.2 value, r = 18.1525. Use the squared trace of the channel
covariance divided by the trace of its square. The actual number of
channels stays 32.

Whiten the channels and diagonalize the mean outer product of
pairwise differences in the whitened coordinates. Let λ be its
eigenvalues in ascending order. For any change T on these coordinates
write A = TᵀT / tr(TᵀT). Then D = Σ λᵢ Aᵢᵢ and the effective rank is
1 / tr(A²). Off-diagonal entries increase tr(A²) without changing D.
It is enough to optimize the diagonal w over nonnegative entries
with Σwᵢ = 1 and Σwᵢ² ≤ 1/r. A solution has the form
wᵢ = max(a − bλᵢ, 0), b ≥ 0. Check the possible active sets and solve
the two constraints on each. An orthogonal Hadamard mixing after
scaling by √(32w) restores unit variance in every output channel
without changing D or rank.

The bound allows zero weights. For an invertible transform it can
be approached by giving each direction a small positive weight.
It is a best case for this statistic. It does not show that throwing
away information would preserve reconstruction. Check the optimizer
against a constrained numerical solve at two ranks per VAE. Apply
the fitted map to all 3,925 validation images using the original
train-set scales. Held-out D is measured afresh. No test-set fit
enters the transformation.

| VAE | Rank | D | Minimum D, same rank | Minimum D, FLUX.2 rank | Validation D at fitted weights | Max rank for FLUX.2 D |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 18.15 | 0.9353 | 0.7998 | 0.7998 | 0.8070 | 24.36 |
| KVAE-2D-3.0 | 17.40 | 0.8339 | 0.6903 | 0.7027 | 0.7091 | 28.67 |
| 0128 | 24.41 | 1.3125 | 1.2507 | 1.1055 | 1.1079 | 12.50 |
| 0129 | 18.13 | 0.9151 | 0.7942 | 0.7947 | 0.7999 | 24.34 |
| 0130 | 13.04 | 1.4746 | 1.2916 | 1.4320 | 1.4487 | 5.86 |
| 0131 | 17.46 | 0.7826 | 0.6604 | 0.6746 | 0.6806 | 28.76 |

For 0130 no linear channel map matches both the spatial smoothness
of FLUX.2 and its effective rank on these inputs. At rank 18.15
the lowest D is 1.432, 53% higher than FLUX.2's native 0.935. A map
that reaches the reference D can have rank at most 5.86. Local FLUX.2
0128 has a smaller gap of the same kind. The two aligned models
can meet both requirements. 0131 already has smaller D than either
released reference in its own coordinates, and its generation FID is
still 37.47 above FLUX.2. These bounds describe spatial redundancy
on this dataset. They are silent about nonlinear transformations,
filters mixing neighboring codes and achievable generation quality.

See `dev/ar09_vae/images/channel-limits-flux2-kvae-0128-0129-0130-0131.png`.
The computation uses only the existing latent caches.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
models=(flux2 kvae 0128 0129 0130 0131)
.venv/bin/python -I research/ar09_vae/learnability/spatial_basis.py --check "${models[@]}"
.venv/bin/python -I scripts/analysis/ar09_vae/spatial_limits.py --check "${models[@]}"
```

### Update 2026-12-13 — new two-hour models and the spatial limit

Repeat the [same bound](#update-2026-12-13--can-linear-channel-mixing-make-the-latent-grid-smoother)
on the final round 34 weights and released references. The only change
to the data check is measuring the 0.001 tolerance on channel standard
deviation. In 0135 the maximum absolute mean error after bf16 storage
is 0.000620. The largest variance discrepancy of 0.001479 corresponds
to a standard deviation discrepancy of 0.000740. On independent
validation codes, bf16 storage alone changes the same channel's variance
by 0.001472. Neither DiT training nor any latent cache changed.

| VAE | Rank | D | Minimum D, same rank | Minimum D, FLUX.2 rank | Validation D at fitted weights | Max rank for FLUX.2 D |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 18.15 | 0.9353 | 0.7998 | 0.7998 | 0.8070 | 24.36 |
| KVAE-2D-3.0 | 17.40 | 0.8339 | 0.6903 | 0.7027 | 0.7091 | 28.67 |
| 0132 | 24.40 | 1.2875 | 1.2305 | 1.0868 | 1.0886 | 12.96 |
| 0133 | 18.09 | 0.8537 | 0.7430 | 0.7443 | 0.7467 | 26.38 |
| 0134 | 17.58 | 0.9070 | 0.7790 | 0.7918 | 0.7983 | 24.41 |
| 0135 | 17.25 | 0.9213 | 0.6749 | 0.6989 | 0.7064 | 26.70 |

Despite improving patch_fid, 0132 retains nearly the same smoothness
limit as its parent 0128. For the other three VAEs the minimum at the
FLUX.2 rank lies below 0.8. The two aligned scratch models have the
lowest achievable D at this rank across the two rounds. Their observed
generation FIDs are 154.00 and 158.25. KVAE supervision clearly changes
which spatial modes are present, but making the average neighbor
difference smaller does not by itself predict the downstream gain.
See `dev/ar09_vae/images/channel-limits-flux2-kvae-0132-0133-0134-0135.png`.

### Update 2026-12-13 — directly penalizing spatial variation from initialization

Can a smoothness loss reproduce the early effects of the KVAE teacher?
Start four CPU models from the same random 0127 WiT initialization.
Reuse the [teacher pilot](#update-2026-12-13--which-kvae-channels-carry-information-about-the-image)
data, AdamW, seed zero, posterior draws, KL, L1, VGG and Gram terms.
Take 1,024 updates of batch four at 128². Warm up to 3e−4 over 400 updates,
then hold. With no teacher, optionally add a multiple of the following
loss on the student posterior means. Let C be the within-batch covariance
of the 32 channels across all sites, S the mean outer product of
nearest-neighbor differences in the two spatial directions and
ε = 0.001 tr(C)/32 with a 1e−10 floor. Use

    tr((C + εI)⁻¹ (S + 2εI)) / 32

The extra numerator term assigns variation of 2 to collapsed directions,
the independent-site value. In the zero-ridge limit, for nonsingular C,
this loss is invariant to invertible linear changes of channels.
The [unit checks](../../scripts/analysis/ar09_vae/spatial_loss.py) include
a finite difference gradient, zero signals and correlated fields.
The comparison with the raw KVAE target uses one supervised image in
each batch and has no spatial term.

Measure whitened variation, rank and mean-code PSNR on 192 disjoint
128² crops in 4KLSDB. Whitened D uses no ridge. For the last 16 KVAE
directions, fit the linear projection on the first 96 crops and measure
R² on the other 96. Accuracy uses the separate 1,280 train / 960
validation Imagenette probe. These models are far from convergence.
There is no sampler, HFF, generation score or Axis leaderboard entry.

| Objective | PSNR dB | Whitened D | Rank | Last 16 R² % | Class % |
|---|---:|---:|---:|---:|---:|
| Unaligned | 26.179 | 1.455 | 7.74 | 0.02 | 45.94 |
| Spatial ×0.01 | 25.243 | 0.645 | 7.16 | 1.16 | 46.88 |
| Spatial ×0.05 | 23.750 | 0.295 | 6.63 | 0.49 | 46.67 |
| KVAE mean ×0.10 | 26.709 | 1.321 | 10.14 | 7.00 | 52.71 |

The spatial objective can more than halve variation. Increasing its
weight reduces both rank and reconstruction accuracy. The smaller
variation does little for either probe compared with direct KVAE
training. A single early trajectory cannot rule out a weaker or delayed
version. Prefer the actual teacher for the next matched tests.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=7 MKL_NUM_THREADS=7
export TORCH_HOME="$PWD/models/torch"
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/subspace_pilot.py" prepare
.venv/bin/python -I "$folder/spatial_loss.py" --check
for coefficient in 0 0.01 0.05; do
    .venv/bin/python -I "$folder/spatial_loss.py" --mode none --strength "$coefficient"
done
.venv/bin/python -I "$folder/spatial_loss.py" --mode raw
.venv/bin/python -I "$folder/spatial_loss.py" --report
```

## Update 2026-12-13 — what stayed in the code through round 34?

Repeat the [two-hour trajectory probes](#update-2026-12-13--latent-changes-during-two-hour-vae-training)
with the four new raw VAE checkpoints. Values are in order at
30, 60, 90 and 120 minutes, with a single value for a frozen
reference. Last 16 uses the 4KLSDB fit and held-out projection crops.
The final FID uses the independent five-minute Imagenette 128² DiT,
15,136 updates, EMA 0.999 and 3,925 generations with 24 uniform
Euler steps and no guidance or HFF.

| VAE | Class probe % | Last 16 R² | DiT FID ↓ |
|---|---|---|---:|
| FLUX.2 full | 77.40 | 0.593 | 116.52 |
| KVAE-2D-3.0 | 82.92 | 1.000 | 108.88 |
| 0132 | 72.81 / 69.17 / 66.04 / 65.52 | 0.426 / 0.383 / 0.355 / 0.343 | 146.33 |
| 0133 | 79.79 / 79.48 / 79.17 / 79.06 | 0.833 / 0.842 / 0.847 / 0.849 | 122.35 |
| 0134 | 75.83 / 75.83 / 75.73 / 76.04 | 0.527 / 0.535 / 0.544 / 0.547 | 143.82 |
| 0135 | 61.88 / 63.85 / 66.87 / 67.19 | 0.594 / 0.686 / 0.739 / 0.769 | 158.25 |

The 30→120 minute changes are −7.29 ± 1.13, −0.73 ± 0.52,
+0.21 ± 0.64 and +5.31 ± 1.32 class points, paired SE over the
same 960 validation images. In 0132 the first half of the KVAE
directions stays stable at 0.465→0.463 while the other half gets
harder to read, as in 0128. This loss of information coincides with
PSNR rising from 35.66 to 35.94 dB on the same 16 fixed 4KLSDB
256² diagnostic crops. In 0133 the full KVAE teacher and KVAE
initialization preserve high agreement with both halves.
The hybrid 0134 retains much of the source probe accuracy while
its newly initialized decoder learns, gaining 2.93 dB.

0135 puts all teacher supervision on the last 16 KVAE directions.
At the endpoint their R² beats 0131 by 0.069, while the other
16 fall from 0.782 to 0.398. On an independent fit over Imagenette
the same tradeoff appears. Last-half R² rises from 0.639 to 0.719
and first-half R² drops from 0.746 to 0.450. The short DiT gives
worse generation FID than 0131 (154.00). Keep the complete teacher
as the controlled baseline. The single 0135 run has a transient
PSNR drop at 60 minutes on the diagnostic crops, from 33.67 to
32.78 dB, then improves to 34.98. Correcting a common RGB bias
at 60 minutes recovers just 0.009 dB.

The independent Imagenette fit gives last-half R² of 0.374, 0.851,
0.561 and 0.719 for 0132–0135. Across all eight local 120-minute
models the Spearman correlations with short DiT FID are −0.67
for the first half and −0.40 for the second half. The group is
small and mixes teacher choices, initialization and architecture.
Neither probe suffices to rank candidates for generation.

Use the same commands as the earlier probes for 0132–0135.
The trajectories are in `dev/ar09_vae/images/curves/latents-0132-0133-0134-0135.png`.
The updated `dev/ar09_vae/images/kvae-directions-120min.png`
covers both two-hour rounds.

## Update 2026-12-13 — can the revised loss keep fine detail with a new DiT?

Use the four joint [0131 continuations](ar09_vae.md#2026-12-13--late-changes-on-the-full-axis-1k-benchmark)
at KVAE teacher weight 0.02 and the same new Imagenette training
calibration protocol for each. Train 15,136 updates of the 21.925M
DiT on 128² images with matched initial weights, samples and noise
draws. Use EMA 0.999 and 3,925 generations with 24 uniform Euler
steps, seed 810 and no guidance or HFF. **Power** is the ratio of
pooled generated luma energy in 3/8–1/2 cycle per pixel to the real
validation set. Compute from rounded bytes with a Hann window using
the [replay check](../../scripts/analysis/ar09_vae/late_detail.py).
Use each generation's own smooth regions to measure color steps.

| VAE | FID | KID ×1k | Class % | Steps excess pp | Boundary / midpoint RMS | Power |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 116.52 | 69.19 | 61.58 | 0.197 | 1.007 | 0.917 |
| KVAE-2D-3.0 | 108.88 | 67.80 | 65.02 | 0.167 | 1.010 | 0.667 |
| 0130 scratch | 189.28 | 133.94 | 22.98 | 2.406 | 1.021 | 0.325 |
| 0131 scratch with teacher | 154.00 | 98.41 | 40.66 | 1.610 | 1.032 | 0.570 |
| lateWeak | 155.46 | 99.50 | 39.95 | 1.575 | 1.023 | 0.554 |
| lateWeakP | 159.33 | 100.10 | 37.96 | 0.429 | 0.990 | 0.497 |
| lateRatio | 156.02 | 99.49 | 39.41 | 0.619 | 1.001 | 0.546 |
| lateGram | 155.79 | 98.93 | 40.43 | 1.633 | 1.027 | 0.618 |

The relative penalty keeps 98.40% [98.08, 98.73] of lateWeak's
top-band power while cutting excess by 61%. The original peaks
penalty leaves 89.61% [89.02, 90.21]. Compare to the much more
severe 10.80% observed on codes from before joint tuning. A
generator matched to the changed representation makes a large
difference. Raising Gram gives 111.47% [110.99, 111.94] with no
improvement in the step statistic. Intervals use a paired
10,000-draw bootstrap on generation indices, seed 20261212.

Against lateWeak the KID ×1k changes are +0.604 ± 0.671 for
lateWeakP, −0.013 ± 0.499 for lateRatio and −0.571 ± 0.569
for lateGram. The class accuracy changes in points are
−1.99 ± 0.59, −0.54 ± 0.51 and +0.48 ± 0.52. Uncertainty
conditions on the actual training seeds. The lateGram Axis gain
does not close the gap to local KVAE 0133 in generation FID.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
folder=research/ar09_vae/learnability
models=(lateWeak lateWeakP lateRatio lateGram)
bash "$folder/quick.sh" --smoke "${models[@]}"
bash "$folder/quick.sh" "${models[@]}"
.venv/bin/python -I "$folder/quick_report.py" --compare-to 0131 "${models[@]}"
.venv/bin/python -I "$folder/quick_report.py" --compare-to lateWeak lateWeakP lateRatio lateGram
script=scripts/analysis/ar09_vae/late_detail.py
.venv/bin/python -I "$script" --fresh 0131 flux2 kvae 0130 "${models[@]}"
.venv/bin/python -I "$script" --fresh --report-only 0131 flux2 kvae 0130 "${models[@]}"
```

See `dev/ar09_vae/images/dit-5min/0131-lateWeak-lateWeakP-lateRatio-lateGram.png`.

### 2026-12-13 — change only the 0131 decoder

For [three continuations with frozen encoders](../../research/ar09_vae/learnability/README.md#extensions-to-the-decoder-penalty-study)
verify that every full-precision encoder tensor equals the original.
Then use the original 0131 DiT and normalization. Check hashes for
the ordered list of 3,925 raw predictions. Full replay through the
unmodified decoder gives zero difference in FID, KID, accuracy
and the gradient ratio. Use the same sampler and images as above.
The original reference and all three decoders see identical codes.
All continuations use Gram 0.6 with 1,024 CPU decoder steps.

| Decoder | Axis patch_fid | Generation FID | KID ×1k | Class % | Steps excess pp | Boundary / midpoint RMS | Power vs lateFixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0131 original | 0.63163 | 154.00 | 98.41 | 40.66 | 1.610 | 1.032 | — |
| lateFixed | 0.64061 | 154.34 | 98.21 | 40.59 | 1.626 | 1.030 | 1.000 |
| lateFixedP | 0.67351 | 156.11 | 97.65 | 40.51 | 0.127 | 0.966 | 0.835 |
| lateFixedRatio | 0.64333 | 154.59 | 98.40 | 40.51 | 0.280 | 0.977 | 0.992 |

The relative loss removes 82.8% of excess color steps with 99.2%
of top-band power retained. KID ×1k changes by +0.194 ± 0.095
and class accuracy changes by −0.08 ± 0.20 points vs lateFixed.
The gradient ratio has crossed below one and the roundtrip is
slightly worse. Preserve this distinction between color steps
on smooth sites and gradient RMS across all sites. Decoder tuning
is a candidate for reducing periodic artifacts, with no established
gain in generic generation quality. Outputs are under
`outputs/analysis/ar09_vae/late_phase/detail/frozen_encoder/`
and `dev/ar09_vae/images/fixed/`.

### 2026-12-13 — change spatial emphasis at fixed channel covariance

Freeze the two 120-minute scratch models. Use the
[pointwise transforms](../../research/ar09_vae/learnability/README.md#pointwise-channel-weighting-at-fixed-covariance)
fit on Imagenette training codes. After whitening, diagonalize the
neighbor difference matrix and divide the directions into two halves.
Give the smoother half 9× the power of the rougher half, then swap
the roles. Undo each invertible transform before decoding. Both
treatments use the same output covariance, with unit diagonal,
off-diagonal correlation 0.8 for paired channels, and effective
rank 19.5122. On the actual BF16 training tokens maximum absolute
covariance error is 0.000011 and the largest absolute mean is
0.000161. The FP32 forward/inverse test on validation codes has
relative RMS below 3.3e−7. BF16 training inputs still incur rounding.

Use the same 21.925M DiT, 15,136 updates of 192 images, seed 910,
EMA 0.999 and 3,925 generations at 128². Use 24 Euler steps, shift
1, seed 810, no guidance or HFF. Check equal initialization, noise
and class draws. D is mean squared difference between neighboring
sites in diffusion coordinates. Excess is the difference in smooth
color step rates at boundaries and midpoints, in percentage points.

| VAE | Weighting | D | Rank | FID | KID ×1000 | Class % | Excess pp |
|---|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | Native | 0.9353 | 18.15 | 116.52 | 69.19 | 61.58 | 0.20 |
| 0130 | Native | 1.4746 | 13.04 | 189.28 | 133.94 | 22.98 | 2.41 |
| 0130 | Smooth | 1.5900 | 19.51 | 194.22 | 137.57 | 22.09 | 2.77 |
| 0130 | Rough | 2.0254 | 19.51 | 208.63 | 149.75 | 20.15 | 3.89 |
| 0131 | Native | 0.7826 | 17.46 | 154.00 | 98.41 | 40.66 | 1.61 |
| 0131 | Smooth | 0.7522 | 19.51 | 157.36 | 100.73 | 38.96 | 1.81 |
| 0131 | Rough | 1.4561 | 19.51 | 166.65 | 105.95 | 33.07 | 1.96 |

At the same channel covariance the smooth emphasis helps in both
pairs. Against rough weighting it reduces KID ×1000 by 12.18 ± 1.51
and 5.22 ± 1.41, and raises classification by 1.94 ± 0.67 and
5.89 ± 0.93 points, respectively. SEs use matched generations at a
single training seed. The transform also alters which code errors
receive more loss and how diffusion noise maps back to the decoder.
This experiment cannot isolate spatial structure from those changes.

The original coordinates win on both VAEs. On 0131 smooth weighting
lowers D below its native value yet produces worse FID. On 0130
the smoother of the two engineered settings still exceeds native D.
Keep native standardization in the main comparisons. The
five-minute plots are in `dev/ar09_vae/images/dit-5min/` under
`0130-0130smooth-0130rough.png` and `0131-0131smooth-0131rough.png`.

```bash
bash research/ar09_vae/learnability/spatial.sh --smoke 0130 0131
bash research/ar09_vae/learnability/spatial.sh 0130 0131
```

### 2026-12-13 — original 0130 DiT with alternate decoders

Repeat the [matched frozen decoder test](#2026-12-13--change-only-the-0131-decoder)
with the unsupervised two-hour 0130 VAE and the
[512-update continuations](ar09_noise.md#2026-12-13--can-the-relative-penalty-transfer-to-0130).
The VAE encoder and preexisting 15,136-update DiT stay fixed. All
3,925 Imagenette predictions have identical hashes. The 0130 replay
reproduces FID, KID, accuracy and gradient ratio exactly. Use 24
Euler steps, EMA 0.999, seed 810 and no guidance or HFF.
Power is relative to the matched updates in the highest radial band.

| Decoder | FID | KID ×1000 | Class % | Excess pp | Gradient ratio | Power % |
|---|---:|---:|---:|---:|---:|---:|
| Original | 189.28 | 133.94 | 22.98 | 2.406 | 1.021 | — |
| Matched updates | 189.30 | 133.72 | 22.98 | 2.375 | 1.020 | 100 |
| Relative penalty | 189.57 | 133.92 | 22.88 | 1.197 | 0.983 | 99.6 |
| Gram 2.4 | 189.59 | 133.40 | 23.06 | 2.337 | 1.020 | 109.6 |
| Gram 2.4 and relative penalty | 189.82 | 133.47 | 23.08 | 1.632 | 0.990 | 109.1 |

The relative penalty roughly halves the step excess at Gram 0.6
and keeps the highest-band power. KID ×1000 increases by
0.204 ± 0.088. Class accuracy changes by −0.10 ± 0.14 pp. The
[fixed Steppe experiment](ar09_steppe.md#2026-12-13--fixed-steppe-outputs-and-a-different-decoder)
also reduces excess, with little effect on patch FID. The four
fits do not change the latent space.

```bash
script=scripts/analysis/ar09_vae/decoder_generation.py
modes=(0130 baseline relative texture texture_relative)
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$script" --parent 0130 --check "${modes[@]}"
.venv/bin/python -I "$script" --parent 0130 "${modes[@]}"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$script" --parent 0130 --report-only
```

### 2026-12-13 — can a classifier read the code after diffusion noise?

Apply the same flow interpolation to both Imagenette center-crop
splits. Use (1 − t) times the standardized posterior mean plus t
times isotropic Gaussian noise. At t = 0.75 the noise amplitude is
three times the signal amplitude. This differs from the decoder
test which adds 10% noise to a full-strength code. Match each draw
across VAEs and t values. Repeat with seeds 5498, 5499 and 5500.

At each level fit the [full mean and covariance ridge probe](#update-2026-12-12--does-channel-mixing-explain-the-gap)
from the 9,469 training codes, including refitting whitening to
the training mixture. Measure top-1 accuracy on all 3,925 held-out
images. The [calculation](../../scripts/analysis/ar09_vae/noised_probe.py)
combines separate clean, noise and cross moments. Direct evaluation
on random examples agrees within 1e−10. Clean predictions reproduce
every stored class ID. At t = 1 all methods give the same predictions
and 9.87% accuracy. No decoder or sampler enters the readout.

| Two-hour VAE or reference | Clean % | t = 0.25 | t = 0.50 | t = 0.75 | t = 0.90 |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 90.19 | 89.55 | 86.96 | 70.76 | 30.80 |
| KVAE-2D-3.0 | 92.20 | 92.13 | 89.82 | 77.48 | 41.58 |
| 0128 | 80.43 | 79.86 | 74.87 | 55.17 | 30.18 |
| 0129 | 88.10 | 87.91 | 85.44 | 70.65 | 39.40 |
| 0130 | 49.12 | 47.41 | 42.96 | 32.35 | 17.53 |
| 0130 smooth | 49.12 | 46.85 | 42.33 | 32.48 | 16.86 |
| 0130 rough | 49.12 | 46.94 | 39.94 | 28.03 | 13.12 |
| 0131 | 83.13 | 82.55 | 78.43 | 62.41 | 36.37 |
| 0131 smooth | 83.13 | 82.43 | 78.73 | 63.03 | 36.43 |
| 0131 rough | 83.13 | 81.78 | 71.08 | 47.12 | 22.50 |
| 0132 | 81.58 | 80.88 | 76.53 | 57.21 | 31.78 |
| 0133 | 90.32 | 89.84 | 87.09 | 73.99 | 44.24 |
| 0134 | 87.87 | 87.48 | 84.89 | 70.45 | 39.02 |
| 0135 | 81.10 | 80.43 | 77.32 | 59.69 | 33.02 |

Use the [same two channel rotations and scales](#2026-12-13--change-spatial-emphasis-at-fixed-channel-covariance)
on the original center-crop codes before adding noise. Apply them
in float64 to isolate the linear transformation. Both have the
same fitted covariance on the four-view training population. The
readout is invariant to invertible channel changes at t = 0. At
t = 0.75 the smoother setting is ahead by 4.46 ± 0.48 points on
0130 and 15.92 ± 0.53 points on 0131. These paired SEs use mean
correctness per held-out image over draws, conditional on the fitted
readouts. The difference has the same sign as the measured
five-minute generation advantage in each pair.

Relative to FLUX.2, 0133 gains 0.13 ± 0.41 points clean and
3.23 ± 0.45 points at t = 0.75. Its five-minute generation FID is
worse by 5.83. The ability to recover an image class under noise
cannot establish that a DiT learns the full distribution as quickly.
On 0131 vs 0130 the gain at t = 0.75 is 30.06 ± 0.65 points.
Changing the teacher has a larger effect here than changing the
pointwise basis.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
folder=scripts/analysis/ar09_vae
models=(flux2 kvae 0128 0129 0130 0131 0132 0133 0134 0135)
.venv/bin/python -I "$folder/noised_probe.py" --smoke 0130
.venv/bin/python -I "$folder/noised_probe.py" "${models[@]}"
.venv/bin/python -I "$folder/noised_probe.py" --report "${models[@]}"
.venv/bin/python -I "$folder/noised_chart.py"
```

See `dev/ar09_vae/images/noised-class-probe.png`.

### 2026-12-13 — controlling for reconstruction in generation FID

Keep the same 3,925 generations per model at each checkpoint. Change
the real-side Inception features from the original photos to their
reconstructions under that same VAE, using the existing archived
features from the [seed 911 comparison](#update-2026-12-12--a-second-four-way-30-minute-comparison).
The reconstruction control uses posterior means on the 3,925 held-out
center crops at 128². Generation uses EMA 0.999, seed 810 and 24
uniform Euler steps, no guidance or HFF.

| VAE | 5 min vs photos | 5 min vs own | 30 min vs photos | 30 min vs own | 30 min ΔKID ×1k vs own, relative to FLUX.2 |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 113.76 | 111.46 | 69.39 | 67.89 | — |
| KVAE-2D-3.0 | 108.15 | 105.38 | 67.39 | 65.61 | −0.08 ± 1.09 |
| 0075 | 120.59 | 119.14 | 75.82 | 74.74 | +5.78 ± 0.61 |
| 0082 | 116.14 | 114.59 | 73.35 | 72.30 | +4.64 ± 1.10 |

The two reference choices give the same FID ordering in this cohort.
The 0082 gap to FLUX.2 widens from 3.96 to 4.40 at 30 minutes.
KID compares estimates using the same target label order throughout.
For paired analysis, remove every diagonal term after aligning
validation photos and their generated class positions. This gives
a slightly different absolute KID from the main score. Use a paired
leave-one-index-out SE over those positions. The script checks
that the KID difference vector to the photos can be partitioned
into the difference to the roundtrips, the roundtrip discrepancy
and the interaction, under the same kernel and deletions. It also
recomputes the standard unpaired KID and FID from the captured
features. This controls for average reconstruction bias. The
decoder still acts on generated codes, including outliers.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export AR09_DIT_COMPARISON=flux2,kvae,0075,0082 AR09_DIT_SEED=911
script=scripts/analysis/ar09_vae/generation_reference.py
.venv/bin/python -I "$script" --minutes 5 30
.venv/bin/python -I "$script" --report
```

### 2026-12-13 — can a noisy class probe screen candidates?

Use every screened run from 0056 to 0135. Compare [the three-draw
readout](#2026-12-13--can-a-classifier-read-the-code-after-diffusion-noise)
against the independent five-minute generation test. Use raw VAE
posterior means for the readout. Use the same 15,136 DiT updates
and matched draws, EMA 0.999 and 3,925 Imagenette 128² generations,
24 uniform Euler steps, no guidance or HFF. FLUX.2 full reference
FID is 116.52. Its class accuracy is 90.19% clean and 70.76%
under the interpolation 0.25 × standardized code + 0.75 × Gaussian
noise. Clean and noisy classifiers use all channel means and
covariances and are trained separately.

Each correlation is Spearman ρ with generation FID. Negative
values mean higher probe accuracy accompanies lower FID. The
last columns count correct choices between pairs at least five
FID points apart, preferring higher readout accuracy.

| VAE group | Models | Clean ρ | Noisy ρ | Clean pairs | Noisy pairs |
|---|---:|---:|---:|---:|---:|
| All 30 min | 72 | −0.973 | −0.953 | 2,030 / 2,074 | 2,008 / 2,074 |
| Local FLUX.2 30 min | 47 | −0.939 | −0.921 | 722 / 729 | 719 / 729 |
| Local KVAE 30 min | 8 | −0.976 | −0.667 | 7 / 7 | 7 / 7 |
| Scratch WiT 30 min | 15 | −0.604 | −0.840 | 63 / 72 | 70 / 72 |
| All 120 min | 8 | −0.881 | −0.810 | 21 / 23 | 20 / 23 |

The 30-minute aggregate also includes two randomly initialized
convolutional controls. The 15 scratch WiTs show the largest
benefit from the noisy readout. The decoder edge-energy measure
predicts 69 of these 72 pairs, while the lower roundtrip patch_fid
picks just 12. Several scratch models share a recipe and teacher.
These pairs are dependent. Both readout and generation use Imagenette
class information, so their agreement does not establish transfer to
other tasks. Use this screen to prioritize experiments and measure
the downstream task itself for finalists.

See `dev/ar09_vae/images/noised-generation.png`. After the per-model
channel and noised probes, aggregate existing results with
`.venv/bin/python -I scripts/analysis/ar09_vae/noised_generation.py`.

### 2026-12-13 — training a small decoder with teacher codes

Six CPU float32 pilots use the 0127 scratch WiT, seed zero, a common
initialization and identical posterior draws verified by digest. Use
1,024 updates on 4,096 screened 4KLSDB crops at 128², batch four,
AdamW at 3e−4 with 400 warmup steps and no decay. Keep the 0.10
raw-mean target on one crop in four. For that crop only, interpolate
the student's sampled code toward the frozen teacher mean before
decoding. Keep the other three samples unchanged. Use the same
L1, LPIPS, Gram 0.6 and KL 1e−4 terms as 0127.

PSNR uses 192 other crops and the student's raw posterior means.
Teacher dB feeds the same teacher's means directly to the student
decoder. Both comparisons use clipped RGB, no HFF or sampling.
The class probe uses channel means and deviations with 1,280
training and 960 test images from Imagenette 128².

| Teacher | Teacher share | PSNR at 768 | PSNR at 1,024 | Teacher dB at 1,024 | Class % |
|---|---:|---:|---:|---:|---:|
| KVAE-2D-3.0 released | 0% | 25.81 | 23.75 | 15.24 | 51.67 |
| KVAE-2D-3.0 released | 50% | 21.11 | 23.65 | 19.40 | 51.46 |
| KVAE-2D-3.0 released | 100% | 22.54 | 23.46 | 20.61 | 51.77 |
| 0133 local | 0% | 21.58 | 24.97 | 17.56 | 53.02 |
| 0133 local | 50% | 25.55 | 26.02 | 22.15 | 51.88 |
| 0133 local | 100% | 24.10 | 25.14 | 23.31 | 51.98 |

Direct exposure to teacher codes teaches the decoder to consume them.
Using 50% local teacher in that quarter of the batch improves the
student's own end PSNR by 1.06 ± 0.13 dB against the same teacher
without mixing. This is a paired image SE on a single short fit.
The original KVAE control loses 2 dB between steps 768 and 1,024,
and the order of the two teachers changes. There is no demonstrated
class advantage. The experiment is too early and too variable to
recommend changing the production objective.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/subspace_pilot.py" prepare
.venv/bin/python -I "$folder/pilot_teacher.py"
for source in kvae 0133
do
  for share in 0 50 100
  do
    .venv/bin/python -I "$folder/decoder_teacher.py" --teacher "$source" --percent "$share" --seed 0
  done
done
.venv/bin/python -I "$folder/decoder_teacher.py" --report --seed 0
```
