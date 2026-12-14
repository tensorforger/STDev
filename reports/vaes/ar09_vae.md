# AR09 local RGB VAE

[Final recipe and open questions](../../research/ar09_vae/log.md#final-recipe-and-open-questions)
cover the 35 rounds through December 13. See also the
[Steppe test](ar09_steppe.md#2026-12-13--steppe-2-on-axis-v1-1k) and
[generation tests](ar09_generation.md).

## 2026-12-12 — first 13 rounds

Changing **both** directions of the pretrained FLUX.2 VAE works well. Fold its
GroupNorm statistics into pointwise affine parameters, partition the attention
into bounded windows and fine-tune the pair. Keep the 32-channel Gaussian posterior,
KL regularization and stride eight. Neither direction uses image-wide statistics,
a global attention layer or a second path around the latent bottleneck.
Original FLUX.2 weights are used for initialization. All timed candidates
train on 4KLSDB for 30 minutes per GPU. These are research checkpoints.
See [instructions](../../research/ar09_vae/instruction.md) and
[run-by-run records](../../research/ar09_vae/log.md).

### First comparison on the standard benchmark

Axis v1 1k at 1024², posterior means, raw weights, bf16, no sampler or HFF.
Use PNG-equivalent rounding before scoring. The primary metric uses 16 nonoverlapping
native 256² patches per image. Latencies are eager, batch one, milliseconds on
a 5090. The official references include global operations.

| Model | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | Encode / decode ms |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 0.7152 | 36.566 | 0.0004109 | 1.577 | 65.91 / 123.97 |
| FLUX.2 small decoder | 0.6811 | 0.7805 | 36.534 | 0.0004143 | 1.628 | 65.46 / 88.88 |
| Initial local 8×8, zero updates | 1.0446 | 1.3044 | 36.161 | 0.0004203 | 1.635 | 32.72 / 50.74 |
| 0044, local pair | 0.3626 | 0.2318 | 38.422 | 0.0003006 | 1.306 | 32.48 / 47.55 |
| 0045, lower LR | 0.3625 | 0.3192 | 38.005 | 0.0003253 | 1.359 | 32.84 / 49.67 |
| 0046, 10× KL | 0.3844 | 0.2337 | 38.407 | 0.0003022 | 1.306 | 32.19 / 45.45 |
| 0047, 16×16 windows | 0.3688 | 0.2373 | 38.411 | 0.0003018 | 1.304 | 33.12 / 48.89 |
| 0050, compact scratch | 0.7471 | 0.1657 | 36.256 | 0.0004876 | 1.684 | 3.31 / 4.23 |

0044 and 0045 are tied on patch_fid. 0044 gives better fidelity and 0045 gives
better [five-minute generation](ar09_generation.md). Both improve PSNR on 999 of
1,000 images against full FLUX.2. The biggest regression is on 0841, a circuit board
with fine parallel traces. In the first 32 saved images 0044 shows less energy
at very high frequencies but better phase agreement with the source than FLUX.2.
The comparison depends on hardware layout and kernels. In particular, AR09 uses
a channels-last memory layout and the official wrappers use their usual layout.

### Architecture and training

- The full encoder and small decoder together have 62.37M parameters. Each attention
  layer uses nonoverlapping 8×8 windows at the latent resolution in 0044–0046.
  Calibrate 52 normalizers on 16 fixed 4KLSDB center crops. Later training updates
  only the pointwise parameters, without computing input-dependent image statistics.
  Extra padding is at the bottom and right, without wraparound.
- The [paired conversion](../../research/ar09_vae/log.md#encoder-and-decoder-compatibility-before-training)
  explains why changing just the decoder in the earlier tiling work gave a poor
  result. Raw codes from the original encoder are a poor match to a local decoder.
  Use the pair together, including for any future upscaler training.
- Batch 4, random 256² crops, AdamW with 160 updates of warmup and a linear
  decay over the last half. In 0044 the peak LR is 5e-6 and in 0045 it is 1e-6.
  Use RGB L1 on [−1,1], VGG LPIPS plus 0.3 times a normalized Gram feature loss,
  combined perceptual weight 0.25, adversarial weight 0.01 and mean KL weight 1e-4.
  The critic uses LR 2.5e-5. Noise is sampled from the predicted posterior for training.
- [Tile support](../../research/ar09_vae/log.md#image-specific-gains-and-locality)
  depends on the window grid. In 0044–0046 a 256² core aligned to 64 pixels needs
  192 pixels of aligned context on each side per stage, or 320 for the combined
  roundtrip. Holding the shape fixed gives exact equality after perturbations
  outside the context. Kernel rounding can change with input shape in bf16.
- Training from scratch yielded a useful speed comparison. Window transformers at
  the latent grid helped more than extra attention at finer scales. The adapted
  Steppe blocks and two-path variants are documented in the log. The 4.66M-parameter
  scratch line has a lower whole-image FID than the larger local pair but a much
  higher patch_fid. The original two-path DCT result 0022 reached 0.6836 in one
  run. Its [noise response](ar09_noise.md) and [generated images](ar09_generation.md)
  show a grid. Exclude hard DCT from the main recommendation.

### Data audit, 2026-12-12

The 49,691 cached RGB rows include 205 repeated rows by exact SHA-256. Axis
has five repeated rows. No 1024² RGB byte string appears in both sets. However,
seven distinct photos appear with different processing. All seven surfaced in both
32×32 luminance correlation and DINOv2-S retrieval. Their DINO cosine scores were
at least 0.9977, compared with at most 0.9155 for the remaining pairs. SIFT
verification of each Axis image's ten nearest candidates, allowing reflection,
found 98 to 378 geometrically consistent matches on each shared photo and at
most 27 on any other candidate. Visual inspection confirms these seven pairs.
Related photos of the same scenes remain possible. This audit covers AR09 data.
There is no equivalent visibility into third-party pretraining data.

| Axis | Training row | Shard file | DINO cosine | Inliers |
|---|---:|---|---:|---:|
| 0277 | 49510 | 078_0448.png | 1.0000 | 378 |
| 0427 | 34421 | 054_0455.png | 0.9987 | 231 |
| 0443 | 28922 | 045_0617.png | 1.0000 | 259 |
| 0793 | 42983 | 068_0211.png | 0.9984 | 326 |
| 0812 | 26573 | 042_0155.png | 0.9985 | 98 |
| 0942 | 24680 | 039_0149.png | 0.9978 | 309 |
| 0962 | 33187 | 052_0479.png | 1.0000 | 137 |

Replaying the four worker RNG streams, 0044 received 10 crops from five of these
photos out of 85,824, and 0045 received 10 out of 83,680. On the other 993 images
the average PSNR comparison is 36.555 dB for FLUX.2 full, 38.412 for 0044 and
37.995 for 0045. Keep the canonical benchmark and caches intact. Use a separate
training sampler control to redraw just the flagged rows using an independent
random stream. This preserves coordinates and all non-flagged draws, subject
to the fixed-time run finishing at a different update.

For the CPU audit, run the commands below. The retrieval command with one slot
covers all shards. The measurement here used ranks 0–3 with `--slots 4` in parallel.
The PNG contacts are in `dev/ar09_vae/images/axis-overlap.png`,
`axis-retrieval-1.png`, `axis-retrieval-2.png` and `axis-geometry-1.png`.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12
.venv/bin/python -I scripts/analysis/ar09_vae/overlap.py
.venv/bin/python -I scripts/analysis/ar09_vae/retrieval.py --slots 1 --rank 0
.venv/bin/python -I scripts/analysis/ar09_vae/retrieval.py
.venv/bin/python -I scripts/analysis/ar09_vae/verify_retrieval.py
.venv/bin/python -I scripts/analysis/ar09_vae/exposure.py 0044 0045 0046 0047 --rows 24680 26573 28922 33187 34421 42983 49510
```

For the independent subset sensitivity check, restore CUDA visibility. The first
command caches the 993-image reference in a new directory identified by the exact
list of names. The second runs the same shared evaluator on the indicated weights.

```bash
unset CUDA_VISIBLE_DEVICES
export TORCH_HOME="$PWD/models/torch"
.venv/bin/python -I scripts/analysis/ar09_vae/exclude.py --exclude 277 427 443 793 812 942 962
.venv/bin/python -I scripts/analysis/ar09_vae/exclude.py 0045 --exclude 277 427 443 793 812 942 962
```

### Update 2026-12-12 — round 14 and overlap sensitivity

Use the original 1,000-image leaderboard for comparisons. Independently recompute
all statistics on the 993 Axis images left after removing the seven shared
photos from both sides of the calculation. Neither reference statistics nor
generated features from the full evaluation are reused. The two evaluations
agree to within 0.0021 absolute patch_fid. Mean absolute differences between
per-image PSNR in the rerun and the original rows on the retained images
were below 0.000004 dB. The overlap does not explain the measured gain.

| Model | Standard 1k patch_fid | 993 patch_fid | 993 fid | 993 PSNR | 993 ΔE00 |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 0.7171 | 0.7190 | 36.555 | 1.580 |
| 0044 | 0.3626 | 0.3642 | 0.2333 | 38.412 | 1.308 |
| 0054, aligned to FLUX.2 | 0.4351 | 0.4371 | 0.3425 | 38.009 | 1.352 |
| 0055, full decoder | 0.3540 | 0.3555 | 0.2235 | 38.608 | 1.284 |

On all 1,000 images 0055 reached 38.619 dB using the larger local decoder, gaining
0.20 dB over 0044 with decode latency rising from 47.55 to 80.82 ms. The raw
patch_fid gain of 0.0086 is within the 0.0136 difference between seeds for
0045 and 0052. Both 0054 and 0055 beat FLUX.2 full on PSNR for every image.
The [short generation test](ar09_generation.md) gives 124.13 FID for 0054 and
151.09 for 0055. The latter is a reconstruction candidate. 0054 is the stronger
choice for studying general learnability in this round.

### Update 2026-12-12 — paired decoder sizes and spatial dependence

Increasing the decoder from 27.95M to 49.62M parameters while keeping a
34.43M encoder improves PSNR by 0.20 and 0.25 dB in two comparisons. Parameter
counts include each side's 1×1 projection. The larger decoder also improves
patch_fid by 0.0086 and 0.0111 and generation FID by 1.73 and 1.69. The patch
differences are below the 0.0136 seed gap observed with 0045/0052. Latency
increases by 27–33 ms per decode. The two pairs have different samplers.
0044/0055 use the original training sampler, 0060/0063 the screened one.

All local pairs use raw weights after 30 minutes. Use the standard Axis v1
1k benchmark, RGB at 1024², posterior means, bf16 and no HFF. Timings are
batch-one means on one RTX 5090. The DiT column uses 15,136 updates with a
frozen VAE, EMA, Imagenette 128² and 3,925 generations at 24 uniform Euler
steps with no guidance. Alignment means adding 0.02 times raw posterior mean
MSE to an original FLUX.2 encoder during training. No teacher is needed after
training.

| Model | Encoder / decoder M | Encode / decode ms | patch_fid ↓ | fid | PSNR | ΔE00 | DiT FID ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full official | — | 65.91 / 123.97 | 0.7150 | 0.7152 | 36.57 | 1.577 | 116.52 |
| 0044 | 34.43 / 27.95 | 32.48 / 47.55 | 0.3626 | 0.2318 | 38.42 | 1.306 | 152.83 |
| 0055 | 34.43 / 49.62 | 33.06 / 80.82 | 0.3540 | 0.2221 | 38.62 | 1.282 | 151.09 |
| 0060 aligned | 34.43 / 27.95 | 32.63 / 51.36 | 0.4327 | 0.3419 | 37.99 | 1.355 | 123.49 |
| 0063 aligned | 34.43 / 49.62 | 33.16 / 78.69 | 0.4216 | 0.3090 | 38.24 | 1.324 | 121.80 |

0063 improves PSNR on 1,000/1,000 images vs FLUX.2 full and ΔE00 on 994.
On the CPU float32 tile test the maximum absolute difference in a 256²
central RGB crop between the tiled and full 0063 roundtrip is 1.52×10⁻⁶
on the [0,1] scale. The full decoder and small decoder layouts use the same
aligned padding for a grid-aligned 256² output core, with origins at
multiples of 64 pixels. Allow 192 pixels per side for the encoder and
24 latent cells per side for the decoder, or 320 pixels for the joint path.

The following commands generate the full allocation CSV at
`outputs/analysis/ar09_vae/capacity_30min.csv`, save the selected chart as
`dev/ar09_vae/images/capacity-0044-0055-0060-0063.png` and verify the tile
comparison on Axis image 0350.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
.venv/bin/python -I scripts/analysis/ar09_vae/capacity.py 0044 0055 0060 0063 --labels "Small decoder" "Full decoder" "Small + alignment" "Full + alignment"
.venv/bin/python -I scripts/analysis/ar09_vae/local_support.py --verify 0055 0063
```

### Update 2026-12-12 — changing loss and depth

The full-pair ablation uses the screened sampler, 4×256² training, and the same
evaluation as above. With a pretrained initialization, disabling the adversarial
gradient in 0065 improves both patch_fid and PSNR. The critic optimizer and
forwards are retained in this comparison. With the same adversarial objective
as 0064, setting the Gram weight to zero in 0066 costs 0.1443 patch_fid despite
the gain in PSNR. Its highest-frequency reconstructed luma power drops from
0.860 to 0.801 of source power over the first 32 saved images (0.375–0.5
cycles per pixel). Differences on those photos are illustrated in the
[detail test](ar09_noise.md#update-2026-12-12--losing-periodic-input-detail).

All four depth variants keep the 0065 objective. Remove one 512-channel
stride-8 residual block on the encoder or decoder side, or add two such
blocks with zero initial output. The minimum and maximum parameter counts
differ by 14.17M. The models differ by at most 0.0075 patch_fid, 0.05 dB
and 1.30 DiT FID. The choice of loss and teacher makes a larger difference.
Increasing the capacity of this particular stage shows little benefit at
30 minutes. This leaves the effect of placing the extra blocks on finer grids
open.

| Model | Encoder / decoder M | Axis patch_fid ↓ | PSNR | Encode / decode ms | 5 min DiT FID ↓ |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | — | 0.7150 | 36.57 | 65.91 / 123.97 | 116.52 |
| 0064 control | 34.43 / 49.62 | 0.3560 | 38.63 | 32.66 / 76.21 | 151.66 |
| 0065 zero GAN | 34.43 / 49.62 | 0.3407 | 38.98 | 32.97 / 78.18 | 152.10 |
| 0066 zero Gram | 34.43 / 49.62 | 0.5003 | 38.94 | 32.40 / 73.62 | 155.78 |
| 0067 critic LR ×4 | 34.43 / 49.62 | 0.3672 | 38.44 | 33.14 / 73.70 | 150.07 |
| 0068 encoder −1 | 29.70 / 49.62 | 0.3398 | 38.98 | 31.75 / 77.05 | 153.00 |
| 0069 decoder −1 | 34.43 / 44.90 | 0.3468 | 38.95 | 32.92 / 79.47 | 152.22 |
| 0070 encoder +2 | 43.87 / 49.62 | 0.3405 | 39.00 | 34.16 / 77.39 | 151.70 |
| 0071 decoder +2 | 34.43 / 59.06 | 0.3393 | 38.97 | 33.19 / 79.66 | 151.88 |

```bash
.venv/bin/python -I scripts/analysis/ar09_vae/capacity.py 0065 0068 0069 0070 0071 --labels "Control" "Encoder −1 block" "Decoder −1 block" "Encoder +2 blocks" "Decoder +2 blocks"
```

Open `dev/ar09_vae/images/capacity-0065-0068-0069-0070-0071.png`. Both sides
include the latent projections. This plot shows the fixed-time AR09 runs, with
no extrapolation to 120-minute training.

### Update 2026-12-12 — a second seed and a cheaper training loop

Repeat the adversarial gradient ablation on the full local pair at a second
seed. Each row is a completed 30-minute fine-tune with the screened 4KLSDB
sampler, four 256² crops per update, KL 1e-4 averaged over codes and no DCT.
The loss uses L1 plus 0.25 times VGG LPIPS with a Gram term of weight 0.3
inside that distance. The generator receives either the original adversarial
loss or zero weight. For 0065 and 0073 the discriminator still trains.
The evaluation uses the same Axis v1 1k 1024² posterior means, raw weights
and no HFF. References use the original full pairs with global operations.

| Model | Seed | Axis patch_fid ↓ | fid | PSNR | MSE | ΔE00 |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | — | 0.7150 | 0.7152 | 36.566 | 0.0004109 | 1.577 |
| KVAE-2D-3.0 | — | 1.7010 | 0.9308 | 37.328 | 0.0003301 | 1.407 |
| 0064 GAN | 0 | 0.3560 | 0.2146 | 38.631 | 0.0002889 | 1.280 |
| 0072 GAN | 1 | 0.3633 | 0.2249 | 38.602 | 0.0002912 | 1.286 |
| 0065 zero GAN | 0 | 0.3407 | 0.2025 | 38.978 | 0.0002682 | 1.273 |
| 0073 zero GAN | 1 | 0.3419 | 0.2027 | 38.973 | 0.0002685 | 1.273 |
| 0074 no critic | 0 | 0.3376 | 0.1994 | 38.999 | 0.0002673 | 1.271 |
| 0075 no critic, FLUX.2 target | 0 | 0.3981 | 0.2988 | 38.541 | 0.0002877 | 1.328 |

Within each seed, zeroing the GAN weight reduces patch_fid by 0.0153 and
0.0214. Mean patch_fid is 0.3413 vs 0.3596 and mean PSNR is 38.98 vs 38.62.
Removing the unused discriminator in 0074 saves enough time for 17,920
updates vs 16,400 in 0065. Device throughput also varies across runs.
On each of the 1,000 images 0074 and 0075 improve PSNR over FLUX.2.
The models differ sharply on the [generation test](ar09_generation.md#update-2026-12-12--released-kvae-and-local-flux2-controls).
0075 retains much more of the original encoder's structure and is the stronger
of these two for generation. Both models start from the original full weights,
with the same changes to both directions before optimization.

### Update 2026-12-12 — changing the KVAE encoder and decoder together

The [released KVAE](https://huggingface.co/kandinskylab/KVAE-2D-3.0) gives
strong [five-minute generation](ar09_generation.md#update-2026-12-12--released-kvae-and-local-flux2-controls)
despite a much higher Axis patch_fid than FLUX.2. Test the same paired
localization recipe on its 34.77M encoder and 50.80M decoder. Fit constants
for all 52 GroupNorm layers on 16 training crops and absorb them into
trainable pointwise affine layers. Keep the 1×1 projections that supply
decoder modulation from the same raw latent at all resolutions. Replace
both bottleneck attentions with 8×8 windows. The resulting models have
bounded support in each direction and 32 raw channels at stride eight.

Use the same 30-minute cap, 4×256² training, LPIPS with Gram, L1, KL, no
critic and screened 4KLSDB crops as 0074. 0080, 0082 and 0083 use LR 5e-6.
0081 uses LR 1e-6. 0082 adds weight 0.05 on raw mean squared error to a frozen
original KVAE encoder. 0083 uses weight 0.15 on the [DINO probe](ar09_generation.md#update-2026-12-12--a-noise-conditioned-dinov2-b-probe).
Teachers never run at inference.

Axis v1 1k 1024², raw weights, bf16 posterior means and 8-bit RGB output,
no HFF. Timings are batch one in ms on RTX 5090. The official references
include global operations. The two local FLUX.2 controls are the no-critic
models from round 19.

| Model | patch_fid ↓ | fid | PSNR | MSE | ΔE00 | Encode / decode ms | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 0.7152 | 36.57 | 0.0004109 | 1.577 | 65.91 / 123.97 | — |
| KVAE-2D-3.0 | 1.7010 | 0.9308 | 37.33 | 0.0003301 | 1.407 | 74.81 / 204.21 | — |
| 0074 local FLUX.2 | 0.3376 | 0.1994 | 39.00 | 0.0002673 | 1.271 | 32.38 / 71.10 | 17,920 |
| 0075 FLUX.2 target | 0.3981 | 0.2988 | 38.54 | 0.0002877 | 1.328 | 33.19 / 78.86 | 13,800 |
| 0080 local KVAE | 0.3781 | 0.2153 | 38.74 | 0.0002835 | 1.293 | 67.32 / 209.24 | 8,040 |
| 0081 lower LR | 0.4487 | 0.3011 | 38.40 | 0.0003011 | 1.325 | 71.23 / 211.41 | 7,872 |
| 0082 KVAE target | 0.4453 | 0.2714 | 38.45 | 0.0002983 | 1.327 | 67.55 / 186.05 | 7,896 |
| 0083 DINO probe | 0.4364 | 0.2608 | 38.50 | 0.0002948 | 1.321 | 69.69 / 199.96 | 7,120 |

All four localized KVAE runs improve PSNR on 1,000/1,000 images relative
to FLUX.2 full. 0080 moves farthest toward accurate reconstruction but loses
more generation quality than the other three. 0082 has the strongest short
generation FID among these local pairs. It costs 2.26 times as much
roundtrip time as 0075 with only 1.81% more parameters. Peak inference
allocations for the encoder and decoder are 1,546 and 2,561 MiB, down from
2,535 and 3,207 MiB in the released model. See
`dev/ar09_vae/images/capacity-0074-0075-0080-0082-0083.png`.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/data/calibrate_ar09_flux2.py --kvae
.venv/bin/python -I scripts/analysis/ar09_vae/capacity.py 0074 0075 0080 0082 0083 --labels "Local FLUX.2" "FLUX.2 teacher" "Local KVAE" "KVAE teacher" "DINO probe"
```

The [noise comparison](ar09_noise.md#update-2026-12-12--fine-tuning-a-local-kvae)
covers the 8-pixel phase effects. The [local support calculation](../../scripts/analysis/ar09_vae/local_support.py)
includes both KVAE resamplers and the decoder's latent conditioning at each scale.
The 1×1 projections and nearest-neighbor enlargement use a subset of the
locations required by the convolution path. For a 256² core aligned to 64 pixels,
the per-side margins are 192 pixels for the encoder and 24 latent cells for
the decoder. Combined support requires a 320 pixel margin. In a CPU float32
crop comparison at the center of Axis 0350 the max differences on RGB in [0,1]
are 1.61e-6 for 0080, 1.37e-6 for 0082 and 8.94e-7 for 0075.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/ar09_vae/local_support.py --verify 0080 0082 0075
```

### Update 2026-12-12 — training crop size at fixed time

Change the native crop side in 0074 while keeping the local full FLUX.2
initialization, batch of four, screened 4KLSDB sources at 1024², VGG and
Gram objective, nonzero KL and 30-minute cap. Each input is a crop without
resizing. All final Axis v1 1k roundtrips use 1024², posterior means, raw
weights, bf16 and PNG rounding. No HFF. The generation screen uses Imagenette
128², 15,136 updates of the 21.925M class-conditional DiT, EMA 0.999 and
3,925 generations per model at 24 uniform Euler steps with no guidance.
R² is the variance explained when fitting a 1×1 transform to FLUX.2 codes.

| Model | Crop side | Updates | Axis patch_fid ↓ | fid | PSNR | ΔE00 | R² | DiT FID ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | — | — | 0.7150 | 0.7152 | 36.57 | 1.577 | 1 | 116.52 |
| 0084 | 128 | 59,872 | 0.3382 | 0.1752 | 39.09 | 1.267 | 0.624 | 157.32 |
| 0085 | 192 | 28,704 | 0.3413 | 0.1864 | 39.07 | 1.263 | 0.645 | 154.01 |
| 0074 | 256 | 17,920 | 0.3376 | 0.1994 | 39.00 | 1.271 | 0.660 | 151.95 |
| 0086 | 384 | 7,832 | 0.3473 | 0.2327 | 38.84 | 1.289 | 0.693 | 148.10 |
| 0087 | 512 | 3,960 | 0.3607 | 0.2724 | 38.69 | 1.306 | 0.733 | 143.92 |

There is little separation on patch_fid between 128² and 256². Smaller
crops give better whole-image FID and PSNR. Larger crops preserve more
of the original latent representation and give stronger generation. At the
two extremes, the number of updates differs by a factor of 15.1. The
results do not isolate context from changes in optimization or exposure.
The [phase log](../../research/ar09_vae/log.md#round-22--axis-v1-1k-30-minutes)
includes matched noise and translation diagnostics.

### Update 2026-12-12 — faster KVAE fine-tuning

0088 changes two operations in 0082. At each decoder stage, broadcast the
bias and scale maps from the latent grid over subpixels in a reshaped
feature tensor. This avoids allocating two full-size maps. In the
[CPU check](../../scripts/analysis/ar09_vae/modulation.py), the complete
0082 decoder gives identical fp32 output on an irregular crop. The
modulation layer passes forward and gradient checks at factors 1, 2, 4 and 8.
Separately, use zero padding in the student wherever the original used
replication or reflection. Changing padding on trained 0082 lowers
single-image PSNR from 42.13 to 39.18 dB on Axis 0350 in a bf16
[preflight](../../research/ar09_vae/log.md#local-kvae-inference-preflight).
This change needs retraining. The frozen teacher keeps its original padding.

Use the same 30-minute schedule as 0082 and vary the weight on raw KVAE
mean matching. All local rows use one training seed. Roundtrip metrics
use Axis v1 1k 1024², raw weights, bf16 posterior means, 8-bit RGB and no
HFF. Timings are batch one on RTX 5090. The generation column uses the
[five-minute Imagenette protocol](../../research/ar09_vae/learnability/README.md#five-minute-evaluation-in-later-vae-rounds)
at 128², DiT EMA 0.999 and 24 uniform Euler steps without guidance or HFF.

| Model | Teacher | Steps | patch_fid ↓ | PSNR | Encode / decode ms | DiT FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | — | — | 0.7150 | 36.57 | 65.91 / 123.97 | 116.52 |
| KVAE-2D-3.0 | — | — | 1.7010 | 37.33 | 74.81 / 204.21 | 108.88 |
| 0082 | 0.05 | 7,896 | 0.4453 | 38.45 | 67.55 / 186.05 | 115.78 |
| 0088 | 0.05 | 11,728 | 0.4395 | 38.38 | 31.93 / 86.73 | 118.19 |
| 0089 | 0.02 | 11,624 | 0.4160 | 38.50 | 32.18 / 89.04 | 119.10 |
| 0090 | 0.10 | 12,720 | 0.4548 | 38.29 | 31.55 / 81.26 | 118.04 |
| 0091 | 0.20 | 11,312 | 0.4770 | 38.15 | 32.47 / 92.20 | 117.19 |

Peak training allocation drops from 15.00 GB to 8.56 GB from 0082 to
0088. Peak encoder / decoder allocation at 1024² falls from 1,546 / 2,561
MiB to 1,030 / 1,665 MiB. The 0.0058 patch_fid difference is smaller than
the observed seed spread in earlier FLUX.2 runs. On generated images KID
×1k rises by 2.57 ± 0.60, one paired sampling SE for fixed weights.
Throughput, boundary behavior and the number of training crops change
together. The faster setting makes a useful timing baseline. Keep 0082
for generation comparisons. Among 0088–0091, increasing the teacher
weight gives higher patch_fid and lower generation FID.

The aligned tile margins of 192 px in each direction and 320 px for a
combined pass still suffice on the central 256² of Axis 0350. Maximum
fp32 reconstruction difference from whole-frame evaluation was below
0.000002 for 0088, 0089 and 0091 in the
[local support check](../../scripts/analysis/ar09_vae/local_support.py).

## 2026-12-12 — texture loss and a matched second seed

Use the full local FLUX.2 pair, 84.05M parameters, 8×8 windows at the
bottleneck and no adversarial loss, DCT or teacher term. Train on
screened 4KLSDB crops for 30 minutes per GPU, four 256² examples per
update. Keep L1, 0.25 VGG LPIPS and KL 0.0001. At each of the first
three VGG levels, normalize the feature vector at each site and
form a channel Gram matrix averaged over the crop. Add the Frobenius
distance between real and reconstructed matrices to LPIPS with the
multiplier in the table. The outer weight of 0.25 also scales this term.

Axis v1 1k 1024², raw weights, bf16, rounded posterior-mean
reconstruction with no sampler or HFF. The last column uses the
[five-minute Imagenette DiT](ar09_generation.md) with 15,136 updates,
EMA 0.999 and 24 uniform Euler steps, no HFF. Only the VAE training
seed varies between replicates.

| Model | Gram | Seed | patch_fid ↓ | fid | PSNR | ΔE00 | DiT FID ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | — | — | 0.7150 | 0.7152 | 36.57 | 1.577 | 116.52 |
| 0092 | 0.15 | 0 | 0.3836 | 0.1906 | 39.14 | 1.248 | 153.22 |
| 0074 | 0.30 | 0 | 0.3376 | 0.1994 | 39.00 | 1.271 | 151.95 |
| 0101 | 0.30 | 1 | 0.3430 | 0.2023 | 38.98 | 1.273 | 151.50 |
| 0093 | 0.60 | 0 | 0.3082 | 0.2211 | 38.77 | 1.300 | 148.80 |
| 0100 | 0.60 | 1 | 0.3112 | 0.2219 | 38.78 | 1.298 | 148.52 |
| 0102 | 1.20 | 0 | 0.2885 | 0.2431 | 38.57 | 1.323 | 145.52 |
| 0103 | 2.40 | 0 | 0.2783 | 0.2800 | 38.30 | 1.353 | 140.84 |

On two seeds, moving from 0.30 to 0.60 reduces mean patch_fid from
0.3403 to **0.3097**. Mean PSNR falls from 38.99 to 38.78 dB, full
image FID rises from 0.2008 to 0.2215, and five-minute generation
FID improves from 151.72 to 148.66. The larger coefficients continue
in these directions on the first seed. This separation matters when
choosing a model. The preferred setting for patch statistics can give
worse full-frame statistics and less faithful pixels. The generation
gap to FLUX.2 is still 24.31 FID for 0103. Retain the aligned models
for downstream comparisons. See [round 26](../../research/ar09_vae/log.md#round-26--axis-v1-1k-30-minutes).

### Where does the extra fine detail come from?

Use [fidelity.py](../../scripts/analysis/ar09_vae/fidelity.py) and the
first 32 saved Axis v1 benchmark outputs, luma over 0.375–0.5 cycles per
pixel. These 32 examples mostly show animals. They give a useful
diagnostic on fur and scales. The full 1k set determines the ranking.

Divide every power by source power. Project the complex reconstruction
spectrum onto the source spectrum using a single real gain across the
band. The projection power is squared gain. The remaining power can
include small shifts, changes in local contrast and new textures. This
decomposition cannot identify which of those caused the error.

| Model | Total power | Projection power | Remaining power | Correlation |
|---|---:|---:|---:|---:|
| FLUX.2 full | 0.9913 | 0.3951 | 0.5962 | 0.6313 |
| 0092 | 0.8173 | 0.4094 | 0.4079 | 0.7078 |
| 0074 | 0.8771 | 0.4313 | 0.4458 | 0.7012 |
| 0093 | 0.9374 | 0.4490 | 0.4884 | 0.6921 |
| 0102 | 0.9847 | 0.4591 | 0.5256 | 0.6828 |
| 0103 | 1.0238 | 0.4606 | 0.5632 | 0.6707 |

From 0102 to 0103 only 0.0015 of the extra 0.0391 power falls in
the projection. The increase in texture strength and the drop in
correlation both replicate between 0101 and 0100. Check the effect of
matching spatial phase alongside Gram statistics.

See `dev/ar09_vae/images/texture/texture-sweep.png`,
`crops-flux2-0074-0093-0102-0103.png` and
`errors-flux2-0074-0093-0102-0103.png` in the same folder.
[texture.py](../../scripts/analysis/ar09_vae/texture.py) verifies the
pixels of all saved crops. Reproduce from the completed run directories.

```bash
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/results.py" --count 1
.venv/bin/python -I "$folder/fidelity.py" flux2 0074 0075 0092 0093 0100 0101 0102 0103
.venv/bin/python -I "$folder/texture.py"
```

## 2026-12-12 — interaction between texture and encoder alignment

Repeat the VGG sweep with a training-only FLUX.2 encoder. Add 0.02 times
the MSE between raw posterior means. Every local model starts from the
same pretrained full encoder and decoder, trains both for 30 minutes on
screened 256² crops and uses an 8×8 latent window. The table uses
raw checkpoints and posterior means, Axis v1 1k at 1024², no HFF.
The last column uses the [five-minute Imagenette protocol](ar09_generation.md)
with EMA, 24 uniform Euler steps, no guidance and no HFF. Each pair uses
seed 0, with the unaligned model first.

| Gram | Run pair | patch_fid ↓ | Full FID ↓ | PSNR dB ↑ | DiT FID ↓ |
|---|---|---:|---:|---:|---:|
| Reference | FLUX.2 full | 0.7150 | 0.7152 | 36.57 | 116.52 |
| 0.3 | 0074 → 0075 | 0.3376 → 0.3981 | 0.1994 → 0.2988 | 39.00 → 38.54 | 151.95 → 121.40 |
| 0.6 | 0093 → 0104 | 0.3082 → 0.3564 | 0.2211 → 0.3034 | 38.77 → 38.41 | 148.80 → 122.13 |
| 1.2 | 0102 → 0105 | 0.2885 → 0.3257 | 0.2431 → 0.3121 | 38.57 → 38.25 | 145.52 → 123.39 |
| 2.4 | 0103 → 0106 | 0.2783 → 0.3029 | 0.2800 → 0.3185 | 38.30 → 38.09 | 140.84 → 123.76 |

A second seed, 0107, repeats 0075 within 0.0013 patch_fid and 0.12
generation FID. As the Gram weight increases, the generation gain from
the teacher decreases from 30.55 to 17.08 FID. The corresponding
reconstruction cost also falls from 0.0605 to 0.0246 patch_fid. The
most textured aligned run 0106 loses 2.36 generation FID against
0075. Its paired KID difference is +0.88 ± 0.59 standard error
in units of 0.001. This is weak evidence on a single DiT training seed.
Each run includes the time spent on the frozen teacher. Run 0106
completed 15,352 updates against 16,344 for 0103.

The amount of fine texture at 2.4 converges across the two losses.
Power ratios are 1.0238 and 1.0241 for 0103 and 0106 on the first 32
Axis images. Correlations with the original high frequencies are 0.6707
and 0.6596. The teacher transfers latent structure and shifts the
balance between reconstruction and generation. These results concern
a local student initialized from the teacher's own weights. Test the
same supervision on fresh WiT weights before choosing a production recipe.

See `dev/ar09_vae/images/texture/texture-sweep.png` and the matching
`crops-flux2-0075-0104-0105-0106.png`. The [paired comparison table](../../scripts/analysis/ar09_vae/training_transfer.py)
records architecture, seed and recipe controls across the phase.
It writes `dev/ar09_vae/images/recipe-transfer.png` and
`outputs/analysis/ar09_vae/recipe_transfer_30min.csv`.

```bash
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/results.py" --count 1
.venv/bin/python -I "$folder/fidelity.py" 0104 0105 0106 0107
.venv/bin/python -I "$folder/texture.py" --models flux2 0075 0104 0105 0106
.venv/bin/python -I "$folder/training_transfer.py"
```

## 2026-12-12 — what comes from pretraining?

The 30-minute benchmark favors pretraining. The architecture comparison
from random weights favors the custom window pyramid at the tested
learning rate. Both results hold for this particular training recipe.
The [run files and results](../../research/ar09_vae/log.md#round-28--axis-v1-1k-30-minutes)
give all settings. Long-run scratch performance remains open.

### Matched 84M comparison

Use the screened 4KLSDB sampler, seed 1, 256², batch four, KL 0.0001,
L1, 0.25 × (VGG + 2.4 × normalized Gram) and no critic or teacher.
The two random local FLUX.2 models use the same tensors at step zero.
Every local FLUX.2 model has 52 pointwise affine layers and 8×8 latent
attention windows. Initialize the scratch affines to the identity and
set the log variance bias to −8. The pretrained initialization includes
the original posterior and the calibrated scales. The WiT is the
0050 network widened to 192/400/832 channels, four windows per side.
Both use RGB, 32 channels at stride eight and a stochastic posterior.

Axis v1 1k 1024², raw weights, bf16 posterior means, no HFF. Each
DiT uses its own frozen VAE, EMA, 15,136 updates on Imagenette 128²,
3,925 generations and 24 uniform Euler steps without guidance. The
first two reference rows are outside the matched comparison.

| Model | Start | LR | Updates | Crops | patch_fid ↓ | FID ↓ | PSNR dB ↑ | DiT FID ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | Released | — | — | — | 0.7150 | 0.7152 | 36.57 | 116.52 |
| 0050 compact WiT | Random | 3e−4 | 26,216 | 419,456 | 0.7471 | 0.1657 | 36.26 | — |
| 0108 local FLUX.2 | Random | 5e−6 | 16,400 | 65,600 | 38.0241 | 25.2663 | 24.98 | 245.32 |
| 0109 local FLUX.2 | Random | 1e−4 | 16,128 | 64,512 | 3.4460 | 1.1188 | 32.50 | 205.52 |
| 0110 WiT | Random | 1e−4 | 35,688 | 142,752 | 0.7861 | 0.2497 | 35.63 | 194.62 |
| 0111 local FLUX.2 | Pretrained | 5e−6 | 16,400 | 65,600 | 0.2793 | 0.2714 | 38.30 | 141.21 |

**Initialization.** Runs 0108 and 0111 saw exactly the same 16,400
batches. Transferring a fine-tuning rate to random weights badly
undertrains the model. A 20× larger rate recovers much of the loss
but leaves a large gap. With pretrained weights the seed-0 result
0103 (0.2783, 38.30 dB) repeats at 0.2793 on seed 1. Their
arithmetic mean is 0.2788 patch_fid and 38.30 dB.

**Architecture.** At LR 1e−4 the 84.18M WiT processes 2.21× as many
training examples as the 84.05M local FLUX.2. It also wins on whole
image FID, PSNR and five-minute generation vs 0109. The 4.66M model
0050 uses batch 16, a different sampler, learning rate, Gram coefficient
and critic. Its 0.7471 gives no clean estimate of the effect of scaling.
The [allocation tool](../../scripts/analysis/ar09_vae/capacity.py)
uses PyTorch's FLOP counter on meta tensors, dividing by two for
multiply-adds in convolutions and matrix products including attention.
These counts omit activations, normalization, data movement and losses.

| VAE | Encoder M | Decoder M | 1024² GMAC enc / dec | RTX 5090 batch-one ms enc / dec |
|---|---:|---:|---:|---:|
| 0050 | 2.1 | 2.6 | 59.8 / 71.8 | 3.31 / 4.23 |
| 0109 | 34.4 | 49.6 | 2170.0 / 4963.5 | 32.85 / 76.88 |
| 0110 | 38.0 | 46.2 | 1011.0 / 1220.3 | 16.60 / 20.32 |
| 0111 | 34.4 | 49.6 | 2170.0 / 4963.5 | 33.10 / 77.49 |

### Training curves

Measure the same 128 evenly spaced Axis images with the canonical
evaluator and its own statistics. This gives 2,048 patches per point.
Use these values only for comparisons inside this table. The different
number of patches changes absolute FID substantially. Final replay
matched every image's PSNR, MSE and CIEDE2000 exactly. All runs
include the 0.98–1.31 seconds spent saving intermediate weights.

| Run | Initial | 5 min | 10 min | 15 min | 20 min | 25 min | 30 min |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0108 | 410.19 | 98.84 | 84.64 | 74.83 | 67.44 | 68.10 | 67.76 |
| 0109 | 410.19 | 52.59 | 30.14 | 24.22 | 18.80 | 15.47 | 13.50 |
| 0110 | 398.89 | 22.95 | 13.14 | 9.76 | 7.50 | 4.90 | 3.99 |
| 0111 | 3.96 | 1.98 | 1.94 | 1.88 | 1.82 | 1.75 | 1.73 |

At 47,904 crops (10 min), 0110 reaches 13.14 versus 15.47 at
53,856 crops (25 min) for 0109. The corresponding PSNRs are 29.90
and 31.80 dB. At 24,352 crops, 0110 reaches 22.95 compared with
24.22 after 32,448 crops for 0109. The WiT advantage on patch statistics
therefore extends to checkpoints with fewer updates. The wall-clock
decay means different rates at these points. The WiT curve is still
falling at 30 minutes. Extrapolating the long-run winner from these
differences would be premature.

The generation gap deserves its own experiments. At the same time
budget the large WiT reaches only 43.8% ten-way ridge accuracy from
latent channel means and deviations. The pretrained local model
reaches 72.3%. On the Axis 0350 portrait, 0109 and 0111 have nearly
equal 10% per-channel noise PSNR, 42.09 and 42.07 dB. The scratch
model spreads color errors across flat surfaces and 0111 concentrates
more energy at object boundaries. The [noise measurements](ar09_noise.md)
and [generation results](ar09_generation.md) measure distinct properties.

The CPU noise grid is at `dev/ar09_vae/images/round28-errors-8x.png`.
The [training curves](../../scripts/analysis/ar09_vae/training_curve.py)
are in `dev/ar09_vae/images/curves/`, with a second view by crop count.
Use the following commands after training.

```bash
folder=scripts/analysis/ar09_vae
models=(0108 0109 0110 0111)
.venv/bin/python -I "$folder/training_curve.py" measure "${models[@]}"
.venv/bin/python -I "$folder/training_curve.py" plot "${models[@]}"
.venv/bin/python -I "$folder/capacity.py" 0050 "${models[@]}" --labels 'WiT compact' 'Random 5e-6' 'Random 1e-4' 'WiT large' 'Pretrained 5e-6'
.venv/bin/python -I "$folder/texture.py" --models flux2 0050 "${models[@]}" --heading 'Scratch and pretrained VAEs after 30 minutes'
```

## 2026-12-12 — Which loss settings transfer to scratch models?

On the 4.66M WiT, **remove the critic and keep the lower texture
weight of the two tested**. Both changes improve patch_fid, full-image
FID, PSNR and color error in the 30-minute test. The effects of the
texture loss differ across architectures and initializations.

All rows use Axis v1 1k at 1024², posterior means, a single decode, bf16,
8-bit output and no HFF. New models use the same screened 4KLSDB sampler,
seed 0, 256² crops, KL 0.0001 and L1 + 0.25 × (VGG + weight × Gram).
The 4.66M WiT starts from scratch and uses batch 16 and LR 0.0003.
The 84M local FLUX.2 rows start from pretrained weights and use batch
4 and LR 0.000005. Compare changes **within** a family. The design
does not isolate which difference between families causes the reversal.

| Weights | Family | Critic | Gram | patch_fid ↓ | FID | PSNR | ΔE00 |
|---|---|---|---:|---:|---:|---:|---:|
| FLUX.2 full | Released | — | — | 0.7150 | 0.7152 | 36.566 | 1.577 |
| 0093 | Local FLUX.2 | No | 0.6 | 0.3082 | 0.2211 | 38.775 | 1.300 |
| 0103 | Local FLUX.2 | No | 2.4 | 0.2783 | 0.2800 | 38.297 | 1.353 |
| 0112 | WiT | Yes | 0.6 | 0.7633 | 0.1650 | 36.307 | 1.685 |
| 0113 | WiT | No | 0.6 | 0.7280 | 0.1521 | 36.391 | 1.587 |
| 0114 | WiT | Yes | 2.4 | 0.8446 | 0.2642 | 35.153 | 1.934 |
| 0115 | WiT | No | 2.4 | 0.8194 | 0.2561 | 35.327 | 1.790 |

At 0.6, removing the critic improves PSNR on 742 images and color
error on 998. At 2.4, it improves PSNR on 912 and color error on 999.
Raising Gram from 0.6 to 2.4 lowers PSNR for every image in both
WiT pairs, by 1.153 and 1.064 dB on average. These are paired image
comparisons at one training seed.

The [comparison script](../../scripts/analysis/ar09_vae/training_transfer.py)
writes `dev/ar09_vae/images/recipe-transfer.png` and
`outputs/analysis/ar09_vae/recipe_transfer_30min.csv`. The [noise
comparison](ar09_noise.md#setup) uses the same standard-normal draw for
each model, rescaled by its own per-channel standard deviations. On Axis
0350, at 10% noise, 0113 scores 41.07 dB and FLUX.2 42.11 dB against
their own clean outputs. The contrast is visible in
`dev/ar09_vae/images/round29-errors-8x.png`. On 24 training crops the
0113 edge regions take 12.2% of perturbation energy compared with 33.8%
for FLUX.2 full. The compact model still spreads error across smooth areas.

The [five-minute DiT test](ar09_generation.md#update-2026-12-12--five-minute-evaluation-pipeline)
rates 0112 / 0113 / 0114 / 0115 at 194.73 / 191.38 / 204.61 / 196.31
generation FID versus 116.52 for FLUX.2 full. The 21.925M class-conditional
model uses 15,136 updates on Imagenette 128², EMA 0.999 and 3,925 generations
with 24 Euler steps and no guidance or HFF. All four achieve only 23–24%
nearest-center class accuracy. This motivates testing explicit supervision
of the scratch encoder separately from the reconstruction loss.

### Where does texture pressure enter the gradient?

Compare the encoder's final posterior convolution with the decoder's final
convolution. For the scratch model this is the convolution before the last
pixel shuffle. Compute gradients with and without the Gram contribution on
the same posterior draw. The other terms are L1, 0.25 × VGG and 0.0001 × KL.
Use 16 evenly spaced 256² training crops excluding the dataset endpoints, four
batches of four, CPU float32 and no critic, teacher, sampler or HFF.

The ratios divide the norm of the **Gram contribution alone** at weight 0.6
by the norm from the other terms. At 2.4 this ratio is exactly four times
as large for a fixed state and batch. Cosine compares those two gradient
components. Entries are medians over four batches.

| State | Posterior ratio | Cosine | Decoder ratio | Cosine |
|---|---:|---:|---:|---:|
| 0113 random initialization | 4.005 | −0.251 | 5.249 | −0.303 |
| 0113 at 30 min | 0.620 | 0.292 | 1.861 | 0.092 |
| 0115 at 30 min | 1.084 | 0.595 | 3.891 | 0.284 |
| Local FLUX.2 full initialization | 0.871 | 0.222 | 3.645 | 0.619 |
| 0093 at 30 min | 0.555 | 0.656 | 2.977 | 0.263 |
| 0103 at 30 min | 2.272 | 0.114 | 9.675 | 0.656 |

At scratch initialization, even the smaller coefficient produces a large
gradient opposing some of the other losses. The pretrained initialization
starts with positive cosines on both heads. After 30 minutes the cosines
are positive in all four checkpoints. This motivates a warmup test. The
calculation omits Adam's adaptive preconditioning and clipping and cannot
establish why a run wins.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 \
  .venv/bin/python -I scripts/analysis/ar09_vae/texture_gradient.py \
    initial_wit 0113 0115 initial_flux 0093 0103 0110
```

### Tiling a scratch WiT

For the specific 0113 and 0110 topologies, trace each requested output
interval back through the 3×3 depthwise convolution and then the shifted
window in each block. This includes padding at the image edge and never
wraps to the other side. The stride-8 windows have a 64-pixel period.
Use tile origins and output core boundaries divisible by 64 pixels.
A core beginning at another phase needs a separate support calculation.

| Path | Required margin on each side in RGB pixels | Margin rounded up to 64 |
|---|---:|---:|
| Encoder | 148 | 192 |
| Decoder | 192 | 192 |
| Encode then decode in one tile | 340 | 384 |

The decoder margin is 24 latent cells. This is a safe upper bound on the
graph dependency, regardless of how small the outer weights become.
On the central 256² crop of Axis 0350 at 1024², CPU float32, posterior mean
and no HFF, 0113 matches the untiled encoder and decoder exactly. The largest
absolute difference with 0110 is 0.0000062 for raw means and zero for RGB
decoded from the same means. For the combined path use a 1152² reference
with 64 extra reflected pixels per side. Both models reproduce the central
256² RGB crop exactly. These checks complement the separate perturbation
test at opposite borders.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 \
  .venv/bin/python -I scripts/analysis/ar09_vae/local_support.py --verify 0113 0110
```

### 2026-12-12 — How much teacher context is unavailable to a local student?

Take 16 photos from the 4KLSDB cache, the alternating held-out rows of the
teacher conversion test. Compare center crops at three sizes without resizing.
Compute raw posterior means for the central 128×128 pixels (16×16 codes)
using CPU float32, no sampling or HFF. Every window has the same phase in
all crops. Divide RMS change by the square root of the mean channel variance
in the larger input, pooled over the same 16 core regions. The released
teachers use raw posterior means before wrapper scaling, as in alignment.

| Encoder | 256 vs 1024 | 512 vs 1024 | Largest raw change, 512 vs 1024 |
|---|---:|---:|---:|
| FLUX.2 full | 31.64% | 19.29% | 3.001 |
| KVAE-2D-3.0 | 31.37% | 17.97% | 1.255 |
| 0106 local FLUX.2 | 10.24% | <0.01% | 0.00000734 |
| 0089 local KVAE | 7.86% | <0.01% | 0.00000358 |
| 0113 WiT | 0.08% | <0.01% | 0.00000096 |

The 512 crop provides 192 pixels of context per side. This contains the
local encoders' complete support. Changing only more distant regions
changes the two released encoders appreciably. A per-channel offset
constant over the 16×16 core accounts for 61.5% and 67.1% of their squared
differences. The 256 crop has just 64 pixels of context. Its differences
can include legitimate local dependencies in the student.

There is a simple bound for this **paired** comparison. With equally weighted
targets from 512 and 1024 inputs, an encoder restricted to the same visible
neighborhood must give a common prediction. The best common prediction for
each coordinate is the midpoint. The minimum mean squared error averaged
over both targets is a quarter of the squared difference. This gives
0.02709 raw MSE for FLUX.2 and 0.00777 for KVAE on these pairs.
The 256² training objective uses one crop per target, so this bound does
not apply to its reported training loss.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=14
script=scripts/analysis/ar09_vae/teacher_context.py
.venv/bin/python -I "$script" --wide flux2 kvae 0106 0089 0113
.venv/bin/python -I "$script" --plot flux2 kvae 0106 0089 0113
```

See `dev/ar09_vae/images/teacher-context.png`. The two heatmaps with
visible differences use the example closest to median pooled change
across the released encoders. All five images use the same scale.

### 2026-12-12 — Moving a code toward the teacher after training

Keep the decoder fixed and move the raw posterior mean 10% toward the
teacher on the same 16 complete 256² 4KLSDB crops as the context test.
Use CPU float32, no sampling or HFF, clipped RGB without byte rounding.
Distinguish this displacement from adding 10% random noise. Its norm
depends on how well the student already matches its teacher, and the
error has spatial and channel correlations.

For each photo and channel, break the difference into three orthogonal
parts. The first is a spatial constant. The second is the spatial
variation of the 2×2 block means, broadcast back within each block.
The third is the residual within each block. Intervene separately on
each part. The four Δ columns are changes to mean PSNR in dB. They need
not sum because the decoder and PSNR are nonlinear. The last column
reports the RMS change to the decoded image on a 0–255 scale for the
joint intervention.

| Model | Teacher | Weight | Clean dB | Δ constant | Δ pooled | Δ detail | Δ all | RGB RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0116 WiT | FLUX.2 | 0.02 | 34.69 | −0.902 | −2.084 | −0.843 | −3.258 | 4.72 |
| 0117 WiT | FLUX.2 | 0.10 | 33.27 | −0.177 | −0.377 | −0.113 | −0.684 | 2.10 |
| 0106 local fine-tune | FLUX.2 | 0.02 | 35.97 | −0.277 | −0.134 | −0.016 | −0.468 | 1.30 |
| 0118 WiT | KVAE | 0.02 | 34.92 | −2.311 | −2.998 | −1.262 | −4.952 | 6.41 |
| 0119 WiT | KVAE | 0.10 | 34.43 | −0.613 | −1.131 | −0.341 | −1.931 | 3.34 |
| 0089 local fine-tune | KVAE | 0.02 | 36.21 | −0.446 | −0.093 | −0.022 | −0.558 | 1.37 |

Moving the entire code closer reduces PSNR on all 16 photos with all
six models. In both local fine-tunes the spatial constant accounts for
19–26% of the squared correction but has the largest effect on RGB.
In the WiTs it accounts for 10–14%. The pooled component accounts for
54–57% and has the largest effect. The constant component has the highest
RGB RMS per unit raw displacement in all six models. This supports
measuring low-frequency errors separately. It does not tell us how
the decoder would adapt if we changed the training objective. The 16
images are disjoint from the linear teacher calibration, but available
to VAE training. The [standard evaluation](../../research/ar09_vae/log.md#round-30--axis-v1-1k-30-minutes)
uses all 1,000 Axis photos at 1024².

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/teacher_context.py" 0116 0117 0118 0119 --teacher flux2
.venv/bin/python -I "$folder/teacher_bands.py" --teacher flux2 0116 0117 0106
.venv/bin/python -I "$folder/teacher_bands.py" --teacher kvae 0118 0119 0089
```

### 2026-12-12 — Color initialization and channel allocation

Use a matched 30-minute test starting from 0113, a 4.658M local WiT
with 48, 96 and 192 channels at strides 2, 4 and 8. Both sides use four
shifted-window blocks at stride eight. Test wider variants that keep
the same depth, window size and batch size. Test a separate change to
the initial filters of the compact network. Keep the 256² crop size,
batch 16, seed 0, LR 0.0003, AdamW, 400-step warmup, Gram 0.6 inside
0.25 × perceptual, L1, KL 0.0001, and no critic or teacher. All models
train on the screened 4KLSDB cache. Scores use Axis v1 1k 1024², raw VAE
weights, bf16 posterior means, one decode and no HFF. DiT FID comes
from the same [short Imagenette test](ar09_generation.md#update-2026-12-12--aligning-local-wits-from-scratch).

| Run | Start | Widths | M params | GMAC | Steps | patch_fid ↓ | PSNR | FID | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | Released | — | — | — | — | 0.7150 | 36.57 | 0.7152 | 116.52 |
| 0113 | Random | 48/96/192 | 4.66 | 132 | 25,400 | 0.7280 | 36.39 | 0.1521 | 191.38 |
| 0120 | Bilinear | 48/96/192 | 4.66 | 132 | 25,912 | 0.6858 | 36.59 | 0.1633 | 191.55 |
| 0121 | Quadratic | 48/96/192 | 4.66 | 132 | 25,448 | 0.6916 | 36.54 | 0.1445 | 189.72 |
| 0122 | Random | 48/96/384 | 14.55 | 300 | 22,520 | 0.6878 | 36.70 | 0.1506 | 193.82 |
| 0123 | Random | 96/192/384 | 18.44 | 512 | 17,424 | 0.6821 | 36.62 | 0.1497 | 192.31 |

At matched time, widening the bottleneck by itself gains 0.0402
patch_fid and 0.31 dB. Widening both finer stages as well costs another
5,096 updates, gains 0.0057 patch_fid and loses 0.07 dB. The smaller
difference needs replication. 0123 reaches the best measured patch_fid
of a scratch model at this stage without a fixed DCT. 0022 with hard
DCT gave 0.6836 with more pronounced seams under latent noise. The
five-minute generation FIDs show little improvement. The [full
covariance probe](ar09_generation.md#update-2026-12-12--does-channel-mixing-explain-the-gap)
also puts all four at 46.7–48.2% vs 48.4% for 0113 and 90.2% for FLUX.2.

For 0120 and 0121, reserve 24 random orthogonal directions during
initialization only. In each 8×8 tile, the starting encoder transmits
16 averages of (R + 2G + B)/4 over 2×2 pixel cells. It also transmits
four averages per color difference, (R − B)/2 and (2G − R − B)/4,
over 4×4 cells. The starting decoder uses overlapping separable filters.
The two phases of each upsample use [1,3,0]/4 and its reversal in 0120,
and [5,30,−3]/32 and its reversal in 0121. The residual branches can
change every component. No additional inference operation remains.

On 16 center crops from 4KLSDB at 256² in CPU float32, the analytical
starting projection and synthesis agree with the network within 0.000004.
On the eight odd-indexed crops of this group, using the initial projection
and synthesis gives 30.48/32.00 dB. After training, projecting the new
encoder means onto the original directions and applying only the initial
synthesis gives 14.09/13.20 dB. Even fitting a new 1×1 affine projection of
all 32 channels on the eight other crops gives only 21.93/21.15 dB with
the initial synthesis. The VAE changes the starting representation.
There is evidence of periodic sensitivity despite this. The 10%
channel-scaled noise boundary ratios are 1.16/1.20 vs 0.98 for 0113 and
3.59 for 0022. 0123 gives 0.93, with a 1.27 max/min phase ratio. See
`dev/ar09_vae/images/round31-errors-8x.png` and the [full measurements](../../research/ar09_vae/log.md#round-31--axis-v1-1k-30-minutes).

#### Sensitivity of the patch_fid comparison to individual photos

Replay 0113, 0120, 0122 and 0123 to extract activations. Confirm all
4,000 PSNR values to within 2e−14 dB. Computing the real Inception
activations on CPU changed the maximum covariance entry by 0.00162.
Use CUDA with the original real-image batch size of 16 instead. The
reference covariances then match to 3.2e−14 and all four patch_fid
scores reproduce within 3e−8. The original measurements remain in
their respective output directories.

Remove one group of 50 whole images from both the real and predicted
features at a time, keeping 950 images and their 15,200 patches. Form
20 disjoint groups using seed 12345. Evaluate the standard covariance
formula in float64 using the symmetric eigenproblem. SE is the paired
[delete-group standard error](../../research/ar09_vae/steppe/README.md#paired-omissions-for-patch_fid).
This holds the training seeds and trained networks fixed.

| Difference | Full patch_fid change | SE | Range of changes over omissions |
|---|---:|---:|---:|
| 0120 minus 0113 | −0.04219 | 0.00527 | −0.04493 to −0.04038 |
| 0122 minus 0113 | −0.04018 | 0.00406 | −0.04279 to −0.03897 |
| 0123 minus 0113 | −0.04585 | 0.00383 | −0.04946 to −0.04557 |
| 0122 minus 0120 | +0.00201 | 0.00595 | −0.00136 to +0.00437 |
| 0123 minus 0120 | −0.00366 | 0.00417 | −0.00603 to −0.00180 |
| 0123 minus 0122 | −0.00567 | 0.00501 | −0.00802 to −0.00277 |

The original benchmark of 0120 reported 43.76/43.90 ms on GPU 0 for
the two stages. Three additional repetitions with the same speed
function on GPU 0 gave 3.49–3.59/4.40–4.49 ms, consistent with the
identical graph of 0113. Use the repeats when estimating cost. The
capacity chart `dev/ar09_vae/images/capacity-0113-0122-0123-0110-0103.png`
uses 0113 for the compact network. The last two rows of the chart
include 0110 and 0103 as larger reference architectures with different
training settings.

```bash
folder=scripts/analysis/ar09_vae
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/pyramid_prior.py" 0113 0120 0121 0122 0123
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/patch_effect.py" --extract --retime original 0113 0120 0122 0123
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/patch_effect.py" 0113 0120 0122 0123
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/capacity.py" 0113 0122 0123 0110 0103 \
    --labels 'WiT compact' 'Wider neck' 'Wider all' 'WiT large' 'Local FLUX.2'
```

## 2026-12-13 — stronger texture matching and a wider scratch student

[Round 32](../../research/ar09_vae/log.md#round-32--axis-v1-1k-30-minutes)
used screened 4KLSDB crops, 30 minutes per GPU, raw weights at the end,
Axis v1 1k 1024², posterior means, bf16, no sampler or HFF. Each student
uses a nonzero KL loss. All teachers are absent at inference. The last
two columns come from the separate [Imagenette generation
test](ar09_generation.md) with the same class and noise draws, 15,136
DiT updates, EMA 0.999 and 3,925 generations using 24 uniform Euler steps,
no guidance or HFF. Accuracy measures the generated images.

| VAE | Start | Teacher | Gram | patch_fid ↓ | FID | PSNR | DiT FID ↓ | Accuracy % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | Released | — | — | 0.7150 | 0.7152 | 36.57 | 116.52 | 61.58 |
| 0103 | Local FLUX.2 | None | 2.4 | 0.2783 | 0.2800 | 38.30 | 140.84 | 47.16 |
| 0124 | Local FLUX.2 | None | 4.8 | 0.2675 | 0.2944 | 38.07 | 137.50 | 49.78 |
| 0106 | Local FLUX.2 | FLUX.2 ×0.02 | 2.4 | 0.3029 | 0.3185 | 38.09 | 123.76 | 56.18 |
| 0125 | Local FLUX.2 | Mapped KVAE ×0.02 | 2.4 | 0.2993 | 0.2755 | 38.09 | 125.17 | 55.54 |
| 0113 | 4.66M WiT | None | 0.6 | 0.7280 | 0.1521 | 36.39 | 191.38 | 22.73 |
| 0118 | 4.66M WiT | KVAE ×0.02 | 0.6 | 0.8133 | 0.2000 | 36.19 | 180.92 | 26.83 |
| 0119 | 4.66M WiT | KVAE ×0.10 | 0.6 | 1.1632 | 0.3971 | 35.67 | 172.57 | 31.36 |
| 0126 | 4.66M WiT | KVAE ×0.10→0.02 | 0.6 | 0.9077 | 0.2576 | 36.11 | 176.77 | 28.71 |
| 0123 | 18.44M WiT | None | 0.6 | 0.6821 | 0.1497 | 36.62 | 192.31 | 23.59 |
| 0127 | 18.44M WiT | KVAE ×0.10 | 0.6 | 1.0313 | 0.3701 | 36.06 | 170.35 | 32.79 |

The Gram column is the multiplier inside the 0.25 perceptual term. Going
from 2.4 to 4.8 cuts patch_fid by 0.01072 in this single seed. PSNR
falls on 997 of 1,000 photographs. On the first 32 saved images, power
at 0.375–0.5 cycles per pixel rises from 102.38% to 104.45% of input.
The share of input power recovered in the projection onto the original
complex spectrum falls from 46.06% to 45.26%. Power orthogonal to the
source rises from 56.32% to 59.19%. See the [decomposition](#where-does-the-extra-fine-detail-come-from).
The last increase adds high-frequency energy while slightly reducing
correlation to the original detail. For production, review the
actual textures alongside patch_fid.

The [training-only KVAE map](../../research/ar09_vae/instruction.md#local-mapping-for-a-training-only-teacher)
makes a competitive teacher for the local FLUX.2 pair. Relative to the
direct target, the full-image FID gain of 0.0430 is larger than the
patch_fid gain of 0.0036. DiT FID worsens by 1.41. Both give exactly
79.52% accuracy on the basic latent class probe, compared with 74.55%
for 0124. There is little evidence for choosing the more complex
mapping to improve learnability.

For the compact scratch model, linearly lowering the KVAE coefficient
between 40% and 80% of training gives an intermediate point on both
benchmarks. At a fixed 0.10, doubling all three widths has a larger
benefit for the aligned pair than the unaligned pair. The gain in
patch_fid is 0.1319 with supervision and 0.0459 without. Wider layers
also improve the linear transfer R² to KVAE from 0.492 to 0.529 with
supervision. This is still far below 0.892 for the local KVAE student
0089. Width and teacher alignment both need tests at the longer budget.

Figures in the workspace are `dev/ar09_vae/images/texture/texture-sweep.png`,
`dev/ar09_vae/images/texture/crops-flux2-0074-0093-0103-0124-0106.png`
and `dev/ar09_vae/images/round32-errors-8x.png`.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/fidelity.py" 0124 0125 0126 0127
.venv/bin/python -I "$folder/results.py" --minutes 30
.venv/bin/python -I "$folder/texture.py" --models flux2 0074 0093 0103 0124 0106 \
  --heading 'How much texture is recovered at higher Gram weights?'
```

## 2026-12-13 — how much error can the decoder remove with different codes?

Test whether the aligned scratch models have lost the ability to
represent fine image detail entirely. Freeze every parameter, start
from each encoder's posterior means and optimize the latent array
against the original RGB. This diagnostic can access the target image.
It does not measure a deployable roundtrip or the optimum of the
decoder.

Use the 16 4KLSDB crops in the [context study](#2026-12-12--how-much-teacher-context-is-unavailable-to-a-local-student),
256², CPU float32, no HFF. References use the released raw decoders,
students their raw weights at 30 minutes. Perturb each raw channel in
units of the standard deviation of its clean means on these 16 crops.
Optimize the sum of per-image log MSE in batches of four. Use L-BFGS
with history ten, initial LR 1 and a strong Wolfe line search. Allow
12 function evaluations per step. The earlier preliminary setting of one
could stall on rejected steps and understated the gains. The following
table replaces those preliminary diagnostic estimates. Clip outputs
before computing mean PSNR in dB. No byte rounding. Shift is mean RMS
movement in standardized coordinates after 16 steps. SE is the paired
standard error over the 16 photographs, conditional on the decoders
and fixed batch groups.

| Model | Encoder dB | After 16 | Gain ± SE | Shift | After 64 |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 34.93 | 36.73 | 1.80 ± 0.10 | 0.050 | — |
| KVAE-2D-3.0 | 35.57 | 37.03 | 1.46 ± 0.10 | 0.039 | — |
| 0106 local FLUX.2 | 35.97 | 37.26 | 1.29 ± 0.12 | 0.048 | — |
| 0089 local KVAE | 36.21 | 37.36 | 1.14 ± 0.10 | 0.044 | — |
| 0113 compact WiT | 35.08 | 35.81 | 0.72 ± 0.06 | 0.079 | 36.10 |
| 0117 compact + FLUX.2 | 33.27 | 34.45 | 1.18 ± 0.09 | 0.061 | 35.43 |
| 0119 compact + KVAE | 34.42 | 35.34 | 0.91 ± 0.06 | 0.055 | 35.77 |
| 0123 wide WiT | 35.22 | 35.99 | 0.78 ± 0.05 | 0.084 | 36.31 |
| 0127 wide + KVAE | 34.72 | 35.66 | 0.94 ± 0.06 | 0.051 | 36.23 |

Every image improves for each model at 16 steps. With the compact
models, the 0113 minus 0119 gap changes from 0.659 to 0.334 dB at 64
steps. At the larger width, the 0123 minus 0127 gap changes from
0.493 to 0.077 ± 0.045 dB. The extra improvement in the aligned model
is 0.416 ± 0.068 dB. In 0127 the raw MSE relative to the KVAE teacher
increases from 0.3762 to 0.3879, or 3.1%, as PSNR gains 1.51 dB.

The wide aligned decoder can represent much of the missing detail at
other codes. Both the training objective and optimization of the
encoder could affect how close the posterior means come to those codes.
The extra steps optimize PSNR alone. They can trade away texture,
latent structure or diffusion performance. The same step count also
need not give equal convergence in networks of different sizes.
Use this observation to motivate tests of partial alignment and more
training time.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/teacher_context.py" flux2 kvae 0106 0089 0113 0117 0119 0123 0127
.venv/bin/python -I "$folder/refine_codes.py" --steps 16 flux2 kvae 0106 0089
.venv/bin/python -I "$folder/refine_codes.py" --steps 64 0113 0117 0119 0123 0127
```

## 2026-12-13 — matching 30 and 120 minute training

Four longer runs start from the same initial conditions as their
short parents. Within each pair, the [code audit](../../scripts/analysis/ar09_vae/duration.py)
checks the Python syntax trees after removing just the intermediate
checkpoint saves and reverting the time budget. All use seed 0,
screened 4KLSDB crops at 256², bf16 autocast, fused AdamW with β of
0.9 and 0.99, weight decay 0.01 and gradient norm clipping at one.
After warmup, hold the peak learning rate through half the allotted
time. Decay linearly to a 1% floor. Update the rate every eight steps.

Use mean absolute error on RGB in [−1,1], plus 0.25 times the sum of
VGG LPIPS and weighted texture loss, plus 0.0001 times the mean KL
per latent element. Texture loss sums Frobenius distances between
spatially averaged Gram matrices of the first three normalized VGG
feature maps. No critic, DCT or global inference path. During training
the decoder receives a sample from the diagonal Gaussian posterior.

* Local FLUX.2 starts from the full encoder and decoder with calibrated
  pointwise affine layers and 8×8 local attention. Batch 4, peak
  5e−6 and 160 warmup updates. 0124 and 0128 use Gram 4.8.
  0106 and 0129 use Gram 2.4 and add 0.02 times the MSE to raw
  FLUX.2 full posterior means on the entire batch.
* The scratch 96/192/384 WiT uses Gram 0.6, batch 16, peak 3e−4
  and 400 warmup updates. 0123 and 0130 use no teacher. 0127 and
  0131 add 0.1 times the MSE to raw KVAE-2D-3.0 posterior means on
  four crops per update. All teachers are frozen and training-only.

### Matched outcomes

All pairs show the 30-minute result first and the 120-minute result
second. Score Axis v1 1k at 1024², raw VAE weights and posterior means,
one decode, byte quantization, no HFF. Each patch_fid uses 16,000
256² patches. Generation uses a fresh 21.925M class-conditional DiT
per VAE, EMA 0.999 after 15,136 updates on Imagenette 128². Use 3,925
draws with 24 uniform Euler steps, no guidance or HFF. The audit
checks identical DiT starting weights, draws and sampler controls.

| Runs | Updates | patch_fid ↓ | FID | PSNR dB | DiT FID ↓ | DiT class % |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | Released | 0.7150 | 0.7152 | 36.57 | 116.52 | 61.58 |
| KVAE-2D-3.0 | Released | 1.7010 | 0.9308 | 37.33 | 108.88 | 65.02 |
| 0124 → 0128 | 17,016 → 68,072 | 0.2675 → 0.2548 | 0.2944 → 0.2212 | 38.07 → 38.37 | 137.50 → 149.31 | 49.78 → 43.29 |
| 0106 → 0129 | 15,352 → 56,592 | 0.3029 → 0.2928 | 0.3185 → 0.2576 | 38.09 → 38.31 | 123.76 → 124.32 | 56.18 → 55.82 |
| 0123 → 0130 | 17,424 → 77,216 | 0.6821 → 0.4206 | 0.1497 → 0.1539 | 36.62 → 38.17 | 192.31 → 189.28 | 23.59 → 22.98 |
| 0127 → 0131 | 14,168 → 56,584 | 1.0313 → 0.6316 | 0.3701 → 0.3326 | 36.06 → 36.89 | 170.35 → 154.00 | 32.79 → 40.66 |

Longer training improves patch_fid in every pair. It helps the
scratch models most. 0130 gains 1.55 dB and beats the short version on
all 1,000 images. Its PSNR is 0.198 ± 0.026 dB below 0128 with wins
on 480 images. It beats FLUX.2 on 947 images by PSNR. Both local
FLUX.2 models beat FLUX.2 on all 1,000. Against 0130 the KVAE target
in 0131 costs 1.284 ± 0.012 dB, with losses on every photo. It also
reduces the number of training crops from 1,235,456 to 905,344.
These are fixed-time comparisons with one training seed. The ± values
are paired standard errors across images. The 0128 vs 0129 comparison
changes both the texture coefficient and supervision.

0128 has 34.43M encoder and 49.62M decoder parameters. At 1024² the
[operation counts](../../scripts/analysis/ar09_vae/capacity.py) are
2,170 and 4,964 GMAC. The 0130 WiT uses 8.30M and 10.14M parameters
with 232 and 280 GMAC. Measured batch-one encoding and decoding on an
RTX 5090 take 32.64 and 72.90 ms on 0128, and 5.33 and 6.49 ms on
0130. The throughput advantage matters both for scratch training and
for later encoding large datasets.

The short DiT gives a different ordering. The strongest scratch
reconstructor still struggles to generate class-conditioned images.
Using the KVAE target gains 35.28 generation FID and 17.68 ± 0.84
percentage points in generated class accuracy at 120 minutes. For
the local FLUX.2 models the generation gap grows from 13.75 to
24.99 FID in favor of the aligned variant. See [round 33](../../research/ar09_vae/log.md#round-33--axis-v1-1k-120-minutes)
for paired KID, the noise screen and additional metrics.

### Changes during the two-hour runs

Save the intermediate raw weights while the timer runs. Replay them
on a fixed subset of 128 evenly spaced Axis images at full resolution,
with the same benchmark settings. These patch_fid estimates use 2,048
patches and have a different finite-sample bias from the leaderboard.
The 30-minute points still use the peak learning rate. Each entry
lists the 30, 60, 90 and 120 minute measurements. The final replay
reproduces individual PSNR, MSE and ΔE00 exactly for all 512 pairs.

| Run | Subset patch_fid ↓ | Subset PSNR dB | Crops/s |
|---|---|---|---:|
| 0128 | 1.790 / 1.737 / 1.671 / 1.650 | 38.34 / 38.44 / 38.59 / 38.69 | 37.8 |
| 0129 | 1.949 / 1.906 / 1.810 / 1.789 | 38.33 / 38.42 / 38.52 / 38.62 | 31.4 |
| 0130 | 4.723 / 3.669 / 2.727 / 2.245 | 34.92 / 37.20 / 37.98 / 38.50 | 171.6 |
| 0131 | 7.321 / 5.488 / 4.604 / 3.290 | 33.69 / 35.26 / 36.27 / 37.20 | 125.7 |

The scratch models continue to improve substantially during the final
decay. A warm checkpoint can severely understate their quality after
decay. This motivates a longer scratch pretrain with separate checks
of the latent representation. Extrapolation beyond two hours remains
untested.

The charts are under `dev/ar09_vae/images/curves/` as
`duration-round33.png` and `training-0128-0129-0130-0131.png`, with
a separate plot against the number of crops. To reproduce them after
the full benchmarks and short DiT runs, run the following from the root.

```bash
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/duration.py"
models=(0128 0129 0130 0131)
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$i" OMP_NUM_THREADS=3 .venv/bin/python -I "$folder/training_curve.py" measure "${models[i]}" &
done
wait
.venv/bin/python -I "$folder/training_curve.py" plot "${models[@]}"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/capacity.py" "${models[@]}" --minutes 120 \
    --labels 'Local FLUX.2' 'Local + FLUX.2' 'Wide WiT' 'Wide + KVAE'
```

For a 256² core aligned to 64 pixels, the CPU float32
[tiling check](../../scripts/analysis/ar09_vae/local_support.py) gives
a 192 px context margin per side for the separate encoders and decoders
of 0128 and 0130. The decoder takes 24 latent cells of context. For a
combined tile, the bounds round to 320 and 384 px respectively. On the
test image the largest absolute differences for encoding, decoding and
both together were 5.01e−6 in raw means, 9.54e−7 and 1.19e−6 in
unit-scale RGB on 0128. All three are zero for 0130. The combined
0130 check used a 1152² reference to fit the core and its context.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 .venv/bin/python -I \
  scripts/analysis/ar09_vae/local_support.py --verify 0128 0130
```

## 2026-12-13 — reducing teacher supervision late in training

Start from the 120-minute 0131 WiT with raw KVAE mean matching.
Continue training all weights for 1,024 CPU steps of batch four at
128². Keep one supervised example per batch, KL at 0.0001, L1 and
0.25 × (VGG + 0.6 × Gram). Warm up over 80 updates to 3e−5.
Decay in the second half to a 1% floor. Both seeds use the same
4,096 images in different orders with new posterior noise. Keep a
fixed 192-crop evaluation set from other screened 4KLSDB rows.
These rows may have occurred during pretraining. Score posterior means
in float32 after clipping, no sampler, HFF or byte rounding.
Use the [balanced 960-image validation probe](ar09_generation.md#update-2026-12-13--latent-changes-during-two-hour-vae-training)
on Imagenette 128². The released FLUX.2 and KVAE-2D-3.0 references
score 77.40% and 82.92% on this probe.

| Final teacher weight | Clean dB, seeds 0 / 1 | VGG ↓ | Gram ↓ | Probe %, seeds 0 / 1 |
|---|---|---|---|---|
| 0131 before pilot | 37.229 | 0.04497 | 0.05954 | 70.73 |
| Keep 0.10 | 37.309 / 37.307 | 0.04527 / 0.04532 | 0.05613 / 0.05609 | 70.21 / 70.52 |
| Lower to 0.02 | 37.461 / 37.460 | 0.04438 / 0.04434 | 0.05502 / 0.05494 | 70.00 / 69.90 |
| Remove | 37.540 / 37.540 | 0.04388 / 0.04378 | 0.05430 / 0.05444 | 67.81 / 68.02 |

Relative to keeping 0.10, lowering to 0.02 gains 0.153 dB on each
shuffle with paired standard errors of 0.004 and 0.003 dB. Class
accuracy changes by −0.21 ± 0.53 and −0.63 ± 0.53 percentage
points. Removing supervision gains another 0.079 and 0.080 dB,
while losing 2.40 ± 0.87 and 2.50 ± 0.82 points versus 0.10.
The two tests start from the same pretrained network and share the
evaluation set. The late reduction is a candidate for a longer
run. The test does not establish a gain on Axis patch_fid or a
stable downstream generation score. See [round 33](../../research/ar09_vae/log.md#round-33--axis-v1-1k-120-minutes)
for controls, projections and reproduction commands.

## 2026-12-13 — two-hour texture, teacher and decoder comparisons

Use the [round 34](../../research/ar09_vae/log.md#round-34--axis-v1-1k-120-minutes)
protocol. All AR09 weights below are the final raw VAE weights from
independent 120-minute training jobs on screened 256² 4KLSDB crops,
seed zero. The first two rows use released weights with global paths.
Axis v1 1k at 1024², posterior means, bf16, rounded RGB, no HFF.
The primary score uses all 16,000 native patches. Latency adds the two
batch-one means on one RTX 5090. The independent generation test uses
Imagenette 128², 15,136 updates of a class-conditional DiT, EMA 0.999
and 3,925 samples with 24 uniform Euler steps, no guidance or HFF.

| VAE | patch_fid ↓ | FID ↓ | PSNR dB | ΔE00 ↓ | Roundtrip ms | Generation FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 0.7152 | 36.566 | 1.577 | 189.88 | 116.52 |
| KVAE-2D-3.0 | 1.7010 | 0.9308 | 37.328 | 1.407 | 279.02 | 108.88 |
| 0128 local FLUX.2, Gram 4.8 | 0.2548 | 0.2212 | 38.372 | 1.332 | 105.54 | 149.31 |
| 0132 local FLUX.2, Gram 9.6 | 0.2487 | 0.2347 | 38.113 | 1.351 | 105.50 | 146.33 |
| 0129 local FLUX.2, aligned | 0.2928 | 0.2576 | 38.311 | 1.353 | 113.80 | 124.32 |
| 0133 local KVAE, aligned | 0.3076 | 0.2311 | 38.268 | 1.345 | 119.61 | 122.35 |
| 0134 local FLUX.2 encoder + WiT | 0.6663 | 0.4613 | 36.932 | 1.589 | 38.71 | 143.82 |
| 0130 scratch WiT | 0.4206 | 0.1539 | 38.174 | 1.387 | 11.82 | 189.28 |
| 0131 scratch WiT + KVAE | 0.6316 | 0.3326 | 36.889 | 1.565 | 11.99 | 154.00 |
| 0135 scratch WiT + 16 KVAE targets | 0.6057 | 0.2203 | 36.758 | 1.575 | 12.04 | 158.25 |

### What changes with stronger texture training

Between 0128 and 0132 the only training change is the Gram coefficient
inside the quarter-weight perceptual loss. They complete 68,072 and
68,096 updates of batch four. At 9.6, patch_fid falls by 0.0061 and
whole-image FID rises by 0.0135. PSNR falls on 998 photos and ΔE00
worsens on 970. On the first 32 saved images, [fine luma power](../../scripts/analysis/ar09_vae/texture.py)
at 0.375–0.5 cycles per pixel rises from 104.87 to 106.37% of the
source power. The part projected onto the true image falls from
46.41 to 44.85%. Power orthogonal to the source rises from 58.46 to
61.52%. More power at high frequencies can include extra texture with
the wrong phase. 0132 sets the minimum patch_fid in this test, while
0128 gives better fidelity to the specific photo. Both comparisons
use a single pair of training runs.

### What changes with initialization

0129, 0133 and 0134 each start with a localized pretrained encoder
and add a 0.02 penalty for raw posterior mean errors against their
respective unmodified teachers. The first two use their matching
localized decoders and Gram 2.4. The local KVAE pair completes 46,960
updates vs 56,592 with FLUX.2. The generation KID difference ×1,000
for KVAE versus FLUX.2 initialization is −0.56 ± 1.46, with class
accuracy higher by 2.32 ± 0.97 percentage points. These paired sample
errors leave training variation unmeasured.

0134 uses the 34.43M localized FLUX.2 encoder and a fresh 10.14M WiT
decoder, trained at 5e−6 and 3e−4 respectively, with Gram 0.6. Decoding
takes 6.51 ms compared with 80.76 in 0129. The encoder now takes 83%
of the roundtrip time. The 116,008 updates use 464,032 crops compared
with 1,235,456 in 0130. The hybrid loses 0.2457 patch_fid to 0130
while gaining 45.46 in generation FID. It loses both metrics to
0129 and 0133. The 0135 partial supervision experiment gains 0.0260
patch_fid over 0131 on a nearly identical count of training images.
Its five-minute KID ×1,000 rises by 4.25 ± 1.49 and class accuracy
falls by 3.03 ± 0.93 points.

### Local support

The [locality test](../../scripts/analysis/ar09_vae/local_support.py)
uses the same 256² core and 64-pixel alignment as in round 33. At a
192-pixel halo for each separate operation, the largest CPU float32
difference on the test tile was 6.08e−6 for raw means and 8.95e−7
for decoded RGB on [0,1] across 0133–0135. The combined encoder
and decoder need 320 pixels for 0133 and 384 for 0134 and 0135.
The combined maximum error was 9.54e−7. 0132 shares its inference
graph with 0128. All four passed the independent opposite-edge check.

The [Steppe comparison](ar09_steppe.md) takes forward 0132, 0133
and 0130. The 120-minute charts and comparisons live under
`dev/ar09_vae/images/` in `dit-tradeoff-120min.png`,
`capacity-0132-0133-0134-0135.png` and
`texture/crops-flux2-0128-0132-0133-0134-0135.png`.
`texture/errors-flux2-0132-0133-0130.png` shows the four Steppe
candidates using the same fixed crop positions as the downstream test.

## 2026-12-13 — transferring late changes to 1024² photos

Take the [six 0131 continuations](ar09_noise.md#update-2026-12-13--a-drop-in-color-steps-can-come-from-blur)
and run a native-resolution diagnostic before the full benchmark.
The starting point is 0131 at 120 minutes. Each continuation trains
for an additional 1,024 CPU steps of four 128² crops. All six use
the same images, posterior draws, extra noise draws and optimizer
schedule. The teacher column gives the raw KVAE mean loss coefficient
on a quarter of the batch. Peaks means an additional decoder gradient
penalty with weight 17.562206. All records are seed 0.

Use 128 evenly spaced Axis v1 photos, posterior means, no HFF,
CPU float32 and rounded RGB, with all sixteen 256² patches per image.
Use the same Inception network on inputs and outputs. FID here is a
**subset** score on 2,048 patches. Sample bias is large even for
the starting VAE. Keep these numbers separate from Axis 1k patch_fid.
KID is the degree-three polynomial kernel on independent photo pairs,
averaged over all 16 × 16 patch pairs, excluding the entire diagonal
block for each photo. Power is the ratio of total luma energy in
3/8–1/2 cycle per pixel to the input. Correlation is between output
and input in the same band. A strong response can include unfaithful
detail.

| Weights | Teacher | Gram | Peaks | dB | Subset FID | KID ×1M | Power | Correlation |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0130 reference | 0 | 0.6 | No | 38.397 | 2.197 | 32.61 | 0.811 | 0.678 |
| 0131 reference | 0.10 | 0.6 | No | 37.180 | 3.254 | 79.27 | 0.824 | 0.627 |
| Continued | 0.10 | 0.6 | No | 37.161 | 3.253 | 72.71 | 0.828 | 0.623 |
| Continued | 0.02 | 0.6 | No | 37.331 | 3.122 | 68.35 | 0.834 | 0.634 |
| Continued | 0.10 | 0.6 | Yes | 37.185 | 3.355 | 75.26 | 0.708 | 0.617 |
| Continued | 0.02 | 0.6 | Yes | 37.349 | 3.241 | 72.28 | 0.717 | 0.628 |
| Continued | 0.02 | 2.4 | No | 37.154 | 3.083 | 53.03 | 0.917 | 0.625 |
| Continued | 0.02 | 2.4 | Yes | 37.201 | 3.117 | 53.16 | 0.856 | 0.625 |

Reducing the teacher weight from 0.10 to 0.02 gains
0.170 ± 0.004 dB without peaks and 0.163 ± 0.005 with it.
Without peaks, increasing Gram to 2.4 at teacher 0.02 improves
KID ×1M by 15.32 ± 2.73 and costs 0.177 ± 0.004 dB. Adding the
penalty at Gram 2.4 gives +0.047 ± 0.006 dB and a KID change
of +0.13 ± 1.58. These paired errors are one SE over photos, with
a delete-one-photo jackknife for KID. Training variability is unknown.
The best subset reconstruction still trails 0130. The regularizer
also [softens generated images](ar09_noise.md#update-2026-12-13--a-drop-in-color-steps-can-come-from-blur).
Check both effects with the full benchmark and a new DiT.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=7 MKL_NUM_THREADS=7 TORCH_HOME="$PWD/models/torch"
folder=scripts/analysis/ar09_vae
tags=(raw_0_0 weak_0_0 raw_10_0 weak_10_0 weak_0_0_texture weak_10_0_texture)
.venv/bin/python -I "$folder/late_evaluation.py" original 0130 0131 "${tags[@]}"
.venv/bin/python -I "$folder/late_evaluation.py" --report-only 0131 0130
.venv/bin/python -I "$folder/late_evaluation.py" --report-only 0131 "${tags[@]}"
.venv/bin/python -I "$folder/late_contrast.py"
```

See `dev/ar09_vae/images/late-phase-0131.png` and the per-photo data
under `outputs/analysis/ar09_vae/late_phase/axis128/`.

## 2026-12-13 — late changes on the full Axis 1k benchmark

Re-evaluate the [short extra training experiments](ar09_noise.md#update-2026-12-13--relative-normalization-and-a-matched-frozen-encoder)
at the benchmark precision. The timed 0131 model is the parent.
All diagnostic models had a further 1,024 CPU steps of four crops
at 128². **Keep the extra-step results out of the 30-minute and
120-minute rankings.** Use Axis v1 1k, native 1024², bfloat16
posterior means, no HFF, the standard evaluator and the same
PNG rounding as in the timed benchmark. The independent replays
of both 0130 and 0131 gave exactly the original five metrics
and all 1,000 per-image PSNRs. Power and correlation use the
3/8–1/2 cycle per pixel band.

| Weights | Teacher | Gram | Penalty | patch_fid | FID | PSNR | ΔE00 | Power | Corr. |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0130 | 0 | 0.6 | — | 0.42065 | 0.15387 | 38.174 | 1.387 | 0.825 | 0.682 |
| 0131 | 0.10 | 0.6 | — | 0.63163 | 0.33264 | 36.889 | 1.565 | 0.828 | 0.632 |
| lateRaw | 0.10 | 0.6 | — | 0.64253 | 0.36094 | 36.738 | 1.576 | 0.830 | 0.628 |
| lateWeak | 0.02 | 0.6 | — | 0.61275 | 0.33550 | 36.924 | 1.556 | 0.839 | 0.640 |
| lateRawP | 0.10 | 0.6 | Peaks | 0.67361 | 0.40936 | 36.817 | 1.595 | 0.707 | 0.623 |
| lateWeakP | 0.02 | 0.6 | Peaks | 0.65261 | 0.39005 | 36.987 | 1.577 | 0.715 | 0.634 |
| lateGram | 0.02 | 2.4 | — | 0.58125 | 0.35055 | 36.764 | 1.588 | 0.919 | 0.631 |
| lateGramP | 0.02 | 2.4 | Peaks | 0.58982 | 0.37525 | 36.816 | 1.607 | 0.853 | 0.630 |
| lateRatio | 0.02 | 0.6 | Relative | 0.61627 | 0.33484 | 36.929 | 1.559 | 0.839 | 0.640 |
| lateFixed | Frozen | 0.6 | — | 0.64061 | 0.35441 | 36.812 | 1.570 | 0.832 | 0.630 |
| lateFixedP | Frozen | 0.6 | Peaks | 0.67351 | 0.41191 | 36.735 | 1.594 | 0.704 | 0.620 |
| lateFixedRatio | Frozen | 0.6 | Relative | 0.64333 | 0.35242 | 36.789 | 1.572 | 0.825 | 0.629 |

The matched change from lateRaw to lateWeak lowers patch_fid
by 0.02979 ± 0.00189 and improves PSNR by 0.18585 ± 0.00276 dB,
winning on 998 photos. With teacher 0.02, increasing Gram lowers
patch_fid by a further 0.03150 ± 0.00403 at the cost of 0.16048
± 0.00223 dB. The ordinary 0131 parent still has a better FID
than the highest-texture variant. The final patch_fid improvement
vs 0131 is 0.05038 ± 0.00472. The unaligned 0130 retains a large
reconstruction advantage over every continuation.

Adding the original peaks term to lateWeak worsens patch_fid by
0.03986 ± 0.00546, while adding the relative version costs
0.00352 ± 0.00141. The corresponding highest-frequency power
ratios are 0.715 and 0.839 vs 0.839 for the control. With the
encoder frozen, the original and revised penalties respectively
cost 0.03291 ± 0.00351 and 0.00272 ± 0.00111. The revised version
retains 99.2% of the control's highest-band power. These are
paired sample SEs for one training run each, using 20 groups of
50 photos for the FID jackknife. Both penalties are at 17.562206.
The original has a larger decoder gradient. See the [calibration
measurements](ar09_noise.md#update-2026-12-13--calibrating-the-relative-penalty).

[late_axis.py](../../scripts/analysis/ar09_vae/late_axis.py)
uses the standard evaluator with a hook on the same features.
It saves records in `outputs/analysis/ar09_vae/late_phase/axis1000/`.
Reproduce after the CPU continuations. Run each name once on GPU
and calculate the combined report with the following commands.

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TORCH_HOME="$PWD/models/torch"
folder=scripts/analysis/ar09_vae
models=(0131 lateRaw lateWeak lateRawP lateWeakP lateGram lateGramP 0130 lateRatio lateFixed lateFixedP lateFixedRatio)
.venv/bin/python -I "$folder/late_axis.py" --smoke 0131 lateWeak
.venv/bin/python -I "$folder/late_axis.py" "${models[@]}"
export CUDA_VISIBLE_DEVICES=""
.venv/bin/python -I "$folder/late_axis.py" --report-only "${models[@]}"
.venv/bin/python -I "$folder/patch_effect.py" --minute 0 "${models[@]}"
.venv/bin/python -I "$folder/frequency.py" --verify "${models[@]}"
```

## 2026-12-13 — choosing a reference for a larger pretrain

Use [0133](../../research/ar09_vae/runs/run_0133.py) as the current
reference when generation, reconstruction and 2× upscaling all
matter. The [Steppe comparison](ar09_steppe.md#2026-12-13--steppe-2-on-axis-v1-1k)
and [generation results](ar09_generation.md) show why. 0132 has
the best VAE patch_fid. 0133 gives up 0.0589 on that metric but
gains 24.0 on five-minute generation FID and is competitive on
Steppe. Released FLUX.2 still leads those students in the
generation screen.

- Start both halves from KVAE-2D-3.0. Use the 85.57M local student
  with 8×8 bottleneck attention, zero convolution padding and 52
  trainable pointwise affine layers calibrated on 16 training crops.
  Keep decoder modulation from raw latents. RGB only, stride eight,
  32 channels. The original KVAE encoder is a training-only teacher.
- Use screened 4KLSDB, random 256² crops of 1024² images, batch four
  on a single 5090. In 120 minutes 0133 completed 46,960 updates.
  Use AdamW with β = (0.9, 0.99), weight decay 0.01, gradient clipping
  at 1, LR 5e−6, a 160-update warmup, a plateau through half the
  time budget and linear decay to a 1% floor.
- Use sampled latents for training. On RGB in [−1,1], combine L1,
  0.25 × (VGG LPIPS + 2.4 × normalized Gram discrepancy), mean KL
  weight 1e−4, and 0.02 × MSE to the pretrained encoder's raw means
  on every crop. Use the first three of five VGG levels for Gram.
  The decoder only sees student latents. No GAN, DCT or added
  decoder noise loss in this measured recipe.
- Evaluate posterior means with fixed tiling alignment. Use the
  [measured margins](#local-support) for this inference graph.
  Calibrate per-channel scaling for downstream training on training
  images only. Keep the three tests independent. A low loss in the
  representation itself has repeatedly failed to predict the
  resulting patch_fid.

The evidence supports this two-hour fine-tune. Longer schedules,
larger batches and a production dataset require validation. A
scratch 18.44M WiT remains about ten times faster per roundtrip.
Its training LR and texture schedule need their own controls.
Directly applying the low fine-tuning LR to a randomly initialized
convolutional VAE performed poorly. Fully local fine-tuning and
scratch experiments belong in separate comparisons.

### 2026-12-13 — how close are the two-hour results?

All rows use the final two-hour weights on Axis v1 1k at 1024²,
posterior means, RGB, no HFF. The middle columns repeat patch_fid on
128 fixed photographs at four times inside each two-hour schedule.
These columns are comparable to one another only. The 30-minute point
uses a different LR schedule from the independent 30-minute runs.
The last two columns measure the highest radial band (3/8 to 1/2
cycles per pixel) on all 1,000 photographs. Power is relative to the
source. Correlation measures how well that structure matches the source.

| VAE | 1k patch_fid | 30 min subset | 60 | 90 | 120 | Power | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0128 local FLUX.2 | 0.25478 | 1.790 | 1.737 | 1.671 | 1.650 | 1.027 | 0.743 |
| 0129 + FLUX.2 teacher | 0.29285 | 1.949 | 1.906 | 1.810 | 1.789 | 1.001 | 0.744 |
| 0130 scratch WiT | 0.42065 | 4.723 | 3.669 | 2.727 | 2.245 | 0.825 | 0.682 |
| 0131 + KVAE teacher | 0.63163 | 7.321 | 5.488 | 4.604 | 3.290 | 0.828 | 0.632 |
| 0132 local FLUX.2, Gram 9.6 | 0.24870 | 1.843 | 1.805 | 1.683 | 1.660 | 1.043 | 0.730 |
| 0133 local KVAE | 0.30757 | 2.043 | 1.965 | 1.859 | 1.853 | 0.986 | 0.729 |
| 0134 local FLUX.2 encoder, fresh WiT decoder | 0.66635 | 8.627 | 5.953 | 4.084 | 3.249 | 0.842 | 0.633 |
| 0135 scratch WiT, selected KVAE directions | 0.60569 | 7.287 | 5.843 | 3.928 | 3.167 | 0.852 | 0.607 |

For each comparison, omit the same group of 50 whole photos from
both reconstructions and the reference, with 20 disjoint groups
formed by seed 12345. Values below give full patch_fid differences
± one paired jackknife standard error. They describe image sampling
only. Training seeds and training time variation are separate.

- 0132 vs 0128 gives −0.00608 ± 0.00115. All 20 omissions favor
  stronger Gram, though the fixed 128-photo subset slightly favors
  0128. The gain costs 0.259 dB and lowers the finest-band correlation.
  Of these two FLUX.2 variants, prefer the lower weight of 4.8 when
  texture needs to follow the source closely.
- 0133 vs 0129 gives +0.01472 ± 0.00278. Against 0132 it gives
  +0.05888 ± 0.00406. The advantage of 0133 is its performance
  across downstream tasks. Its reconstruction patch_fid changed
  little over the final half-hour despite a 0.105 dB PSNR gain.
- 0135 vs 0131 gives −0.02595 ± 0.00416. All omissions agree.
  The selected directions increase finest-band power but lose
  correlation. The reduction in patch_fid does not imply a more
  learnable representation. 0134 vs 0130 gives +0.24570 ± 0.00821.
  Both fresh decoders were still improving rapidly in the final
  half-hour. Extrapolation beyond this budget needs a separate run.

The [curve code](../../scripts/analysis/ar09_vae/training_curve.py)
writes `dev/ar09_vae/images/curves/training-0132-0133-0134-0135.png`.
The patch replay reproduced per-photo PSNR and the spectral calculation
was checked against the first 32 saved PNGs per model. Keep the primary
latencies from the timed benchmark, since repeated timings on the same
weights varied substantially during sustained use.

```bash
folder=scripts/analysis/ar09_vae
models=(0128 0129 0130 0131 0132 0133 0134 0135)
.venv/bin/python -I "$folder/patch_effect.py" --extract "${models[@]}"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/patch_effect.py" --minute 0 "${models[@]}"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/frequency.py" --verify "${models[@]}"
```

## 2026-12-13 — transferring late schedules to scratch training

All 18.44M WiTs below start from scratch with the same seed. Each
uses 30 minutes on one 5090, screened 4KLSDB 256² crops, batch 16,
AdamW at 3e−4, L1 + 0.25 × (VGG LPIPS + Gram terms) and KL 1e−4.
Each score uses the final raw weights on Axis v1 1k 1024², posterior
means, no sampling or HFF. Different throughput changes the number
of updates. This is a fixed-time comparison.

| Run | KVAE target | Gram | Updates | patch_fid ↓ | fid ↓ | PSNR dB ↑ | ΔE00 ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| FLUX.2 full | — | — | — | 0.7150 | 0.7152 | 36.566 | 1.577 |
| 0123 | none | 0.6 | 17,424 | 0.6821 | 0.1497 | 36.623 | 1.548 |
| 0136 | none | 0.6 → 2.4 | 18,120 | 0.6762 | 0.1996 | 35.991 | 1.657 |
| 0127 | 0.10 | 0.6 | 14,168 | 1.0313 | 0.3701 | 36.059 | 1.659 |
| 0137 | 0.10 → 0.02 | 0.6 | 14,432 | 0.8453 | 0.2439 | 36.454 | 1.595 |
| 0138 | 0.10 → 0.02 | 0.6 → 2.4 | 15,976 | 0.7688 | 0.3178 | 35.949 | 1.691 |
| 0139 + relative penalty | 0.10 → 0.02 | 0.6 | 13,392 | 0.8635 | 0.2462 | 36.392 | 1.603 |

Match the raw KVAE-2D-3.0 posterior means on the first four
examples per batch. For 0137–0139, reduce the weight linearly
between minutes 12 and 24. In 0136 and 0138 increase the Gram
weight between minutes 18 and 24. In 0139 ramp up the
[relative penalty](../../research/ar09_vae/runs/run_0139.py) from
zero to 18 over the same six minutes. Apply it only to decoder
parameters, using a second decode of four sampled codes perturbed
by 15% of each channel's batch standard deviation.

- Weakening the teacher alone after minute 12 helps reconstruction
  on every photo. The paired PSNR change of 0137 over 0127 is
  +0.396 ± 0.005 dB. 978 of 1,000 photos improve on ΔE00 as well.
- Stronger late texture matching costs PSNR on all 1,000 photos
  both with and without the teacher. The differences are
  −0.632 ± 0.007 dB for 0136 vs 0123 and −0.506 ± 0.004 dB for
  0138 vs 0137. Whole-image FID worsens in both comparisons.
  The 0.0059 patch_fid gain on 0136 is small enough to require
  replication, especially given a 4% change in updates.
- The penalty costs 0.0182 patch_fid and 0.062 ± 0.001 dB
  against 0137. The extra decoder work reduces throughput by 7%.
  Check the generated images for its intended effect.

Errors here are paired SEs over photographs and exclude training
variation. Recompute from the saved `per_image.json` files.

```bash
script=scripts/analysis/ar09_vae/paired_axis.py
.venv/bin/python -I "$script" --reference 0123 0136
.venv/bin/python -I "$script" --reference 0127 0137 0138
.venv/bin/python -I "$script" --reference 0137 0138 0139
```

The [generation results](../../research/ar09_vae/log.md#round-35--axis-v1-1k-30-minutes)
change the decision. On the matched five-minute Imagenette 128²
DiT, FID is 170.35 for 0127, 176.00 for 0137 and 178.65 for
0138, versus 116.52 on FLUX.2. The [relative penalty](ar09_noise.md#2026-12-13--relative-penalty-during-30-minute-scratch-training)
in 0139 lowers the excess of generated eight-pixel jumps by 53%
at FID 176.45. No late change has closed the generation gap.
