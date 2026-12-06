# FLUX.2 small decoder: tiled-decode color shift, VRAM, and a tile-exact weight file

Date: 2026-12-06. Status: reference (analysis + feasibility probes; no production fine-tune yet).

Task: the ComfyUI FLUX.2 small decoder (`black-forest-labs/FLUX.2-small-decoder`, ComfyUI file
`flux2-vae_small.safetensors`, decoder 62.4M parameters, widths 96/192/384/384, mid attention) is VRAM heavy at 4096²+
and its tiled decode shifts colors. The new decoder must load in the native ComfyUI nodes (`VAELoader`, `VAEDecode`,
`VAEDecodeTiled`): only the weight file may change.

Scripts: `scripts/analysis/flux2_small_decoder/` (research code, ComfyUI expected at `~/comfyui`; paths in `locations.py`;
intermediate files such as `latent_4096.pt`, `average_stats.pt` and init states in `outputs/analysis/flux2_small_decoder/`).
Hardware: RTX 5090, ComfyUI 720e92363 with comfy-kitchen 0.2.42 (fused strip GroupNorm path).

## 1. What ComfyUI allows

- The architecture is fixed by `comfy/sd.py`: `ch_mult` [1, 2, 4, 4], 3 resnets per level, mid block with attention,
  GroupNorm(32) everywhere, `fused_norm` when `bn.running_mean` exists. Only `ch` is free (inferred from `conv_in`):
  widths (ch, 2ch, 4ch, 4ch), `ch` a multiple of 32. Layers cannot be removed, only neutralized by weights.
- Default VAE dtype on NVIDIA is **fp16** (`working_dtypes` = fp16, bf16, fp32). GroupNorm affine parameters are cast
  to the activation dtype (bf16 / fp16), statistics and the affine are computed in fp32.

## 2. Baseline in ComfyUI (4096², latent 128x256x256)

| Path | Time | Peak alloc | Tiled vs full |
|---|---|---|---|
| `VAEDecode` (fused strips, fp16 / bf16) | 2.0-2.1 s | 6.46 GiB | |
| `VAEDecodeTiled` 512 / 64 (3 passes) | 3.7 s | 0.35 GiB | PSNR 25.6 dB, mean shift R -0.026, G -0.011, B -0.007 ([0, 1]) |

The fused path is already memory-lean: its peak is the 192-channel full-resolution output of the last upsample
(192 x 4096² x 2 B = 6.4 GB), so it scales with pixels (8192² needs ~26 GB) and the shapes cannot change by weights
alone (except a smaller `ch`). Without fitting memory, ComfyUI falls back to tiled decode, so for low VRAM users
**the tiled path is the real decode path**, and it is where the color shift appears.

## 3. Cause of the color shift (attribution)

Standalone decoder with controllable GroupNorm statistics (`decoder.py`, `attribution.py`): 6 4KLSDB images at 2048²,
non-overlapping 512 px tiles, metrics on tile interiors (64 px margin) vs the full decode, [-1, 1] scale.

| Tiles with local statistics in | interior mean abs | mean tile color shift |
|---|---|---|
| nothing (all statistics + attention from the full image) | 0.0006 | 0.0002 |
| everything (= tiled decode) | 0.0897 | 0.0800 |
| mid attention only | 0.0064 | 0.0034 |
| `conv_norm_out` only | 0.0356 | 0.0309 |
| full-resolution level (96 ch, `up_blocks.3`) | 0.0383 | 0.0355 |
| `up_blocks.3.resnets.1.norm2` only | 0.0232 | 0.0216 |
| mid block norms | 0.0146 | 0.0129 |
| lowest level (`up_blocks.0`) | 0.0178 | 0.0154 |
| `up_blocks.1`, `up_blocks.2` | 0.004 | 0.0014 |

- The decoder is otherwise local: with whole-image statistics a tile reproduces the full decode.
- The shift comes from the GroupNorm statistics (whole image vs tile), mostly `norm_out` and the 96-channel full-res
  level (groups of only 3 channels), then the low-resolution levels. Attention contributes little to the shift.
- Activations (`activations.py`): hidden (norm2) inputs at the low-resolution levels have outlier channels (absmax ~190
  vs rms ~10), their per-tile std differs from the image std by 30-60%. Residual stream rms grows to ~34 at full res
  (absmax 267).
- Quality dependence (`fixed_stats.py`, PSNR vs ground truth, 6 images 2048²): original 34.56; attention off 30.87;
  all norms frozen to dataset-average statistics 25.39 (no training). The decoder relies on per-image normalization:
  any exact fix needs a fine-tune.

## 4. Tile-exact decoder by weights only: anchored GroupNorm

In every GroupNorm group of k channels, two channels become anchors: a1 = B - S/2, a2 = -B - S/2, S = sum of the group's
k-2 content channels. Then the group mean is exactly 0 and the variance is (2B² + small content term) / k, so ComfyUI's
GroupNorm computes a fixed per-channel affine map and the network has no global dependency. Every conv that writes a
normalized tensor writes its anchor rows as -1/2 x (sum of the group's content rows) (+-B in the bias for convs that
create the tensor: `conv_in`, `conv1`, upsamplers, shortcuts), exact also at zero-padded borders. Anchor inputs are
never read (zero columns, zero gamma / beta). The mid attention is neutralized (zero `to_out`). B = 32 x the content rms
of each tensor (power of two) balances content dependence against fp16 / bf16 rounding of the anchors.

- Effective network: widths 32 / 128 / 320 / 320 (k = 3, 6, 12 per group), fixed affine norms, no attention; trained
  as such (`local_decoder.py`) and exported to the unchanged 96 / 192 / 384 / 384 file layout (`export_comfy`).
  Same speed and VRAM as the original in both ComfyUI paths (the shapes are the same).
- Exactness in native ComfyUI, 4096², `VAEDecodeTiled` 512 / 64 vs `VAEDecode` (training-free initialization):

| File | fp16 | bf16 |
|---|---|---|
| original small decoder | 25.6 dB, shift -0.026 | 25.6 dB |
| anchored, B = 8 x rms | 53.3 dB | 53.1 dB |
| anchored, B = 32 x rms | **55.5 dB**, shift < 0.001 | **54.4 dB** |
| anchored, B = 128 x rms | 55.6 dB | 44.4 dB (anchor rounding) |

## 5. Fine-tune feasibility probes (20 min each, RTX 5090)

Distillation from the original small decoder (`train_local.py`): ReLAION + 4KLSDB random crops 384², batch 8, encoder
of the same file (posterior mean), loss L1 + MSE to the teacher decode + 0.25 L1 to the ground truth, AdamW 2e-4, decay
over the last 40%. Evaluation: 6 4KLSDB images at 1024², PSNR vs ground truth (original small decoder 34.28).

| Student | init | 2k steps | 4k steps | final (5.3k) |
|---|---|---|---|---|
| anchored effective 32/128/320/320 (exportable) | 17.86 | 28.89 | 28.97 | **29.86** |
| full width 96/192/384/384, fixed norms, no attention (diagnostic, not exportable) | 23.83 | 27.57 | | **29.89** (3.8k) |

- The trained anchored file stays exact to its effective network (export vs effective 57-71 dB, fp32), but ComfyUI tiled
  vs full drops to 42.6 dB (fp16 and bf16; uniform +0.005 brightness): a **tile-border effect** of the norm-free
  network, not the anchors. Effective network, 1024 px tile vs full decode: mean abs 0.0063 at the tile edge, 0.0016 at
  64 px, 0.00004 from 128 px inward (original decoder with global statistics: 0.0006 at 64 px). Fix: train on latent
  crops with targets from a decode of a larger context (crop edges trained as interior), and / or use a 128 px overlap.

- Width is not the bottleneck at this budget: the anchored (narrow) and full-width norm-free students end equal
  (29.86 vs 29.89). The 4.4 dB gap to the original comes from removing per-image normalization + attention and from the
  20 min budget (both still improving at the LR decay). Whether a long run closes it is the open question.

### Option B probe (robust fine-tune, no structure change), 20 min

`train_robust.py`: student = the unchanged decoder (96 widths, attention, GroupNorm), initialized from the original.
Per step: 768² crops (batch 2), teacher decodes the whole crop; student decodes a random 256-512 px latent tile with its
own statistics (target = teacher crop) and the whole crop (target = teacher, keeps untiled quality). L1 + MSE, AdamW
1e-4, decay over the last 40%, 2.4k steps. Evaluation: 6 4KLSDB images at 1536², 512 px non-overlapping tiles (64 px
margin) vs the model's own full decode.

| Model | full PSNR vs GT | tiled PSNR vs GT | tile vs full mean abs | tile color shift |
|---|---|---|---|---|
| original small decoder | 34.38 | 25.29 | 0.0710 | 0.0594 |
| B after 1.5k steps | 31.98 | 28.79 | 0.0375 | 0.0283 |
| B final (2.4k) | 34.06 | 29.31 | 0.0395 | 0.0319 |

Native ComfyUI, 4096², `VAEDecodeTiled` 512 / 64 vs `VAEDecode` (same speed / VRAM as the original):

| File | fp16 | bf16 |
|---|---|---|
| original | 25.6 dB, shift R -0.026 G -0.011 B -0.007 | 25.6 dB |
| B 20 min | 29.1 dB, shift R -0.025 G -0.016 B -0.014 | 29.1 dB |
| A 20 min (anchored, border effect untreated) | 42.6 dB, shift ~ -0.005 all channels | 42.7 dB |

- B halves the tile error at the training scale and keeps untiled quality (-0.3 dB), but at 4096² the mean color shift
  is not reduced: the "whole image" statistics a tile should reproduce depend on the image size (training context
  768²), so a learned fix does not transfer to large images. B is approximate by nature; A is exact by construction.

## 6. Fine-tune options (proposed, not run)

All produce a file for the unchanged ComfyUI nodes. Evaluation for any of them: Axis 1k roundtrip
(`scripts/benchmarks/vae_roundtrip.py`: patch_fid, PSNR, dE00; original small decoder as reference row) + ComfyUI
tiled-vs-full PSNR at 4096² (fp16, bf16) + visual check of tile seams.

1. **A. Tile-exact small decoder (recommended, VRAM first).** Anchored effective 32/128/320/320 network. Recipe changes
   over the probe: context-crop targets (student decodes a latent crop, target = teacher decode of a 2x larger crop,
   cropped) to remove the border effect; perceptual loss (LPIPS / DISTS) and later a patch GAN to keep the teacher's
   texture; mixed crop sizes 256-768; 2-4 h. Exact tiling by construction, same speed, tiled VRAM ~0.35 GiB at any
   resolution. Risk: residual quality gap (probe: -4.4 dB PSNR after 20 min).
2. **A+. Same, initialized from the full FLUX.2 decoder at ch = 128** (anchored effective 64/192/448/448). More
   capacity at full resolution, ~1.8x the small decoder's compute. Only if A plateaus clearly below the original.
3. **B. Robust fine-tune without structure change** (96 widths, attention kept): train on tile-local statistics to match
   the teacher's whole-image decode. Approximate (no guarantee), keeps capacity; ~1 h test to measure the residual
   shift.
4. **C. Faster decoder (speed, not tiling): ch = 64** (64/128/256/256, ~2.25x fewer FLOPs, fused-path peak 4.3 instead
   of 6.4 GiB at 4096²), plain distillation. Cannot be anchored (2 channels per group at full res), so tiled decode
   keeps the shift unless combined with B.

## 7. Run `flux2_small_decoder_local_v1` (option A, 4 h, 2026-12-06)

Script `scripts/analysis/flux2_small_decoder/train_local_v1.py`; run `outputs/training/flux2_small_decoder_local_v1/`; export
`outputs/exports/flux2_small_decoder_local_v1_raw_step33316.safetensors` (anchor ratio 32). Init: the 20 min probe.
Batch 4 contexts of 768² (ReLAION + 4KLSDB), student decodes a random 384-640 px latent sub-crop (20%: the whole
context), target = the teacher decode of the whole context, cropped. Losses, all teacher <-> student: L1 + MSE,
Laplacian pyramid L1 (5 levels, weight 1), representation alignment of the two full-resolution normalized features
(teacher `conv_norm_out` output 96 ch and `up_blocks.3.resnets.0.norm1` output 192 ch, through 1x1 projectors, MSE on
a random 256 px window, weight 0.05), LPIPS-VGG weight 0.2 ramped in at 25-30%. AdamW 2e-4, constant to 60%, linear
decay. 33.3k steps.

Evaluation set (6 4KLSDB images 1024², original 34.28 dB; grid ratio = student / teacher spectral energy at the 8 px
lattice; border = 512 px tile vs full decode at the tile edge / 32 / 64 px inside):

| Step | PSNR vs GT | vs teacher | LPIPS vs teacher | grid ratio | border 0 / 32 / 64 px |
|---|---|---|---|---|---|
| 0 (probe) | 29.86 | 30.61 | 0.158 | 2.83 | 0.0164 / 0.0078 / 0.0045 |
| 8.9k (before LPIPS) | 27.69 | 28.19 | 0.140 | 2.53 | 0.0102 / 0.0044 / 0.0025 |
| 21.1k | 29.74 | 30.65 | 0.063 | 2.59 | 0.0105 / 0.0045 / 0.0027 |
| 33.3k (final) | 30.90 | 32.09 | 0.047 | 1.74 | 0.0106 / 0.0048 / 0.0030 |

Native ComfyUI, 4096², `VAEDecodeTiled` 512 / 64 vs `VAEDecode`: fp16 47.7 dB (shift -0.003 / -0.002 / -0.002),
bf16 47.1 dB; original 25.6 dB (-0.026 / -0.011 / -0.007). Seams are invisible at x1, faint lines at x8 difference
(`evaluations/comfy4096_seams_original_vs_local_v1.png`). Speed and VRAM equal to the original.

Axis 1k roundtrip (`scripts/benchmarks/vae_roundtrip.py --decoder-file`, 1024 px, bf16, batch 1 decode latency /
activation peak):

| Decoder | patch_fid | fid | PSNR | dE00 | decode ms / MiB |
|---|---|---|---|---|---|
| FLUX.2 (full) | 0.715 | 0.715 | 36.57 | 1.58 | 136 / 2438 |
| FLUX.2 small (original) | **0.681** | 0.781 | 36.53 | 1.63 | 86 / 1829 |
| small local v1 | 2.367 | 6.748 | 30.56 | 2.84 | 86 / 1829 |

- Tiling is fixed (exact by construction, border effect small), but quality is far below the original: the student has
  a per-image global tone error (32 Axis images: mean bias +0.011 / +0.011 / +0.006, contrast +5%, up to +0.05 on single
  images; original <= 0.002). A fixed per-channel affine correction (fit on 4KLSDB) only gives +0.3 dB: the error is
  content dependent. Texture is close to the teacher (LPIPS 0.047, visual crops in `evaluations/`).
- Not releasable. Likely cause: the targets were teacher decodes of 768 px crops, which carry the teacher's own
  crop-dependent tone (the very GroupNorm effect being removed; teacher 512 px tiles vs GT 25.3 dB), so the student saw
  inconsistent tone targets; evaluation swings (27.7-30.6 dB during the constant LR phase) agree.
- Feature alignment and the Laplacian loss reduced the probe's grid excess (2.83 -> 1.74); LPIPS at 0.2 did not raise it.

Proposed v2 (not run): targets from the teacher decode of the **whole image** (multi-resolution whole images up to
~2 MP, no-grad teacher), student on crops of it; low-pass (e.g. 1/16 average pooled) L1 to the ground truth for tone;
LR 1e-4; same alignment / Laplacian / LPIPS terms; init from v1.

### Brightness drift inside images (v1): information vs targets (`scripts/analysis/flux2_small_decoder/drift_check.py`)

6 4KLSDB images at 2048², low-pass = 32 px average pooling, mean abs difference on the [0, 1] scale.

| Quantity | value |
|---|---|
| encoder: latents of a 512 px crop encoded alone vs the same region of the whole-image latents (relative, 8 px latent margin) | 29% (low frequencies: 25% of latent std) |
| teacher decode of the crop-encoded latents vs the whole-image decode, low-pass | 0.0022 |
| teacher whole-image decode vs ground truth, low-pass | 0.0025 |
| v1 targets: teacher decode of a 768 px latent crop vs its whole-image decode, low-pass | **0.0502** |
| v1 student vs teacher whole-image decode, low-pass | 0.0128 |

- The FLUX.2 encoder is not local either (GroupNorm + mid attention): the same pixels get latents that differ by ~25%
  in low frequencies depending on the surrounding image; the original decoder undoes this with its own whole-image
  statistics. A local decoder has to infer the encoder's image statistics from its receptive field (~500 px), so some
  spatially varying tone error is inherent to a tile-exact decoder.
- The v1 drift (0.013) is 4x smaller than the noise of its own targets (0.050) and 5x larger than the teacher's error
  (0.0025): most of it is likely the inconsistent crop targets, which v2 (whole-image targets) removes. v2 measures the
  inherent remainder.

## 8. Run `flux2_small_decoder_local_v2` (whole-image targets, 4 h, 2026-12-06)

Script `scripts/analysis/flux2_small_decoder/train_local_v2.py`; run `outputs/training/flux2_small_decoder_local_v2/`; export
`outputs/exports/flux2_small_decoder_local_v2_raw_step27787.safetensors`. Init v1 final. Per step one whole image
(0.5-2 MP, any aspect ratio, sides multiple of 16) encoded whole and decoded whole by the teacher (whole-image
statistics); the student decodes 8 random 384-640 px latent crops; targets = teacher whole-image decode, cropped.
Losses as v1 plus low-pass L1 to the ground truth (16 px average pooling, weight 1); LPIPS weight 0.1 (script default,
not 0.2 as in v1) on a 384 px window; AdamW 1e-4, decay over the last 40%. 27.8k steps.

| Step | PSNR vs GT | vs teacher | LPIPS | grid ratio | low-pass drift vs teacher (32 px) | border 64 px |
|---|---|---|---|---|---|---|
| 0 (= v1) | 30.90 | 32.09 | 0.047 | 1.72 | 0.0142 | 0.0027 |
| 3.1k | 29.61 | 30.47 | 0.059 | 1.84 | 0.0195 | 0.0024 |
| 17.1k | 30.65 | 31.59 | 0.055 | 1.59 | 0.0147 | 0.0027 |
| 27.8k (final) | 30.95 | 32.16 | 0.049 | 1.59 | 0.0144 | 0.0023 |

Axis 1k roundtrip: patch_fid 2.485, fid 6.538, PSNR 30.38, dE00 2.89 (v1 2.367 / 6.748 / 30.56 / 2.84; original small
0.681 / 0.781 / 36.53 / 1.63). ComfyUI 4096² tiled vs full (fp16): 49.7 dB, shift -0.002 / -0.002 / -0.001.

- Consistent whole-image targets did not reduce the drift at all (0.0142 -> 0.0144) although the v1 targets were 4x
  noisier in tone: the in-image brightness drift is **not a target problem**. With the receptive field and widths fixed
  by the ComfyUI architecture, it is the inherent cost of a local decoder of FLUX.2 latents, whose low frequencies are
  coded relative to whole-image encoder statistics (section 7 drift check). The earlier expectation that v2 would
  remove most of it was wrong.
- Conclusion for the weights-only constraint: tiling can be made exact (47-50 dB tiled vs full), but at the cost of a
  content-dependent low-frequency tone error (~0.014 low-pass, 5x the original decoder's 0.0025) and patch_fid
  2.4 vs 0.68. A clean fix of the original decoder's tiled path needs code: tiled decode with whole-image GroupNorm
  statistics (statistics pass per norm, as the comfy-kitchen strip path already does untiled).
