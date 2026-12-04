# Experiment log (autoresearch 8: MiniMax-H3 video latent upscaler)

Setup and rules: `research/ar08_h3_video/instruction.md`.

## Status

- DONE (2026-12-04): 4 rounds / 32 runs; final sampler check on run_0016, recipe and open questions at the end.

## Key findings (keep updated)

- (round 0) H3 video latents are not smooth: the aligned source (linear time-center interpolation + bilinear 2x)
  explains R2 0.51 of the target variance (residual std 0.65, target std 1.0); spatial only 0.59. Wan 2.1 0.85,
  FLUX.2 0.41 (2x images). Chunk boundaries of the H3 encoder lower the temporal latent correlation (0.81 vs 0.88
  inside a chunk); the hardest target latents are the first of a chunk (frame 5) and the ones far from source times.
- (round 0) The difficulty is spatial, not temporal: at every scale the temporal-only residual (s_22 -> s_39) is
  R2 0.85-0.86, spatial-only (s -> 2s) 0.56-0.59, both 0.50-0.53. Residual std barely changes with resolution
  (128-1024).
- (round 0) The decoder is not robust to latent noise: relative noise 0.05 costs 3 dB PSNR vs ground truth, 0.1 costs
  7.6 dB (low-frequency noise slightly less). An error on one latent stays local in time (its 4 frames, a short tail
  forward). Latent precision matters more than for the image VAEs.
- (round 0) References: oracle patch_fid 1.40 / fvd 3.1; pixel bilinear on 39 frames 12.6 / 25.8; trilinear from 22
  frames 13.8 / 96.9; LBH (spatial only, 39 frames) 12.9 / 62.8. The tiny-latent oracle is 5.3 / 23.0, so tiny latents
  are a weak target.
- (round 1) Temporal path: one full 3D window attention layer (8x8 over all frames) every 4th block is the best
  temporal path (run_0006: patch_fid 9.21, fvd 43.4); local temporal attention / halo cross attention is worse at equal
  time. Bidirectional temporal conv > causal (fvd -4, motion_fvd -10). Seed noise ~0.3 patch_fid, ~2 fvd, ~4 motion_fvd.
- (round 2) Base run_0008 = 3D attention every 4th block + bidirectional conv (patch_fid 9.17, fvd 41.7, motion_fvd 171).
  True causality hurts (+0.4 patch_fid, +4 fvd, +12 motion_fvd); a +-2 latent band in the 3D attention also hurts:
  keep full bidirectional context within a clip. 16x16 windows: -0.35 patch_fid (confirmed twice). Tiny VAE latents
  hurt in every variant (100% tiny 16.0, 80/20 conditioned 11.8, 80% curriculum 10.4).
- (round 0 / dev) Padding: the border defect appears only on padded sides; no inference-only padding mode fixes it.
- (round 3) Best: 16x16 2D windows + 8x8 3D windows (run_0018: patch_fid 8.72, fvd 41.0, motion_fvd 167). Random crop +
  replicate padding training fixes most of the border defect (excess 1.5 -> 0.4) at no cost. Tiny latents for the first
  50% of training tie with full-only. Low-frequency loss hurts; a 3D source block does nothing.
- (round 4) 16x16 windows + padding training (needs PAD_MAX 7) lose to 8x8 windows + PAD_MAX 3: the window gain is
  eaten by the larger padding augmentation. LR 1e-3..2.5e-3 ties; training sigma shift 2 hurts; tiny 50% costs ~0.35
  patch_fid; width 512 ties at equal time with 33% fewer steps.

## Round 0: setup (2026-12-04)

### Data and benchmark

- vk-50k from R2, 6000 clips (1000 benchmark, 5000 training), 43-frame windows, encoded with the full H3 video VAE
  (`MiniMaxAI/MiniMax-H3` vae, registry `h3_video_vae`) and `taeh3` on 8 GPUs in ~65 min (full encoder ~3.8 s per
  512x39 clip, fp32 by design; tiny 0.03 s). Off-size set: 200 clips at 208x144 -> 416x288.
- The full decoder is compute bound: ~1.2 s per 512x39 clip, batching the 9 spatial tiles gives no speedup, so the
  1000-clip benchmark costs ~20 min of decoding per run.
- H3 frame structure (from the diffusers code, confirmed by latent correlations): 17-frame encoder chunks, latent 0 of a
  chunk = 1 frame, latents 1-4 = 4 frames each, the last 3 latents of the sequence dropped. Latent time centers (24 fps
  frames): target 0, 2.5, 6.5, 10.5, 14.5, 17, 19.5, 23.5, 27.5, 31.5, 34, 36.5; input 0, 5, 13, 21, 29, 34, 39.
- LBH reference: the released model works on **doubly normalized** latents (ComfyUI's H3 `samples` are already
  normalized and the node normalizes again): latent MSE 0.06 with the double normalization vs 65 without (bilinear 0.50).

### References (vk50k_1k_h3_video, 1000 clips)

| Reference | patch_fid | fvd | fid | psnr | low_res_mse | dE00 | temporal_mse | motion_psnr | motion_fvd | latent_mse | offsize_psnr | latency p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle (512x39 decode) | 1.40 | 3.1 | 2.41 | 33.10 | 4.19 | 1.64 | 11.2 | 28.71 | 12.7 | 0 | 33.06 | - |
| oracle_tiny_latents | 5.33 | 23.0 | 6.93 | 28.57 | 12.52 | 2.89 | 20.2 | 25.05 | 76.5 | 0.087 | - | - |
| bilinear_39 (256x39 decode + bilinear) | 12.59 | 25.8 | 12.43 | 28.80 | 12.73 | 2.50 | 19.8 | 25.36 | 62.1 | - | - | - |
| trilinear_22 (256x22 decode + trilinear) | 13.81 | 96.9 | 13.98 | 26.53 | 15.12 | 2.68 | 41.7 | 21.81 | 317.5 | - | 24.29 | - |
| lbh_39 (LBH 2D conv v1, 256x39 latents) | 12.94 | 62.8 | 15.25 | 26.61 | 21.78 | 3.38 | 28.0 | 23.10 | 218.2 | 0.070 | - | 22.6 ms (fp16, 495 MB) |

- bilinear_39 and lbh_39 get all 39 input frames (spatial only): an easier task than ours (22 frames); trilinear_22
  is the like-for-like naive baseline. A useful model must beat trilinear_22 on fvd / motion_fvd by a wide margin and
  approach bilinear_39 / the tiny-latent oracle on frames.
- LBH has a lower latent MSE than the tiny-latent oracle but worse pixels than bilinear (low_res_mse 21.8, dE00 3.4):
  a color / low-frequency shift that the decoder amplifies, plus temporal flicker (fvd 63 vs 26).

### VAE properties (question 1)

`dev/ar08_h3_video/scripts/residual_statistics.py` (5000 training clips), `vae_scales_and_noise.py` (91 clips at
128-1024 px; 50 benchmark clips for noise). Raw: `dev/ar08_h3_video/{residual_statistics,scales,noise_robustness}.json`.

- Smoothness: spatial lag-1 autocorrelation 0.87; temporal 0.89 inside an encoder chunk, 0.81 across a chunk boundary.
  Aligned source explains R2 0.51 (full) / 0.56 (tiny) of the target; nearest-in-time 0.48, measured index map 0.50,
  linear time-center interpolation 0.51 (used). Per-channel residual means are large (up to 0.5): H3 latent statistics
  shift with resolution, so a mean-centered residual (AR4) is needed.
- Residual vs scale (R2 / residual std; target std ~1):

  | Scale s | spatial s_39 -> 2s_39 | temporal s_22 -> s_39 | both s_22 -> 2s_39 |
  |---|---|---|---|
  | 128 | 0.59 / 0.57 | 0.86 / 0.39 | 0.52 / 0.63 |
  | 256 | 0.58 / 0.60 | 0.86 / 0.36 | 0.53 / 0.64 |
  | 512 | 0.56 / 0.59 | 0.86 / 0.37 | 0.50 / 0.63 |
  | 1024 | - | 0.84 / 0.38 | - |

  Almost scale invariant (no smoothing with resolution, unlike pixel-space intuition). Temporal 2x alone is easy in
  latent space; the residual is dominated by the spatial detail. Linear in time + bilinear in space gives most of the
  temporal content, so the temporal path matters mainly for motion (where linear interpolation of latents fails).
- Decoder noise robustness (PSNR of the decode vs clean decode / vs ground truth; clean vs ground truth 33.1 dB):

  | Relative noise | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
  |---|---|---|---|---|---|---|
  | white | 40.0 / 32.5 | 32.2 / 30.0 | 25.9 / 25.5 | 22.1 / 21.9 | 18.7 / 18.6 | 15.4 / 15.3 |
  | low frequency (2x2 tokens) | 40.8 / 32.5 | 32.8 / 30.2 | 28.0 / 27.2 | 23.4 / 23.1 | 20.0 / 19.8 | 16.1 / 16.1 |

  Sensitive: the latent error budget for "near oracle" is ~0.02-0.05 relative std (latent MSE 0.0004-0.0025). Noise
  0.3 on latent 6 alone (time center 19.5) puts the error on frames 18-21 (MSE x1e4 117-139), frame 22 40, then a tail
  decaying to ~1.5 by frame 38; frames 0-16 get only ~0.8 (the non-causal decoder leaks a little backward). The decoder's temporal
  receptive field is short, so per-latent errors give per-frame flicker rather than smearing.

### Baseline and seed noise

See round 1: run_0000 vs run_0001 (seed): patch_fid 9.86 / 10.11, fvd 46.1 / 46.2, motion_fvd 187 / 184, latent_mse
0.149 / 0.145. Seed noise: ~0.3 patch_fid, ~1-3 fvd, ~4 motion_fvd.

## Round 1: temporal path, causality, window size (2026-12-04)

All runs: 60 min, B4, 60M (window transformer width 384, depth 12), full latents, 30 steps / shift 2 / temperature 1.
Steps = optimizer steps in 60 min. Latency: compiled single forward, batch 1, 12x32x32 output; e2e = 30 steps.

| Run | Parent | Change | Steps | patch_fid | fvd | motion_fvd | fid | psnr | low_res_mse | dE00 | temporal_mse | latent_mse | offsize border br / tl | latency / e2e ms | VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0000 | - | baseline: causal gated temporal conv (-1, 0) | 25.7k | 9.86 | 46.1 | 187.0 | 11.25 | 24.91 | 28.4 | 3.67 | 53.6 | 0.149 | 1.56 / -0.59 | 8.2 / 231 | 272 |
| 0001 | 0000 | seed 1 | 26.0k | 10.11 | 46.2 | 183.6 | 11.45 | 24.90 | 28.6 | 3.68 | 54.0 | 0.145 | 1.63 / -0.61 | 8.1 / 229 | 272 |
| 0002 | 0000 | bidirectional conv (-1, 0, 1) | 25.7k | 10.11 | **42.1** | **175.1** | 11.35 | 25.04 | 27.3 | 3.61 | 52.9 | 0.159 | 1.43 / -0.65 | 8.3 / 234 | 272 |
| 0003 | 0000 | temporal window cross attention, KV frames t-2, t-1, t (causal) | 19.6k | 11.04 | 55.4 | 206.8 | 12.58 | 24.72 | 30.3 | 3.79 | 53.4 | 0.150 | 1.41 / -0.62 | 10.2 / 290 | 368 |
| 0004 | 0000 | temporal window attention, KV t-1, t, t+1 | 19.8k | 10.84 | 52.0 | 203.4 | 12.16 | 24.74 | 29.9 | 3.77 | 53.4 | 0.171 | 1.38 / -0.59 | 10.3 / 295 | 368 |
| 0005 | 0000 | halo cross attention to frame t-1 (16x16 KV region per 8x8 window) | 14.8k | 12.03 | 61.0 | 222.4 | 13.44 | 24.53 | 31.8 | 3.92 | 54.8 | 0.164 | 1.26 / -0.62 | 11.9 / 340 | 484 |
| 0006 | 0000 | + full 3D window attention (8x8 over all 12 frames, bidirectional) every 4th block | 23.2k | **9.21** | **43.4** | 176.1 | **10.51** | **25.09** | **26.6** | **3.57** | **51.9** | 0.170 | 1.47 / -0.63 | 9.8 / 274 | 308 |
| 0007 | 0000 | window 16x16 | 25.6k | 9.53 | 45.2 | 183.0 | 11.08 | 24.98 | 28.1 | 3.64 | 52.7 | 0.146 | 1.54 / -0.62 | 8.4 / 237 | 272 |

References: trilinear_22 13.81 / 96.9 / 317.5; bilinear_39 (39 input frames) 12.59 / 25.8 / 62.1; oracle 1.40 / 3.1 / 12.7.

Conclusions:

- All runs beat the naive trilinear baseline clearly (patch_fid 9-12 vs 13.8, fvd 42-61 vs 97, motion_fvd 175-222 vs
  318) and the frame quality is already better than the spatial-only references that see all 39 frames (bilinear_39
  12.6, LBH 12.9). FVD is still worse than bilinear_39 (26): the missing frames are the gap. PSNR / low_res_mse are worse
  than the pixel baselines (24.9 vs 26.5 dB; low_res_mse 28 vs 15): sampling at temperature 1 adds latent noise and the
  decoder is noise sensitive (round 0); sampler sweep below.
- Q2 temporal path: the full 3D window attention layer (0006) is the best change: patch_fid -0.65 (2x seed noise), fvd
  -2.7, motion_fvd -11, all pixel metrics better, at 10% fewer steps and +1.6 ms latency. Local temporal attention
  variants (0003 / 0004: per-pixel window attention over 3 frames; 0005: halo cross attention with a 16x16 receptive
  field in frame t-1) are clearly worse at equal time (24-43% fewer steps) and not better per step on motion: a bigger
  receptive field in the previous frame is not what helps; joint attention over all frames is.
- Q3 causality: the bidirectional convolution (0002) beats the causal one on fvd (-4) and motion_fvd (-8 to -12),
  patch_fid tie. True causality costs temporal quality; the round 2 check is the causal mask on the 3D attention.
- Q5 window size: 16x16 (0007) gives patch_fid -0.33 (at the seed noise edge), fvd / motion tie, same latency: small
  win; test again on the new base.
- Q4: the mask-free model with replicate padding has a bottom-right border excess of ~1.4-1.6 (oracle -0.3) on the
  off-size set; top-left is fine. Inference-time padding variants will be checked in dev on a trained checkpoint
  before a training run.
- latent_mse is not a good selector here (0006 best on every pixel metric but latent_mse 0.170 vs 0.149): with
  sampling it mostly measures sample diversity.

### Sampler sweep (dev, run_0006, first 250 benchmark clips)

`dev/ar08_h3_video/scripts/sampler_sweep.py`; FID / patch FID use the 1000-clip real statistics, so absolute values are
biased on 250 clips: compare rows only.

| Setting | patch_fid | fvd | motion_fvd | psnr | low_res_mse | dE00 | temporal_mse | latent_mse |
|---|---|---|---|---|---|---|---|---|
| 30 steps, shift 2, T 1.0 (default) | 22.89 | 104.4 | 336 | 25.50 | 24.9 | 3.48 | 50.5 | 0.170 |
| T 0.9 | 22.72 | 118.5 | 371 | 25.67 | 23.6 | 3.41 | 48.4 | 0.157 |
| T 0.8 | 22.97 | 121.5 | 374 | 25.75 | 23.0 | 3.37 | 47.6 | 0.146 |
| T 0.6 | 23.70 | 125.6 | 391 | 25.89 | 22.1 | 3.31 | 46.4 | 0.127 |
| 15 steps | 22.83 | 114.7 | 360 | 25.61 | 24.0 | 3.43 | 48.9 | 0.166 |
| 50 steps | 23.27 | 98.5 | 330 | 25.38 | 25.9 | 3.54 | 51.7 | 0.173 |
| shift 1 | 23.24 | 98.9 | 328 | 25.40 | 25.7 | 3.53 | 51.3 | 0.172 |
| shift 3 | 22.78 | 109.7 | 346 | 25.56 | 24.5 | 3.46 | 49.9 | 0.169 |

- Temperature < 1 trades FVD for PSNR (fvd +14 to +21, psnr +0.2-0.4 dB): keep 1.0. patch_fid is flat across settings.
- More steps / lower shift help fvd a little (-5, near the subset noise) and cost psnr; keep 30 / 2 for the rounds and
  re-sweep on the final recipe.
- Even at T 0.6 the low_res_mse (22) stays well above the pixel trilinear baseline (15): the low-frequency / color gap is
  not only sampling noise (open question for later rounds).

### Padding variants at inference (dev, question 4, run_0006, off-size set 200 clips)

`dev/ar08_h3_video/scripts/padding_variants.py`: latents 13x9 -> 26x18 padded to the 8-token window grid, output cropped.
Border excess = MAE of the outer 32 px band minus the interior (0...255; oracle -0.3 / -0.2, trilinear -1.5 / -1.2).

| Padding | offsize_psnr | excess bottom-right | excess top-left | offsize_latent_mse |
|---|---|---|---|---|
| replicate bottom / right (run default) | **23.92** | 1.47 | -0.63 | **0.209** |
| reflect bottom / right | 23.27 | 4.05 | -0.62 | 0.223 |
| zeros bottom / right | 21.80 | 8.42 | -0.56 | 0.312 |
| replicate, centered | 23.52 | 1.32 | 1.13 | 0.215 |
| replicate, centered, +1 window on every side | 23.19 | 1.19 | 1.24 | 0.220 |

- The border defect follows the padded side: unpadded borders are fine (top-left -0.6), and any padded border gets
  +1.2 to +8 excess. Giving border tokens more (replicated) context does not fix it. Replicate at bottom / right is the
  least bad inference-only option. The fix has to come from training: the model never sees padded inputs (training is
  always 32x32). Round 3: train with random bottom / right crop + replicate padding (fixed shapes, loss on the valid
  region), and a masked variant (padded keys excluded from attention).

## Round 2: new base, causality, 3D density, window 16, tiny VAE (2026-12-04)

Base run_0008 = run_0006 (3D window attention every 4th block) + bidirectional temporal conv (run_0002).

| Run | Parent | Change |
|---|---|---|
| 0008 | 0006 | + bidirectional conv (-1, 0, 1): new base |
| 0009 | 0008 | fully causal: conv (-1, 0) + causal frame mask in the 3D attention (Q3) |
| 0010 | 0008 | 3D attention every 2nd block (Q2) |
| 0011 | 0008 | window 16x16 (Q5) |
| 0012 | 0008 | 100% tiny VAE latents (Q6a) |
| 0013 | 0008 | 80% tiny / 20% full + VAE-type condition (Q6b) |
| 0014 | 0008 | tiny for the first 80% of the time, full after (Q6c) |
| 0015 | 0008 | band frame mask in the 3D attention, abs(dt) <= 2 (bounded temporal locality, Q3) |

| Run | Parent | Change | Steps | patch_fid | fvd | motion_fvd | fid | psnr | low_res_mse | dE00 | temporal_mse | latent_mse | offsize border br / tl | latency / e2e ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0006 | 0000 | (round 1) 3D attention every 4th block | 23.2k | 9.21 | 43.4 | 176.1 | 10.51 | 25.09 | 26.6 | 3.57 | 51.9 | 0.170 | 1.47 / -0.63 | 9.8 / 274 |
| 0008 | 0006 | + bidirectional conv: base | 23.2k | 9.17 | 41.7 | 170.5 | 10.42 | 25.15 | 26.3 | 3.55 | 51.6 | 0.171 | 1.48 / -0.62 | 9.5 / 278 |
| 0009 | 0008 | fully causal (conv + 3D mask) | 23.1k | 9.57 | 46.0 | 182.5 | 11.06 | 24.92 | 28.4 | 3.66 | 53.2 | 0.149 | 1.62 / -0.62 | 9.7 / 279 |
| 0010 | 0008 | 3D attention every 2nd block | 21.6k | 9.23 | 41.0 | 169.3 | 10.48 | 25.12 | 26.2 | 3.54 | 51.9 | 0.169 | 1.56 / -0.61 | 11.1 / 293 |
| 0011 | 0008 | window 16x16 (2D and 3D) | 22.4k | **8.82** | 42.8 | 169.1 | **10.28** | **25.21** | **26.0** | **3.53** | **50.7** | 0.163 | 1.50 / -0.56 | 17.9 / 1756 (*) |
| 0012 | 0008 | 100% tiny latents | 23.7k | 15.98 | 58.9 | 235.6 | 16.25 | 23.75 | 37.3 | 4.42 | 56.7 | 0.218 | 0.86 / -0.81 | 9.5 / 282 |
| 0013 | 0008 | 80% tiny / 20% full + VAE condition | 22.5k | 11.77 | 46.6 | 185.9 | 13.04 | 24.54 | 31.1 | 3.99 | 53.4 | 0.205 | 1.30 / -0.62 | 11.4 / 286 |
| 0014 | 0008 | tiny 80% of the time, then full | 23.1k | 10.40 | 43.6 | 178.3 | 11.75 | 24.81 | 28.8 | 3.77 | 52.8 | 0.196 | 1.34 / -0.59 | 9.7 / 278 |
| 0015 | 0008 | band frame mask abs(dt) <= 2 in the 3D attention | 22.8k | 9.75 | 43.7 | 177.4 | 10.94 | 25.06 | 27.2 | 3.60 | 52.0 | 0.160 | 1.50 / -0.62 | 12.5 / 291 |

(*) 0011 latency is a measurement artifact (the benchmark's e2e p95 over 10 calls after 2 warm-up calls hit a slow
call). Re-timed with 10 warm-up calls and 30 timed calls (`dev/ar08_h3_video/scripts/retime.py`): 0008 single 9.3 ms / e2e 264 ms; 0011 11.0 /
301 ms (+18%, +14%); 0023 (3D window 16 only) 10.7 / 297 ms.

Conclusions:

- New base 0008 (3D attention + bidirectional conv) is the best balanced run: vs 0006 fvd -1.7, motion_fvd -5.6,
  patch_fid tie; vs 0002 (bidirectional conv only) patch_fid -0.94.
- Q3 causality: making the whole model causal (0009) costs patch_fid +0.4, fvd +4.3, motion_fvd +12 vs 0008, larger
  than the seed noise on every metric. True causality hurts. The band mask (0015, each latent sees +-2 latents in the 3D
  layers) also costs (+0.6 patch_fid, +2 fvd, +7 motion_fvd): on 12-latent clips the full clip context helps. Since the
  H3 decoder is not causal and the model sees whole 12-latent clips in training, the recommendation is bidirectional;
  long videos are handled by temporal chunks with overlap (to be checked in dev: chunked inference of 0008).
- Q2: 3D attention in every 2nd block (0010) ties with every 4th (fvd -0.7, patch tie) at +1.6 ms: every 4th is enough.
- Q5: 16x16 windows (0011) improve patch_fid by -0.35 again (round 1: 0007 vs 0000 -0.33): two independent
  confirmations, small but real; all pixel metrics are slightly better, fvd ties. Cost: the 3D attention with 16x16
  windows (3072 tokens per window) doubles the single-forward time. Round 3 splits it (2D 16 + 3D 8, 2D 8 + 3D 16).
- Q6 tiny VAE: all tiny variants hurt at equal time. 100% tiny (0012): patch_fid 16.0 (worse than every reference except
  trilinear), fvd 58.9. The 80/20 mix with a VAE condition (0013): +2.6 patch_fid, +4.9 fvd: the condition does not
  isolate the tiny-latent artifacts. Curriculum 80% tiny -> 20% full (0014): +1.2 patch_fid, +1.9 fvd, +8 motion_fvd: the
  last 12 min on full latents recover most but not all. Tiny latents are a weak target (tiny-latent oracle patch_fid
  5.3), so a model trained on them learns the tiny VAE's errors. Round 3: curriculum with 50% tiny.

## Round 3: padding training, window split, replicate, curriculum 50%, low-pass loss, source 3D block (2026-12-04)

Template: run_0008 + switches (defaults = run_0008), `dev/ar08_h3_video/scripts/make_round3.py`.

| Run | Parent | Change |
|---|---|---|
| 0016 | 0008 | random crop + replicate padding in training (50% of samples, 1-3 source tokens per axis, loss on the valid region) (Q4) |
| 0017 | 0016 | + padded tokens masked out of attention keys and zeroed before 3x3 convolutions (Q4) |
| 0018 | 0008 | 2D windows 16x16, 3D windows 8x8 (Q5) |
| 0019 | 0008 | seed 1 (replicate of the base) |
| 0020 | 0008 | tiny latents for the first 50% of the time, then full (Q6) |
| 0021 | 0008 | + 2x2 average pooled velocity loss, weight 2 (low-frequency / color gap) |
| 0022 | 0008 | + 3x3x3 convolution block over the source frames in the source encoder (Q2, source motion) |
| 0023 | 0008 | 3D windows 16x16, 2D windows 8x8 (Q5) |

| Run | Parent | Change | Steps | patch_fid | fvd | motion_fvd | fid | psnr | low_res_mse | dE00 | temporal_mse | latent_mse | offsize psnr | offsize border br / tl | latency / e2e ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0008 | 0006 | base (round 2) | 23.2k | 9.17 | 41.7 | 170.5 | 10.42 | 25.15 | 26.3 | 3.55 | 51.6 | 0.171 | 23.96 | 1.48 / -0.62 | 9.5 / 278 |
| 0019 | 0008 | seed 1 | 24.1k | 8.87 | 41.6 | 172.6 | 10.25 | 25.19 | 26.0 | 3.52 | 51.1 | 0.167 | 24.01 | 1.52 / -0.60 | 13.0 (*) / 273 |
| 0016 | 0008 | crop + replicate padding training | 23.3k | 9.19 | 42.4 | 173.8 | 10.59 | 25.12 | 26.5 | 3.56 | 51.6 | 0.174 | 24.33 | **0.42** / -0.62 | 9.7 / 280 |
| 0017 | 0016 | + padded tokens masked | 23.0k | 9.14 | 42.4 | 173.3 | 10.45 | 25.12 | 26.3 | 3.55 | 51.6 | 0.174 | **24.40** | **0.28** / -0.57 | 9.5 / 300 |
| 0018 | 0008 | 2D windows 16, 3D windows 8 | 23.4k | **8.72** | **41.0** | **166.7** | **10.16** | **25.20** | **25.9** | **3.51** | 51.1 | 0.170 | 23.96 | 1.50 / -0.56 | 10.1 / 282 |
| 0020 | 0008 | tiny 50% of the time, then full | 23.9k | 9.34 | 41.0 | 169.9 | 10.78 | 25.06 | 26.8 | 3.59 | 51.9 | 0.178 | 23.91 | 1.46 / -0.61 | 9.5 / 274 |
| 0021 | 0008 | + pooled velocity loss (weight 2) | 22.5k | 10.28 | 46.1 | 187.8 | 11.41 | 24.95 | 27.6 | 3.62 | 53.0 | 0.171 | 23.84 | 1.37 / -0.64 | 10.2 / 294 |
| 0022 | 0008 | + 3x3x3 source block | 23.0k | 8.86 | 42.2 | 171.2 | 10.22 | 25.17 | 26.0 | 3.52 | 51.6 | 0.172 | 23.99 | 1.48 / -0.60 | 10.1 / 285 |
| 0023 | 0008 | 3D windows 16, 2D windows 8 | 22.1k | 8.98 | 42.6 | 169.0 | 10.45 | 25.16 | 26.3 | 3.53 | 51.1 | 0.160 | 23.85 | 1.46 / -0.60 | 65.7 (*) / 779 (*) |

(*) latency outliers of the benchmark's short warm-up (dev re-time of 0023: 10.7 / 297 ms).

Conclusions (base = mean of 0008 / 0019: patch_fid 9.02, fvd 41.7, motion_fvd 171.5; seed difference 0.30 / 0.1 / 2.1):

- Q5: 16x16 2D windows with 8x8 3D windows (0018) is the best run of the phase: -0.30 patch_fid, -0.7 fvd, -4.8 motion_fvd
  vs the base mean, every pixel metric slightly better, +0.6 ms. 16x16 3D windows (0023, and 0011 for both) cost more
  latency for no extra gain: the 2D window size is what helps.
- Q4: random crop + replicate padding training (0016) cuts the bottom-right border excess from 1.5 to 0.42 and lifts
  offsize_psnr by +0.37 dB with no in-distribution cost (ties on every main metric). Masking padded tokens (0017) adds
  a little (0.28, +0.07 dB) but needs attention masks (e2e +7%): optional.
- Q6: a curriculum with tiny latents for the first 50% (0020) ties with the base (patch_fid +0.3 at the noise edge,
  fvd / motion tie). Tiny latents are fine as cheap early pretraining data, but the final phase must be on full latents
  (80% tiny: +1.2 patch_fid in round 2).
- The pooled (low-frequency) velocity loss (0021) hurts everything, including low_res_mse: rejected. The 3D source block
  (0022) ties: not needed.

## Round 4: final candidate and training hyperparameters (2026-12-04)

F = run_0018 (2D windows 16, 3D windows 8, 3D attention every 4th block, bidirectional conv) + padding training
(PAD_MAX 7 source tokens since 16x16 windows pad up to 7). `dev/ar08_h3_video/scripts/make_round4.py`.

| Run | Parent | Change |
|---|---|---|
| 0024 | 0018 | F |
| 0025 | 0024 | seed 1 |
| 0026 | 0024 | + padded tokens masked |
| 0027 | 0024 | + tiny latents for the first 50% of the time |
| 0028 | 0024 | learning rate 2.5e-3 |
| 0029 | 0024 | learning rate 1.0e-3 |
| 0030 | 0024 | training sigma shift 2 |
| 0031 | 0024 | width 512 |

| Run | Parent | Change | Steps | patch_fid | fvd | motion_fvd | fid | psnr | low_res_mse | dE00 | latent_mse | offsize psnr | offsize border br / tl | latency / e2e ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0018 | 0008 | (round 3) 2D windows 16, 3D windows 8, no padding training | 23.4k | 8.72 | 41.0 | 166.7 | 10.16 | 25.20 | 25.9 | 3.51 | 0.170 | 23.96 | 1.50 / -0.56 | 10.1 / 282 |
| 0016 | 0008 | (round 3) windows 8, padding training PAD_MAX 3 | 23.3k | 9.19 | 42.4 | 173.8 | 10.59 | 25.12 | 26.5 | 3.56 | 0.174 | 24.33 | 0.42 / -0.62 | 9.7 / 280 |
| 0024 | 0018 | F = 0018 + padding training PAD_MAX 7 | 23.1k | 9.39 | 42.9 | 178.7 | 10.67 | 25.11 | 26.6 | 3.58 | 0.179 | 24.22 | 0.58 / -0.57 | 9.7 / 290 |
| 0025 | 0024 | seed 1 | 23.5k | 9.28 | 43.1 | 180.0 | 10.66 | 25.14 | 26.4 | 3.57 | 0.174 | 24.30 | 0.57 / -0.58 | 9.6 / 277 |
| 0026 | 0024 | + padded tokens masked | 21.7k | 9.41 | **41.9** | **172.6** | 10.73 | 25.12 | 26.4 | 3.58 | 0.182 | **24.35** | **0.32** / -0.57 | 10.0 / 325 |
| 0027 | 0024 | tiny latents for the first 50% | 23.8k | 9.69 | 43.3 | 176.9 | 11.04 | 25.02 | 27.3 | 3.63 | 0.178 | 24.15 | 0.62 / -0.57 | 9.9 / 283 |
| 0028 | 0024 | learning rate 2.5e-3 | 23.6k | 9.32 | 42.6 | 175.4 | 10.70 | 25.12 | 26.5 | 3.58 | 0.179 | 24.26 | 0.43 / -0.57 | 9.6 / 286 |
| 0029 | 0024 | learning rate 1.0e-3 | 22.2k | 9.43 | 43.2 | 177.2 | 10.81 | 25.06 | 26.8 | 3.59 | 0.181 | 24.27 | 0.45 / -0.57 | 10.2 / 291 |
| 0030 | 0024 | training sigma shift 2 | 23.0k | 9.93 | 47.3 | 188.5 | 11.29 | 25.12 | 27.1 | 3.60 | 0.150 | 24.23 | 0.34 / -0.61 | 9.9 / 285 |
| 0031 | 0024 | width 512 (101M) | 15.6k | 9.38 | 43.2 | 178.3 | 10.66 | 25.09 | 26.7 | 3.60 | 0.181 | 24.27 | 0.49 / -0.56 | 14.3 / 404 (426 MB) |

Conclusions (F = mean of 0024 / 0025: patch_fid 9.33, fvd 43.0, motion_fvd 179.4; seed difference 0.11 / 0.2 / 1.3):

- The combination did not add up. F is worse than 0018 (+0.6 patch_fid, +2 fvd, +13 motion_fvd) and slightly worse
  than the window-8 base with padding training (0016: 9.19 / 42.4 / 173.8). 16x16 windows need up to 7 source tokens of
  padding (vs 3 for 8x8), so the crop augmentation removes much more of the training area and shows the model more
  padded content; that costs more than the window gain (0018's gain over the base, -0.3, was also only at the seed
  noise level). For arbitrary resolutions, 8x8 windows + PAD_MAX 3 is the better trade; 16x16 2D windows only pay off
  when the inputs are always multiples of 8 source tokens (128 px), so that no padding is needed.
- Masking padded tokens (0026) helps more with large padding: fvd -1.1, motion_fvd -6.8, border 0.58 -> 0.32 vs F, at
  +16% e2e latency (masked SDPA). With window 8 / PAD_MAX 3 the effect was small (0017 vs 0016).
- Tiny latents for the first 50% (0027): +0.36 patch_fid vs F (round 3: +0.32 vs base): a small, consistent cost (about
  the seed noise each time, same sign twice). Usable when encoding cost matters, not free.
- Learning rate 1.0e-3 / 1.7e-3 / 2.5e-3: ties (0029 / F / 0028); the recipe is not LR sensitive in this range.
- Training sigma shift 2 (0030) hurts (+0.6 patch_fid, +4.3 fvd, +9 motion_fvd); it lowers latent_mse (0.150), which
  again does not track the perceptual metrics. Keep shift 1.
- Width 512 (0031, 101M) ties with width 384 at equal time on 33% fewer steps (201 vs 134 ms per step): per sample it
  learns faster, so for long pretraining it is the likely better size; latency +47% (14.3 ms, e2e 404 ms).

### Sampler sweep on run_0016 (dev, first 500 benchmark clips, temperature 1)

| Steps / shift | patch_fid | fvd | motion_fvd | psnr | low_res_mse | dE00 | temporal_mse |
|---|---|---|---|---|---|---|---|
| 30 / 2 (default) | **13.76** | 62.3 | 263.5 | **25.35** | **25.5** | **3.50** | 50.8 |
| 20 / 1 | 13.87 | 62.0 | 261.1 | 25.34 | 25.5 | 3.50 | **50.7** |
| 30 / 1.5 | 13.97 | 59.1 | 258.1 | 25.30 | 25.9 | 3.52 | 51.3 |
| 30 / 1 | 14.26 | 56.2 | 252.6 | 25.24 | 26.4 | 3.55 | 51.8 |
| 40 / 1 | 14.55 | 54.2 | 251.2 | 25.17 | 26.9 | 3.58 | 52.4 |
| 50 / 2 | 14.29 | 55.7 | 253.3 | 25.22 | 26.5 | 3.56 | 52.1 |
| 50 / 1.5 | 14.52 | 54.2 | 251.1 | 25.17 | 26.9 | 3.58 | 52.5 |
| 50 / 1 | 14.73 | **53.2** | **250.1** | 25.13 | 27.2 | 3.60 | 52.7 |

(patch_fid / fid on 500 clips use the 1000-clip real statistics: compare rows only.) A clean trade-off: more
integration time near the data end (more steps, lower shift) lowers fvd by up to 15% and raises patch_fid by up to 7%,
with slightly worse pixel fidelity. 20 steps / shift 1 equals 30 / 2 at 2/3 of the compute.

## RECOMMENDED PRETRAIN RECIPE (H3 video latent upscaler, 2x space + 2x frame rate)

Reference implementation: `research/ar08_h3_video/runs/run_0016.py` (patch_fid 9.19, fvd 42.4, motion_fvd 174,
offsize border excess 0.42 after 60 min on one RTX 5090; trilinear 13.8 / 96.9 / 318, LBH spatial-only 12.9 / 62.8 / 218).

- Task / data layout: input = full H3 VAE latents of the clip at half resolution and half frame rate (22 frames at
  12 fps -> 7 latents), target = full VAE latents of the 2x resolution, 2x frame rate clip (39 frames -> 12 latents),
  exact 2x pairing (output frame k at input time k / 2). Normalized latents; residual flow on the aligned source
  (linear interpolation by latent time centers of the H3 chunk structure + bilinear 2x), per-channel residual mean /
  std table (the means are large, up to 0.5: mean centering is required).
- Architecture (60M research size): plain window transformer at the target latent resolution, frames folded into the
  batch; width 384, depth 12, head dim 64; DiT adaLN-zero blocks, RMS-normed sigma condition; 8x8 windows with axial
  RoPE, mask-free shifted windows (cyclic roll), QK-norm; GELU MLP (4x) with a depthwise 3x3 conv; learned source encoder
  (2 residual blocks per source frame, pixel shuffle 2x, time interpolation + zero-init correction); chunk-phase
  embedding of the target latent (position in the H3 encoder chunk).
- Temporal path: a bidirectional gated depthwise temporal conv (offsets -1, 0, +1) in every block, plus a full 3D window
  attention layer (8x8 window over all frames of the clip, 3-axis RoPE, bidirectional) in every 4th block. Not causal:
  true causality and a +-2 latent band both hurt. Local per-pixel temporal attention / halo cross attention lose at
  equal time; 3D attention every 2nd block does not add.
- Window handling: replicate padding of the source at bottom / right to the window grid, output cropped; train with
  random crop + replicate padding (50% of samples, 1-3 source tokens per axis, loss only on valid target tokens, flow
  target 0 in the padded region). Masking padded tokens out of attention is optional (small gain at 8x8, +7% latency).
  16x16 2D windows are slightly better (-0.3 patch_fid) only when no padding is needed (inputs that are multiples of
  128 px); with the padding augmentation they lose.
- VAE / data: full VAE latents. The tiny VAE (taeh3) can replace the full VAE for at most the first ~50% of pretraining
  (cost ~0.35 patch_fid at 60 min); 80% tiny or a tiny / full mix with a VAE condition costs much more; 100% tiny is
  worse than pixel bilinear.
- Training: AdamW (0.9, 0.95), wd 0.01, LR 1.7e-3 (1e-3...2.5e-3 equal), warmup 1000 steps, linear decay over the last
  50%, batch 4 clips, bf16 autocast, gradient clip 1, logit-normal sigmas with shift 1 (shift 2 hurts), velocity MSE
  (no extra low-frequency loss), whole-model torch.compile (max-autotune-no-cudagraphs).
- Size: 384 wide is the best at 60 min; 512 wide ties at 33% fewer steps, so for multi-hour pretraining start at
  width 512 (101M, +47% latency) or confirm with longer runs.
- Sampler: Euler flow, temperature 1 (lower temperature trades fvd for psnr), 30 steps / shift 2 for the balance of
  frame quality and fvd; 20 steps / shift 1 gives the same quality at 2/3 of the compute; 50 / 1 for best fvd (-15%) at
  +7% patch_fid.
- Cost: 9.7 ms per forward (batch 1, 12x32x32 latents, compiled bf16), 280 ms for 30 steps, 308 MB peak inference VRAM.

What did not matter: learning rate in 1e-3...2.5e-3, 3D attention density (every 2nd vs 4th block), 3D window 16, a
3D convolution block over the source frames, seed (~0.3 patch_fid, ~1-2 fvd, ~2-4 motion_fvd).

## Open questions (budget used: 32 runs) and the checks for additional rounds

1. Long videos (Q3) (partly answered by the generalization check below: no degradation up to 107 frames / 32 latents
   without training on long clips): all runs see whole 12-latent clips; production clips are longer (129 frames -> 42 latents). Check:
   a benchmark set of 73 / 129-frame clips; full-clip inference vs temporal chunks with overlap for run_0016 (no
   training), then train on longer clips (or random 7-12 latent crops) with full vs band 3D attention. Decides whether
   the 3D attention must be bounded for tiled inference.
2. Padding-free windows (Q4 / Q5): partial last windows (FlexAttention block mask or variable-size border windows)
   instead of padding would remove both the border defect and the augmentation cost, and would let 16x16 windows keep
   their gain. Check: one run with masked partial windows at 16x16 and random-size crops, off-size set.
3. Color / low-frequency gap: all models have worse psnr / low_res_mse / dE00 than the pixel baselines (low_res_mse 26
   vs trilinear 15), also at temperature 0.6 and also with a pooled loss. Check: decode the aligned source alone
   (where the gap comes from), low-res consistency guidance at sampling, and longer training (does it shrink with
   steps?).
4. Model size and training length: width 384 vs 512 (and depth 16) with 2-4 h runs; how far the 60 min ranking holds.
5. Tiny VAE for long pretraining: does the 50% tiny cost shrink with a longer full-latent phase?
6. Generalization: other input frame counts / resolutions and multi-resolution training (only 256 -> 512, 22 -> 39
   frames were trained), and a sampler check on the final, longer-trained model.

## Generalization check (dev, no training, after the budget; 2026-12-04)

User request: inference only, no distribution metrics, ~30 clips per setting and a visual check, other lengths and
resolutions. `dev/ar08_h3_video/scripts/generalization.py` on run_0016 (recipe; trained only on 256x22 -> 512x39). 30
benchmark clips per setting (same windows where possible), full VAE encode of the input and target, sampler 30 / 2 / 1.
Pixel metrics vs ground truth (low_res_mse x1e4, dE00, Lab shift on frames 0, 2, ... at 2x down; border excess 0...255).
Raw: `dev/ar08_h3_video/generalization/run_0016/summary.json`; side-by-side videos [trilinear | prediction | ground truth]
of 4 clips per setting (28 mp4) and middle-frame sheets in `dev/ar08_h3_video/generalization/run_0016/{videos,sheets}`.

| Setting (input -> output) | Row | psnr | psnr first / last third | low_res_mse | dE00 | Lab shift L / a / b | temporal_mse | border br | latent_mse |
|---|---|---|---|---|---|---|---|---|---|
| 256x256x22 -> 512x39 (trained) | prediction | 25.19 | 25.40 / 25.55 | 27.5 | 3.52 | -0.69 / +0.27 / -0.27 | 54.0 | -1.56 | 0.186 |
| | trilinear | 26.49 | 26.64 / 27.00 | 15.6 | 2.64 | -0.52 / -0.01 / +0.02 | 46.0 | -1.34 | - |
| | oracle | 33.64 | | 4.4 | 1.61 | | 12.2 | -0.78 | 0 |
| 256x256x39 -> 512x73 | prediction | 25.24 | 25.22 / 25.66 | 25.7 | 3.44 | -0.58 / -0.24 / +0.10 | 50.8 | -1.43 | 0.172 |
| | trilinear | 26.47 | 26.36 / 26.93 | 14.8 | 2.63 | | 45.7 | -1.32 | - |
| 256x256x56 -> 512x107 | prediction | 25.40 | 25.67 / 25.46 | 25.6 | 3.45 | -0.54 / -0.16 / -0.10 | 48.0 | -1.43 | 0.171 |
| | trilinear | 26.43 | 26.68 / 26.61 | 15.4 | 2.67 | | 44.5 | -1.32 | - |
| 128x128x22 -> 256x39 | prediction | **23.13** | 23.22 / 23.27 | **41.5** | **4.65** | -0.18 / **-0.77 / +0.64** | 53.2 | -2.29 | 0.202 |
| | trilinear | 21.04 | 21.00 / 21.24 | 79.0 | 6.62 | -1.24 / -0.29 / -0.09 | 50.1 | -4.54 | - |
| | oracle | 30.96 | | 5.9 | 2.00 | | 14.2 | -1.23 | 0 |
| 384x384x22 -> 768x39 | prediction | 25.83 | 26.31 / 26.21 | 24.3 | 3.34 | -0.52 / +0.07 / -0.24 | 53.5 | -1.03 | 0.237 |
| | trilinear | 27.76 | 28.07 / 28.33 | 11.4 | 2.20 | | 44.3 | -0.92 | - |
| | oracle | 35.82 | | 3.2 | 1.40 | | 7.9 | -0.48 | 0 |
| 512x512x22 -> 1024x39 | prediction | 25.69 | 26.05 / 26.10 | 25.1 | 3.45 | -0.54 / +0.15 / -0.29 | 59.8 | -0.85 | 0.236 |
| | trilinear | 28.12 | 28.55 / 28.71 | 10.4 | 2.04 | | 47.0 | -0.81 | - |
| | oracle | 36.53 | | 3.2 | 1.35 | | 7.6 | -0.38 | 0 |
| 256x144x22 -> 512x288x39 (16:9, padded) | prediction | 24.16 | 24.45 / 24.47 | 34.1 | 4.04 | -0.72 / -0.17 / +0.20 | 61.3 | **-0.09** | 0.214 |
| | trilinear | 24.27 | 24.42 / 24.48 | 32.3 | 4.00 | | 53.5 | -1.61 | - |
| | oracle | 33.16 | | 4.8 | 1.72 | | 13.3 | -0.45 | 0 |

(trilinear / oracle Lab shifts are ~0 except where shown; oracle psnr per third omitted.)

- Length: generalizes. 73 and 107 output frames (22 / 32 latents, 3D attention over all of them) are as good as the
  trained 39 frames (psnr 25.2-25.4, low_res_mse 25.6-27.5, latent_mse 0.17-0.19), and quality does not drop towards
  the end of the clip (first / last third equal). Visually: no drift, flicker or collapse in the long clips. Fast
  motion (an anime hand) is ghosted in the middle frames, like trilinear, at every length: the model interpolates
  big motions as a cross-fade rather than moving the object.
- Higher resolution: degrades relative to the easy baseline. At 384 and 512 input the gap to trilinear grows from 1.3 dB
  (trained) to 1.9 / 2.4 dB, latent_mse rises from 0.19 to 0.24, and temporal_mse at 1024 output is 59.8 (trilinear 47).
  Visually at 1024 output: fine textures (crumpled cloth, line art) become blotchy / oversharpened with garbled detail.
  The windows cover a smaller part of the image at higher resolution and the model has only seen 32x32-token outputs:
  multi-resolution training is needed (as for the H3 translator, history 25-26).
- Lower resolution (128 input): the model beats trilinear clearly (23.1 vs 21.0 dB, low_res_mse 41 vs 79). The H3
  decoder itself produces blocky output for 8x8-token latents (the trilinear row shows decoded 128 px input blocks); the
  model's 256 px output is clean but invents some geometry (warped trees, edges), and has the largest chroma shift
  (a -0.77, b +0.64).
- Non-square / padded (16:9, 9 source tokens padded to 12): no border defect (excess -0.09 vs oracle -0.45 and
  in-distribution -1.56: slightly elevated but no visible band), psnr ties with trilinear, low_res_mse slightly worse.
- Colour: the prediction has a consistent small Lab shift (|a|, |b| ~0.1-0.3, up to 0.8 at 128) and a higher dE00 than
  trilinear at every setting (3.3-4.7 vs 2.0-6.6). It is the same low-frequency / colour gap as in the benchmark, it does
  not grow with length, and it is largest away from the trained resolution.

Conclusion: the recipe model is length agnostic (full bidirectional 3D attention over 32 latents works without
training on long clips; chunking is not needed up to 107 frames at 512), but not resolution agnostic. For the pretrain:
multi-resolution training (input sides 128-512 px or more, aspect ratios) is required, in addition to the padding
augmentation; the colour gap remains the main open quality issue.

## Pretrain data checks (2026-12-04, after the phase; dev, no training)

Questions for the pretrain GPU split: how fast can the full H3 video encoder get, and are latent crops equal to
encodes of cropped pixels? Code: `src/stdev/vaes/minimax_h3_video_fast_encoder.py` (batched encoder),
`dev/ar08_h3_video/scripts/encoder_speed.py` (results `dev/ar08_h3_video/encoder_speed/`),
`dev/ar08_h3_video/scripts/crop_equivalence.py` (results `dev/ar08_h3_video/crop_equivalence/summary.json`).

Encoder facts (diffusers code): the encoder is causal (causal 3D convs, group norm per frame); `encode` cuts the video
into independent 17-frame chunks (zero causal padding at each chunk start) and each chunk into the released 256 px
tiles (>= 64 px overlap). For T = 5 + 17n the padded last chunk equals the encode of its 5 real frames.

Encoder speed (one RTX 5090, 8 benchmark clips, batch 1; error = relative latent error vs the strict fp32 released
encode; decode psnr vs ground truth, bf16 decoder, 512x39):

| Variant | 256x22 clips/s | 512x39 clips/s | 1024x39 clips/s | Relative error | Decode psnr 512 |
|---|---|---|---|---|---|
| released, strict fp32 | 1.23 | 0.092 | 0.033 | 0 | 29.457 |
| released, torch defaults (cuDNN TF32) = AR8 dataset encode | 3.40 | 0.252 | 0.091 | 0.05% | 29.456 |
| batched, fp32 eager (5-frame tail) | 1.92 | 0.149 | 0.053 | 0 (bit exact) | 29.457 |
| batched, TF32, compiled | 6.77 | 0.433 | 0.155 | 0.05% | 29.457 |
| **batched, bf16, compiled** | **12.2** | **0.774** | **0.277** | 1.2-1.9% | 29.456 |

Batch 4 and 2 vs 4 pieces per call give the same throughput (compute bound). bf16 compiled is 3.1x the AR8 dataset
encode at 512x39 (1.29 s vs 3.97 s per clip) with no decode psnr change; one training window (512x39 target + 256x22
input) costs 1.37 s instead of 4.26 s.

Crop equivalence (12 clips, strict fp32 released encode; relative latent error of the latent crop vs the encode of the
cropped pixels, per ring = Chebyshev distance in latents to the crop border; decode psnr vs the pixel crop):

| Crop | Error | Ring 0 | Ring >= 4 | Decode psnr crop latents / direct encode |
|---|---|---|---|---|
| 1024 -> 512, center | 18.8% | 24.8% | 17.1% | 35.5 / 37.5 |
| 1024 -> 512, corner | 19.3% | 24.1% | 17.0% | 36.4 / 37.9 |
| 1024 -> 512, odd offset | 23.1% | 34.8% | 17.0% | 35.7 / 38.0 |
| 512 -> 256, center | 25.7% | 33.9% | 18.0% | 31.8 / 34.6 |
| 512 -> 256, corner | 21.0% | 26.5% | 16.8% | 33.7 / 35.2 |
| 512 -> 256, odd offset | 28.1% | 35.0% | 20.6% | 32.6 / 35.3 |
| temporal, chunk-aligned 12 of 22 latents (3 positions) | 0 (bit exact) | | | |

- Temporal crops are exact: latent windows starting at a multiple of 5 with length 2 + 5n equal the encode of the
  matching frames. Encode whole clips once and cut windows in latent space. A 129-frame vk-50k clip at 512 (124 encoded
  frames, ~3.2x a 39-frame window) gives 6 target windows (starts 0, 17, ..., 85); the 12 fps input needs 2 phase
  encodes (frames 0, 2, ... and 17, 19, ...) to align with odd window starts (cheap at 256).
- Spatial crops are not usable: ~17% latent difference even far from the crop border (tile layout sensitivity, like
  the translator's 30% untiled vs tiled) and 1.5-2.8 dB worse decodes. Spatial crops, flips and resizes must be done
  in pixels before encoding.

Encode cost per 512 training window with bf16 compiled + whole-clip temporal windows: ~0.8 s (4.1 s per clip / 6 + the
input encodes), ~5x the AR8 dataset encode. One encoder GPU: ~1.3 windows/s at 512 targets (~0.5/s at 1024).
