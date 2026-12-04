# MiniMax-H3 video latent upscaler: research phase AR8 (2026-12-04)

2x spatial + 2x frame rate in H3 video VAE latent space: [24, 7, 16, 16] (256x256, 22 frames at 12 fps) ->
[24, 12, 32, 32] (512x512, 39 frames at 24 fps). 32 runs of 60 min (4 rounds x 8, one RTX 5090 each), ~60M window
transformer. Round-by-round evidence, dev checks and the recipe: `research/ar08_h3_video/log.md`; setup:
`research/ar08_h3_video/instruction.md`.

## Benchmark

`vk50k_1k_h3_video` (1000 vk-50k clips, 43-frame windows; benchmark `research/ar08_h3_video/benchmark.py`). Every
prediction is decoded with the full H3 video VAE (bf16, released tiling) and compared with the ground truth pixels.
patch_fid / fid on frames, fvd = StyleGAN-V I3D on 39-frame clips, motion_* = 200 clips with the largest frame
differences, low_res_mse x1e4 on frames 0, 2, ..., 38 at 2x down. Off-size set `vk50k_200_h3_video_offsize`
(208x144 -> 416x288, latents 13x9 -> 26x18). Training set `h3video_vk50k_5k` (5000 other clips, full and tiny `taeh3`
latents). Data: `scripts/data/encode_h3_video_datasets.py`. vk-50k has no source-video ids: benchmark and training clips
can share a source video, so numbers are optimistic and only comparable within this benchmark.

## Results (sampler: 30 steps, shift 2, temperature 1; raw weights after 60 min, no hff)

| Row | patch_fid | fvd | motion_fvd | fid | psnr | low_res_mse | dE00 | latency / 30 steps |
|---|---|---|---|---|---|---|---|---|
| oracle (decode of the 512x39 target latents) | 1.40 | 3.1 | 12.7 | 2.41 | 33.10 | 4.2 | 1.64 | - |
| full decoder on tiny-VAE target latents | 5.33 | 23.0 | 76.5 | 6.93 | 28.57 | 12.5 | 2.89 | - |
| decode 256x39 + bilinear (39 input frames, spatial only) | 12.59 | 25.8 | 62.1 | 12.43 | 28.80 | 12.7 | 2.50 | - |
| decode 256x22 + trilinear (like-for-like naive baseline) | 13.81 | 96.9 | 317.5 | 13.98 | 26.53 | 15.1 | 2.68 | - |
| LBH-123-AI Minimax_h3_latent_Upscaler (256x39 latents, spatial only) | 12.94 | 62.8 | 218.2 | 15.25 | 26.61 | 21.8 | 3.38 | 22.6 ms (fp16) |
| AR8 baseline run_0000 (causal temporal conv) | 9.86 | 46.1 | 187.0 | 11.25 | 24.91 | 28.4 | 3.67 | 8.2 / 231 ms |
| **AR8 recipe run_0016** | **9.19** | **42.4** | **173.8** | 10.59 | 25.12 | 26.5 | 3.56 | 9.7 / 280 ms |
| best in-distribution run_0018 (2D windows 16, no padding training) | 8.72 | 41.0 | 166.7 | 10.16 | 25.20 | 25.9 | 3.51 | 10.1 / 282 ms |

run_0016 off-size: psnr 24.33, bottom-right border excess 0.42 (run_0018 1.50, oracle -0.30). Seed noise: ~0.3
patch_fid, ~1-2 fvd, ~2-4 motion_fvd. Note: the LBH model works on doubly normalized latents
(`src/stdev/benchmark/lbh_h3_upscaler.py`).

## Findings

- H3 video latents: aligned source (time-center interpolation + bilinear) explains R2 0.51 of the target; temporal 2x
  alone 0.86, spatial 2x alone 0.56-0.59, almost independent of resolution (128-1024). Large per-channel residual means
  (mean centering required). The decoder is noise sensitive (relative latent noise 0.05 costs 3 dB, 0.1 costs 7.6 dB).
- Temporal path: one full 3D window attention layer (8x8 over all frames) every 4th block + bidirectional gated temporal
  conv in every block; local temporal attention / halo cross attention lose at equal time.
- Causality: true causality costs +0.4 patch_fid, +4 fvd, +12 motion_fvd; a +-2 latent band in the 3D attention also
  costs. Bidirectional.
- Windows / padding: border defects appear only on padded sides; random crop + replicate padding training fixes most
  of it at no in-distribution cost with 8x8 windows. 16x16 2D windows gain ~0.3 patch_fid but need twice the padding,
  and with the padding augmentation they lose.
- Tiny VAE: 100% tiny 15.98, 80% tiny / 20% full with a VAE condition 11.77, tiny for 80% of the time 10.40, for 50%
  +0.3-0.4 patch_fid (two runs). Full latents for the final half are needed.
- LR 1e-3...2.5e-3 equal; training sigma shift 2 hurts; low-frequency loss hurts; width 512 ties at equal time with 33%
  fewer steps. Sampler: steps / shift trade fvd (-15% at 50 / 1) against patch_fid (+7%); 20 / 1 = 30 / 2.

Recipe and open questions (long videos / chunked inference, padding-free partial windows, the color / low-frequency gap
vs pixel baselines, size and training length): end of `research/ar08_h3_video/log.md`.

Generalization (inference only, run_0016, 30 clips per setting; log section "Generalization check"): length
generalizes (73 / 107 output frames as good as 39, no drift towards the end); resolution does not (at 384 / 512 input
the gap to trilinear psnr grows from 1.3 to 1.9 / 2.4 dB and fine textures get blotchy at 1024 output); 128 input beats
trilinear (the H3 decoder is blocky at 8x8 tokens); 16:9 padded input has no visible border band. Multi-resolution
training is required for the pretrain.

Pretrain data checks (2026-12-04, log section "Pretrain data checks"): batched H3 video encoder
(`src/stdev/vaes/minimax_h3_video_fast_encoder.py`, tiles x 17-frame chunks per call, 5-frame tail, bf16, compiled)
encodes 512x39 at 0.77 clips/s on an RTX 5090, 3.1x the AR8 dataset encode (0.25), relative latent error 1.4%, decode
psnr unchanged. Chunk-aligned temporal latent crops are bit exact (encode whole clips once: 6 windows per 129-frame
clip); spatial latent crops are not (~17% latent difference, 1.5-2.8 dB worse decodes), so spatial augmentation must be
done in pixels before encoding. ~0.8 s encode per 512 training window, ~1.3 windows/s per encoder GPU.

Weights: local research checkpoints only (`outputs/research/ar08_h3_video/`), not uploaded.
