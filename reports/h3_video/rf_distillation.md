# One-step H3 video distillation

2026-12-06. The one-step student and 30-step teacher both started from the raw H3 video pretrain checkpoint at step 105,670. One RTX 5090 generated pairs and a second trained the student for 30 minutes after a 10-minute prefill. Training finished at step 1,123 with 4,492 draws covering all three upscale modes, both lengths and 45 spatial sizes. The final checkpoint is in R2 under `h3_video_distill_1gpu_v1/checkpoint_000001123.pt`.

## AR8 square spatiotemporal benchmark

Both student weights used the teacher's `vk50k_1k_h3_video` manifest, 1,000 clean clips, 22 frames at 256×256 and 12 fps to 39 frames at 512×512 and 24 fps. The student used one forward, null HFF, guidance 1 and unit noise. The raw teacher used 30 Euler steps, shift 2, null HFF and unit noise. Motion FVD covers the 200 highest-motion ground-truth clips. Latency is batch-one p95 on an RTX 5090 and excludes VAE decoding. [Teacher and reference measurements](pretrain.md)

| Weights | Patch FID ↓ | FVD ↓ | Motion FVD ↓ | PSNR (dB) ↑ | Latency (ms) ↓ |
|---|---:|---:|---:|---:|---:|
| Student raw | 7.993 | 44.42 | 169.37 | 25.67 | 34.6 |
| Student EMA | 7.987 | 46.34 | 175.72 | 25.71 | 34.2 |
| Teacher raw | 6.617 | 29.50 | 125.10 | 25.71 | 1,060 |
| Trilinear | 13.81 | 96.90 | 317.50 | 26.53 | — |

Raw had the lower full-set and high-motion FVD. EMA had a 0.006 lower patch FID. The raw student was about 31× faster than the teacher on the measured latent upscaling operation.

## 2026-12-06 update — timestep-conditioned student

A second student loaded the raw teacher's parameters at step 105,670 and kept its timestep embedding trainable.
The same 30-step shift-2 teacher produced fixed-noise pairs on GPU 1. After a 600-second prefill of 113 pairs,
GPU 0 trained for 1,801.8 seconds (1,090 updates). The 4,360 draws covered all three upscale modes, 45 spatial
sizes, both lengths and all nine input variants. The observed noise-level counts were 2,151 at 1, 242 at 3/4,
380 at 2/3, 978 at 1/2, 359 at 1/3 and 250 at 1/4. Training used the straight line between each seeded noise
sample and the paired teacher endpoint. [Recipe and sampling commands](../../docs/pipelines/h3_video.md#timestep-conditioned-student-for-14-steps)

The two final raw evaluations used the same 1,000-clip square spatiotemporal AR8 manifest and motion subset as
the earlier rows, null HFF, guidance 1, unit noise and uniform Euler steps. Batch-one p95 measures latent sampling
on an RTX 5090 and excludes VAE decoding.

| Model | Steps | Patch FID ↓ | FVD ↓ | Motion FVD ↓ | Frame FID ↓ | PSNR (dB) ↑ | p95 (ms) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous one-step student, raw | 1 | 7.993 | 44.42 | 169.37 | 10.09 | 25.67 | 34.6 |
| Multistep student, raw | 2 | 7.492 | 38.45 | 152.55 | 9.63 | 25.71 | 69.3 |
| Multistep student, raw | 4 | 7.548 | 36.23 | 147.65 | 9.67 | 25.66 | 137.8 |
| Teacher, raw | 30 | 6.617 | 29.50 | 125.10 | 8.61 | 25.71 | 1,060 |

Four steps reduced FVD by 2.22 and high-motion FVD by 4.89 relative to two steps. Two steps gave a slightly lower
patch FID and took about half the sampling time. Both runs saved ten example videos.
The checkpoint is `s3://checkpoints/h3_video_multistep_distill_1gpu_v1/checkpoint_000001090.pt`.
Full metrics are under `outputs/training/h3_video_multistep_distill_1gpu_v1/evaluations/final_000001090/vk50k_1k_h3_video/raw/steps_{2,4}/`.
