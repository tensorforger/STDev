# Autoresearch 8: MiniMax-H3 video latent upscaler (256x256x22 -> 512x512x39)

Pretrain recipe for a Steppe upscaler on MiniMax-H3 **video** VAE latents: 2x spatial and 2x frame rate at once,
[24, 7, 16, 16] (256x256, 22 frames at 12 fps) -> [24, 12, 32, 32] (512x512, 39 frames at 24 fps). Continues from the
best configuration of the earlier phases (default recipe, `CONTEXT.md` section 3; AR2 video path; AR3 / AR4 / AR5
transformer package). Earlier phases are read-only references. Log: `research/ar08_h3_video/log.md`.

## Budget

- GPUs: 8 runs per round, one RTX 5090 (32 GB) each, `CUDA_VISIBLE_DEVICES` set by the launcher.
- Training time per run: 60 min measured inside the run (compile before the clock); launcher timeout 80 min
  (`phase.sh`). Benchmark ~30 min per run on the same GPU (the full H3 decode of 1000 clips dominates).
- Rounds: 4 rounds x 8 runs = 32 runs (user budget). If the seed questions are not answered after 4 rounds, the
  budget may be extended: the log then lists the open questions and the required checks.
- Model size: ~50-60M research size (width 384, depth 12) unless a question needs another size.

## Data

vk-50k (R2 bucket `vk-50k`, 1024x1024, 129 frames, 24 fps). Fixed random selection (seed 8): 1000 benchmark clips,
5000 other training clips, one 43-frame window per clip. Target = frames 0..38 (24 fps) at 512, input = frames 0, 2,
..., 42 (12 fps) at 256 (cv2 INTER_AREA from 1024): output frame k is at input time k / 2 (exact 2x frame rate). The input
has 4 extra frames at the end (H3 needs T = 5 + 17n). vk-50k has no source-video ids, so a benchmark clip and a training
clip can come from the same source video (up to 200 clips per source video): the benchmark is in-distribution and
optimistic, so compare runs against each other, not against other datasets.

`data/training/h3video_vk50k_5k/<clip>.safetensors` (fp16, normalized latents):

| Key | Shape | Content |
|---|---|---|
| `full_256_22` | [24, 7, 16, 16] | input, full H3 VAE (`models/MiniMax-H3/vae`, encoder fp32, released tiling, posterior mode) |
| `full_512_39` | [24, 12, 32, 32] | target, full VAE |
| `tiny_256_22`, `tiny_512_39` | same | tiny VAE `taeh3` (same normalized latent space, approximate: relative MSE to full 6-8%) |
| `hff_512_39` | [1] | Immerkaer hff of the target clip (unused by default) |

Built by `torchrun --standalone --nproc_per_node=8 scripts/data/encode_h3_video_datasets.py` (~65 min).

## Benchmark

`research/ar08_h3_video/benchmark.py` (phase-local; `phase.sh` hooks). Sets: `data/benchmarks/vk50k_1k_h3_video`
(1000 clips: the training keys + `full_256_39`, `tiny_256_39`, ground truth pixels [39, 512, 512, 3] uint8) and
`data/benchmarks/vk50k_200_h3_video_offsize` (first 200 clips, center crop 1024x704 -> 208x144 input / 416x288
target, latents 13x9 -> 26x18: not divisible by 8 / 16 token windows). Every prediction is decoded with the full H3
video VAE (bf16, released tiling) and compared with the ground truth pixels; the first 10 clips are saved as mp4.

Main metrics: **patch_fid** (frames, native 256 px tiles) and **fvd** (StyleGAN-V I3D, 39-frame clips at 224) — FVD and
the motion subset are co-primary for the temporal and causality questions. Secondary: fid (frames), psnr, low_res_mse
(x1e4, prediction and ground truth reduced to the input grid: frames 0, 2, ..., 38, bilinear 2x down), chroma ΔE00 (same
grid), temporal_mse (x1e4, frame differences), latent_mse (vs `full_512_39`), motion_psnr / motion_temporal_mse /
motion_fvd (200 clips with the largest ground truth frame differences), offsize_psnr / offsize_border_excess_* (MAE of the
outer 32 px bands minus the interior, 0...255 scale) / offsize_latent_mse, latency_ms_p95 (compiled single forward, batch
1), end_to_end_latency_ms_p95 (all sampling steps, no decode), peak_vram_mb (eager `upscale`, weights included).

References (`python research/ar08_h3_video/benchmark.py --reference <name>`, results in
`outputs/benchmarks/vk50k_1k_h3_video/reference_<name>/`):

| Reference | What |
|---|---|
| `oracle` | decode of the encoded 512x39 target |
| `oracle_tiny_latents` | full decoder on the tiny VAE latents of the target (tiny latent quality) |
| `bilinear_39` | decode 256x39, bilinear 2x in pixels (spatial only, gets all 39 frames) |
| `trilinear_22` | decode 256x22, linear in time (frame k at input time k / 2) + bilinear 2x in pixels |
| `lbh_39` | `LBH-123-AI/Minimax_h3_latent_Upscaler` 2D conv v1, tier 1, on the 256x39 latents (spatial only; note: it works on doubly normalized latents, `src/stdev/benchmark/lbh_h3_upscaler.py`) |

Numbers: see the log ("Round 0").

## Rules

- One self-contained run file per run: `research/ar08_h3_video/runs/run_<ID>.py` implementing `Upscaler` from
  `interface.py`; imports only `interface` and third-party packages. Previous run files are read-only.
- Checkpoints -> `outputs/research/ar08_h3_video/run_<ID>/checkpoints/`, tensorboard `train/loss` -> `.../tensorboard/`.
- Launch: `research/infra/start_round.sh ar08_h3_video 0001 0002 ...` (`--smoke` first), in the background; wait for
  the exit notification, do not poll.
- Do not modify the benchmark, infrastructure or datasets during the phase. Scratch work: `dev/ar08_h3_video/`.
- Differences below the measured seed noise are ties.

## Key questions (seed directions from the user)

1. **VAE properties**: are H3 video latents smooth or noisy; how does the residual std change with scale (resolution,
   spatial vs temporal vs both); how robust is the decoder to latent noise? (dev analysis, no training rounds; drives
   the parameterization and the residual table).
2. **Temporal path**: the Wan 2.1 model struggled with fast motion in temporal upscaling, likely because the temporal
   convolution is too local (a position in frame A sees a small area of frame A-1). Candidates: window cross attention
   (Q from frame A, KV from A-1 or A-1..A-n), full spatiotemporal 3D window attention (causal or not), 2D window
   transformer + some 3D layers. Judged on fvd, motion_* and temporal_mse.
3. **Causality**: the H3 decoder is not causal, so true causality gives no streaming; temporal locality still helps
   tiled inference (VRAM; ComfyUI-Steppe streams frame chunks with a carried causal state). Does true causality hurt? If
   yes, keep only bidirectional locality (bounded receptive field for chunked inference with halos).
4. **Window padding / divisibility**: can the model avoid padding (border defect at non-window-aligned sizes) and handle
   other resolutions better? Judged on the off-size set (border excess, psnr, latent_mse).
5. **Window sizes**: never tested (always 8x8).
6. **Tiny VAE**: (a) 100% tiny latents, (b) 80% tiny / 20% full with a VAE-type condition (full at inference),
   (c) curriculum: tiny for the first 80% of the time, full for the last 20%. Benchmark always on full latents.

Final deliverable: a "RECOMMENDED PRETRAIN RECIPE" section at the end of the log (architecture, size, temporal path,
causality, window handling, data / VAE, schedule, sampler), and the open questions if the budget ran out.
