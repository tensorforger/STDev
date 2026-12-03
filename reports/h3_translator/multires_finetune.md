# H3 -> FLUX.2 translator: multi-resolution fine-tune (8x RTX 5090, 2026-11-30)

Fine-tune of `h3_translator_v1` (raw weights, step 50,590) with the pretrain data and recipe
(`reports/h3_translator/pretrain.md`), but every target has a random resolution and aspect ratio up to 4 MP. This follows
the glitch findings of section 25 of CONTEXT.md: `h3_ft_resolutions` was the only fine-tune that removed the colour
glitches. Next step: distil the 1-step student again from this teacher.

Run:
```
python scripts/pipelines/h3_translator/pretrain.py --run-name h3_translator_v1_multires --data-run-name h3_multires_data --multires \
    --init-checkpoint outputs/training/base/checkpoint_000050590.pt --learning-rate 3e-4 --accumulation 3 \
    --decay-start-hours 1.2 --decay-hours 0.8
```
Init checkpoint: R2 `checkpoints/h3_translator_v1/checkpoint_000050590.pt`. VAEs and Axis come from HF
(`black-forest-labs/FLUX.2-klein-4B` vae, `black-forest-labs/FLUX.2-small-decoder`, `MiniMaxAI/MiniMax-H3-Image`
vae_diffusers, `refine-axis/axis-v1_1k`). The R2 `stored-models` bucket holds only the Wan VAEs.

## Changes compared with the pretrain (code: `--multires` in `h3_pretrain/{config,corruption,producer,trainer}.py`, launcher)

- **Same as the pretrain:** online ReLAION : 4KLSDB = 1 : 1 by sample count, the same input corruption of the H3
  encoder input (20%), Immerkaer hff with 10% dropout, residual flow over the linear base, training sigma shift 2, AdamW
  (0.9, 0.95), wd 0.05, clip 1, bf16, EMA 0.9999, warmup 15k units, 6 training GPUs + 2 encoder GPUs, rolling 200 GB
  cache, the 30-image visual benchmark every 30 min (1024 squares, comparable to the pretrain table).
- **Target size:** area log-uniform in 512^2 to 2048^2 px (0.26 to 4.19 MP). Aspect ratio: with 50% probability the source
  image aspect times U[0.8, 1.25] (near whole images), otherwise log-uniform in [1/4, 4]. Sides are clamped to
  [512, 4096], are multiples of 64 px, and never exceed the source image (no upsampling: the target shrinks to fit). The
  crop has the target aspect, scaled to 50-100% of the largest such rectangle (skewed towards 100%), and is resized with
  INTER_AREA. Both encoders see the whole target at its training resolution.
- **Area classes:** 8 equal log-area classes (`AREA_CLASSES`, ratio 1.41 each). Every sample is its own cache shard in
  its class directory. All ranks train on the same class in a micro-step, with batch 1 per rank and per micro-step, so
  per-rank work differs by at most about 1.4x. Gradient checkpointing per class: 0 blocks up to 1.5 MP, 4 up to 2.1, 9 up to
  3.0, 12 up to 4.2 MP (peak 22 GB).
- **Compile:** the transformer blocks and the source encoder are compiled with `dynamic=True`: one shape-agnostic graph,
  no recompiles over shapes. Measured on one GPU, forward + backward: 8.7 MP/s without checkpointing (eager 5.8),
  6.5 MP/s with all blocks checkpointed (eager 4.4). Activation memory is ~12 GB/MP uncheckpointed (eager 16). The FLUX.2
  encoder in the producer runs eager, and cudnn benchmark is off. The H3 tiles of up to 4 images (at most 6 MP) share
  compiled encoder calls (`BatchedTileH3Encoder.encode_images`).
- **Loss weighting:** token-weighted mean over the global batch (micro-step weight = tokens / global tokens, synchronized
  once per step). For the fixed pretrain buckets this equals the old per-micro-step mean.
- **Schedule:** LR 3e-4, half the pretrain peak. This is the sqrt batch scaling of the successful 30 min
  `h3_ft_resolutions` run (1e-4 at ~2 units per step). Fixed accumulation 3, about 24 units per step on average, as in
  the pretrain's final batch. Constant LR until 1.2 h, then an automatic linear decay to zero over 0.8 h (2.0 h of
  training). A `control/decay` file still overrides this.

## Measured before the launch

- Producer (2 encoder GPUs): 11.5-13.5 samples/s, ~16 MP/s. Class counts after 3.2k samples, area_0..7:
  433 / 472 / 481 / 475 / 396 / 380 / 279 / 237. Many ReLAION sources are smaller than 4 MP, so the largest classes get
  ~half as many samples and are reused more.
- Trainer smoke test (2 GPUs, 100 steps): 11-12 units/s (~6 units/s per GPU), start loss 0.60 (pretrain end 0.54 on the
  1024 mix), peak 22 GB.

## Run `h3_translator_v1_multires`

Started 2026-11-30. After warmup: 33-36 units/s on 6 GPUs, peak 22 GB. Producer 13.3 samples/s (~16 units/s),
so the expected mean reuse is ~2.2, the same as the pretrain. Loss 0.55-0.58 at 0.06 h.

Finished after 2.0 h of training (step 10,410, ~250k units, ~185k samples). There was no crash or restart, and the wall time was
~2.2 h including the startup. The automatic decay started at 1.2 h. The final checkpoint is local and on R2:
`checkpoints/h3_translator_v1_multires/checkpoint_000010410.pt` (and 10,403, the 2.0 h periodic upload). Convert it with
`python scripts/storage/export_checkpoint.py --run h3_translator_v1_multires --weights raw`.

## Results

Visual benchmark (30 Axis 1024 squares, 30 steps / shift 2, ground truth hff, FLUX.2 small decoder; same set as the
pretrain table):

| hours | step | raw psnr | raw chroma dE00 | raw lowpass dE00 | raw mean Lab shift | raw latent_mse | EMA psnr | EMA lowpass dE00 |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 2.6k | 31.13 | 2.184 | 0.999 | 0.846 | 0.334 | 31.35 | 0.845 |
| 1.0 | 5.2k | 31.10 | 2.177 | 1.019 | 0.929 | 0.328 | 31.36 | 0.844 |
| 1.5 (decay from 1.2) | 7.8k | 31.09 | 2.117 | 0.902 | 0.701 | 0.323 | 31.38 | 0.845 |
| **2.0 final** | 10.4k | **31.40** | **2.043** | **0.825** | **0.589** | **0.314** | 31.42 | 0.825 |
| base `h3_translator_v1` | 50.6k | 31.50 | 2.003 | 0.768 | 0.510 | 0.311 | 31.46 | 0.792 |
| H3 native decoder | - | 31.00 | 2.106 | 0.768 | 0.443 | - | - | - |

- On 1024 squares (the base model's training distribution), the fine-tune is slightly below the base: -0.10 dB PSNR,
  latent_mse +1%, and lowpass dE00 / mean Lab shift slightly worse. It still beats the H3 decoder on PSNR and chroma
  dE00. As in the pretrain, the constant-LR phase degraded the colour metrics and the decay recovered most of it.
- This benchmark does not cover the target of the run (glitches at large and non-square resolutions). It still needs the
  glitch check (`reports/h3_translator/finetune_glitch_check.md`), and ideally a full Axis 1k benchmark plus a 4 MP set.
- Raw ≈ EMA at the end.


### Visual check by the user (ComfyUI, 2026-11-30)

- The 0.5 h checkpoint (step 2,629) already showed no visible glitches.
- Final checkpoint: ~20 generated images at different aspect ratios and 1-8 MP showed no glitches at all. A side by side
  comparison with `h3_translator_v1` showed that every known glitch spot is clean. The run generalizes past its 4 MP
  training maximum.
- The glitch areas of the base checkpoint correlate strongly with similar anomalies of the P-H3-Image VAE decode. In the
  VAE decode they are much blurrier and mostly invisible. The fine-tune shows no visible anomaly in these areas.
  Hypothesis: the H3 decoder and the base translator suffer from the same high resolution decoding issue (an off-manifold
  region of the H3 latent at high resolution). The base translator turned that region into a sharp wrong colour; the
  multi-resolution training removed it.

### Full benchmark (autoresearch_6 set, 1000 Axis-V1 1024 crops, 30 steps / shift 2, final checkpoint)

`python scripts/pipelines/h3_translator/full_benchmark.py --checkpoint outputs/training/h3_translator_v1_multires/checkpoints/checkpoint_000010410.pt
--settings raw_null raw_truth ema_null`. The set was rebuilt with the unchanged builder
(`dev/h3_multires/build_axis_benchmark.py`); the reference rows reproduce the earlier values exactly. TAEF2:
`hf download madebyollin/taef2 taef2.safetensors --local-dir models/taef2`. Results:
`outputs/research/ar06_h3_translator/h3_translator_v1_multires_10410_*`.

| row | patch_fid | fid | psnr | low_res_mse | chroma dE00 | TAEF2 patch_fid / fid | latent_mse |
|---|---|---|---|---|---|---|---|
| H3 native decoder (tiled) | 2.47 | 4.37 | 29.78 | 1.03e-3 | 2.29 | - | - |
| FLUX.2 small decoder oracle | 0.68 | 0.78 | 36.53 | 1.05e-4 | 1.12 | - | 0 |
| base `h3_translator_v1`, raw, null hff | 1.565 | 2.916 | 30.34 | 9.51e-4 | 2.133 | 2.918 / 5.000 | 0.3138 |
| base, raw, ground truth hff | 1.541 | 2.899 | 30.34 | 9.51e-4 | 2.134 | 2.901 / 4.981 | 0.3129 |
| **multires, raw, null hff** | **1.643** | **3.017** | **30.28** | 9.64e-4 | **2.164** | 2.978 / 5.087 | 0.3173 |
| multires, raw, ground truth hff | 1.558 | 2.967 | 30.28 | 9.62e-4 | 2.160 | 2.923 / 5.022 | 0.3160 |
| multires, EMA, null hff | 1.619 | 3.000 | 30.28 | 9.60e-4 | 2.163 | 2.971 / 5.061 | 0.3181 |

- On 1024 squares the fine-tune is slightly behind the base: patch_fid +5% (1.64 vs 1.57), fid +3%, PSNR -0.06 dB,
  chroma dE00 +0.03, latent_mse +1%. That is within ~1-2x the single-evaluation patch_fid noise (~0.1). It still beats the
  native H3 decoder on every quality metric (patch_fid -33%, fid -31%, PSNR +0.50 dB).
- Ground truth hff now matters more (-0.085 patch_fid vs -0.02 for the base). EMA is slightly better than raw with
  null hff (1.62 vs 1.64).
- The cost is small compared with the gain the 1024 benchmark cannot see: no visible glitches at 1-8 MP and any
  aspect ratio. A longer decay, or a mix that keeps more 1024 samples, might close the gap. It is not needed for the glitch
  fix.

## 1-step distillation from the multi-resolution teacher (`h3_distill_multires`)

```
python scripts/pipelines/h3_translator/distill.py --run-name h3_distill_multires --multires --training-minutes 30 --decay-fraction 1.0 --warmup-steps 50
```
This is the v1 recipe (`reports/h3_translator/pretrain.md`) with these changes (`--multires` in `h3_distill/{config,pairs,trainer}.py`, launcher):
- Teacher and student init: the **EMA** weights of `h3_translator_v1_multires` step 10,410 (30 steps, shift 2). The
  student is exactly the teacher at init (zero-initialized guidance embedding).
- Inputs: the multi-resolution fine-tune cache (`h3_multires_data`, ~105k samples with the same resolution / aspect
  distribution and input corruption). The 8 area classes are drawn in equal shares by deficit. One pair per shard, generated online
  with batch 1 per sample (shape-agnostic compiled teacher), using the same hff / CFG condition draws as v1.
- Student: batch 1 per micro-step, 6 micro-steps per step (~8 units, v1: 4 x 2 @1024), a token-weighted loss, gradient
  checkpointing per area class, and shape-agnostic compile.
- Schedule: 30 min of training, 50 warmup steps, then a linear decay to zero over the whole run (`--decay-fraction 1.0`).
  LR 3e-4, EMA 0.995, as in v1. Pair warmup: 800 pairs before the trainer starts.
- Measured in the smoke test: the generator makes ~0.35 pairs/s per GPU (~0.5 MP/s; 30 steps, ~45% CFG-doubled batch), so
  ~2.5 pairs/s on 7 GPUs. The trainer does ~5 samples/s, so the expected reuse is ~2 (v1: 1.38).
- Evaluation is unchanged: 1 step on Axis 1k (1024 squares), every 5 min snapshot plus the final variants.
- Run: 1,376 steps, 6,096 pairs produced. Final checkpoint on R2: `checkpoints/h3_distill_multires/checkpoint_001376.pt`
  (`H3StudentTransformer`, raw + EMA).
- User visual check (ComfyUI): **no glitches in the 1-step student either**.
- The launcher's first evaluation failed because the evaluation built the student skeleton from the v1 teacher path.
  `--multires` was added to the evaluation and `--evaluate-only` to the launcher, and the evaluation was rerun:
  `python scripts/pipelines/h3_translator/distill.py --run-name h3_distill_multires --multires --evaluate-only`.

### 1-step benchmark (Axis 1k, 1024 squares, FLUX.2 small decoder, fixed noise seed per image, null hff unless noted)

| evaluation | minutes | patch_fid | fid | psnr | low_res_mse 1e-4 | chroma dE00 | TAEF2 patch_fid / fid | latent_mse |
|---|---|---|---|---|---|---|---|---|
| init (teacher EMA, 1 step) | 0 | 7.31 | 4.71 | 31.11 | 7.20 | 1.995 | - | 0.180 |
| raw | 5 | 1.93 | 3.63 | 29.81 | 10.45 | 2.461 | - | 0.327 |
| raw | 10 | 1.73 | 3.34 | 30.06 | 9.90 | 2.225 | - | 0.330 |
| raw | 15 | 2.08 | 3.60 | 30.13 | 9.57 | 2.222 | - | 0.316 |
| raw | 20 | 1.82 | 3.23 | 30.17 | 9.67 | 2.229 | - | 0.322 |
| raw | 25 | 1.74 | 3.27 | 30.17 | 9.75 | 2.202 | - | 0.322 |
| **raw, final** | 30 | **1.698** | **3.193** | **30.24** | 9.60 | **2.174** | 3.061 / 5.161 | 0.321 |
| EMA, final | 30 | 1.720 | 3.201 | 30.25 | 9.55 | 2.168 | - | 0.320 |
| raw, final, ground truth hff | 30 | 1.616 | 3.141 | 30.25 | 9.68 | 2.176 | - | 0.322 |
| raw, final, ground truth hff, cfg 2 | 30 | 1.667 | 3.183 | 30.28 | 9.54 | 2.167 | - | 0.319 |
| teacher (multires EMA, 30 steps, null hff) | | 1.619 | 3.000 | 30.28 | 9.60 | 2.163 | 2.971 / 5.061 | 0.318 |
| v1 student (raw, final) | 25 | 1.665 | 3.171 | 30.32 | 9.49 | 2.141 | 3.058 / 5.172 | 0.319 |
| H3 native decoder | | 2.47 | 4.37 | 29.78 | 10.3 | 2.29 | - | - |

- The distillation costs +5% patch_fid / +6% fid against its teacher (v1: +6% / +9%). PSNR and ΔE00 are within 0.04 / 0.01
  of the teacher.
- Against the v1 student on 1024 squares: patch_fid +0.03 and fid +0.02, which is within single-evaluation noise (snapshot to
  snapshot spread 1.7-2.1). PSNR is -0.08 dB and ΔE00 +0.03, inherited from the teacher's small 1024 cost. It still
  beats the native H3 decoder on every quality metric (patch_fid -31%, fid -27%, PSNR +0.46 dB).
- No glitches at high resolution (user check). This student replaces v1. Raw is slightly better than EMA; ground truth hff
  helps (-0.08).
