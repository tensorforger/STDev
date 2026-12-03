# H3 -> FLUX.2 translator: four orthogonal 30 min fine-tunes for the glitch check (2026-11-30)

Rough experiment: one change per run, each run 30 min on one RTX 5090, eager (no compile), all 18 blocks gradient
checkpointed, started from `h3_translator_v1` raw weights (step 50,590). Meant for visual inspection of the known
glitch spots in ComfyUI, not for metrics. Code: `src/stdev/pipelines/h3_translator/pretrain/finetune.py`
(`CUDA_VISIBLE_DEVICES=0 python -m stdev.pipelines.h3_translator.pretrain.finetune --variant <variant> --run-name <run>`).

Common regime (pretrain without compile): residual flow, training sigma shift 2, Immerkaer hff of the target with 10%
dropout, AdamW (0.9, 0.95), wd 0.05, clip 1, bf16, warmup, constant LR, linear decay to zero over the last 30%.
Data for 1 / 3 / 4: the autoresearch_7 cache (20k 4KLSDB 1024 center crops, clean H3 input, batch 4); compared with the
pretrain: no ReLAION, no input corruption, no 512 bucket.

| R2 run (`s3://checkpoints/<run>/`) | variant | change | LR / warmup | steps / samples | final train loss |
|---|---|---|---|---|---|
| `h3_ft_mlp_base` | 1 | residual over a non-linear base: autoresearch_7 linear fit + frozen 0.7M conv MLP (run_0003, 3x3 receptive field, R2 0.57 vs 0.36), its residual statistics | 1e-4 / 200 | 1,616 / 6.5k | 0.83 (start 1.24) |
| `h3_ft_resolutions` | 2 | online data: 1,884 full resolution 4KLSDB photos (files 203-205, 5936x3952), whole image resized (no crop) to 0.6-4.2 MP, aspect x U[0.8, 1.25], sides multiples of 64; H3 bf16 batched tiles + FLUX.2 encoded on the training GPU; batch 1 | 1e-4 / 200 | 2,205 / 2.2k images | 0.68 |
| `h3_ft_input_noise` | 3 | Gaussian noise on the H3 input latents (50% of samples, std U[0, 0.15] normalized); base sees the noisy input, target clean | 1e-4 / 200 | 1,611 / 6.4k | 0.68 |
| `h3_ft_random_init` | 4 | all parameters freshly initialized (linear base / residual buffers kept), same data as 3 without noise | 4e-4 / 1000 | 1,617 / 6.5k | 0.86 (start 1.99) |

Sanity check (`dev/autoresearch_7/finetune_sanity.py`: converted with `scripts/storage/export_checkpoint.py`'s `convert`,
rebuilt like the dev ComfyUI node, first 32 Axis images, 30 steps / shift 2 / null hff, FLUX.2 small decoder):

| model | latent MSE | PSNR |
|---|---|---|
| base `h3_translator_v1` | 0.349 | 28.93 |
| `h3_ft_input_noise` | 0.353 | 28.84 |
| `h3_ft_resolutions` | 0.357 | 28.82 |
| `h3_ft_mlp_base` | 0.364 | 28.52 |
| `h3_ft_random_init` | 0.605 | 26.44 |

All fine-tunes are slightly below the base on Axis 1024 (short training on a narrower data mix); random init is far
behind, as expected after 30 min.

Notes:
- Download: `python scripts/storage/export_checkpoint.py --run h3_ft_mlp_base h3_ft_resolutions h3_ft_input_noise h3_ft_random_init --weights raw`
  (the `ema` entries equal the raw weights; there is no EMA in these runs).
- `h3_ft_mlp_base` adds `base_mlp_hidden: 512` to the model config (`ModelConfig.base_mlp_hidden`, `LinearBase` with
  the frozen MLP under `linear_base.network.*`). The STDev dev nodes load it; the released ComfyUI-Steppe package does
  not know this field.
- There is no "plain fine-tune" control (same data and schedule, no change), so a visual change in 1 / 3 can also come
  from the fine-tune itself (4KLSDB-only 1024 data, short decay). Variant 2's data are full photos at 0.6-4.2 MP,
  the content scale where the glitches appear.
