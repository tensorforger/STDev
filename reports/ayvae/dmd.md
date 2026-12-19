# Paired DMD refinement of one-step AyVAE students

2026-12-18 · Eight matched trials after [five-hour distillation](compact.md)

## Results

Double DMD gave the lowest patch FID for both models. Half DMD gave the lowest whole-image FID among the refinements. Keep the 102M parent available for global fidelity. No new inference operations are required. The teacher was the same for both models.

Axis v1 1k opaque RGB, 512→1024, Ay teacher decoder, Gaussian seed 0, one uniform Euler call. The first table uses null HFF. Parent weights are raw for 102.56M and EMA for 20.28M, matching initialization. The paired-only controls and DMD rows use EMA. DMD coefficients are relative to paired regression.

| Student | Trial | Patch FID ↓ | FID ↓ | PSNR ↑ | LR MSE × 10⁴ ↓ | Chroma ΔE00 ↓ |
|---|---|---:|---:|---:|---:|---:|
| 502M | RF EMA | 1.4533 | 1.0713 | 31.192 | 5.90 | 1.668 |
| 102M | Parent | 1.6786 | 1.3424 | 31.037 | 6.25 | 1.724 |
| 102M | Paired | 1.6618 | 1.3885 | 31.003 | 6.33 | 1.736 |
| 102M | Half | 1.5687 | 1.3545 | 31.002 | 6.34 | 1.736 |
| 102M | Equal | 1.5396 | 1.3605 | 30.990 | 6.37 | 1.739 |
| 102M | Double | 1.5188 | 1.3815 | 30.962 | 6.41 | 1.744 |
| 20M | Parent | 2.6747 | 2.2117 | 30.512 | 7.28 | 1.881 |
| 20M | Paired | 2.6781 | 2.2670 | 30.439 | 7.43 | 1.898 |
| 20M | Half | 2.4816 | 2.1841 | 30.459 | 7.38 | 1.894 |
| 20M | Equal | 2.4142 | 2.1951 | 30.440 | 7.40 | 1.898 |
| 20M | Double | 2.3611 | 2.2080 | 30.425 | 7.41 | 1.901 |

Raw null-HFF patch FID in paired, half, equal, double order was 1.6596, 1.5678, 1.5389, 1.5188 for 102M and 2.6789, 2.4823, 2.4157, 2.3603 for 20M. These small raw/EMA differences are single-seed observations. EMA with target HFF and CFG 1 yielded 1.6313, 1.5305, 1.4957, 1.4711 and 2.6915, 2.4905, 2.4182, 2.3583 respectively. Corresponding EMA parents scored 1.6422 and 2.6755. Target HFF requires the high-resolution reference. No native alpha evaluation or independent replicate was run.

With target HFF at CFG 1.5 the same four EMA trials scored 1.6525, 1.5510, 1.5158, 1.4916 for 102M and 2.7397, 2.5324, 2.4607, 2.3982 for 20M. EMA parents scored 1.6631 and 2.7225.

## Protocol

[Experiment script](../../scripts/pipelines/ayvae/dmd.py), following [AR11 trial 0053](../../research/ar11_ayvae/runs/run_0053.py). Each GPU runs one independent trial, with synchronized time, source order and noise, two examples per optimizer step, 1,703 updates and 3,406 presentations over 2,460.6 active seconds. Each updated model starts from the selected parent with fresh AdamW at 5e-5, 50 warmup updates, linear decay over the second half, gradient clipping at 1, EMA .97. The control performs only paired regression with the same coefficient and number of steps. The [cached RF set](rf.md) supplies six-call Edge EMA targets with matched conditions and Gaussian noise. Aligned crops cap each dimension at 1024 output pixels for memory. This differs from the rolling 80/20 mixture in the five-hour training.

The frozen reference and trainable synthetic score start from the continuous-time pretrain EMA step 165351. The reference uses null-HFF negatives for guided examples. The synthetic model adds the zero-initialized FLUX.2 guidance projection and learns the generated distribution from detached student outputs. One synthetic update per student update at 1e-4. The score time is uniform from .02 to .98. Normalize the detached direction by the mean absolute distance between the student sample and reference denoised estimate, across all 48 channels. Both generators use the same score noise. Real and synthetic velocity predictions are taken before updating the synthetic model. Expanded activation checkpointing kept peak reserved memory below 17 GiB after a smoke-test OOM. No student training loss was nonfinite.

## Artifacts

All eight dual inference snapshots have size-verified R2 copies at `checkpoints/ayvae_dmd_{100,20}_{paired,half,equal,double}_v1/final.safetensors`. The corresponding local runs are in `outputs/training/`, metrics in `outputs/analysis/`. These are inference weights, without the auxiliary networks or optimizer states. The [gallery script](../../scripts/analysis/ayvae_scaling/dmd_gallery.py) builds `outputs/analysis/ayvae_dmd_v1/index.html` from the existing null-HFF panels.
