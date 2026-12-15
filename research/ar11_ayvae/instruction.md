# AR11 · Steppe with AyVAE

The user specified this open-ended phase on 2026-12-15. Find the least expensive route
from a base Steppe generator to a family of fast upscalers and matched-resolution
translators into AyVAE. Account for all teacher sampling, student training and translator
updates. Track the [round log](log.md). Do not start production training here.

## Budget and scope

Four independent RTX 5090 runs per round, 1,800 training seconds each. Warm up before
the clock. Include online teacher queries in the budget. List offline work separately
and charge it to the recipe that needs it. Compare both incremental and cumulative
GPU time when reusing weights. No fixed round count. Continue exploring after the
initial questions. Production targets are roughly 500M, 100M and 20M parameters.
Here use a roughly 50M parent with scaled student sizes. Report actual active and
stored parameters and batch-one latency since the fixed input and output layers do
not scale with the number of blocks.

Single 1024² RGB target, no HFF, no input corruption. Use raw posterior means of
the production AyVAE RGB teacher (step 72,592), with bf16 inference. Both datasets
are opaque. The independent alpha branch has no training signal on this task.
These results do not establish native alpha quality, out-of-size behavior,
performance on generated inputs or scaling to a 500M production model.

## Data

Use the first 20,000 ordered HR photos from the pinned 4KLSDB train_x4 shards
0–31, center cropped and resized by the repository image helper. Keep the
[AR09 pairing protocol](../ar09_vae/steppe/README.md) with OpenCV bilinear 512²
sources. Translator inputs use the same 1024² RGB image as the target. Qwen uses
opaque RGBA. No 512² resize on either translator path.

| Code | Source | Shape per image |
|---|---|---|
| ay | 1024² AyVAE RGB raw | 32 × 128 × 128 |
| low | 512² AyVAE RGB raw | 32 × 64 × 64 |
| flux | 1024² FLUX.2 small decoder bundle, standard encoder | 32 × 128 × 128 |
| qwen | 1024² Qwen Image 2.1 official | 64 × 64 × 64 |

Training shards are FP16 NCHW NumPy arrays under
`data/training/ayvae_4klsdb_20k`. Axis means are FP32 under
`data/benchmarks/axis_v1_1k_ayvae`. For upscaling use the same per-channel
training HR center and deviation for both images and a bilinear latent base.
For translation use the source's own per-channel normalization and a 3×3
ridge regression on 256 positions per image from the first 4,096 training pairs,
with pixel shuffle for Qwen. All residual scales come from the full training set.
No validation data enter the fit.

## Reproduction on a fresh machine

Run at repository root with the credentials in [setup](../../docs/setup.md).
The data commands below are sequential by stage. Rank workers use separate GPUs.

```bash
bash scripts/setup/bootstrap.sh
source .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -I scripts/setup/download_models.py --group flux2 --group qwen_image_2_1 --name fid_inception
python -I scripts/pipelines/vae/export.py --restore
python -I scripts/pipelines/vae/export.py --restore --joint-run vae_wit_v1
python -I scripts/pipelines/vae/export.py --restore --joint-run vae_preview_v1 --decoder-only
python -I -c 'from stdev.storage.environment import load_env_file; load_env_file(); from huggingface_hub import snapshot_download; from stdev.paths import SOURCES_DIRECTORY; snapshot_download("refine-axis/axis-v1_1k",repo_type="dataset",local_dir=SOURCES_DIRECTORY/"axis-v1_1k")'
seq 0 7 | xargs -P8 -I@ python -I scripts/data/download_ar11.py --rank @
python -I scripts/data/download_ar11.py
python -I scripts/data/encode_ar11.py prepare
python -I scripts/data/audit_ar11.py
for code in ay flux qwen; do
    python -I scripts/data/encode_ar11.py "$code" --axis
    seq 0 3 | xargs -P4 -I@ env CUDA_VISIBLE_DEVICES=@ python -I scripts/data/encode_ar11.py "$code" --rank @ --world-size 4
done
for code in low flux qwen; do
    python -I scripts/data/calibrate_ar11.py "$code"
done
python -I scripts/setup/preflight.py --s3 --group flux2 --group qwen_image_2_1 --data \
    data/training/ayvae_4klsdb_20k/{low,flux,qwen}.safetensors data/benchmarks/axis_v1_1k_ayvae/manifest.json
for ref in oracle pixel_bicubic flux qwen; do
    python -I research/ar11_ayvae/benchmark.py --reference "$ref"
done
research/infra/start_round.sh ar11_ayvae 0000 0001 0002 0003 --smoke
research/infra/start_round.sh ar11_ayvae 0000 0001 0002 0003
```

## Evaluation

Use all 1,000 ordered Axis v1 photos with the repository image quality evaluator.
Main metric is patch FID over 16,000 non-overlapping native 256² tiles. Track FID,
PSNR, low-resolution MSE, downsampled CIEDE2000 and raw target latent error.
Use the same 512² low-resolution comparison also for translators as a color
diagnostic. Compare translator results to native same-size decoder references.
Treat Axis as a validation set. Replicate close results, report uncertainty and
count differences within training noise as ties.

Default raw model, 30 Euler steps, shift 2, temperature 1, seed 0 reset per
batch of eight, no HFF. Evaluate distilled models at their declared step count.
Compile the transformer blocks with static shapes and capture the velocity
call in a CUDA graph. Warm up and time batch-one inference separately from
VAE decoding. Measure
one-step and whole-trajectory wall time with CUDA synchronization, including one
source encoding per sample. Evaluate alternative samplers with
`python -I research/ar11_ayvae/benchmark.py research/ar11_ayvae/runs/run_0000.py --steps 2 --shift 1 --label two_uniform`.
Use a separate label for each diagnostic. Keep the canonical metrics intact.

### Reference scores · 2026-12-15

All 1,000 Axis v1 photos, bf16 VAE posterior means, raw RGB decoder outputs
clipped and rounded to bytes, no HFF or sampler. Bicubic uses decoded 512² Ay
means. The other three rows reconstruct 1024² directly. ΔE is measured after
downsampling the prediction to 512². See `outputs/benchmarks/axis_v1_1k_ayvae/`.

| Reference | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ |
|---|---:|---:|---:|---:|
| AyVAE high RGB oracle | 0.2945 | 0.1853 | 38.440 | 0.837 |
| Decoded Ay + pixel bicubic | 7.6734 | 0.9734 | 32.037 | 1.541 |
| FLUX.2 small native | 0.6808 | 0.7795 | 36.534 | 1.123 |
| Qwen Image 2.1 official native | 2.4406 | 0.5953 | 35.837 | 1.054 |

## Round rules

Follow the [phase protocol](../README.md). Each immutable run file implements
`Experiment` in [interface.py](interface.py) and imports only that interface and
standard or third-party packages. Smoke all runs before launch. The launcher
stores logs, checkpoints, TensorBoard loss, images and metrics in
`outputs/research/ar11_ayvae/run_NNNN`. Keep scratch outside the phase.
Freeze the data and evaluation after setup. Update the log after each round.

## Questions

1. Can one independently usable checkpoint cover 100%, 20% and 5% effort?
   Compare prefix sampling, shared intermediate supervision and structured
   width/depth choices with independent models.
2. Can pruning before or during training save time? Compare pruning and recovery
   with the same small model trained directly. Include the cost of the parent.
3. How many teacher evaluations are necessary for one or two steps? Compare RF,
   direct compact students, distribution matching and efficient alternatives
   with a common teacher. Check fidelity and diversity as well as texture.
4. How much of the upscaler can be reused for each translator? Test full tuning,
   input/output adaptation, transfer-aware pretraining and direct fast students.
5. For FLUX.2 compare 2×2 source packing to same-grid conditioning. Qwen keeps
   the 2× latent grid change. Keep the output image size matched in both cases.
6. Extend the most promising routes and test which downstream stages can be
   combined or omitted. Record a costed recipe with remaining production risks.
