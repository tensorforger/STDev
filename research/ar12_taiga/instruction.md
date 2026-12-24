# AR12 · Taiga image decoders

The owner specified this open-ended phase on 2026-12-23. Develop a reusable recipe on
two different frozen image encoders, MiniMax-H3-Image and FLUX.2. Keep their original
clean posterior means. Train only the decode path. Check transfer by running paired
experiments, keeping distinct weights per source. Follow the [log](log.md).

## Budget and objectives

Eight RTX 5090 GPUs, 32 GiB each, from 2026-12-23 13:22 to 2026-12-24 13:22 UTC.
The deadline includes setup, validation, exports and analysis. Vary the training
clocks and number of rounds. Warm up before timing and account for ancestors.
The three efforts can be independent models, as in AyVAE.

* **High** minimizes patch FID. Record whole-image FID, PSNR, tone and texture diagnostics.
* **Medium** aims to strictly improve both patch FID and synchronized batch-one latency
  over the corresponding full stock decoder. Also compare to BFL small and the faster
  alternatives.
* **Low** minimizes latency while keeping patch FID below 5.
* Support memory-bounded tiled inference on large frames. Global information is allowed.
  Do not assume local-only decoding can invert FLUX.2. Measure tile consistency and VRAM.
* Use clean means throughout. Use mixed sizes and a mixture of sources for long candidate
  training. No Axis training, including fitting statistics, labels or normalizers.

## Data

Canonical AR11 1024² RGB preparation. Cache the outputs of the native encoders in
`data/benchmarks/axis_v1_1k_taiga` once, in FP32 wrapper coordinates. The H3 encoder
uses released tiled geometry and its native FP32 path. FLUX.2 uses the full Klein 4B
VAE in BF16. H3 shape 24 × 64 × 64. FLUX.2 shape 32 × 128 × 128. Cache 20,000
4KLSDB training candidates (pinned shards 0–31) at 1024², with the same normalization
and FP16 storage, in `data/training/taiga_4klsdb_20k`. Decode training crops only
after encoding the entire image. The H3 training pass uses the batched, single-frame
native convolution path in FP32. Screen exact and near matches against both orientations
of Axis. Keep the separate multiresolution mix fixed across comparable runs.

## Benchmark

[Evaluation](benchmark.py) and [decoder adapters](references.py) share Axis v1 1k,
1,000 1024² RGB images, 16,000 non-overlapping 256² patches, no HFF, seed 917.
Use the repository's TorchMetrics Inception and cache the target statistics once.
Round RGB predictions to bytes for patch FID, whole-image FID and mean per-image PSNR.
Also record MAE, mean absolute channel bias per image in RGB levels, and horizontal
gradient RMS relative to the target. Each quality batch has eight images and can
be split internally to bound VRAM. Use the full set for every reported score.
Treat Axis as validation used repeatedly for model selection.

Timing is median synchronized wall time on a dedicated RTX 5090, one image per call,
six warmups then 31 different examples. Start at normalized FP32 CUDA latents and
include any noise, packing, translation, stitching and decode to floating RGB.
Exclude the encoder, weight loading, host transfer, metrics and byte rounding.
Also save individual timings, p95, loaded allocation and incremental peak allocated
CUDA memory. No extrapolation from batched throughput. Compare finalists again
on the same GPU. Keep all measurements, including dominated methods.

## Reproduction

From the repository root, follow [setup](../../docs/setup.md) and use isolated Python.
The local [weight registry](../../src/stdev/weights.py) includes the AR12 sources.
The mixed datasets, reference list and selected models are documented with the results.

```bash
bash scripts/setup/bootstrap.sh h3
source .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=60
export TORCH_HOME="$PWD/models/torch" PYTORCH_ALLOC_CONF=expandable_segments:True
python -I scripts/setup/download_models.py --group ar12 --name taeh3 fid_inception vgg16 alexnet dinov2_small
python -I scripts/pipelines/vae/export.py --restore
python -I scripts/pipelines/vae/export.py --restore --joint-run vae_wit_v1
python -I scripts/pipelines/vae/export.py --restore --joint-run vae_preview_v1 --decoder-only
python -I -c 'from stdev.storage.environment import load_env_file; load_env_file(); from huggingface_hub import snapshot_download; from stdev.paths import SOURCES_DIRECTORY; snapshot_download("refine-axis/axis-v1_1k",repo_type="dataset",revision="0bf9a8ad55b64624b277c07bac710c4d0476fb7f",allow_patterns=["*.jpg"],local_dir=SOURCES_DIRECTORY/"axis-v1_1k")'
python -I scripts/data/encode_ar11.py prepare
python -I scripts/data/encode_ar12.py prepare
python -I scripts/data/encode_ar12.py h3 --axis
python -I scripts/data/encode_ar12.py flux --axis
python -I research/ar12_taiga/benchmark.py --prepare
seq 0 7 | xargs -P8 -I@ python -I scripts/data/download_ar11.py --rank @
python -I scripts/data/download_ar11.py
python -I scripts/data/audit_ar11.py
for source in h3 flux; do
    seq 0 7 | xargs -P8 -I@ env CUDA_VISIBLE_DEVICES=@ python -I scripts/data/encode_ar12.py "$source" --rank @ --world-size 8
done
python -I scripts/setup/preflight.py --group h3 --group ar12 --s3 --data data/benchmarks/axis_v1_1k_taiga/{flux,h3}.npy data/training/rgb_4klsdb_20k/audit.json
python -I research/ar12_taiga/benchmark.py --reference h3_stock flux_stock
```

## Experiment rules

Use four-digit run IDs, named parents and short controlled comparisons. Keep per-run code
immutable after use. Write outputs below `outputs/research/ar12_taiga/run_NNNN`.
Smoke every group with the shared launcher, then run in the background. Save full
scores to `benchmark/metrics.json`. Record failures, ties and untested hypotheses.
Keep reference rows under `outputs/benchmarks/axis_v1_1k_taiga`.

## Key questions

1. Which native, third-party and Steppe routes define the starting frontier?
2. How much global context is needed at each stride? Can a compact low-resolution
   path carry it through a tiled renderer without tone drift?
3. Which combination of perceptual, texture and distributional losses works for
   both encoders? What happens to fidelity?
4. When does teacher supervision beat original RGB? Does transfer from a larger
   model repay the extra training cost?
5. Which small renderer gives the lowest latency below 5? Which choices remain
   effective after mixed-resolution training?

## Reference replay

The [inventory](references.md) includes the public model pages and sampling
choices. For the three in-house controls retrieve the original final checkpoint
files. Keep each GPU exclusive during timing. The commands below run serially
on one GPU, and groups can also run on different physical GPUs.

```bash
python -I - <<'PY'
from stdev.paths import TRAINING_RUNS_DIRECTORY
from stdev.storage.environment import load_env_file
from stdev.storage.checkpoints import download_checkpoint
load_env_file()
for kind in ("quality", "rf", "20"):
    name = "ayvae_flux_v1_" + kind
    download_checkpoint(name, "final.safetensors", TRAINING_RUNS_DIRECTORY / name / "final.safetensors")
PY
benchmark=research/ar12_taiga/benchmark.py
python -I "$benchmark" --reference h3_ostris h3_pruna h3_taeh3 h3_kijai h3_mamad h3_500k h3_dully
python -I "$benchmark" --reference flux_small flux_taef2 flux_fal flux_academia flux_anime flux_hdr flux_colorfix
python -I "$benchmark" --reference flux_mossfet flux_mossfet_v2 flux_mossfet_pruned
python -I "$benchmark" --reference flux_moss_sft
python -I "$benchmark" --reference flux_capacitor flux_capacitor_{2,4,8}
python -I "$benchmark" --reference {h3,flux}_ay_{base,1step}_{high,medium,low}
python -I "$benchmark" --reference flux_ay_{two,20}_{high,medium} flux_ay_{rf,quality}_high
python -I "$benchmark" --reference h3_flux_{30,4,1}_small h3_flux_1_{stock,taef2}
python -I scripts/analysis/ar12_taiga/validate_tiles.py
```

## Training and viewer

```bash
python -I scripts/data/encode_ar12.py validate
research/infra/start_round.sh ar12_taiga 0000 --smoke
research/infra/start_round.sh ar12_taiga {0000..0007} --smoke
research/infra/start_round.sh ar12_taiga {0000..0007}
python -I scripts/analysis/ar12_taiga/viewer.py
```

Run the full launcher in a background terminal with an exit and error watcher.
The offline viewer is written to `outputs/analysis/ar12_taiga/taiga.html` after
each complete benchmark. The checked-in score archive and status file are enough
to regenerate it on another machine. Keep different repetitions under unique
`--repeat` keys. Use the `--checkpoint` flag for an additional EMA or intermediate
measurement. Only whole-set measurements enter the dashboard.

## Mixed source preparation

Use [the original filters](../../docs/pipelines/ayvae.md) and keep the pinned
source revisions. The digest list for live ReLAION downloads depends on URL
availability. An exact rerun needs the same cached payloads and `inputs.json`
lists. Each original and its resized target must pass the centered thumbnail
check against both Axis orientations. The native encoders see the entire target
at the new size. The RGB objective uses neither latent interpolation nor image
degradation. Prepare a source only after its fetcher has finished.

```bash
ulimit -n 65536
for entry in "4klsdb 6000" "relaion 18000" "danbooru 12000" "prism 9000"; do
    read -r dataset count <<< "$entry"
    python -I scripts/analysis/ayvae_scaling/fetch.py "$dataset" "$count"
    python -I scripts/data/taiga_mix.py prepare --names "$dataset" --count "$count"
done
seq 0 7 | xargs -P8 -I@ env CUDA_VISIBLE_DEVICES=@ python -I scripts/data/taiga_mix.py encode
python -I scripts/data/taiga_mix.py verify
```

The optional `--seconds` argument bounds an encoder worker's budget at shard
boundaries. Restart without it to fill remaining shards. The mixed pool uses
an independent index, and the initial 19,957-photo sampler remains fixed.

## Secondary probes

The extra 4KLSDB diagnostic uses the unused 128-photo tail of the download
and a 256² central region. The benchmark for model selection stays Axis.

```bash
python -I scripts/analysis/ar12_taiga/probe_context.py --prepare
python -I scripts/analysis/ar12_taiga/probe_context.py {0..7}
python -I scripts/analysis/ar12_taiga/table.py --all
python -I scripts/analysis/ar12_taiga/table.py {0..7}
```

## Visual comparison and 4K diagnostics

Open `outputs/analysis/ar12_taiga/taiga.html` with the repository root available to
Live Server. Select a point or a measurement row and expand the comparison to see the
original, another method and the selected result at matching pixel locations. The 12
saved examples are fixed in the benchmark. The images stay local. A copy of the HTML
away from this directory still works for the plots, ledger, questions and CSV.

With a mouse or pen, drag a box around any group of points in the
latency or training charts. Each chart zooms independently.
The line and summary statistics use the complete filter selection.
Use **Reset zoom** on a chart to see all its points again. A live
reload in the same tab preserves zooms, filters and image choices.
The [selection replay](../../docs/pipelines/taiga.md#reproduce-a-selection)
describes how to confirm all six packages, refresh the ledger and
validate the exported bytes against recorded scores and timings.

For tile checks, use the separate 4KLSDB 191 selection after the four training manifests
have been prepared. The script excludes matching payloads, then screens central square
crops against the 20,128 main photos and Axis in both orientations. It uses 8 landscape
and 8 portrait photos at 3840 × 2160 without enlarging. Use one CUDA device per command.

```bash
python -I scripts/analysis/ar12_taiga/large_frames.py prepare
python -I scripts/analysis/ar12_taiga/large_frames.py h3
python -I scripts/analysis/ar12_taiga/large_frames.py flux
python -I scripts/analysis/ar12_taiga/check_uhd.py 4 5 --count 4
```

Use the default count 16 for final checks. The optional `--device cpu` places the
assembled RGB image on the host and includes its transfer in call time. The tiled
and full calls use the same precision, weights and destination. Both orientations
are warmed. Record median time, maximum allocation, full-image reconstruction
errors and how much the first derivative changes across each internal tile boundary
compared with full decoding, in 0–255 levels. This diagnostic does not affect the
Axis scores or timings.

### Extra translator controls

In the checkpoint retrieval loop above include `"100"` and `"flow"`.
Then use the same benchmark process.

```bash
python -I research/ar12_taiga/benchmark.py --reference flux_ay_quality1_high h3_ay_zero_high
python -I research/ar12_taiga/benchmark.py --reference flux_ay_flow_high flux_ay_100_{medium,high}
```

### Additional readouts and runtime controls

For a clean comparison of the merged readout, use the released translator
weights and a fixed test draw for the one-step endpoint. High uses the RGB
teacher, Medium specializes the joint readout at its opaque interior code.
Run all CPU geometry checks with isolated Python.

```bash
python -I scripts/analysis/ar12_taiga/check_geometry.py
python -I scripts/analysis/ar12_taiga/check_transfer.py
python -I scripts/analysis/ar12_taiga/check_bridge.py --readout medium high
python -I scripts/analysis/ar12_taiga/check_replay.py 4 5 6 7
python -I scripts/analysis/ar12_taiga/runtime.py 4 --energy
python -I scripts/analysis/ar12_taiga/viewer.py
```

The last two comparisons require the corresponding trained weights.
Runtime options use the existing benchmark functions. `--energy` fits a
scalar with the first 128 training photos before opening Axis. It chooses
an amount of local luminance contrast to match the training gradient RMS.
This checks how much of the difference comes from excessive smoothing.
`--graph` uses one fixed batch-one CUDA graph on the deployment path for
deterministic decoders, including copying the input and owning the result.
Its private buffers count toward resident memory. For stochastic 4K
comparisons, reset the seed to 917 plus the image index before each call.
The native input remains unchanged.

### Secondary check after model selection

A separate 1,000-photo check was fixed before selecting the three efforts.
It uses 4KLSDB shards 201 and 203, centered 1024², all Axis and training
thumbnail exclusions at 0.95 including mirrors, and no samples from the
separate 4K test. The primary benchmark remains Axis. Keep scores from
this check out of the frontier, calibration and checkpoint selection.

```bash
python -I scripts/analysis/ar12_taiga/holdout.py prepare
python -I scripts/analysis/ar12_taiga/holdout.py h3
python -I scripts/analysis/ar12_taiga/holdout.py flux
```

The SHA-256 of its contiguous RGB bytes is
`beea2ac6df1e3bab34a6baf89cc2d1b3f478213e0a8b37ae845e9caf5b8e43f7`.
For the validation of a new space's affine initialization, use only
training pairs.

```bash
python -I scripts/analysis/ar12_taiga/fit_alignment.py --test
python -I scripts/analysis/ar12_taiga/fit_alignment.py --count 512
```

### Subpixel and texture diagnostics

The [twelve-image diagnostic](../../scripts/analysis/ar12_taiga/diagnose.py)
uses only saved reconstructions. Numbers are exploratory and supplement
the full validation. The `--phase` runtime option fits a position-specific
bias on training data. Average the train prediction error at each position
within one native latent cell and subtract its channel mean across the cell,
so the correction preserves the global color of every full cell.

```bash
python -I scripts/analysis/ar12_taiga/diagnose.py h3_stock h3_ay_base_high flux_stock flux_ay_base_high {0..7} --name r1
python -I scripts/analysis/ar12_taiga/runtime.py 4 --phase
```

### Learned intermediate representation

[Check the shared flow context](../../scripts/analysis/ar12_taiga/check_transport.py)
against explicit one-pass-per-step calls. The largest case needs the internal
quality checkpoint. For latent targets, cache the frozen RGB posterior means
of the Ay teacher on the same training frames as the two native mean caches.
Only the training slots use these targets. Existing native files determine
the required order, size and input digests. Each output also records the
teacher checkpoint digest. Worker processes divide the shards by file locks.

```bash
python -I scripts/analysis/ar12_taiga/check_transport.py --large
seq 0 7 | xargs -P8 -I@ env CUDA_VISIBLE_DEVICES=@ python -I scripts/data/taiga_targets.py
python -I scripts/data/taiga_targets.py --verify
```

The [area-limited sampler](bounded_v1.py) leaves the full image available
to the coarse stage. It selects a registered 64-pixel-aligned rectangle for
the expensive local training path. For each size it preserves aspect ratio
up to grid rounding and chooses a batch within the update pixel budget.
The [flow trainer](latent_v1.py) keeps the linear alignment, Ay readout and
all encoders frozen. Its loss is MSE on the normalized velocity towards noise.
Use the [initialization control](../../scripts/analysis/ar12_taiga/initialization.py)
with a run number to benchmark an imported decoder before tuning.

### Compact training and feature losses

The low-effort backend can grow a trained preview with zero-initialized
branches, including a branch on the packed stride-16 means. To initialize
from the Ay preview instead, fit a new-space alignment first, then fold
the affine alignment and first spatial projection into a 5×5 stem. The
fold is exact in the interior up to floating-point error. Padding the
aligned features at the image boundary is different from convolving
padded native means. Treat it as an initialization and train every layer.

The [feature distribution objective](distribution_v1.py) uses grouped
VGG or DINOv2-S features from **training RGB and training reconstructions**.
It has no connection to the Axis statistics or the Inception network.
For each 64-channel group, track a moving mean and uncentered second
moment on each side. Form the Gaussian transport from the generated to
the target covariance with a common diagonal ridge. Differentiate only
the current prediction against the detached destination. Use fixed
matrix iterations in the captured GPU graph. With zero rate, running
statistics are disabled for replay correctness checks.

The motivation comes from [Yang et al.](https://arxiv.org/abs/2604.28190)
and [Fang et al.](https://arxiv.org/abs/2610.17466). The feature grouping,
moment update, training inputs and paired objective are local choices.
The [DINO perceptual comparison](https://na-vae.github.io/dino_perceptual/)
motivates a separate token cosine term. Here it uses four depths of
DINOv2-S on 256-pixel RGB regions.

```bash
python -I scripts/analysis/ar12_taiga/check_swift.py
python -I scripts/analysis/ar12_taiga/check_moments.py
```

The first check needs the 512-photo calibration and raw 0018/0019
checkpoints. The second compares derivatives on synthetic data only.

### Replays and uncertainty

[Independent replay](../../scripts/analysis/ar12_taiga/confirm.py) uses
the same FID implementation with a hook to retain the actual features.
Run the real-feature cache once before the replays. The optional
`--dataset holdout` selects the reserved 4KLSDB set for final checks.
Use the same flag with the [paired comparison](../../scripts/analysis/ar12_taiga/paired.py).
Keep all sixteen patches of an image together on both sides of the
difference. Reuse the [AR11 sensitivity estimator](../../scripts/analysis/ar11_ayvae/paired_fid.py)
to recover patch FID and quantify its local dependence on image weights.
This estimate excludes variability from training and sampling seeds,
finite-sample bias and repeated model selection.

```bash
python -I scripts/analysis/ar12_taiga/confirm.py --real
python -I scripts/analysis/ar12_taiga/confirm.py --reference h3_stock
python -I scripts/analysis/ar12_taiga/confirm.py --run 8
python -I scripts/analysis/ar12_taiga/confirm.py --run 12
python -I scripts/analysis/ar12_taiga/paired.py h3_stock_917 run_0008_model_917 run_0012_model_917
```

### Shortening the one-step decoder

[Pruning](../../scripts/analysis/ar12_taiga/prune.py) chooses adjacent
pairs of blocks by the change to the standardized velocity on 16
4KLSDB training crops. Retain the alternating window phases. The
same seed chooses another 16 disjoint training crops to check the
result. Each comparison includes the same unit-noise draw and the
full-image context at the native resolution. This approximate search
leaves all weights fixed. The run files specify the exact surviving
blocks, indexed from zero. [Paired training](paired_v1.py) uses the
same noise for both the remaining blocks and their teacher. Include
`tune="bridge"` to freeze the RGB readout in pure regression or a
positive `anchor` to train with the complementary RGB objective.

```bash
python -I scripts/analysis/ar12_taiga/prune.py h3
python -I scripts/analysis/ar12_taiga/prune.py flux
```

### Verifying trained packages

[Export](../../scripts/pipelines/taiga/export.py) maps a recorded model
or EMA into one BF16 decoder. Compare it with the original research
implementation using the same preprocessed means, and check raw
posterior normalization. Trial files stay separate from production
exports. The [wrapper test](../../scripts/analysis/ar12_taiga/check_wrapper.py)
loads the native encoder and removes its decoder. It checks the image
interface, singleton time axis and repeatable noise on two non-square
image sizes. The CUDA test also covers fixed-shape capture.
For stochastic capture, refresh one static noise field before each
call. Both the eager and captured paths support a caller-provided
noise field. Use an explicit seed to compare them.

```bash
python -I scripts/pipelines/taiga/export.py 12 --trial
python -I scripts/pipelines/taiga/export.py 13 --trial
python -I scripts/analysis/ar12_taiga/check_wrapper.py outputs/analysis/ar12_taiga/packages/run_001{2,3}/*.safetensors
python -I scripts/analysis/ar12_taiga/check_replay.py 12 13
```

The additional one-frame controls need the complete video checkpoint
for the original 36-layer model. Read only its decoder and input
projection for the evaluation.

```bash
python -I scripts/setup/download_models.py --name h3_video_vae h3_multiturn h3_sol h3_crisp
python -I research/ar12_taiga/benchmark.py --reference h3_video h3_mt h3_sol h3_sol_single h3_crisp
```

### Spatial context, larger flows and tiled inference

The [spatial readout](field_v1.py) adds a stride-16 feature map to the
full-frame pooled affine in the direct Medium renderer. Initialize the
new projection to zero and keep the rest of a trained model identical.
An alternative fresh initialization needs only the Ay weights and a
small paired clean encoder cache via `--count 512`.

To try a larger conditional model on H3, fit the first 3×3 convolution
to the preactivations of the large FLUX.2 translator. Preserve the
H3 residual normalization. Use the [original](transport_v1.py) or
[adapted](transport_v2.py) model with `latent_v1` to supervise the
velocity on training means. For an RGB objective, `transport_v2`
allows a gradient through the final calls only. Set `gradient_calls`
to zero to tune only the RGB readout.

```bash
python -I scripts/analysis/ar12_taiga/fit_alignment.py --count 512
python -I scripts/analysis/ar12_taiga/fit_context.py
python -I scripts/analysis/ar12_taiga/check_field.py
python -I scripts/analysis/ar12_taiga/check_margins.py
python -I scripts/pipelines/taiga/export.py 28 --trial
python -I scripts/analysis/ar12_taiga/check_uhd.py --packages outputs/analysis/ar12_taiga/packages/run_0028/*.safetensors --cores 512 1024
```

In the inference package, trim the convolutional halo before the
finest layers. Limit each attention block to the windows that can
influence the retained central region. The exact schedule depends
on the sequence of unshifted and shifted windows. Check the function
against the full-frame path with both orientations and frame edges.

### Texture diagnostics in independent replays

The replay also saves ordered luma errors by pixel phase, gradient
sums and high-pass power in flat areas. Report the population standard
deviation of the 16×16 mean error grid in 0–255 levels. A boundary
ratio compares the fraction of total absolute luma gradients on
every 16th or 64th boundary to the same fraction in the reference.
This uses image gradient sums over the entire dataset. For flat-region
noise, select 16×16 reference blocks with standard deviation below
two levels, erode the mask by two pixels, and measure RMS residual
from a 3×3 box filter. These are diagnostics independent of patch FID.
The [12-image probe](../../scripts/analysis/ar12_taiga/diagnose.py)
uses the same flat mask and phase definition but gives equal weight
to each image's boundary fraction.

### Expanding or compressing a trained preview

The [width transfer](swift_v2.py) keeps the learned channels at
the front of each layer. Zero their dependence on any new inputs
while leaving the new channels trainable. Preserve separate offsets
for the global gain and bias. This requires the short convolutional
blocks. In a second experiment, set `direct=True` and `collapse=256`
to replace the last two subpixel stages with one 4× projection.
The script regresses the original network's signed RGB outputs on
3×3 activation neighborhoods at stride four. Use the central 256²
region of 256 screened training photos followed by 64 others to
measure the approximation. A saved SHA-256 binds the new projection
to its original training checkpoint.

```bash
python -I scripts/analysis/ar12_taiga/check_wider.py
python -I scripts/analysis/ar12_taiga/fit_preview.py 18 19
```

### Joint flow and image supervision

The [joint objective](joint_v1.py) aligns the same RGB crop with the
clean native code and a clean Ay internal target. Draw the standard
paired flow time and noise. The velocity target is noise minus the
clean standardized residual. At each time, estimate the endpoint by
subtracting time times the predicted velocity from the interpolated
state. Render the endpoint and apply the RGB objective. The
`image_gradient` coefficient scales only the image loss gradient flowing
into the predictor. The readout and the velocity loss retain their
original gradients. This is a training objective. At inference the
model uses only the native mean and fresh internal noise.

```bash
python -I scripts/analysis/ar12_taiga/check_joint.py
for name in h3_video_vae h3_multiturn h3_sol; do
    python -I scripts/analysis/ar12_taiga/video_still.py "$name"
done
```

The independent video compatibility script uses only four screened
256² training crops. The probes compare 1, 2, 3 or 5 temporal positions,
either copies of the first code or zero-padded in normalized coordinates.

### Low latency and host offload

[Fast preview](../../src/stdev/pipelines/taiga/preview.py) combines
subpixel rearrangement with the next pointwise operation on CUDA.
[Streaming](../../src/stdev/pipelines/taiga/streamed.py) moves the
largest intermediate maps of the stochastic models to CPU and
computes each velocity group with a shrinking attention margin.

```bash
python -I scripts/analysis/ar12_taiga/runtime.py 19 --fuse-preview --graph
python -I scripts/analysis/ar12_taiga/check_streamed.py
python -I scripts/pipelines/taiga/export.py 32 --trial
python -I scripts/analysis/ar12_taiga/check_uhd.py --packages outputs/analysis/ar12_taiga/packages/run_0032/*.safetensors --device cpu --count 2 --offload-tokens
python -I scripts/analysis/ar12_taiga/viewer.py
```

The dashboard reads [training histories](training.json) and
[measurements](results.json) even without the local experiment
directories. Select a trained decoder, open its training history
and follow the clickable ancestors. The path cost excludes
external teachers, setup, validation and inference. A run used
only as a control contributes no inherited time.

### Stochastic texture and periodic artifacts

[Noise response](../../scripts/analysis/ar12_taiga/noise_response.py)
uses the separate 128-photo 4KLSDB tail and no Axis examples. Draw
independent Gaussian inputs for each crop and report the square root of
the average unbiased conditional variance on RGB levels. Compare this
variance with reconstruction MSE. Also report horizontal gradient
variance divided by mean squared horizontal gradient.

```bash
for number in 30 31 34 35; do
    python -I scripts/analysis/ar12_taiga/noise_response.py "$number" --checkpoint initial
done
for number in {30..37}; do
    python -I scripts/analysis/ar12_taiga/noise_response.py "$number"
done
python -I scripts/analysis/ar12_taiga/check_energy.py
python -I scripts/analysis/ar12_taiga/check_grid.py
```

[Two-draw training](energy_v1.py) takes inspiration from the energy
score in [Gneiting and Raftery, 2007](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf).
From the distance to the observation, subtract one half of the
distance between two conditionally independent predictions. Only
one branch carries gradients. Use the full one-sided gradient
because exchanging two independent draws leaves their joint law
unchanged. The RGB term at coefficient 1 is a marginal energy score
per channel and pixel. The squared VGG distances, Gram term and
critics make the full objective a separate experimental loss.

[Aligned training](grid_v1.py) adds a small unshifted discriminator
on either RGB or a high-pass residual. Normalize the latter per
native cell and put all subpixel phases of each cell in its channels.
The VGG feature loss and critics retain the shared random shift.
The CPU test checks sensitivity to repeated patterns, invariance to
constant offsets and separation of discriminator and model gradients.

### Paired dashboard and guided trials

[Independent comparisons](paired.json) are separate from the main
frontier. In the viewer, open **Paired checks** below the measurements.
Choose comparisons against stock or against another training run.
Points show patch FID differences. Each error bar extends two local
standard errors to either side. Check the PSNR difference and win
fraction as separate fidelity measures.

[Conditional supervision](guided_v1.py) keeps the randomly translated
VGG and DINOv2 feature targets on the original training image. Replace
a fraction of L1 with L1 against a deterministic frozen decoder using
the same native mean and crop origin. A teacher gradient term compares
horizontal and vertical finite differences. For a stochastic student,
a separate experiment uses a detached draw from the current model to
subtract half the mean absolute discrepancy between two samples,
preserving the one-sided derivative. This uses the same DINOv2 feature
objective as the deterministic case. An optional aligned critic adds
its own hinge objective to the three shifted VGG feature heads.

```bash
python -I scripts/analysis/ar12_taiga/check_guidance.py
```

### Expanding a trained direct decoder

[Width and depth transfer](field_v2.py) preserves the output of a
trained WiT readout up to floating point rounding. Add pairs of
shifted and unshifted blocks. Copy the weights of a preceding pair,
then zero its attention and MLP output projections in each new block.
To double the width, duplicate channels while preserving attention head,
QKV, phase and modulation order. Split the weights of the next input
projection across the copies using complementary fractions. The split
keeps the same forward sum and breaks gradient symmetry. The readout
after the first upsampling retains its original widths.

```bash
python -I scripts/analysis/ar12_taiga/check_growth.py
python -I scripts/analysis/ar12_taiga/check_growth.py --trained
```

The optional trained check uses 0044 and 0045. Synthetic tests cover
tiled inference, gradient flow into new blocks and distinct gradients
on the two copies.

### Repeated same-device timings

The [block timing check](../../scripts/analysis/ar12_taiga/compare_time.py)
loads one encoder family's decode routes onto a single card. Shuffle
the route order for each block. Each method gets the same six warmup
and 31 measured inputs in a block, advancing by 37 examples per block.
Use the existing synchronized batch-one benchmark and report the
median and p95 of the pooled calls, each block median and peak extra
allocation. Record CUDA graph pools separately. Validate each graph
against eager on three images before timing. For stochastic models,
hold the scaled noise map fixed during the check. The measured calls
draw their own noise.

```bash
python -I scripts/analysis/ar12_taiga/compare_time.py h3 outputs/analysis/ar12_taiga/packages/run_00{18,44,32}/*.safetensors --name validate --repeats 2 --capture-baselines
python -I scripts/analysis/ar12_taiga/check_8k.py outputs/analysis/ar12_taiga/packages/run_00{18,44,32}/*.safetensors --repeats 1 --offload-tokens
```

The [8K test](../../scripts/analysis/ar12_taiga/check_8k.py) joins four
independently encoded 4K frames into a latent mosaic. It measures peak
memory and elapsed time. Use the original single-image 4K set to judge
tile stability and fidelity.

For the [single 8× projection](packed_v1.py) fit the projection
before the very first upsampling layer. The compact head predicts
a complete 8×8 RGB region from each stride-eight feature. Verify
the original and fitted projection errors on the same 64 training
crops. Set `collapse=512` in a continuation from the corresponding
progressive parent. For later continuations from a compressed parent,
omit the collapse setting and restore the trained head.

```bash
python -I scripts/analysis/ar12_taiga/fit_preview.py 46 47 50 51 --count 512 --scale 4
python -I scripts/analysis/ar12_taiga/fit_preview.py 46 47 50 51 --count 512 --scale 8
python -I scripts/analysis/ar12_taiga/check_packed.py 46 47 50 51
```

### Loss diagnostics and conditional variation

The [gradient probe](../../scripts/analysis/ar12_taiga/gradient_probe.py)
keeps the decoder fixed. Use the central 256² crops of 256 training
images for moving DINOv2 moments and 128 more images in batches of
eight to measure the output-space gradient of each loss. Remove the
mean across subpixel positions from each per-channel phase grid.
The RMS of that grid times the number of predicted RGB scalars is
the periodic component used for comparison. Weight VGG by 0.25,
including its 0.6 Gram term, and DINOv2 statistics by 0.2. Compare
the projection of each gradient onto the unit direction for the
phase penalty. This CPU diagnostic has FP32 VGG and BF16 DINOv2.
It omits the trained critics, the decoder Jacobian and AdamW.

```bash
python -I scripts/analysis/ar12_taiga/gradient_probe.py 44 45 50 51 --jitter 0 16 --warmup 256 --samples 128 --threads 8
for n in 52 53 58 59; do
    python -I scripts/analysis/ar12_taiga/noise_response.py "$n" --checkpoint initial
done
for n in {52..59}; do
    python -I scripts/analysis/ar12_taiga/noise_response.py "$n"
done
```

The flow extension uses the full frame to produce spatial context and
the affine base. Apply four velocity calls to the central 256²
training-independent diagnostic crop. Measure noise sensitivity on
the inner 192² region to limit crop boundary effects. Draw three
independent noise fields per image with seed 81814, BF16 on CPU,
no HFF. Compare the same 32 original diagnostic images across models.

### Geometry, extra critics and pruning

To compare artificial crop boundaries, render the same central
256² area with 0, 64 and 128 pixels of surrounding context. Reuse
one global descriptor and noise coordinates. Measure error in
concentric regions on 64 training examples. The width of the
extension is divisible by the window alignment.

For the [token critic](token_v1.py), the additional input is the
concatenation of four frozen DINOv2-S patch maps, multiplied by
the square root of their per-depth channel count. The discriminator
sees their 16 × 16 grid. Its hinge objective has weight 1. The
generator evaluates its score at the ordinary VGG adversarial
weight times `token_ratio`. There is no extra backbone inference.
The training-only diagnostic fits an independent critic to the
first 480 examples and tests 128 more. Do not treat these scores
as out-of-sample estimates for the decoder.

The [extended single-pass path](bridge_v2.py) requires a trained
one-call parent and a WiT readout. Set `extra_channels=64` for
features in addition to velocity, and `native_skip=True` to also
pass the normalized native means. Both input projections in the
readout start with zeros on all the additional channels. The new
feature rows of the transformer output start from the default
linear initialization so a gradient can reach the new route.

```bash
python -I scripts/analysis/ar12_taiga/crop_probe.py 32 33 44 45 46 47 50 51
python -I scripts/analysis/ar12_taiga/check_extension.py
python -I scripts/analysis/ar12_taiga/check_token.py
python -I scripts/analysis/ar12_taiga/token_probe.py 32 33 44 45
```

The [shallower previews](compact_v1.py) retain the first `depth`
short blocks. Optionally omit the last 3 × 3 convolution in the
trunk with `skip_trunk=True`. Set `refit=512` only on the first
run that changes depth. Calibrate against the original parent
preactivations on the screened training set using its full-frame
descriptor. Check the teacher digest before copying the resulting
kernel. The diagnostic timings are on training means and cannot
enter the Axis curves.

```bash
python -I scripts/analysis/ar12_taiga/fit_compact.py 46 47
python -I scripts/analysis/ar12_taiga/fit_compact.py 46 47 --skip
python -I scripts/analysis/ar12_taiga/check_compact.py 46 47
python -I scripts/analysis/ar12_taiga/check_compact.py 46 47 --gpu
```

Use the same commands on a later parent that already predicts
4 × 4 or 8 × 8 RGB blocks. In that case retain the corresponding
`direct` or `packed` option. Only the final projection survives
after the stem of a zero-block, packed network with the trunk
convolution omitted. It still uses full-frame affine conditioning.

Keep every reference key in the tables in [the inventory](references.md).
The [viewer generator](../../scripts/analysis/ar12_taiga/viewer.py)
associates the most specific matching key with its source and revision.
The generated file uses an explicit closing body tag and escaped SVG
end tags inside scripts. VS Code Live Server uses these tags to find
where it can insert its reload script. An unescaped SVG end tag in
JavaScript can cause the rest of the script to appear as plain text.

### High transfer and native feature access

The [additional input columns](transport_v3.py) keep a High readout's
32 generated channels and append either 24 nearest-repeated H3 means
or 32 FLUX.2 means at stride eight. Extend the RGB stem and all
spatial scale and bias convolutions. Zero the added columns for
transfer from a trained four-call model. The CPU checks require
0056 and 0057. Compare the transferred forward pass, gradients and
tiled implementations, including the host offload option.

```bash
python -I scripts/analysis/ar12_taiga/check_native.py
python -I scripts/analysis/ar12_taiga/check_streamed.py
python -I scripts/analysis/ar12_taiga/stratify.py h3_stock_917 run_0056_model_917
python -I scripts/analysis/ar12_taiga/stratify.py flux_stock_917 run_0057_model_917
```

The [stratified diagnostic](../../scripts/analysis/ar12_taiga/stratify.py)
needs complete independent confirmation files for both decoders.
It groups actual images by mean absolute luminance gradient. Report
global and within-fifth averages of paired metrics. Inception patch
distance here compares matching features at the same locations.

For [transfer from a different encoder](transport_v4.py), use
the [portable initializer](../../scripts/pipelines/taiga/initialize_high.py).
The first 576 entries of the main training index are contiguous in
shard zero. Check that property on a fresh copy before fitting.
Use only screened indices in every calibration array. Both native
arrays are already normalized. The Ay array consists of raw RGB
posterior means from the same full images. Build both initializations
and measure their input fits. Then compare the transferred models
with the matching released base initializations on the reserved
32-image diagnostic subset, separate from the selection holdout.

```bash
pool=data/training/taiga_4klsdb_20k
python -I - <<'PY'
import json
from stdev.paths import TRAINING_DATA_DIRECTORY
rows = json.loads((TRAINING_DATA_DIRECTORY / "taiga_4klsdb_20k" / "index.json").read_text())
assert rows[:576] == [[0, i] for i in range(576)]
PY
for source in h3 flux; do
    donor=h3
    if [[ $source = h3 ]]; then donor=flux; fi
    python -I scripts/pipelines/taiga/initialize_high.py --native "$pool/${source}_000.npy" --ay "$pool/ay_000.npy" --donor-means "$pool/${donor}_000.npy" --donor "$donor" --name "$source"
done
python -I scripts/analysis/ar12_taiga/check_high_transfer.py
python -I scripts/analysis/ar12_taiga/check_high_transfer.py outputs/analysis/taiga/initializations/*_high_from_*.safetensors
```

For mixed training in other latent spaces see the
[adaptation guide](../../docs/pipelines/taiga.md). The paired data
manifest includes both source means and raw Ay labels. The initial
velocity fit freezes the local RGB layers. The next stage switches
to RGB, perceptual and distribution objectives and backpropagates
through the final velocity call. Neither stage updates an encoder.

The dashboard's quality selector switches the latency plots to
whole-image FID or mean image PSNR in dB. The frontier, labels,
best scores and shaded region track the selected metric. Progress,
the exported frontier flags and the cutoff for Low use patch FID.

### Optimized inference on CUDA

The BF16 versions of the preview, WiT, single-call and multi-call
decoders can specialize their frozen weights with Triton. Keep the
original eager results and time graphs separately. On Low, the
subpixel graph combines PixelShuffle with an activation or the
final affine transform. The optimized version also fuses the stem,
global descriptor application and residuals. WiT replaces attention
on padded 8 × 8 windows, LayerNorm with SiLU, and subpixel projections.
The flow uses fused roll, QK normalization, masks, attention,
conditioned normalization and depthwise MLP activation. In the large
RGB readout, combine the two spatial affine convolutions, activation
and normalization. Combine each nearest-neighbor resize, spatial
convolution with skip, and output projection into a single 4 × 4
transposed convolution with stride two. Use the same trained weights.
These changes can affect BF16 rounding and require a new score.

```bash
source .venv/bin/activate
script=scripts/analysis/ar12_taiga
TRITON_INTERPRET=1 OPENBLAS_NUM_THREADS=1 python -I "$script/check_accelerated.py"
python -I "$script/check_accelerated.py" cuda
python -I "$script/compare_preview.py" 60 --compact
python -I scripts/pipelines/taiga/export.py 56 --trial
python -I "$script/compare_flow.py" 6
python -I "$script/check_specialized.py" outputs/analysis/ar12_taiga/packages/run_0056/*.safetensors
python -I "$script/runtime.py" 56 --graph --optimized
python -I "$script/viewer.py"
```

Use `--repeat newname` to avoid replacing a previous runtime score.
For the preview screen use 0060 through 0067 after the compression
fits. The flow screen takes a slot from 0 through 7, independent of
the current physical GPU. Slots 4 and 5 use 0032 and 0033. The
others alternate 0056 and 0057. Check every FP32 operation on CPU
or GPU separately from BF16 measurements. For packaged variable-size
inference, `check_uhd.py` and `check_8k.py` accept `--optimized`.
Warm each orientation before timing. The eager decoder remains
available without Triton. See the
[inference API](../../docs/pipelines/taiga.md).

### Extra crop support, readout transfer and shorter previews

Use training rows for the crop and readout probes. The support
check also validates the gradients and geometry for crops near
actual image edges. The readout comparison calls the predictor
once per sample trajectory, then applies each readout to the
same representation. Use the GPU flag for timings on a free card.

```bash
script=scripts/analysis/ar12_taiga
python -I "$script/crop_probe.py" 56 57 --batch 2
python -I "$script/check_supported.py"
python -I "$script/check_readout.py" 56 32
python -I "$script/check_readout.py" 57 33
python -I "$script/check_medium_flow.py" 56 57
python -I "$script/check_medium_flow.py" 56 57 --gpu
python -I "$script/check_initialize.py" --trained-layouts
python -I "$script/check_compression.py"
```

The compression check uses the first 576 rows of the screened
training index and the independent projections from the preview
and pruning fits. See the [pipeline guide](../../docs/pipelines/taiga.md)
for the portable version. It accepts new native layouts at strides
8 and 16, and can widen the intermediate representation on the 4×
path. The dashboard can plot progress by run, elapsed hours since
the start of AR12 or training GPU minutes. That cost sums each
ancestor and teacher once. It excludes pre-existing weights,
preflights, data preparation and evaluation.

### Paired diagnostics for optimized trials

Add `--paired` to a runtime benchmark to collect patch features
and per-image diagnostics in the same decode pass. The latency
measurement precedes diagnostics. Use the exact `paired_name`
from the resulting metrics JSON for each comparison. For example,
after the first optimized replays of 0068 and 0070, run the
following from the repository root.

```bash
script=scripts/analysis/ar12_taiga
python -I "$script/runtime.py" 68 --graph --optimized --paired
python -I "$script/runtime.py" 70 --graph --optimized --paired
a=run_0068_model_bfloat16_optimized_graph_917
b=run_0070_model_bfloat16_optimized_graph_917
OPENBLAS_NUM_THREADS=8 python -I "$script/paired.py" "$a" "$b"
python -I "$script/stratify.py" "$a" "$b"
python -I "$script/viewer.py"
```

The periodic bias is the standard deviation across a 16 × 16
grid of luma errors averaged over all sites and all images.
Boundary ratios describe the fraction of luma gradient strength
at multiples of 16 or 64, divided by that fraction in the
originals. Flat-region RMS uses the residual from a 3 × 3 mean
filter where the target 16 × 16 block has luma variance below
4 squared levels, excluding pixels within two rows or columns
of textured blocks. Both RMS diagnostics use byte levels.

The viewer also collects the 4K and 8K summaries into
[tiling.json](tiling.json). Open Large-image tests to compare
the cost of changing the core size or moving the wide context
maps. Temporal sampling is absent. The 8K check measures memory and time on a mosaic.
No 8K ground truth is used.

### Two-call schedule calibration

```bash
python -I scripts/analysis/ar12_taiga/fit_schedule.py 56
python -I scripts/analysis/ar12_taiga/fit_schedule.py 57
```

Use screened training means and paired initial noise. At the
last step write the normalized two-call result as its Euler
one-call output plus a multiple of the velocity difference.
For shift s and correction c the multiplier is s(1+cs)/(1+s).
This gives a one-dimensional least-squares fit to the four-call
output at each shift. Check the closed form against the actual
sampler before fitting. Assess the best fit and the unchanged
controls on the disjoint training rows. Only full Axis evaluations
can enter the benchmark table.

### Widening a conditional predictor

The [growth initializer](transport_v6.py) keeps the input feature
extractor and RGB layers, doubles the number of attention heads at
fixed head dimension and doubles the feed-forward layer width.
Use `options["double_width"]=True` on the transition. Split each old
linear input column into two whose sum is the old column. Random
fractions between 0.25 and 0.75 preserve the initial linear mapping
on paired coordinates and give the copies distinct gradients.
Continue later stages with ordinary transport initialization.

Run the [flow growth test](../../scripts/analysis/ar12_taiga/check_flow_growth.py)
for random non-square inputs and the two actual trained parents.
Compare velocity at half time, the gradients of the first attention
input and the final decode with fixed noise in FP32. Include the
128-pixel tiled path.

```bash
python -I scripts/analysis/ar12_taiga/check_flow_growth.py
python -I scripts/analysis/ar12_taiga/check_flow_growth.py --trained
```

### Low context projection and channel selection

Use the [input kernels](../../src/stdev/pipelines/taiga/fused_context.py)
with an optimized preview at a fixed shape. The kernel reads the raw
normalized means once, writes channels-last BF16 input for the stem
and accumulates the global affine statistics. Keep the ordinary graph
and the separate output clone. Recheck packing and descriptors with
the interpreter, then the complete CUDA graph on three image shapes.

```bash
script=scripts/analysis/ar12_taiga
TRITON_INTERPRET=1 python -I "$script/check_fused_context.py" --cpu
python -I "$script/check_fused_context.py" outputs/analysis/ar12_taiga/packages/run_0060/*.safetensors
python -I "$script/runtime.py" 60 --graph --optimized --fused-context --paired
```

The tag is `bfloat16_context_optimized_graph`. Use
`--fused-context` with `--graph --optimized` on the corresponding Low
package in `confirm.py`. In `compare_time.py`, use `--fused-context`
with `--optimized` and include Low in the captured efforts. It only
applies to Low. Tiled and large-frame checks use the ordinary global
reduction. After assembling all six selected packages, paired Axis and
holdout scores, repetitions and large-frame checks, refresh the viewer
and run the [release verifier](../../scripts/analysis/ar12_taiga/verify_release.py)
with `--local`.

For a second speed test, remove channels from one preview stage
and refit the 3×3 kernel after it. The
[selector](../../src/stdev/pipelines/taiga/channels.py) builds an
augmented second moment of input neighborhoods including the bias.
The objective is expected squared deviation from the original
preactivation plus 1e−5 times squared kernel change. At each step,
consider removing each surviving channel and all nine kernel entries
that consume it per output. Score each constraint with the corresponding
9×9 diagonal block of the inverse regularized moment. Take the least
costly constraint, update the remaining parameters and apply the Schur
complement to the inverse. This solves the constrained fit for the
chosen subset. The sequence of subsets is greedy.

The [check](../../scripts/analysis/ar12_taiga/check_channels.py)
compares these costs and the updated weights to direct solves, including
a linearly dependent image channel. To measure the fits use 512
screened training rows, then 64 disjoint crop comparisons. The
optional GPU pass times 37 more training examples in five blocks.
Keep those measurements separate from Axis. The
[transition](thin_v1.py) verifies the frozen parent by SHA-256.

```bash
script=scripts/analysis/ar12_taiga
python -I "$script/check_channels.py"
python -I "$script/fit_channels.py" 60 fine 24 16
python -I "$script/fit_channels.py" 60 fine 24 16 --verify
```

### Conditioning extent

Run the [ablation](../../scripts/analysis/ar12_taiga/ablate_context.py)
on the same separate diagnostic tail prepared by the early context
probe. Hold the central native codes fixed and recompute the
conditioning features from the middle 512² or 256². Pair the noise
within each comparison. On direct spatial models, change one branch
at a time and also broadcast the spatial mean of the full map.

```bash
python -I scripts/analysis/ar12_taiga/ablate_context.py 60 67 70 71 78 79 86 87 88 89 90 91
```

### Gradient horizon

Run the [flow comparison](../../scripts/analysis/ar12_taiga/flow_gradients.py)
on the screened training pool. Use raw weights and keep the forward
pass and RGB derivative fixed. The selected six parameter tensors
sample input, time conditioning, attention and output. The shared
map gradient also probes the signal reaching the source encoder in
the decoder. Native VAE encoders remain frozen.

```bash
python -I scripts/analysis/ar12_taiga/flow_gradients.py 56 57 78 79 82 83
```

### Last time in the velocity schedule

The [schedule test](../../scripts/analysis/ar12_taiga/fit_schedule.py)
can preserve the final evaluation time when increasing or reducing
the number of calls. For N calls in place of four, pass the original
shift multiplied by (N − 1) / 3. This preserves the final positive
time before the jump to zero. The correction stays fixed.
`--align-final` skips the fitting subset and advances the generator
by the same number of draws as the original fit. Compare aligned
and original shifts with the same 32 check crops of 256².

```bash
for trial in 56 57
do
    python -I scripts/analysis/ar12_taiga/fit_schedule.py "$trial" --align-final --threads 16
done
for trial in 78 79 82 83
do
    python -I scripts/analysis/ar12_taiga/fit_schedule.py "$trial" --align-final --threads 10
done
```

### Paired image groups

After recording matched full-benchmark replays use
[stratify](../../scripts/analysis/ar12_taiga/stratify.py) to split by
ground truth edge strength and compare corresponding patch
features. The five groups contain 200 images each. Group 0
summarizes the complete set. A comparison can show a distributional
patch FID gain and a paired distance loss. Use both along with
PSNR to understand whether the improvement also preserves content.
The viewer exposes the groups inside expandable comparisons.
Six early pairs lack the required per-image edge measurements.
The saved ledger keeps their overall results.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/stratify.py" h3_stock_917 run_0078_model_bfloat16_optimized_graph_917
python -I "$analysis/viewer.py"
```

### Captured references

The [graph comparison](../../scripts/analysis/ar12_taiga/reference_graph.py)
reuses the deterministic reference loaders, the Taiga graph wrapper
and the primary benchmark. Check captured and eager outputs against
each other on three distinct examples. Then evaluate all 1,000 images
at batch one inside the quality batches. Each capture gets a separate
`graph` directory under its reference. Differences in batch shape
can affect BF16 rounding. Use the independently measured quality
and timing together for each point. The stock comparison on the
curves switches to its captured result when filtering by CUDA graphs.

```bash
analysis=scripts/analysis/ar12_taiga
for key in h3_stock h3_taeh3 h3_kijai h3_ostris flux_stock flux_small flux_taef2 flux_moss_sft flux_fal flux_academia
do
    python -I "$analysis/reference_graph.py" "$key"
done
python -I "$analysis/viewer.py"
```

Open the dashboard through a server rooted at the checkout to see
the saved PNGs. Select a score and expand the comparison below it.
Use the amplification selector to view absolute channel differences
from the original in the two decoder panels. For individual pixels,
use actual size or 2× or 4× magnification. Fit resamples the images
before compositing and can hide high-frequency errors.

### Transfer starting from Taiga

Use the actual packaged BF16 decoders. Only the donor and target
means are required. The transfer fits two maps on 512 aligned
training images and tests them on the next 64. Keep the flow's
original residual scale. See the [adaptation guide](../../docs/pipelines/taiga.md)
for other stride-eight and stride-sixteen encoders.

```bash
base=data/training/taiga_4klsdb_20k
pkg=outputs/analysis/ar12_taiga/packages
python -I scripts/pipelines/taiga/transfer.py --threads 12 --name h3 \
    --package "$pkg/run_0079/taiga_flux_v1_high_bf16.safetensors" \
    --native "$base/h3_000.npy" --donor-means "$base/flux_000.npy"
python -I scripts/pipelines/taiga/transfer.py --threads 12 --name flux \
    --package "$pkg/run_0078/taiga_h3_v1_high_bf16.safetensors" \
    --native "$base/flux_000.npy" --donor-means "$base/h3_000.npy"
python -I scripts/analysis/ar12_taiga/check_decoder_transfer.py
python -I scripts/analysis/ar12_taiga/check_high_transfer.py outputs/analysis/taiga/initializations/taiga_*_high_decoder_*.safetensors
```

### Predictor arithmetic and packaging checks

Use the raw BF16 weights. Calibrate E4M3 scale factors on four
training inputs, then score the next 16 training crops. The CUDA
screen separately measures one-call arithmetic on training means.
It uses the exported packages. On a four-call decoder the shortened
one-call timing is a profiling aid only. Omit `--calls 1` to time all
four. Use `--gate-only` to compare BF16 residual fusion by itself.

```bash
analysis=scripts/analysis/ar12_taiga
for number in 78 79 82 83 86 87
do
    python -I "$analysis/reduced.py" "$number" --threads 12
    python -I "$analysis/check_dense.py" "$number" --calls 1 --repeats 3
done
python -I "$analysis/check_dense.py" 78 --gate-only
python -I "$analysis/check_dense.py" 79 --gate-only
python -I scripts/pipelines/taiga/bundle.py --preview
python -I "$analysis/check_bundle.py" --preview 78 79 86 87 94 67
```

The bundle test runs the CLI on CPU from an extracted copy with
a separate `stdev` package. It compares each PNG to the same inputs,
weights, seed and tile settings loaded through the repository API.

### Paired effects across the two latent spaces

The [factorial comparison](../../scripts/analysis/ar12_taiga/factorial.py)
takes the H3 IDs for two matched arms, or four in order 00, 10,
01 and 11. The following odd IDs are the FLUX.2 counterparts.
The default is the raw optimized graph, with `--eager` for
the paired primary measurements. Run the paired estimator on
all input rows first.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/factorial.py" 76 78 --eager
python -I "$analysis/factorial.py" 68 70
python -I "$analysis/factorial.py" 102 110 --minutes 30 30
python -I "$analysis/factorial.py" 116 118 120 122
python -I "$analysis/factorial.py" 102 124 --minutes 30 0
python -I "$analysis/factorial.py" 102 126 --minutes 30 0
python -I "$analysis/factorial.py" 140 120 142 144
python -I "$analysis/factorial.py" 144 146
```

For a four-arm comparison estimate the marginal change along
each axis by averaging the two matched changes. The interaction
is the difference between the two changes, 11 − 01 − 10 + 00.
Use the same linear contrasts on log patch FID for relative
comparisons. Exponentiate those contrasts, subtract one and
express in percent. The ratio difference uses FLUX.2 minus H3
on the log scale before this transformation. It compares
proportional responses across different native baselines.
Standard errors use the local influence estimate with one shared
weight per image across all runs, encoders and the real target.
They omit training variance, model selection and sample bias.

For the [classifier test](../../scripts/analysis/ar12_taiga/compare_critics.py),
hold the decoder fixed and fit each discriminator to the same
screened training crops. Match the generator term at a given
critic state. Test the three choices for the proportion of
discriminator loss that uses corresponding patch scores.

```bash
for number in 78 79 86 87
do
    python -I scripts/analysis/ar12_taiga/compare_critics.py "$number" --threads 18
done
python -I scripts/analysis/ar12_taiga/check_ranking.py
```

Add completed studies to the portable comparison panel by running
`python -I scripts/analysis/ar12_taiga/effects.py early` for the
first five and then the same command with the desired phase tag
(`14`, `15m`, `15`, `16`, `16b`, `16c`, `16d` or `16e`) after paired estimates
are present. Run the viewer generator after updating the ledger.
The panel uses the same runs as the corresponding log sections.

### Low RGB projection

Use [the kernel sweep](../../scripts/analysis/ar12_taiga/check_emit.py)
only on training inputs. The GPU screen needs no Axis data. Run this
before using the full-frame decoder for the paired benchmark.
The two flags after `--optimized` cover the stride-16 input projection
and the final RGB convolution, respectively.

```bash
analysis=scripts/analysis/ar12_taiga
TRITON_INTERPRET=1 python -I "$analysis/check_rgb_projection.py"
python -I "$analysis/emit_shapes.py"
for number in 92 93 94 95 96 97
do
    python -I "$analysis/check_emit.py" "$number"
done
for number in 60 67 92 93 94 95 96 97
do
    pkg=$(printf 'outputs/analysis/ar12_taiga/packages/run_%04d' "$number")
    python -I "$analysis/check_fused_context.py" --fused-rgb "$pkg"/*.safetensors
    python -I "$analysis/runtime.py" "$number" --graph --optimized --fused-context --fused-rgb --paired
done
```

### Narrower Low and Medium networks

Each fit uses screened training pairs. Use the original raw
checkpoint as the reference for these commands, including the
earlier 0065 with a 4× FLUX.2 head. Keep the feature normalization
and frame-wide conditioning fixed for calibration. The Low channel
fit and refit store different projection weights, each tied to the
parent checkpoint. These commands cover 0132–0139.

```bash
analysis=scripts/analysis/ar12_taiga
for parent in 94 67
do
    python -I "$analysis/fit_channels.py" "$parent" branch 64 32
done
python -I "$analysis/fit_channels.py" 94 middle 32
python -I "$analysis/fit_compact.py" 65 --depth 0
python -I "$analysis/fit_compact.py" 94 --depth 1
python -I "$analysis/fit_compact.py" 65 --depth 1 --skip
```

For Medium, [select whole blocks](../../src/stdev/pipelines/taiga/depth.py)
on the two-call WiT continuations. Fit against the final sampled
latent with the same noise and context. Removing adjacent pairs
preserves the alternation of window offsets. Each run file records
the selected original layer numbers. Use the skip and depth
[initialization](transport_v8.py) for these trials and standard
transport for later continuations of the same network.

```bash
for parent in 112 113
do
    python -I "$analysis/fit_depth.py" "$parent"
    python -I "$analysis/fit_gains.py" "$parent"
    python -I "$analysis/fit_velocity_output.py" "$parent"
    python -I "$analysis/fit_medium_inputs.py" "$parent"
done
python -I "$analysis/check_depth.py" 112 113
```

### Perceptual and color checks

After measuring latency, add `--fidelity` to the
[paired replay](../../scripts/analysis/ar12_taiga/runtime.py)
with `--paired`, or to the
[package benchmark](../../scripts/analysis/ar12_taiga/confirm.py).
This computes AlexNet LPIPS on each full image and blockwise
CIEDE2000 color error on sRGB means pooled over 32 × 32 pixels.
The replay resets the decoder RNG to the chosen seed after
constructing the network. Verify these extra metrics with
[the parity test](../../scripts/analysis/ar12_taiga/check_full_reference.py).
They are independent of the VGG and DINOv2 losses.

Older Axis replays can be supplemented as follows. Supply only
optimized BF16 graph results at seed 917 with the default sampler.
The script checks the PSNR of every regenerated image against
the corresponding measured value before publishing the new arrays.
Run [the texture comparison](../../scripts/analysis/ar12_taiga/stratify.py)
again on the two labels to refresh the paired display. The five
quintiles are defined by the original images. Report candidate
minus reference and the fraction with strictly lower error.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/check_full_reference.py"
for source in h3 flux
do
    python -I "$analysis/full_reference.py" "$source"
done
for number in 86 88 106 112 128
do
    python -I "$analysis/full_reference.py" h3 --run "$number"
done
for number in 87 89 105 113 129
do
    python -I "$analysis/full_reference.py" flux --run "$number"
done
```


Use [the training path report](../../scripts/analysis/ar12_taiga/training_path.py)
to list the required initial models, projections, preflights and
training launches. Its [consistency check](../../scripts/analysis/ar12_taiga/check_training_path.py)
compares all available training manifests to their immutable plans.
For the shortened predictors the plans pin the retained block IDs
and their gains. Only [the final readout fit](../../scripts/analysis/ar12_taiga/refit_inputs.py)
needs to be rerun against a new instance of the parent weights.
The velocity projection refit is diagnostic only. The combined
input fit gave better RGB fidelity across the two latent spaces.

### Rebuild the deployed score tables

After model selection, [replay_selection.py](../../scripts/analysis/ar12_taiga/replay_selection.py)
reconstructs the export, quality, timing and large-image commands.
Use seeds 917, 6129 and 9337 on each set when a model samples
texture noise. The stock baseline and direct decoders need only
917. Use the full-reference statistics on the first seed for
each model. The verifier checks the source, graph options, weights,
sampler and all paired results. The Markdown tables come from
the same measurements as the viewer. They include separate
4KLSDB scores, image-level errors, ranges across seeds,
median and p95 timings and peak memory at 4K and 8K. After all
three noise seeds, run the `variation` stage in the
[replay procedure](../../docs/pipelines/taiga.md#reproduce-a-selection).
This stage requires the recorded RGB arrays on the benchmark host.
The scorecard itself uses only their compact summaries.

For the direct latency comparison, include the small FLUX.2
decoder from BFL and the corresponding madebyollin reference
alongside stock and the three Taiga models. The replay script
loads these automatically for the timing stage. Match the graph
reference weights and sampler to the original Axis measurements.
The separate paired accuracy tables use the eager native results.
Report five blocks of 31 synchronized decodes per method after
warmup on one card per encoder. Reproduce the additional comparison
between the faster candidates before selection as follows.

```bash
for trial in {190..195}
do
    python -I scripts/pipelines/taiga/export.py "$trial" --trial
done
root=outputs/analysis/ar12_taiga/packages
args=(--name shortlist --capture low medium --optimized --capture-baselines --fused-context --fused-rgb --repeats 5)
python -I scripts/analysis/ar12_taiga/compare_time.py h3 "$root"/run_0{172,174,178,190,192,194}/*.safetensors "${args[@]}"
python -I scripts/analysis/ar12_taiga/compare_time.py flux "$root"/run_0{173,175,179,191,193,195}/*.safetensors "${args[@]}"
```

Prepare the 0172–0179 packages as in the Low width study.
Use the trial directory for this comparison. Deployment packages
have a separate path and can use a different noise scale, step
count or checkpoint.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/viewer.py"
python -I "$analysis/verify_release.py" --local
python -I "$analysis/scorecard.py" --write
```

Run the first line of Python on the benchmark host to import
new measurements. With the resulting phase JSON files, the
latter two commands also work offline without local weights
by omitting `--local`. The generated report lives in
`outputs/analysis/ar12_taiga/taiga_scores.md`.

### Returning the Low projection in independent storage

Beginning with 0130/31, the `context_rgb` benchmark uses
`fresh_rgb=true`. The CUDA graph ends after the last hidden
feature map. The final RGB projection writes a new tensor
on the calling stream and the graph replay lock includes
this operation. The earlier `context_rgb` timing cloned RGB
after the complete graph. Compare them on full training
images and a non-square crop as follows.

```bash
python -I scripts/analysis/ar12_taiga/check_projection.py 130 131 --repeats 9 --tag compare
```

The test checks exact pixels and strides while alternating
two CUDA streams, keeping every previous result alive. The
per-call workspace still covers the new RGB tensor. The
smaller graph pool depends on the allocator and model.

### Transfer of intermediate features and host-resident state

For the Low preview, [pool the global descriptor](../../src/stdev/pipelines/taiga/direct.py)
over all input tiles at stride 16 with FP32 accumulation.
For a full spatial map, stream each convolution in tiles with
its padding neighborhood. Keep statistics over the complete
image. In stochastic decoders the wide feature grids can live
in ordinary or pinned CPU RAM. Each stage of several blocks
requires overlap, with each block keeping only what the next
needs. Longer stages trade fewer host copies against more
computation on overlaps. The [GPU comparison](../../scripts/analysis/ar12_taiga/check_host.py)
uses the same noise field, real 4K frame and 512-pixel cores
at every setting. It checks exact agreement before timing
the two transfer methods at four blocks per stage.

```bash
analysis=scripts/analysis/ar12_taiga
packages=outputs/analysis/ar12_taiga/packages
python -I "$analysis/check_host.py" --cpu
python -I "$analysis/check_streamed.py"
python -I "$analysis/check_host_direct.py" "$packages"/run_00{67,88,89,94}/*.safetensors
python -I "$analysis/check_host.py" 78 --groups 1 2 4 6 --repeats 2 --tag study
python -I "$analysis/check_state.py" "$packages"/run_0078/*.safetensors --pin --large --tag study
python -I "$analysis/check_state.py" "$packages"/run_0094/*.safetensors --large --tag study
```

The last two commands use [fully offloaded state](../../scripts/analysis/ar12_taiga/check_state.py).
The output image and input codes stay in CPU RAM. Inspect the
`4K and 8K · CPU state` option in the HTML large-image panel.
The 4K photo has a full-frame reference. At 8K the input is
a mosaic of the four native encodings. Supply `--portrait`
to reverse the geometry. By default one cold call measures the
peak. With `--repeats 2`, warm up once before measuring two
calls per geometry. For exact noise matching draw on CUDA
before the measured region and supply the field on CPU.
Use `--pin` on stochastic decoders only. The ordinary
`check_uhd.py` and `check_8k.py` tests also accept
`--pin-tokens` and `--token-group N` with `--offload-tokens`.
They keep the underlying input and solver state on the GPU.

### Sampling variation within an image

Check the [RGB recorder and variance identities](../../scripts/analysis/ar12_taiga/check_seed_variation.py)
with isolated Python. On the selected stochastic packages, fix
every aspect of inference except the noise seed. Decode each
of the 1,000 inputs at seeds 917, 6129 and 9337. The same process
is applied to the reserved photographs after weights are frozen.

For each pixel and channel, estimate the variance from three
samples. Average the squared differences over all three distinct
pairs of draws and divide by two. This is the usual sample
variance with denominator two. Report RMS differences between
draws at full resolution and after reducing each 32 × 32 block
to its average sRGB color. Estimate the contribution of sampling
to squared error by dividing mean variance by mean squared error
to the original across all three passes. A low value only means
that the variation between seeds is small in this metric.
A deterministic model can still have systematic error.

Keep images paired. For a ratio r of mean variance to mean MSE,
take the per-image influence as (variance − r × MSE) divided by
mean MSE. Report one image-level standard error at fixed seeds
and weights. The estimate does not include uncertainty over
training or noise seeds. Check SHA-256 of every ordered RGB
array and reproduce each stored per-image PSNR within 1e−5 dB
before publishing the table.

### Transferring the preview without Ay labels

Use the screened 4KLSDB arrays in the first training shard.
Export the two parents once, skipping the export commands for
existing files. Pass the resulting target initialization path to
the [training-only diagnostic](../../scripts/analysis/ar12_taiga/preview_start.py)
as `INITIAL`.

```bash
pipeline=scripts/pipelines/taiga
analysis=scripts/analysis/ar12_taiga
base=data/training/taiga_4klsdb_20k
models=outputs/analysis/ar12_taiga/packages
python -I "$pipeline/export.py" 65 --trial
python -I "$pipeline/export.py" 94 --trial
python -I "$analysis/check_preview_transfer.py"
python -I "$pipeline/transfer.py" --name h3 --native "$base/h3_000.npy" --donor-means "$base/flux_000.npy" --package "$models/run_0065/taiga_flux_v1_low_bf16.safetensors" --stem-kernel 5 --match-features --threads 6
python -I "$pipeline/transfer.py" --name flux --native "$base/flux_000.npy" --donor-means "$base/h3_000.npy" --package "$models/run_0094/taiga_h3_v1_low_bf16.safetensors" --stem-kernel 3 --match-features --threads 6
python -I "$analysis/preview_start.py" "$INITIAL" "$LOW_DONOR" --next-rows 37
```

For the transfer reference, omit `--match-features`. Use this
reference with `preview_start.py --screen` in place of
`--next-rows 37` to reproduce the regularization comparison. Keep the
first 512 examples for fitting. The next 64 are for diagnostics.
Use rows 576 through 612 for a separate full-image comparison.
Do not use the native benchmark arrays for any step of this fit.

### Transfer with a native input to the WiT readout

Use the same training split as for the Low transfer. Import the two
one-call packages from 0128 and 0129 in opposite directions. The
predictor passes 32 baseline and residual channels plus 64 learned
features to WiT. The readout also sees the new native means directly.
Export each donor once.

```bash
pipeline=scripts/pipelines/taiga
analysis=scripts/analysis/ar12_taiga
base=data/training/taiga_4klsdb_20k
models=outputs/analysis/ar12_taiga/packages
python -I "$pipeline/export.py" 128 --trial
python -I "$pipeline/export.py" 129 --trial
python -I "$analysis/check_decoder_transfer.py"
python -I "$pipeline/transfer.py" --name h3 --native "$base/h3_000.npy" --donor-means "$base/flux_000.npy" --package "$models/run_0129/taiga_flux_v1_medium_bf16.safetensors" --device cpu --threads 6
python -I "$pipeline/transfer.py" --name flux --native "$base/flux_000.npy" --donor-means "$base/h3_000.npy" --package "$models/run_0128/taiga_h3_v1_medium_bf16.safetensors" --device cpu --threads 6
```

### Supplement an earlier graph replay

Older optimized BF16 replays can acquire LPIPS and color distances
using [full_reference.py](../../scripts/analysis/ar12_taiga/full_reference.py).
Pass the same source, run and any sampler overrides as in the original
record. Use `--fused-rgb` only for replays with both the pooled
descriptor and RGB kernels enabled. Omit overrides that were defaults
in that record. Leave the original timing and FID files in place.

For example, split FLUX.2 0115 with three calls across three idle GPUs.
Each worker skips the draws for the preceding images, aligns the
range to whole benchmark batches and verifies per-image PSNR. Merge
only after every worker succeeds. Omit both `--part` and `--merge`
to perform a single-GPU replay. Rerun the paired analysis afterwards.

```bash
analysis=scripts/analysis/ar12_taiga
job=("$analysis/full_reference.py" flux --run 115 --calls 3 --shift 0.8333333333333334)
workers=()
for index in 0 1 2
do
    CUDA_VISIBLE_DEVICES="$index" python -I "${job[@]}" --part "$index" 3 &
    workers+=("$!")
done
for worker in "${workers[@]}"
do
    wait "$worker" || exit 1
done
python -I "${job[@]}" --merge 3
```

### Which decoder inputs limit transfer?

The [input comparison](../../scripts/analysis/ar12_taiga/transfer_paths.py)
uses rows 512 through 575 of the first screened training shard.
Only rows 0 through 511 were used for calibration. For each
direction, pass the corresponding initialization and its original
BF16 donor package. Compare High with a donor from 0078 or 0079
and one-call Medium with 0128 or 0129.

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -I scripts/analysis/ar12_taiga/transfer_paths.py "$INITIAL" "$TAIGA_DONOR" --write
```

The first endpoint uses only new-encoder means. For the other
conditions, substitute one or more original fields from the
corresponding donor image. The last endpoint uses only donor
fields. Hold the predictor, RGB readout and input draws fixed.
Check the first batch against both separate implementations.
The diagnostic uses FP32 on CPU and seed 2917. Compute the
full-frame conditioner, render a 512² center crop and measure
the middle 384² after clipping but before quantization. Each
swap is a diagnostic intervention that requires both encoders.
Only the first endpoint is usable for the new source at inference.

### Matching regional averages in the base projection

The [spatial comparison](../../scripts/analysis/ar12_taiga/base_calibration.py)
uses the same pairs and diagnostic slice as the input substitution
study. Fit a separate 3×3 projection for each weighted least squares
objective. The point target is a packed standardized donor base on
the native lattice, sampled every third position. Form the additional
normal equations from spatial averages of the full, zero-padded
patch features and their targets. Average over the complete frame
or within non-overlapping 64² image regions. Keep each subpixel
phase separate. Normalize each term by its count of observations,
add the weighted terms and leave the absolute ridge at 1e−5.
Only the existing convolution weights and biases change.

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -I scripts/analysis/ar12_taiga/base_calibration.py "$INITIAL" "$TAIGA_DONOR" --write
```

The program checks that the local estimate agrees with the original
input fit. Choose the additional term using training images only.
To check its stability on the next 37 training rows, add
`--first 576 --count 37`. Both sets may later enter training.

### Projection and residual kernels for the narrow previews

Use the [feature check](../../scripts/analysis/ar12_taiga/check_features.py)
with the [candidate convolution](../../scripts/analysis/ar12_taiga/feature_projection.py).
Restore all parent weights and any required widths before running.
The initial search compares kernel shapes with the calibrated
weights before RGB tuning. The follow-up checks the two promising
operations after training. Each test uses 37 full training inputs,
starting at index 576. Compare fixed BF16 weights and the full
1024² graph, including the context, input and output operations.
Keep the original reports in `outputs/analysis/ar12_taiga/fusion`.
Use new paths or a fresh output directory to repeat a study.

```bash
script=scripts/analysis/ar12_taiga/check_features.py
TRITON_INTERPRET=1 python -I "$script" cpu
python -I "$script" shape
python -I "$script" compile
python -I "$script" run
python -I "$script" trained 132 137 174 175 176 177 178 179 --blocks 11
```

For parallel execution, split either the case indices 0–7
after `run` or the run list after `trained` across GPUs.

### Predicting a frame-specific correction

Use [base_descriptor.py](../../scripts/analysis/ar12_taiga/base_descriptor.py)
to predict a separate change for each frame. Use the original base
fit, then predict channel offsets using the native means or a wider
descriptor containing means, standard deviations and high-pass RMS.
For the latter subtract a 2×2 cell average on the native grid. Also
compare joint gain and bias fits. Center and scale each descriptor
channel from 512 training rows, then apply a ridge coefficient of 0.1
times the average diagonal of its Gram matrix. The two oracle
controls directly read the other encoder's codes for these same
images. Exclude them from deployable methods.

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -I scripts/analysis/ar12_taiga/base_descriptor.py "$INITIAL" "$TAIGA_DONOR" --write
```

Use the same first 64 calibration checks, followed by the same 37
with `--first 576 --count 37` if needed. Hold all model weights,
frame selections, crops and seeds fixed as in the spatial study.

For a one-call transfer, add `--frame-affine` to either
[WiT transfer](#transfer-with-a-native-input-to-the-wit-readout)
command. The [frame fitter](../../scripts/pipelines/taiga/frame_fit.py)
installs a trainable gain and bias after the base projection. Use
the uncorrected donor when fitting. The initializations differ in
network metadata and therefore in their filenames. Keep both.

```bash
python -I scripts/analysis/ar12_taiga/check_frame_transfer.py "$LOCAL_INITIAL" "$AFFINE_INITIAL"
```

This check reads two full latent regions from the first training
shard and uses CPU FP32. Confirm that the crop uses the frame
descriptor, that the starting weights agree elsewhere, and that
streaming a full prediction with or without host state agrees with
ordinary decoding.

### Gated residual and conditioning fusion

On RTX 5090 with the recorded raw weights, run the
[gated update comparison](../../scripts/analysis/ar12_taiga/check_gates.py)
on one free card. It checks both branches of 16-block predictors.
Check the complete path even if the skip outputs agree exactly.
The full tests use the first three available training images
for numerical checks. Each invocation creates a new file under
`outputs/analysis/ar12_taiga/fusion` and refuses to overwrite one.

```bash
for number in 576 1152 106 105 112 115
do
    python -I scripts/analysis/ar12_taiga/check_gates.py "$number"
done
```

### Repeating the Low sweep

Export each raw model with `--trial`. Use one free GPU per
encoder for all five blocks. In Bash the two commands below
measure the H3 and FLUX.2 sets, including both versions of stock.

```bash
root=outputs/analysis/ar12_taiga/packages
args=(--name low_sweep --capture low --optimized --capture-baselines --fused-context --fused-rgb --repeats 5)
python -I scripts/analysis/ar12_taiga/compare_time.py h3 "$root"/run_0{130,132,134,136,138,172,174,176,178}/*.safetensors "${args[@]}"
python -I scripts/analysis/ar12_taiga/compare_time.py flux "$root"/run_0{131,133,135,137,139,173,175,177,179}/*.safetensors "${args[@]}"
python -I scripts/analysis/ar12_taiga/phase_groups.py {172..179} --fused
```

Run the standard and fused graph comparisons with
`--paired --fidelity` before deriving their phase or LPIPS
summaries. The dedicated timing test only requires the packages.

### Comparing transferred initializations across sizes

Use the untrained starting points of 0200/01 and 0202/03.
Rebuild both Medium initializations per encoder with six CPU
threads and the same native arrays. The comparison requires
exact equality of every shared tensor. Keep the manifests from
the full five-source adaptation and use the eligible auxiliary
training rows only.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/adaptation_data.py"
for source in h3 flux
do
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -I "$analysis/mixed_alignment.py" "$source" --write
done
```

Select 16 images per source and size with seed 11573. Use the
same images from 4KLSDB, ReLAION, Danbooru and Prism for both
encoders. Each source supplies square 512 and 768 images, plus
512 × 768 and 768 × 512 rectangles. Use the full conditioning
grid, one prediction on a central 512² region and the central
384² for scoring in RGB. Replay paired noise on CPU in FP32.
Use the two saved RGB digests to verify that the targets match.

### Unfreezing the High base in transfer

The matched trials 0204–0207 use the same flow donor, input
projections, recipe and seed as the corresponding 0196/97.
They use a 30-minute clock and a peak rate of 2e−5. For 0206/07
the original 3×3 projection can learn. The equivalent portable
adaptation flag is `--train-alignment`. Verify the settings,
including the optimizer warmup, with the full mixed data.

```bash
python -I scripts/analysis/ar12_taiga/check_settings.py --data {200..207}
python -I scripts/analysis/ar12_taiga/check_training_path.py
```

### Generated image check

Use the same weight snapshots as the native VAEs. This separate
diagnostic uses text-to-image outputs without any input image.
The [sampler](../../scripts/analysis/ar12_taiga/generated_inputs.py)
makes 12 scenes at approximately one megapixel and four larger
stress cases. Use the same subjects, seeds and pixel sizes for
each generator. Each generator uses its own released latent layout. H3 encodes its prompts first, releases the text
encoder and runs the native six-step denoising blocks. CPU BF16
sampling avoids contention with the GPU training jobs. Use a host
with enough RAM for one 33B-parameter component.

```bash
analysis=scripts/analysis/ar12_taiga
python -I scripts/setup/download_models.py --group taiga_sampling
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
OMP_NUM_THREADS=28 MKL_NUM_THREADS=28 python -I "$analysis/generated_inputs.py" flux
OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 python -I "$analysis/generated_inputs.py" h3 --text-only
OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 python -I "$analysis/generated_inputs.py" h3
```

FLUX.2 Klein 4B revision `e7b7dc27f91deacad38e78976d1f2b499d76a294`
uses its normal four-step distilled scheduler. Take the last
normalized diffusion tokens, reverse the packing, apply the same
BF16 affine as the pipeline and require bitwise agreement with
its raw VAE input. MiniMax-H3-Image revision
`8ced60068623def5b74b4d10558117cb61d6482d` uses the release
schedule, denoising and spatial unpacking. Set
`min_generation_area=1024` to keep the requested canvas exactly.
The recorded environment uses Diffusers 0.43.0 and Transformers
5.27.1. Exact samples may change with precision and hardware.

After freezing the selection and writing the package manifest,
run each of these jobs on a free GPU. Inspect the four lossless
reconstructions for artifacts in matched regions. The
[review](../../scripts/analysis/ar12_taiga/generated_check.py) uses
the actual generated inputs and one clean-mean control obtained
from stock. Use the selected optimized CUDA graphs for
each input shape. Record BF16 results at seed 917 plus scene
index and repeat stochastic decodes at 6129 plus scene index. For scene
zero and the four larger cases compare the graph to uncaptured
optimized inference and, separately, a 512-pixel tiled decode
with the same noise against the uncaptured full frame.

```bash
python -I "$analysis/generated_check.py" flux
python -I "$analysis/generated_check.py" h3
python -I "$analysis/generated_view.py" --publish --bundle outputs/analysis/ar12_taiga/taiga_generated.zip
python -I "$analysis/viewer.py"
```

For an exploratory package use `generated_check.py SOURCE --device cpu --trials HIGH MEDIUM LOW --stop 1`
with three trial IDs whose exports have the matching effort tags.
Use `generated_view.py --preview --publish` to show these earlier
images during training. The final and preview data are separate.
The gallery is at `outputs/analysis/ar12_taiga/generated.html`.
The controls keep the location fixed between the actual diffusion
sample and re-encoding, and can reveal stock in all panes at once.

### Detail measurements and the crossed seed study

Besides the main 16 scenes per generator, cross three prompts
(portrait, tea tin, fog) with the seeds 404, 7583 and 99281
at 1024² and 2048². Four of the 18 cells are already part of
the main set. This adds 14 samples per generator. The design
checks whether spatial patterns shared across unrelated prompts
become localized changes relative to stock. Reuse the embeddings
and full sampler settings. The three independent prompts share
the same canvas only within a size. The decoder draws are
different for every input, including a second draw to check
their influence. Keep these samples out of all fits.

Run the following after sampling the main suite. The sample
step also works in parallel with sampling the main suite, as
long as all three H3 prompt embeddings are already available.

```bash
analysis=scripts/analysis/ar12_taiga
OMP_NUM_THREADS=28 MKL_NUM_THREADS=28 python -I "$analysis/generated_cross.py" sample flux
OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 python -I "$analysis/generated_cross.py" sample h3
OMP_NUM_THREADS=28 MKL_NUM_THREADS=28 python -I "$analysis/grain_prompts.py" sample flux
OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 python -I "$analysis/grain_prompts.py" sample h3
for source in flux h3
do
    python -I "$analysis/seed_imprint.py" "$source" --latents --write
done
```

The following commands use the selected packages after the
main GPU check. The response study uses uncaptured optimized
BF16 with explicit noise. It changes the noise scale or moves
the input partway toward the normalized mean of the stock image.
The earlier CPU pilot uses the same script with `--preview`
on the first four scenes only.

```bash
for source in flux h3
do
    python -I "$analysis/generated_response.py" "$source" --indices 0 1 2 3 12 13
    python -I "$analysis/generator_noise.py" "$source" --indices 0 1 2 3 12 13
    python -I "$analysis/generated_cross.py" decode "$source"
    python -I "$analysis/grain_prompts.py" decode "$source"
    python -I "$analysis/seed_imprint.py" "$source" --write
done
python -I "$analysis/generated_view.py" --publish --with-cross --with-grain
python -I "$analysis/generated_summary.py" --with-cross --with-grain --with-noise --write --inputs outputs/analysis/ar12_taiga/taiga_generated_latents.zip
python -I "$analysis/viewer.py"
```

The extra views keep the same position while changing the
generator, seed or prompt at a given scale. The sample archive
contains normalized NCHW test inputs and their original
metadata. The code fields use FP32 storage. FLUX.2 also has a
raw BF16 pipeline input stored as FP32. The release archive
verifies the digest of each sample. Keep the original software
versions to validate the exact generation metadata.

For the [smooth-region probe](../../scripts/analysis/ar12_taiga/generated_detail.py)
use nonoverlapping 16 × 16 cells with a pooled within-channel
standard deviation below six levels in both stock versions.
Compare RMS gradients on both axes, pooled over the eligible
cells of each frame. Measure a local two-pixel checker as
the signed mean of the two positive and two negative diagonal
phases of each 2 × 2 block, per color channel and cell. This
is a narrow test for the shortest repeating pattern. Other
patterns can raise gradient amplitude without raising this one.

For [seed matching](../../scripts/analysis/ar12_taiga/seed_imprint.py)
take native codes minus a 3 × 3 neighborhood average before
any packing. Compare centered cosine similarities at fixed
coordinates. Use the intersection of both smooth masks for
the RGB comparisons. Compute the mean RGB deviation from
stock per cell, subtract the 5 × 5 local mean and remove gray
to represent local color errors. The texture field is the
difference from stock in cell RMS gradients. Center each
channel on the compared positions before computing cosines.
Use different prompts for all 27 pairs at each resolution.
Subtract the average over 18 different-seed pairs from that
over nine matched pairs. The comparison rank enumerates
all 36 relative relabelings of the seeds within each prompt.
Pairs share images. Treat the results as descriptive evidence.

### Sampling variants on the long runs

Use the recorded runtimes and weights for the main and
intermediate replays. For the additional inference checks on
final raw weights run the following once, distributing complete
commands across free GPUs. Each invocation uses the original
Axis set, null HFF, the normal RGB path and seed 917. Use the
unmodified optimized graph of that run for comparison.

```bash
python -I scripts/analysis/ar12_taiga/runtime.py 188 --checkpoint model --paired --graph --optimized --fidelity --correction 0.9
python -I scripts/analysis/ar12_taiga/runtime.py 188 --checkpoint model --paired --graph --optimized --fidelity --calls 3 --shift 1.3333333333333333 --correction 0.55
python -I scripts/analysis/ar12_taiga/runtime.py 188 --checkpoint model --paired --graph --optimized --fidelity --calls 4 --shift 2.0 --correction 0.55
python -I scripts/analysis/ar12_taiga/runtime.py 188 --checkpoint model --paired --graph --optimized --fidelity --noise 1.1
python -I scripts/analysis/ar12_taiga/runtime.py 188 --checkpoint model --paired --graph --optimized --fidelity --correction 0.55
python -I scripts/analysis/ar12_taiga/runtime.py 189 --checkpoint model --paired --graph --optimized --fidelity --calls 4 --shift 1.25
python -I scripts/analysis/ar12_taiga/runtime.py 189 --checkpoint model --paired --graph --optimized --fidelity --noise 0.75
python -I scripts/analysis/ar12_taiga/runtime.py 189 --checkpoint model --paired --graph --optimized --fidelity --calls 5 --shift 1.6666666666666667
python -I scripts/analysis/ar12_taiga/runtime.py 189 --checkpoint model --paired --graph --optimized --fidelity --correction 0.4
python -I scripts/analysis/ar12_taiga/runtime.py 189 --checkpoint model --paired --graph --optimized --fidelity --calls 2 --shift 0.6666666666666666 --correction 0.77
python -I scripts/analysis/ar12_taiga/runtime.py 189 --checkpoint model --paired --graph --optimized --fidelity --correction 0.7
python -I scripts/analysis/ar12_taiga/runtime.py 190 --checkpoint model --paired --graph --optimized --fidelity --correction 0.55
python -I scripts/analysis/ar12_taiga/runtime.py 190 --checkpoint model --paired --graph --optimized --fidelity --correction 0.9
python -I scripts/analysis/ar12_taiga/runtime.py 191 --checkpoint model --paired --graph --optimized --fidelity --noise 0.75
python -I scripts/analysis/ar12_taiga/runtime.py 191 --checkpoint model --paired --graph --optimized --fidelity --calls 2 --shift 0.6666666666666666 --correction 0.77
python -I scripts/analysis/ar12_taiga/runtime.py 191 --checkpoint model --paired --graph --optimized --fidelity --calls 4 --shift 1.25
python -I scripts/analysis/ar12_taiga/runtime.py 191 --checkpoint model --paired --graph --optimized --fidelity --correction 0.4
python -I scripts/analysis/ar12_taiga/runtime.py 191 --checkpoint model --paired --graph --optimized --fidelity --correction 0.7
python -I scripts/analysis/ar12_taiga/runtime.py 191 --checkpoint model --paired --graph --optimized --fidelity --noise 0.5
python -I scripts/analysis/ar12_taiga/runtime.py 194 --checkpoint model --paired --graph --optimized --fidelity --noise 1.1
python -I scripts/analysis/ar12_taiga/runtime.py 195 --checkpoint model --paired --graph --optimized --fidelity --noise 0.75
```

### Matched local changes in the seed study

[Repeat the signed-color and mask checks](../../scripts/analysis/ar12_taiga/check_paired_spots.py)
before running the RGB form of the seed analysis. This is
an additional statistic on the same samples. For each pair
keep positions smooth in both originals and both stock
re-encodings. Start with the cell means of the Taiga minus
stock RGB image, subtract the surrounding 5 × 5 cell mean,
and take all six ordered channel differences. Maximize the
smaller of the two changes in the same direction over cell
and direction. For edge strength maximize the smaller of the
two increases in gradient RMS. Use a floor of zero in both
cases. Report the difference in mean peaks for the nine
matched and 18 other pairs at each size. The ranks permute
the identities as in the correlation comparison above.

Select the strongest change in each group of pairs and
read out the re-encoded and second-seed changes in the same
direction at the same location. The generator seed, input,
and decoder seed checks happen before pairing. In the
generated gallery select **Compare generator seeds**, a
resolution, metric, and pairing, then switch between the two
named prompts to inspect the region. Each matched-seed
pair has distinct decoder seeds. The strongest changes in
the two groups have different numbers of opportunities to
occur. Use the average of the per-pair maxima to compare
groups, and the largest examples to guide visual inspection.

### Color and detail on historical photos

Use six originals named in the earlier [H3 study](../../reports/h3_translator/resolution_glitches.md)
for evaluation only. The complete set is available in the
Axis v1 1k source folder. The regular benchmark remains at
1024². For this diagnostic preserve the original aspect
ratio as closely as possible. Resize to one and four million
pixels with each axis rounded to the nearest multiple of 16,
using Pillow Lanczos. Encode once with each frozen VAE as in
the main comparison. Take the native clean mean. Use stock,
the selected Taiga packages and, for H3, the earlier
one-step H3-to-FLUX.2 translator with BFL Small, HFF 0.9,
unit guidance, unit noise and seed 4. Taiga uses seed 917,
the recorded sampler settings and no HFF. This version uses
the STDev VAE wrappers and the development nodes' original
translation sampler. For each effort use the accelerated
full-frame BF16 model and replay 512-pixel tiles with an
identical noise field. Record PSNR and the same local
16-pixel color measure as for the direct generation checks,
both against the resized original. Store the strongest
changes as lossless crops. Also inspect hand-specified
landmarks on two originals at both sizes.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/check_paired_spots.py"
python -I "$analysis/photo_spots.py" h3
python -I "$analysis/photo_spots.py" flux
python -I "$analysis/photo_view.py"
python -I "$analysis/viewer.py"
```

The exploratory H3 CPU run uses the first two portraits,
0106, 0112 and 0172, without tiling. Use
`photo_spots.py h3 --preview` and `photo_view.py --preview`
with the pilot packages. The viewer includes the photo
comparison when its separate HTML has been generated.

### Test both Klein latent conventions

Take the BF16 default pipeline output in addition to the saved
normalized raster sequence. In the generated image check, compare
the released VAE with the input transformed by its own raw affine.
For each selected Taiga package, normalize the BF16 output again
and repeat the captured decode from the identical random field.
Compare to its primary normalized result and to the corresponding
raw-input stock result. The saved sampling transform and its
inverse can have a small rounding difference even when the
packing is exact. Separate it from the larger change produced
by decoding and re-encoding with the native VAE.


### Intermediate prediction and RGB transfer

After 0196/97, use the same screened 37 training frames as for
the independent calibration check. Load the original raw Ay
codes and corresponding native means. Compare the center of a
384² prediction across the two routes. Hold each field fixed
while exchanging the RGB renderer. The trajectory option
checks the same initial translator before and after the
separate stages. Keep per-image results for paired comparisons.

```bash
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24
for source in h3 flux; do
    python -I scripts/analysis/ar12_taiga/transfer_readouts.py "$source" --write
    python -I scripts/analysis/ar12_taiga/transfer_readouts.py "$source" --mode trajectory --write
done
```


### Paired portrait captions

Use [the original two-scale portrait study](../../scripts/analysis/ar12_taiga/grain_prompts.py)
and remove only the final clause requesting soft film grain. Make
six more captions per source counting the three seeds at each
scale. The sampling and replay commands above include this
extension. The comparison pairs the generator seed and both
Taiga seeds within each original and revised caption. Compare
the difference from each image's stock decoder. Do not take a
pixel difference between the two images, since the subject and
framing can move. The 18-cell crossed study per generator
continues to use the three original prompts. It excludes the
revised portraits. The extended archive has 36 unique draws
per generator. These inputs never enter fitting or training.

The response script saves reports and crops under
`outputs/analysis/ar12_taiga/generated/response/`. Use `--write`
only when making a new record for a previously unrecorded
stage. The replay commands above leave the recorded noise
interventions in the research directory unchanged.

### Initial generator noise

The [projection check](../../scripts/analysis/ar12_taiga/generator_noise.py)
uses the same inputs and decoder seed as the response study. Repeat
the initial CPU random draw at the original precision and layout.
Klein uses BF16 in packed coordinates and H3 uses FP32 with a singleton
time dimension. Check the spatial arrangement against an independent
noise field and the observed high-pass correlation. In normalized
latent coordinates, project the difference between the sampled code
and the mean after stock decoding onto the original generator noise.
Subtract that projection, subtract an unrelated field of the same
length, or subtract the orthogonal remainder. Decode each trial with
stock and High. Keep the direct decode and the complete removal of
the difference as endpoints.

Use `--preview` for the shorter CPU pilot. Use `--write` on
both interventions only when collecting a fresh record. The
[summary](../../scripts/analysis/ar12_taiga/noise_summary.py)
checks the input and weight digests and all four endpoint PNGs
against the response study before combining the records. Run
`python -I "$analysis/noise_summary.py"` to print the tables from
the recorded digests. These scalar projections measure a component
of the change. They do not estimate all dependence on the prompt or
seed. Do not change the generated inputs for benchmark or release.

### Comparing partial windows and internal joins

Use the [edge and tile procedure](../../docs/pipelines/taiga.md#check-partial-windows-tile-joins-and-large-image-details).
The primary Axis benchmark and the 72 main generator samples all
have height and width divisible by 64. Check 8 more sampled codes
at 1056² and the same 8 photographs in 7 geometries. The masked
implementation suppresses out-of-frame attention keys and stops
each depthwise convolution at the last true cell. Keep the
original controls. Compare masked full and tiled output with
384- and 512-pixel cores on nine generator samples per source.
Include pinned host state with 512-pixel cores. Reuse the original
draws. Separate outer boundary errors against RGB or stock from
differences across internal tile joins against full decoding.

### Transferring the same translator with and without velocity training

For 0208–0215 start from the calibrated opposite-source predictor
used by 0098/99. Both arms use the 512 training pairs with native
and Ay means and the same fitted context, base and residual scales.
Compare the initial predictor against its raw checkpoint at minute
30 of the original hour-long velocity schedule. Do the comparison
at both 6e−6 and 2e−5 peak RGB learning rates. The extra half hour
precedes the common RGB clock. For each comparison also exchange
the RGB readouts on the same 37 training images as in the earlier
[transfer probe](#intermediate-prediction-and-rgb-transfer).
The two modes refer to the lower and higher RGB learning rates.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/check_settings.py" --data {208..215}
for trial in {208..215}
do
    python -I "$analysis/runtime.py" "$trial" --graph --optimized --paired --fidelity
done
python -I "$analysis/viewer.py"
for source in h3 flux
do
    for rate in lower higher
    do
        OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 python -I "$analysis/transfer_readouts.py" "$source" --mode "$rate" --write
    done
done
python -I "$analysis/readout_report.py" --collect
```

The [table rebuild](../../docs/pipelines/taiga.md#rebuild-the-dashboard-without-weights-or-images)
uses the saved summaries and does not repeat training or inference.

### Comparing transfer at equal training time

Use the same [paired features](#replays-and-uncertainty) and
the original full-set stock replays with `--fidelity`. For
17g compare the 30-minute snapshot of velocity training on
0098/99 against 0208–0211, and the 60-minute final weights
against 0212–0215. For 17f compare 0208–0215 as a factorial
experiment at fixed RGB duration, varying the learning rate
and whether the predictor gets the additional 30 minutes.
Use four corrected calls at shift 1.25, correction 0.55 and
noise 1. These are separate transfer trials after model
selection. Keep the earlier six deployments fixed.

```bash
analysis=scripts/analysis/ar12_taiga
for trial in 98 99
do
    for checkpoint in minute_0030 model
    do
        python -I "$analysis/runtime.py" "$trial" --checkpoint "$checkpoint" --graph --optimized --paired --fidelity
    done
done
python -I "$analysis/viewer.py"
for side in 0 1
do
    if ((side == 0)); then source=h3; else source=flux; fi
    prefix=$(printf 'run_%04d' "$((98 + side))")
    suffix=bfloat16_optimized_graph_917
    half=${prefix}_minute_0030_${suffix}
    full=${prefix}_model_${suffix}
    models=()
    for trial in 208 210 212 214
    do
        models+=("$(printf 'run_%04d_model_%s' "$((trial + side))" "$suffix")")
    done
    python -I "$analysis/paired.py" "${source}_stock_917" "$half" "$full" "${models[@]}"
    python -I "$analysis/stratify.py" "${source}_stock_917" "$half" "$full" "${models[@]}"
    compare_transfer() {
        python -I "$analysis/paired.py" --reuse "$@"
        python -I "$analysis/stratify.py" "$@"
    }
    compare_transfer "$half" "$full" "${models[0]}" "${models[1]}"
    compare_transfer "$full" "${models[2]}" "${models[3]}"
    compare_transfer "${models[0]}" "${models[1]}" "${models[2]}"
    compare_transfer "${models[1]}" "${models[3]}"
    compare_transfer "${models[2]}" "${models[3]}"
done
python -I "$analysis/effects.py" 17f 17g
```

The first 30 minutes of the hour-long velocity schedule have
no final decay. RGB uses its own optimizer, crop sizes and decay.
Equal scheduled time compares practical training routes, with
different numbers of updates. Use the retained image grouping
for the uncertainty estimates.

### Checks at the end of the phase

Use [per-image checks](../../docs/pipelines/taiga.md#inspect-individual-wins-and-difficult-examples)
for recent reconstructions and the decomposition by spatial
scale. Reuse the [masked tiles](../../docs/pipelines/taiga.md#check-partial-windows-tile-joins-and-large-image-details)
for the comparison across arithmetic precision and tile sizes.
With the datasets and run manifests present, verify the
dependencies of every plan and the portable training settings.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/check_ledger.py"
python -I "$analysis/check_training_path.py"
python -I "$analysis/check_settings.py" --data
python -I "$analysis/check_adapt.py"
python -I "$analysis/check_partial.py" cpu
python -I "$analysis/check_tile_regions.py"
python -I "$analysis/check_seed_variation.py"
python -I "$analysis/check_paired_spots.py"
python -I "$analysis/check_borders.py"
```
