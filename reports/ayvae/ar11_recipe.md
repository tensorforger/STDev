# AR11 · AyVAE Steppe training recipe

## 2026-12-15 · Final recommendation after 15 rounds

**Pretrain once, then train the fast upscalers and both translators
in parallel.** Use the original multistep base for each transfer.
Share the full one-call teacher's predictions between the two
compact students. Keep their weights independent. A single file
can still offer three effort levels at inference.

The recommended five outputs use **125.93 GPU minutes**, down
47.5% from 240.06 for the long reference. This includes 30 minutes
of pretraining, 35 for the three upscalers, 30 per translator and
.89 for both output fits. The fitted translators take two calls.
For one call per output, use **130.21 GPU minutes** with
short Qwen RF and direct FLUX.2 plus covariance correction,
or **135.04** with short RF for both. The critical path is
about 65 minutes in each case.
These are sums of the measured stages required to reach each
checkpoint. The comparison excludes benchmark jobs, data setup,
compilation and training warmup. Timing at production size is open.

### Choosing the translator

Use T1 for texture and T0 for closer reproduction of the
source. Qwen in particular loses texture at zero noise.
The fitted options can coexist on the same two frozen networks.
Each projection needs its own calibration.

Axis v1 1k, raw models, inference seed 0, no HFF, 1024² RGB.
Cells give patch FID ↓ / PSNR in dB ↑. Times include **all five
outputs** with the same 0053 upscalers. The native reference
decodes the source without translation.

| Translator option | GPU min | Qwen Image 2.1 | FLUX.2 small |
|---|---:|---:|---:|
| Native reference | — | 2.4406 / 35.84 | .6808 / 36.53 |
| **0016 and 0019, two calls fitted to teacher at T1** | **125.93** | **.8381 / 33.28** | **.7261 / 34.27** |
| 0020 and 0022, one call at T1 after five minutes of RF | 135.04 | .8371 / 33.23 | .7651 / 34.15 |
| 0016 and 0019, two calls fitted to true Ay codes at T0 | 125.73 | 1.6078 / 34.54 | .7572 / 35.23 |
| **0020 short RF at T1, 0058 with covariance fit at T0, one call each** | **130.21** | **.8371 / 33.23** | **.7740 / 35.79** |
| 0020 short RF at T1, 0058 direct at T0, one call each | 130.04 | .8371 / 33.23 | .8186 / 35.93 |
| 0056 and 0058, one direct call at T0 | 125.04 | 1.8108 / 34.29 | .8186 / 35.93 |

T1 uses unit Gaussian input noise. T0 starts from zero.
For direct translation, tune all weights from 0000 for 30
minutes on the standardized residual MSE, at the same rate
and warmup as the ordinary transfer. Use the native 128² grid
for FLUX.2. The two-call T0 fits use 96 training images and
32 additional images for selection. Fit the channelwise Qwen output
at σ=.6 and the shared scalar FLUX.2 output at σ=.8.
Fitting both T1 and T0 projections on the same pair of tuned
networks costs 126.62 GPU minutes including the upscalers.
See the [zero-noise comparison](../../research/ar11_ayvae/log.md#zero-noise-controls).

For a one-call FLUX.2 translator, 0058 plus a
[linear covariance adjustment](../../research/ar11_ayvae/log.md#covariance-correction-depends-on-the-source)
comes within .009 patch FID of short RF, gains 1.64 dB and
reduces ΔE by .69. The adjustment alone costs .14 dB vs raw
0058. Omit it for maximum fidelity. The same adjustment
worsened Qwen. Each compared model had one training seed.

### What to take into production

Use the [0053 training order](#training-order-for-0053) below
as the starting schedule. For a single high-quality upscaler,
stop after 0000 and sample in four calls. For a low-memory
training run keep the minute-25 compact checkpoint before
distribution matching. With that checkpoint the medium and
tiny patch FIDs are 3.0886 and 4.5393 vs 2.7983 and 4.1085
after matching. A memory-saving implementation would also
delay loading the auxiliary models until they are needed.

The candidate widths × depths are 1152 × 24, 576 × 16 and
256 × 14, giving 501.5M, 101.5M and 19.9M parameters.
At fixed image counts [dense arithmetic](../../scripts/analysis/ar11_ayvae/arithmetic.py)
falls from 13.36 to 6.61 EFLOP for the recommended route.
The [memory estimate](#2026-12-15--memory-constraint-on-distribution-matching)
is a reason to profile the largest stage early. Recheck
teacher steps, training lengths and the fidelity of generated
sources at production scale before committing to this split.

## 2026-12-15 · Choice after round 14

The upscaler choice from round 14 stands. The table below
compares the three sizes with the original reference chain
and shows the cost of the two T1 translator options.

### Measured cost and quality

Axis v1 1k, raw weights, T1, seed 0, no HFF. Columns after
time show patch FID, lower is better. All three upscalers
take one call in this table. The two-call translator option
uses a fitted output projection. Other translators take one
call. Times include the pretrain once and any output fitting.
Elapsed time assumes independent branches on the four 5090s.
Both columns exclude compilation, setup and validation.

| Recipe | GPU min | Elapsed min | Full | Medium | Tiny | Qwen | FLUX.2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Long reference | 240.06 | 90.03 | 2.5051 | 3.0809 | 4.1622 | .8141 | .7252 |
| 0029 with two-call translators | 120.91 | 60.45 | 2.4876 | 3.2083 | 4.6419 | .8381 | .7261 |
| **0053 with two-call translators** | **125.93** | **65.03** | **2.5551** | **2.7983** | **4.1085** | **.8381** | **.7261** |
| 0053 with short translator RF | 135.04 | 65.03 | 2.5551 | 2.7983 | 4.1085 | .8371 | .7651 |

0053 gives better compact patch scores than the long reference.
There is a fidelity cost. Medium and tiny lose .15 and .24 dB
and tiny whole-image FID rises from 2.929 to 3.244. Choose
0029 when the full-size one-call output matters most. For the
best measured texture, the base itself scores 2.3476 at 27.8 ms
using four corrected calls versus 2.3533 at 204.7 ms with 30
Euler calls, shift 2. The direct RGB bilinear reference scores
7.3821. These times exclude the VAE.

### Training order for 0053

1. **Pretrain 0000 for 30 minutes.** Use flow matching on the
   calibrated residual over bilinearly enlarged low Ay means.
   Full width 384, depth 12, source width 384, time width 512
   and 8 × 8 shifted windows. Sample logit-normal times.
   Use AdamW at .0017 with 1,000 warmup updates. Keep the
   original raw checkpoint for the two translator branches and
   the real score in step 3.
2. **Train a one-call copy for five minutes.** Match eight
   Euler calls of 0000 at shift 2 with the same Gaussian draw.
   Use .0003, 50 warmup steps and a dedicated decay. This is
   the full branch of 0028 at minute five. The alternate 0029
   route uses four corrected calls instead, shift 1.25, previous
   velocity correction .55, and scratch endpoint students.
3. **Prune and train both compact paths together.** Start 0053
   from the five-minute 0028 checkpoint. Copy structured
   prefixes into 9.89M and 2.65M velocity predictors, respecting
   packed QKV and modulation indexing. The medium network has
   width 192, depth 10, source width 128 and time width 320.
   The tiny network uses 128, 6, 64 and 192. Train for 25 minutes at
   .0017 with 1,000 warmup steps. Reuse each one-call teacher
   target across both students. Reset the optimizer and spend
   five minutes on paired distribution matching at .00005
   with 50 warmup steps. Keep the paired loss and one synthetic
   score update per student update. Start both synthetic score
   models from 0000 at .0001. Share the Gaussian noise draw
   and the uniform scoring time in [.02, .98] across both students. Give equal weight
   to paired MSE and the distribution matching gradient.
   Pruning helps the medium model most. The compact weights
   are independent.
4. **In parallel with steps 2 and 3, tune one translator per
   source from 0000.** Fit a source-specific linear residual
   base on training pairs using 3 × 3 ridge regression. Tune all
   layers for 30 minutes at .0006 with 300 warmup steps.
   Qwen maps 64² to 128² latents. FLUX.2 starts at 128².
   The measured options above use its
   native grid. For the flow model, packing 2 × 2 neighborhoods
   tied in quality over a GPU swap and gave faster one-call inference.
5. **Choose translator latency.** For the lower training cost
   fit two evaluations of 0016 and 0019 to their respective
   30-step trajectories, using 12 training images and two draws
   each, selecting on four others. For 0016 the second
   evaluation is at σ=.5 and the projection is 3 × 3.
   For 0019 use σ=.6 and channelwise weights. For generative one-call
   output, use five minutes of RF from the full translators,
   at .0003 with 50 warmup steps. Targets use four corrected
   calls at shift 1.25, correction .55. The scored short RF
   checkpoints come from longer schedules.

Batch four, AdamW betas .9 and .95, weight decay .01, gradient
norm limit 1. Use second-half linear decay for each completed
student stage. The synthetic score rate is constant. The
[fixed-time export](../../scripts/analysis/ar11_ayvae/family_bundle.py)
stores the three upscalers in 76.53 MiB. Only one size runs at
a time. The [full Axis export check](../../research/ar11_ayvae/log.md#export-verification-on-the-full-benchmark)
found an absolute patch FID change below .003 for every size.
These local research weights assume a fixed condition and time.

### Production decisions still open

The proxy uses 20,000 fixed 4KLSDB crops, 512² sources for
upscaling and matched 1024² images for translation. The proposed
501M / 102M / 20M sizes, HFF, corrupted inputs, generated
sources, other resolutions and alpha all need validation.
Recheck FLUX.2 packing at the larger width. The measured
clock fractions are starting points for length sweeps at scale.

See the [protocol](../../research/ar11_ayvae/instruction.md),
[round log](../../research/ar11_ayvae/log.md),
[comparisons](ar11_pipeline.md) and
[recipe calculator](../../scripts/analysis/ar11_ayvae/recipes.py).

### 2026-12-15 · Memory constraint on distribution matching

At the candidate sizes, [state accounting](../../research/ar11_ayvae/log.md#production-memory-at-the-five-minute-dmd-stage)
puts the current 0053 implementation at 18.55 GiB of weights,
optimizer states and gradients before activations during
DMD. With both full-size auxiliary models resident the proxy
peaks at 22.61 GiB including activations. Keep the extra
export copy off GPU and profile one auxiliary at a time if
memory is tight. That would reduce candidate state alone to
11.08 GiB, with transfer time and peak memory still to measure.
For a lighter implementation the paired-only checkpoint remains
available at 25 minutes.

## Reproducing the recommendation

Use the [data preparation and preflight](../../research/ar11_ayvae/instruction.md#reproduction-on-a-fresh-machine)
through the four references. The RGB target is the raw
`vae_rgb_v1` teacher at step 72,592. All codes are posterior
means. No HFF, input corruption, RGBA supervision or EMA.
The following replaces the example first round on a clean
machine. Run each group after its parents finish.

```bash
set -e
source .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
function run_checked_group() {
    research/infra/start_round.sh ar11_ayvae "$@" --smoke
    research/infra/start_round.sh ar11_ayvae "$@"
}
run_checked_group 0000
run_checked_group 0016 0028 0019
run_checked_group 0053
analysis=scripts/analysis/ar11_ayvae
benchmark=research/ar11_ayvae/benchmark.py
for parent in 0016 0019; do
    python -I "$analysis/fit_full_readout.py" "$parent"
    AR11_FULL_PARENT="$parent" AR11_READOUT=2 python -I "$benchmark" "$analysis/readout_probe.py"
done
AR11_PARENT=0000 AR11_CORRECTION=.55 python -I "$benchmark" "$analysis/solver_probe.py" --steps 4 --shift 1.25 --label short4
python -I "$analysis/family_bundle.py" 0053
```

These commands reproduce the research jobs. The launcher
finishes each 30-minute trial and scores it. Only the first
five minutes of 0028 feed 0053. The remaining 25 minutes
of 0028 train a separate pair of scratch controls. A shorter
implementation can stop 0028 after saving `minute_05`. The
one-call translator alternative adds 0020 and 0022 after
0016 and 0019. Use their `minute_05` snapshots for the short
RF numbers. The learning rate is still on the plateau at five minutes. Keep the 30-minute schedule if reproducing
the early result. Physical placement affects the number of
examples processed on a fixed clock.

For the one-call combination, run 0020 after 0016 and
0058 directly from 0000. The covariance output is a separate
calibration, specific to the original 0058 checkpoint.

```bash
run_checked_group 0020 0058
python -I "$benchmark" research/ar11_ayvae/runs/run_0020.py --checkpoint minute_05 --label early_05
python -I "$analysis/fit_covariance.py" 0058
AR11_PARENT=0058 AR11_COVARIANCE=matched python -I "$benchmark" "$analysis/covariance_probe.py"
```

The [cost calculator](../../scripts/analysis/ar11_ayvae/recipes.py)
requires the reference chain 0000 → 0009 → 0013 / 0015 and
0000 → 0016 / 0019 → 0020 / 0022, in addition to the chosen
outputs and their benchmarks. It verifies the frozen full
path by hashing its tensors. With the complete research
outputs, the following commands reproduce the comparison,
audit the run files and build the offline explorer.

```bash
analysis=scripts/analysis/ar11_ayvae
python -I "$analysis/recipes.py" \
    --recipe fitted 0053:100 0053:20 0053:5 0016/readout2 0019/readout2 \
    --recipe fast 0053:100 0053:20 0053:5 0020/early_05 0022/early_05 \
    --recipe adjusted 0053:100 0053:20 0053:5 0020/early_05 0058/covariance_matched \
    --recipe direct 0053:100 0053:20 0053:5 0056 0058
python -I "$analysis/verify.py"
python -I "$analysis/summary.py" --all-sources --write outputs/analysis/ar11_ayvae/measurements.csv
python -I "$analysis/planner.py"
```
