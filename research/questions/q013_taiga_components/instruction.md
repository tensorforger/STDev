# Q013 · Fine-tuning the Taiga translator and Ay decoder

2026-12-24 · One follow-up to [AR12](../../ar12_taiga/instruction.md).
The approved GPU window runs from 13:32:46 to 14:17:46 UTC.

## Design

Use two sources, MiniMax-H3-Image and FLUX.2. Freeze the source
encoders and consume clean native posterior means. The word
*decoder* in this comparison denotes the 50.8M-parameter Ay High RGB
network after the translator. Start all arms at the released
source-specific Steppe **base** translator and the same Ay RGB
teacher. The FLUX.2 base is smaller than the 502M quality translator.

Reuse the AR12 [H3](../../ar12_taiga/runs/run_0056.py) and
[FLUX.2](../../ar12_taiga/runs/run_0057.py) High architectures,
initialization, losses and data. These plans initialize from the
released pair, without loading the results of 0052/53. Each training
job occupies a single RTX 5090. Each pair has four corrected calls
with shift 1.25, correction 0.55, unit noise and no HFF. Alignment,
normalization and the unused HFF projection stay fixed. When the
translator is trainable, the RGB gradient passes through the final
velocity call, including the source context network. A frozen RGB
decoder still propagates the gradient to its input.

| Training arm | Translator | RGB decoder | Peak model LR |
|---|---|---|---:|
| original | frozen | frozen | no updates |
| translator | train | frozen | 6e−6 |
| decoder | frozen | train | 6e−6 |
| joint | train | train | 6e−6 |
| translator_fast | train | frozen | 2e−5 |

The last row is a learning-rate sensitivity check. It uses the two
otherwise free GPUs. The three matched arms are the primary test.

Use 5,600 optimizer updates under seed 18617. The time budget in the
inherited AR12 plan is unused. Advance LR and critic schedules by
step count in groups of eight, warm up for 256 steps, hold through
halfway and decay linearly to 1% of the peak. Use AdamW with betas
0.9 and 0.99, weight decay 0.01, and norm clipping at 1 across
the trainable model parameters. Train the same three feature critics
independently in each run with peak LR 2.5e−5. The critics can adapt
to each arm. Use RGB L1 with weight 0.65, VGG LPIPS with weight 0.25
and internal Gram coefficient 0.6, DINOv2 moment distance with
weight 0.2 and adversarial weight 0.01. Use the same random shift
on prediction and target for feature losses. No velocity loss.

Use ten frame and crop geometries from the screened AR12 mixture of
photos, additional 4KLSDB, ReLAION, Danbooru and Prism. Limit
supervised pixels per update to 524,288. Exclude Axis and reserved
photos. Warm all ten graphs at zero LR, verify finite losses, gradients
and parameter stability, then reset optimizer state. Fingerprint all
consumed RGB crops, code fields and offsets in order per geometry, the
geometry order, the start and end RNG states and the weights. Use
raw final checkpoints exclusively. Compare by number of updates,
even if one arm finishes faster.

## Evaluation and decision

Use the [AR12 replay](../../../scripts/analysis/ar12_taiga/confirm.py)
on Axis v1 1k at 1024², BF16 eager, seed 917, no HFF. Re-evaluate
the original pair with the identical code path. Include all 1,000
images and all 16,000 non-overlapping patches of 256², rounding RGB
to bytes. Time 31 batch-one decodes after six warmups. Use the
[reserved 4KLSDB photos](../../ar12_taiga/instruction.md#secondary-check-after-model-selection)
as a separate check. Never select a checkpoint on either set.

For each encoder, compare both single-component improvements to the
joint improvement. Report the extra gain from unfreezing each side.
Also assemble the independently trained components, pair the jointly
trained translator with the original decoder, and pair the original
translator with the jointly trained decoder. A penalty from a swap
measures compatibility at the trained weights. Only the training
arms test whether freezing a module gives the other one a chance
to compensate. Patch FID is nonlinear, so express departures from
additivity in units of this metric. Check PSNR and AlexNet LPIPS for
fidelity tradeoffs. Recompute local patch FID sensitivity with paired
image weights. It excludes uncertainty across training seeds.

## Reproduction

Use the AR12 environment, teacher weights and benchmark caches.
For each source substitute `h3` or `flux`. Run one training command
per arm in a background terminal with one visible GPU each.

```bash
source .venv/bin/activate
export TORCH_HOME="$PWD/models/torch" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
source_model=h3
arm=translator
python -I research/questions/q013_taiga_components/train.py "$source_model" "$arm"
```

Once the checkpoints exist, use the same evaluator for every combination.
The paired estimator uses the real ordered patch features of each AR12
confirmation set. Recreate these with `confirm.py --real` and
`confirm.py --real --dataset holdout` if the files are absent.

```bash
analysis=scripts/analysis/q013_taiga_components
for dataset in axis holdout; do
  python -I "$analysis/evaluate.py" "$source_model" \
    "$dataset"/{original,translator,decoder,joint,translator_fast,separate,joint_translator,joint_decoder}
done
for study in early selected cross_selected cross_matched; do
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
    python -I "$analysis/legacy.py" "$source_model" "$study"
done
```

The CPU swaps use 128 unused 4KLSDB photos, a 384² area with
the inner 256² scored, full-frame context, and common noise seed 2981.
Use 0052/53 and 0056/57 raw for the earlier four-call test. For the
selected High pair use 0188 EMA and 0189 raw against their respective
original 0052 and 0059 initializations. Preserve the selected sampling
settings in both the original and trained rows. Keep these crop
diagnostics separate from full-image FID.

The two cross-source checks keep the translator and sampling settings
of the target space. Use the original decoder, the matching fine-tuned
decoder and the one from the other space on exactly the same internal
prediction. This probes interchangeability without further training.

After processing both sources run the paired analysis, archive the
verified measurements and render the standalone viewer. The optional
`--attach` flag also adds one collapsible section to the generated
AR12 viewer. Run it again after rebuilding that page.

```bash
OPENBLAS_NUM_THREADS=10 python -I "$analysis/analyze.py"
python -I "$analysis/archive.py"
python -I "$analysis/dashboard.py" --attach
```
