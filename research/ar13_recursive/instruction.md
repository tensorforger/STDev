# Autoresearch 13 · Steppe-AyVAE-Recursive

Improve the existing Steppe 2.0 checkpoints in their existing architectures. The user confirmed that translated
2× and recursive 4× patch FID take priority. Measure fidelity and standalone translation alongside them.
The entire AyVAE and every native codec stay frozen. AR11, AR12 and [Q013](../questions/q013_taiga_components.md)
are read-only references. See [the running log](log.md).

## Budget and scope

Eight RTX 5090 GPUs, one per training run, about 24 hours starting 2026-12-24 14:54 UTC. Use matched update
counts within comparisons, separate shorter screens from long candidates, and record actual wall time excluding
graph capture and warmup. Adapt round lengths as evidence accumulates. Leave time for full validation.
Start with both the four-call and one-call translators for the 11 release sources and the one-call Ay upscalers
at 500M, 100M and 20M. Keep the original parameter counts, conditioning interface and calibration tensors.
Only translators and upscalers can change in the delivered models. The training-only critic follows AR12.

### Direction change · 2026-12-25 01:06 UTC

After the city zoom the user requested a focus on the upscaler's resistance to translator errors and
its own accumulated errors. End translator training after the completed studies. Keep those checkpoints
for compatibility and as a separate point of comparison. From round 14 use a released, frozen translator
for the primary comparison and change only the one-step Ay upscaler. Compare across all three sizes.
The original Axis v1 1k 2× and 4× tests and selection priorities remain fixed. Supplement them with 8×
and 16× tests from smaller inputs on the same images, together with repeated center zooms from 1024².
The zooms test stability. They do not supply ground truth for new fine detail.

### Machine cutoff · 2026-12-25 12:14 UTC

The remaining machine allocation changed to about one hour. Preserve the three round 19 EMAs with
the full Axis results and the 22 optional translator exports. Keep the eight primary measurements per
round 20 model. Drop its extra evaluations and the proposed repeated-corruption study. Use round 21
to calibrate only the manual HFF projection. Run its first two pilots alongside round 20 on GPUs 5 and 6,
then the two 500M variants on GPUs 2 and 3 after those devices finish round 20. Smoke each pair first.
Time from overlapping runs measures wall time and does not support throughput or latency comparisons.
The original benchmark and ranking priorities remain fixed. State the extent of final validation explicitly.

## Inputs

1. Restore the SHA-checked translator EMAs and original Ay snapshots with
   `python -I scripts/analysis/ar13_recursive/restore.py`. Use the exact native VAE wrappers.
2. Prepare AR11 Axis RGB, the AR12 disjoint 4klsdb holdout and the AR12 screened mix.
   `python -I scripts/data/encode_ar13.py --prepare` verifies the reference digest and all 1,000 low images.
   Repeat with `--holdout`. Pass `--sources h3image flux2 wan21 ay` on both splits and
   `--sources qwen ming sdxl flux1 sd15 sd35 kvae30 dinac3` on Axis. Parallelize across devices.
3. `python -I scripts/data/recursive_mix.py` selects 8,192 square 1024, 4,096 square 768 and 4,096 square 512
   targets from screened 4klsdb, ReLAION, Danbooru and Prism rows. It also prepares 2,048 original transparent
   Prism layers and reserves 256 separate layers. No benchmark images train any component. Half and quarter
   scale use successive bilinear resizes, with premultiplied colors for opacity.
4. `python -I scripts/data/encode_recursive_mix.py --materialize` prepares the full-size translation subset.
   Run the same entry point with the source groups above and `--modes low quarter alpha high`. Store ordered
   FP16 posterior means under `data/training/recursive_mix`. The quarter-scale anchors are H3, FLUX.2, Wan and
   direct Ay. The full-size subset is the first 2048, 2048 and 4096 images of the respective target pools.
   Training can also use all original AR12 mixed rows and frozen native-codec round trips of these same images.

## Evaluation

`python -I research/ar13_recursive/evaluate.py --routes h3image:2:1:100 h3image:4:1:100` evaluates
source, scale, translator calls and upscaler size. Optional fields select translator and upscaler run numbers,
corruption, seed and weights. Reuse the same renderer for stock and tuned weights. Report the full Axis v1 1k
at 1024², the native posterior mean at 1024, 512 or 256 respectively, translate once, then apply the same
one-step upscaler zero, one or two times in latent space. Use the frozen High decoder, null HFF, guidance 1,
unit Gaussian starts, zero translator opacity noise and corrected four-call stepping (shift 1.25, correction .55).
The 1× translator uses a generator seeded at 917. Enlargements use the release convention of seed 917 per
translation and the image index for the 2× Gaussian. Add 100,000 per additional scale. Round RGB to bytes.
Track whole FID, mean PSNR, AlexNet LPIPS, color, texture, boundary and flat-region errors, batch-one latency
and workspace. Use the same random starts within a pair. Recheck key routes with additional seeds and on the
second 1,000-image set. For transparent images, measure the alpha channel and composites over black and white.

A fixed 192-image prefix is a screening benchmark with its own real statistics. Its FID values are compared
only to the same prefix. Differences within observed seed variation are ties. Full comparisons use all 1,000
images. Preserve [the release comparison](../../reports/ayvae/release_benchmark.md) as historical context.
The table lists its clean 2× patch FID references with High for Ay and the small decoder for native Steppe.

| Source | Steppe 1.x 200M | Steppe 1.x 20M | Steppe 2.0 500M | 100M | 20M |
|---|---:|---:|---:|---:|---:|
| H3 via FLUX.2 or Ay | 3.863 | 4.505 | 6.387 | 6.325 | 7.542 |
| FLUX.2 | 1.711 | 2.175 | 2.045 | 2.072 | 2.991 |
| Wan 2.1 | 4.179 | 6.000 | 2.990 | 2.971 | 3.952 |
| Ay direct | — | — | 1.456 | 1.522 | 2.370 |

## Rules

- Each run implements `Experiment` through `interface.py`. Save an immutable numbered run file and name
  the parent, one change, measured wall time and outcome. Use versioned trainer modules for follow-up arms.
- Write checkpoints, training trace, TensorBoard and benchmark metrics under
  `outputs/research/ar13_recursive/run_NNNN/`. Keep scratch under `dev/ar13_recursive`.
- Use `research/infra/start_round.sh ar13_recursive 0000 0001 ... --smoke` first, then launch in a detached
  terminal with exception and exit notification. Do not poll. Keep benchmark, split, interface and launcher fixed.

## Key questions

1. Does the Q013 translator-only recipe transfer to the smaller students, other latent spaces and 2× chains?
2. What changes if a 2× objective updates just the upscaler, just the translator, or both together?
3. Compare training on real previous predictions with their aligned 4× targets against an additional recursive
   step beyond the target. Adapt [OracleZoom](https://arxiv.org/html/2609.06490v3) through a cross-scale
   constraint and a learned prior on plausible detail. Test what remains after further recursions.
4. Does a native encode, perturbation, native decode, re-encode, translation and upscale sequence improve restoration?
   Check clean inputs, unseen corruption and generated inputs for regressions.
5. Which changes work at all three student sizes and across source families? Preserve useful weights even when
   a specialized model must remain separate. Deliver reloadable checkpoints with manifests and explicit caveats.
