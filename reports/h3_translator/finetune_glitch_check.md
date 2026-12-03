# H3 -> FLUX.2 translator fine-tunes through the glitch tests (2026-11-30)

Checks of the four 30 min fine-tunes of `reports/h3_translator/finetune_variants.md` against the base
`h3_translator_v1` with the glitch tests of `reports/h3_translator/resolution_glitches.md` /
`reports/h3_translator/weight_editing.md`. All multi-step models, 30 steps, shift 2, hff 0.9, seed 4. Scripts in
`scripts/analysis/h3_glitches/`: `teacher_eval.py` (spots, real photos), `tile_structure.py`, `flux_context.py`,
`block_swap.py`, `feature_divergence.py`.

## Is the resolution fine-tune better? Yes, consistently

Labelled glitch spots (12 visually confirmed spots on 2-4 MP H3 generations, whole image translation; latent spot
excess against the FLUX.2 encoded H3 decode, lower is better):

| model | spot excess sum | visual |
|---|---|---|
| base | 460 | all glitches present |
| **resolutions** | **97 (-79%)** | lip, watch, ring, shoulder, purple hair, teal jeans, chin, green wall, rainbow hair gone; hair sheen and purple bag reduced |
| input_noise | 337 (-27%) | glitches present, slightly weaker |
| mlp_base | 391 (-15%) | glitches present |
| random_init | 167 | mostly gone but blurry (the metric favours blur) |

Real photos against ground truth (16 px tokens with dE > 6 per MP, FLUX.2 oracle decode; 100 Axis 1024 photos, 7
high resolution photos at ~1 / ~4 MP):

| model | Axis 1024 | photos 1 MP | photos 4 MP |
|---|---|---|---|
| base | 2.51 | 25.4 | 13.7 |
| **resolutions** | **2.29** | **19.3** | **8.6** |
| input_noise | 3.65 | 28.6 | 20.2 |
| mlp_base | 57.9 | 120 | 107 |
| random_init | 355 | 325 | 265 |

The resolution fine-tune is the only variant better than the base on real photos (-24% / -37% at 1 / 4 MP, lower
flat region tails at 1024); the closest control (input_noise: same regime, LR, steps, decay, 1024 crops) is slightly
worse than the base. Both use the same linear base, so the colour corrections needed are identical, yet the resolution
model fails less at every base error level (4 MP, base dE 3-6: 7.4 vs 17.6; 6-10: 12.5 vs 33.6, x1e-4): the learned
correction itself became more reliable.

## What changed in the model

- **Same amount of change, different place.** Relative weight change per block is ~4-5% for both the resolution
  fine-tune and the input noise control.
- **The fix lives in the early blocks** (block transplant into the base, 12 spot crops): resolution blocks 0-2 recover
  84% of the fix, blocks 0-5 all of it; block 2 alone 37%, block 3 alone 18%. Blocks 12-17 (which write the colour),
  the source encoder, input conv, conditioning and output head contribute nothing. Redundant: resetting any single
  group to the base keeps ~100%; blocks 3-17 alone give 89% (mostly blocks 3-8; 9-17 alone 14%).
- **Selective at glitch inputs.** Same input, first step: the resolution model's residual stream differs from the
  base equally at spot and normal tokens after blocks 0-1 (1.02-1.08x), then specifically at glitch tokens from block 2
  (1.42x) to 1.6-1.8x from block 3 on. The control changes all tokens almost uniformly (1.03-1.21x).
- **The glitch is decided at the first sampling step.** The sigma = 1 clean estimate already carries the spot excess
  (base 294 vs 299 after 30 steps; resolutions 46 vs 52): a deterministic error of the predicted mean colour (hence
  translator seed independent), not a sampling effect.

So in 2k steps the model learned to interpret the specific local input patterns that trigger glitches differently in
blocks 2-5, upstream of the "going wrong" feature found earlier at blocks 7-9 and of the late blocks that write colour.

## Why "resolution" can matter for a local model

The translator and the H3 encoder are local, but what a local model learns depends on the local statistics of its
training pairs, and three of them changed only in the resolution fine-tune:

1. **FLUX.2 targets are not local.** The FLUX.2 VAE has GroupNorm with whole image statistics and a global
   mid-block attention (encoder and decoder). The same 1024 region of a 4 MP photo gets a 16% different latent (9-19%)
   when encoded alone vs as part of the whole photo; decoded with the same decoder that is a mean dE 2.6 (p99 5.5),
   larger than the translators' remaining error. The pretrain and the other fine-tunes trained on FLUX.2 encodings of
   1024 images; the resolution fine-tune is the only run with whole image targets at 0.6-4.2 MP, and its outputs moved
   toward whole image encodings (low frequency distance -7.5% vs base). This shift is not glitch shaped (equal in flat
   and busy tokens, no preference for the glitch colour axes), so it explains part of the real photo gain, not the
   selective glitch fix by itself.
2. **Local content mix.** Whole frames resized 2.4-6.3x (vs pretrain squares 1.9-3.9x plus ReLAION, AR7 cache
   center squares 3.9x): wider content scale range, whole compositions, 1,884 photos only.
3. **H3 tile layout.** Encoding at many sizes varies the 256 px tile overlaps; but generated latents show no tile seam
   structure (neither at the 1024 phase nor at their own size's seams) and encoded photos only weak seams, so this
   cannot explain the fix on generated images.

Which of 1 / 2 drives the selective early-block change cannot be separated with the existing checkpoints. Decisive
test (feasible on this machine: 100 full resolution 4KLSDB photos in `data/sources/4klsdb_subset/hr`; the base checkpoint
dict can be rebuilt from the safetensors): two 30 min ablations of the resolutions variant, (A) whole image FLUX.2
targets replaced by per 1024 tile encodings (keeps the content mix, removes the target context), (B) 1024 center crops
of the same photos with targets encoded at 1024 (keeps the source photos, removes content mix and context), plus a
plain fine-tune control on (B)'s data.
