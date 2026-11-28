# H3 -> FLUX.2 translator glitches: weight-space editing experiment (2026-11-28)

Follow-up of `reports/h3_translator_resolution_glitches.md`. Question: can the 2-4 MP colour glitches of the 1-step
student be fixed by editing exact weights (weight-space programming, arXiv 2611.09382 style: contrast failing vs ok
activations, causal interventions with dose sweeps and random controls, minimal edits, held-out validation), using
gradient descent only as a fitting tool for a fixed, tiny part of the model?

Scripts: `scripts/h3_glitch_analysis/` (ComfyUI venv; production `steppe` package). Edit file:
`scripts/h3_glitch_analysis/assets/neuron_b8_s2.0_q0.995_w100.pt`.

## Setup

- Failure set: 12 visually confirmed glitch spots on 2-4 MP H3 generations (6 dev, 6 held-out; `make_labels.py`),
  5 clean 1024 controls, 8 random preservation crops, an unlabelled pool of 495 random crops of 56 generated latents
  (held-out neighbourhoods excluded), 32 Axis photos for a real image check against ground truth.
- Harness: window aligned 32 x 32 H3 token crops with the node's noise cropped from the full size draw (glitches are
  local, see the previous report), differentiable student forward, exact parity with the node path.
- Spot metric: 16 px pooled error against the FLUX.2 encoding of the official H3 decode; "spot excess" = spot window
  error minus the area-scaled ring error (removes ordinary detail mismatch). Collateral: relative rms output change
  on controls / away from the spots, PSNR on real photos.

## What the model does (mechanism)

1. **No single culprit unit.** Attribution patching (activation x gradient) spreads the glitch over many heads and
   neurons; the most consistent are block 12 head 11, block 15 head 6, block 3 heads 3/6/9, block 9 head 5. Zeroing
   head 12.11 removes 16% of the dev excess / 5% held-out (1.9% collateral); single neurons at most 8%.
2. **Massive activations are not causal.** Sparse neurons fire extremely at glitch spots (z up to 2303, e.g. block 2
   #988, block 7 #1171, block 15 #969, case specific) but ablating them changes nothing: they read rare inputs and
   barely write.
3. **Glitch colours live on specific latent axes.** Generalized PCA of spot errors vs ordinary errors: the leading
   glitch-specific directions carry 9.8x / 5.4x / 3.8x more glitch than ordinary error energy; decoded they are a
   brightness/warm-dark axis, **blue <-> yellow** and **magenta <-> green**, the observed glitch palette.
4. **Over-correction.** In normal regions the network writes a lot along these axes and cancels the linear base's
   colour error (it legitimately corrects colour there, so projecting the axes out would be harmful). At glitch spots
   the base is somewhat off and the network over-corrects (write energy 1.06 vs 0.22, held-out 1.83 vs 0.29).
5. **"Going wrong" is linearly decodable mid-network.** LDA probes (dev spots vs normal tokens) reach held-out AUC
   0.875 at the residual after block 8 (heads 7/8: 0.86-0.87), well above an activation norm baseline (0.73) that
   vanishes in late blocks (0.35 at block 17). The late blocks (15-17) write most of the bad colour (direct effects).

## Edits

| edit (student) | changed values | dev excess | held-out excess | held-out improved | control change | real photos: PSNR vs original / vs GT |
|---|---|---|---|---|---|---|
| zero head 12.11 | 49k | 0.84 | 0.948 | 5/6 | 1.9% | n/a |
| rank-1 block 15 attn output, dev labels | 0.6M (dense) | -0.72 | 0.688 | 6/6 | 4.6% | 49.5 dB / -0.024 dB |
| rank-1 block 12 attn output, dev labels | 0.6M | -0.75 | 0.660 | 5/6 | 3.4% | 48.9 dB / +0.012 dB |
| rank-1 block 12 attn output, **unlabelled pool** objective | 0.6M | 0.50 | 0.640 | 4/6 | 3.8% | 56.5 dB / +0.003 dB |
| **detector neuron block 8 #167, x1** | **1,547** | -1.0 | 0.853 | 5/6 | **0.8%** | **60.4 dB** / +0.004 dB |
| detector neuron x2 (dose) | 1,547 | -0.56 | 0.719 | 5/6 | 1.5% | 55.4 dB / +0.006 dB |
| control: same neuron, random orthogonal direction | 1,547 | 0.81 | 0.998 | 3/6 | 1.4% | |

**Detector neuron** (`install_neuron.py`): block 8 neuron #167 is dead (importance 1e-3, median 0.23; ablation has no
effect). It is reprogrammed: input row = LDA glitch direction of the block's feed forward input (sharpness 2),
bias = GELU threshold at the 99.5% quantile of normal tokens (fires on 22.7% of held-out spot window tokens, 0.1% of
normal tokens; held-out AUC 0.867), depthwise 3x3 tap = identity, output column = corrective write (768 values, the
only fitted part). Installed in the weights it reproduces the hook simulation exactly; patched files verified on the
node path (whole image, bf16): 57.0 dB (x1) / 53.3 dB (x2) whole image PSNR against the original translation.

The rank-1 fits are large (|dW| 3-11x the layer's spectral norm) with a near random read vector (zero initialized
write vector): they act as activation magnitude detectors, less interpretable and with more collateral than the neuron.

## Results

- **Capacity exists:** one rewritten neuron (1,547 values) visually removes 4-5 of the 6 dev glitches (lip line,
  watch blob, chin line, teal jeans spot; the purple hair blob stays faint) with outputs on real photos unchanged
  (60 dB). The unlabelled pool edit visibly weakens the same dev glitches without having seen their labels.
- **Generalization is the limit:** on unseen glitches the edits remove 15-36% of the spot excess, specific to the
  learned direction (random control: 0%), but the held-out glitches remain visible (green streaks in hair, purple bag,
  ring only slightly calmer). Six labelled examples (216 tokens) do not pin down a general detector / write vector.
- Dose sweep x0.5 / x1 / x1.5 / x2 is monotone on held-out (0.945 / 0.853 / 0.751 / 0.719) with linearly growing
  collateral; no sign flip.

## Files

- Patched students for ComfyUI testing: `~/comfyui/models/latent_upscale_models/steppe_h3_to_flux_2_200M_1step_glitchneuron_x1.safetensors`
  and `..._x2.safetensors` (released metadata plus a `weight_edit` entry). Teacher not edited (the detector is
  calibrated on the student at sigma 1).
- Regenerating: `make_labels.py`, `harness.py labels_*.json cases_*.pt`, `make_pool_labels.py`, `install_neuron.py 8`,
  `export_patched.py`; intermediate tensors were kept only in the job temp directory.

## Next steps

1. More labelled glitches (20-50, e.g. a labelling pass over contact sheets of `propose_candidates.py`) to refit the
   detector direction and write vector; the probe AUC and the neuron's selectivity suggest this is the main lever.
2. Several neurons (one per glitch type / colour axis) instead of one; there are more dead neurons to reuse.
3. Better self-supervised glitch definition than a global error quantile (it flagged 459 / 495 crops).
4. Teacher: same procedure per sigma band, or rely on re-distilling from a fixed teacher.
