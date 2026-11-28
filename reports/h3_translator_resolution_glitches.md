# H3 -> FLUX.2 translator: colour glitches at resolutions other than 1024 (2026-11-28)

User report: in ComfyUI, H3-Image generations at 2-4 MP (and other sizes, rarely encoded photos) get small spots
(1-4 H3 tokens) of wrong colour / warped texture after translation. Same spot for the same generator seed with any
prompt, different spots for other seeds, independent of the translator seed, same for teacher and 1-step student.

Scripts: `scripts/h3_glitch_analysis/` (ComfyUI venv; `generate_h3_latents.py` and `resubmit_from_png.py` drive a
ComfyUI API server and save raw H3 latents; analysis uses the production `steppe` package and ComfyUI VAEs).

## Findings

1. **Not a pipeline / geometry bug.** The ComfyUI-Steppe and STDev node code match (replicate padding to 4 H3 tokens,
   crop back). The model is local (convolutions, shifted 8x8 windows); the only global op is GroupNorm in the source
   encoder. Glitches reproduce in window aligned square crops of 64, 32 and even 16 H3 tokens and with the image
   shifted by 1-3 tokens: neither global statistics, aspect ratio, image size nor window alignment triggers them.
   Exact reproduction of a user run (seed, prompt, settings from PNG metadata) matched the saved images to 0.002.
2. **Seed dependence comes from the generator.** ~30% of the token level high frequency pattern of a generated H3
   latent is shared between two prompts with the same seed (cosine 0.25-0.33, other seeds ~0). Where content is flat,
   the fine latent texture is largely seed imprinted, so glitch positions follow the seed, not the prompt.
3. **Two glitch classes.**
   - *Off-manifold input* (e.g. a yellow-green line above a lip): the generated latent has a component the H3
     encoder never produces (rms 0.14 of 1.03). The official H3 decoder ignores it (one fine-tuned H3 decoder shows it);
     re-encoding the official H3 decode removes the glitch.
   - *Hallucination on clean content* (more common at 4 MP): lavender/yellow blotches on flat skin, purple blob in hair,
     green streaks on white walls, teal blobs at dark edges, warped saturated ring stones. They persist after
     re-encoding (clean encoder latents of the H3 decode, no hidden chroma structure even at 6x chroma gain), so they
     are translator errors; this is the "rare on encoded photos" case. Tiny saturated specks in the H3 decode are
     amplified into token sized blobs.
   Both classes are identical for teacher (30 steps) and student, hff null / 0.5 / 0.9.
4. **The resolution dependence is real and is a content scale effect.** Same prompt, 3 seeds: no glitch among the top
   ranked spots at 1024², several clear ones at 1664x2496. Downscaling a 4 MP image to 0.5x before encoding removes its
   glitch; a bicubic 2x upscale of a 1024 image (with or without added pixel grain) does not create glitches. The
   failure is tied to flat, finely textured regions at 2-4 MP detail density (each token covers less of the scene than
   in the 1024 training crops), not to the canvas size.
5. Detection caveat: no reliable automatic glitch metric yet (16 px ΔE vs the H3 decode and chroma maps are dominated by
   normal fine detail / bokeh differences); the conclusions rest on reproduced user cases and visual contact sheets
   of the top ranked spots (dozens of spots, 9 latents in detail).

## Fix options

- **Random aspect ratios alone will not fix it**: the model is local and glitches reproduce in square training sized
  crops.
- **Training data at the failing content scale** (main fix): fine-tune the teacher with the pretrain flow loss on a mix
  of (a) the normal data and (b) pairs from H3 generations at 2-4 MP: pixels = H3 decode, source = H3 encode(pixels),
  target = FLUX.2 encode(pixels), random 1024 px (64x64 token) crops (any aspect is fine); optionally native scale
  (non downscaled) photo crops. Add a smaller share of (c) source = the raw generated latent with the same target, to
  teach ignoring off-manifold residue (target has the H3 decoder look, so keep it small). Then re-distill the student.
- One GPU estimate: H3 generation ~2.5 s per 4 MP image (~1.4k images / ~5k crops per hour), teacher fine-tune ~3
  samples/s (~20k samples in 2 h), student re-distillation with online teacher pairs ~4 h on one GPU (7 generator GPUs
  took 35 min). Feasible in one working day; it needs a glitch evaluation set first (fixed seeds/prompts at 2-4 MP
  with labelled spots), because standard patch_fid on Axis 1024 will not see this failure.
- No inference-time setting avoids the hallucination class (hff, teacher vs student, translator seed). Decode -> H3
  encode before translation removes only the off-manifold class.
