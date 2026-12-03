# H3 -> FLUX.2 translator: is the cross-VAE residual target the cause of the glitches? (2026-11-28)

Question: the Steppe-Flux.2 pretrain (single VAE residual over the bilinear upsampled LR latent) never showed these
colour glitches; the translator (residual over a linear 3x3 H3 -> FLUX.2 base) does. Are the cross-VAE residual targets
unusual (outliers, non-normal), and what exactly differs? Scripts: `scripts/analysis/h3_glitches/residual_distributions.py`
(targets and generated residuals), `colour_analysis.py` (pixel space colour error). Data: 200 Axis photos at 1024
(precomputed FLUX.2 HR / LR latents), 7 high resolution real photos at ~1 MP and ~4 MP (same content, two scales);
H3 posterior mode latents (training-like); both released 1-step models, hff 0.9, seed 4.

## Residual targets

- cross-VAE: r = (x_flux - linear_base(h3) - residual_mean) / residual_std (the translator's buffers)
- single-VAE: r = (x_flux - bilinear(x_flux_lr)) / residual_std (Steppe-Flux.2 config)

| (Axis / photos 1 MP / photos 4 MP) | cross-VAE target | single-VAE target |
|---|---|---|
| std | 0.995 / 1.01 / 0.989 | 1.03 / 1.01 / 1.00 |
| excess kurtosis (mean over channels) | 0.40 / 0.47 / 0.42 | 0.54 / 0.74 / 0.69 |
| tail beyond 4 sd, x Gaussian | 7.4 / 8.0 / 7.4 | 8.8 / 12.1 / 11.5 |
| max abs | 10.5 / 7.4 / 8.8 | 9.8 / 8.0 / 8.7 |
| energy share at 16 px (one H3 token) | 0.59 / 0.61 / 0.61 | 0.50 / 0.51 / 0.50 |
| energy share at 32 px | **0.41 / 0.43 / 0.44** | **0.26 / 0.27 / 0.28** |
| low frequency rms, flat tokens | **4.0 / 4.1 / 4.1** | **3.5 / 3.2 / 3.2** |
| low frequency rms, busy tokens | 4.8 / 4.9 / 4.8 | 4.6 / 4.7 / 4.6 |

- The cross-VAE target is **not** heavy tailed or non-normal: near Gaussian marginals, correctly normalized, fewer
  outliers than the single-VAE target. Its statistics do not change between 1 MP and 4 MP of the same content.
- Both models reproduce the marginals and spectra of their targets (generated residual statistics within a few %).
- The difference is **where the energy is**: the cross-VAE residual carries ~1.6x more energy at >= 32 px (coarse,
  colour-like content), mainly in flat regions.

## Colour the residual has to correct (pixel space, 16 px dE against the FLUX.2 oracle decode)

| (Axis / 1 MP / 4 MP) | H3 linear base | translator | bilinear LR base | Flux upscaler |
|---|---|---|---|---|
| mean dE | 9.3 / 11.3 / 10.9 | 1.1 / 1.6 / 1.6 | 3.7 / 3.9 / 3.4 | 0.7 / 1.0 / 0.8 |
| mean dE, flat regions | 6.3 / 8.1 / 8.1 | 1.0 / 1.3 / 1.4 | 2.2 / 2.1 / 1.5 | 0.5 / 0.6 / 0.6 |
| tokens dE > 10 per MP | 1519 / 2256 / 2241 | 0.1 / 2.3 / 0.3 | 142 / 185 / 131 | 0.03 / 0 / 0.04 |
| tokens dE > 6 per MP | | **3.8 / 30 / 19** | | **0.8 / 2.5 / 1.0** |

Failure rate as a function of the needed correction, P(output dE > 6 | base dE) x 1e-4, Axis:

| base dE | 0-3 | 3-6 | 6-10 | 10-15 | 15-25 |
|---|---|---|---|---|---|
| translator | 0.09 | 1.4 | 4.4 | 12 | 26 |
| Flux upscaler | 0.37 | 1.5 | 5.1 | 17 | 46 |

(share of tokens with base dE > 10: translator 39%, upscaler 3.6%). On the 7 real photos the translator is in addition
3-10x less reliable at equal base error (4 MP, base dE 6-10: 46 vs 9; 1 MP: 43 vs 16; few events, noisy).

## Conclusion: what causes the effect

1. The cause is the cross-VAE setup, but not an unusual residual distribution: the targets are Gaussian-like with no
   outliers. What differs is their content. The linear H3 -> FLUX.2 base gets colour substantially wrong (3x the mean
   colour error of the single-VAE base, 4-5x in flat regions, 12-17x more tokens with dE > 10), so the residual must
   encode large, coarse colour corrections almost everywhere. In Steppe-Flux.2 the bilinear LR base already has nearly
   correct colour and the residual is mostly detail.
2. For both models the probability of a visible colour failure grows steeply with the size of the correction the
   network has to make, with a similar curve on Axis. The translator needs large corrections ~10x more often, which
   explains its larger glitch rate; on portrait / flat content it is additionally less reliable per unit correction.
3. This matches the earlier mechanism measurements (`reports/h3_translator/weight_editing.md`): in normal regions the
   network cancels the base colour error along magenta-green / blue-yellow latent axes; at glitch spots the base is
   off in an unusual way and the network over-corrects. Glitches do not depend on the translator seed and are the
   same in teacher and student: a deterministic failure of the learned correction, not sampling noise.
4. Resolution: the target distribution does not change with content scale, and per megapixel the real photo failure
   rate is not higher at 4 MP (19 vs 30 per MP); bigger images show more glitches mainly because they have more area,
   plus more flat regions where the base colour error is largest. Generated 2-4 MP images were visibly worse in the
   first report, which this real photo data does not fully explain (generator content / off-manifold residue add to it).
5. Not proven by an intervention: the causal test would be a translator trained with a base that carries correct
   colour (e.g. a nonlinear or larger receptive field base, or the H3 decode re-encoded with FLUX.2 as base) and
   comparing glitch rates at equal training.
