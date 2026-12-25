# Experiment log · AR13 Steppe-AyVAE-Recursive

[Protocol and reproduction](instruction.md)

## Status

Complete on 2026-12-25. Ran 180 experiments, using 87.88 summed
GPU training hours after warmup, including overlapping jobs. The
archive contains 4,044 research measurements and 59 public replays.
Use the [final recipe](#final-recipe) with released translators and
[the selected upscalers](../../reports/ayvae/recursive.md).

## Key findings

- Use 0179, 0176 and 0177 with unchanged Steppe 2.0 translators.
  The four manual detail tensors keep the automatic path identical.
  The calibrated control is monotone in all groups. At 2× and 4×
  500M keeps 68% and 78% of the released span. The smaller models
  keep 91–96%. The 207 full and tiled decoder checks pass.
- Public 100M gains 41.8% over stock on FLUX.2 4× on an independent
  1,000 photos. It beats native 1.x 200M on Axis H3 4×, but still
  trails on H3 2× and both FLUX.2 scales. Generated H3 inputs show
  increased coarse drift and more activity in quiet regions.
- Matching local contrast gives .29–.56 additional percentage points
  of patch FID reduction across the three sizes at a cost of .18–.20 dB
  in round 20. Teaching from 500M hurts patch FID on both students.

- On full clean Axis 1k, the JPEG-trained models 0162, 0165 and 0167
  improve 2× by 27.74%, 21.28%, 28.67% and 4× by 48.84%, 43.30%,
  47.25% against the corresponding Steppe 2.0 with the same H3,
  FLUX.2 and Wan RF1. Cost against no-JPEG continuation is at most
  .53% over both scales. Projected error feedback costs 1.44–1.95%.

- Introducing 3.21–3.29% variable-quality native JPEG cycles makes
  FLUX.2 2× JPEG patch FID 15.3%, 5.0% and 18.2% lower than release
  for 500M, 100M and 20M on Axis 192. Without the substitution
  it was 36.1%, 35.0% and 7.4% higher. All 12 compressed paths
  now improve on stock with little clean cost.



- Axis 192 with released RF1, 0160, 0163 and 0166 improve 2× / 4×
  by 16.3 / 27.2%, 12.6 / 22.2% and 17.7 / 26.1% across the
  three anchors. Limiting positive projection of a prior error
  improves PSNR but loses patch FID on all 12 translated comparisons
  against the matching continuations. Compression training costs little
  on the clean prefix.



- On full Axis 1k with released RF1 across H3, FLUX.2 and Wan, gain
  27.17% at 2× and 49.69% at 4× with 500M 0154, 21.78% / 43.41%
  with 100M 0155 and 27.73% / 46.13% with 20M 0158. All 176 RF1
  comparisons across 11 sources on Axis 192 improve. Watch JPEG,
  especially 2× from FLUX.2, where 0154 regresses 34.2%.


- On Axis 192 at 2× / 4× with released H3, FLUX.2 and Wan T1,
  500M 0154 gains 15.7% / 27.1%, 100M 0155 12.2% / 21.0%
  and 20M 0158 17.1% / 25.3% relative to released U. The
  stronger DINO distribution loss benefits 500M and costs fidelity.
  All 64 primary path comparisons of the final EMAs improve patch FID.


- Axis 1k, released RF1 and 100M only. 0137 gains 14.81% at 2× and
  34.02% at 4× across H3 and FLUX.2. H3 4× improves from 20.392
  to 12.342 and FLUX.2 4× from 8.932 to 6.424. Directly retraining
  only the manual HFF projection in 0150 restores 89–91% of the stock
  range while the null-HFF measurements remain identical to 0117.


- With frozen released RF1 at 100M, moving 6% of updates from second
  to third pass improves 8× and 16× while tying both primary scores.
  0140 uses 8% / 4% at those depths and gains 31.50% on 16× and
  18.05% on 4×, at a small cost to 2×. These are Axis 192 translated
  H3, FLUX.2 and Wan averages. The gains from 0128 transfer to RF4.


- On Axis 192 with released RF1, switching U100 training inputs from tuned
  to released translations changes the 2× / 4× improvement from 6.98% / 13.68% in 0117
  to 8.79% / 18.18% in 0128 across H3, FLUX.2 and Wan. H3 and FLUX.2
  gain 26.46% at 16× and 13.40% on the relay. Direct Ay 2× is flat.
  More H3 corruption helps severe noise but hurts JPEG across both sources.


- Axis 192 with released one-call H3 and FLUX.2 translators. Despite seeing at
  most two enlargements during training, U500 in 0120 cuts patch FID 23.86%
  at 16×. U20 in 0124 gains 18.63%. Watch the increased FLUX.2 color bias.
  Across H3, FLUX.2 and Wan, 0123 and 0124 improve 4× by 19.26% and 17.67%.

- With fixed released translators, 0117 improves 2× and 4× patch FID by
  6.98% and 13.68% on Axis 192 at 100M. At 4× mean Prism opacity error
  drops from .00615 in 0112 to .00602 with recursive layers in 0117.
  All tested HFF sliders remain monotone on 32 examples, with a smaller
  response range. Distillation regains some range at a clean cost.


- Full Axis 1k. Separate 1× and 2× DINO moments with added photos recover the
  1× patch FID regressions for Wan and Ming. On the 192-image screen 2× and
  4× remain within .2% combined of their previous values with U0070.

- Full Axis 1k, a second joint continuation with a 100M student changes patch FID
  by −6.66% at 4×, −1.31% at 2× and +4.19% at 1× over the independently tuned start
  across H3 and FLUX.2. On FLUX.2, exchanging just the student preserves nearly all the 2× gain.

- In a fixed 100M chain on Axis 192, noisy native training in U helps H3 severe 2× damage
  by 26.6%, but hurts FLUX.2 JPEG by 17.7%. Online Ay perturbations tie the clean reference.

- Replacing 888 out of 11,200 translator training examples with noisy native
  round trips gives 46.08% lower severe-stress H3 2× patch FID than clean
  tuning with released U100. The clean cost is 1.75%. FLUX.2 is less sensitive.

- On Axis 192, 0083 updates H3 and FLUX.2 together with U100 and a third replay scene. Across H3, FLUX.2
  and Wan it improves patch FID 1.29% at 2× and 2.69% at 4× over the separately tuned start, with
  a small 1× cost. Most of the extra FLUX.2 2× gain comes from the upscaler.

- The H3 phase penalty reduces 1× grid error by 69%. Assigning 15% of translator
  training to 4× hurts 1× and 2× with U0070. Sending gradients through all four
  calls helps all four RF4 chains on Axis 192 at a cost of 66–82% more training time.
  Repeat across inference seeds.

- With three tuned translators on Axis 192, 20% recursive training instead of 32% helps
  both steps. Select 0070. It ties on patch FID, gains .945 dB vs stock, and cuts phase
  RMS from .406 to .128 relative to 0064.


- On Axis 192 with released RF1, the 16-phase penalty reduced the mean periodic error
  by 63% at unchanged combined patch FID. Spending 12% of steps on a projected third
  pass worsened the second pass compared with directly supervising it.


- With 0029 / 0025 / 0038 the broader input mix helps despite a loss on released T.
  A 5e−5 rate in 0062 reaches −15.65% at 2× and −23.02% at 4× on Axis 192. Check
  the 16-phase error because it also increases with this change.


- Axis 192 with released translators, more adversarial weight on both scales costs quality.
  Cutting the pixel term from .65 to .25 gives up .24 dB at nearly unchanged patch FID.


- With U500 at 1k, FLUX.2 0025+0036 reaches 1.572 at 2× and H3 0029+0037 reaches
  9.871 at 4×. More recursive weight helps H3 at 4× and costs FLUX.2 at 2×. U0035
  keeps the HFF control monotone but halves its response range on translated images.


- On the 192-image screen the 22 updated translators improve all 44 enlargement
  comparisons against matching stock, with frozen stock U100. Four calls improve
  standalone FID but tie one call on 4× and add 23% to end-to-end time.

- All 11 RF1 translators improve translated 2× and 4× with released U100 on Axis 192.
  Geometric mean reductions are 16.38% and 20.17%. At 1× all improve both fidelity
  metrics, but Ming, Wan and SD 3.5 have higher patch FID. Confirm on Axis 1k.

- U100 trained on the updated translations improves the second pass on both sources. Axis
  1k with H3 0029, explicitly supervising 4× instead of only 2× improves 11.401 to 10.675
  at 4× but costs .048 at 2×. With FLUX.2 0025 the 4× scores tie and 2× worsens by .077.
  Stock T or a short prefix alone cannot tell which recipe wins in the updated chain.

- Axis 1k with released U100, the two T1 models reach 4.195 / 12.145 (H3 0029)
  and 1.735 / 6.628 (FLUX.2 0025) at 2× / 4×. T1 and T4 on both encoders now
  improve standalone FID, PSNR and LPIPS alongside both enlargements.

- On Axis 192, explicit 4× training shifts all three student sizes toward better second-pass
  and slightly worse first-pass scores. Both Wan translators improve 2× and 4× but lose
  1.8–2.5% at 1×. Swapping a round 3 U into a round 2 T chain hurt all twelve tests.
  Recompute the actual pairs when changing either model.

- Both released translator call counts benefit on H3 and FLUX.2. A DINOv2 token discriminator
  consistently improves the standalone screen. At 2× and 4× the differences from a VGG-only
  discriminator are ties. Most gains on H3 persist with mild defects but not with severe noise.

- Axis 1k, mixed 1× and 2× training of the translator with stock U100 is the reusable starting point.
  H3 0014 reaches 4.749 at 2× and 13.073 at 4×. FLUX.2 0010 reaches 1.845 and 6.832. Both keep
  1× patch FID close to stock and improve PSNR and LPIPS. FLUX.2 joint 0009 leads 2× by .077.

- Mixed-source U100 fine-tuning on 2× alone improves 4× by 13.2% on Axis 192. Explicit second-pass
  supervision, unrolling and the projected losses tie on 4×. Heavy corruption training helps severe H3
  damage at a cost to clean quality. Keep both the clean and restoration references.

- Alternating full-frame 1× supervision with 2× through a fixed upscaler improved all three prefix
  metrics for H3 and FLUX.2. This approach avoids changing the upscaler for one specific translator.
  Differences at 1× can be much larger on the full benchmark than on the screen.

- On FLUX.2, applying a shared adversarial and feature loss to 1× and 2× in joint training preserved
  both chain gains and recovered the 1× stock score (0009). Alternating full-size translation with 2×
  supervision is the faster frozen-U option (0010).

- H3 differs from FLUX.2 on the Axis 192 screen. Training T through a fixed U leads on 4× (−22.3%).
  A joint H3-only pair improves 2× by 15.1% but its upscaler hurts direct Ay by 32.7%. Train a mixed
  upscaler and measure the effects of exchanging translators.

- Full Axis 1k. The first FLUX.2 joint pair cuts patch FID 14.2% at 2× and 27.6% at 4×, with a 38.3%
  cost at 1×. With the unmodified upscaler its translator loses the 2× gain on the Axis 192 screen.
  Independently tuned parts give a smaller improvement when combined.

- Round 1A, Axis 192. Joint FLUX.2 training leads both chain lengths (−10.0% and −14.1% patch FID),
  but loses 16.9% at standalone 1×. Standalone tuning helps at every length. Preserve an explicit 1× term
  in the next comparisons. These are screening results with a single training seed.

- The released H3-to-Ay chain has the largest gap to its native reference, followed by FLUX.2.
  Wan already leads. The user selected chained 2× and recursive 4× patch FID as the primary criteria.
- Q013 motivates starting with the AR12 pixel, perceptual, feature-critic and DINO objective on each
  existing translator. The full AyVAE stays frozen.

## Round 0 · setup, 2026-12-24

- Eight RTX 5090s passed the environment preflight. Released translator weights match all 22 SHA-256 entries
  in the release manifest. Three one-step Ay upscalers and the Edge teacher were restored separately.
- Reclaimed 178.1 GiB from regenerable AR12 replicas and intermediate weights. Selected models, raw finals,
  Q013 and screened caches remain. See `outputs/analysis/ar13_recursive/ar12_reclaimed.json`.
- Pinned dinac3 v2.0 after its upstream default branch changed. The adapter's original source check passed.
- Verified Axis and holdout byte digests and equality of every derived 512² image to the original Axis PNG.
  Prepared 16,384 training images plus 2,048 transparent examples from the screened AR12 inventory, with
  256 other Prism files reserved for testing.
- Sampler parity check for four source/call combinations and all upscaler sizes produced identical predictions
  to the original library on matched GPU noise. The 1-step translator uses the unguided flow architecture
  and the embedded call count. Keep upscaler inference outside autocast for the released BF16 path.
- The fixed research renderer uses CUDA Gaussian draws and raw Ay intermediate codes. The separate deployment
  check uses ComfyUI-Steppe 2.0.0 at b84be942ad26134ab5bcd61d576b9fa9a305a079, which uses CPU Gaussian draws
  and restores constant opacity between calls for RGB. Keep their baselines distinct.
- Smoke with 512² output crops and full frame context passed the four FLUX.2 arms and checked that the original
  AyVAE parameter hash remained unchanged. Capacity tests with the same crops included transparent layers.
  The 502M upscaler reached 23.38 GiB (1.37 MP/s) and four-call Qwen reached 12.05 GiB (1.98 MP/s), one example
  per update, after capture. These are single-device static CUDA graphs. There is no compiled DDP in this phase.
- The HTML viewer generator passed a Live Server check at 1320 and 390 pixels wide.
- Full-window training crops also match both library samplers exactly on the parity inputs after using the
  BF16 source for the upscaler condition and the FP32 source for its additive baseline. All 25 released EMAs
  converted and reloaded through the pinned public package with exact tensor checks. Eight public replay
  smoke cases covered all three original source routes, direct Ay, Qwen and a two-pass chain.
- Re-screened the final AR13 square RGB crops against both orientations on Axis and the 4klsdb holdout,
  and checked uniqueness across all 18,432 training payloads. No exact target or reserved payload matches.
  The two >.95 luminance thumbnail matches on Axis were unrelated on inspection (stitched leather versus
  desert, flat artwork versus rain on glass). No 4klsdb similarity exceeded .907. See
  `scripts/data/audit_recursive.py` and `outputs/analysis/ar13_recursive/overlap.json`.
- Reclaimed a further 27.07 GiB of reproducible non-selected AR12 patch-feature caches while preserving
  corresponding run metrics, final model files and selected results. The preflight free-space check passed.

## Round 1A · which component to update on FLUX.2, 2026-12-24

All four arms begin at released EMA weights. Use 3,200 AdamW updates, 2e−5 peak, 160 warmup steps,
512² output crops, batch one, full input context, same ordered scale choices and row sampling seed.
Use the AR12 RGB objective (L1 .65, LPIPS .25 with Gram .6, DINO moments .2, feature critic .01).
The 1× arm sees native means at target size. The 2× arms see half-resolution native means of the same
frames. All AyVAE hashes were unchanged. Measured EMA, Axis v1 first 192 images, RF1 and 100M RF,
null HFF, guidance 1, High, matched noise. The 4× route applies the same upscaler twice. The table's
parent denotes a contrast, not initialization from that run. Absolute prefix FID cannot be compared to 1k.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0000 | stock | Standalone translator | flux2 2× | 7.6509 | 8.0784 | -5.3% | 28.53 | 0.0665 | 129.4 | 5.7 |
|  | |  | flux2 4× | 20.8764 | 22.2850 | -6.3% | 24.66 | 0.1838 | 135.8 |  |
|  | |  | flux2 1× | 2.0565 | 2.2471 | -8.5% | 35.09 | 0.0156 | 123.9 |  |
| 0001 | stock | Upscaler after fixed translation | flux2 2× | 7.5963 | 8.0784 | -6.0% | 28.72 | 0.0642 | 128.8 | 6.1 |
|  | |  | flux2 4× | 19.8632 | 22.2850 | -10.9% | 24.96 | 0.1718 | 135.9 |  |
|  | |  | ay 2× | 6.3737 | 6.5097 | -2.1% | 29.61 | 0.0538 | 117.8 |  |
| 0002 | 0000 | Translator through fixed upscaler | flux2 2× | 7.7311 | 8.0784 | -4.3% | 28.71 | 0.0657 | 123.9 | 6.1 |
|  | |  | flux2 4× | 19.7132 | 22.2850 | -11.5% | 24.90 | 0.1768 | 132.0 |  |
|  | |  | flux2 1× | 2.3659 | 2.2471 | +5.3% | 34.78 | 0.0172 | 117.8 |  |
| 0003 | 0001 | Joint through final 2x RGB | flux2 2× | 7.2716 | 8.0784 | -10.0% | 29.01 | 0.0612 | 123.2 | 6.9 |
|  | |  | flux2 4× | 19.1484 | 22.2850 | -14.1% | 25.09 | 0.1683 | 130.8 |  |
|  | |  | flux2 1× | 2.6279 | 2.2471 | +16.9% | 34.04 | 0.0172 | 118.6 |  |
|  | |  | ay 2× | 6.1857 | 6.5097 | -5.0% | 29.12 | 0.0561 | 113.5 |  |

Joint updates help 2× and 4× even though training only saw 2×. The 1× regression means the pair cannot
yet replace both standalone models. The upscaler-only and through-upscaler arms differ by less than a
percentage point at 4×. Treat those as unresolved pending replicate evidence. Check exchanged components,
EMA versus raw, extra seeds and full Axis. Repeat on H3, then test direct and downstream losses together.

### Component exchange · 2026-12-24

Re-use exactly the FLUX.2 Axis prefix, sampler and RF1 100M checkpoints from round 1A.
Each entry is patch FID followed by PSNR (dB). Standalone means the 1× translation objective.
Reproduce with `evaluate.py --folder transplant --count 192 --routes flux2:2:1:100:0:1`
and analogous translator and upscaler run numbers. Use a dash for a released component.

| Translator | Upscaler | 2× | 4× |
|---|---|---:|---:|
| Stock | Stock | 8.078 / 28.21 | 22.285 / 24.41 |
| 0000 standalone | 0001 conditioned on stock | 7.542 / 28.98 | 19.633 / 25.15 |
| 0003 joint | Stock | 8.225 / 28.41 | 20.868 / 24.76 |
| Stock | 0003 joint | 7.529 / 28.29 | 21.020 / 24.40 |
| 0003 joint | 0003 joint | 7.272 / 29.01 | 19.148 / 25.09 |
| 0003 raw | 0003 raw | 7.258 / 29.02 | 19.180 / 25.08 |

Both parts contribute to the joint result, particularly at 4×. The translator from that pair alone
gives up the 2× improvement. Raw and EMA differ by only 0.2% here in opposite directions. Keep EMA
for compatibility tests and retest raw on production candidates. The fine-tunes are compatible with the
release *format*, but exchanging their partners needs separate quality testing.

### Public deployment controls · 2026-12-24

Axis v1 1k at 1024², posterior means, ComfyUI-Steppe 2.0.0 from the pinned commit in round 0.
Official Steppe 1.x one-step weights (H3 via the one-step H3 → FLUX.2 translator, FLUX.2 small
decoder or Wan native) versus Steppe 2.0 RF1 and U100 released EMAs with Ay High. Null HFF, guidance
1, unit Gaussian on CPU, translator seed 917 and image index plus 100,000 per additional upscaling.
Numbers in this table use the public opacity handling, unlike the training renderer.
`scripts/analysis/ar13_recursive/deployment.py --cases h3image:200:2:native h3image:100:2:control`
replays the first comparison. Repeated 2× controls agree with the published 1k release values to 0.005.

| Input | Scale | Steppe 1.x 200M | 1.x 20M | Steppe 2.0 100M | 200M / 100M PSNR | 200M / 100M gradient RMS vs real | ms 200M / 100M |
|---|---:|---:|---:|---:|---:|---:|---:|
| H3 | 2× | 3.8676 | 4.5049 | 6.3235 | 26.28 / 25.87 | .927 / .875 | 152.9 / 126.3 |
| H3 | 4× | 12.7123 | — | 19.3053 | 22.55 / 22.86 | 1.119 / .730 | 166.3 / 137.0 |
| FLUX.2 | 2× | 1.7102 | 2.1746 | 2.0714 | 30.81 / 29.84 | .950 / .880 | 137.8 / 125.2 |
| FLUX.2 | 4× | 4.9189 | — | 8.5878 | 26.58 / 25.86 | .905 / .752 | 155.4 / 135.8 |
| Wan 2.1 | 2× | 4.1809 | — | 2.9722 | 29.48 / 28.32 | — | 183.9 / 128.0 |

Texture loss increases over two Ay passes. H3 via FLUX.2 is sharper than real at 4×, with worse PSNR.
Test local energy and AR12's DINO token critic alongside direct and recursive supervision. Avoid
equating the largest gradient with the best appearance. Compare synthetic defects and true generated latents.

### Full Axis confirmation · FLUX.2 run 0003

Matched research renderer, 1,000 images, 1024² output, one-step translator and U100 EMAs,
frozen Ay High, guidance 1, null HFF and seed 917. Each row gives stock → joint. Patch FID
sensitivity is the local standard error on the paired difference, using AR11's per-image influence
on the 16-patch Inception distribution. It measures data composition only. It excludes initialization,
sampling and selection uncertainty. Recompute with `scripts/analysis/ar13_recursive/paired.py` on
the `--features` replay JSONs. All recovered patch FIDs matched within .001.

| Scale | Patch FID | Δ ± local SE | PSNR | LPIPS | ms |
|---|---:|---:|---:|---:|---:|
| 1× | 0.5524 → 0.7642 | +0.2118 ± 0.0117 | 35.80 → 34.90 | .0159 → .0157 | 118.8 tuned |
| 2× | 2.0355 → 1.7469 | −0.2886 ± 0.0292 | 29.84 → 30.66 | .0609 → .0524 | 125.8 tuned |
| 4× | 8.9316 → 6.4639 | −2.4676 ± 0.1553 | 25.73 → 26.44 | .1695 → .1443 | 134.8 tuned |

PSNR improved on 97.4% and 91.3% of 2× and 4× examples, LPIPS on 98.0% and 92.1%.
Keep this pair as an internal reference. Standalone patch FID worsened 38.3%.

### First public candidate and data checks · 2026-12-24

- Packaged 0003 with the same metadata and calibration checks as the stock round trip. On public Axis 1k,
  FLUX.2 2× RF1 and U100, seed 917, null HFF and guidance 1, patch FID is 1.7439 at 129.7 ms,
  PSNR 30.66 dB and LPIPS .05245. Stock 2.0714, 29.84 dB, .06112. Native 200M 1.7102, 30.81 dB,
  .05105. The gradient RMS ratio changes from .880 to .875, so improved fidelity is a plausible contributor.
- Generated-image smoke covered FLUX.2 Klein and H3 on four 2× inputs each, plus a 1024² → 4096²
  4× portrait. The first five FLUX.2 0003 outputs have matched stock controls. Textile structure
  and the mouth and cheek crops of the 4× portrait remain coherent. The 4× portrait's 16-pixel mean-color
  RMS drift from native rose from 1.39 to 2.15 levels, so more samples matter. This is a qualitative check.
  Use `scripts/analysis/ar13_recursive/generated.py` with `gallery.py` for candidate review.
- The original single-frame H3 encoder agrees with the fast FP16 cache to a relative L2 error under
  .000211 on 4 images at each of 9 resolutions, including 128² and 192². Recursive and projective CUDA
  graph checks passed on 20M and 100M. A 500M single and two-pass smoke used 20.24 GiB. Additional
  DINO token and energy loss checks with unrolled 100M B2 and detached 500M B1 used 20.38 and 20.26 GiB.
- Rechecked the original 19,957 approved AR12 1024² photos and generated 512² and 256² views.
  Zero exact test matches. Three thumbnail correlations above .95 map to the same Axis desert scene.
  They show boats, mountain roads and a person in a field respectively. No holdout correlation above .914.
  No benchmark or generated examples enter training. The additional photo arrays are rebuildable
  with `scripts/data/ar13_photos.py` and live in temporary shared memory under the training tree here.
- The same existing 256² Axis means will be evaluated for the remaining 8 translators as supplemental
  coverage using `scripts/data/recursive_coverage.py`, with no changes to targets, scorer or earlier caches.

## Round 1B · which component to update on H3, 2026-12-24

Repeat 1A on H3 from stock, 3200 updates, 2e−5, 100M one-step checkpoints, High, guidance 1,
null HFF, EMA and Axis 192. All eight training order hashes match. Direct Ay tests bypass translation.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0004 | stock | Standalone translator | h3image 2× | 15.3532 | 17.6414 | -13.0% | 25.13 | 0.1264 | 129.4 | 5.7 |
|  | |  | h3image 4× | 34.5253 | 38.5870 | -10.5% | 22.33 | 0.2719 | 136.1 |  |
|  | |  | h3image 1× | 5.7675 | 6.7026 | -14.0% | 29.03 | 0.0535 | 123.6 |  |
| 0005 | stock | Upscaler after fixed translation | h3image 2× | 16.4434 | 17.6414 | -6.8% | 24.96 | 0.1352 | 128.1 | 6.0 |
|  | |  | h3image 4× | 33.6427 | 38.5870 | -12.8% | 22.49 | 0.2740 | 135.0 |  |
|  | |  | ay 2× | 8.2177 | 6.5097 | +26.2% | 29.34 | 0.0638 | 117.7 |  |
| 0006 | 0004 | Translator through fixed upscaler | h3image 2× | 15.3417 | 17.6414 | -13.0% | 25.35 | 0.1253 | 123.6 | 6.1 |
|  | |  | h3image 4× | 29.9904 | 38.5870 | -22.3% | 22.59 | 0.2570 | 131.7 |  |
|  | |  | h3image 1× | 6.9126 | 6.7026 | +3.1% | 29.07 | 0.0568 | 117.6 |  |
| 0007 | 0005 | Joint through final 2x RGB | h3image 2× | 14.9711 | 17.6414 | -15.1% | 25.46 | 0.1232 | 123.2 | 6.9 |
|  | |  | h3image 4× | 31.9423 | 38.5870 | -17.2% | 22.84 | 0.2546 | 131.0 |  |
|  | |  | h3image 1× | 9.3559 | 6.7026 | +39.6% | 28.78 | 0.0640 | 118.5 |  |
|  | |  | ay 2× | 8.6391 | 6.5097 | +32.7% | 28.81 | 0.0677 | 113.3 |  |

Standalone tuning gains 14.0% at 1× and also helps each larger scale. The 2× result is within 0.1%
of the translator trained through a fixed upscaler. The latter cuts 4× patch FID by 22.3%.
Joint H3 training improves 2× PSNR by 1.07 dB and 4× PSNR by 1.17 dB but loses 39.6% at standalone
translation and 32.7% on direct Ay. A single-source U is a poor universal replacement. Test an intermediate
RGB term on the pair and mix sources for the shared upscaler. The first two 4× inference seeds alone
differ by 4% on H3 stock, so confirm the smaller rankings on full Axis.

### Inference seed variability · 2026-12-24

Axis 192, stock RF1 with U100 and no HFF, guidance 1. Change both initial noises from the primary
seed by the same convention as the fixed renderer, keeping sampling and images paired across variants.
Use the observed range divided by the seed-917 score as a descriptive tie band for one-seed screens.
This is a screening heuristic, distinct from the paired image sensitivity and training-seed replication.

| Input | Scale | Seed 917 | 918 | 919 | Range |
|---|---:|---:|---:|---:|---:|
| H3 | 1× | 6.7026 | 6.7430 | 6.7066 | 0.6% |
| H3 | 2× | 17.6414 | 17.9830 | 17.7744 | 1.9% |
| H3 | 4× | 38.5870 | 37.0583 | 38.2369 | 4.0% |
| FLUX.2 | 1× | 2.2471 | 2.2284 | 2.2377 | 0.8% |
| FLUX.2 | 2× | 8.0784 | 8.1862 | 8.2028 | 1.5% |
| FLUX.2 | 4× | 22.2850 | 22.0621 | 22.0131 | 1.2% |

For multi-source screens compare the geometric mean of matched patch FID ratios on clean translated
2× and 4× with one vote per source and scale. Keep the two scale columns, all absolute route values,
direct Ay, standalone quality and corruptions separate. Use simple paired means for the dB and LPIPS
changes. `scripts/analysis/ar13_recursive/cohort.py` enforces matching routes within summary tables.

## Round 2A · preserving standalone translation on FLUX.2, 2026-12-24

Same starting weights, matched 3,200 updates, data, seed, RF1/U100, High, null HFF and guidance 1 as
1A. Axis 192, EMAs. 0008 adds .75 times the 1× L1 and LPIPS/Gram terms to the 2× objective.
0009 and 0011 feed four 256² quadrants of the final output and two copies of its matching 256²
intermediate to the same feature loss. 0010 samples two tasks with equal probability, with the
1× task operating on full-resolution means. The last two keep the upscaler frozen.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0008 | 0003 | Joint plus paired 1× reconstruction | flux2 2× | 7.2502 | 8.0784 | -10.3% | 29.03 | 0.0610 | 128.8 | 8.0 |
|  | |  | flux2 4× | 19.1401 | 22.2850 | -14.1% | 25.20 | 0.1668 | 135.3 |  |
|  | |  | flux2 1× | 2.3557 | 2.2471 | +4.8% | 34.47 | 0.0164 | 123.6 |  |
|  | |  | ay 2× | 6.1843 | 6.5097 | -5.0% | 29.45 | 0.0549 | 118.2 |  |
| 0009 | 0003 | Joint with a shared 1× and 2× loss | flux2 2× | 7.2498 | 8.0784 | -10.3% | 29.05 | 0.0607 | 127.8 | 8.3 |
|  | |  | flux2 4× | 19.2931 | 22.2850 | -13.4% | 25.30 | 0.1651 | 135.2 |  |
|  | |  | flux2 1× | 2.2429 | 2.2471 | -0.2% | 34.42 | 0.0166 | 122.7 |  |
|  | |  | ay 2× | 6.2028 | 6.5097 | -4.7% | 29.58 | 0.0544 | 117.4 |  |
| 0010 | 0002 | Translator alternating 1× and 2× | flux2 2× | 7.6397 | 8.0784 | -5.4% | 28.67 | 0.0653 | 123.9 | 5.8 |
|  | |  | flux2 4× | 19.9516 | 22.2850 | -10.5% | 24.80 | 0.1788 | 132.3 |  |
|  | |  | flux2 1× | 2.1705 | 2.2471 | -3.4% | 35.04 | 0.0160 | 117.8 |  |
| 0011 | 0002 | Translator with a shared 1× and 2× loss | flux2 2× | 7.6233 | 8.0784 | -5.6% | 28.63 | 0.0650 | 123.2 | 7.2 |
|  | |  | flux2 4× | 19.9014 | 22.2850 | -10.7% | 24.87 | 0.1769 | 130.9 |  |
|  | |  | flux2 1× | 2.2482 | 2.2471 | +0.0% | 34.69 | 0.0165 | 118.4 |  |

0008 and 0009 preserve joint chain scores within inference seed variation. The shared loss in
0009 recovers the 1× stock score within 0.2%, against a 16.9% loss in 0003. The frozen-U options
0010 and 0011 tie on both larger scales. Alternating tasks gives a better standalone score and
needs 19% less training time. It is the leading approach for portable translator tuning on this screen.
Confirm the benefits across other sources and larger budgets.

## Round 2B · preserving standalone translation on H3, 2026-12-24

Repeat 2A on H3 at matched update counts. Axis 192, RF1 and U100 EMAs with Ay High, null HFF
and guidance 1. All standalone intervals use the frozen decoder and no upscaler.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0012 | 0007 | Joint plus paired 1× reconstruction | h3image 2× | 14.8172 | 17.6414 | -16.0% | 25.51 | 0.1216 | 124.6 | 8.0 |
|  | |  | h3image 4× | 30.3931 | 38.5870 | -21.2% | 22.84 | 0.2523 | 133.0 |  |
|  | |  | h3image 1× | 7.5526 | 6.7026 | +12.7% | 29.02 | 0.0580 | 119.0 |  |
|  | |  | ay 2× | 7.1859 | 6.5097 | +10.4% | 29.05 | 0.0621 | 114.0 |  |
| 0013 | 0007 | Joint with a shared 1× and 2× loss | h3image 2× | 14.8244 | 17.6414 | -16.0% | 25.51 | 0.1226 | 124.8 | 8.2 |
|  | |  | h3image 4× | 31.5589 | 38.5870 | -18.2% | 22.97 | 0.2519 | 133.3 |  |
|  | |  | h3image 1× | 7.1342 | 6.7026 | +6.4% | 28.88 | 0.0581 | 119.1 |  |
|  | |  | ay 2× | 7.1778 | 6.5097 | +10.3% | 29.12 | 0.0629 | 113.8 |  |
| 0014 | 0006 | Translator alternating 1× and 2× | h3image 2× | 14.9748 | 17.6414 | -15.1% | 25.26 | 0.1240 | 132.4 | 6.0 |
|  | |  | h3image 4× | 30.2851 | 38.5870 | -21.5% | 22.48 | 0.2589 | 139.1 |  |
|  | |  | h3image 1× | 6.3203 | 6.7026 | -5.7% | 29.03 | 0.0548 | 126.9 |  |
| 0015 | 0006 | Translator with a shared 1× and 2× loss | h3image 2× | 15.0509 | 17.6414 | -14.7% | 25.31 | 0.1234 | 123.6 | 7.3 |
|  | |  | h3image 4× | 30.6030 | 38.5870 | -20.7% | 22.56 | 0.2556 | 131.9 |  |
|  | |  | h3image 1× | 6.5589 | 6.7026 | -2.1% | 29.03 | 0.0554 | 117.8 |  |

0014 and 0015 tie on the two primary metrics and help 1×. Alternating updates in 0014 is better
at 1× and uses less compute. Relative to 0007 these two joint variants reduce the separate harm to
both 1× and direct Ay, but neither recovers baseline. The shared-loss 0013 has +6.4% at 1× and +10.3%
on direct Ay. Take the alternating recipe into cross-source comparisons and evaluate the stronger
joint losses only when the other component is held fixed or explicitly included in the deliverable.
Measure the trade on full Axis before selecting a checkpoint.

### H3 component exchange, 2026-12-24

Axis 192, High, null HFF, RF1 and U100, guidance 1. Each entry is patch FID and PSNR.

| Translator | Upscaler | 2× | 4× |
|---|---|---:|---:|
| Stock | Stock | 17.641 / 24.40 | 38.587 / 21.68 |
| 0004 standalone | 0005 conditioned on stock | 16.074 / 25.58 | 34.649 / 23.00 |
| 0007 joint | Stock | 18.162 / 25.08 | 33.182 / 22.33 |
| Stock | 0007 joint | 18.177 / 24.56 | 44.687 / 22.01 |
| 0007 joint | 0007 joint | 14.971 / 25.46 | 31.942 / 22.84 |
| 0007 raw | 0007 raw | 14.988 / 25.46 | 32.161 / 22.83 |

Separating the joint H3 pair loses its 2× benefit in **both** directions. 0007's upscaler is
even worse on a second step when paired with the original translator, reaching 44.69 versus 38.59.
The raw and EMA pair tie on both metrics.

### Robustness controls, 2026-12-24

Axis 192, stock EMAs RF1 → U100, High, null HFF, guidance 1. For a single native cycle
decode clipped RGB and re-encode. Noisy adds normalized latent Gaussian noise of σ=.16 before
that cycle. Double uses .08 independent and .075 blockwise Gaussian noise before two cycles.
All scores are patch FID with the same clean RGB targets.

| Source | Clean | Cycle | Noisy | Double |
|---|---:|---:|---:|---:|
| H3 | 17.641 | 20.274 | 157.358 | 79.640 |
| FLUX.2 | 8.078 | 9.678 | 10.882 | 12.975 |
| Wan 2.1 | 10.381 | 12.397 | 178.681 | 121.999 |

H3 and Wan amplify this noise dramatically. Treat it as a severe fault. Measure typical generated inputs separately. Supplement with held-out mild structured noise, JPEG and actual generated
latents. All 22 translator variants also have clean stock 1×, 2× and 4× validation on the same
192 inputs, including SD 1.5 and XL, whose 4× patch FID exceeds 40 in the RF1 control.

### Full Axis confirmation · H3 RF1 0006 and 0007

Research renderer on 1,000 native posterior means, High, RF1 and U100 EMA, guidance 1, null HFF,
seed 917. Sensitivity from `paired.py` uses the same definition as the full FLUX.2 table.

| Scale | Weights | Patch FID | Δ ± local SE | PSNR | LPIPS | ms |
|---|---|---:|---:|---:|---:|---:|
| 1× | Stock | 1.7157 | — | 29.93 | .0525 | 117.2 |
| 1× | T0006 | 2.0891 | +.3734 ± .0470 | 30.70 | .0491 | 127.1 |
| 2× | Stock | 6.2398 | — | 25.86 | .1236 | 129.7 |
| 2× | T0006 with stock U | 5.1546 | −1.0851 ± .1309 | 26.81 | .1104 | 132.3 |
| 2× | 0007 pair | 4.9045 | −1.3353 ± .1354 | 26.92 | .1079 | 134.0 |
| 4× | Stock | 20.3921 | — | 22.70 | .2637 | 136.6 |
| 4× | T0006 with stock U | 12.8017 | −7.5903 ± .3235 | 23.65 | .2299 | 139.6 |
| 4× | 0007 pair | 14.4010 | −5.9910 ± .4429 | 23.84 | .2261 | 139.8 |

Joint training wins on 2× and fidelity, through a fixed upscaler wins on 4× patch FID.
For the latter, 4× PSNR improved on 99.1% and LPIPS on 96.5% of inputs. Its standalone
patch FID cost at 1k (+21.8%) is substantially larger than on the prefix (+3.1%). Use 1k
replays for selection. The separate CPU-noise check is still needed for a matched native comparison.

## Round 3 · mixed upscaler, on-policy training and restoration, 2026-12-24

Begin each run from U100 RF EMA. The upscaler is the only trainable inference network. The control
uses 4,800 clean updates through High on RGB crops of size 512, batch one, peak 2e−5 and warmup 240.
Use 60%, 25% and 15% 1024², 768² and 512² target images respectively. Precompute one released RF1
translation per native mean with independent draws. Mix H3 35%, FLUX.2 30%, Wan 20% and direct Ay 15%.
Use the [original objective](training_v1.py). The [rollout implementation](recursion_v2.py)
keeps the full context of native means.

- 0017 replaces 40% of the updates with the student's previous 2× output as the input to the
  next step. Only the last step receives gradients. 0018 propagates through both.
- 0019 starts from one-quarter scale and sees supervision only up to half scale. Average-pool the
  second prediction by two before computing the image losses against that measured boundary.
  0020 adds a .03 standardized latent MSE against the original upscaler at the same input and noise.
  0021 adds .005 times a frozen CLIP-L/14 directional quality loss on the unpooled image. These adapt
  the boundary and prior ideas from [OracleZoom](https://arxiv.org/html/2609.06490v3) to existing
  latent-space students. There is no claim of reproducing that paper.
- 0022 replaces 24% of all updates with post-translation noise in standardized Ay RGB codes.
  0023 instead mixes precomputed native noise, a decode, soft sharpening or smoothing, re-encoding
  and a frozen translation in 24% of updates overall. Other source probabilities match 0017.

Axis 192, EMAs, null HFF, guidance 1, Ay High, seed 917. The 2× and 4× columns compare against the
released U100 using one geometric-mean ratio per scale across the three translator families. Cycle
is H3, noisy is H3 and FLUX.2, double is FLUX.2. Negative percent is lower patch FID. Fidelity
and latency columns summarize the six clean translated routes. All AyVAE hashes were unchanged.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | cycle | noisy | double | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0016 | stock | Mixed clean 2× | -6.5% | -13.2% | -9.9% | +1.4% | -4.3% | -6.0% | -6.2% | -2.7% | +0.56 | -0.0123 | 132.7 | 8.5 |
| 0017 | 0016 | Supervised second pass | -4.9% | -12.9% | -9.0% | +4.3% | -3.0% | -6.6% | -6.1% | -3.9% | +0.45 | -0.0119 | 133.1 | 8.7 |
| 0018 | 0017 | Gradient through both passes | -4.7% | -13.4% | -9.1% | +5.4% | -2.9% | -5.2% | -5.5% | -2.1% | +0.46 | -0.0133 | 128.3 | 9.2 |
| 0019 | 0017 | Second pass beyond the target | -6.0% | -12.8% | -9.5% | +3.6% | -3.1% | -6.8% | -4.6% | +0.4% | +0.39 | -0.0131 | 127.6 | 8.2 |
| 0020 | 0019 | Projected loss plus base prior | -6.0% | -12.8% | -9.5% | +3.0% | -3.9% | -6.8% | -4.6% | +0.3% | +0.38 | -0.0130 | 129.1 | 8.6 |
| 0021 | 0020 | Projected loss plus prior and CLIP | -6.1% | -12.8% | -9.5% | +2.7% | -4.2% | -6.8% | -4.8% | +0.0% | +0.37 | -0.0129 | 128.1 | 9.0 |
| 0022 | 0017 | Perturb the translated Ay input | -4.3% | -12.8% | -8.6% | +6.4% | -2.1% | -5.9% | -7.2% | -3.7% | +0.46 | -0.0120 | 129.5 | 8.7 |
| 0023 | 0017 | Corrupt and re-encode before translation | +0.0% | -8.0% | -4.1% | +12.4% | +4.0% | -6.2% | -15.4% | -5.8% | +0.45 | -0.0074 | 135.8 | 8.9 |

0016 has the best average 2× result and the strongest PSNR, with a 4× advantage indistinguishable
from the explicit unrolling variants. The projected steps, prior and small CLIP loss do not clearly
improve the target metric. Keep 0016 as a baseline and test repeated seeds, a longer horizon and stronger
texture terms. Report a tie on 4× for 0016–0022. The corrupted 0023 arm improves H3 severe noise
from 157.358 to 122.71 versus 150.63 in 0017. On FLUX.2 the corresponding numbers are 10.882, 9.99
and 10.03. This benefit is concentrated on H3. Averaging both can obscure that result. Do not
promote 0023 as a universal model. Try a weaker dose, more realistic faults and placing the restoration
loss on the translator as well. Check 0016–0023 paired with better translators.

### Full Axis confirmation · joint or alternating 1× and 2× supervision

Axis 1k, EMA, T1 and U100, null HFF, High, guidance 1, seed 917. Dashes indicate an unused
stage or an unmodified upscaler. The comparison includes the matching released stock pair at each
scale. Recreate with `scripts/analysis/ar13_recursive/panel.py --pairs flux2:1:100:9:9 flux2:1:100:10:- h3image:1:100:13:13 h3image:1:100:14:-`.

| Source | Calls | M | T | U | Scale | Input | Stock | Patch FID | Δ | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| flux2 | 1 | — | 0009 | — | 1× | clean | 0.5524 | 0.6123 | +10.8% | 35.38 | -0.42 | 0.0152 | -0.0008 | 117.6 |
| flux2 | 1 | 100 | 0009 | 0009 | 2× | clean | 2.0355 | 1.7682 | -13.1% | 30.69 | +0.85 | 0.0520 | -0.0090 | 123.6 |
| flux2 | 1 | 100 | 0009 | 0009 | 4× | clean | 8.9316 | 6.7426 | -24.5% | 26.67 | +0.93 | 0.1419 | -0.0276 | 132.8 |
| flux2 | 1 | — | 0010 | — | 1× | clean | 0.5524 | 0.5650 | +2.3% | 36.22 | +0.41 | 0.0145 | -0.0015 | 122.7 |
| flux2 | 1 | 100 | 0010 | — | 2× | clean | 2.0355 | 1.8452 | -9.4% | 30.28 | +0.44 | 0.0563 | -0.0046 | 126.9 |
| flux2 | 1 | 100 | 0010 | — | 4× | clean | 8.9316 | 6.8324 | -23.5% | 26.14 | +0.40 | 0.1551 | -0.0144 | 134.7 |
| h3image | 1 | — | 0013 | — | 1× | clean | 1.7157 | 2.0677 | +20.5% | 30.48 | +0.55 | 0.0501 | -0.0023 | 118.3 |
| h3image | 1 | 100 | 0013 | 0013 | 2× | clean | 6.2398 | 4.7877 | -23.3% | 26.97 | +1.11 | 0.1074 | -0.0162 | 121.9 |
| h3image | 1 | 100 | 0013 | 0013 | 4× | clean | 20.3921 | 14.4791 | -29.0% | 23.97 | +1.26 | 0.2244 | -0.0393 | 130.8 |
| h3image | 1 | — | 0014 | — | 1× | clean | 1.7157 | 1.7235 | +0.5% | 30.71 | +0.78 | 0.0473 | -0.0051 | 123.9 |
| h3image | 1 | 100 | 0014 | — | 2× | clean | 6.2398 | 4.7488 | -23.9% | 26.71 | +0.85 | 0.1093 | -0.0143 | 127.5 |
| h3image | 1 | 100 | 0014 | — | 4× | clean | 20.3921 | 13.0730 | -35.9% | 23.51 | +0.81 | 0.2319 | -0.0318 | 135.9 |

The alternating recipe at 0014 keeps standalone H3 near stock (Δ +.0078, local SE .0275) and
gains 35.9% at 4×. For FLUX.2, 0010's 1× change is +.0126 (SE .0067) with a 23.5% gain at 4×.
Both improve standalone PSNR and LPIPS. The extra 1× cost for the joint pair is significant for both
sources (+.0599 ± .0083 on FLUX.2 and +.3520 ± .0343 on H3). These are local sensitivities to image
composition, without variation over training runs. Carry 0014 and 0010 into new upscaler trials.
Keep 0009 as a FLUX.2 joint reference.

The larger experiment pool adds 19,957 audited 4klsdb originals from AR12 and their freshly
encoded 512 and 256 pixels. The full H3 and FLUX.2 inputs use the original screened posterior means.
No exact benchmark matches. Preserved the ordered source RGB shards and metadata of all 717 AR12
`taiga_mix` shards after hashing every RGB source and confirming the AR13 index reads only RGB.
Removed their 2,151 unused, reproducible AR12 latent arrays (64.38 GiB) to make room for production
candidates and evaluation. The cleanup manifest is `outputs/analysis/ar13_recursive/ar12_mix_reclaimed.json`.
The independent scratch test of three applications of a shared U100 using the EMA boundary passed
with a 12.83 GiB peak on one 512² crop. Nonpersistent buffers need to accompany the EMA state.

### Direct paired contrasts and scratch checks

`scripts/analysis/ar13_recursive/contrast.py` compares two candidates using their correlated changes
on the same Axis 1k images. In the table the second method minus the first is in absolute patch FID
units with an image-level local SE, identical sampler and scales to the preceding confirmation.

| Comparison | 1× Δ ± SE | 2× Δ ± SE | 4× Δ ± SE |
|---|---:|---:|---:|
| FLUX.2 joint → joint with shared loss, 0003 → 0009 | −.1519 ± .0082 | +.0213 ± .0052 | +.2787 ± .0329 |
| FLUX.2 joint with shared loss → alternating, 0009 → 0010 | −.0473 ± .0049 | +.0769 ± .0163 | +.0898 ± .0951 |
| H3 joint with shared loss → alternating, 0013 → 0014 | −.3442 ± .0225 | −.0389 ± .0550 | −1.4062 ± .2531 |
| H3 through U → alternating, 0006 → 0014 | −.3656 ± .0268 | −.4059 ± .0488 | +.2713 ± .1019 |

Treat 0013 and 0014 at 2× and 0009 and 0010 at 4× as unresolved. Comparisons across
training seeds may add uncertainty. On 4×, 0014 trades .457 dB and .0076 LPIPS for its 1.406
patch FID improvement over 0013. Relative to the released weights, both improve on all three 4× metrics.

Scratch preflights for feedback through multiple fixed upscalers (15.79 GiB), a jointly updated pair
plus a second scene for the upscaler (20.54 GiB) and two-image four-call tuning (18.17 GiB) passed.
A CPU comparison of 768 loaded crop pairs gave identical byte targets and crop offsets for the
observed input and the privileged clean input. These tests use only the training pool.

## Round 4 · four-call transfer and a second critic, 2026-12-24

Axis 192, seed 917, EMA, High, released one-step U100, null HFF, guidance 1. Tune only T.
Each pair starts from the corresponding released one-call or four-call model. Both use all their
usual corrected sampling steps at inference. The four-call gradient is through the last prediction.
For 5,600 updates, draw two 512² crops per step with equal chances for 1× and 2×, peak 2e−5 and
280 warmup steps. Target sides are 1024, 768, 512 with probabilities .74, .14 and .12. At 1024
sample the extra audited 4klsdb pool 75% of the time. At standalone 512 use it 40% of the time.
All eight use the same schedule hash and take exactly 6,574 of 11,200 examples from that pool.
Odd runs add the [token head](../ar12_taiga/token_v1.py) to their even partner. This head shares
DINOv2-S activations with running feature matching, with generator strength .35 times the VGG
adversarial weight. Peak allocation was 18.2 GiB and the AyVAE fingerprints matched in every arm.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0024 | stock | FLUX.2 1-call mixed supervision | flux2 2× | 7.5005 | 8.0784 | -7.2% | 28.67 | 0.0642 | 129.5 | 20.5 |
|  | |  | flux2 4× | 19.7759 | 22.2850 | -11.3% | 24.81 | 0.1754 | 136.4 |  |
|  | |  | flux2 1× | 2.0591 | 2.2471 | -8.4% | 35.15 | 0.0158 | 124.0 |  |
|  | |  | flux2 2× mild | 9.5322 | 9.7127 | -1.9% | 28.15 | 0.0724 | 131.0 |  |
|  | |  | flux2 2× noisy | 10.2320 | 10.8822 | -6.0% | 27.23 | 0.0807 | 131.1 |  |
| 0025 | 0024 | FLUX.2 1-call plus DINO critic | flux2 2× | 7.4607 | 8.0784 | -7.6% | 28.63 | 0.0644 | 128.3 | 20.4 |
|  | |  | flux2 4× | 19.7696 | 22.2850 | -11.3% | 24.76 | 0.1759 | 135.6 |  |
|  | |  | flux2 1× | 2.0235 | 2.2471 | -10.0% | 35.11 | 0.0158 | 123.1 |  |
|  | |  | flux2 2× mild | 9.4400 | 9.7127 | -2.8% | 28.11 | 0.0724 | 129.6 |  |
|  | |  | flux2 2× noisy | 10.1200 | 10.8822 | -7.0% | 27.20 | 0.0807 | 129.7 |  |
| 0026 | stock | FLUX.2 4-call mixed supervision | flux2 2× | 7.5096 | 8.0216 | -6.4% | 28.69 | 0.0645 | 157.9 | 24.2 |
|  | |  | flux2 4× | 19.8380 | 22.2193 | -10.7% | 24.79 | 0.1759 | 164.9 |  |
|  | |  | flux2 1× | 2.0188 | 2.1942 | -8.0% | 35.18 | 0.0157 | 219.5 |  |
|  | |  | flux2 2× mild | 9.5676 | 9.6898 | -1.3% | 28.17 | 0.0727 | 159.4 |  |
|  | |  | flux2 2× noisy | 10.2599 | 10.8895 | -5.8% | 27.24 | 0.0810 | 159.5 |  |
| 0027 | 0026 | FLUX.2 4-call plus DINO critic | flux2 2× | 7.4918 | 8.0216 | -6.6% | 28.64 | 0.0646 | 159.3 | 24.0 |
|  | |  | flux2 4× | 19.8799 | 22.2193 | -10.5% | 24.73 | 0.1764 | 164.1 |  |
|  | |  | flux2 1× | 1.9959 | 2.1942 | -9.0% | 35.14 | 0.0157 | 221.0 |  |
|  | |  | flux2 2× mild | 9.4883 | 9.6898 | -2.1% | 28.13 | 0.0727 | 158.1 |  |
|  | |  | flux2 2× noisy | 10.1673 | 10.8895 | -6.6% | 27.21 | 0.0810 | 157.2 |  |
| 0028 | stock | H3 1-call mixed supervision | h3image 2× | 14.3300 | 17.6414 | -18.8% | 25.30 | 0.1210 | 125.0 | 20.1 |
|  | |  | h3image 4× | 30.5297 | 38.5870 | -20.9% | 22.52 | 0.2510 | 133.2 |  |
|  | |  | h3image 1× | 5.9326 | 6.7026 | -11.5% | 29.11 | 0.0534 | 119.1 |  |
|  | |  | h3image 2× mild | 20.2662 | 23.0918 | -12.2% | 24.02 | 0.1665 | 125.7 |  |
|  | |  | h3image 2× noisy | 155.2105 | 157.3580 | -1.4% | 18.30 | 0.4504 | 125.8 |  |
| 0029 | 0028 | H3 1-call plus DINO critic | h3image 2× | 14.2527 | 17.6414 | -19.2% | 25.27 | 0.1214 | 124.4 | 20.0 |
|  | |  | h3image 4× | 30.4746 | 38.5870 | -21.0% | 22.48 | 0.2519 | 132.5 |  |
|  | |  | h3image 1× | 5.8199 | 6.7026 | -13.2% | 29.09 | 0.0535 | 118.0 |  |
|  | |  | h3image 2× mild | 20.2090 | 23.0918 | -12.5% | 23.98 | 0.1667 | 124.9 |  |
|  | |  | h3image 2× noisy | 155.0685 | 157.3580 | -1.5% | 18.29 | 0.4509 | 124.8 |  |
| 0030 | stock | H3 4-call mixed supervision | h3image 2× | 14.1268 | 17.1189 | -17.5% | 25.36 | 0.1200 | 160.1 | 24.5 |
|  | |  | h3image 4× | 30.1687 | 37.4317 | -19.4% | 22.51 | 0.2506 | 166.4 |  |
|  | |  | h3image 1× | 5.7346 | 6.3360 | -9.5% | 29.19 | 0.0524 | 222.7 |  |
|  | |  | h3image 2× mild | 19.8391 | 22.6347 | -12.4% | 24.05 | 0.1663 | 162.0 |  |
|  | |  | h3image 2× noisy | 158.8373 | 161.1750 | -1.5% | 18.25 | 0.4581 | 162.0 |  |
| 0031 | 0030 | H3 4-call plus DINO critic | h3image 2× | 14.0887 | 17.1189 | -17.7% | 25.32 | 0.1205 | 165.8 | 25.4 |
|  | |  | h3image 4× | 30.2659 | 37.4317 | -19.1% | 22.46 | 0.2517 | 166.7 |  |
|  | |  | h3image 1× | 5.6302 | 6.3360 | -11.1% | 29.15 | 0.0525 | 237.2 |  |
|  | |  | h3image 2× mild | 19.8441 | 22.6347 | -12.3% | 24.00 | 0.1664 | 168.3 |  |
|  | |  | h3image 2× noisy | 159.4195 | 161.1750 | -1.1% | 18.22 | 0.4590 | 168.6 |  |

All eight lowered patch FID at each clean scale. The extra critic reduces 1× patch FID by
1.1–1.9% versus its matched ablation. All four 2× scores improve by 0.2–0.6% with the extra
head and all four 4× differences are smaller than .4%. These chain differences are inside
the earlier inference-seed ranges. The head costs about .04 dB at 2× and gives a small LPIPS
regression. Favor the extra head on the 1× tiebreak, and confirm this choice on 1k. On FLUX.2
the one- and four-call chains are comparable. On H3 the four-call advantage shrinks after
training. Both need a comparison with full gradient flow through the corrected solver.

Training clean T alone does little for severe H3 corruption. Mild examples benefit substantially
more. Confirm on actual generation, the separate JPEG test and RGB export chains. In the next set
test all three upscaler sizes on the same clean mixture and extend the translator recipe to Wan
and eight other sources.

### 4 · Additional input checks, 2026-12-24

The AR12 set contains 40 actual generated native inputs per source, with different seeds,
prompt types and dimensions. `shift.py` measures RMS of the original normalized code minus
the re-encoding of its native **floating point** reconstruction. The table gives medians.
The Axis comparison uses 40 512² inputs and is confounded by content and resolution.

| Input | H3 code drift | FLUX.2 code drift | H3 RGB drift, levels | FLUX.2 RGB drift, levels |
|---|---:|---:|---:|---:|
| Generated | .1759 | .2870 | 4.497 | 1.895 |
| Axis mean | .1527 | .1486 | 6.325 | 2.415 |
| Axis after native round trip | .1332 | .1144 | 6.427 | 2.327 |
| Axis severe re-encoded | .1800 | .1159 | 9.834 | 2.388 |

On FLUX.2 the generator shows a large shift in low-frequency latent directions with little
RGB drift. Re-encoding a noisy native decode could miss this case. Next, isolate projection
sensitivity using same-resolution inputs and identical public noise draws. No actual generated
test latent or benchmark reference enters training.

Restored the twelve requested per-route pictures for 40 completed comparisons. A missing
parent directory had caused the image writer to silently skip them. It now creates the parent
and raises on failure. `examples.py` re-rendered from the recorded routes and verified every
per-image PSNR against its original value within .000001 dB. The benchmark and all scores are
unchanged. Open `outputs/analysis/ar13_recursive/compare.html` for synchronized comparisons.

### Crossed attribution for earlier joint pairs · 2026-12-24

Axis 192, EMA, High, RF1, U100, null HFF, guidance 1 and seed 917. Swap either component
from the same joint pair into its otherwise stock chain. T and U each name the single change.
U after T is the proportional effect of adding U to T. Interaction compares the observed
combined FID ratio to the product of the single ratios. Negative values indicate additional
improvement when paired. T log and U log average each component's log effect over both
possible orders, multiplied by 100. They sum to 100 log(T+U FID / stock FID).

| Source / calls / M / T / U | Scale | Stock | T | U | T+U | Δ | U after T | T after U | Interaction | T log | U log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flux2:1:100:3:3 | 2× | 8.0784 | 8.2249 | 7.5293 | 7.2716 | -10.0% | -11.6% | -3.4% | -5.1% | -0.84 | -9.68 |
| flux2:1:100:3:3 | 4× | 22.2850 | 20.8684 | 21.0202 | 19.1484 | -14.1% | -8.2% | -8.9% | -2.7% | -7.95 | -7.22 |
| h3image:1:100:7:7 | 2× | 17.6414 | 18.1620 | 18.1766 | 14.9711 | -15.1% | -17.6% | -17.6% | -20.0% | -8.25 | -8.17 |
| h3image:1:100:7:7 | 4× | 38.5870 | 33.1821 | 44.6872 | 31.9423 | -17.2% | -3.7% | -28.5% | -16.9% | -24.33 | +5.43 |

For H3 at 2×, both single replacements hurt but the pair helps. Relative to the product of
the two effects, the pair is 20% better. In FLUX.2 the single U swap already gives most of
the 2× gain. This decomposition describes which weights work together under the fixed
sampler. The causal effect of selecting a different training recipe requires separate runs.

### Storage and validation preparation

Reclaimed 41.02 GiB of AR12 intermediate weights for AR13. The 52 additional files were
unregistered midpoint checkpoints. Each retained both a raw and an EMA final with matching
tensor names and shapes. All 216 AR12 raw finals remain. See
`outputs/analysis/ar13_recursive/ar12_midpoints_reclaimed.json`. No AR13 training input
or selected AR12 artifact changed.

### Round 3 follow-up · exchange with alternating translators, 2026-12-24

Same Axis 192 crossed protocol as above. Compare 0016 clean, 0018 fully unrolled,
and 0023 restoration. These upscalers were trained using the released translators.

| Source / calls / M / T / U | Scale | Stock | T | U | T+U | Δ | U after T | T after U | Interaction | T log | U log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image:1:100:14:16 | 2× | 17.6414 | 14.9748 | 16.1739 | 15.9612 | -9.5% | +6.6% | -1.3% | +16.3% | -8.86 | -1.15 |
| h3image:1:100:14:16 | 4× | 38.5870 | 30.2851 | 32.5933 | 31.5014 | -18.4% | +4.0% | -3.3% | +23.1% | -13.82 | -6.47 |
| flux2:1:100:10:16 | 2× | 8.0784 | 7.6397 | 7.8859 | 8.3280 | +3.1% | +9.0% | +5.6% | +11.7% | -0.06 | +3.11 |
| flux2:1:100:10:16 | 4× | 22.2850 | 19.9516 | 20.4708 | 21.3596 | -4.2% | +7.1% | +4.3% | +16.5% | -3.41 | -0.84 |
| h3image:1:100:14:18 | 2× | 17.6414 | 14.9748 | 16.3532 | 16.0318 | -9.1% | +7.1% | -2.0% | +15.5% | -9.19 | -0.38 |
| h3image:1:100:14:18 | 4× | 38.5870 | 30.2851 | 32.2269 | 31.3813 | -18.7% | +3.6% | -2.6% | +24.1% | -13.44 | -7.23 |
| flux2:1:100:10:18 | 2× | 8.0784 | 7.6397 | 8.0757 | 8.5038 | +5.3% | +11.3% | +5.3% | +11.3% | -0.21 | +5.34 |
| flux2:1:100:10:18 | 4× | 22.2850 | 19.9516 | 20.5384 | 21.3459 | -4.2% | +7.0% | +3.9% | +16.1% | -3.60 | -0.70 |
| h3image:1:100:14:23 | 2× | 17.6414 | 14.9748 | 16.7972 | 16.4398 | -6.8% | +9.8% | -2.1% | +15.3% | -9.27 | +2.22 |
| h3image:1:100:14:23 | 4× | 38.5870 | 30.2851 | 33.7609 | 32.3045 | -16.3% | +6.7% | -4.3% | +21.9% | -14.32 | -3.45 |
| flux2:1:100:10:23 | 2× | 8.0784 | 7.6397 | 8.5679 | 8.8778 | +9.9% | +16.2% | +3.6% | +9.6% | -1.02 | +10.45 |
| flux2:1:100:10:23 | 4× | 22.2850 | 19.9516 | 22.0043 | 22.6257 | +1.5% | +13.4% | +2.8% | +14.8% | -4.14 | +5.66 |

Adding any of these upscalers to an alternating translator worsens the 2× and 4× score
in all twelve comparisons. On FLUX.2, 0010 + 0016 is even worse than stock at 2×.
One component can compensate for the other, making changes to both counterproductive.
Train the upscaler on updated translator outputs and test the actual pair. The separate
privileged-input dry runs using the model EMA or the stock 500M teacher both passed the
24-update graph check at B1 with 12.28 / 13.22 GiB peaks.

## Round 5A · capacity and the cost of explicit recursion, 2026-12-24

Directly fine-tune the one-step U models. B1, 7,200 updates, 512² crops with full conditioning,
LR 2e−5 with 360 warmup updates and linear decay over the second half. The three sizes share
the exact sample schedule per method, 5bd416bc6 (single) and 4bd5d2e7b (recursive). Opaque
inputs use fixed translated outputs from H3 0014 (32%), FLUX.2 0010 (28%), released Wan (20%)
and direct Ay (20%). Sides 1024, 768 and 512 receive 70%, 18% and 12% of opaque draws.
Use the additional 19,957 photos in 66% of the 1024 bucket. An overall 8% of steps use
transparent Prism layers, from released Ming or Qwen or direct Ay. Odd arms replace 32% of
all steps with supervised 4× using the live first pass without gradients to that pass.
The direct draw percentages are rescaled to keep the transparent share fixed.

Axis 192, stock RF1 plus the tuned U EMA, High, null HFF, guidance 1, seed 917. Each table
compares against the same size stock upscaler. Equal weight per source (H3, FLUX.2 and Wan)
and 2× / 4×. Ay bypasses T. The mean latency in ms includes translation and decoding.
Peak allocations were 9.3, 12.1 and 23.4 GiB. Smoke passed for all models. On the first
real 0033 start the zero-rate graph check rejected one gradient norm (absolute difference
.000549, relative .00847). No live update had run. The unchanged rerun passed, including
both replay orders, and finished all 7,200 steps. The original launcher's failed exit
therefore coexists with the separate completed 0033. Verified all 54 evaluations and the
unchanged AyVAE parameter fingerprints.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0032 | stock | 20M single pass | -10.1% | -13.9% | -12.0% | -10.2% | -14.5% | +0.13 | -0.0044 | 111.6 | 10.8 |
| 0033 | 0032 | 20M plus supervised 4× | -8.2% | -15.4% | -11.9% | -7.0% | -15.2% | +0.15 | -0.0056 | 110.7 | 10.9 |

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0034 | stock | 100M single pass | -7.5% | -11.5% | -9.5% | -5.0% | -8.8% | +0.34 | -0.0122 | 128.5 | 13.1 |
| 0035 | 0034 | 100M plus supervised 4× | -6.7% | -14.0% | -10.4% | -2.3% | -9.2% | +0.35 | -0.0132 | 127.7 | 13.2 |

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0036 | stock | 500M single pass | -12.0% | -17.3% | -14.7% | -8.9% | -10.6% | +0.40 | -0.0187 | 229.2 | 23.3 |
| 0037 | 0036 | 500M plus supervised 4× | -11.0% | -20.4% | -15.8% | -6.3% | -11.7% | +0.41 | -0.0193 | 227.3 | 24.2 |

The additional 4× objective improves the 4× score and weakens 2× in every size. The
geometric mean ties on U20. U100 and U500 show small gains of about one percentage point
which require replication with the selected translators. All six upscaler arms improve
both scales for direct Ay.

### Extending the translation recipe to Wan

RF1 vs RF4 from the original release with stock U100. As in round 4 but extending to 6,400
updates and using the 19,957 photo set at 512 for standalone translation (probability .72).
At 1× use 44 / 18 / 38% on 1024 / 768 / 512. For 2× use 68 / 20 / 12% with extra photos
at 1024 (probability .66). Both have the DINO token critic and train on the same B2
schedule. Same Axis 192 test. Peak 18.2 GiB.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0038 | stock | Wan 2.1 1-call alternating | wan21 2× | 8.8575 | 10.3811 | -14.7% | 27.13 | 0.0771 | 125.2 | 22.9 |
|  | |  | wan21 4× | 22.2590 | 26.9107 | -17.3% | 23.76 | 0.1917 | 133.6 |  |
|  | |  | wan21 1× | 2.9706 | 2.8972 | +2.5% | 32.21 | 0.0270 | 119.3 |  |
| 0039 | stock | Wan 2.1 4-call alternating | wan21 2× | 8.8426 | 10.2026 | -13.3% | 27.15 | 0.0768 | 165.9 | 28.7 |
|  | |  | wan21 4× | 22.2342 | 26.6468 | -16.6% | 23.78 | 0.1920 | 166.3 |  |
|  | |  | wan21 1× | 2.8343 | 2.7848 | +1.8% | 32.21 | 0.0264 | 237.0 |  |

Both call counts improve all chained scores, PSNR and LPIPS on Wan. The 1× patch FID
penalty needs full confirmation. Extend the same starting point to the other eight
one-call translators with a transparent branch for Ming and Qwen.

### Round 4 on all 1,000 Axis images, 2026-12-24

Confirmed EMA translators, stock U100, Ay High, null HFF, guidance 1, seed 917. Use
the research sampler throughout. Compare to the matching released call count.

| Source | Calls | M | T | U | Scale | Input | Stock | Patch FID | Δ | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image | 1 | — | 0029 | — | 1× | clean | 1.7157 | 1.4599 | -14.9% | 30.81 | +0.87 | 0.0463 | -0.0062 | 123.8 |
| h3image | 1 | 100 | 0029 | — | 2× | clean | 6.2398 | 4.1951 | -32.8% | 26.74 | +0.88 | 0.1066 | -0.0171 | 128.5 |
| h3image | 1 | 100 | 0029 | — | 4× | clean | 20.3921 | 12.1452 | -40.4% | 23.52 | +0.81 | 0.2248 | -0.0389 | 136.3 |
| h3image | 4 | — | 0031 | — | 1× | clean | 1.5843 | 1.3834 | -12.7% | 30.89 | +0.93 | 0.0455 | -0.0061 | 219.5 |
| h3image | 4 | 100 | 0031 | — | 2× | clean | 5.8020 | 4.0235 | -30.7% | 26.80 | +0.92 | 0.1058 | -0.0164 | 156.6 |
| h3image | 4 | 100 | 0031 | — | 4× | clean | 19.2526 | 12.1121 | -37.1% | 23.50 | +0.82 | 0.2244 | -0.0368 | 163.9 |
| flux2 | 1 | — | 0025 | — | 1× | clean | 0.5524 | 0.5058 | -8.4% | 36.34 | +0.54 | 0.0142 | -0.0017 | 122.6 |
| flux2 | 1 | 100 | 0025 | — | 2× | clean | 2.0355 | 1.7355 | -14.7% | 30.25 | +0.41 | 0.0554 | -0.0056 | 126.7 |
| flux2 | 1 | 100 | 0025 | — | 4× | clean | 8.9316 | 6.6276 | -25.8% | 26.11 | +0.37 | 0.1524 | -0.0170 | 134.9 |
| flux2 | 4 | — | 0027 | — | 1× | clean | 0.5391 | 0.4947 | -8.2% | 36.38 | +0.54 | 0.0141 | -0.0016 | 220.2 |
| flux2 | 4 | 100 | 0027 | — | 2× | clean | 2.0157 | 1.7423 | -13.6% | 30.28 | +0.42 | 0.0556 | -0.0051 | 156.2 |
| flux2 | 4 | 100 | 0027 | — | 4× | clean | 8.8776 | 6.7306 | -24.2% | 26.10 | +0.39 | 0.1532 | -0.0164 | 163.7 |

All twelve full-size results improve patch FID, PSNR and LPIPS together. Compare this
with the 1× losses of the earlier joint models. The apparent H3 T4 advantage depends
on the scale. At 4× the H3 gap is just .033 and FLUX.2 T1 even leads numerically on both
enlargements. Evaluate the one-call models first. The longer recipe, extra photo mix and
token critic all changed relative to round 2. Their individual effects cannot be isolated
by this comparison.

### Stability checks and experiments before 5B · 2026-12-24

At the same 1024² resolution, the 16 real AR12 generations and 40 Axis posterior means
per source still differ. Median latent drift after native byte export and re-encoding is
.1780 vs .1445 for H3 and .2879 vs .1550 for FLUX.2. RGB drift between first and second
native decodes is 4.51 vs 4.64 and 1.81 vs 2.10 levels respectively. This controls for size,
but not scene content. See `stability.py`.

On 32 training images per source, `recursive_drift.py` generates a random shift, then
subtracts the part visible to native re-encoding before matching its RMS. At the same
median latent displacement (.073 H3, .241 FLUX.2), the median RGB difference from the
clean native decode falls from 8.51 to 2.43 and from 11.24 to 1.10 levels. The second
form has median code drift .165 and .296 after re-encoding. It supplies an extra synthetic
stress case. No generator input is used as training material.

- The first HFF replay scratch run hit a host constant allocation during graph capture.
  Preloading the calibrated kernel, luma weights and quantile table produced a direct match
  to the library and passed the graph checks. One U100 B1 replay used 8.88 GiB. Fully
  differentiated four-call T with one- and two-pass gradients through U100 used 17.87 GiB at B1.
- Two live T1 models (H3 0029, FLUX.2 0025) sharing U100 in a single backward pass used
  25.37 GiB. A third rehearsal input exceeded memory. Recomputing the frozen decoder
  activations in backward passed at 23.23 GiB with all three samples. Both translator
  files and the shared U round-tripped against their EMAs. No parameters of AyVAE changed.
- Re-encoded the 1,000 reserved 4klsdb photos using the AR13 cache settings. The previously
  available AR12 latents at 1024 are FP32. On a strided check of every image, FP16 AR13
  and earlier FP32 holdout means had correlations above .99998. Keep the matched AR13
  controls within each split.

### Round 5A · crossed tuned components, 2026-12-24

Axis 192, seed 917, EMA, RF1, High, null HFF, guidance 1. As before, the marginal
columns measure swapping just one component relative to the other already being tuned.
Compare to the earlier U100 controls with released translation in training.

| Source / calls / M / T / U | Scale | Stock | T | U | T+U | Δ | U after T | T after U | Interaction | T log | U log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image:1:20:29:32 | 2× | 19.5445 | 16.5475 | 17.9520 | 15.5231 | -20.6% | -6.2% | -13.5% | +2.1% | -15.59 | -7.44 |
| h3image:1:20:29:32 | 4× | 43.1752 | 35.9546 | 37.7975 | 33.4285 | -22.6% | -7.0% | -11.6% | +6.2% | -15.29 | -10.29 |
| h3image:1:20:29:33 | 2× | 19.5445 | 16.5475 | 18.0909 | 15.9228 | -18.5% | -3.8% | -12.0% | +4.0% | -14.71 | -5.79 |
| h3image:1:20:29:33 | 4× | 43.1752 | 35.9546 | 36.6511 | 32.7357 | -24.2% | -9.0% | -10.7% | +7.3% | -14.80 | -12.88 |
| h3image:1:100:29:34 | 2× | 17.6414 | 14.2527 | 16.4618 | 14.0345 | -20.4% | -1.5% | -14.7% | +5.5% | -18.64 | -4.23 |
| h3image:1:100:29:34 | 4× | 38.5870 | 30.4746 | 34.5396 | 29.7917 | -22.8% | -2.2% | -13.7% | +9.2% | -19.19 | -6.67 |
| h3image:1:100:29:35 | 2× | 17.6414 | 14.2527 | 16.3546 | 14.1977 | -19.5% | -0.4% | -13.2% | +7.5% | -17.74 | -3.98 |
| h3image:1:100:29:35 | 4× | 38.5870 | 30.4746 | 33.2466 | 29.3621 | -23.9% | -3.7% | -11.7% | +11.8% | -18.01 | -9.31 |
| h3image:1:500:29:36 | 2× | 17.6169 | 14.1231 | 15.8408 | 13.6438 | -22.6% | -3.4% | -13.9% | +7.4% | -18.52 | -7.04 |
| h3image:1:500:29:36 | 4× | 38.9148 | 30.2310 | 32.7970 | 29.2392 | -24.9% | -3.3% | -10.8% | +14.8% | -18.37 | -10.22 |
| h3image:1:500:29:37 | 2× | 17.6169 | 14.1231 | 15.7358 | 13.7428 | -22.0% | -2.7% | -12.7% | +8.9% | -17.82 | -7.01 |
| h3image:1:500:29:37 | 4× | 38.9148 | 30.2310 | 31.5660 | 28.9234 | -25.7% | -4.3% | -8.4% | +17.9% | -17.00 | -12.68 |
| flux2:1:20:25:32 | 2× | 10.1414 | 9.4706 | 9.0757 | 8.9027 | -12.2% | -6.0% | -1.9% | +5.0% | -4.38 | -8.64 |
| flux2:1:20:25:32 | 4× | 28.0323 | 25.8685 | 24.1795 | 22.6640 | -19.2% | -12.4% | -6.3% | +1.6% | -7.25 | -14.00 |
| flux2:1:20:25:33 | 2× | 10.1414 | 9.4706 | 9.3642 | 9.1879 | -9.4% | -3.0% | -1.9% | +5.1% | -4.37 | -5.50 |
| flux2:1:20:25:33 | 4× | 28.0323 | 25.8685 | 23.9850 | 23.0400 | -17.8% | -10.9% | -3.9% | +4.1% | -6.03 | -13.59 |
| flux2:1:100:25:34 | 2× | 8.0784 | 7.4607 | 7.5101 | 7.3169 | -9.4% | -1.9% | -2.6% | +5.5% | -5.28 | -4.62 |
| flux2:1:100:25:34 | 4× | 22.2850 | 19.7696 | 20.0315 | 18.8144 | -15.6% | -4.8% | -6.1% | +5.9% | -9.12 | -7.81 |
| flux2:1:100:25:35 | 2× | 8.0784 | 7.4607 | 7.6712 | 7.4974 | -7.2% | +0.5% | -2.3% | +5.8% | -5.12 | -2.34 |
| flux2:1:100:25:35 | 4× | 22.2850 | 19.7696 | 19.6286 | 18.9069 | -15.2% | -4.4% | -3.7% | +8.6% | -7.86 | -8.58 |
| flux2:1:500:25:36 | 2× | 8.0245 | 7.2778 | 7.0658 | 6.8501 | -14.6% | -5.9% | -3.1% | +6.9% | -6.43 | -9.39 |
| flux2:1:500:25:36 | 4× | 22.5200 | 19.3921 | 18.9633 | 18.0610 | -19.8% | -6.9% | -4.8% | +10.6% | -9.91 | -12.15 |
| flux2:1:500:25:37 | 2× | 8.0245 | 7.2778 | 7.2331 | 7.0120 | -12.6% | -3.7% | -3.1% | +6.9% | -6.44 | -7.05 |
| flux2:1:500:25:37 | 4× | 22.5200 | 19.3921 | 18.2517 | 17.8865 | -20.6% | -7.8% | -2.0% | +13.8% | -8.49 | -14.55 |

23 of the 24 point estimates improve over using the same T with released U. The
remaining one is a small regression. This reverses the preceding set of twelve losses.
The data mix and duration also changed. A larger benefit from the upscaler is visible
on 20M than on 100M. Among all 27 possible combinations of one universal U per size,
paired with the best common T per source, 0032 / 0034 / 0036 with 0029 / 0025 gives
−18.84% combined. Using the recursive U0037 at 500M instead gives −18.77%. The
entire all-tuned spread is .60 percentage points. Do not use that order to decide the
final recipe without the 1k results. The same 0036/0037 pair lowers direct Ay Prism
alpha MAE from .00146 to .00117, compared with released 500M and the High decoder.

### Round 5A · which gain survives on Axis 1k, 2026-12-24

RF1, null HFF, High, guidance 1, EMA, research draws, seed 917. Swap only U on top
of the corresponding confirmed round 4 translator. Released stock pairs are the table
reference. Compare directly to the preceding translator-only table.

| Source | Calls | M | T | U | Scale | Input | Stock | Patch FID | Δ | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image | 1 | 100 | 0029 | 0034 | 2× | clean | 6.2398 | 4.2215 | -32.3% | 26.84 | +0.99 | 0.1064 | -0.0172 | 124.6 |
| h3image | 1 | 100 | 0029 | 0034 | 4× | clean | 20.3921 | 11.4008 | -44.1% | 23.73 | +1.02 | 0.2195 | -0.0442 | 132.4 |
| h3image | 1 | 100 | 0029 | 0035 | 2× | clean | 6.2398 | 4.2695 | -31.6% | 26.82 | +0.97 | 0.1067 | -0.0169 | 124.9 |
| h3image | 1 | 100 | 0029 | 0035 | 4× | clean | 20.3921 | 10.6753 | -47.6% | 23.73 | +1.03 | 0.2185 | -0.0451 | 133.2 |
| flux2 | 1 | 100 | 0025 | 0034 | 2× | clean | 2.0355 | 1.7348 | -14.8% | 30.59 | +0.75 | 0.0526 | -0.0083 | 124.6 |
| flux2 | 1 | 100 | 0025 | 0034 | 4× | clean | 8.9316 | 5.9446 | -33.4% | 26.55 | +0.81 | 0.1414 | -0.0281 | 135.8 |
| flux2 | 1 | 100 | 0025 | 0035 | 2× | clean | 2.0355 | 1.8115 | -11.0% | 30.53 | +0.69 | 0.0535 | -0.0075 | 132.2 |
| flux2 | 1 | 100 | 0025 | 0035 | 4× | clean | 8.9316 | 5.9204 | -33.7% | 26.53 | +0.79 | 0.1418 | -0.0277 | 139.1 |

The full test revises the interpretation from the short screen. Relative to T with the
released U, the additional change at 2× is +.026 ± .041 / +.074 ± .042 for H3 and
−.001 ± .021 / +.076 ± .024 for FLUX.2 (0034 / 0035). At 4× both upscalers improve
both sources, by .68–1.47. Comparing recursive versus single updates directly gives
H3 −.726 ± .085 at 4× and +.048 ± .017 at 2×. For FLUX.2 the same comparison gives
−.024 ± .046 and +.077 ± .009. Uncertainty is the local paired image standard error
at fixed weights and inference seed. The recursive updates help H3 and trade away
first-pass quality on FLUX.2. Test a smaller fraction of second passes, a stronger
detail objective and replications rather than assuming one schedule wins everywhere.

### Round 5A · joint sensitivity across routes, 2026-12-24

`paired_panel.py --pairs h3image:1:100:29:35 flux2:1:100:25:35` keeps all sixteen
patches, both magnifications and both translators attached to the same Axis image.
The geometric mean patch FID reduction relative to the stock pair is 32.20% ± 1.31
percentage points on all 1,000 images, with −21.96% at 2× and −41.09% at 4×.
The single-pass training alternative 0034 is +.38 ± .48 points vs 0035 over these four
routes, effectively tied overall. Local standard errors condition on these weights and
noise seeds. They cannot account for training variation or selection bias.

Reclaimed 123.87 GiB of AR12's public generator cache after matching the size and digest
of the 26 H3 text encoder and diffusion shards to the upstream revision
`8ced60068623def5b74b4d10558117cb61d6482d`. The H3 VAE, prompt embeddings, all 40 cached
generator latents and native decodes remain local. The record is in
`outputs/analysis/ar13_recursive/ar12_generator_reclaimed.json`. Restore with
`python -I scripts/setup/download_models.py --name h3_image_generator` if new sampling is needed.

## Round 5B · eight more one-call translators, 2026-12-24

Apply 0038's recipe to each remaining released RF1 translator. Keep the original U100
and all codecs frozen. Alternate direct 1× and end-to-end 2× RGB gradients with equal
probability. The feature discriminator combines VGG and DINO token heads with token
fraction .35. Use 6,400 updates with batches of two at 2e−5 and a 320-update warmup.
At 2× sample 1024, 768 and 512 targets at .68/.20/.12. At 1× sample them at
.44/.18/.38. Supplement 66% of 1024 enlargement views and 72% of 512 translation views
with the additional screened photos. For Ming and Qwen reserve 20% of steps for
transparent layers in each objective. Compare EMA, Axis 192, High, null HFF, guidance 1,
seed 917, against stock on exactly the same route. Times are milliseconds per image.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0040 | stock | DinaC3 1-call alternating | dinac3 2× | 10.0878 | 13.2583 | -23.9% | 26.19 | 0.0901 | 128.8 | 23.3 |
|  | |  | dinac3 4× | 23.7439 | 33.2299 | -28.5% | 22.88 | 0.2062 | 135.4 |  |
|  | |  | dinac3 1× | 4.0410 | 4.7991 | -15.8% | 30.36 | 0.0382 | 123.8 |  |
| 0041 | stock | FLUX.1 1-call alternating | flux1 2× | 9.2382 | 10.9206 | -15.4% | 27.78 | 0.0765 | 127.8 | 23.2 |
|  | |  | flux1 4× | 22.8393 | 28.5431 | -20.0% | 24.21 | 0.1961 | 135.1 |  |
|  | |  | flux1 1× | 2.8821 | 2.9653 | -2.8% | 33.44 | 0.0230 | 123.0 |  |
| 0042 | stock | KVAE 3.0 1-call alternating | kvae30 2× | 7.1002 | 7.5773 | -6.3% | 28.79 | 0.0632 | 123.9 | 22.7 |
|  | |  | kvae30 4× | 19.0497 | 21.0530 | -9.5% | 24.91 | 0.1746 | 132.0 |  |
|  | |  | kvae30 1× | 1.8281 | 2.0191 | -9.5% | 35.47 | 0.0140 | 117.6 |  |
| 0043 | stock | SD 3.5 1-call alternating | sd35 2× | 9.6020 | 11.3625 | -15.5% | 27.41 | 0.0799 | 123.4 | 22.5 |
|  | |  | sd35 4× | 22.8512 | 28.6486 | -20.2% | 23.93 | 0.1979 | 130.9 |  |
|  | |  | sd35 1× | 3.2802 | 3.2538 | +0.8% | 32.63 | 0.0271 | 118.4 |  |
| 0044 | stock | SD 1.5 1-call alternating | sd15 2× | 15.7920 | 20.8070 | -24.1% | 24.38 | 0.1349 | 124.7 | 22.8 |
|  | |  | sd15 4× | 32.8109 | 45.2663 | -27.5% | 21.63 | 0.2644 | 132.8 |  |
|  | |  | sd15 1× | 7.3072 | 8.4818 | -13.8% | 27.81 | 0.0664 | 118.9 |  |
| 0045 | stock | SDXL 1-call alternating | sdxl 2× | 15.9443 | 20.5107 | -22.3% | 24.74 | 0.1340 | 123.9 | 22.7 |
|  | |  | sdxl 4× | 32.4277 | 42.8779 | -24.4% | 21.99 | 0.2667 | 131.9 |  |
|  | |  | sdxl 1× | 7.1478 | 8.3899 | -14.8% | 28.25 | 0.0645 | 117.8 |  |
| 0046 | stock | Ming 1-call alternating with transparency | ming 2× | 8.7784 | 10.0932 | -13.0% | 27.40 | 0.0757 | 125.1 | 25.0 |
|  | |  | ming 4× | 22.0508 | 26.3924 | -16.5% | 23.98 | 0.1913 | 134.8 |  |
|  | |  | ming 1× | 3.0928 | 2.9198 | +5.9% | 32.63 | 0.0258 | 119.4 |  |
| 0047 | stock | Qwen 1-call alternating with transparency | qwen 2× | 9.4561 | 11.2694 | -16.1% | 27.38 | 0.0802 | 132.0 | 25.8 |
|  | |  | qwen 4× | 24.1489 | 31.5086 | -23.4% | 23.81 | 0.2044 | 138.3 |  |
|  | |  | qwen 1× | 3.1166 | 3.2019 | -2.7% | 32.79 | 0.0259 | 126.7 |  |

All eight improve on both translated enlargements. The geometric mean ratios to release
give −17.27% at 2×, −21.46% at 4× and −6.88% standalone. Including H3 0029, FLUX.2
0025 and Wan 0038, the complete set of 11 RF1 translators gives −16.38% at 2× and
−20.17% at 4×, with corresponding PSNR gains +.705 and +.624 dB and LPIPS differences
−.01305 and −.03474. At 1× all improve PSNR and LPIPS, but patch FID rises 5.9%
on Ming, 2.5% on Wan and .8% on SD 3.5. The last change is near the noise floor.
Recheck all three with more photos at native size and full 1k validation. Next repeat
the exact intervention on the RF4 checkpoints, retaining the final-call gradient
convention of 0027 and 0031. Test transparent outputs separately.

### Round 5B · transparent one-call translators

Prism 256 reserved 512² layers, High, EMA, seeds 917 and 7081, null HFF, guidance 1. Size 0
indicates standalone translation, size 100 uses the released U100 for 2×. Edge MAE
is calculated over non-flat opacity. Composite PSNR averages black and white backgrounds.

| Prism | Stock alpha MAE | New | Stock edge MAE | New | Stock dB | New | Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ming:1:0:46 | 0.001515 | 0.001348 | 0.02204 | 0.01937 | 39.546 | 40.708 | +1.162 |
| ming:1:100:46 | 0.003547 | 0.002940 | 0.05563 | 0.04630 | 32.539 | 34.035 | +1.496 |
| qwen:1:0:47 | 0.001735 | 0.001561 | 0.02592 | 0.02327 | 38.490 | 39.517 | +1.027 |
| qwen:1:100:47 | 0.004084 | 0.003443 | 0.06502 | 0.05499 | 31.676 | 33.075 | +1.399 |

Both translators improve opacity and composite PSNR at both sizes. Ming's standalone RGB
patch FID screen therefore warrants a separate decision from its transparent performance.
The complete 192-image clean screen now has all 160 stock references across 11 sources,
two call counts, three U sizes and both magnifications, including standalone and direct Ay.

### Round 5B · public sampler, 2026-12-24

Axis 1k, same public loader and CPU noise convention as round 1. H3 through the old
H3→FLUX.2 translator or native FLUX.2 with 1.x 200M and the FLUX.2 small decoder are
compared to released Steppe 2.0 T1 and U100 with High. The two new rows per scale are
the indicated RF1 EMA translator with released U100 and the same translator with
0035. PSNR and LPIPS differences are against 2.0. `public_panel.py --folder trial5
--release outputs/analysis/ar13_recursive/package_trial5` checks the exact exported hashes.

| Public chain | T/U | 1.x | 2.0 | AR13 | vs 1.x | vs 2.0 | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flux2:100:2:candidate | 25/35 | 1.7102 | 2.0714 | 1.8234 | +6.6% | -12.0% | 30.52 | +0.69 | 0.0535 | -0.0076 | 129.5 |
| flux2:100:2:translator | 25/— | 1.7102 | 2.0714 | 1.7616 | +3.0% | -15.0% | 30.25 | +0.41 | 0.0554 | -0.0057 | 130.0 |
| flux2:100:4:candidate | 25/35 | 4.9189 | 8.5878 | 5.7805 | +17.5% | -32.7% | 26.64 | +0.78 | 0.1409 | -0.0259 | 141.4 |
| flux2:100:4:translator | 25/— | 4.9189 | 8.5878 | 6.4894 | +31.9% | -24.4% | 26.23 | +0.36 | 0.1513 | -0.0155 | 138.9 |
| h3image:100:2:candidate | 29/35 | 3.8676 | 6.3235 | 4.2626 | +10.2% | -32.6% | 26.81 | +0.95 | 0.1068 | -0.0174 | 128.5 |
| h3image:100:2:translator | 29/— | 3.8676 | 6.3235 | 4.2056 | +8.7% | -33.5% | 26.73 | +0.86 | 0.1067 | -0.0176 | 132.1 |
| h3image:100:4:candidate | 29/35 | 12.7123 | 19.3053 | 10.4705 | -17.6% | -45.8% | 23.80 | +0.94 | 0.2178 | -0.0432 | 134.7 |
| h3image:100:4:translator | 29/— | 12.7123 | 19.3053 | 11.8300 | -6.9% | -38.7% | 23.59 | +0.73 | 0.2242 | -0.0368 | 138.1 |

Both H3 chains beat the 1.x reference at 4×, by 6.9% and 17.6%. Neither catches it
at 2×. FLUX.2 retains a 3.0% gap for T alone at 2× and a 17.5% gap for T+U at 4×.
Adding 0035 consistently helps 4× and costs .057–.062 patch FID at 2×. Test the
500M consumer and lower recursive weights. Avoid extrapolating from research-only noise
to public deployment.

Prepared a separate, immutable cache prefix `wide` with these two translators and the nine
other RF1 pilots. `audit_translations.py` matched all 74 arrays and 165,888 input views to
their exact checkpoint digests and ordered means. An initial metadata naming conflict in
the audit script was fixed before this verification. No cache inputs changed.

### Round 5B · visual checks and memory probes, 2026-12-24

With U100 0035 on H3 0029 / FLUX.2 0025, AlexNet LPIPS worsened by more than .02
relative to the release on 2 / 1 images at 2× and 15 / 19 at 4×. The four groups use
the same research sampler and all 1,000 Axis images as above. Re-rendered all 37
flagged comparisons, checked per-image PSNR against the original scores and reviewed
the matches. The large changes include fine foliage behind an elephant (0052),
moss (0425), leaf veins (0473, 0520) and the grain of sand (0263). The issue is
reinterpreting local detail. For example on 0263, FLUX.2 4× adds granular detail but
loses 1.31 dB and .045 LPIPS. Across the flagged 4× group, output / reference summed
absolute luma gradients rise from .908 to 1.060 (H3) and 1.026 to 1.191 (FLUX.2).
In contrast, in the top 10% by target gradient, the two ratios rise from .576 to .710
and .595 to .753, improving mean LPIPS by .0966 and .0868. In the bottom 10% the
ratios fall from 1.280 to 1.029 and 1.341 to 1.122. The global improvements mask
some local errors. See `strata.py` with `--examples` for the replay commands. Sort by
largest LPIPS increase in the comparison viewer.

Also inspected 11 real generator inputs per source at 2×, with six per source at 4×,
using the same public cases as above and the original native reconstructions.
The crops include lettering, illustrations, skin, hair, foliage, fog and textiles.
In FLUX.2 `cross_1024_type_99281` the stock 4× output gives the pine needles ragged,
high-contrast edges. The tuned result makes them cleaner. H3 `clean_1024_7583`
changes the periodic pattern in the green fabric into a finer weave under either
upscaler. Tuned output is smoother. No gross scene failure in this sample. Native
reconstruction at the generator's resolution is a visual reference only.

On the 16 matching 1024² generator pairs in `stability.py`, compare the chain on the
original latent to the chain on the native byte decode and re-encode, with public noise
held fixed. All entries are medians in 8-bit levels. Excess subtracts the change in
native RGB after bringing the output back to 1024². Coarse averages the residual over
32² blocks. Raw drift is from the pooled enlarged image to the original native decode.

| 2× path | Output difference | Excess | Coarse | Raw drift | Detail RMS |
|---|---:|---:|---:|---:|---:|
| H3 1.x 200M | 6.065 | 5.107 | .669 | 8.450 | 4.596 |
| H3 2.0 100M | 6.145 | 4.987 | .687 | 8.751 | 6.240 |
| H3 0029 + 0035 | 6.756 | 5.369 | .866 | 7.613 | 5.179 |
| FLUX.2 1.x 200M | 2.088 | 1.446 | .323 | 2.810 | 2.752 |
| FLUX.2 2.0 100M | 1.792 | 1.647 | .446 | 3.022 | 2.443 |
| FLUX.2 0025 + 0035 | 1.870 | 1.707 | .429 | 2.898 | 2.446 |

The pooled outputs are closer to the source for both tuned pairs. H3 is also more
sensitive to the change of input, including at coarse scales. Check this tradeoff
after targeted restoration training. These tests have no ground truth enlargement.

Scratch graph checks at batch two and 512² crops used 22.69 GiB for H3 with three
frozen consumer sizes, relay and clean consistency. Matching a privileged, directly
encoded Ay reference with a fixed U500 used 17.61 GiB. A 500M upscaler at batch two
exhausted memory during backward. Recomputing 20 of 24 blocks passed at 24.47 GiB.
Full four-call gradients at batch two with the additional clean translator teacher
also ran out of memory. Use a smaller batch or checkpoint the translator calls.
These failures preceded the next round's smoke tests. After the failed dependencies
were separated, all eight unchanged RF4 smoke tests passed.

## Round 5C · remaining four-call translators, 2026-12-24

Repeat round 5B at the same step count, data order, learning rate and 1× / 2×
schedule, starting from each corresponding published RF4 base. Corrected four-call flow
with shift 1.25 and correction .55. Backpropagate through the last call. Stock U100,
Axis 192, EMA, High, null HFF, guidance 1, seed 917. Durations exclude graph capture.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0048 | stock | DinaC3 4-call alternating | dinac3 2× | 10.0334 | 12.9938 | -22.8% | 26.22 | 0.0898 | 164.2 | 28.3 |
|  | |  | dinac3 4× | 23.8367 | 32.5435 | -26.8% | 22.88 | 0.2054 | 165.7 |  |
|  | |  | dinac3 1× | 3.9849 | 4.6763 | -14.8% | 30.38 | 0.0377 | 230.5 |  |
| 0049 | stock | FLUX.1 4-call alternating | flux1 2× | 9.1850 | 10.7148 | -14.3% | 27.81 | 0.0763 | 160.7 | 28.1 |
|  | |  | flux1 4× | 22.6387 | 27.8872 | -18.8% | 24.24 | 0.1957 | 163.4 |  |
|  | |  | flux1 1× | 2.7640 | 2.8262 | -2.2% | 33.44 | 0.0227 | 229.2 |  |
| 0050 | stock | KVAE 3.0 4-call alternating | kvae30 2× | 7.1547 | 7.5532 | -5.3% | 28.80 | 0.0633 | 157.7 | 27.5 |
|  | |  | kvae30 4× | 19.3850 | 21.0332 | -7.8% | 24.86 | 0.1764 | 164.8 |  |
|  | |  | kvae30 1× | 1.8178 | 1.9999 | -9.1% | 35.51 | 0.0140 | 219.2 |  |
| 0051 | stock | SD 3.5 4-call alternating | sd35 2× | 9.4907 | 11.2037 | -15.3% | 27.43 | 0.0796 | 157.2 | 27.2 |
|  | |  | sd35 4× | 23.0041 | 28.3945 | -19.0% | 23.95 | 0.1976 | 164.6 |  |
|  | |  | sd35 1× | 3.1499 | 3.1271 | +0.7% | 32.66 | 0.0266 | 220.9 |  |
| 0052 | stock | SD 1.5 4-call alternating | sd15 2× | 15.3276 | 19.7092 | -22.2% | 24.43 | 0.1335 | 158.0 | 27.7 |
|  | |  | sd15 4× | 32.8417 | 41.8480 | -21.5% | 21.61 | 0.2624 | 163.4 |  |
|  | |  | sd15 1× | 7.0327 | 8.0511 | -12.6% | 27.85 | 0.0651 | 221.8 |  |
| 0053 | stock | SDXL 4-call alternating | sdxl 2× | 15.0999 | 19.1491 | -21.1% | 24.81 | 0.1310 | 157.3 | 27.5 |
|  | |  | sdxl 4× | 31.6417 | 39.9466 | -20.8% | 22.05 | 0.2622 | 162.5 |  |
|  | |  | sdxl 1× | 6.7608 | 7.7569 | -12.8% | 28.33 | 0.0623 | 219.8 |  |
| 0054 | stock | Ming 4-call alternating with transparency | ming 2× | 8.6875 | 9.9497 | -12.7% | 27.44 | 0.0752 | 160.3 | 29.7 |
|  | |  | ming 4× | 22.0092 | 26.1217 | -15.7% | 24.02 | 0.1912 | 166.2 |  |
|  | |  | ming 1× | 2.9355 | 2.7900 | +5.2% | 32.65 | 0.0253 | 222.5 |  |
| 0055 | stock | Qwen 4-call alternating with transparency | qwen 2× | 9.4567 | 11.0606 | -14.5% | 27.42 | 0.0797 | 165.5 | 30.6 |
|  | |  | qwen 4× | 24.5318 | 31.0278 | -20.9% | 23.85 | 0.2038 | 167.2 |  |
|  | |  | qwen 1× | 2.9658 | 3.0687 | -3.4% | 32.84 | 0.0254 | 236.1 |  |

With 0027, 0031 and 0039, all eleven four-call models gain at both magnifications.
The aggregate ratios relative to their own stock variants are −15.25% at 2× and
−18.12% at 4×. Ming, SD 3.5 and Wan again have higher standalone patch FID.

Across both call counts, **all 44** pairs of updated versus stock enlargements improve
patch FID. All 66 clean combinations improve both PSNR and LPIPS. The geometric mean
patch FID changes relative to the matching stock chain are −6.65%, −15.82%, −19.15%
at 1×, 2× and 4×, respectively. The additional three calls cost 88%, 28%, 23% in
geometric mean end-to-end latency. Relative to the one-call fine-tunes, the four-call
fine-tunes improve 1× by 3.50%, 2× by 1.08%, and change 4× by +.06%. For enlargement
the difference is small on this prefix, within earlier seed ranges. Compare fully
differentiated calls against 0027 and 0031 before deciding the longer schedule.

Use the one-call translated pools for the next upscaler experiment. Compare training
on all 11 against the smaller pilot pool, replicate the seed, and vary pixel,
adversarial, energy, token, distribution weights and learning rate. Measure on both
stock and candidate translations.

### R5 public replay · periodic error

On the same Axis 1k public U100 images as the R5B comparison, separate the luma error
at each pixel modulo 16 into nested periodic parts with
[synthesis_grid.py](../../scripts/analysis/ar13_recursive/synthesis_grid.py). Values are
byte levels. RMS is the norm of the mean pattern excluding DC, normalized by 256 pixels
inside the square root. Debiased excludes self-products from the mean squared norm.
Each P column is the additional RMS after projecting away shorter periods. The last
column compares the fraction of gradient on 16-pixel boundaries against the target.
Control uses the released pair. Translator uses T0029 or T0025 and released U.
Candidate adds U0035. All are one-call EMAs with High, seed 917, null HFF and guidance 1.

| Route | RMS | Debiased | Per-image median | P2 | P4 | P8 | P16 | 16-grid gradient ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image_100_2_control | 0.1723 | 0.1719 | 0.2715 | 0.0162 | 0.1326 | 0.0952 | 0.0528 | 0.9888 |
| h3image_100_4_control | 0.2081 | 0.2076 | 0.3610 | 0.0105 | 0.1038 | 0.1289 | 0.1257 | 0.9866 |
| flux2_100_2_control | 0.1239 | 0.1236 | 0.1922 | 0.0152 | 0.1083 | 0.0447 | 0.0373 | 0.9939 |
| flux2_100_4_control | 0.1475 | 0.1471 | 0.2705 | 0.0140 | 0.1001 | 0.1008 | 0.0370 | 0.9886 |
| h3image_100_2_translator | 0.3258 | 0.3254 | 0.3479 | 0.0147 | 0.1065 | 0.1508 | 0.2680 | 0.9847 |
| h3image_100_2_candidate | 0.3651 | 0.3647 | 0.3766 | 0.0159 | 0.2044 | 0.2052 | 0.2217 | 0.9998 |
| h3image_100_4_translator | 0.2195 | 0.2191 | 0.3632 | 0.0113 | 0.0946 | 0.1085 | 0.1654 | 0.9862 |
| h3image_100_4_candidate | 0.3119 | 0.3115 | 0.4015 | 0.0147 | 0.1832 | 0.1723 | 0.1838 | 1.0137 |
| flux2_100_2_translator | 0.1766 | 0.1763 | 0.2124 | 0.0167 | 0.0832 | 0.0775 | 0.1342 | 0.9985 |
| flux2_100_2_candidate | 0.2138 | 0.2135 | 0.2322 | 0.0185 | 0.1494 | 0.1061 | 0.1086 | 1.0140 |
| flux2_100_4_translator | 0.1449 | 0.1445 | 0.2674 | 0.0148 | 0.0974 | 0.0769 | 0.0734 | 0.9921 |
| flux2_100_4_candidate | 0.2412 | 0.2409 | 0.3118 | 0.0185 | 0.1677 | 0.1285 | 0.1150 | 1.0201 |

The larger repeatable pattern is small in absolute terms, but can be measured reliably.
H3 2× gains a large 16-pixel component after changing the translator and gains shorter
periods after changing the upscaler. Average boundary gradient matching misses this.
Test the AR12 phase penalty at a full 16-pixel period on the upscaler and translator
separately. Preserve the patch FID and fidelity checks.

### Additional controls · 2026-12-24

The public runtime preserves ordering under HFF changes but the range shrinks. Take
32 evenly spaced Axis images, run null HFF, then set .25 to .90, then raise guidance
from 1 to 1.6 while keeping .90. Use CPU draws and the R5 pair above. "Δ detail" is
the measured Immerkaer quantile at .90 minus .25. The PSNR range uses guidance 1.
Reproduce with [controls.py](../../scripts/analysis/ar13_recursive/controls.py).

| Chain | Null | .25 | .55 | .80 | .90 | .90 at 1.6 | Δ detail | Monotonic | PSNR null → .90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ay_100_2_candidate | 0.635 | 0.521 | 0.599 | 0.654 | 0.688 | 0.720 | 0.167 | 100% | 30.85 → 30.59 |
| ay_100_2_control | 0.636 | 0.455 | 0.577 | 0.666 | 0.718 | 0.760 | 0.263 | 100% | 30.50 → 29.99 |
| flux2_100_2_candidate | 0.644 | 0.542 | 0.612 | 0.658 | 0.687 | 0.713 | 0.145 | 100% | 30.19 → 30.03 |
| flux2_100_2_control | 0.661 | 0.463 | 0.596 | 0.689 | 0.740 | 0.779 | 0.277 | 100% | 29.49 → 29.10 |
| h3image_100_2_candidate | 0.646 | 0.545 | 0.614 | 0.661 | 0.690 | 0.713 | 0.145 | 100% | 26.63 → 26.54 |
| h3image_100_2_control | 0.668 | 0.465 | 0.600 | 0.697 | 0.749 | 0.787 | 0.283 | 100% | 25.62 → 25.46 |

In all three cases the original HFF ordering survives. A user would get only half
of the earlier difference on the same translated inputs and slider endpoints.
Try supervised HFF replay and match conditional changes to the released model.
Keep null HFF for selection.

On the 256 reserved transparent Prism layers, use the same seeds 917 and 7081,
High, guidance 1 and null HFF. Four-call checkpoints 0054 and 0055 use stock U100
for 2×. A size of 0 denotes translation only. Average composited PSNR over both
backgrounds.

| Prism | Stock alpha MAE | New | Stock edge MAE | New | Stock dB | New | Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ming:4:0:54 | 0.001278 | 0.001254 | 0.01840 | 0.01787 | 40.131 | 41.018 | +0.887 |
| ming:4:100:54 | 0.003187 | 0.002824 | 0.04994 | 0.04436 | 32.888 | 34.265 | +1.377 |
| qwen:4:0:55 | 0.001537 | 0.001460 | 0.02286 | 0.02186 | 38.936 | 39.784 | +0.848 |
| qwen:4:100:55 | 0.003825 | 0.003339 | 0.06122 | 0.05349 | 31.851 | 33.220 | +1.369 |

All four opacity and edge comparisons improve along with the composites.

### R5C · full-size validation

Axis v1 1k at 1024², research sampler, EMA, High, seed 917, null HFF, guidance 1.
First, Wan 2.1 with the released U100, next the 500M students with updated RF1
translators. Match released T and U to call count and size.

| Source | Calls | M | T | U | Scale | Input | Stock | Patch FID | Δ | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wan21 | 1 | — | 0038 | — | 1× | clean | 0.6760 | 0.7695 | +13.8% | 34.11 | +0.74 | 0.0232 | -0.0013 | 118.8 |
| wan21 | 1 | 100 | 0038 | — | 2× | clean | 2.9562 | 2.2523 | -23.8% | 28.96 | +0.64 | 0.0660 | -0.0072 | 126.4 |
| wan21 | 1 | 100 | 0038 | — | 4× | clean | 12.3480 | 7.8633 | -36.3% | 25.11 | +0.52 | 0.1675 | -0.0228 | 134.7 |
| wan21 | 4 | — | 0039 | — | 1× | clean | 0.6425 | 0.7145 | +11.2% | 34.12 | +0.70 | 0.0227 | -0.0015 | 235.0 |
| wan21 | 4 | 100 | 0039 | — | 2× | clean | 2.8878 | 2.2089 | -23.5% | 29.00 | +0.62 | 0.0658 | -0.0071 | 166.6 |
| wan21 | 4 | 100 | 0039 | — | 4× | clean | 12.0607 | 7.7850 | -35.5% | 25.15 | +0.51 | 0.1675 | -0.0219 | 165.5 |

Wan confirms the 2× and 4× advantage, and the full-set standalone cost is larger
than on the prefix. Both fine-tunes improve PSNR and LPIPS at all three scales.
Test more standalone supervision for the three sources with this trade-off.

#### T0029 and T0025 through 500M

| Source | Calls | M | T | U | Scale | Input | Stock | Patch FID | Δ | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image | 1 | 500 | 0029 | 0036 | 2× | clean | 6.3085 | 3.9283 | -37.7% | 26.90 | +1.03 | 0.1053 | -0.0190 | 223.4 |
| h3image | 1 | 500 | 0029 | 0036 | 4× | clean | 21.1398 | 10.7509 | -49.1% | 23.82 | +1.05 | 0.2163 | -0.0495 | 252.0 |
| flux2 | 1 | 500 | 0025 | 0036 | 2× | clean | 2.0302 | 1.5722 | -22.6% | 30.87 | +0.94 | 0.0498 | -0.0112 | 221.8 |
| flux2 | 1 | 500 | 0025 | 0036 | 4× | clean | 9.2593 | 5.4298 | -41.4% | 26.82 | +0.94 | 0.1346 | -0.0367 | 250.4 |
| h3image | 1 | 500 | 0029 | 0037 | 2× | clean | 6.3085 | 3.9852 | -36.8% | 26.90 | +1.02 | 0.1056 | -0.0187 | 212.9 |
| h3image | 1 | 500 | 0029 | 0037 | 4× | clean | 21.1398 | 9.8712 | -53.3% | 23.84 | +1.07 | 0.2167 | -0.0491 | 240.4 |
| flux2 | 1 | 500 | 0025 | 0037 | 2× | clean | 2.0302 | 1.6698 | -17.8% | 30.80 | +0.87 | 0.0509 | -0.0101 | 214.2 |
| flux2 | 1 | 500 | 0025 | 0037 | 4× | clean | 9.2593 | 5.3404 | -42.3% | 26.79 | +0.91 | 0.1360 | -0.0353 | 241.8 |

Compare the two U checkpoints directly on the same scenes.

With 32% two-pass supervision in place of single-pass, U0037 relative to U0036
has the following change in Axis 1k patch FID, PSNR and LPIPS with local image
standard errors from [contrast.py](../../scripts/analysis/ar13_recursive/contrast.py).

| Input | Δ patch FID | Δ dB | Δ LPIPS |
|---|---:|---:|---:|
| H3 2× | +.057 ± .020 | −.006 ± .002 | +.0003 ± .0001 |
| H3 4× | −.880 ± .093 | +.023 ± .003 | +.0003 ± .0004 |
| FLUX.2 2× | +.098 ± .012 | −.069 ± .003 | +.0011 ± .0001 |
| FLUX.2 4× | −.089 ± .066 | −.030 ± .005 | +.0014 ± .0003 |

The FLUX.2 4× difference is a tie. The recurring tension is H3 4× against FLUX.2
2×. Also confirm 0036 with the public runtime and check intermediate 4× fractions.
For Wan the 1× costs are +.094 ± .017 (RF1) and +.072 ± .015 (RF4) despite
better fidelity. These errors exclude training and inference randomness.

The full four-call B2 scratch check passed at 17.56 GiB after recomputing twelve
translator blocks. It included an additional clean translator, a simulated noisy
input and a two-pass branch, 24 training steps only. The [translation audit](../../scripts/data/audit_translations.py)
for the restoration comparison verifies 24 arrays with 29,696 translated inputs
and run hashes 0025, 0029, 0038. The models train only on the screened mix.

### Pilot export verification

The public Steppe 2.0 loader accepted all 22 translator and three upscaler files.
The [stock comparison](../../scripts/analysis/ar13_recursive/check_release.py)
also verified every tensor key, shape and dtype, calibration, HFF projection, model
configuration, architecture, source digest and license. Relative parameter change in
BF16 ranged from .312% to .416% across the translator files. U0033, U0035 and U0037
changed by 1.170%, 1.115% and 2.082%. This verifies file compatibility. The slider
test above illustrates why the conditioned behavior needs its own check.

## Round 6 · upscaler loss with all 11 translated sources, 2026-12-24

Each U100 starts at the one-step release and uses 7,200 outputs of 512², EMA.
Keep 32% of steps supervised on a second enlargement with a detached first pass,
8% for transparent layers and the rest on RGB 2×. For 0056 use the checked
`wide` cache of all RF1 pilots, preserving a direct Ay share. The 4klsdb branch
uses only the three core inputs and Ay. 0057 adds .35× the token critic. 0058
reduces pixel L1 from .65 to .25. 0059 raises the adversarial weight from .01
to .025. 0060 adds .025 local Haar log energy. 0061 increases running DINOv2
distribution loss from .2 to .5. 0062 raises peak LR from 2e−5 to 5e−5.
0063 repeats 0056 with seed 29539. The others match the order in 0035.

Use **released** translators at evaluation here. Axis 192, High, null HFF,
guidance 1, seed 917. Main and fidelity columns summarize six translated routes
(H3, FLUX.2 and Wan at 2× and 4×) against the released pair. The Ay columns
compare direct input. Timing excludes training setup.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0056 | 0035 | All tuned input sources | -6.1% | -12.4% | -9.3% | -4.3% | -10.2% | +0.26 | -0.0111 | 132.6 | 13.6 |
| 0057 | 0056 | Plus DINO token critic | -6.9% | -13.2% | -10.1% | -5.3% | -10.8% | +0.23 | -0.0109 | 132.1 | 13.6 |
| 0058 | 0056 | Reduce pixel weight | -6.3% | -11.8% | -9.1% | -4.2% | -9.7% | +0.02 | -0.0103 | 128.3 | 13.4 |
| 0059 | 0056 | Stronger adversarial loss | -5.4% | -10.5% | -8.0% | -3.5% | -8.8% | +0.14 | -0.0091 | 127.2 | 13.2 |
| 0060 | 0056 | Local Haar energy | -6.4% | -12.1% | -9.3% | -4.3% | -9.9% | +0.17 | -0.0118 | 128.9 | 13.5 |
| 0061 | 0056 | Larger distribution weight | -7.1% | -13.5% | -10.4% | -4.7% | -10.5% | +0.19 | -0.0110 | 128.6 | 13.4 |
| 0062 | 0056 | Larger learning rate | -6.6% | -14.1% | -10.4% | -3.9% | -11.0% | +0.31 | -0.0128 | 129.4 | 13.5 |
| 0063 | 0056 | Second training seed | -6.4% | -13.1% | -9.8% | -4.2% | -10.4% | +0.28 | -0.0126 | 135.4 | 13.7 |

The stock-T combined-score gap between repeats is .5 percentage points.
Less L1 costs about .24 dB for little change in patch FID. A larger adversarial
weight at both scales worsens the main score by 1.3 points. A higher learning
rate or stronger distribution loss improves patch FID by 1.1 points with different
fidelity outcomes. Use the tuned-T results to select the next parent.

Three preflight comparisons rejected the gradient norm only, with differences
between .62% and .68%. Every arm passed the unmodified smoke checks and the
separate preflight at real launch. 0056 was restarted before the first update.
All eight finished with the expected samples and frozen decoder.

### R6 with the updated translators

Fix H3 0029, FLUX.2 0025 and Wan 0038 and vary only U. Each improvement is measured
against the corresponding released pair. Axis 192, same sampler and controls. The
source columns give geometric means across 2× and 4×. The top row tunes only T.

| U | 2× | 4× | Both | h3image | flux2 | wan21 | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | -13.97% | -16.63% | -15.31% | -20.12% | -9.49% | -15.99% | +0.606 | -0.02005 |
| 0034 | -15.44% | -20.37% | -17.94% | -21.63% | -12.55% | -19.37% | +0.861 | -0.02412 |
| 0035 | -14.03% | -20.78% | -17.48% | -21.74% | -11.26% | -19.06% | +0.848 | -0.02355 |
| 0056 | -15.16% | -22.21% | -18.76% | -22.86% | -12.65% | -20.43% | +0.891 | -0.02426 |
| 0057 | -15.84% | -22.44% | -19.21% | -23.14% | -13.31% | -20.86% | +0.848 | -0.02366 |
| 0058 | -15.71% | -21.84% | -18.83% | -22.83% | -12.82% | -20.52% | +0.638 | -0.02418 |
| 0059 | -15.41% | -21.29% | -18.40% | -22.35% | -12.39% | -20.14% | +0.773 | -0.02324 |
| 0060 | -15.39% | -21.81% | -18.66% | -22.70% | -12.62% | -20.32% | +0.797 | -0.02486 |
| 0061 | -15.70% | -22.31% | -19.07% | -23.15% | -12.97% | -20.76% | +0.805 | -0.02388 |
| 0062 | -15.65% | -23.02% | -19.42% | -23.34% | -13.29% | -21.28% | +0.942 | -0.02483 |
| 0063 | -14.96% | -22.55% | -18.85% | -23.17% | -12.56% | -20.44% | +0.872 | -0.02508 |

With stock T, 0035 leads 0056 by 1.1 points. With the updated inputs this reverses,
and 0056 leads by 1.3 points. Of the broad mixtures, 0062 gives both the lowest
combined FID and the largest PSNR gain. 0057 and 0061 are close to it. The two
seeds differ by .09 points overall and up to .36 on a scale. Treat the narrow
FID differences between these three configurations as uncertain.

Carry forward 0062 for the recursion test. It increases the mean 16-phase RMS
across these six routes from .252 for stock U and .358 for 0056 to .399 byte levels.
Include a dedicated penalty arm. Test less 4× supervision, propagation through the first
step, a teacher on the exact half-size input, and supervision of an extra 8× step
by projection onto its 4× reference.

### Public validation of the single-pass 500M pilot

ComfyUI-Steppe 2.0.0 replay on Axis 1k at 1024², CPU seeds 917 and index + 100000
per extra step, null HFF, guidance 1. T0025 or T0029 into U0036, one call per
component, High. Use a 500M control for 2.0. The 1.x route is the native FLUX.2
200M with small decoder, using the released one-step H3 translator for H3.

| Public chain | T/U | 1.x | 2.0 | AR13 | vs 1.x | vs 2.0 | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flux2:500:2:candidate | 25/36 | 1.7102 | 2.0461 | 1.5729 | -8.0% | -23.1% | 30.86 | +0.93 | 0.0498 | -0.0112 | 217.1 |
| flux2:500:4:candidate | 25/36 | 4.9189 | 8.9114 | 5.3528 | +8.8% | -39.9% | 26.94 | +0.95 | 0.1340 | -0.0348 | 259.3 |
| h3image:500:2:candidate | 29/36 | 3.8676 | 6.3837 | 3.9389 | +1.8% | -38.3% | 26.89 | +1.00 | 0.1054 | -0.0193 | 219.0 |
| h3image:500:4:candidate | 29/36 | 12.7123 | 20.0385 | 10.5427 | -17.1% | -47.4% | 23.89 | +0.99 | 0.2157 | -0.0473 | 246.9 |

The model beats the 1.x reference by 8.0% on FLUX.2 2× and 17.1% on H3 4×.
The remaining patch FID gaps are H3 2× (+1.8%) and FLUX.2 4× (+8.8%). PSNR and
LPIPS improve on all four routes against both versions. Compare 1.x times of
137.8/155.4 ms for FLUX.2 and 152.9/166.3 ms for H3. The upscaler size accounts
for a substantial cost. Compare exact 20M and 100M exports before selecting a
general default.

Relative to the 2.0 pair at the same size, LPIPS improves on 98.5% and 95.9%
of FLUX.2 images, and 99.1% and 95.3% of H3 at 2× and 4×. The respective paired
standard errors for the patch FID changes are .0415, .1912, .1393 and .4083.
[public_deltas.py](../../scripts/analysis/ar13_recursive/public_deltas.py) uses
all 16 ordered patch features per image. Repeat renders for 1.x must save the
features before quoting uncertainty against that reference.

## Round 7 · what the upscaler learns from a later step, 2026-12-24

Each one-step U100 student starts at release and follows 0062 for 7,200 steps.
All retain the same 8% transparent share and 5e−5 peak. The remaining choices
isolate different ways to supervise a previous prediction.

- 0064 reduces the fraction of 4× steps from .32 to .20. 0065 differentiates
  through the first pass. The others detach it.
- 0066 asks the current EMA to upscale a true Ay encoding of the corresponding
  half-size frame. Match its final latent using the same noise on the student
  path from the previous prediction. Weight .05. 0067 uses the released 500M
  instead of the EMA. Both are training-only references.
- 0068 replaces .12 of the .20 with a third step. Starting at quarter scale,
  take two detached steps then predict a crop at twice the resolution of the
  observed target. Average adjacent 2×2 pixels before computing the shared losses.
  0069 adds a .03 latent prior to the released upscaler at that same step.
  0071 adds a .75 relative weight for the generator's VGG-based adversarial score
  at full resolution before averaging. See [the horizon loss](horizon_v6.py)
  and [the paired teacher and detail extensions](privileged_v9.py).
- 0070 is 0064 with the AR12 zero-DC error across 16×16 positions added to the VGG
  term at weight 1.0. The Ay latent stride is eight, so this period covers the full
  footprint of an input site after the last enlargement.

Axis 192, released RF1 inputs with each tuned U100 EMA, Ay High, null HFF, guidance
1 and seed 917. Same matched stock ratios and six-route fidelity summary as R6.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0064 | 0062 | 20% second-pass supervision | -7.2% | -14.6% | -10.9% | -5.9% | -13.2% | +0.30 | -0.0128 | 133.1 | 13.5 |
| 0065 | 0064 | Both passes receive gradients | -6.8% | -15.0% | -11.0% | -5.5% | -13.8% | +0.30 | -0.0134 | 132.4 | 13.9 |
| 0066 | 0064 | Match EMA on direct half input | -6.7% | -14.0% | -10.4% | -4.9% | -11.6% | +0.32 | -0.0130 | 128.2 | 13.5 |
| 0067 | 0066 | Use released 500M teacher | -7.0% | -14.3% | -10.7% | -4.9% | -12.2% | +0.32 | -0.0128 | 127.2 | 13.7 |
| 0068 | 0064 | Project a third step to ground truth | -6.8% | -13.0% | -9.9% | -6.0% | -12.7% | +0.28 | -0.0123 | 129.3 | 13.6 |
| 0069 | 0068 | Add a frozen prior | -6.9% | -12.9% | -9.9% | -6.2% | -12.5% | +0.28 | -0.0123 | 128.5 | 13.7 |
| 0070 | 0064 | Penalize 16-pixel phase errors | -7.2% | -14.4% | -10.9% | -5.3% | -13.5% | +0.31 | -0.0127 | 129.1 | 13.4 |
| 0071 | 0069 | Score full detail with the critic | -6.9% | -12.9% | -10.0% | -6.1% | -12.7% | +0.27 | -0.0121 | 135.7 | 14.2 |

At 4× the projected third-step arms trail 0064 by 1.6–1.7 percentage points.
Moving the entire gradient through both steps is close to detached training.
The improvements of 0064, 0065 and 0070 on both scales combined are tied within
the observed repeat spread. Check a three-step inference chain separately.

The 16-phase penalty reduces mean repeatable luma error over all eight routes
from .381 to .141 levels (−63%). The 16-pixel boundary gradient ratio changes
from 1.016 to 1.024. The two teacher arms raise the periodic error to .663
and .570. Re-measure on the updated translators.

Three initial smoke checks and five real-launch checks rejected a single
gradient norm discrepancy of .63–.78% at zero LR. Repeated the affected cases
with the original settings. All eight passed unchanged checks before taking
any timed steps. Peak allocated memory 12.1–13.0 GiB.

### R7 with tuned translator inputs

Axis 192. Use the R6 crossed table protocol with T0029, T0025 and T0038, one call,
null HFF, High. The score changes are against the released T+U100 pair. Per-source
columns combine both scales.

| U | 2× | 4× | Both | h3image | flux2 | wan21 | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | -13.97% | -16.63% | -15.31% | -20.12% | -9.49% | -15.99% | +0.606 | -0.02005 |
| 0056 | -15.16% | -22.21% | -18.76% | -22.86% | -12.65% | -20.43% | +0.891 | -0.02426 |
| 0062 | -15.65% | -23.02% | -19.42% | -23.34% | -13.29% | -21.28% | +0.942 | -0.02483 |
| 0064 | -16.48% | -24.17% | -20.42% | -23.77% | -15.03% | -22.18% | +0.944 | -0.02558 |
| 0065 | -16.32% | -24.53% | -20.53% | -24.08% | -15.19% | -22.06% | +0.952 | -0.02587 |
| 0066 | -15.97% | -23.34% | -19.74% | -23.58% | -13.71% | -21.60% | +0.950 | -0.02547 |
| 0067 | -16.08% | -23.78% | -20.02% | -23.78% | -14.03% | -21.92% | +0.946 | -0.02541 |
| 0068 | -16.32% | -23.78% | -20.14% | -23.36% | -14.98% | -21.83% | +0.932 | -0.02541 |
| 0069 | -16.29% | -23.77% | -20.12% | -23.42% | -14.89% | -21.80% | +0.932 | -0.02543 |
| 0070 | -16.32% | -24.38% | -20.45% | -23.70% | -15.12% | -22.27% | +0.945 | -0.02555 |
| 0071 | -16.33% | -23.66% | -20.08% | -23.34% | -14.89% | -21.75% | +0.927 | -0.02542 |

The 20% second-pass training arms perform better here than 32% even though
the test includes a second pass. Relative to 0062, 0064 improves both the first
and second enlargement. The projected third step has no clear advantage on
these shorter chains. At the combined score 0064, 0065 and 0070 are within
.11 percentage points of one another. Choose **0070** for follow-up testing.
Across the six tuned-T routes, 16-phase RMS is .128 levels, compared with
.406 for 0064 and .530 for 0065. The direct Ay scores hold up. The next test
asks whether training the translator through more than one fixed consumer,
or through an additional enlargement, produces a better input for this U.

### Supplemental 4× tests

In the 500M public replay, the tilted portrait with red glasses (Axis 0323)
has a large H3 LPIPS improvement after tuning, yet the glasses and mouth are visibly
misshapen. The public path retains detail in the fabric and appears cleaner than
the 2.0 stock pair, which does not repair the geometry. The problem is already
visible in the native H3 256² decode and gets sharper on the first enlargement.
The T0029 translation by itself keeps an ambiguous outline. With FLUX.2 and T0025,
both rims are recognizable throughout. The shared consumer is U0036.

Use [trace_public.py](../../scripts/analysis/ar13_recursive/trace_public.py)
on the measured public files with indices 18, 323, 500, 641 and a diagnostic
box from (484,192) to (708,416) chosen after seeing 0323. Within that box the 256²
H3 native and translated outputs give 23.44 and 25.66 dB, respectively, against
area-reduced original RGB. FLUX.2 gives 33.48 and 32.94 dB. For the final 1024²
images the figures are 23.06 and 27.50 dB. These local numbers illustrate one
failure, without estimating how common it is. The 100M and both 500M fine-tunes
also show this issue on the research sampler. Open *Follow a 4× image* in
`compare.html` for a synchronized inspection of the intermediate predictions.
Desktop and mobile browser checks passed.

On the 256 reserved transparent Prism layers, two successive passes of U0035
improve both opacity errors and averaged composite PSNR. Input 128², output
512², High, null HFF and guidance 1. CUDA seeds 917 for translation, 107081 on the
first pass and 7081 on the last. Each baseline matches the translator calls and
uses released U100.

| Input | T | Stock alpha MAE | New | Stock edge MAE | New | Stock dB | New |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ay | — | .003946 | .003310 | .06517 | .05519 | 30.24 | 31.62 |
| Ming RF1 | 0046 | .008726 | .007047 | .13758 | .11333 | 27.22 | 28.78 |
| Ming RF4 | 0054 | .008047 | .006847 | .12915 | .11085 | 27.39 | 28.95 |
| Qwen RF1 | 0047 | .010502 | .008347 | .16575 | .13476 | 25.97 | 27.62 |
| Qwen RF4 | 0055 | .009956 | .008241 | .16039 | .13408 | 25.90 | 27.67 |

## Round 8 · what the translator should learn, 2026-12-24

Compare with 0029 and 0025 (one call) and 0031 and 0027 (four calls). All 5,600
steps of batch two, rate 2e−5, same 512² output window and RGB recipe. Only the
translator changes. Use activation recomputation for frozen Ay High, plus twelve
checkpointed blocks for all-call gradients. Time excludes capture. Axis 192,
EMA, research sampler, null HFF, unit guidance, seed 917, released U100.
Every single-pass enlargement uses exactly the same translator as the standalone
result, including the noisy and mild round trips.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0072 | 0029 | H3 suppress 16-pixel bias | h3image 2× | 14.2437 | 17.6414 | -19.3% | 25.26 | 0.1215 | 128.8 | 24.8 |
|  | |  | h3image 4× | 30.4058 | 38.5870 | -21.2% | 22.48 | 0.2523 | 135.9 |  |
|  | |  | h3image 1× | 5.8559 | 6.7026 | -12.6% | 29.09 | 0.0534 | 123.7 |  |
|  | |  | h3image 2× mild | 20.1801 | 23.0918 | -12.6% | 23.98 | 0.1667 | 130.0 |  |
|  | |  | h3image 2× noisy | 155.1121 | 157.3580 | -1.4% | 18.29 | 0.4510 | 130.2 |  |
| 0073 | 0029 | H3 mix consumer sizes | h3image 2× | 14.1839 | 17.6414 | -19.6% | 25.27 | 0.1215 | 127.4 | 25.9 |
|  | |  | h3image 4× | 30.1897 | 38.5870 | -21.8% | 22.47 | 0.2529 | 134.9 |  |
|  | |  | h3image 1× | 5.8202 | 6.7026 | -13.2% | 29.08 | 0.0536 | 122.7 |  |
|  | |  | h3image 2× mild | 20.1203 | 23.0918 | -12.9% | 23.98 | 0.1669 | 129.1 |  |
|  | |  | h3image 2× noisy | 157.7630 | 157.3580 | +0.3% | 18.25 | 0.4565 | 129.1 |  |
| 0074 | 0029 | H3 supervise T through two passes | h3image 2× | 14.7225 | 17.6414 | -16.5% | 25.28 | 0.1222 | 124.3 | 24.3 |
|  | |  | h3image 4× | 30.0549 | 38.5870 | -22.1% | 22.58 | 0.2493 | 133.2 |  |
|  | |  | h3image 1× | 6.1163 | 6.7026 | -8.7% | 29.05 | 0.0546 | 117.7 |  |
|  | |  | h3image 2× mild | 20.2556 | 23.0918 | -12.3% | 23.98 | 0.1672 | 125.1 |  |
|  | |  | h3image 2× noisy | 152.7756 | 157.3580 | -2.9% | 18.30 | 0.4547 | 125.1 |  |
| 0075 | 0029 | H3 clean Ay 500M guidance | h3image 2× | 14.3309 | 17.6414 | -18.8% | 25.28 | 0.1210 | 123.0 | 26.6 |
|  | |  | h3image 4× | 30.3131 | 38.5870 | -21.4% | 22.50 | 0.2526 | 130.8 |  |
|  | |  | h3image 1× | 5.8557 | 6.7026 | -12.6% | 29.10 | 0.0534 | 118.1 |  |
|  | |  | h3image 2× mild | 20.2273 | 23.0918 | -12.4% | 23.99 | 0.1664 | 124.2 |  |
|  | |  | h3image 2× noisy | 155.1064 | 157.3580 | -1.4% | 18.29 | 0.4497 | 124.3 |  |
| 0076 | 0025 | FLUX.2 mix consumer sizes | flux2 2× | 7.4204 | 8.0784 | -8.1% | 28.63 | 0.0645 | 124.6 | 25.4 |
|  | |  | flux2 4× | 19.5490 | 22.2850 | -12.3% | 24.75 | 0.1754 | 132.7 |  |
|  | |  | flux2 1× | 2.0190 | 2.2471 | -10.2% | 35.12 | 0.0158 | 118.7 |  |
|  | |  | flux2 2× mild | 9.4415 | 9.7127 | -2.8% | 28.11 | 0.0727 | 125.5 |  |
|  | |  | flux2 2× noisy | 10.1084 | 10.8822 | -7.1% | 27.20 | 0.0810 | 125.4 |  |
| 0077 | 0025 | FLUX.2 supervise T through two passes | flux2 2× | 7.5746 | 8.0784 | -6.2% | 28.64 | 0.0646 | 124.1 | 24.3 |
|  | |  | flux2 4× | 19.8046 | 22.2850 | -11.1% | 24.83 | 0.1725 | 132.7 |  |
|  | |  | flux2 1× | 2.1044 | 2.2471 | -6.4% | 35.06 | 0.0161 | 117.8 |  |
|  | |  | flux2 2× mild | 9.6543 | 9.7127 | -0.6% | 28.12 | 0.0727 | 124.8 |  |
|  | |  | flux2 2× noisy | 10.2379 | 10.8822 | -5.9% | 27.22 | 0.0808 | 124.8 |  |
| 0078 | 0031 | H3 propagate through 4 calls | h3image 2× | 13.8708 | 17.1189 | -19.0% | 25.31 | 0.1196 | 160.5 | 42.2 |
|  | |  | h3image 4× | 29.3864 | 37.4317 | -21.5% | 22.50 | 0.2502 | 167.4 |  |
|  | |  | h3image 1× | 5.5733 | 6.3360 | -12.0% | 29.15 | 0.0521 | 221.9 |  |
|  | |  | h3image 2× mild | 19.8378 | 22.6347 | -12.4% | 24.00 | 0.1660 | 162.1 |  |
|  | |  | h3image 2× noisy | 156.2100 | 161.1750 | -3.1% | 18.26 | 0.4550 | 161.7 |  |
| 0079 | 0027 | FLUX.2 propagate through 4 calls | flux2 2× | 7.4372 | 8.0216 | -7.3% | 28.64 | 0.0643 | 165.1 | 43.7 |
|  | |  | flux2 4× | 19.5558 | 22.2193 | -12.0% | 24.77 | 0.1754 | 166.2 |  |
|  | |  | flux2 1× | 2.0073 | 2.1942 | -8.5% | 35.14 | 0.0156 | 235.7 |  |
|  | |  | flux2 2× mild | 9.4271 | 9.6898 | -2.7% | 28.11 | 0.0724 | 167.3 |  |
|  | |  | flux2 2× noisy | 10.1176 | 10.8895 | -7.1% | 27.20 | 0.0807 | 167.2 |  |

### Swapping in U0070

Same images and sampler, including the original translator baselines. Reference
for each row is the original 2.0 pair with matching call count and size.

| Source | Calls | M | T | U | Scale | Input | Stock | Patch FID | Δ | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image | 1 | — | 0029 | — | 1× | clean | 6.7026 | 5.8199 | -13.2% | 29.09 | +0.93 | 0.0535 | -0.0072 | 118.0 |
| h3image | 1 | 100 | 0029 | 0070 | 2× | clean | 17.6414 | 13.9532 | -20.9% | 25.46 | +1.06 | 0.1215 | -0.0189 | 125.3 |
| h3image | 1 | 100 | 0029 | 0070 | 4× | clean | 38.5870 | 28.4033 | -26.4% | 22.81 | +1.13 | 0.2461 | -0.0484 | 133.4 |
| h3image | 1 | — | 0072 | — | 1× | clean | 6.7026 | 5.8559 | -12.6% | 29.09 | +0.93 | 0.0534 | -0.0073 | 123.7 |
| h3image | 1 | 100 | 0072 | 0070 | 2× | clean | 17.6414 | 13.9259 | -21.1% | 25.44 | +1.05 | 0.1212 | -0.0191 | 129.2 |
| h3image | 1 | 100 | 0072 | 0070 | 4× | clean | 38.5870 | 28.3522 | -26.5% | 22.79 | +1.12 | 0.2461 | -0.0484 | 135.8 |
| h3image | 1 | — | 0073 | — | 1× | clean | 6.7026 | 5.8202 | -13.2% | 29.08 | +0.93 | 0.0536 | -0.0071 | 122.7 |
| h3image | 1 | 100 | 0073 | 0070 | 2× | clean | 17.6414 | 13.9386 | -21.0% | 25.46 | +1.06 | 0.1215 | -0.0189 | 127.7 |
| h3image | 1 | 100 | 0073 | 0070 | 4× | clean | 38.5870 | 28.4651 | -26.2% | 22.79 | +1.11 | 0.2470 | -0.0475 | 134.8 |
| h3image | 1 | — | 0074 | — | 1× | clean | 6.7026 | 6.1163 | -8.7% | 29.05 | +0.89 | 0.0546 | -0.0061 | 117.7 |
| h3image | 1 | 100 | 0074 | 0070 | 2× | clean | 17.6414 | 14.5649 | -17.4% | 25.46 | +1.07 | 0.1228 | -0.0175 | 124.2 |
| h3image | 1 | 100 | 0074 | 0070 | 4× | clean | 38.5870 | 28.5709 | -26.0% | 22.87 | +1.19 | 0.2456 | -0.0489 | 132.7 |
| h3image | 1 | — | 0075 | — | 1× | clean | 6.7026 | 5.8557 | -12.6% | 29.10 | +0.95 | 0.0534 | -0.0073 | 118.1 |
| h3image | 1 | 100 | 0075 | 0070 | 2× | clean | 17.6414 | 14.0722 | -20.2% | 25.47 | +1.08 | 0.1209 | -0.0195 | 123.0 |
| h3image | 1 | 100 | 0075 | 0070 | 4× | clean | 38.5870 | 28.1475 | -27.1% | 22.81 | +1.13 | 0.2472 | -0.0473 | 130.2 |
| flux2 | 1 | — | 0025 | — | 1× | clean | 2.2471 | 2.0235 | -10.0% | 35.11 | +0.59 | 0.0158 | -0.0019 | 123.1 |
| flux2 | 1 | 100 | 0025 | 0070 | 2× | clean | 8.0784 | 7.2495 | -10.3% | 29.03 | +0.81 | 0.0614 | -0.0088 | 125.8 |
| flux2 | 1 | 100 | 0025 | 0070 | 4× | clean | 22.2850 | 17.8912 | -19.7% | 25.21 | +0.80 | 0.1638 | -0.0296 | 136.3 |
| flux2 | 1 | — | 0076 | — | 1× | clean | 2.2471 | 2.0190 | -10.2% | 35.12 | +0.59 | 0.0158 | -0.0019 | 118.7 |
| flux2 | 1 | 100 | 0076 | 0070 | 2× | clean | 8.0784 | 7.2591 | -10.1% | 29.02 | +0.81 | 0.0617 | -0.0085 | 125.1 |
| flux2 | 1 | 100 | 0076 | 0070 | 4× | clean | 22.2850 | 17.7799 | -20.2% | 25.19 | +0.78 | 0.1642 | -0.0291 | 132.9 |
| flux2 | 1 | — | 0077 | — | 1× | clean | 2.2471 | 2.1044 | -6.4% | 35.06 | +0.53 | 0.0161 | -0.0016 | 117.8 |
| flux2 | 1 | 100 | 0077 | 0070 | 2× | clean | 8.0784 | 7.4287 | -8.0% | 29.03 | +0.82 | 0.0621 | -0.0081 | 123.8 |
| flux2 | 1 | 100 | 0077 | 0070 | 4× | clean | 22.2850 | 18.1230 | -18.7% | 25.26 | +0.85 | 0.1630 | -0.0303 | 131.7 |
| h3image | 4 | — | 0031 | — | 1× | clean | 6.3360 | 5.6302 | -11.1% | 29.15 | +0.97 | 0.0525 | -0.0071 | 237.2 |
| h3image | 4 | 100 | 0031 | 0070 | 2× | clean | 17.1189 | 13.7796 | -19.5% | 25.50 | +1.07 | 0.1205 | -0.0183 | 164.2 |
| h3image | 4 | 100 | 0031 | 0070 | 4× | clean | 37.4317 | 28.0515 | -25.1% | 22.77 | +1.10 | 0.2462 | -0.0453 | 165.3 |
| h3image | 4 | — | 0078 | — | 1× | clean | 6.3360 | 5.5733 | -12.0% | 29.15 | +0.97 | 0.0521 | -0.0075 | 221.9 |
| h3image | 4 | 100 | 0078 | 0070 | 2× | clean | 17.1189 | 13.5168 | -21.0% | 25.48 | +1.06 | 0.1195 | -0.0192 | 157.5 |
| h3image | 4 | 100 | 0078 | 0070 | 4× | clean | 37.4317 | 27.2065 | -27.3% | 22.80 | +1.13 | 0.2447 | -0.0469 | 163.0 |
| flux2 | 4 | — | 0027 | — | 1× | clean | 2.1942 | 1.9959 | -9.0% | 35.14 | +0.57 | 0.0157 | -0.0018 | 221.0 |
| flux2 | 4 | 100 | 0027 | 0070 | 2× | clean | 8.0216 | 7.2441 | -9.7% | 29.03 | +0.81 | 0.0615 | -0.0084 | 162.2 |
| flux2 | 4 | 100 | 0027 | 0070 | 4× | clean | 22.2193 | 18.0115 | -18.9% | 25.18 | +0.81 | 0.1643 | -0.0292 | 163.3 |
| flux2 | 4 | — | 0079 | — | 1× | clean | 2.1942 | 2.0073 | -8.5% | 35.14 | +0.57 | 0.0156 | -0.0019 | 235.7 |
| flux2 | 4 | 100 | 0079 | 0070 | 2× | clean | 8.0216 | 7.2287 | -9.9% | 29.03 | +0.81 | 0.0613 | -0.0086 | 165.1 |
| flux2 | 4 | 100 | 0079 | 0070 | 4× | clean | 22.2193 | 17.8094 | -19.8% | 25.23 | +0.86 | 0.1633 | -0.0302 | 165.9 |

- H3 0072 cuts 1× phase RMS from .514 to .159 and the 2× and 4× errors with
  released U100 from .412 / .268 to .146 / .159. U0070 already compensates
  much of the bias in 0029. With 0072 it goes from .165 / .132 to .192 / .197.
  Patch FID ties. The periodic errors from the two components can cancel.
- 0073 and 0076 train through released 100M, 500M and 20M consumers in the
  ratio 50/30/20. Their modest leads against released U100 shrink against
  U0070. Keep the simpler training path for now. The 500M guide on direct
  Ay codes in 0075 also ties on the combined metric.
- Replacing some of both 1× and 2× training by 15% 4× training in 0074 and
  0077 gains .07–.10 dB on the second pass with stock U100. It costs more
  than the observed seed range at 1×, and 2× worsens by 4.4% (H3) and 2.5%
  (FLUX.2) with U0070. Prioritize teaching recursion to the upscaler.
- 0078 and 0079 send gradients through all four translator evaluations in
  place of just the final evaluation. With U0070, all four 2× and 4× cases
  favor full gradients, particularly H3 at 4× (28.052 to 27.206). They take
  1.66× and 1.82× as much training time respectively. The one-seed
  improvements are small relative to the RF1 tie bands. Repeat with new
  sampling seeds for RF4 before spending that time for all eleven sources.

Next, start from 0029, 0025 and 0070, and train two translators alongside
one upscaler. Check all swaps relative to these separately trained starting
points as well as to the released models. Include a third source to check
whether the same shared model remains useful outside the live translator pair.

### Public comparison with Steppe 1.x · 2026-12-24

Recompute the four 1.x runs with patch features for a paired comparison. The
renderer checked the file digests, scores and runtime before reusing the repeat.
Axis v1 1k, 1024² final RGB, public CPU starts, 917 for the translator, image
index plus 100,000 per scale for the one-step upscalers, guidance 1, null HFF.
Compare RF1 with U0036 and Ay High against the native FLUX.2 200M route with
the small decoder, including the legacy H3 translator for H3. Standard errors
below are first-order image sensitivity with all 16 patches per image together,
at fixed weights and draws.

| Public | T/U | Base | New | Δ patch FID ± SE | Δ PSNR | Δ LPIPS | LPIPS wins | Time ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flux2:500:2:candidate | 25/36 | 1.7102 | 1.5729 | -0.1373 ± 0.0329 | +0.055 | -0.00123 | 66.1% | 1.58× |
| flux2:500:4:candidate | 25/36 | 4.9189 | 5.3528 | +0.4338 ± 0.1137 | +0.368 | -0.00849 | 76.0% | 1.67× |
| h3image:500:2:candidate | 29/36 | 3.8676 | 3.9389 | +0.0713 ± 0.0915 | +0.616 | -0.00379 | 74.9% | 1.43× |
| h3image:500:4:candidate | 29/36 | 12.7123 | 10.5427 | -2.1695 ± 0.3352 | +1.338 | -0.02480 | 81.8% | 1.48× |

H3 2× is within one standard error. The FLUX.2 4× deficit of .434 is large
relative to that uncertainty, despite better LPIPS in 76% of images. The other
two improvements are also larger than this source of uncertainty. The 500M
chain is slower on all four routes. Test the smaller models before drawing
a speed conclusion.

All 80 runs through 0079 pass the lineage, frozen parameter and sample checks
in `ledger.py --partial`. At this point the comparison archive contains 991
research measurements, all with controls, and 29 public ones. Verified
19,957 ordered photo encodings per source for both low resolutions. All eleven
now have full-resolution encodings for the first 6,144 photos, with the entire
19,957 available for H3 and FLUX.2. The independent quarter-scale opacity cache
audit also verified 4,096 inputs translated by 0046 and 0047.

## Round 9 · tuning translators and upscalers together, 2026-12-24

Start from 0029 (H3), 0025 (FLUX.2) and 0070 (U100). The default here is 4,800
updates at 1e−5 with a 240-step warmup. The first six trials update both RF1
translators and the same RF1 upscaler in each step. Each training draw uses
different scenes for H3 and FLUX.2 at the same scale, with 512² RGB targets.
Tasks are complementary, one 1× and one 2×, or both use a 4× recursive loss.
Each translator sees the 1×, 2×, 4× tasks in proportions 40/40/20. Gradients
reach the live translator through both passes. Arm 0081 adds one scene per
step from the universal frozen translation mixture or direct Ay. Arm 0082
uses 50/50/0. Arm 0083 doubles the rate. Arms 0084–85 remove some or all
initial tuning to test the value of each starting point at fixed additional
work. In 0086 and 0087, only one translator participates alongside mixed
replay. The two-scene arms each process 9,600 crops, the others 14,400.

Axis 192, research sampler with EMA, seed 917, unit guidance, null HFF,
frozen High. The table shows the primary translator plus direct Ay.
The secondary translator uses the same upscaler bytes under a hard link.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0080 | 0070 | Two live translators | h3image 2× | 13.9637 | 17.6414 | -20.8% | 25.48 | 0.1204 | 129.2 | 24.0 |
|  | |  | h3image 4× | 27.7264 | 38.5870 | -28.1% | 22.87 | 0.2415 | 136.7 |  |
|  | |  | h3image 1× | 5.8449 | 6.7026 | -12.8% | 29.08 | 0.0537 | 123.9 |  |
|  | |  | ay 2× | 6.0622 | 6.5097 | -6.9% | 29.57 | 0.0540 | 118.5 |  |
|  | |  | ay 4× | 16.3226 | 18.9035 | -13.7% | 25.71 | 0.1495 | 128.2 |  |
| 0081 | 0080 | Add third replay scene | h3image 2× | 13.9701 | 17.6414 | -20.8% | 25.46 | 0.1203 | 127.4 | 34.1 |
|  | |  | h3image 4× | 27.6426 | 38.5870 | -28.4% | 22.81 | 0.2419 | 134.6 |  |
|  | |  | h3image 1× | 5.9422 | 6.7026 | -11.3% | 29.09 | 0.0537 | 122.8 |  |
|  | |  | ay 2× | 5.9996 | 6.5097 | -7.8% | 29.54 | 0.0539 | 117.4 |  |
|  | |  | ay 4× | 16.1410 | 18.9035 | -14.6% | 25.63 | 0.1495 | 126.8 |  |
| 0082 | 0081 | No recursive supervision | h3image 2× | 13.5751 | 17.6414 | -23.0% | 25.47 | 0.1201 | 123.4 | 32.6 |
|  | |  | h3image 4× | 28.8999 | 38.5870 | -25.1% | 22.79 | 0.2460 | 132.0 |  |
|  | |  | h3image 1× | 5.7670 | 6.7026 | -14.0% | 29.12 | 0.0531 | 117.6 |  |
|  | |  | ay 2× | 5.8890 | 6.5097 | -9.5% | 29.54 | 0.0535 | 112.5 |  |
|  | |  | ay 4× | 16.6586 | 18.9035 | -11.9% | 25.61 | 0.1500 | 122.2 |  |
| 0083 | 0081 | Double rate | h3image 2× | 13.9475 | 17.6414 | -20.9% | 25.45 | 0.1207 | 123.2 | 33.1 |
|  | |  | h3image 4× | 27.4553 | 38.5870 | -28.8% | 22.81 | 0.2418 | 131.2 |  |
|  | |  | h3image 1× | 5.9463 | 6.7026 | -11.3% | 29.08 | 0.0540 | 118.2 |  |
|  | |  | ay 2× | 5.9920 | 6.5097 | -8.0% | 29.55 | 0.0540 | 113.0 |  |
|  | |  | ay 4× | 16.0849 | 18.9035 | -14.9% | 25.63 | 0.1494 | 122.4 |  |
| 0084 | 0081 | Start at released U | h3image 2× | 14.2214 | 17.6414 | -19.4% | 25.40 | 0.1207 | 124.7 | 33.7 |
|  | |  | h3image 4× | 28.4063 | 38.5870 | -26.4% | 22.71 | 0.2436 | 132.9 |  |
|  | |  | h3image 1× | 5.9309 | 6.7026 | -11.5% | 29.08 | 0.0538 | 118.9 |  |
|  | |  | ay 2× | 6.1584 | 6.5097 | -5.4% | 29.36 | 0.0552 | 113.8 |  |
|  | |  | ay 4× | 17.0336 | 18.9035 | -9.9% | 25.47 | 0.1543 | 123.4 |  |
| 0085 | 0084 | Start all at release | h3image 2× | 15.1000 | 17.6414 | -14.4% | 25.29 | 0.1234 | 124.7 | 33.5 |
|  | |  | h3image 4× | 29.1067 | 38.5870 | -24.6% | 22.62 | 0.2480 | 133.5 |  |
|  | |  | h3image 1× | 6.5257 | 6.7026 | -2.6% | 28.92 | 0.0551 | 117.7 |  |
|  | |  | ay 2× | 6.2051 | 6.5097 | -4.7% | 29.36 | 0.0557 | 112.6 |  |
|  | |  | ay 4× | 17.1540 | 18.9035 | -9.3% | 25.50 | 0.1545 | 123.0 |  |
| 0086 | 0081 | H3 joint with replay | h3image 2× | 13.8736 | 17.6414 | -21.4% | 25.44 | 0.1204 | 125.1 | 18.7 |
|  | |  | h3image 4× | 27.7259 | 38.5870 | -28.1% | 22.80 | 0.2415 | 133.6 |  |
|  | |  | h3image 1× | 5.9376 | 6.7026 | -11.4% | 29.09 | 0.0538 | 119.1 |  |
|  | |  | ay 2× | 6.1223 | 6.5097 | -6.0% | 29.51 | 0.0545 | 114.0 |  |
|  | |  | ay 4× | 16.7202 | 18.9035 | -11.5% | 25.61 | 0.1511 | 123.7 |  |
| 0087 | 0081 | FLUX.2 joint with replay | flux2 2× | 7.0269 | 8.0784 | -13.0% | 29.03 | 0.0608 | 131.8 | 19.0 |
|  | |  | flux2 4× | 17.3931 | 22.2850 | -22.0% | 25.21 | 0.1597 | 138.5 |  |
|  | |  | flux2 1× | 2.0405 | 2.2471 | -9.2% | 35.13 | 0.0155 | 126.7 |  |
|  | |  | ay 2× | 5.9480 | 6.5097 | -8.6% | 29.58 | 0.0535 | 121.4 |  |
|  | |  | ay 4× | 16.1216 | 18.9035 | -14.7% | 25.68 | 0.1485 | 131.1 |  |

### Combined chains

Use both jointly trained translators where available. For the other sources
keep the separately tuned translator, including 0038 for Wan. Relative changes
and fidelity deltas here are against the already tuned starting point.
Geometric means give the three sources equal weight. The last two columns
average all six absolute fidelity changes.

| U | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Wan 2× | Wan 4× | 2× | 4× | Both | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0070 | 13.953 | 28.403 | 7.250 | 17.891 | 8.569 | 19.695 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0080 | 13.964 | 27.726 | 7.054 | 17.408 | 8.612 | 19.798 | -0.72% | -1.53% | -1.13% | +0.030 | -0.00185 |
| 0081 | 13.970 | 27.643 | 7.067 | 17.360 | 8.485 | 19.486 | -1.13% | -2.24% | -1.69% | -0.016 | -0.00167 |
| 0082 | 13.575 | 28.900 | 6.879 | 17.878 | 8.340 | 19.978 | -3.51% | +1.03% | -1.26% | -0.032 | -0.00054 |
| 0083 | 13.948 | 27.455 | 7.039 | 17.233 | 8.491 | 19.491 | -1.29% | -2.69% | -1.99% | -0.016 | -0.00172 |
| 0084 | 14.221 | 28.406 | 7.306 | 18.360 | 8.853 | 20.810 | +2.00% | +2.74% | +2.37% | -0.134 | +0.00039 |
| 0085 | 15.100 | 29.107 | 7.467 | 18.758 | 8.906 | 20.976 | +5.02% | +4.60% | +4.81% | -0.183 | +0.00230 |
| 0086 | 13.874 | 27.726 | 7.186 | 18.087 | 8.492 | 19.848 | -0.78% | -0.18% | -0.48% | -0.024 | -0.00077 |
| 0087 | 13.875 | 28.436 | 7.027 | 17.393 | 8.434 | 19.628 | -1.74% | -1.01% | -1.38% | +0.012 | -0.00110 |

The extra joint stage with replay and recursion changes the 2× and 4×
averages in the right direction. The combined differences within that group
are small. Removing recursion improves 2× but hurts 4× on H3 and Wan.
The run starting fully from release trails the staged ones. Their total
training budgets differ. The comparison estimates the benefit of a continuation.
Comparing efficiency would require matching the total compute budget.

### Keep all three starting translators

This isolates the new upscaler. Here the reference is the original Steppe
2.0 pair at the same size on each source.

| U | 2× | 4× | Both | h3image | flux2 | wan21 | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0070 | -16.32% | -24.38% | -20.45% | -23.70% | -15.12% | -22.27% | +0.945 | -0.02555 |
| 0080 | -16.24% | -24.55% | -20.50% | -23.72% | -15.69% | -21.88% | +0.997 | -0.02638 |
| 0081 | -17.36% | -25.38% | -21.47% | -24.29% | -16.87% | -23.07% | +0.936 | -0.02613 |
| 0082 | -18.69% | -23.40% | -21.08% | -23.47% | -16.84% | -22.77% | +0.923 | -0.02560 |
| 0083 | -17.44% | -25.58% | -21.62% | -24.53% | -17.11% | -23.03% | +0.940 | -0.02630 |
| 0084 | -14.34% | -21.39% | -17.94% | -22.25% | -12.49% | -18.79% | +0.807 | -0.02391 |
| 0085 | -13.87% | -20.72% | -17.36% | -21.88% | -11.66% | -18.23% | +0.829 | -0.02350 |
| 0086 | -16.98% | -23.92% | -20.52% | -23.94% | -15.03% | -22.33% | +0.923 | -0.02562 |
| 0087 | -17.73% | -24.88% | -21.39% | -23.87% | -17.10% | -23.02% | +0.972 | -0.02625 |

### Cross the components

T and U show the independent swaps from the starting pair. The interaction is
the joint ratio divided by the product of both single-swap ratios minus one.
Log contributions average the two orders of substitution and sum to 100 times
the natural log of the combined ratio. See
[factorial.py](../../scripts/analysis/ar13_recursive/factorial.py) with
`--against` and the [pipeline guide](../../docs/pipelines/ayvae.md).

| Source / calls / M / T / U | Scale | Start | T | U | T+U | Δ | U after T | T after U | Interaction | T log | U log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image:1:100:80:80 | 2× | 13.9532 | 13.8676 | 14.0831 | 13.9637 | +0.1% | +0.7% | -0.8% | -0.2% | -0.73 | +0.81 |
| h3image:1:100:80:80 | 4× | 28.4033 | 28.0079 | 28.1272 | 27.7264 | -2.4% | -1.0% | -1.4% | -0.0% | -1.42 | -0.99 |
| flux2:1:100:80:80:peer_ema | 2× | 7.2495 | 7.2723 | 7.1691 | 7.0536 | -2.7% | -3.0% | -1.6% | -1.9% | -0.66 | -2.08 |
| flux2:1:100:80:80:peer_ema | 4× | 17.8912 | 17.7664 | 17.8482 | 17.4080 | -2.7% | -2.0% | -2.5% | -1.8% | -1.60 | -1.14 |
| h3image:1:100:81:81 | 2× | 13.9532 | 14.0123 | 13.9109 | 13.9701 | +0.1% | -0.3% | +0.4% | +0.0% | +0.42 | -0.30 |
| h3image:1:100:81:81 | 4× | 28.4033 | 27.9835 | 28.0507 | 27.6426 | -2.7% | -1.2% | -1.5% | +0.0% | -1.48 | -1.24 |
| flux2:1:100:81:81:peer_ema | 2× | 7.2495 | 7.2791 | 7.0738 | 7.0671 | -2.5% | -2.9% | -0.1% | -0.5% | +0.16 | -2.70 |
| flux2:1:100:81:81:peer_ema | 4× | 17.8912 | 17.7200 | 17.5886 | 17.3600 | -3.0% | -2.0% | -1.3% | -0.3% | -1.13 | -1.88 |
| h3image:1:100:82:82 | 2× | 13.9532 | 13.7912 | 13.7438 | 13.5751 | -2.7% | -1.6% | -1.2% | -0.1% | -1.20 | -1.55 |
| h3image:1:100:82:82 | 4× | 28.4033 | 28.2968 | 29.0089 | 28.8999 | +1.7% | +2.1% | -0.4% | -0.0% | -0.38 | +2.11 |
| flux2:1:100:82:82:peer_ema | 2× | 7.2495 | 7.1734 | 6.9384 | 6.8788 | -5.1% | -4.1% | -0.9% | +0.2% | -0.96 | -4.29 |
| flux2:1:100:82:82:peer_ema | 4× | 17.8912 | 17.7411 | 17.9444 | 17.8776 | -0.1% | +0.8% | -0.4% | +0.5% | -0.61 | +0.53 |
| h3image:1:100:83:83 | 2× | 13.9532 | 13.9920 | 13.9127 | 13.9475 | -0.0% | -0.3% | +0.3% | -0.0% | +0.26 | -0.30 |
| h3image:1:100:83:83 | 4× | 28.4033 | 28.0049 | 27.8721 | 27.4553 | -3.3% | -2.0% | -1.5% | -0.1% | -1.46 | -1.94 |
| flux2:1:100:83:83:peer_ema | 2× | 7.2495 | 7.2814 | 7.0474 | 7.0390 | -2.9% | -3.3% | -0.1% | -0.6% | +0.16 | -3.11 |
| flux2:1:100:83:83:peer_ema | 4× | 17.8912 | 17.6695 | 17.5531 | 17.2330 | -3.7% | -2.5% | -1.8% | -0.6% | -1.54 | -2.20 |
| h3image:1:100:84:84 | 2× | 13.9532 | 14.0359 | 14.2616 | 14.2214 | +1.9% | +1.3% | -0.3% | -0.9% | +0.15 | +1.75 |
| h3image:1:100:84:84 | 4× | 28.4033 | 28.0551 | 28.8555 | 28.4063 | +0.0% | +1.3% | -1.6% | -0.3% | -1.40 | +1.41 |
| flux2:1:100:84:84:peer_ema | 2× | 7.2495 | 7.3940 | 7.3644 | 7.3065 | +0.8% | -1.2% | -0.8% | -2.7% | +0.59 | +0.19 |
| flux2:1:100:84:84:peer_ema | 4× | 17.8912 | 17.8318 | 18.7216 | 18.3596 | +2.6% | +3.0% | -1.9% | -1.6% | -1.14 | +3.73 |
| h3image:1:100:85:85 | 2× | 13.9532 | 14.9134 | 14.2891 | 15.1000 | +8.2% | +1.3% | +5.7% | -1.1% | +6.09 | +1.81 |
| h3image:1:100:85:85 | 4× | 28.4033 | 28.7502 | 29.0717 | 29.1067 | +2.5% | +1.2% | +0.1% | -1.1% | +0.67 | +1.78 |
| flux2:1:100:85:85:peer_ema | 2× | 7.2495 | 7.5637 | 7.4288 | 7.4670 | +3.0% | -1.3% | +0.5% | -3.7% | +2.38 | +0.58 |
| flux2:1:100:85:85:peer_ema | 4× | 17.8912 | 18.3284 | 18.9126 | 18.7582 | +4.8% | +2.3% | -0.8% | -3.2% | +0.80 | +3.93 |
| h3image:1:100:86:86 | 2× | 13.9532 | 14.0239 | 13.8728 | 13.8736 | -0.6% | -1.1% | +0.0% | -0.5% | +0.26 | -0.83 |
| h3image:1:100:86:86 | 4× | 28.4033 | 27.9080 | 28.3906 | 27.7259 | -2.4% | -0.7% | -2.3% | -0.6% | -2.06 | -0.35 |
| flux2:1:100:87:87 | 2× | 7.2495 | 7.2740 | 7.0405 | 7.0269 | -3.1% | -3.4% | -0.2% | -0.5% | +0.07 | -3.19 |
| flux2:1:100:87:87 | 4× | 17.8912 | 17.7404 | 17.5742 | 17.3931 | -2.8% | -2.0% | -1.0% | -0.2% | -0.94 | -1.88 |

For 0083, FLUX.2 2× moves from 7.250 to 7.047 with just the upscaler,
and to 7.039 jointly. At 4×, both components contribute on both sources.
H3 2× ties the starting pair. H3 and FLUX.2 1× give up .126 and .071 patch
FID respectively against 0029 and 0025. Check the continuation on Axis 1k
before recommending the extra joint step.

<details>
<summary>Crossed components from Steppe 2.0</summary>

| Source / calls / M / T / U | Scale | Stock | T | U | T+U | Δ | U after T | T after U | Interaction | T log | U log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image:1:100:80:80 | 2× | 17.6414 | 14.2764 | 16.2186 | 13.9637 | -20.8% | -2.2% | -13.9% | +6.4% | -18.07 | -5.31 |
| h3image:1:100:80:80 | 4× | 38.5870 | 30.1655 | 32.6547 | 27.7264 | -28.1% | -8.1% | -15.1% | +8.6% | -20.49 | -12.56 |
| flux2:1:100:80:80:peer_ema | 2× | 8.0784 | 7.5185 | 7.3974 | 7.0536 | -12.7% | -6.2% | -4.6% | +2.5% | -5.97 | -7.59 |
| flux2:1:100:80:80:peer_ema | 4× | 22.2850 | 20.0602 | 18.8081 | 17.4080 | -21.9% | -13.2% | -7.4% | +2.8% | -9.13 | -15.57 |
| h3image:1:100:81:81 | 2× | 17.6414 | 14.3618 | 16.3344 | 13.9701 | -20.8% | -2.7% | -14.5% | +5.1% | -18.10 | -5.23 |
| h3image:1:100:81:81 | 4× | 38.5870 | 30.0802 | 33.0959 | 27.6426 | -28.4% | -8.1% | -16.5% | +7.1% | -21.46 | -11.90 |
| flux2:1:100:81:81:peer_ema | 2× | 8.0784 | 7.5072 | 7.3557 | 7.0671 | -12.5% | -5.9% | -3.9% | +3.4% | -5.67 | -7.71 |
| flux2:1:100:81:81:peer_ema | 4× | 22.2850 | 19.8767 | 18.7899 | 17.3600 | -22.1% | -12.7% | -7.6% | +3.6% | -9.68 | -15.30 |
| h3image:1:100:82:82 | 2× | 17.6414 | 14.1809 | 16.4624 | 13.5751 | -23.0% | -4.3% | -17.5% | +2.6% | -20.56 | -5.64 |
| h3image:1:100:82:82 | 4× | 38.5870 | 30.4388 | 34.7298 | 28.8999 | -25.1% | -5.1% | -16.8% | +5.5% | -21.05 | -7.86 |
| flux2:1:100:82:82:peer_ema | 2× | 8.0784 | 7.4181 | 7.3139 | 6.8788 | -14.8% | -7.3% | -5.9% | +2.4% | -7.33 | -8.74 |
| flux2:1:100:82:82:peer_ema | 4× | 22.2850 | 19.9108 | 19.7911 | 17.8776 | -19.8% | -10.2% | -9.7% | +1.1% | -10.72 | -11.32 |
| h3image:1:100:83:83 | 2× | 17.6414 | 14.4121 | 16.2977 | 13.9475 | -20.9% | -3.2% | -14.4% | +4.8% | -17.89 | -5.60 |
| h3image:1:100:83:83 | 4× | 38.5870 | 30.1498 | 32.6797 | 27.4553 | -28.8% | -8.9% | -16.0% | +7.5% | -21.05 | -12.99 |
| flux2:1:100:83:83:peer_ema | 2× | 8.0784 | 7.5372 | 7.3317 | 7.0390 | -12.9% | -6.6% | -4.0% | +2.9% | -5.50 | -8.27 |
| flux2:1:100:83:83:peer_ema | 4× | 22.2850 | 19.9964 | 18.6423 | 17.2330 | -22.7% | -13.8% | -7.6% | +3.0% | -9.35 | -16.36 |
| h3image:1:100:84:84 | 2× | 17.6414 | 14.2773 | 16.6752 | 14.2214 | -19.4% | -0.4% | -14.7% | +5.4% | -18.54 | -3.01 |
| h3image:1:100:84:84 | 4× | 38.5870 | 29.8337 | 34.5000 | 28.4063 | -26.4% | -4.8% | -17.7% | +6.5% | -22.58 | -8.05 |
| flux2:1:100:84:84:peer_ema | 2× | 8.0784 | 7.5238 | 7.5665 | 7.3065 | -9.6% | -2.9% | -3.4% | +3.7% | -5.30 | -4.74 |
| flux2:1:100:84:84:peer_ema | 4× | 22.2850 | 19.7160 | 19.8593 | 18.3596 | -17.6% | -6.9% | -7.6% | +4.5% | -10.05 | -9.33 |
| h3image:1:100:85:85 | 2× | 17.6414 | 15.1446 | 16.5555 | 15.1000 | -14.4% | -0.3% | -8.8% | +6.2% | -12.23 | -3.32 |
| h3image:1:100:85:85 | 4× | 38.5870 | 30.6281 | 34.1616 | 29.1067 | -24.6% | -5.0% | -14.8% | +7.3% | -19.56 | -8.64 |
| flux2:1:100:85:85:peer_ema | 2× | 8.0784 | 7.7308 | 7.5707 | 7.4670 | -7.6% | -3.4% | -1.4% | +3.1% | -2.89 | -4.98 |
| flux2:1:100:85:85:peer_ema | 4× | 22.2850 | 20.3295 | 19.8601 | 18.7582 | -15.8% | -7.7% | -5.5% | +3.5% | -7.45 | -9.78 |
| h3image:1:100:86:86 | 2× | 17.6414 | 14.3228 | 16.4198 | 13.8736 | -21.4% | -3.1% | -15.5% | +4.1% | -18.84 | -5.18 |
| h3image:1:100:86:86 | 4× | 38.5870 | 30.0065 | 33.8536 | 27.7259 | -28.1% | -7.6% | -18.1% | +5.3% | -22.56 | -10.50 |
| flux2:1:100:87:87 | 2× | 8.0784 | 7.4779 | 7.3117 | 7.0269 | -13.0% | -6.0% | -3.9% | +3.8% | -5.85 | -8.10 |
| flux2:1:100:87:87 | 4× | 22.2850 | 19.8137 | 18.8906 | 17.3931 | -22.0% | -12.2% | -7.9% | +3.6% | -10.01 | -14.78 |

</details>

<details>
<summary>Both tuned translators with fidelity and latency</summary>

| Source | Calls | M | T | U | Scale | Input | Stock | Patch FID | Δ | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image | 1 | — | 0080 | — | 1× | clean | 6.7026 | 5.8449 | -12.8% | 29.08 | +0.92 | 0.0537 | -0.0070 | 123.9 |
| h3image | 1 | 100 | 0080 | 0080 | 2× | clean | 17.6414 | 13.9637 | -20.8% | 25.48 | +1.08 | 0.1204 | -0.0200 | 129.2 |
| h3image | 1 | 100 | 0080 | 0080 | 4× | clean | 38.5870 | 27.7264 | -28.1% | 22.87 | +1.19 | 0.2415 | -0.0530 | 136.7 |
| flux2 | 1 | — | 0080 | — | 1× | clean peer_ema | 2.2471 | 2.0852 | -7.2% | 35.12 | +0.59 | 0.0157 | -0.0020 | 123.6 |
| flux2 | 1 | 100 | 0080 | 0080 | 2× | clean peer_ema | 8.0784 | 7.0536 | -12.7% | 29.01 | +0.80 | 0.0611 | -0.0091 | 129.1 |
| flux2 | 1 | 100 | 0080 | 0080 | 4× | clean peer_ema | 22.2850 | 17.4080 | -21.9% | 25.25 | +0.84 | 0.1593 | -0.0341 | 135.7 |
| h3image | 1 | — | 0081 | — | 1× | clean | 6.7026 | 5.9422 | -11.3% | 29.09 | +0.93 | 0.0537 | -0.0070 | 122.8 |
| h3image | 1 | 100 | 0081 | 0081 | 2× | clean | 17.6414 | 13.9701 | -20.8% | 25.46 | +1.06 | 0.1203 | -0.0201 | 127.4 |
| h3image | 1 | 100 | 0081 | 0081 | 4× | clean | 38.5870 | 27.6426 | -28.4% | 22.81 | +1.14 | 0.2419 | -0.0526 | 134.6 |
| flux2 | 1 | — | 0081 | — | 1× | clean peer_ema | 2.2471 | 2.0760 | -7.6% | 35.13 | +0.60 | 0.0157 | -0.0020 | 122.9 |
| flux2 | 1 | 100 | 0081 | 0081 | 2× | clean peer_ema | 8.0784 | 7.0671 | -12.5% | 29.00 | +0.78 | 0.0613 | -0.0090 | 127.9 |
| flux2 | 1 | 100 | 0081 | 0081 | 4× | clean peer_ema | 22.2850 | 17.3600 | -22.1% | 25.19 | +0.78 | 0.1598 | -0.0336 | 134.9 |
| h3image | 1 | — | 0082 | — | 1× | clean | 6.7026 | 5.7670 | -14.0% | 29.12 | +0.96 | 0.0531 | -0.0076 | 117.6 |
| h3image | 1 | 100 | 0082 | 0082 | 2× | clean | 17.6414 | 13.5751 | -23.0% | 25.47 | +1.07 | 0.1201 | -0.0203 | 123.4 |
| h3image | 1 | 100 | 0082 | 0082 | 4× | clean | 38.5870 | 28.8999 | -25.1% | 22.79 | +1.12 | 0.2460 | -0.0485 | 132.0 |
| flux2 | 1 | — | 0082 | — | 1× | clean peer_ema | 2.2471 | 2.0131 | -10.4% | 35.16 | +0.63 | 0.0154 | -0.0022 | 117.7 |
| flux2 | 1 | 100 | 0082 | 0082 | 2× | clean peer_ema | 8.0784 | 6.8788 | -14.8% | 28.99 | +0.78 | 0.0608 | -0.0094 | 123.8 |
| flux2 | 1 | 100 | 0082 | 0082 | 4× | clean peer_ema | 22.2850 | 17.8776 | -19.8% | 25.14 | +0.73 | 0.1627 | -0.0307 | 131.9 |
| h3image | 1 | — | 0083 | — | 1× | clean | 6.7026 | 5.9463 | -11.3% | 29.08 | +0.93 | 0.0540 | -0.0067 | 118.2 |
| h3image | 1 | 100 | 0083 | 0083 | 2× | clean | 17.6414 | 13.9475 | -20.9% | 25.45 | +1.05 | 0.1207 | -0.0197 | 123.2 |
| h3image | 1 | 100 | 0083 | 0083 | 4× | clean | 38.5870 | 27.4553 | -28.8% | 22.81 | +1.14 | 0.2418 | -0.0527 | 131.2 |
| flux2 | 1 | — | 0083 | — | 1× | clean peer_ema | 2.2471 | 2.0946 | -6.8% | 35.11 | +0.58 | 0.0157 | -0.0019 | 118.3 |
| flux2 | 1 | 100 | 0083 | 0083 | 2× | clean peer_ema | 8.0784 | 7.0390 | -12.9% | 29.00 | +0.78 | 0.0614 | -0.0088 | 123.0 |
| flux2 | 1 | 100 | 0083 | 0083 | 4× | clean peer_ema | 22.2850 | 17.2330 | -22.7% | 25.20 | +0.79 | 0.1590 | -0.0344 | 130.3 |
| h3image | 1 | — | 0084 | — | 1× | clean | 6.7026 | 5.9309 | -11.5% | 29.08 | +0.93 | 0.0538 | -0.0069 | 118.9 |
| h3image | 1 | 100 | 0084 | 0084 | 2× | clean | 17.6414 | 14.2214 | -19.4% | 25.40 | +1.00 | 0.1207 | -0.0196 | 124.7 |
| h3image | 1 | 100 | 0084 | 0084 | 4× | clean | 38.5870 | 28.4063 | -26.4% | 22.71 | +1.03 | 0.2436 | -0.0509 | 132.9 |
| flux2 | 1 | — | 0084 | — | 1× | clean peer_ema | 2.2471 | 2.0901 | -7.0% | 35.13 | +0.60 | 0.0157 | -0.0020 | 119.1 |
| flux2 | 1 | 100 | 0084 | 0084 | 2× | clean peer_ema | 8.0784 | 7.3065 | -9.6% | 28.84 | +0.63 | 0.0625 | -0.0077 | 124.9 |
| flux2 | 1 | 100 | 0084 | 0084 | 4× | clean peer_ema | 22.2850 | 18.3596 | -17.6% | 25.04 | +0.63 | 0.1639 | -0.0295 | 133.1 |
| h3image | 1 | — | 0085 | — | 1× | clean | 6.7026 | 6.5257 | -2.6% | 28.92 | +0.77 | 0.0551 | -0.0056 | 117.7 |
| h3image | 1 | 100 | 0085 | 0085 | 2× | clean | 17.6414 | 15.1000 | -14.4% | 25.29 | +0.90 | 0.1234 | -0.0170 | 124.7 |
| h3image | 1 | 100 | 0085 | 0085 | 4× | clean | 38.5870 | 29.1067 | -24.6% | 22.62 | +0.94 | 0.2480 | -0.0465 | 133.5 |
| flux2 | 1 | — | 0085 | — | 1× | clean peer_ema | 2.2471 | 2.2534 | +0.3% | 34.97 | +0.44 | 0.0161 | -0.0016 | 117.7 |
| flux2 | 1 | 100 | 0085 | 0085 | 2× | clean peer_ema | 8.0784 | 7.4670 | -7.6% | 28.76 | +0.55 | 0.0634 | -0.0068 | 123.8 |
| flux2 | 1 | 100 | 0085 | 0085 | 4× | clean peer_ema | 22.2850 | 18.7582 | -15.8% | 24.97 | +0.56 | 0.1665 | -0.0268 | 132.0 |
| h3image | 1 | — | 0086 | — | 1× | clean | 6.7026 | 5.9376 | -11.4% | 29.09 | +0.93 | 0.0538 | -0.0069 | 119.1 |
| h3image | 1 | 100 | 0086 | 0086 | 2× | clean | 17.6414 | 13.8736 | -21.4% | 25.44 | +1.05 | 0.1204 | -0.0200 | 125.1 |
| h3image | 1 | 100 | 0086 | 0086 | 4× | clean | 38.5870 | 27.7259 | -28.1% | 22.80 | +1.12 | 0.2415 | -0.0530 | 133.6 |
| flux2 | 1 | — | 0087 | — | 1× | clean | 2.2471 | 2.0405 | -9.2% | 35.13 | +0.60 | 0.0155 | -0.0022 | 126.7 |
| flux2 | 1 | 100 | 0087 | 0087 | 2× | clean | 8.0784 | 7.0269 | -13.0% | 29.03 | +0.81 | 0.0608 | -0.0094 | 131.8 |
| flux2 | 1 | 100 | 0087 | 0087 | 4× | clean | 22.2850 | 17.3931 | -22.0% | 25.21 | +0.80 | 0.1597 | -0.0336 | 138.5 |

</details>

### Which sampler call changes a generated image?

Take the 16 native 1024² generations per source and use the pinned node code
for 4× to 4096². RF1, High, null HFF, unit guidance. Draws start at 917, scene
index, and scene index + 100,000 respectively. Add 73,000 to one seed at
a time. Median RMS change in byte levels, averaging outputs back to 1024²
before differencing. The last three columns additionally average over
16×16 input blocks. Controls use released pairs. Candidates pair 0029
or 0025 with 0036.

| Input | Model | Scale | T seed | First U | Second U | Coarse T | First U | Second U |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flux2 | control 100M | 4× | 1.393 | 1.670 | 0.862 | 0.710 | 0.297 | 0.197 |
| flux2 | candidate 500M | 4× | 0.578 | 1.349 | 0.591 | 0.292 | 0.228 | 0.159 |
| flux2 | control 500M | 4× | 1.394 | 1.755 | 0.816 | 0.705 | 0.245 | 0.170 |
| h3image | control 100M | 4× | 7.810 | 5.134 | 1.784 | 0.949 | 0.535 | 0.255 |
| h3image | candidate 500M | 4× | 5.738 | 3.758 | 0.921 | 0.497 | 0.382 | 0.201 |
| h3image | control 500M | 4× | 7.446 | 5.224 | 1.707 | 0.893 | 0.469 | 0.221 |

With H3, changing the translator draw moves
the output most, and with FLUX.2 it is the first upscale. At coarse scale
both are most sensitive to translation. The 500M pilots are less sensitive
at every stage than their matched controls. These are diagnostics, with no
ground truth for the generated scenes. Lower sensitivity alone does not
establish better restoration.

Nine non-square public chains with the pilot package also passed a smoke
check for both input layouts, three decoder efforts, two passes and explicit
512-pixel decoder tiles. H3, FLUX.2, Ming and Qwen both call counts plus
direct Ay, U100. RGB mean absolute tile differences against untiled High
were .021–.031 byte levels. Earlier scratch probes for RF4 gradients passed
with recomputing eight blocks on H3 and ten on Ming at batch two (23.51 and
24.96 GiB). The quarter and full-size pools are available for subsequent runs.

Next test whether the translator itself benefits from simulated native
round trips, exports from a prior upscale or projection drift. Keep the
consumer fixed to make any restoration effect attributable to the translator.

## Round 10 · restoration inside a translator, 2026-12-24

Keep the 0029 and 0025 recipe and trainability. Train 5,600 steps at batch two
starting from release, changing what appears in part of the 2× branch. Draw
36% of non-photo-pool enlargement examples from the new inputs. The full-source
1024 photo pool still contributes clean cases. The total exposure is 888 of
11,200 crops in the single-corruption arms. In the mixture, 306 inputs undergo
a random noisy native round trip, 296 are previous 20M enlargements exported
as RGB then re-encoded, and 320 have a drift partly invisible to the native
decoder. These are 922 of 11,200. The two consistency arms also match the
first 32 channels of the corresponding clean translation with the same
noise draw, stopping the gradient on the clean branch.

Axis 192, EMA, released U100, null HFF, High, guidance 1, research sampler
seed 917. Compare each corruption to released T on the same observations.
The relay includes a preceding 100M enlargement, byte round trip and native
re-encode, excluded from the latency column. The nominal 2× relay therefore
uses 4× total enlargement and the 4× relay uses 8×.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0088 | 0029 | H3 noisy native cycle | h3image 2× | 14.5021 | 17.6414 | -17.8% | 25.28 | 0.1223 | 128.6 | 24.8 |
|  | |  | h3image 4× | 30.7917 | 38.5870 | -20.2% | 22.52 | 0.2540 | 135.4 |  |
|  | |  | h3image 1× | 5.8956 | 6.7026 | -12.0% | 29.07 | 0.0539 | 123.4 |  |
|  | |  | h3image 2× mild | 19.3409 | 23.0918 | -16.2% | 24.16 | 0.1636 | 129.7 |  |
|  | |  | h3image 2× noisy | 83.6070 | 157.3580 | -46.9% | 20.69 | 0.3254 | 129.8 |  |
|  | |  | h3image 2× jpeg | 22.9957 | 23.4160 | -1.8% | 24.62 | 0.1972 | 129.8 |  |
|  | |  | h3image 2× relay | 35.0585 | 38.9254 | -9.9% | 22.06 | 0.2828 | 129.8 |  |
| 0089 | 0029 | H3 relay after AI upscale | h3image 2× | 14.3885 | 17.6414 | -18.4% | 25.24 | 0.1221 | 128.3 | 24.6 |
|  | |  | h3image 4× | 31.1604 | 38.5870 | -19.2% | 22.44 | 0.2529 | 136.0 |  |
|  | |  | h3image 1× | 5.8974 | 6.7026 | -12.0% | 29.06 | 0.0537 | 122.9 |  |
|  | |  | h3image 2× mild | 20.3066 | 23.0918 | -12.1% | 23.98 | 0.1666 | 129.6 |  |
|  | |  | h3image 2× noisy | 154.5731 | 157.3580 | -1.8% | 18.31 | 0.4512 | 129.8 |  |
|  | |  | h3image 2× jpeg | 21.7187 | 23.4160 | -7.2% | 24.46 | 0.1873 | 129.6 |  |
|  | |  | h3image 2× relay | 34.5218 | 38.9254 | -11.3% | 22.05 | 0.2801 | 129.7 |  |
| 0090 | 0029 | H3 mix cycle, relay, latent drift | h3image 2× | 14.4146 | 17.6414 | -18.3% | 25.27 | 0.1219 | 123.4 | 24.1 |
|  | |  | h3image 4× | 30.9865 | 38.5870 | -19.7% | 22.50 | 0.2531 | 131.6 |  |
|  | |  | h3image 1× | 5.8781 | 6.7026 | -12.3% | 29.07 | 0.0537 | 117.6 |  |
|  | |  | h3image 2× mild | 19.7914 | 23.0918 | -14.3% | 24.08 | 0.1654 | 124.3 |  |
|  | |  | h3image 2× noisy | 133.4721 | 157.3580 | -15.2% | 19.32 | 0.3977 | 124.2 |  |
|  | |  | h3image 2× jpeg | 21.7807 | 23.4160 | -7.0% | 24.56 | 0.1899 | 124.1 |  |
|  | |  | h3image 2× relay | 34.8730 | 38.9254 | -10.4% | 22.06 | 0.2824 | 124.1 |  |
| 0091 | 0090 | H3 paired clean consistency | h3image 2× | 14.4365 | 17.6414 | -18.2% | 25.26 | 0.1222 | 123.3 | 24.5 |
|  | |  | h3image 4× | 30.9550 | 38.5870 | -19.8% | 22.50 | 0.2543 | 131.0 |  |
|  | |  | h3image 1× | 5.8780 | 6.7026 | -12.3% | 29.06 | 0.0538 | 118.0 |  |
|  | |  | h3image 2× mild | 19.6884 | 23.0918 | -14.7% | 24.08 | 0.1649 | 124.2 |  |
|  | |  | h3image 2× noisy | 119.7257 | 157.3580 | -23.9% | 19.43 | 0.3826 | 124.4 |  |
|  | |  | h3image 2× jpeg | 22.1227 | 23.4160 | -5.5% | 24.56 | 0.1911 | 124.2 |  |
|  | |  | h3image 2× relay | 34.7581 | 38.9254 | -10.7% | 22.06 | 0.2822 | 124.3 |  |
| 0092 | 0025 | FLUX.2 noisy native cycle | flux2 2× | 7.4533 | 8.0784 | -7.7% | 28.63 | 0.0645 | 124.8 | 24.3 |
|  | |  | flux2 4× | 19.7989 | 22.2850 | -11.2% | 24.75 | 0.1759 | 132.4 |  |
|  | |  | flux2 1× | 2.0437 | 2.2471 | -9.1% | 35.11 | 0.0158 | 118.9 |  |
|  | |  | flux2 2× mild | 9.3169 | 9.7127 | -4.1% | 28.13 | 0.0722 | 125.2 |  |
|  | |  | flux2 2× noisy | 9.9595 | 10.8822 | -8.5% | 27.23 | 0.0804 | 125.1 |  |
|  | |  | flux2 2× jpeg | 14.6405 | 15.1884 | -3.6% | 27.63 | 0.1254 | 125.2 |  |
|  | |  | flux2 2× relay | 22.4613 | 23.6788 | -5.1% | 24.60 | 0.1964 | 125.2 |  |
| 0093 | 0025 | FLUX.2 relay after AI upscale | flux2 2× | 7.5277 | 8.0784 | -6.8% | 28.59 | 0.0647 | 123.7 | 24.1 |
|  | |  | flux2 4× | 19.7900 | 22.2850 | -11.2% | 24.70 | 0.1766 | 131.9 |  |
|  | |  | flux2 1× | 2.0827 | 2.2471 | -7.3% | 35.09 | 0.0159 | 117.6 |  |
|  | |  | flux2 2× mild | 9.4473 | 9.7127 | -2.7% | 28.08 | 0.0725 | 124.3 |  |
|  | |  | flux2 2× noisy | 10.0570 | 10.8822 | -7.6% | 27.19 | 0.0807 | 124.4 |  |
|  | |  | flux2 2× jpeg | 14.7455 | 15.1884 | -2.9% | 27.65 | 0.1239 | 124.3 |  |
|  | |  | flux2 2× relay | 22.2322 | 23.6788 | -6.1% | 24.59 | 0.1917 | 124.4 |  |
| 0094 | 0025 | FLUX.2 mix cycle, relay, latent drift | flux2 2× | 7.4677 | 8.0784 | -7.6% | 28.62 | 0.0645 | 125.4 | 24.3 |
|  | |  | flux2 4× | 19.7594 | 22.2850 | -11.3% | 24.75 | 0.1760 | 133.7 |  |
|  | |  | flux2 1× | 2.0457 | 2.2471 | -9.0% | 35.11 | 0.0158 | 119.2 |  |
|  | |  | flux2 2× mild | 9.3606 | 9.7127 | -3.6% | 28.12 | 0.0723 | 126.0 |  |
|  | |  | flux2 2× noisy | 10.0037 | 10.8822 | -8.1% | 27.22 | 0.0806 | 126.0 |  |
|  | |  | flux2 2× jpeg | 14.5944 | 15.1884 | -3.9% | 27.65 | 0.1247 | 126.1 |  |
|  | |  | flux2 2× relay | 22.3743 | 23.6788 | -5.5% | 24.60 | 0.1947 | 126.1 |  |
| 0095 | 0094 | FLUX.2 paired clean consistency | flux2 2× | 7.4652 | 8.0784 | -7.6% | 28.62 | 0.0646 | 132.0 | 25.9 |
|  | |  | flux2 4× | 19.6690 | 22.2850 | -11.7% | 24.76 | 0.1762 | 138.5 |  |
|  | |  | flux2 1× | 2.0493 | 2.2471 | -8.8% | 35.10 | 0.0158 | 126.4 |  |
|  | |  | flux2 2× mild | 9.3369 | 9.7127 | -3.9% | 28.13 | 0.0723 | 133.1 |  |
|  | |  | flux2 2× noisy | 9.9837 | 10.8822 | -8.3% | 27.22 | 0.0806 | 133.3 |  |
|  | |  | flux2 2× jpeg | 14.6172 | 15.1884 | -3.8% | 27.65 | 0.1250 | 133.2 |  |
|  | |  | flux2 2× relay | 22.2917 | 23.6788 | -5.9% | 24.60 | 0.1944 | 133.2 |  |

### Does the extra benefit depend on the defect?

Compare each translator to its own clean training reference (0029 for H3,
0025 for FLUX.2) with the rest of the pipeline fixed. The first table is
2×. For 4× use the two common tests, mild and relay. Columns through
Adjusted Δ use patch FID ratios with equal weight per corruption. Adjusted Δ
divides the damaged ratio by the clean one. The fidelity changes use means
and the extra columns subtract the corresponding clean deltas.

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 88 | h3image | +1.75% | -4.30% | -46.08% | +2.34% | -0.27% | -14.81% | -16.28% | +0.686 | +0.676 | -0.03126 | -0.03213 |
| 89 | h3image | +0.95% | +0.48% | -0.32% | -3.34% | -1.80% | -1.25% | -2.19% | +0.004 | +0.033 | -0.00221 | -0.00290 |
| 90 | h3image | +1.14% | -2.07% | -13.93% | -3.07% | -0.80% | -5.11% | -6.18% | +0.307 | +0.308 | -0.01466 | -0.01518 |
| 91 | h3image | +1.29% | -2.58% | -22.79% | -1.54% | -1.12% | -7.49% | -8.67% | +0.335 | +0.340 | -0.01832 | -0.01915 |
| 92 | flux2 | -0.10% | -1.30% | -1.59% | -0.55% | -0.17% | -0.90% | -0.81% | +0.021 | +0.021 | -0.00017 | -0.00029 |
| 93 | flux2 | +0.90% | +0.08% | -0.62% | +0.16% | -1.19% | -0.39% | -1.28% | -0.002 | +0.032 | -0.00157 | -0.00187 |
| 94 | flux2 | +0.09% | -0.84% | -1.15% | -0.86% | -0.56% | -0.85% | -0.95% | +0.018 | +0.023 | -0.00069 | -0.00081 |
| 95 | flux2 | +0.06% | -1.09% | -1.35% | -0.71% | -0.92% | -1.02% | -1.08% | +0.020 | +0.027 | -0.00068 | -0.00086 |

| Change | Sources | Clean | mild | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 88 | h3image | +1.04% | -2.97% | -0.88% | -1.93% | -2.94% | +0.137 | +0.099 | -0.00128 | -0.00344 |
| 89 | h3image | +2.25% | +2.94% | -1.17% | +0.86% | -1.36% | -0.004 | +0.042 | -0.00364 | -0.00472 |
| 90 | h3image | +1.68% | -0.37% | -0.58% | -0.48% | -2.12% | +0.079 | +0.060 | -0.00156 | -0.00282 |
| 91 | h3image | +1.58% | -1.18% | -1.99% | -1.58% | -3.11% | +0.088 | +0.068 | -0.00119 | -0.00364 |
| 92 | flux2 | +0.15% | -1.28% | -0.25% | -0.77% | -0.91% | +0.017 | +0.020 | -0.00048 | -0.00051 |
| 93 | flux2 | +0.10% | -0.36% | -3.57% | -1.98% | -2.08% | -0.043 | +0.018 | -0.00506 | -0.00582 |
| 94 | flux2 | -0.05% | -1.03% | -1.63% | -1.33% | -1.28% | +0.007 | +0.013 | -0.00203 | -0.00212 |
| 95 | flux2 | -0.51% | -1.46% | -2.56% | -2.01% | -1.51% | +0.014 | +0.015 | -0.00206 | -0.00239 |

On H3, the native cycle training in 0088 lowers patch FID on the
0.16-noise stress from 155.07 to 83.61, adds 2.40 dB and cuts LPIPS from
.451 to .325. This is a severe, synthetic failure, with a much worse final
score than the clean case. It also helps mild noise by 4.30% on 2× but
costs 2.34% on JPEG and 1.75% on clean. Matching paired latents in 0091
increases recovery relative to 0090. On FLUX.2 the clean results mostly tie.
Training on previous enlargements helps a FLUX.2 4× relay by 3.57% with a
small fidelity cost. Test effects at 1k before choosing restoration strength.

On clean U0070 pairs, 0088 reduces patch FID by 22.46% across both scales
relative to release, versus 23.70% with 0029. FLUX.2 0092 and 0025 reach
15.11% and 15.12% reductions. Keep a stronger restoration reference for H3
and check whether we can shift the work to the shared consumer.

Next, expose the 100M student to the corresponding translated versions of
these perturbations, with clean replay across all sources. All native codecs,
AyVAE and both 0029 and 0025 stay frozen.

### Follow-up · testing deeper recursion and RF4 seeds

Axis v1 1k, 128²→256²→512²→1024². Public one-call nodes, High decoder, null
HFF, guidance 1 and CPU draws from 917 with the image index and +100,000
per extra scale. U0064 uses 20% aligned two-pass targets. U0068 replaces
12 points with a projected step beyond the available reference. Both receive
the same 0025 FLUX.2 and 0029 H3 translations. 1.x uses native 200M and the
small decoder, plus H3→FLUX.2 where needed. Deltas for fidelity are relative
to release 2.0. All numbers here use patch FID except named columns.

| Public chain | T/U | 1.x | 2.0 | AR13 | vs 1.x | vs 2.0 | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flux2:100:8:candidate | 25/64 | 14.1231 | 28.1223 | 14.5190 | +2.8% | -48.4% | 23.65 | +0.84 | 0.2755 | -0.0590 | 144.0 |
| h3image:100:8:candidate | 29/64 | 30.2687 | 43.5415 | 21.9715 | -27.4% | -49.5% | 20.96 | +0.91 | 0.3694 | -0.0707 | 145.4 |
| flux2:100:8:candidate | 25/68 | 14.1231 | 28.1223 | 15.2088 | +7.7% | -45.9% | 23.66 | +0.85 | 0.2789 | -0.0555 | 147.8 |
| h3image:100:8:candidate | 29/68 | 30.2687 | 43.5415 | 22.9020 | -24.3% | -47.4% | 20.96 | +0.91 | 0.3715 | -0.0685 | 146.6 |

Extra beyond-target training **increases** 8× patch FID by 0.931 ± 0.109 on
H3 and 0.690 ± 0.080 on FLUX.2. Paired local standard errors use the same
1,000 images and common seeds. For U0064 relative to 1.x this difference is
−8.297 ± 0.609 and +0.396 ± 0.280 respectively. Retain direct recursion.

Axis 192, four-call translation with corrected stepping, U0070, frozen High,
seeds 917 / 918 / 919. Compare 0031 vs 0078 and 0027 vs 0079.

| Source | Scale | Last call only | All four calls | Mean Δ | Lower |
|---|---:|---|---|---:|---:|
| h3image | 1× | 5.630 / 5.643 / 5.583 | 5.573 / 5.568 / 5.516 | -1.18% | 3/3 |
| h3image | 2× | 13.780 / 13.911 / 13.781 | 13.517 / 13.672 / 13.608 | -1.63% | 3/3 |
| h3image | 4× | 28.052 / 27.480 / 27.843 | 27.206 / 26.607 / 26.862 | -3.24% | 3/3 |
| flux2 | 1× | 1.996 / 1.986 / 1.999 | 2.007 / 1.999 / 2.015 | +0.65% | 0/3 |
| flux2 | 2× | 7.244 / 7.275 / 7.273 | 7.229 / 7.247 / 7.245 | -0.32% | 3/3 |
| flux2 | 4× | 18.012 / 17.904 / 17.885 | 17.809 / 17.776 / 17.712 | -0.93% | 3/3 |

Backpropagating through the full sampler wins all 12 paired draws at 2×
and 4×. The FLUX.2 2× margin is small and comes with a 1× cost. Use all
four gradients for long candidates and retain both controls for evaluation.

## Round 11 · train the shared upscaler to restore, 2026-12-25

U100, 7,200 updates at one 512² crop per step, fixed 0070 schedule
and scale mixture. Each starts at the released U, trained against frozen
T outputs with all codecs fixed. 0096 perturbs the 32 calibrated color
channels on 21% of opaque single and recursive inputs, mixing spatial
noise, biases and local contrast. 0097 and 0098 replace 811 training
observations with native cycles or previous enlargement relays through
the warm T. 0099 uses 822 near-invisible drift inputs. The 0100 mixture is
379 cycles, 288 relays and 184 drift observations. 0101 adds online latent
damage, 0102 uses a clean half-scale input for a teacher, and 0103 includes
13% explicit HFF replay. 0096–0102 use the same ordered crop buckets as
0070. All eight outputs have 7,200 supervised samples.

Axis 192, null HFF, High decoder, EMA RF1, seed 917, guidance 1. Start with
the **released** translators. All percentages compare to the corresponding
released pairs at each scale. The 0070 reference improves the clean 2×
and 4× groups by 7.2% and 14.4% and direct Ay by 5.3% and 13.5%.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | noisy | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0096 | 0070 | Perturb raw Ay conditioning | -7.4% | -14.5% | -11.0% | -5.6% | -13.1% | -4.0% | +0.31 | -0.0132 | 132.2 | 13.5 |
| 0097 | 0070 | Native cycles through tuned T | -5.5% | -11.9% | -8.8% | -2.7% | -8.7% | -12.5% | +0.34 | -0.0118 | 131.9 | 13.4 |
| 0098 | 0070 | RGB relay through tuned T | -6.5% | -14.6% | -10.6% | -1.4% | -10.1% | -4.1% | +0.31 | -0.0124 | 127.7 | 13.2 |
| 0099 | 0070 | Low RGB drift through tuned T | -6.4% | -13.7% | -10.1% | -3.6% | -11.3% | -3.9% | +0.33 | -0.0129 | 128.1 | 13.0 |
| 0100 | 0070 | Mix three stresses | -6.4% | -13.8% | -10.2% | -2.9% | -10.1% | -8.3% | +0.36 | -0.0125 | 129.1 | 13.3 |
| 0101 | 0100 | Mixed plus online corruption | -6.2% | -14.1% | -10.2% | -2.7% | -9.6% | -8.1% | +0.36 | -0.0130 | 128.0 | 13.2 |
| 0102 | 0100 | EMA target on clean half input | -6.0% | -12.1% | -9.1% | -0.1% | -6.9% | -8.7% | +0.36 | -0.0126 | 129.2 | 14.2 |
| 0103 | 0100 | Restore HFF response | -5.4% | -12.5% | -9.0% | -2.3% | -8.6% | -6.3% | +0.35 | -0.0117 | 135.3 | 13.7 |

Now use 0029, 0025 and 0038 as the translators. Percentages and mean fidelity
changes remain relative to released pairs. The stock row keeps only U at release.

| U | 2× | 4× | Both | h3image | flux2 | wan21 | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | -13.97% | -16.63% | -15.31% | -20.12% | -9.49% | -15.99% | +0.606 | -0.02005 |
| 0070 | -16.32% | -24.38% | -20.45% | -23.70% | -15.12% | -22.27% | +0.945 | -0.02555 |
| 0096 | -16.44% | -24.43% | -20.54% | -23.89% | -15.31% | -22.15% | +0.950 | -0.02572 |
| 0097 | -14.54% | -22.51% | -18.63% | -22.88% | -12.42% | -20.22% | +0.936 | -0.02445 |
| 0098 | -14.69% | -23.03% | -18.97% | -23.45% | -12.70% | -20.38% | +0.892 | -0.02389 |
| 0099 | -15.77% | -23.91% | -19.94% | -23.99% | -13.88% | -21.62% | +0.952 | -0.02563 |
| 0100 | -14.81% | -22.96% | -18.99% | -23.20% | -12.82% | -20.58% | +0.931 | -0.02433 |
| 0101 | -14.48% | -22.84% | -18.77% | -22.99% | -12.57% | -20.40% | +0.941 | -0.02456 |
| 0102 | -13.73% | -21.45% | -17.68% | -22.32% | -10.60% | -19.68% | +0.937 | -0.02396 |
| 0103 | -14.43% | -22.01% | -18.31% | -22.12% | -12.41% | -20.09% | +0.944 | -0.02397 |

Isolate upscaler robustness by **holding each tuned translator constant**.
Reference U0070, both 2× and 4× for H3 and FLUX.2. The four damaged cases and
both sources receive equal log weight. The adjusted change divides the
damaged ratio by the clean one. Extra fidelity changes subtract the clean change.

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | flux2, h3image | -0.24% | -0.40% | -0.19% | +0.56% | -0.09% | -0.03% | +0.21% | +0.003 | -0.002 | -0.00009 | +0.00011 |
| 97 | flux2, h3image | +2.12% | -0.91% | -14.10% | +9.85% | +0.62% | -1.51% | -3.56% | +0.308 | +0.305 | -0.00844 | -0.00933 |
| 98 | flux2, h3image | +1.58% | +0.81% | -0.33% | +0.62% | -3.37% | -0.58% | -2.13% | -0.050 | -0.001 | -0.00488 | -0.00637 |
| 99 | flux2, h3image | +0.54% | -0.16% | -0.53% | +3.37% | +0.65% | +0.82% | +0.28% | +0.003 | -0.011 | +0.00090 | +0.00110 |
| 100 | flux2, h3image | +1.67% | -0.83% | -5.69% | +3.66% | -1.90% | -1.25% | -2.87% | +0.165 | +0.169 | -0.00700 | -0.00810 |
| 101 | flux2, h3image | +1.96% | -0.73% | -5.55% | +3.82% | -2.01% | -1.17% | -3.07% | +0.168 | +0.163 | -0.00704 | -0.00787 |
| 102 | flux2, h3image | +3.55% | +0.12% | -6.42% | +2.41% | -1.59% | -1.42% | -4.80% | +0.174 | +0.180 | -0.00816 | -0.00977 |
| 103 | flux2, h3image | +2.63% | +0.82% | -3.27% | +6.06% | -0.09% | +0.83% | -1.76% | +0.149 | +0.146 | -0.00571 | -0.00725 |

- 0096 ties 0070 on clean performance and has no consistent effect on the four
  synthetic stress tests. The 16-phase RMS is .123 vs .128 levels across all six
  clean tuned-T cases. Retain 0096 as a conservative regularized reference.
- The noisy cycle in 0097 brings H3 2× patch FID from 155.01 to 113.71,
  PSNR from 18.49 to 20.46 dB and LPIPS from .4491 to .3677. On FLUX.2
  it moves the severe score from 9.681 to 9.620 but worsens JPEG 72 from
  14.922 to 17.568. Compare the two restoration locations together.
- Training on previous upscales reduces the matched relay score by 3.37%,
  with a 1.58% clean cost. In 0100, 0101 and 0102 the relay and noise gains
  persist but JPEG gets worse. 0102 gives the largest adjusted improvement
  largely because its clean score is worse. The end product needs to do well
  in absolute terms. Try fewer targeted corruptions, preserve each source's
  share of the batch, and drop native noise on FLUX.2 in that arm.

Next check standalone translation on Wan and Ming, where the clean 1×
score had regressed, then compare detail control and recursive transparency.
For the long training pool, cleared 68 regenerated stock and pilot translation
arrays after verifying their metadata and source files. This frees 28.32
GiB of disk and 27.41 GiB of shared memory. Native codes and model files remain.

### Full-set confirmation of the joint continuation, 2026-12-25

Axis v1 1k, 1024², research sampler, High, guidance 1, null HFF and seed
917. One call per stage. Start with the independently tuned components
T0029 or T0025 and U0070. In 0083 each update includes H3, FLUX.2 and an
independent replay example. 0087 uses FLUX.2 and replay with a lower rate.
All measured weights are EMA. Exchange T or U from a finished joint run,
one at a time. The final two columns are the order-averaged contributions
on a log scale, in hundredths.

| Source / calls / M / T / U | Scale | Start | T | U | T+U | Δ | U after T | T after U | Interaction | T log | U log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image:1:100:83:83 | 2× | 4.2204 | 4.3613 | 4.2000 | 4.2866 | +1.6% | -1.7% | +2.1% | -1.2% | +2.66 | -1.11 |
| h3image:1:100:83:83 | 4× | 10.4799 | 10.3622 | 10.2603 | 10.0025 | -4.6% | -3.5% | -2.5% | -1.4% | -1.84 | -2.83 |
| flux2:1:100:83:83:peer_ema | 2× | 1.7482 | 1.7627 | 1.6822 | 1.6764 | -4.1% | -4.9% | -0.3% | -1.2% | +0.24 | -4.43 |
| flux2:1:100:83:83:peer_ema | 4× | 5.6859 | 5.5010 | 5.4429 | 5.1902 | -8.7% | -5.7% | -4.6% | -1.4% | -4.03 | -5.09 |
| flux2:1:100:87:87 | 2× | 1.7482 | 1.7485 | 1.6769 | 1.6604 | -5.0% | -5.0% | -1.0% | -1.0% | -0.48 | -4.67 |
| flux2:1:100:87:87 | 4× | 5.6859 | 5.5053 | 5.5650 | 5.3281 | -6.3% | -3.2% | -4.3% | -1.1% | -3.79 | -2.71 |

Use released Steppe 2.0 as the reference for the following absolute
measurements. Include the standalone path to check retention.

| Source | Calls | M | T | U | Scale | Input | Stock | Patch FID | Δ | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image | 1 | — | 0083 | — | 1× | clean | 1.7157 | 1.4894 | -13.2% | 30.81 | +0.88 | 0.0466 | -0.0059 | 122.3 |
| h3image | 1 | 100 | 0083 | 0083 | 2× | clean | 6.2398 | 4.2866 | -31.3% | 26.93 | +1.07 | 0.1057 | -0.0179 | 125.1 |
| h3image | 1 | 100 | 0083 | 0083 | 4× | clean | 20.3921 | 10.0025 | -50.9% | 23.85 | +1.15 | 0.2154 | -0.0483 | 132.4 |
| flux2 | 1 | — | 0083 | — | 1× | clean peer_ema | 0.5524 | 0.5381 | -2.6% | 36.37 | +0.57 | 0.0141 | -0.0018 | 121.4 |
| flux2 | 1 | 100 | 0083 | 0083 | 2× | clean peer_ema | 2.0355 | 1.6764 | -17.6% | 30.62 | +0.78 | 0.0520 | -0.0089 | 124.4 |
| flux2 | 1 | 100 | 0083 | 0083 | 4× | clean peer_ema | 8.9316 | 5.1902 | -41.9% | 26.59 | +0.86 | 0.1352 | -0.0343 | 132.0 |
| flux2 | 1 | — | 0087 | — | 1× | clean | 0.5524 | 0.5177 | -6.3% | 36.37 | +0.57 | 0.0140 | -0.0019 | 117.0 |
| flux2 | 1 | 100 | 0087 | 0087 | 2× | clean | 2.0355 | 1.6604 | -18.4% | 30.64 | +0.80 | 0.0514 | -0.0095 | 124.0 |
| flux2 | 1 | 100 | 0087 | 0087 | 4× | clean | 8.9316 | 5.3281 | -40.3% | 26.60 | +0.87 | 0.1357 | -0.0337 | 132.3 |

Compared with the **separately tuned** start, 0083 reduces the combined
2× and 4× patch FID ratio by 4.02% ± .61 points. The 4× change is −6.66%
± .64 points (H3 −4.56 ± .88, FLUX.2 −8.72 ± .79). At 2× H3 moves +1.57%
± .88 and FLUX.2 −4.11% ± .99. The change in mean fidelity across the four
chains is +.016 dB and −.00146 LPIPS. In contrast, 1× patch FID increases
from 1.4599 to 1.4894 on H3 and from .5058 to .5381 on FLUX.2. Fractional
change at 1× is +4.19% ± .56 points. These paired local errors keep all
patches and routes for each image together and omit training and sampling
variation.

The 2× improvement on FLUX.2 survives exchanging only U. On H3 at 2×
updating T past the warm starting point raises patch FID. At 4× each swap
helps and the full pair improves further. This result describes the trained
weights. Test independent updates at matched initialization and replay in
round 15.

Public loader sizing used two untouched generator codes per source and an
extra check of 8192² outputs from 2048². Peak allocated memory was 11.64 GiB
for the H3 500M control and 10.90 GiB for the FLUX.2 100M control on the square
case including the diagnostics. Both also completed the neon sign scene.
On the continuation preflight, detaching the only translator output of an
enlargement update left some optimizer gradients absent. Materialize zero
gradients at the T→U boundary for the stopped test so AdamW keeps a matched
step count. The full gradient, T-only and U-only comparisons need no change.

## Round 12 · recover translation at 1×, 2026-12-25

One-call Wan and Ming translators, released U100 for backpropagation,
6,400 steps, two crops per update, peak 2e−5. Use the first 6,144 additional
full-size photo codes per source on the 1× branch in 0104 and 0110.
0105 increases the frequency of standalone batches from 50% to 66%.
0106 penalizes periodic error across the 16-pixel synthesis grid. 0107
matches local residual energy on direct translation. 0108 multiplies the
standalone generator adversarial term by 2.5. In 0109 and 0111, track DINO
patch feature means and covariances in separate buffers for translation and
enlargement. The critic stays shared and the sampler is unchanged.

Axis 192, research CUDA sampler seeded at 917, null HFF, guidance 1,
High, EMA. Baseline uses both stock checkpoints.

| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0104 | 0038 | Wan add 1024 photos | wan21 2× | 8.8651 | 10.3811 | -14.6% | 27.12 | 0.0771 | 128.2 | 23.3 |
|  | |  | wan21 4× | 22.3010 | 26.9107 | -17.1% | 23.74 | 0.1920 | 135.4 |  |
|  | |  | wan21 1× | 2.8907 | 2.8972 | -0.2% | 32.20 | 0.0268 | 123.3 |  |
| 0105 | 0104 | Wan more standalone batches | wan21 2× | 8.9259 | 10.3811 | -14.0% | 27.06 | 0.0776 | 127.6 | 22.7 |
|  | |  | wan21 4× | 22.7741 | 26.9107 | -15.4% | 23.70 | 0.1940 | 135.3 |  |
|  | |  | wan21 1× | 2.7054 | 2.8972 | -6.6% | 32.15 | 0.0261 | 122.6 |  |
| 0106 | 0104 | Wan 16-pixel phase penalty | wan21 2× | 8.8666 | 10.3811 | -14.6% | 27.12 | 0.0772 | 123.4 | 22.7 |
|  | |  | wan21 4× | 22.2405 | 26.9107 | -17.4% | 23.75 | 0.1924 | 131.6 |  |
|  | |  | wan21 1× | 2.8959 | 2.8972 | -0.0% | 32.20 | 0.0268 | 117.5 |  |
| 0107 | 0104 | Wan match 1× energy | wan21 2× | 8.8658 | 10.3811 | -14.6% | 27.09 | 0.0771 | 123.1 | 22.4 |
|  | |  | wan21 4× | 22.2899 | 26.9107 | -17.2% | 23.72 | 0.1920 | 130.5 |  |
|  | |  | wan21 1× | 2.8990 | 2.8972 | +0.1% | 32.18 | 0.0267 | 118.1 |  |
| 0108 | 0104 | Wan amplify 1× adversarial | wan21 2× | 8.9133 | 10.3811 | -14.1% | 27.03 | 0.0780 | 124.5 | 22.8 |
|  | |  | wan21 4× | 22.3070 | 26.9107 | -17.1% | 23.67 | 0.1935 | 132.6 |  |
|  | |  | wan21 1× | 2.7424 | 2.8972 | -5.3% | 32.06 | 0.0267 | 118.9 |  |
| 0109 | 0104 | Wan isolate 1× DINO moments | wan21 2× | 8.8667 | 10.3811 | -14.6% | 27.11 | 0.0773 | 123.6 | 22.7 |
|  | |  | wan21 4× | 22.2368 | 26.9107 | -17.4% | 23.73 | 0.1921 | 131.5 |  |
|  | |  | wan21 1× | 2.7545 | 2.8972 | -4.9% | 32.17 | 0.0265 | 117.6 |  |
| 0110 | 0046 | Ming add 1024 photos | ming 2× | 8.7868 | 10.0932 | -12.9% | 27.38 | 0.0758 | 124.7 | 25.0 |
|  | |  | ming 4× | 22.1084 | 26.3924 | -16.2% | 23.96 | 0.1916 | 133.5 |  |
|  | |  | ming 1× | 2.9871 | 2.9198 | +2.3% | 32.61 | 0.0257 | 119.1 |  |
| 0111 | 0110 | Ming isolate 1× DINO moments | ming 2× | 8.7832 | 10.0932 | -13.0% | 27.36 | 0.0760 | 131.1 | 25.8 |
|  | |  | ming 4× | 22.0942 | 26.3924 | -16.3% | 23.96 | 0.1917 | 137.7 |  |
|  | |  | ming 1× | 2.8106 | 2.9198 | -3.7% | 32.57 | 0.0255 | 126.7 |  |

### Standalone confirmation

Use **Axis 1,000** for 1×, with controls 0038 and 0046. Paired local
errors for patch FID compare to the pilot. PSNR and LPIPS changes compare
to released T. The two columns on the right are the separate **Axis 192**
2× and 4× screen with U0070. Their combined change is the ratio of
geometric mean patch FIDs against the corresponding pilot with that U.

| T | Source | 1× stock | 1× tuned | Δ vs pilot ± SE | PSNR Δ | LPIPS Δ | 2× / 4× | Δ combined |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0038 | wan21 | 0.6760 | 0.7695 | +0.0000 ± 0.0000 | +0.737 | -0.00127 | 8.569 / 19.695 | +0.00% |
| 0104 | wan21 | 0.6760 | 0.7347 | -0.0348 ± 0.0032 | +0.726 | -0.00139 | 8.550 / 19.711 | -0.07% |
| 0105 | wan21 | 0.6760 | 0.6478 | -0.1217 ± 0.0083 | +0.698 | -0.00188 | 8.502 / 19.894 | +0.11% |
| 0106 | wan21 | 0.6760 | 0.7371 | -0.0324 ± 0.0035 | +0.729 | -0.00142 | 8.568 / 19.781 | +0.21% |
| 0107 | wan21 | 0.6760 | 0.7352 | -0.0343 ± 0.0033 | +0.712 | -0.00147 | 8.541 / 19.725 | -0.09% |
| 0108 | wan21 | 0.6760 | 0.6531 | -0.1164 ± 0.0092 | +0.593 | -0.00139 | 8.578 / 19.830 | +0.39% |
| 0109 | wan21 | 0.6760 | 0.6769 | -0.0926 ± 0.0071 | +0.703 | -0.00160 | 8.553 / 19.734 | +0.01% |
| 0046 | ming | 0.7081 | 0.8141 | +0.0000 ± 0.0000 | +0.713 | -0.00170 | 8.548 / 19.578 | +0.00% |
| 0110 | ming | 0.7081 | 0.7724 | -0.0416 ± 0.0036 | +0.697 | -0.00179 | 8.496 / 19.599 | -0.25% |
| 0111 | ming | 0.7081 | 0.6983 | -0.1158 ± 0.0084 | +0.668 | -0.00193 | 8.498 / 19.652 | -0.11% |

The additional photo pool recovers about one third of the standalone
regression. Separating the moments removes essentially the remainder while
keeping 2× and 4× close to the pilots. Against stock, 0109 is +.0009 ± .0125
on Wan and 0111 is −.0098 ± .0131 on Ming. Both are ties in 1× patch FID,
with better PSNR and LPIPS. Wan 0105 is −.0281 ± .0114 relative to release.
Its better standalone quality comes with a small second-pass cost. Use
separate moments in longer runs and a modest increase in 1× frequency where
standalone quality is at risk. Check if isolating 4× from 2× statistics
also helps the student.

### Crossed restoration paths

Use 0029/0025 and 0070 as the tuned control, insert 0088/0092 at T or 0097
at U or both. All models are individually trained. These are inference
swaps on the same clean and damaged Axis 192 pairs. Other settings as above.
Each scale and source has equal log weight. Use the same four damage types
and adjusted measure as round 11.

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T | flux2, h3image | +0.81% | -2.36% | -24.39% | +1.75% | -0.18% | -6.94% | -7.69% | +0.345 | +0.342 | -0.01261 | -0.01332 |
| U | flux2, h3image | +2.12% | -0.91% | -14.10% | +9.85% | +0.62% | -1.51% | -3.56% | +0.308 | +0.305 | -0.00844 | -0.00933 |
| both | flux2, h3image | +3.09% | -2.30% | -27.79% | +12.63% | +0.55% | -5.45% | -8.29% | +0.430 | +0.435 | -0.01235 | -0.01421 |
| U-after-T | flux2, h3image | +2.26% | +0.06% | -4.49% | +10.69% | +0.73% | +1.60% | -0.64% | +0.086 | +0.093 | +0.00027 | -0.00089 |
| T-after-U | flux2, h3image | +0.95% | -1.40% | -15.94% | +2.54% | -0.07% | -4.00% | -4.90% | +0.123 | +0.130 | -0.00391 | -0.00488 |

Split the 2× result by source.

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image-T | h3image | +1.59% | -3.96% | -44.67% | +5.86% | -0.06% | -13.41% | -14.76% | +0.664 | +0.669 | -0.02910 | -0.02985 |
| flux2-T | flux2 | +0.01% | -1.17% | -1.45% | +0.39% | -0.14% | -0.60% | -0.60% | +0.020 | +0.019 | -0.00018 | -0.00018 |
| h3image-U | h3image | +1.72% | -3.15% | -26.64% | +6.18% | +0.03% | -6.80% | -8.37% | +0.551 | +0.534 | -0.02066 | -0.02108 |
| flux2-U | flux2 | +2.28% | +0.22% | -0.63% | +17.73% | +0.62% | +4.22% | +1.90% | +0.028 | +0.047 | +0.00235 | +0.00179 |
| h3image-both | h3image | +3.62% | -5.23% | -51.47% | +14.94% | +0.11% | -14.71% | -17.69% | +0.802 | +0.801 | -0.03160 | -0.03305 |
| flux2-both | flux2 | +2.64% | -0.41% | -1.52% | +18.24% | +0.47% | +3.89% | +1.22% | +0.043 | +0.064 | +0.00231 | +0.00163 |
| h3image-U-after-T | h3image | +2.00% | -1.32% | -12.30% | +8.58% | +0.17% | -1.50% | -3.43% | +0.138 | +0.132 | -0.00250 | -0.00320 |
| flux2-U-after-T | flux2 | +2.63% | +0.77% | -0.07% | +17.78% | +0.61% | +4.51% | +1.84% | +0.023 | +0.045 | +0.00249 | +0.00181 |
| h3image-T-after-U | h3image | +1.87% | -2.15% | -33.85% | +8.25% | +0.08% | -8.49% | -10.17% | +0.251 | +0.267 | -0.01095 | -0.01197 |
| flux2-T-after-U | flux2 | +0.35% | -0.64% | -0.90% | +0.43% | -0.15% | -0.32% | -0.67% | +0.015 | +0.017 | -0.00004 | -0.00016 |

At 2× on severe H3 noise, T alone gives −44.67% and U alone gives −26.64%.
Together they give −51.47%, with a +3.62% clean cost and a +14.94% JPEG
cost. U adds little on the FLUX.2 noise case and increases JPEG patch FID
17.78% even after T. Put most of the native-noise training into T and limit
additional exposure at U.

All one-call native 1.x and Steppe 2.0 public controls are now available
for 2× and 4× on H3, FLUX.2 and Wan, including the small 20M route. A
scratch 24-step continuation now matches the source draws, initial weights
and update buckets for T-only, U-only and stopped feedback. The first
attempt to detach the translator had been rejected by preflight, before
timed training. Keep the same AdamW clock by assigning zeros to that
gradient when feedback is stopped.

Next check HFF replay, the effect of distilling the detail control and
recursive examples with transparent layers. In one arm rebalance the mild
restoration mixture within each source.

### Direction change · 2026-12-25 01:06 UTC

After viewing the city comparison, the user requested further work on
recursive enlargement with resistance to translator and self-generated
errors. End new translator runs. Two pending scratch capacity tests for
four-call translators were canceled before starting. Keep all existing
translator results as controls and possible optional weights. Round 13
already optimizes only U. The delayed comparison of independent and joint
translator continuations is superseded.

From round 14 the primary comparison is a released translator and released
upscaler versus exactly the same translator and a new upscaler. Keep the
fixed Axis 2× and 4× benchmark. Add progressively halved 128² and 64² views
of the same scenes to test actual third and fourth steps. Separately track
the stability of repeated virtual crops with a high-resolution input.

## Round 13 · keeping transparency and the detail control, 2026-12-25

Each student starts from released U100. Use the 0096 phase loss,
source weights, multiscale targets and online perturbations. 0112 moves
12% of all updates from single-pass RGB to manual HFF based on the
target. 0113 raises this to 25%. 0114 and 0115 ask the enabled HFF
prediction to differ from null by the same amount as the release
model under identical noise. The loss is L1 in normalized residual
coordinates with a weight of .2 or .6. 0116 jitters these labels by
up to .2. See [the response loss](response_v15.py).

0117 uses RGBA batches on 17.5% of its 20% recursive steps. 0118
restores encoded opaque alpha between its two RGB steps. 0119 adds
cycled, drifted and relayed H3 samples and a smaller number of relayed
FLUX.2 and Wan samples. All are alternatives to 0112.

Axis 192 against the matching 2.0 release, one-call H3, FLUX.2 and Wan
translators fixed, one-step U100, High decoder, null HFF, guidance 1 and
standard CUDA draws. Patch FID ratios are averaged geometrically. Ay
direct is shown separately. 0114 failed the graph check twice on the
gradient norm at zero LR. The unchanged smoke and training jobs passed
on retry before timing. The first launcher exited before the retry
completed. The missing follow-up measurements were run after it passed.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0112 | 0096 | Replay labeled HFF | -6.5% | -12.5% | -9.6% | -5.0% | -10.8% | +0.28 | -0.0120 | 132.2 | 13.5 |
| 0113 | 0112 | 25% HFF replay | -5.9% | -12.2% | -9.1% | -4.7% | -10.2% | +0.30 | -0.0117 | 131.9 | 13.4 |
| 0114 | 0112 | Distill HFF response | -6.4% | -12.8% | -9.6% | -5.0% | -11.1% | +0.28 | -0.0121 | 128.2 | 13.6 |
| 0115 | 0114 | Stronger response loss | -5.5% | -12.0% | -8.8% | -3.9% | -10.1% | +0.28 | -0.0114 | 127.1 | 13.4 |
| 0116 | 0114 | Jitter HFF labels | -6.4% | -12.8% | -9.7% | -4.5% | -10.9% | +0.28 | -0.0120 | 129.1 | 13.7 |
| 0117 | 0112 | Recursive alpha examples | -7.0% | -13.7% | -10.4% | -5.7% | -12.0% | +0.29 | -0.0130 | 128.4 | 13.5 |
| 0118 | 0112 | Restore opaque channel between passes | -6.5% | -12.5% | -9.6% | -5.2% | -10.8% | +0.28 | -0.0119 | 129.6 | 13.4 |
| 0119 | 0112 | Source-balanced restoration mix | -6.0% | -12.4% | -9.2% | -3.9% | -10.1% | +0.32 | -0.0115 | 135.9 | 13.7 |

0096 with no HFF replay reached −7.36% and −14.53%. Ordinary label
replay in 0112 costs 2.03 points at 4×. 0117 narrows that cost to .85
points and lowers mean LPIPS slightly. For the secondary comparison only,
use frozen T0029, T0025 and T0038 in place of release, keeping the same
stock denominators.

| U | 2× | 4× | Both | h3image | flux2 | wan21 | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | -13.97% | -16.63% | -15.31% | -20.12% | -9.49% | -15.99% | +0.606 | -0.02005 |
| 0070 | -16.32% | -24.38% | -20.45% | -23.70% | -15.12% | -22.27% | +0.945 | -0.02555 |
| 0096 | -16.44% | -24.43% | -20.54% | -23.89% | -15.31% | -22.15% | +0.950 | -0.02572 |
| 0112 | -16.13% | -23.03% | -19.66% | -22.83% | -14.39% | -21.49% | +0.927 | -0.02510 |
| 0113 | -15.89% | -22.81% | -19.43% | -23.10% | -13.61% | -21.25% | +0.941 | -0.02503 |
| 0114 | -16.02% | -23.05% | -19.61% | -22.99% | -14.29% | -21.30% | +0.925 | -0.02494 |
| 0115 | -15.33% | -22.52% | -19.00% | -22.72% | -13.49% | -20.51% | +0.923 | -0.02432 |
| 0116 | -16.01% | -23.06% | -19.62% | -23.20% | -14.16% | -21.20% | +0.920 | -0.02488 |
| 0117 | -16.53% | -24.07% | -20.39% | -23.64% | -15.16% | -22.12% | +0.935 | -0.02604 |
| 0118 | -16.21% | -23.13% | -19.75% | -22.89% | -14.43% | -21.66% | +0.928 | -0.02502 |
| 0119 | -15.37% | -22.84% | -19.19% | -22.70% | -13.51% | -21.07% | +0.955 | -0.02472 |

Manual HFF tests use 32 equally spaced Axis indices and the public CPU
sampler at 2× on direct Ay, H3 and FLUX.2. The response is mean measured
HFF at requested .90 minus .25. Monotonicity is the minimum across routes
at .25, .55, .80, .90. Guidance is the additional mean change at .90 from
guidance 1 to 1.6. Alpha tests use 256 held-out transparent Prism layers,
averaging direct Ay, Ming and Qwen. At 4× report edge MAE and mean composite
PSNR over black and white. The first row uses all released weights. Other
rows use the fixed tuned translators above and T0046, T0047 for alpha.
Compare among those rows for the upscaler effect.

| U | HFF Ay | HFF H3 | HFF FLUX.2 | Minimum monotone | Guidance | 2× α MAE | 4× α MAE | 4× edge MAE | 4× dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 0.263 | 0.283 | 0.277 | 100.0% | 0.040 | 0.003010 | 0.007725 | 0.12283 | 27.808 |
| 0096 | 0.141 | 0.134 | 0.124 | 100.0% | 0.027 | 0.002448 | 0.006169 | 0.10037 | 29.463 |
| 0112 | 0.121 | 0.109 | 0.102 | 100.0% | 0.020 | 0.002440 | 0.006150 | 0.09998 | 29.453 |
| 0113 | 0.137 | 0.125 | 0.119 | 100.0% | 0.016 | 0.002444 | 0.006165 | 0.10027 | 29.465 |
| 0114 | 0.169 | 0.156 | 0.150 | 100.0% | 0.026 | 0.002441 | 0.006152 | 0.10004 | 29.449 |
| 0115 | 0.192 | 0.177 | 0.174 | 100.0% | 0.029 | 0.002442 | 0.006152 | 0.10006 | 29.432 |
| 0116 | 0.144 | 0.132 | 0.125 | 100.0% | 0.021 | 0.002444 | 0.006145 | 0.10000 | 29.463 |
| 0117 | 0.128 | 0.121 | 0.110 | 100.0% | 0.018 | 0.002452 | 0.006018 | 0.09832 | 29.519 |
| 0118 | 0.121 | 0.110 | 0.103 | 100.0% | 0.019 | 0.002439 | 0.006153 | 0.10003 | 29.446 |
| 0119 | 0.133 | 0.120 | 0.115 | 100.0% | 0.020 | 0.002442 | 0.006157 | 0.10013 | 29.436 |

Restoring the opaque channel has little effect. Preserving detail response
through distillation works better than target HFF labels alone. 0115 has
the widest range of the tuned models here but costs 1.58 points of
combined patch FID relative to 0117. The already-trained HFF projection
is bypassed for null input. Try calibrating only that branch after the
main training and check that the other tensors stay identical.

The source-balanced restoration mixture 0119 compared with 0112 on
Axis 192 uses the same tuned translators and both 2× and 4×. Adjusted
changes divide the damaged ratio by the clean ratio.

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H3 | h3image | +0.17% | -2.01% | -5.47% | +0.97% | -0.82% | -1.86% | -2.03% | +0.167 | +0.125 | -0.00585 | -0.00578 |
| FLUX.2 | flux2 | +1.03% | +1.01% | +0.73% | +6.94% | -0.64% | +1.97% | +0.93% | +0.025 | +0.011 | +0.00087 | +0.00002 |

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 119 | flux2, h3image | +0.60% | -0.51% | -2.42% | +3.91% | -0.73% | +0.04% | -0.56% | +0.096 | +0.068 | -0.00249 | -0.00288 |

There is little average benefit. Recheck with released translators.
Transfer 0070 and 0117 to 500M and 20M, measuring the original and
the lower rate plus separate feature statistics for each pass. The
main comparison now keeps the released translator fixed.

### Additional check · the city after four passes

Use Axis v1 image 0720 at 1024², native FLUX.2 mean, then four one-step
enlargements in latent space with the public loader. Keep up to 2048 pixels
of input context before each pass. Decode the inner region up to 2048,
retaining the center 1024². Native uses 1.x U200 and the small decoder.
All other rows use frozen Ay High, one-call T seed 917, null HFF, guidance 1,
CPU noise seeds 720, 100720, 200720 and 300720. Stock = 2.0 U100.
The three up rows have the released T, with byte-identical 1× predictions.
Joint uses T0083 (peer EMA for FLUX.2) and U0083. Pilot500 uses T0025
and U0037. Seed adds 73000 to all four enlargement draws. Small limits
the retained input to 1024. See [the renderer](../../scripts/analysis/ar13_recursive/zoom.py).

RGB RMS in byte values after area averaging to the original central
crop. At 16× this is 64². Bias reports output minus original. Clipping
is the fraction of channel values at the limits.

| Path | 1× | 2× | 4× | 8× | 16× | Bias R/G/B at 16× | Clipped at 16× |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 6.18 | 8.51 | 13.65 | 19.43 | 29.98 | +39.21 / +0.06 / +3.56 | 12.24% |
| stock | 7.02 | 10.66 | 13.26 | 15.29 | 17.29 | +0.16 / -0.37 / +0.07 | 1.81% |
| up70 | 7.02 | 10.23 | 12.56 | 14.69 | 16.75 | -2.32 / -0.41 / +0.22 | 0.29% |
| up87 | 7.02 | 10.18 | 12.47 | 14.56 | 16.45 | -1.84 / +0.37 / -0.14 | 0.42% |
| up83 | 7.02 | 10.21 | 12.50 | 14.65 | 16.53 | -2.22 / -0.08 / -0.99 | 0.38% |
| joint | 6.35 | 9.32 | 11.30 | 13.10 | 14.42 | -2.11 / +0.13 / -0.66 | 0.33% |
| stock20 | 7.02 | 11.10 | 13.91 | 16.44 | 19.13 | +2.21 / -1.93 / -1.80 | 1.51% |
| stock500 | 7.02 | 10.46 | 12.89 | 14.90 | 16.73 | +0.36 / -0.05 / +0.45 | 1.85% |
| pilot500 | 6.37 | 9.04 | 10.88 | 12.52 | 13.87 | -2.70 / -2.61 / -3.09 | 0.16% |
| nativeSeed | 6.18 | 8.60 | 13.92 | 19.58 | 29.66 | +38.86 / +1.34 / +2.80 | 12.15% |
| stockSeed | 7.02 | 10.68 | 13.30 | 15.46 | 17.35 | +0.43 / -0.67 / -0.32 | 1.64% |
| jointSeed | 6.35 | 9.34 | 11.28 | 13.04 | 14.38 | -1.95 / -0.16 / -0.95 | 0.44% |
| nativeSmall | 6.18 | 8.51 | 14.42 | 21.40 | 32.41 | +39.63 / -0.10 / +3.56 | 12.56% |
| stockSmall | 7.02 | 10.66 | 13.26 | 15.29 | 17.22 | +0.04 / -0.56 / +0.21 | 1.92% |
| jointSmall | 6.35 | 9.32 | 11.32 | 13.15 | 14.48 | -2.23 / -0.07 / -0.43 | 0.36% |

Holding the translator fixed and replacing U100 with 0083 removes most
clipping and cuts 16× drift by .76. Exchanging the translator with that
U fixed cuts it by another 2.11. The joint and 500M pilots keep the window
rows more regular than their controls. Both show grain and imperfect
edges. There is no reference for new detail. The 1.x red shift and the
ordering of 1.x, 2.0 and 0083 survive the alternate noise and crop checks.
Do not select a checkpoint from a single image.

A separate [depth test](../../scripts/analysis/ar13_recursive/depth.py)
starts from successively halved 128² and 64² inputs. Its 4× predictions
matched the frozen research renderer exactly on all eight smoke images
for direct Ay, H3, FLUX.2 and Wan. Eight and sixteen times reach 1024²
at all four inputs. Public FLUX.2 also passed 16× smoke on 1.x and 2.0.

Scratch graph tests for the 0115 objective combined with the RGBA
and restoration mix passed at 22.06 GiB for U100 B2, 23.54 GiB for U500 B1
and 17.69 GiB for U20 B2. Observed times over 24 steps were .226, .244
and .174 seconds per update. All changed only the upscaler.

## Round 14 · transfer between upscaler sizes, 2026-12-25

All eight students start at their own released EMA. Train for 7,200
updates at batch one with 512² output crops. The column named parent
identifies the experimental contrast. Runs 0120 and 0124 use 0070's
schedule with 20% second-pass pairs and a 16-phase RGB loss. Runs 0121
and 0125 use the augmented 0117 recipe with recursive transparency,
manual detail labels and small Ay perturbations. The other arms isolate
a change from 5e−5 to 2e−5, or [independent DINO moments](scale_v19.py)
for the second pass. The 500M arms recompute the decoder in backward.
AyVAE and the precomputed translation inputs are fixed.

Axis v1 first 192, released RF1 on H3, FLUX.2 and Wan, High, null HFF,
guidance 1, seed 917 and common Gaussian starts. Each scale compares
the geometric mean of matched patch FID ratios to the original student
of its own size. Direct Ay is separate. Fidelity changes average the six
translated tests. The training input still uses the earlier fixed EMAs in
the wide cache. Test switching that cache to released inputs in round 15.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0120 | 0070 | 500M clean recipe | -9.5% | -18.9% | -14.4% | -6.5% | -14.1% | +0.30 | -0.0181 | 238.1 | 27.3 |
| 0121 | 0117 | 500M preferred recipe | -9.6% | -18.5% | -14.1% | -6.9% | -14.8% | +0.30 | -0.0186 | 236.5 | 27.5 |
| 0122 | 0121 | 500M base rate | -9.5% | -17.0% | -13.4% | -9.6% | -14.4% | +0.25 | -0.0178 | 226.6 | 26.9 |
| 0123 | 0121 | 500M separate DINO moments for 4× | -9.7% | -19.3% | -14.6% | -7.0% | -15.0% | +0.29 | -0.0185 | 227.9 | 26.6 |

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0124 | 0070 | 20M clean recipe | -10.8% | -17.7% | -14.3% | -12.0% | -19.7% | +0.13 | -0.0050 | 108.5 | 10.8 |
| 0125 | 0117 | 20M preferred recipe | -10.6% | -16.7% | -13.7% | -11.8% | -18.2% | +0.12 | -0.0048 | 107.7 | 11.0 |
| 0126 | 0125 | 20M base rate | -9.0% | -14.4% | -11.7% | -9.9% | -15.6% | +0.09 | -0.0036 | 109.0 | 11.1 |
| 0127 | 0125 | 20M separate DINO moments for 4× | -10.6% | -16.5% | -13.6% | -12.0% | -18.1% | +0.11 | -0.0047 | 113.3 | 11.3 |

The 20M gain on clean data is largest in 0124, with +.127 dB, −.00502
LPIPS and a drop in mean 16-phase RMS from .409 to .204 RGB levels.
The 500M arms give up to 19.3% at 4×. The dedicated feature statistics
in 0123 are close to the pooled baseline, within the earlier inference
seed spread. Keep 0037 as another 500M comparison. It gains 20.4% at
4× on these three sources, with higher grid error (.365 versus .123 in
0123). On direct Ay, 0123 has lower 4× patch FID than 0037 (15.652 versus
16.259). The 2e−5 setting is the weakest on translated 4× in each size.
GPU memory peaked at 22.61 GiB for 500M and 9.26 GiB for 20M.

### How far does second-pass training generalize?

Axis 192, released RF1 on H3 and FLUX.2 only. Same sampler as above.
Halve the same input again to 128² and 64² for the two longer chains.
The final image is 1024² at every scale, so quality is compared down
columns. This is distinct from the 16× virtual zoom on a 1024² source.
“Grid RMS” is the absolute periodic luma error, “Bias” the average absolute
RGB mean shift per image. All averages below are over eight tests per row.

**500M**

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.135 | 1.388 |
| 120 | -9.04% | -17.64% | -23.75% | -23.86% | -18.79% | +0.239 | -0.03733 | 0.143 | 1.484 |
| 121 | -9.17% | -17.33% | -21.80% | -20.22% | -17.27% | +0.245 | -0.03794 | 0.141 | 1.452 |
| 122 | -9.05% | -15.74% | -19.09% | -17.52% | -15.43% | +0.184 | -0.03438 | 0.151 | 1.451 |
| 123 | -9.31% | -18.28% | -23.44% | -21.78% | -18.38% | +0.230 | -0.03746 | 0.149 | 1.446 |

**100M**

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.187 | 1.365 |
| 70 | -6.64% | -13.42% | -16.91% | -14.15% | -12.86% | +0.278 | -0.02466 | 0.163 | 1.522 |
| 83 | -8.43% | -15.83% | -19.50% | -17.58% | -15.44% | +0.306 | -0.03098 | 0.269 | 1.450 |
| 87 | -8.36% | -14.17% | -16.32% | -13.86% | -13.22% | +0.309 | -0.02811 | 0.223 | 1.446 |
| 96 | -6.89% | -13.59% | -17.17% | -14.97% | -13.24% | +0.284 | -0.02592 | 0.148 | 1.580 |
| 117 | -6.47% | -12.66% | -15.16% | -13.84% | -12.10% | +0.285 | -0.02500 | 0.146 | 1.452 |
| 119 | -5.44% | -11.45% | -15.47% | -12.71% | -11.34% | +0.363 | -0.02168 | 0.138 | 1.463 |

**20M**

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.420 | 1.403 |
| 124 | -10.00% | -16.91% | -20.34% | -18.63% | -16.56% | +0.105 | -0.00778 | 0.219 | 1.557 |
| 125 | -9.90% | -15.86% | -16.83% | -14.85% | -14.40% | +0.124 | -0.00552 | 0.214 | 1.499 |
| 126 | -8.26% | -13.68% | -14.04% | -13.45% | -12.39% | +0.109 | -0.00182 | 0.197 | 1.503 |
| 127 | -9.88% | -15.71% | -16.44% | -14.83% | -14.25% | +0.111 | -0.00507 | 0.211 | 1.492 |

In 0120 and 0124, training stopped at the second pass. On H3 and FLUX.2,
the 16× gain reaches 23.86% and 18.63%. Within 100M, the upscaler
from the earlier pair 0083 works best with released translators at
these longer depths. The combined 2× and 4× comparison remains primary.

A warning comes from the color bias at 16×. With FLUX.2, U0124 reaches
4.54 RGB levels versus 3.35 stock, while the H3 bias falls from 3.06 to
2.46. On the same FLUX.2 frames, coarse RMS at the observation scale
rises from 14.23 to 14.59, despite LPIPS improving by .0124. The median
increase in absolute mean shift is 1.36 levels. At 500M FLUX.2 bias also
rises, from 4.00 to 4.50 with 0120. Test an explicit penalty on local and
global color against observed 8× and 16× targets. Defer judgment on true
1024² input zooms to the separate stability test.

### Additional transfer check

Use the earlier one-call T0029, T0025 and T0038 in place of the released
translators, with the same references and settings. These values measure
the entire change to the pair. The stock U row isolates the translator
change. Source columns mix both scales.

**500M**

| U | 2× | 4× | Both | h3image | flux2 | wan21 | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | -15.16% | -19.23% | -17.22% | -21.08% | -11.63% | -18.66% | +0.563 | -0.02188 |
| 0036 | -19.18% | -23.87% | -21.56% | -23.72% | -17.26% | -23.55% | +0.903 | -0.03003 |
| 0037 | -17.83% | -24.43% | -21.20% | -23.86% | -16.69% | -22.85% | +0.894 | -0.02901 |
| 0120 | -18.41% | -27.19% | -22.92% | -25.19% | -18.54% | -24.87% | +0.976 | -0.02962 |
| 0121 | -18.66% | -27.93% | -23.43% | -25.53% | -19.47% | -25.15% | +0.969 | -0.03074 |
| 0122 | -19.32% | -27.28% | -23.40% | -25.14% | -19.47% | -25.46% | +0.937 | -0.03151 |
| 0123 | -19.02% | -28.25% | -23.77% | -25.78% | -19.76% | -25.63% | +0.961 | -0.03077 |

**20M**

| U | 2× | 4× | Both | h3image | flux2 | wan21 | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | -10.93% | -12.68% | -11.81% | -16.03% | -7.17% | -12.01% | +0.470 | -0.01362 |
| 0032 | -16.55% | -21.65% | -19.14% | -21.58% | -15.75% | -19.98% | +0.600 | -0.01558 |
| 0033 | -14.28% | -21.89% | -18.18% | -21.41% | -13.71% | -19.23% | +0.600 | -0.01508 |
| 0124 | -19.01% | -26.65% | -22.93% | -25.41% | -19.04% | -24.19% | +0.681 | -0.01674 |
| 0125 | -19.19% | -26.09% | -22.72% | -25.04% | -19.04% | -23.95% | +0.675 | -0.01700 |
| 0126 | -16.96% | -23.86% | -20.48% | -23.39% | -16.41% | -21.49% | +0.640 | -0.01630 |
| 0127 | -19.46% | -26.02% | -22.81% | -25.03% | -19.21% | -24.07% | +0.669 | -0.01702 |

Using T0029, T0025 and T0038 together with U0123 cuts 4× patch FID by
28.25% compared with the complete released pair. With U0124 the change
is 26.65%. Compare with the released translator results above to separate
the two interventions. Training on the tuned inputs changes their relative
ranking. Re-evaluate the same upscaler with multiple translators.

### Controls and preparation

The [full Axis restoration follow-up](../../reports/ayvae/recursive_components.md#2026-12-25-update--full-confirmation-of-translator-restoration)
confirms the H3 trade-off at 2×. Use the released U100 and compare
T0088 to T0029 or T0092 to T0025 at otherwise identical settings.
The damaged aggregate is a geometric mean over four defects and
the adjusted change divides that ratio by the clean ratio.

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 88 | h3image | +3.15% | -3.97% | -50.70% | +8.65% | -1.62% | -15.66% | -18.23% | +0.645 | +0.653 | -0.02905 | -0.02999 |
| 92 | flux2 | +0.71% | -2.82% | -2.56% | -1.06% | +0.26% | -1.55% | -2.25% | +0.021 | +0.032 | +0.00002 | -0.00034 |

Archived the earlier 22 translator exports and 22 original EMAs separately.
All remote bytes matched their SHA-256 digests and a second clean restore
passed the strict release check. Only upscalers train in the new studies.
The released one-call caches pass the input and translator checks on
100 arrays (197,632 input rows) and 12 smaller-view arrays (168,894 rows).
These counts include repeated views of the same screened images.

Next, hold the 0117 recipe constant on U100 and replace the tuned inputs
with released translations. Compare both sets together and then stress
the upscaler with actual errors from fixed translations or prior predictions.
Use the resulting evidence before extending the training depth.

### Capacity and sampler checks

All eight graph trials passed 24 steps and frozen-model verification.
For the third- and fourth-pass supervision with separate moments, 500M
at batch one used 22.62 GiB and .220 seconds per update. With batch
two, 100M used 21.89 GiB and .213 seconds and 20M used 17.68 GiB and
.177 seconds. Differentiating through the penultimate step in the 100M
test passed at 12.07 GiB with batch one. A 100M run with the earlier
released upscaler providing some intermediate results fit in 12.25 GiB.
Both HFF-only pilots passed their graph checks with a frozen backbone.

The [stage exchange check](../../scripts/analysis/ar13_recursive/handoff.py)
matched the public sampler exactly for both pure endpoints on the H3 4×
and FLUX.2 16× pilot inputs. The public mixed schedules passed shape
and finiteness checks. Both full-size alpha translation inputs also pass
the digest check (4,096 rows over the two views).

## Round 15 · which input errors belong in training, 2026-12-25

The 100M one-step Ay students all start from the same released weights.
The parent column marks the comparison. Each sees 7,200 updates of one
512² crop in the same bucket order (`f603a7e98`). The seed is 27891, peak
rate 5e−5. Of these, 1,450 steps train the second doubling, 854 use HFF
replay and 885 use transparent layers across the two scales. Peak memory
ranges from 12.06 to 12.25 GiB. The frozen encoder, High decoder, all
translators, and the released previous-pass model in 0135 stay fixed.

0128 substitutes released translator outputs for the earlier tuned inputs
in 0117. 0129 mixes both equally. 0130 replaces 267 clean draws with
111 H3 native cycles, 125 previous-upscale relays across H3, FLUX.2 and Wan,
and 31 H3 projection residuals. [0131–0134](residual_v20.py) exaggerate a
measured error in the first 32 channels before the terminal enlargement.
Subtract the clean Ay mean from the result of translation or the previous
upscale in calibrated units. Add back up to 55% of the difference, uniformly
on half the draws, capped at .8 standard deviations per channel. 0134 uses
a 3×3 mean filter and a maximum factor of .9. 0135 uses the released
upscaler for 35% of the intermediate opaque predictions. All inference
paths retain just one upscaler applied repeatedly.

Axis v1 first 192, released RF1 translators for H3, FLUX.2 and Wan.
One or two calls of the same U100 EMA, frozen High, null HFF, guidance 1,
seed 917. Direct Ay is separate. Changes are the geometric means of the
matched patch FID ratios to the original 2.0 upscaler. Δ PSNR and Δ LPIPS
average over the six translated comparisons.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0128 | 0117 | Released translator inputs | -8.8% | -18.2% | -13.6% | +0.3% | -8.4% | +0.53 | -0.0156 | 132.4 | 13.8 |
| 0129 | 0128 | Equal released and tuned mixture | -8.4% | -17.1% | -12.8% | -2.0% | -10.9% | +0.49 | -0.0153 | 131.9 | 13.7 |
| 0130 | 0128 | Source-balanced restoration | -8.0% | -17.6% | -12.9% | +2.1% | -6.3% | +0.54 | -0.0149 | 127.9 | 13.5 |
| 0131 | 0128 | Amplify translation error | -7.5% | -17.7% | -12.8% | +4.1% | -6.0% | +0.52 | -0.0151 | 127.3 | 13.3 |
| 0132 | 0128 | Amplify previous-pass error | -8.3% | -18.3% | -13.4% | +1.7% | -7.5% | +0.53 | -0.0156 | 128.9 | 13.6 |
| 0133 | 0131 | Amplify both sources of error | -7.2% | -17.4% | -12.5% | +4.1% | -6.3% | +0.52 | -0.0152 | 127.9 | 13.5 |
| 0134 | 0133 | Amplify smooth errors only | -8.1% | -17.5% | -12.9% | +2.2% | -7.0% | +0.52 | -0.0153 | 130.0 | 13.6 |
| 0135 | 0128 | 35% released first pass | -8.1% | -17.4% | -12.9% | +1.7% | -6.8% | +0.54 | -0.0149 | 135.4 | 14.0 |

0128 gains 10.92% / 20.46% at 2× / 4× for H3 and 11.08% / 20.74%
for Wan. For FLUX.2 the gains are 4.19% / 13.12% compared with
6.81% / 13.09% for 0117. On direct Ay at 2× the move to released
translations gives up nearly all of 0117's gain. Treat the .12-point
difference between 0128 and 0132 at 4× as a tie.

### Four doublings from a 64² observation

Axis 192 on H3 and FLUX.2, released RF1. At 8× and 16×, start at
128² and 64², respectively. The endpoint is always the known 1024² image.
Mean grid RMS and color bias are in RGB levels, averaged across all
four depths. These tests are distinct from a zoom into a 1024² image.

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.187 | 1.365 |
| 117 | -6.47% | -12.66% | -15.16% | -13.84% | -12.10% | +0.285 | -0.02500 | 0.146 | 1.452 |
| 128 | -7.62% | -16.87% | -22.73% | -26.46% | -18.72% | +0.537 | -0.03272 | 0.134 | 1.524 |
| 129 | -7.47% | -15.90% | -20.77% | -20.72% | -16.39% | +0.520 | -0.02839 | 0.146 | 1.484 |
| 130 | -7.02% | -16.46% | -23.85% | -28.70% | -19.41% | +0.577 | -0.03185 | 0.130 | 1.506 |
| 131 | -6.31% | -16.43% | -23.05% | -27.41% | -18.68% | +0.521 | -0.03249 | 0.128 | 1.510 |
| 132 | -7.06% | -16.98% | -23.67% | -28.09% | -19.33% | +0.542 | -0.03337 | 0.118 | 1.532 |
| 133 | -5.97% | -16.19% | -22.79% | -27.22% | -18.42% | +0.511 | -0.03270 | 0.118 | 1.522 |
| 134 | -6.96% | -16.35% | -22.96% | -26.57% | -18.54% | +0.527 | -0.03324 | 0.124 | 1.539 |
| 135 | -6.87% | -16.07% | -22.40% | -26.85% | -18.39% | +0.557 | -0.03347 | 0.137 | 1.531 |

The real released inputs close a large part of the gap at depth.
On H3, 0117 / 0128 improve 16× by 8.76% / 22.38%. On FLUX.2 they
improve 18.64% / 30.33%. Replaying damaged examples reaches 28.70%
on the pair. Exaggerating the prior error in 0132 reaches 28.09% with
lower grid RMS, while direct Ay at 2× and 4× worsens against 0128.
Watch the average color bias, which remains higher than stock.

### Does this transfer to other errors?

The following table uses the fixed **released** H3 and FLUX.2 translators
on Axis 192. Each entry compares with the released student seeing the
same corruption. Pool 2× and 4× equally. The extra changes divide out
the clean ratio or subtract the clean difference. Relay starts with an
earlier enlargement followed by an RGB round trip.

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 117 | flux2, h3image | -9.62% | -7.32% | -5.92% | -6.72% | -6.93% | -6.72% | +3.20% | +0.218 | -0.071 | -0.01011 | +0.00205 |
| 128 | flux2, h3image | -12.37% | -10.38% | -10.71% | -8.20% | -13.40% | -10.69% | +1.91% | +0.409 | -0.105 | -0.01389 | +0.00090 |
| 129 | flux2, h3image | -11.79% | -9.54% | -9.33% | -5.99% | -10.72% | -8.91% | +3.26% | +0.374 | -0.106 | -0.01238 | +0.00214 |
| 130 | flux2, h3image | -11.87% | -10.36% | -12.67% | -3.55% | -14.16% | -10.27% | +1.81% | +0.500 | -0.031 | -0.01428 | -0.00007 |
| 131 | flux2, h3image | -11.51% | -10.14% | -10.99% | -5.45% | -14.90% | -10.43% | +1.22% | +0.391 | -0.112 | -0.01455 | -0.00018 |
| 132 | flux2, h3image | -12.16% | -10.58% | -10.96% | -7.81% | -14.65% | -11.03% | +1.28% | +0.408 | -0.106 | -0.01485 | +0.00003 |
| 133 | flux2, h3image | -11.22% | -9.95% | -10.78% | -4.36% | -14.54% | -9.98% | +1.40% | +0.385 | -0.112 | -0.01414 | +0.00031 |
| 134 | flux2, h3image | -11.78% | -10.11% | -11.04% | -6.77% | -13.62% | -10.42% | +1.55% | +0.398 | -0.108 | -0.01542 | -0.00078 |
| 135 | flux2, h3image | -11.59% | -10.10% | -10.90% | -6.74% | -14.67% | -10.65% | +1.07% | +0.415 | -0.108 | -0.01642 | -0.00223 |

Switching from 0117 to 0128 more than doubles the relay improvement
and nearly doubles the severe noise improvement. 0132 ties 0128 overall
on damaged inputs. Compare 0130 directly with 0128 by source. At severe
noise it improves H3 by 5.40% but costs 1.14% on FLUX.2. For JPEG it
costs 3.71% and 6.44% respectively. Preserve a clean control. The highest
LPIPS improvement averaged across damage comes from 0135, which also
uses intermediate predictions from another upscaler during training.

A second test uses **fixed tuned** RF1 inputs 0029, 0025 and 0038, still
relative to the complete released pair. The three source columns combine
2× and 4×, with PSNR and LPIPS averaged across those six measurements.

| U | 2× | 4× | Both | h3image | flux2 | wan21 | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0117 | -16.53% | -24.07% | -20.39% | -23.64% | -15.16% | -22.12% | +0.935 | -0.02604 |
| 0128 | -9.46% | -17.12% | -13.38% | -18.29% | -7.00% | -14.46% | +0.979 | -0.02309 |
| 0129 | -14.72% | -23.37% | -19.16% | -23.46% | -12.72% | -20.91% | +0.984 | -0.02616 |
| 0130 | -9.05% | -17.28% | -13.26% | -18.95% | -5.94% | -14.41% | +0.969 | -0.02237 |
| 0131 | -8.94% | -16.70% | -12.91% | -19.06% | -4.25% | -14.76% | +0.958 | -0.02322 |
| 0132 | -8.90% | -17.08% | -13.09% | -18.67% | -5.65% | -14.44% | +0.959 | -0.02304 |
| 0133 | -8.76% | -17.00% | -12.98% | -19.17% | -4.35% | -14.77% | +0.953 | -0.02325 |
| 0134 | -8.62% | -16.67% | -12.74% | -17.99% | -6.28% | -13.54% | +0.978 | -0.02230 |
| 0135 | -9.06% | -16.81% | -13.02% | -18.27% | -6.30% | -14.08% | +0.985 | -0.02288 |

Changing the input distribution is material in both directions.
0128 on these alternate weights loses seven points against 0117 on the
combined measure. Mixing in both input families preserves most of the
gain with either set but loses some 16× performance on released inputs.
Keep 0128 as the matched reference for the new study of third and
fourth steps. Include four-call released translators in transfer tests.

### Reproducibility

Graph trials for [paired transfer and drift](feedback_v23.py) and
[RGB color control](chroma_v24.py) passed their 24-update checks with
12.26 and 12.07 GiB respectively at 100M batch one. The ledger validates
136 completed experiments, 2,389 research endpoints, 315 controls and
51 public replays. Every scored endpoint has a control.

Verifying the translator archive allowed us to remove 27 GiB of derived
1024² standalone means for nine sources. The metadata and all upscaler
training inputs remain. Regenerate the means with the 6,144-row
`recursive_high.py` command in the [pipeline](../../docs/pipelines/ayvae.md).

### Four-pass controls and real detail

Each virtual zoom in [the public check](../../scripts/analysis/ar13_recursive/zoom_panel.py)
begins with a 1024² photo or an untouched generated latent. Use 32 Axis photos
and 16 generated scenes per encoder. Use released Steppe 2.0 T1, 100M and High
or Steppe 1.x 200M in FLUX.2 with its small decoder, including H3 → FLUX.2
for the 1.x H3 route. Null HFF, guidance 1, CPU noise, translation seed 917
and the same four stage seeds per image. The generated reference is its
native decode, the photo reference the original RGB. Keep a 2048² context
before each pass and score only the inner 1024² after enlargement. Median
measurements at 16× use byte levels. Input RMS compares the crop, area
reduced, with the corresponding 64² input region. After 1× uses the first
decoded latent as reference. Last step uses the preceding zoom. Detail is
the RMS residual from a 3×3 mean. None measures the truth of new detail.

| Source | Images | Model | Input RMS | p90 | After 1× | Last step | Bias | Detail | Clipped | Lower |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | axis | Stock 2.0 · 100M | 4.22 | 14.75 | 3.11 | 1.72 | 1.02 | 1.45 | 0.00% | — |
| FLUX.2 | axis | Native 1.x · 200M | 19.32 | 30.30 | 18.72 | 6.09 | 15.53 | 1.47 | 2.93% | — |
| FLUX.2 | generated | Stock 2.0 · 100M | 4.30 | 5.33 | 3.06 | 1.44 | 1.39 | 1.06 | 0.08% | — |
| FLUX.2 | generated | Native 1.x · 200M | 18.17 | 28.61 | 18.20 | 3.81 | 12.94 | 0.94 | 22.79% | — |
| MiniMax H3 | axis | Stock 2.0 · 100M | 6.93 | 30.04 | 3.18 | 1.36 | 0.64 | 1.19 | 0.01% | — |
| MiniMax H3 | axis | Native 1.x · 200M | 22.38 | 40.32 | 19.38 | 6.34 | 15.00 | 1.01 | 1.91% | — |
| MiniMax H3 | generated | Stock 2.0 · 100M | 9.61 | 26.76 | 5.70 | 1.56 | 1.48 | 1.16 | 0.13% | — |
| MiniMax H3 | generated | Native 1.x · 200M | 18.95 | 34.65 | 17.50 | 3.79 | 14.05 | 0.46 | 18.10% | — |

In the FLUX.2 1.x chain, median absolute channel bias across generated
scenes is .46, .43, 6.58, 11.38, 12.94 levels at 1× through 16×. In 2.0
the corresponding sequence is .45, .48, .78, 1.04, 1.39. The 1.x H3
chain also shifts strongly after the second step. In the generated
canopy scene this is visible as oversaturation. The comparison changes
the entire route. To attribute gains to the new student, compare to
released 2.0 at fixed size. The 17-scene viewer passes navigation,
crop alignment, deep link, image load and layout checks using VS Code
Live Server at 1320 and 390 px.

[Recreate the original crop](../../scripts/data/recursive_detail.py) at
2048² from the same 4klsdb image. Retain only 512 existing training
frames whose crops have sufficient measured resolution and the first
256 eligible held-out frames. Reproducing the original 1024² target
had to match every byte before admitting each row. The 2× projection
of the larger target deviates by .1420 / .1437 levels on average and at
most one level on either split. There are no shared payload hashes.
The new view uses the same original posterior means. The standard
Axis and 4klsdb comparisons stay unchanged. Use the larger test after
selection to separate plausible synthesis from registered detail.

The broader cache uses 98,304 released translations over 18 arrays,
verified against the original encoder inputs, model digests and order.

## Round 16 · learning from third and fourth passes, 2026-12-25

Start each arm from released Steppe-AyVAE 100M, a single rectified-flow
call. Keep the [0128 schedule](runs/run_0128.py), seed and 7,200 updates
at batch one. Change only the listed recipe term. The principal screen
uses Axis v1 192 at 1024². Report EMA relative to the released student,
holding H3, FLUX.2 and Wan translation at the released one-call weights.
Use the frozen High decoder, guidance 1 and null HFF. Translation seed
917, enlargement noise by image index with a 100,000 offset per further
call. Combine patch FID ratios geometrically and fidelity changes
arithmetically. Ay columns are separate. Time is the mean batch-one
inference across the translated routes, excluding native encoding.

[Longer rollouts](deep_v21.py) start from real 128² or 64² observations
of the original 1024² training view. Predict each intermediate frame
with the current student and fresh noise. Apply the same loss to a 512²
crop after the final pass. 0137 takes six percentage points from 4×
training for 8×. 0138 uses four for 8× and two for 16×. 0140 moves an
additional six points from single-pass updates. Keep the sampling mass
for RGBA supervision fixed. 0141 allows gradients in the penultimate
pass. 0142 multiplies pixel loss by .35 and feature loss by .7 at 8×
and 16×. [0143](chroma_v24.py) adds a .2 weight on the absolute mean
RGB error for 64² regions and whole crops. Runs 0138, 0139, 0141, 0142
and 0143 have identical bucket order. Peak memory is 12.06–12.07 GiB.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0128 | 0117 | Released translator inputs | -8.8% | -18.2% | -13.6% | +0.3% | -8.4% | +0.53 | -0.0156 | 132.4 | 13.8 |
| 0136 | 0128 | Split DINO at first reuse | -8.9% | -18.2% | -13.7% | -0.0% | -8.3% | +0.52 | -0.0157 | 132.9 | 13.8 |
| 0137 | 0128 | 6% observed 8× | -8.5% | -18.4% | -13.6% | +0.8% | -8.6% | +0.53 | -0.0156 | 131.8 | 13.7 |
| 0138 | 0137 | Split third pass across 8× and 16× | -8.6% | -18.0% | -13.4% | +0.5% | -8.2% | +0.53 | -0.0156 | 128.0 | 13.5 |
| 0139 | 0138 | Separate moments at each depth | -8.7% | -17.9% | -13.4% | +0.1% | -8.5% | +0.53 | -0.0157 | 127.6 | 13.3 |
| 0140 | 0138 | Doubled deep supervision | -7.5% | -18.1% | -12.9% | +2.1% | -6.7% | +0.56 | -0.0150 | 128.9 | 13.7 |
| 0141 | 0138 | Backpropagate through previous step | -7.8% | -17.2% | -12.6% | +1.9% | -6.5% | +0.54 | -0.0157 | 127.9 | 13.9 |
| 0142 | 0138 | Weaker pixel and feature loss at depth | -8.7% | -17.8% | -13.4% | +0.4% | -8.2% | +0.52 | -0.0157 | 129.5 | 13.7 |
| 0143 | 0138 | Reduce mean and local color error | -8.7% | -17.8% | -13.4% | +0.6% | -8.3% | +0.52 | -0.0156 | 135.4 | 13.9 |

### Depth and input fidelity

On the same three translated sources, measure 8× and 16× separately
from 2× and 4×. The target remains fixed at 1024². Absolute grid RMS
and mean channel bias are in levels out of 255.

| U | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.183 | 1.703 |
| 128 | -24.25% | -27.24% | -25.76% | +0.596 | -0.05354 | 0.152 | 2.001 |
| 136 | -24.10% | -27.46% | -25.80% | +0.575 | -0.05378 | 0.154 | 1.975 |
| 137 | -25.68% | -28.62% | -27.16% | +0.627 | -0.05696 | 0.138 | 1.975 |
| 138 | -25.19% | -28.42% | -26.82% | +0.631 | -0.05789 | 0.148 | 1.984 |
| 139 | -24.80% | -28.28% | -26.56% | +0.601 | -0.05814 | 0.151 | 1.986 |
| 140 | -27.86% | -31.50% | -29.70% | +0.699 | -0.06132 | 0.132 | 1.952 |
| 141 | -26.10% | -30.28% | -28.22% | +0.631 | -0.06648 | 0.154 | 1.980 |
| 142 | -24.49% | -27.95% | -26.24% | +0.577 | -0.05647 | 0.152 | 1.975 |
| 143 | -24.79% | -28.49% | -26.66% | +0.613 | -0.05745 | 0.154 | 1.832 |

The direct Ay input tests behavior without translator errors.

| U | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.175 | 0.479 |
| 128 | -17.46% | -24.73% | -21.18% | +0.718 | -0.04250 | 0.115 | 1.008 |
| 136 | -17.35% | -25.10% | -21.32% | +0.696 | -0.04290 | 0.121 | 1.010 |
| 137 | -18.68% | -26.91% | -22.91% | +0.714 | -0.04554 | 0.110 | 0.991 |
| 138 | -17.41% | -26.45% | -22.06% | +0.726 | -0.04547 | 0.115 | 1.088 |
| 139 | -17.33% | -26.39% | -21.99% | +0.695 | -0.04610 | 0.120 | 1.078 |
| 140 | -17.99% | -28.21% | -23.27% | +0.765 | -0.04649 | 0.105 | 1.191 |
| 141 | -16.73% | -25.51% | -21.24% | +0.671 | -0.05630 | 0.124 | 1.222 |
| 142 | -17.07% | -25.81% | -21.56% | +0.696 | -0.04414 | 0.120 | 1.071 |
| 143 | -17.16% | -26.29% | -21.86% | +0.731 | -0.04493 | 0.122 | 0.795 |

- Giving 0137 only 411 real third-pass examples improves both deeper
  FIDs and preserves the two primary scales. At 4× it ties 0128.
  Dividing the same budget across three and four passes or keeping
  separate running moments by depth offers no convincing gain.
- 0140 saw 582 third and 272 fourth passes. Its 16× translated gain
  grows from 27.24% to 31.50%. Both fidelity measures improve with
  depth. Against 0128 it gives back 1.27 points of 2× gain and keeps
  almost all of the 4× gain. On direct Ay 2× it falls behind stock.
- Gradients in the preceding step give the largest 8× and 16× LPIPS
  gains, but cost 4× patch FID and give less improvement than 0140 at
  depth. A separate color penalty in 0143 reduces 8× and 16× bias vs
  0138 from 1.984 to 1.832 on translated inputs and 1.088 to .795 on
  direct Ay. Both remain above stock. Preserve color as a guardrail.

### Other frozen translators

Use the released **four-call** translators with correction .55 and
shift 1.25. All three 100M upscalers saw only one-call translations in
training. Keep the matched four-call release as the reference.

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.182 | 0.389 |
| 117 | -7.06% | -13.57% | -10.37% | +0.283 | -0.01256 | 0.125 | 0.448 |
| 128 | -8.71% | -17.91% | -13.43% | +0.515 | -0.01505 | 0.099 | 0.559 |
| 130 | -7.81% | -17.21% | -12.63% | +0.531 | -0.01433 | 0.108 | 0.582 |

0128 transfers almost unchanged to four calls (8.71% / 17.91%
compared with 8.79% / 18.18% on RF1). There is no evidence that a
different upscaler is needed for RF4.

Use the earlier tuned one-call translators 0029, 0025 and 0038 as
a separate transfer check. The reference here is the complete released
2.0 pair. Individual source columns combine both scales.

| U | 2× | 4× | Both | h3image | flux2 | wan21 | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0128 | -9.46% | -17.12% | -13.38% | -18.29% | -7.00% | -14.46% | +0.979 | -0.02309 |
| 0136 | -9.53% | -16.92% | -13.30% | -18.12% | -7.08% | -14.35% | +0.967 | -0.02321 |
| 0137 | -9.41% | -17.45% | -13.53% | -18.85% | -6.57% | -14.71% | +0.971 | -0.02287 |
| 0138 | -9.91% | -16.92% | -13.48% | -18.32% | -7.01% | -14.75% | +0.964 | -0.02293 |
| 0139 | -9.89% | -17.00% | -13.52% | -18.30% | -7.10% | -14.77% | +0.950 | -0.02308 |
| 0140 | -8.96% | -16.89% | -13.01% | -18.66% | -5.82% | -14.08% | +1.017 | -0.02230 |
| 0141 | -9.33% | -16.61% | -13.04% | -18.46% | -5.85% | -14.36% | +0.988 | -0.02268 |
| 0142 | -9.85% | -16.90% | -13.45% | -18.31% | -6.96% | -14.69% | +0.944 | -0.02311 |
| 0143 | -9.86% | -16.98% | -13.49% | -18.44% | -6.90% | -14.74% | +0.974 | -0.02313 |

As in round 15, the 2× improvement with either translator family is
smallest for FLUX.2. In the primary release chain 0128, 0137 and 0140
gain 4.19%, 3.66% and 2.66% respectively on FLUX.2 2×. At 16× the
same comparison is 30.33%, 32.60% and 34.00%. Keep both depths of
supervision in contention and check the larger split. The ledger
verifies 144 completed runs, 2,591 research endpoints, 319 controls and
51 public replays. All tested routes have a matched control.

Continue 0140 to test whether stronger 16× training can also keep 2×
quality when given more views. Compare drift control, restoration, a
frozen better path, real 2048² targets and reallocating the HFF budget.
Independently calibrate only the detail control of 0117. Confirm the
key 100M tradeoffs on all 1,000 Axis images before longer training.

### Capacity for larger training

Verified 67,584 additional observations from all eleven released
RF4 translators across 66 training arrays and 1,536 released RF1
observations for the full 1024² inputs of the 2048² supervision pool.
Check order, upstream input digests, model digests and counts with
[the translation audit](../../scripts/data/audit_translations.py).
The 24-step graph checks of [larger views](detail_v25.py) reached
22.64 GiB on 500M B1, 21.93 GiB on 100M B2 and 17.71 GiB on 20M B2.
Public 2048² render, Inception, LPIPS and registered residual checks
passed for all three sizes and the earlier native FLUX.2 path. These
smoke tests were not used for model selection.

The comparison tool can now load the saved registered frames from
[detail.py](../../scripts/analysis/ar13_recursive/detail.py).
The results, full-image comparisons, generated-image gallery and
center zoom all passed the 1320 and 390 px Live Server checks before
the first 2048² benchmark. All ten reference zoom groups now have
48 scenes each.

## Round 17 · preserving detail and correcting drift, 2026-12-25

Continue the 0140 EMA for 4,000 updates, batch one, at 2.3e−5 with a
176-step warmup and .98 EMA every eight updates. The first four
continuations have identical training geometry order (`ed903ecf8`).
All six use the same peak rate, duration in steps and initial weights.
Peak memory is 12.06–12.26 GiB. Axis v1 192, one-call Steppe 2.0 H3,
FLUX.2 and Wan translators, fixed High, null HFF, guidance 1 and seed
917. Noise follows the image-index convention. Report EMA changes
relative to the released U100 at fixed translation. The Ay columns
compare direct inputs separately.

- 0144 repeats the recipe for longer. [0145](feedback_v23.py) decodes
  the input to the last step without gradients and compares against
  the 2× area reduction of the true crop. Penalize new absolute RGB
  errors above .8 times the input error at 2, 8 and 32 input-pixel
  block widths. Use weight .6.
- 0146 replaces 142 clean single-pass observations with 51 noisy H3
  native cycles, 10 H3 projection errors and 81 previous-upscale
  relays shared between H3, FLUX.2 and Wan.
- 0147 also matches the prediction of frozen U0083 on the aligned
  clean observation from an earlier tuned translator or direct Ay,
  with shared upscaler noise. Use .1 normalized L1 in the first 32
  channels on opaque one- and two-step tasks.
- [0148](detail_v25.py) uses the 2048² photo view on 35% of eligible
  photo draws, including 343 single, 83 second, 64 third and 43
  fourth enlargements. It keeps the ordinary 512² output crop.
- 0149 spends the manual HFF replay budget on default single-pass
  supervision, still retaining transparent images at both scales.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0140 | 0138 | Doubled deep supervision | -7.5% | -18.1% | -12.9% | +2.1% | -6.7% | +0.56 | -0.0150 | 128.9 | 13.7 |
| 0144 | 0140 | Continue direct supervision | -6.9% | -17.2% | -12.2% | +3.9% | -5.3% | +0.62 | -0.0153 | 133.0 | 7.7 |
| 0145 | 0144 | Restrain new low-frequency errors | -6.9% | -17.0% | -12.1% | +3.8% | -5.3% | +0.63 | -0.0153 | 131.3 | 7.9 |
| 0146 | 0144 | Replay damaged translations | -6.8% | -17.4% | -12.2% | +3.9% | -5.6% | +0.62 | -0.0153 | 128.2 | 7.5 |
| 0147 | 0146 | Transfer from the cleaner chain | -7.5% | -18.2% | -13.0% | +2.1% | -6.7% | +0.61 | -0.0164 | 127.6 | 7.8 |
| 0148 | 0144 | Real 2048² supervision | -7.6% | -17.7% | -12.8% | +2.6% | -6.2% | +0.58 | -0.0149 | 128.6 | 7.7 |
| 0149 | 0144 | Defer manual HFF to calibration | -7.4% | -17.5% | -12.6% | +2.5% | -5.9% | +0.59 | -0.0149 | 128.2 | 7.6 |

### Deeper zooms

The same Axis 192 prefix with only **H3 and FLUX.2**, changing the
input size to 128² and 64² while retaining the 1024² target.

| U | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.181 | 2.238 |
| 140 | -26.47% | -30.57% | -28.55% | +0.676 | -0.05893 | 0.143 | 2.328 |
| 144 | -27.45% | -32.85% | -30.20% | +0.719 | -0.05875 | 0.148 | 2.296 |
| 145 | -27.23% | -32.48% | -29.90% | +0.743 | -0.05831 | 0.143 | 2.195 |
| 146 | -27.96% | -33.48% | -30.78% | +0.744 | -0.05764 | 0.141 | 2.334 |
| 147 | -27.68% | -31.59% | -29.66% | +0.751 | -0.06108 | 0.257 | 2.342 |
| 148 | -26.95% | -32.21% | -29.63% | +0.638 | -0.05741 | 0.152 | 2.356 |
| 149 | -27.47% | -33.38% | -30.49% | +0.689 | -0.05963 | 0.148 | 2.328 |

Continuing without changes helps at 16× but gives back about .7
points across the two main scales. The drift constraint in 0145
lowers the mean absolute 8× and 16× color bias from 2.296 to 2.195
with similar patch FID. On the six primary tests the bias changes
from .616 to .436, close to the released .402. 0147 improves LPIPS
but its periodic RMS rises from .141 to .257 at depth against 0146 and also rises at 2× and 4×. 0149 improves 16×
by 33.38% over stock without the 2× loss of 0144. Reserve manual HFF
for separate training. The higher-resolution examples recover a
little 2× quality relative to 0144 but lose .04 dB on the six primary
tests. Do not claim an improvement at true 2048² from these scores.

### Transfer and restoration

Using the same H3, FLUX.2 and Wan inputs as the primary screen, change
the translator to the released RF4, keeping .55 correction and 1.25
shift. Compare against its own released chain.

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.182 | 0.389 |
| 140 | -7.35% | -17.54% | -12.59% | +0.551 | -0.01454 | 0.105 | 0.615 |
| 144 | -6.84% | -16.74% | -11.93% | +0.606 | -0.01480 | 0.105 | 0.619 |
| 145 | -6.85% | -16.64% | -11.88% | +0.620 | -0.01486 | 0.103 | 0.423 |
| 146 | -6.70% | -16.92% | -11.96% | +0.606 | -0.01483 | 0.102 | 0.652 |
| 147 | -7.34% | -17.73% | -12.69% | +0.597 | -0.01592 | 0.206 | 0.625 |
| 148 | -7.45% | -17.23% | -12.48% | +0.566 | -0.01440 | 0.099 | 0.555 |
| 149 | -7.28% | -16.99% | -12.27% | +0.579 | -0.01442 | 0.103 | 0.590 |

On the 192-image Axis prefix, hold one-call H3 and FLUX.2 translation
fixed and supply the same damaged native observations to stock and
candidate. Average 2× and 4×, with equal weight per source and defect.
Adjusted change divides out the corresponding clean ratio.

| Change | Sources | Clean | noisy | jpeg | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 140 | flux2, h3image | -11.90% | -10.66% | -12.53% | -11.60% | +0.34% | +0.476 | -0.077 | -0.01850 | -0.00387 |
| 144 | flux2, h3image | -11.19% | -10.41% | -13.22% | -11.82% | -0.71% | +0.474 | -0.133 | -0.02006 | -0.00523 |
| 145 | flux2, h3image | -11.12% | -10.29% | -13.17% | -11.74% | -0.70% | +0.484 | -0.135 | -0.01990 | -0.00505 |
| 146 | flux2, h3image | -11.22% | -11.78% | -12.84% | -12.31% | -1.22% | +0.556 | -0.053 | -0.02321 | -0.00829 |
| 147 | flux2, h3image | -12.00% | -13.01% | -13.13% | -13.07% | -1.21% | +0.536 | -0.064 | -0.02400 | -0.00789 |
| 148 | flux2, h3image | -11.77% | -11.28% | -12.29% | -11.79% | -0.02% | +0.457 | -0.111 | -0.01716 | -0.00284 |
| 149 | flux2, h3image | -11.74% | -11.88% | -13.75% | -12.82% | -1.23% | +0.469 | -0.112 | -0.02011 | -0.00567 |

0149 and 0147 have similar changes on both defects within the
earlier training repeat spread. Replaying a small mix of imperfect
translations in 0146 improves both damaged fidelity scores over 0144
at similar clean patch FID. Its JPEG performance gives back .38
points while severe noise gains 1.37 points. Use a smaller share
in the next long students. Leave out the transfer term because it
amplifies the periodic error.

### Isolate the manual HFF setting

[Recalibrate](calibration_v22.py) just the two linear layer weights
and biases in `conditioning.hff_projection`. Both runs start from the
same 0117 EMA, draw the same 4,000 training samples across 2,000
updates and learn at peak 3e−4. Use one unit start per output for four
predictions on each crop. Match the original student's change in the
first 32 latent channels when enabling a random HFF setting, relative
to each student's own default. 0151 additionally matches the change in
the decoded Immerkaer statistic. Verify the rest of the checkpoint
and all calibration tensors bitwise.

Axis 192, released RF1 and null HFF, same seeds as above. Each pair
of columns gives patch FID and batch-one latency.

| Run | Parent | Change | FLUX.2 2× | ms | H3 4× | ms | Train min | Peak GiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 0117 | 0112 | Uncalibrated reference | 7.52854 | 124.6 | 33.86485 | 132.3 | 13.51 | 12.06 |
| 0150 | 0117 | Latent change | 7.52854 | 124.7 | 33.86485 | 133.1 | 2.92 | 5.42 |
| 0151 | 0150 | Also match decoded change | 7.52854 | 131.5 | 33.86485 | 138.1 | 11.29 | 12.04 |

Each trial matched the 0117 PSNR, LPIPS and patch FID exactly at
both scales. The latency spread with unchanged computation illustrates
the need for repeated timings. The next table uses public CPU draws
and 32 evenly spaced images from Axis 1k with 512² input and 1024²
output. Measure normalized Immerkaer detail. Range subtracts the .25
response from the .90 response. Monotonicity excludes the null setting
and the guidance 1.6 check. All except stock are upscaler-only changes.

| U | Input | Null | .25 | .55 | .80 | .90 | .90 at 1.6 | Range | Monotonic | PSNR null → .90 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock | ay | 0.636 | 0.455 | 0.577 | 0.666 | 0.718 | 0.760 | 0.263 | 100% | 30.50 → 29.99 |
| 0117 | ay | 0.635 | 0.538 | 0.598 | 0.640 | 0.666 | 0.687 | 0.128 | 100% | 30.89 → 30.75 |
| 0150 | ay | 0.635 | 0.469 | 0.590 | 0.658 | 0.707 | 0.753 | 0.238 | 100% | 30.89 → 30.48 |
| 0151 | ay | 0.635 | 0.465 | 0.588 | 0.658 | 0.709 | 0.758 | 0.244 | 100% | 30.89 → 30.46 |
| 0144 | ay | 0.624 | 0.518 | 0.580 | 0.630 | 0.661 | 0.684 | 0.144 | 100% | 31.03 → 30.83 |
| 0149 | ay | 0.628 | 0.531 | 0.591 | 0.637 | 0.667 | 0.690 | 0.136 | 100% | 31.00 → 30.79 |
| Stock | h3image | 0.668 | 0.465 | 0.600 | 0.697 | 0.749 | 0.787 | 0.283 | 100% | 25.62 → 25.46 |
| 0117 | h3image | 0.666 | 0.555 | 0.625 | 0.672 | 0.698 | 0.718 | 0.143 | 100% | 25.80 → 25.75 |
| 0150 | h3image | 0.666 | 0.480 | 0.616 | 0.689 | 0.735 | 0.775 | 0.256 | 100% | 25.80 → 25.65 |
| 0151 | h3image | 0.666 | 0.474 | 0.614 | 0.690 | 0.737 | 0.780 | 0.262 | 100% | 25.80 → 25.64 |
| 0144 | h3image | 0.646 | 0.529 | 0.598 | 0.651 | 0.681 | 0.700 | 0.151 | 100% | 26.05 → 25.98 |
| 0149 | h3image | 0.650 | 0.543 | 0.609 | 0.657 | 0.685 | 0.705 | 0.143 | 100% | 26.04 → 25.96 |
| Stock | flux2 | 0.661 | 0.463 | 0.596 | 0.689 | 0.740 | 0.779 | 0.277 | 100% | 29.49 → 29.10 |
| 0117 | flux2 | 0.656 | 0.553 | 0.618 | 0.660 | 0.685 | 0.706 | 0.132 | 100% | 29.84 → 29.73 |
| 0150 | flux2 | 0.656 | 0.478 | 0.610 | 0.677 | 0.725 | 0.768 | 0.247 | 100% | 29.84 → 29.51 |
| 0151 | flux2 | 0.656 | 0.473 | 0.608 | 0.677 | 0.727 | 0.773 | 0.254 | 100% | 29.84 → 29.50 |
| 0144 | flux2 | 0.640 | 0.529 | 0.596 | 0.646 | 0.676 | 0.697 | 0.146 | 100% | 30.08 → 29.92 |
| 0149 | flux2 | 0.645 | 0.544 | 0.607 | 0.653 | 0.681 | 0.702 | 0.138 | 100% | 30.06 → 29.89 |

The 0117 range is about half of release. 0150 recovers 89–91% of
the original range with no change to null HFF. The RGB term adds
another .006 to .007 but takes 3.86× as long. Removing HFF replay
in 0149 costs .008 of range compared with 0144. Retain 0150 as
the cheaper calibration recipe and test the range again at all
three final sizes before packaging.

### Full Axis confirmation

Use the independent EMAs from rounds 13, 15 and 16 on **Axis v1
1,000** at 1024². Use released RF1 at both 2× and 4×, U100, High,
guidance 1, null HFF and the original seed schedule. All rows change
only U. Absolute patch FID below is from the research renderer.

| U | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× |
|---|---:|---:|---:|---:|
| Stock | 6.2398 | 20.3921 | 2.0355 | 8.9316 |
| 0117 | 5.6459 | 16.3669 | 1.8417 | 6.9274 |
| 0128 | 4.8317 | 12.5469 | 1.9328 | 6.5752 |
| 0137 | 4.8124 | 12.3417 | 1.9152 | 6.4236 |
| 0140 | 4.9052 | 12.0957 | 1.9920 | 6.6357 |

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.165 | 0.527 |
| 117 | -9.52% | -21.10% | -15.51% | +0.261 | -0.01197 | 0.111 | 0.577 |
| 128 | -14.25% | -32.70% | -24.03% | +0.474 | -0.01449 | 0.087 | 0.606 |
| 137 | -14.81% | -34.02% | -25.03% | +0.481 | -0.01438 | 0.086 | 0.603 |
| 140 | -12.29% | -33.62% | -23.69% | +0.497 | -0.01441 | 0.092 | 0.628 |

Paired changes account for all 16 patches of each image. Use
[contrast.py](../../scripts/analysis/ar13_recursive/contrast.py) to
compare candidates directly, with local uncertainty over images. This
does not include training variation or model selection.

| U | Input | Scale | Δ patch FID ± SE | Δ dB | Δ LPIPS | Lower LPIPS |
|---|---|---:|---:|---:|---:|---:|
| stock→137 | h3image | 2× | -1.427 ± 0.086 | +0.337 | -0.00609 | 93.3% |
| stock→137 | h3image | 4× | -8.050 ± 0.323 | +0.476 | -0.02543 | 90.3% |
| stock→137 | flux2 | 2× | -0.120 ± 0.033 | +0.475 | -0.00485 | 90.2% |
| stock→137 | flux2 | 4× | -2.508 ± 0.183 | +0.636 | -0.02113 | 88.6% |
| 117→128 | h3image | 2× | -0.814 ± 0.051 | +0.190 | -0.00206 | 89.9% |
| 117→128 | h3image | 4× | -3.820 ± 0.189 | +0.291 | -0.00726 | 87.3% |
| 117→128 | flux2 | 2× | +0.091 ± 0.021 | +0.125 | +0.00053 | 31.4% |
| 117→128 | flux2 | 4× | -0.352 ± 0.093 | +0.244 | -0.00126 | 60.1% |
| 128→137 | h3image | 2× | -0.019 ± 0.013 | -0.001 | +0.00010 | 46.4% |
| 128→137 | h3image | 4× | -0.205 ± 0.046 | +0.011 | -0.00027 | 57.6% |
| 128→137 | flux2 | 2× | -0.018 ± 0.010 | +0.001 | +0.00004 | 47.1% |
| 128→137 | flux2 | 4× | -0.152 ± 0.037 | +0.019 | +0.00057 | 49.1% |
| 128→140 | h3image | 2× | +0.073 ± 0.013 | +0.003 | +0.00033 | 46.0% |
| 128→140 | h3image | 4× | -0.451 ± 0.074 | +0.034 | -0.00175 | 62.4% |
| 128→140 | flux2 | 2× | +0.059 ± 0.010 | +0.005 | +0.00055 | 34.2% |
| 128→140 | flux2 | 4× | +0.061 ± 0.046 | +0.053 | +0.00119 | 46.4% |

The 192-image screen captured the direction, but understated the size
of the effect on this 1k comparison. 0137 wins the balance between the
two encoders and the two requested scales. Its 4× advantage relative
to 0128 is clear on both. The 2× differences are small. The 0140
allocation helps H3 4× but gives back FLUX.2 and H3 2×. Keep this
allocation as a check on deeper stability. Of the four, 0117 remains
strongest on FLUX.2 2× alone.

### Longer training plan

Use three 500M, three 100M and two 20M one-call models, all initialized
from release. Compare 6% and 12% deep supervision in each size. A
third arm where feasible tests stronger DINO distribution matching
to address the decline in primary scores after continuing 0140. Test
the first, middle and final EMA before choosing a checkpoint. Use a
broader multiscale mixture, including released four-call translator outputs
on the screened training pool, the new
2048² targets, and the original opaque and transparent domains. Keep
the decoder, encoder and translators frozen. Reserve the disjoint
4klsdb validation split for comparison after selection.

### Transition to the long runs

All 152 runs and 2,821 research records through 0151 pass the ledger
with 359 controls. There are 51 completed 1k public routes. Additional
preparation included the four damaged-input controls on H3 and FLUX.2
for the 20M and 500M one-step upscalers. The public sampler test for
[carrying an input variation through four steps](../../scripts/analysis/ar13_recursive/propagation.py)
verified identical views at the intervention between stock and 0117 on
two photos and two generated cases. Compare fully paired subjects
only after model selection.

The final 24-update capacity checks at 12% deep supervision with a
drift penalty and 2048² views use 22.63 GiB at 500M batch one,
21.92 GiB at 100M batch two and 17.70 GiB at 20M batch two. The
500M arm with stronger distribution loss uses 22.63 GiB. These are
short memory checks. All eight longer students then passed the
training and rendering smoke command unchanged.

### Preparation for error attribution and full replays

Freed 19.53 GiB for paired 1k evaluations. These 32 AR12-only
Ay RGB posterior mean shards cover 20,000 images. Matched the
frozen teacher, FP16 shapes and original RGB digests before retiring
the arrays. The last shard uses 501 rows. The originals, all 32 native
metadata files and the teacher remain available. Keep
`outputs/analysis/ar13_recursive/ar12_teacher_reclaimed.json` for the
hashes. Restore with `python -I scripts/data/taiga_targets.py --names photos`,
then repeat with `--verify`. The registered AR13 observations do
not depend on these arrays.

In the earlier 0137 comparison with the released RF1 and 100M
student on Axis 1k, the count of LPIPS regressions above .02 at
2× / 4× was 1 / 19 on H3 and 1 / 28 on FLUX.2. On the most textured
100 ground truths, the average ratio of output gradient to target
gradient at 4× rose from .576 to .704 on H3 and from .595 to .713
on FLUX.2. Within the adverse subset the same ratio rose from
.962 to 1.132 and from 1.007 to 1.114. These are post hoc groups
defined by [strata.py](../../scripts/analysis/ar13_recursive/strata.py).
Use the common settings of the full Axis comparison above.

Add [a paired check](../../scripts/analysis/ar13_recursive/recovery.py)
with actual translated observations and outputs of either first pass.
Preselect the largest input changes before comparing the two final passes.
For direct Ay, only a previous enlargement changes the observation.
A synthetic check recovered signed retention of −1, 0, .5, 1 and 1.5
and rejected unchanged inputs. Also checked path identity, both sets
of origins and the top decile summary with two synthetic consumers.
The public file of 0137 passed a strict reload before the scheduled pilot.

## Round 18 · longer fine-tuning at three sizes, 2026-12-25

All eight jobs started at release, with native encoders, AyVAE and
all translators fixed. Each student predicts one doubling in the
original Steppe architecture. Compare 80% first / 14% second / 6%
third pass with 74% / 14% / 8% / 4%, keeping the share of supervised
transparent examples constant. In a third arm for 500M and 100M,
raise the DINOv2 distribution weight from .2 to .5 on the first
allocation. The fine-tuning step count, model, order and initialization
match within both distribution comparisons. The depth comparisons
share the seed but have different bucket orders.

The [input plan](runs/run_0152.py) uses 512² output crops over
512², 768², 1024² and 2048² targets. Actual sampling across the
eight students included 10.09–10.54% at 2048², 11.36–11.91%
with transparency, 8.75–9.42% from RF4 and 2.33–2.57% from the
additional damaged native chains, with milder Ay errors sampled
online. Include exposure to every released one-call and four-call
translator. Use a .6 penalty on growth of low-frequency RGB error
and the 16-phase penalty. Leave the manual detail control for
calibration. See the [training implementation](detail_v25.py).

| Size | Batch | Steps | Samples | Peak LR | Early | Middle | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500M | 1 | 39,200 | 39,200 | 3e−5 | 7,200 | 24,504 | 22.63 |
| 100M | 2 | 40,000 | 80,000 | 3.5e−5 | 7,200 | 25,000 | 21.92 |
| 20M | 2 | 48,800 | 97,600 | 4e−5 | 7,200 | 30,504 | 17.70 |

Use training seed 63977, about 3.5% warmup, hold through 45% of
updates and decay linearly. Save an EMA with decay .99 every eight
updates at the specified checkpoints and at the end. In all 24
snapshots the four HFF projection tensors and four calibration tensors
match release. All other weight differences were finite. RMS parameter
change relative to release at the end is 6.40–6.49% for 500M,
3.97–4.01% for 100M and 5.11–5.15% for 20M.

### Final EMA on the primary screen

Axis 192, frozen released one-call translators, High, null HFF,
guidance 1, Gaussian starts with CUDA translation seed 917 and
image index plus 100,000 per additional enlargement. Changes are
relative to release at each size. Grouped translated columns use
the geometric mean across H3, FLUX.2 and Wan. The direct Ay scores
use the same reference RGB at 1024². PSNR, LPIPS and median latency
are averaged over the six translated paths.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0152 | 0137 | 500M · 6% third pass | -14.7% | -25.6% | -20.3% | -8.1% | -14.8% | +0.68 | -0.0221 | 238.3 | 157.0 |
| 0153 | 0152 | 500M · 12% third and fourth | -14.7% | -25.1% | -20.1% | -7.5% | -13.2% | +0.63 | -0.0222 | 236.5 | 158.8 |
| 0154 | 0152 | 500M · Stronger DINO distribution loss | -15.7% | -27.1% | -21.6% | -8.7% | -14.9% | +0.53 | -0.0224 | 227.1 | 152.7 |

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0155 | 0137 | 100M · 6% third pass | -12.2% | -21.0% | -16.7% | -4.4% | -10.6% | +0.60 | -0.0173 | 127.4 | 151.3 |
| 0156 | 0155 | 100M · 12% third and fourth | -11.4% | -20.2% | -15.9% | -2.3% | -8.7% | +0.60 | -0.0174 | 129.2 | 155.1 |
| 0157 | 0155 | 100M · Stronger DINO distribution loss | -12.5% | -21.1% | -16.9% | -4.4% | -10.4% | +0.50 | -0.0170 | 128.5 | 152.9 |

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0158 | 0155 | 20M · 6% third pass | -17.1% | -25.3% | -21.3% | -14.8% | -22.5% | +0.35 | -0.0079 | 109.1 | 157.1 |
| 0159 | 0158 | 20M · 12% third and fourth | -16.5% | -24.3% | -20.5% | -14.2% | -21.2% | +0.38 | -0.0077 | 113.9 | 161.4 |

| Run | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Wan 2× | Wan 4× | Ay 2× | Ay 4× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock 500M | 17.617 | 38.915 | 8.024 | 22.520 | 10.345 | 27.506 | 6.290 | 18.418 |
| 152 | 14.871 | 28.905 | 7.054 | 17.385 | 8.642 | 19.778 | 5.781 | 15.692 |
| 153 | 14.837 | 28.848 | 7.090 | 17.711 | 8.619 | 19.854 | 5.818 | 15.984 |
| 154 | 14.554 | 27.832 | 7.026 | 17.249 | 8.560 | 19.420 | 5.745 | 15.671 |
| Stock 100M | 17.641 | 38.587 | 8.078 | 22.285 | 10.381 | 26.911 | 6.510 | 18.903 |
| 155 | 15.079 | 29.453 | 7.434 | 18.741 | 8.937 | 20.699 | 6.226 | 16.894 |
| 156 | 15.103 | 29.350 | 7.542 | 19.166 | 9.020 | 20.933 | 6.360 | 17.251 |
| 157 | 14.936 | 29.242 | 7.427 | 18.763 | 8.949 | 20.727 | 6.223 | 16.946 |
| Stock 20M | 19.544 | 43.175 | 10.141 | 28.032 | 12.350 | 32.240 | 8.689 | 25.374 |
| 158 | 16.276 | 31.910 | 8.487 | 21.550 | 10.081 | 23.689 | 7.401 | 19.669 |
| 159 | 16.368 | 32.212 | 8.556 | 21.895 | 10.164 | 23.984 | 7.451 | 20.001 |

All 64 default scores improve on release. More training with the
shorter 6% third-pass allocation is very effective. The stronger
distribution loss improves the 500M primary score by another
1.3 percentage points. The largest difference is H3 4×. It gives
back .14 dB relative to 0152. At 100M the difference in patch FID
between 0155 and 0157 is close to a tie. The higher distribution
weight again costs .1 dB. The extra fourth-pass exposure loses
ground at 2× and 4×, particularly on 100M and 20M direct Ay.

### Training length

Compare the three saved EMAs from each run on the identical three
release RF1 source paths above, Axis 192. The two fidelity columns,
16-phase RGB RMS and absolute color bias average the six translated
comparisons. The last two use byte levels.

#### 500M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.148 | 0.385 |
| 0152 · 7200 | -10.54% | -20.95% | -15.91% | +0.623 | -0.02028 | 0.105 | 0.463 |
| 0152 · 24504 | -12.46% | -24.73% | -18.83% | +0.664 | -0.02092 | 0.096 | 0.421 |
| 0152 · 39200 | -14.74% | -25.57% | -20.34% | +0.676 | -0.02208 | 0.081 | 0.412 |
| 0153 · 7200 | -9.94% | -20.48% | -15.38% | +0.599 | -0.02022 | 0.091 | 0.441 |
| 0153 · 24504 | -12.68% | -23.79% | -18.43% | +0.576 | -0.02130 | 0.093 | 0.428 |
| 0153 · 39200 | -14.73% | -25.06% | -20.06% | +0.635 | -0.02218 | 0.088 | 0.406 |
| 0154 · 7200 | -10.70% | -20.61% | -15.80% | +0.513 | -0.02042 | 0.117 | 0.456 |
| 0154 · 24504 | -13.16% | -24.34% | -18.94% | +0.515 | -0.02068 | 0.100 | 0.413 |
| 0154 · 39200 | -15.73% | -27.14% | -21.64% | +0.533 | -0.02245 | 0.092 | 0.411 |

#### 100M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.192 | 0.402 |
| 0155 · 7200 | -7.95% | -18.14% | -13.20% | +0.584 | -0.01574 | 0.093 | 0.436 |
| 0155 · 25000 | -11.23% | -20.61% | -16.05% | +0.588 | -0.01666 | 0.085 | 0.418 |
| 0155 · 40000 | -12.19% | -20.96% | -16.69% | +0.602 | -0.01734 | 0.090 | 0.399 |
| 0156 · 7200 | -7.29% | -17.47% | -12.53% | +0.593 | -0.01554 | 0.096 | 0.441 |
| 0156 · 25000 | -10.21% | -19.60% | -15.04% | +0.595 | -0.01682 | 0.084 | 0.411 |
| 0156 · 40000 | -11.44% | -20.16% | -15.92% | +0.599 | -0.01737 | 0.085 | 0.406 |
| 0157 · 7200 | -8.60% | -17.93% | -13.39% | +0.491 | -0.01557 | 0.097 | 0.436 |
| 0157 · 25000 | -11.33% | -20.58% | -16.08% | +0.485 | -0.01631 | 0.090 | 0.409 |
| 0157 · 40000 | -12.45% | -21.09% | -16.88% | +0.496 | -0.01701 | 0.095 | 0.394 |

#### 20M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.409 | 0.452 |
| 0158 · 7200 | -10.54% | -19.92% | -15.36% | +0.382 | -0.00753 | 0.153 | 0.455 |
| 0158 · 30504 | -16.01% | -23.82% | -20.01% | +0.375 | -0.00731 | 0.118 | 0.447 |
| 0158 · 48800 | -17.14% | -25.26% | -21.31% | +0.354 | -0.00786 | 0.122 | 0.422 |
| 0159 · 7200 | -9.53% | -19.05% | -14.42% | +0.377 | -0.00733 | 0.150 | 0.467 |
| 0159 · 30504 | -15.58% | -23.31% | -19.54% | +0.380 | -0.00724 | 0.120 | 0.444 |
| 0159 · 48800 | -16.53% | -24.32% | -20.52% | +0.377 | -0.00775 | 0.114 | 0.424 |

All eight final EMAs improve both source averages relative to both
earlier checkpoints. Within a single run the later observations
include the benefit of learning-rate decay. The largest late change
is 0154, whose combined advantage increases from 18.94% to 21.64%.
That motivates testing a fresh optimizer schedule with these EMAs
as starting points. The 100M runs show smaller late changes.

Two additional initialization and loss checks used no benchmark
images for training. The cosine between the weight updates of the
first and second arms at each size was .559 for 500M, .838 at 100M
and .918 at 20M, relative to their respective released weights.
For the 500M model the first and stronger DINO updates have cosine
.733, and the second and stronger DINO .489. A CPU check on all
three actual model layouts verified exact pairwise averaging in
float32 and rejection of duplicate snapshots or incompatible sizes.
A second CPU check of signed retained error used synthetic bands and
verified positive gradient for excess retention, zero penalty below
threshold, no gradient to the conditioning view or target and zero
penalty for orthogonal residuals.

### Transfer across release inputs

Axis 192, final EMA of each student with the same null HFF,
guidance, CUDA starts and High decoder as above. First use every
one-call translator. Average per-source ratios over all eleven.

#### 500M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.161 | 0.679 |
| 152 | -15.93% | -27.55% | -21.96% | +0.678 | -0.02331 | 0.081 | 0.709 |
| 153 | -15.97% | -27.19% | -21.78% | +0.639 | -0.02365 | 0.087 | 0.714 |
| 154 | -16.91% | -28.92% | -23.15% | +0.543 | -0.02385 | 0.091 | 0.708 |

#### 100M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.207 | 0.702 |
| 155 | -13.39% | -22.79% | -18.22% | +0.604 | -0.01850 | 0.092 | 0.696 |
| 156 | -12.69% | -22.22% | -17.59% | +0.594 | -0.01875 | 0.088 | 0.717 |
| 157 | -13.57% | -22.42% | -18.12% | +0.502 | -0.01833 | 0.098 | 0.696 |

#### 20M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.418 | 0.760 |
| 158 | -17.65% | -26.04% | -21.96% | +0.346 | -0.00791 | 0.125 | 0.737 |
| 159 | -17.02% | -25.19% | -21.21% | +0.369 | -0.00790 | 0.119 | 0.732 |

All 176 comparisons improve, including both primary scales in each
size and trial. The weakest is still a 5.33% gain on KVAE 3.0 2×
with 0156. For the four-call check keep the original shift 1.25
and correction .55, and use H3, FLUX.2 and Wan.

#### 500M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.141 | 0.368 |
| 152 | -15.01% | -25.60% | -20.48% | +0.645 | -0.02170 | 0.081 | 0.397 |
| 153 | -14.79% | -25.19% | -20.16% | +0.604 | -0.02177 | 0.088 | 0.394 |
| 154 | -15.76% | -26.89% | -21.52% | +0.501 | -0.02193 | 0.092 | 0.396 |

#### 100M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.182 | 0.389 |
| 155 | -11.93% | -20.84% | -16.50% | +0.576 | -0.01672 | 0.091 | 0.383 |
| 156 | -11.11% | -19.87% | -15.61% | +0.577 | -0.01674 | 0.085 | 0.392 |
| 157 | -12.21% | -20.84% | -16.64% | +0.470 | -0.01630 | 0.096 | 0.380 |

#### 20M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.404 | 0.444 |
| 158 | -16.76% | -24.76% | -20.86% | +0.341 | -0.00741 | 0.121 | 0.409 |
| 159 | -16.16% | -23.96% | -20.15% | +0.366 | -0.00734 | 0.112 | 0.413 |

All 48 RF4 comparisons improve. The gains relative to the respective
stock routes are similar between the two call counts.

### Checking the later passes

First compare H3, FLUX.2 and Wan released T1. Then use direct Ay.
Input sides for 2× through 16× are 512, 256, 128 and 64 pixels.
Keep the 1024² output, samplers, seed, image order and Axis 192
statistics unchanged. Here the fidelity and periodic measurements
average over all four depths.

#### 500M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.135 | 1.052 |
| 152 | -14.74% | -25.57% | -34.67% | -36.68% | -28.42% | +0.693 | -0.05328 | 0.110 | 1.077 |
| 153 | -14.73% | -25.06% | -34.80% | -37.91% | -28.68% | +0.689 | -0.05412 | 0.109 | 1.042 |
| 154 | -15.73% | -27.14% | -36.86% | -38.28% | -30.06% | +0.549 | -0.05206 | 0.137 | 1.084 |

#### 100M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.187 | 1.053 |
| 155 | -12.19% | -20.96% | -29.10% | -32.39% | -24.05% | +0.706 | -0.04018 | 0.111 | 1.068 |
| 156 | -11.44% | -20.16% | -28.98% | -32.78% | -23.78% | +0.724 | -0.04358 | 0.096 | 1.047 |
| 157 | -12.45% | -21.09% | -29.36% | -32.88% | -24.35% | +0.593 | -0.04036 | 0.116 | 1.058 |

#### 20M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.424 | 1.144 |
| 158 | -17.14% | -25.26% | -32.05% | -31.08% | -26.62% | +0.402 | -0.01981 | 0.138 | 1.101 |
| 159 | -16.53% | -24.32% | -31.96% | -32.19% | -26.52% | +0.431 | -0.01935 | 0.124 | 1.094 |

#### 500M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.113 | 0.242 |
| 152 | -8.10% | -14.80% | -28.30% | -36.15% | -22.62% | +0.626 | -0.04729 | 0.099 | 0.334 |
| 153 | -7.50% | -13.22% | -27.37% | -34.95% | -21.52% | +0.597 | -0.04774 | 0.098 | 0.388 |
| 154 | -8.66% | -14.92% | -29.31% | -37.80% | -23.54% | +0.452 | -0.04608 | 0.119 | 0.338 |

#### 100M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.158 | 0.327 |
| 155 | -4.36% | -10.63% | -20.83% | -29.56% | -16.91% | +0.718 | -0.03312 | 0.099 | 0.320 |
| 156 | -2.30% | -8.74% | -19.45% | -29.92% | -15.77% | +0.709 | -0.03581 | 0.084 | 0.378 |
| 157 | -4.41% | -10.35% | -20.82% | -30.07% | -17.00% | +0.566 | -0.03248 | 0.101 | 0.344 |

#### 20M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.413 | 0.629 |
| 158 | -14.82% | -22.48% | -31.92% | -31.89% | -25.61% | +0.450 | -0.02231 | 0.132 | 0.489 |
| 159 | -14.25% | -21.18% | -30.65% | -31.34% | -24.68% | +0.476 | -0.02105 | 0.115 | 0.488 |

All 64 deeper tests improve. The 500M student 0154 reaches
36.86% and 38.28% lower patch FID at 8× and 16× than release
with translation, and 29.31% and 37.80% lower with direct Ay.
It has only seen the first **three** passes in training. The 12%
allocation helps the fourth pass of the smaller students modestly,
with its clearest relative advantage in deep LPIPS for 100M.
Keep 0154, 0155 and 0158 as the starting family for further tests.

### Damage after a native round trip

Axis 192, released RF1 at both scales with the same High decoder,
noise conventions and null HFF. Compare stock to Recursive with
the identical affected H3 or FLUX.2 posterior means. Clean, noisy,
JPEG and relay columns are relative patch FID changes. The adjusted
column divides out the clean-input ratio.

#### 500M

| Change | Sources | Clean | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 152 | flux2, h3image | -19.24% | -38.08% | +1.34% | -21.31% | -20.96% | -2.13% | +0.941 | +0.267 | -0.03441 | -0.01312 |
| 153 | flux2, h3image | -18.84% | -38.32% | -3.90% | -20.83% | -22.29% | -4.25% | +0.907 | +0.273 | -0.03627 | -0.01480 |
| 154 | flux2, h3image | -20.66% | -41.50% | +2.85% | -22.39% | -22.42% | -2.21% | +0.844 | +0.312 | -0.03467 | -0.01311 |

#### 100M

| Change | Sources | Clean | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 155 | flux2, h3image | -15.70% | -26.55% | +2.25% | -18.62% | -15.14% | +0.67% | +0.798 | +0.197 | -0.02137 | -0.00444 |
| 156 | flux2, h3image | -14.96% | -24.47% | -3.58% | -18.64% | -16.01% | -1.23% | +0.776 | +0.180 | -0.02481 | -0.00777 |
| 157 | flux2, h3image | -16.05% | -28.16% | +5.21% | -18.91% | -15.06% | +1.18% | +0.711 | +0.215 | -0.02148 | -0.00486 |

#### 20M

| Change | Sources | Clean | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 158 | flux2, h3image | -20.67% | -18.77% | -10.02% | -18.25% | -15.77% | +6.18% | +0.484 | +0.134 | -0.00629 | +0.00113 |
| 159 | flux2, h3image | -19.90% | -18.19% | -16.77% | -18.62% | -17.87% | +2.54% | +0.449 | +0.076 | -0.01078 | -0.00339 |

Every severe-noise and RGB relay comparison improves (32/32 each).
JPEG quality 72, between native decoding and re-encoding, improves
on only 18/32. The two-scale average conceals a first-pass failure.
On FLUX.2 at 2× the regressions are +34.2% for 0154 and +28.7%
for 0155 despite dB gains. Their LPIPS errors rise .0144 and .0117.
At 4× the corresponding patch FID changes are −5.7% and −4.1%.
On H3 the first-pass changes are +6.4% and +3.2%, followed by
−16.9% and −14.1%. Compare separate first and later pass effects
when trying compression exposure.

### Fixed observations for the next step

Run 0137, 100 evenly spaced Axis images, public CPU draws,
released RF1 and U100 or Recursive 100M. High, guidance 1,
null HFF and translation seed 917. Generate one of the named
512² observations. Both consumers get exactly that latent with
the same final noise, seed 100,000 plus image ID. The first pass
from 256² uses the image ID. Match the public 4× per-image PSNR
against the existing stock RF1 records on H3 and FLUX.2.
The independent direct Ay control is a real 512² Ay encoding.
Measure RMS in byte levels on the 512² grid, projecting the output
and ground truth by area averaging. The gap is distance to the
corresponding direct Ay path. The error is distance to reference RGB.
Fine RMS compares residuals against each 2×2 block mean at 1024².
Top decile is the change in error on the largest ten initial gaps.

| Input | 512² observation | Gap | Gap after S → R | RMS before | RMS after S → R | Closer | Top decile Δ | Fine RMS S → R | Δ dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image:100 | Translation | 12.019 | 11.635 → 11.385 | 12.333 | 12.536 → 12.157 | 96/100 | -0.774 | 9.064 → 8.648 | 0.321 |
| h3image:100 | Stock first | 18.352 | 18.207 → 17.845 | 18.573 | 18.690 → 18.287 | 100/100 | -0.672 | 9.414 → 9.061 | 0.230 |
| h3image:100 | Recursive first | 17.666 | 17.525 → 17.232 | 17.895 | 18.011 → 17.712 | 97/100 | -0.645 | 9.253 → 8.987 | 0.164 |
| flux2:100 | Translation | 4.708 | 4.265 → 4.209 | 5.951 | 6.611 → 6.279 | 97/100 | -0.887 | 7.475 → 7.073 | 0.464 |
| flux2:100 | Stock first | 11.840 | 11.583 → 11.367 | 12.158 | 12.370 → 12.025 | 99/100 | -0.617 | 8.710 → 8.343 | 0.309 |
| flux2:100 | Recursive first | 11.152 | 10.895 → 10.741 | 11.494 | 11.686 → 11.498 | 93/100 | -0.448 | 8.489 → 8.226 | 0.183 |
| ay:100 | Stock first | 10.536 | 10.261 → 10.077 | 10.890 | 11.152 → 10.854 | 98/100 | -0.578 | 8.514 → 8.143 | 0.310 |
| ay:100 | Recursive first | 9.998 | 9.715 → 9.595 | 10.377 | 10.622 → 10.489 | 72/100 | -0.428 | 8.352 → 8.080 | 0.164 |

On the same released first-pass outputs the recursive final model
improves back-projected RMS on 100/100 H3, 99/100 FLUX.2 and
98/100 direct Ay inputs. On its own first-pass outputs the counts
are 97, 93 and 72. Average error is frequently close to the starting
value. The gain over stock can mean **less error added**, especially
on the clean FLUX.2 translation path. Most of the underlying gap
from direct Ay persists through the last enlargement. Addressing
propagation remains useful.

### Full Axis 1k confirmation at both primary scales

Every row uses the identical 1,000 native posterior means, release
RF1 or direct Ay, High, guidance 1, null HFF, CUDA seed 917 with
image-index starts advanced by 100,000 at each subsequent scale.
Use the final EMA only. Geometric means give the same weight to
each source and scale. Compare with the released student of the
same size. These are the research sampler results, separate from
the public CPU draws.

| U | Size | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Wan 2× | Wan 4× | Δ 2× | Δ 4× | Net | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Release | 500M | 6.308 | 21.140 | 2.030 | 9.259 | 2.990 | 12.911 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0152 | 500M | 4.292 | 10.084 | 1.685 | 5.378 | 2.178 | 6.336 | -25.63% | -48.58% | -38.16% | +0.695 | -0.02114 |
| 0153 | 500M | 4.326 | 10.149 | 1.737 | 5.512 | 2.217 | 6.406 | -24.23% | -47.85% | -37.14% | +0.662 | -0.02076 |
| 0154 | 500M | 4.147 | 9.769 | 1.668 | 5.359 | 2.139 | 6.148 | -27.17% | -49.69% | -39.47% | +0.552 | -0.02118 |
| Release | 100M | 6.240 | 20.392 | 2.036 | 8.932 | 2.956 | 12.348 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0155 | 100M | 4.430 | 10.520 | 1.794 | 5.818 | 2.261 | 6.659 | -21.78% | -43.41% | -33.47% | +0.598 | -0.01715 |
| 0156 | 100M | 4.496 | 10.532 | 1.865 | 6.089 | 2.332 | 6.891 | -19.55% | -41.87% | -31.61% | +0.581 | -0.01682 |
| 0157 | 100M | 4.331 | 10.433 | 1.787 | 5.847 | 2.254 | 6.649 | -22.55% | -43.50% | -33.85% | +0.491 | -0.01663 |
| Release | 20M | 7.372 | 24.160 | 2.930 | 13.254 | 3.902 | 16.395 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0158 | 20M | 5.200 | 12.911 | 2.221 | 7.383 | 2.754 | 8.611 | -27.73% | -46.13% | -37.60% | +0.374 | -0.00809 |
| 0159 | 20M | 5.301 | 13.069 | 2.285 | 7.613 | 2.840 | 8.901 | -25.82% | -44.75% | -35.98% | +0.389 | -0.00806 |

| U | Size | Ay 2× | Ay 4× | Δ 2× | Δ 4× | Net | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Release | 500M | 1.451 | 6.160 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0154 | 500M | 1.326 | 4.617 | -8.60% | -25.05% | -17.23% | +0.504 | -0.01655 |
| Release | 100M | 1.510 | 6.350 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0155 | 100M | 1.493 | 5.093 | -1.16% | -19.80% | -10.97% | +0.630 | -0.01311 |
| Release | 20M | 2.356 | 11.073 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0158 | 20M | 1.903 | 6.497 | -19.24% | -41.33% | -31.16% | +0.452 | -0.00811 |

All 48 translated comparisons improve. Stronger DINO distribution
matching helps the 500M student on all six with the largest
absolute change on H3 4×. The smaller 100M gain for 0157 over
0155 comes mainly from H3 2×. Prefer 0155 as its starting point
for the subsequent test because its primary scores are close,
it slightly leads on the wider Axis 192 screen and has more than
.1 dB better PSNR. The 6% share wins all six 20M comparisons
against 12%. The city viewer includes 0154, 0155 and 0158 under
`outputs/analysis/ar13_recursive/zoom/flux2/0720`. At 16× the
windows are more regular than stock. The new 500M and 100M rows
show softer edges and more fine grain than the early joint pilot.
Use the true 2048² detail check to distinguish preserved texture
from attractive guesses. The ledger verified 160 completed runs,
3,408 research routes and 364 controls with none missing.

### Next tests

Continue 0154, 0155 and 0158 with a new learning rate schedule
and measured reference continuations. Keep all release components
except the upscaler frozen. Test two changes separately.

- Penalize a final-step error component in the same direction as
  the previous error on 500M and 100M. Measure this on registered
  low, middle and high spatial frequencies.
- For every size, replace some existing training-only observations
  with a real native round trip and a variable-quality RGB export
  before re-encoding. Reserve a separate comparison with stock
  and the continuation on identical clean, noisy and compressed
  inputs. JPEG becomes a trained corruption family in that arm.
  No Axis or held-out reference supplies training data.

### What the high frequencies look like before the next continuation

With 0154, 0155 and 0158 use the same Axis 1k protocol as above.
Apply [the texture stratification](../../scripts/analysis/ar13_recursive/strata.py)
to the per-image boundary gradient arrays. Sort by *target* gradient
and take the first 100, the central 800 and the last 100. When
summarizing sources, average the same image over H3, FLUX.2 and Wan
before comparing models. Values are summed absolute luma gradients
divided by the sum for the true images at 4×, release → recursive.
Tail is the number of images where that three-source mean AlexNet
LPIPS increased by more than .02.

| Student | Smooth | Middle | Textured | Textured Δ dB | Textured Δ LPIPS | Tail |
|---|---:|---:|---:|---:|---:|---:|
| 0154 500M | 1.290 → 1.089 | .887 → .904 | .556 → .774 | −.104 | −.102 | 18 |
| 0155 100M | 1.298 → 1.100 | .922 → .880 | .589 → .728 | +.093 | −.088 | 14 |
| 0158 20M | 1.317 → 1.096 | .912 → .880 | .583 → .723 | −.028 | −.058 | 44 |

Better texture at the two extremes coexists with reduced edge strength
on many midrange examples. On scene 0263, sand texture, the mean LPIPS
change is +.084, +.072 and +.145 respectively. The model can invent
the wrong texture in the right place. Top-decile fidelity and changes in
overall realism do not answer the same question.

A smaller diagnostic uses [local texture](../../scripts/analysis/ar13_recursive/local_texture.py)
on the 12 saved 1024² examples for H3 and FLUX.2, matching their
per-image PSNR to the original 1k results. Consider the busiest 25% of
32² tiles **within each image**, fixed by the original. For 100M 4×
the average RMS luma difference from a 3² mean is 6.64 → 5.82 levels
versus 7.67 real (86.5% → 75.8%). Cosine with the true high-frequency
signal increases .112 → .156, while the local absolute contrast error
decreases 1.217 → 1.111. The first exploratory version pooled all tiles
across examples and gave 82.8% → 75.1%. Use the per-image version in
the viewer and larger validations. The 12 scenes give a hypothesis,
not the performance estimate.

CPU tests of [the proposed local contrast objective](texture_v28.py)
matched an independent OpenCV implementation on rectangular RGB,
checked positive and negative gradients, constant images, signed
intensity, alignment, precision and target detachment. A separate
[student and teacher check](distillation_v29.py) confirmed use of the
same *student-generated* input, noise, and crop, frozen reference,
no teacher signal in opacity and rejection of a wrong-shaped output.
Validate each on real training graphs before interpreting a result.

For evaluation space, retired only 52 scratch checkpoints in 26
24-update AR12 adaptation smoke tests after verifying the hashes of
their initializations. Preserved the plans, logs, manifests, original
weights and all research checkpoints. SHA-256 and size records are in
`outputs/analysis/ar13_recursive/ar12_adaptation_smoke.json` (26.39 GiB).

Compacted 77 temporary loader-test files from 20 early scratch
packages, 16.60 GiB. Native checkpoint bytes plus preserved header
and codec statistics reproduced every SHA-256. Also verified full
write and readback of three examples. Local recovery commands are in
`outputs/analysis/ar13_recursive/package_cache.md`. This does not
affect the delivered exports, model selection or numeric results.

## Round 19 · learning to repair errors in an intermediate image, 2026-12-25

Continue the final 0154, 0155 and 0158 EMAs under the long-course
training mix. The teacher VAEs and the released translators remain
frozen. Use seed 90101 and match initial weights, learning rate,
number of updates and geometry order within size. Preserve 80 / 14 / 6
percentages for first, second and third-pass supervision. The actual
2048² share was 10.07–10.12%, RGBA 11.62–11.69% and RF4 9.50–9.59%.
The two perturbations are separate.

- 0161 and 0164 add .6 times the [projected error loss](directional_v26.py).
  Measure previous and final RGB residuals on the same previous-scale
  grid against an aligned downsampled target. On each local block
  penalize positive dot product above .65 times previous error energy,
  normalized by previous RMS with a 1-level floor. Use three octave
  bands and one low pass. No gradient passes through the previous
  observation. Keep the prior absolute drift term.
- 0162, 0165 and 0167 use [compressed native observations](../../scripts/data/recursive_compression.py)
  on a subset of H3, FLUX.2 and Wan draws. Start with the native
  training mean, decode, clip, round to bytes, JPEG, native encode and
  translate once with the released RF1. The unchanged original
  supplies the loss target. Half the examples randomize the JPEG
  block origin. Sample quality 45, 54, 62, 68, 77, 84, 90 or 96.
  The 18 extra training arrays passed the audit on 21,504 observations.
  Quality 72 on benchmark images is now an unseen strength from a
  trained corruption family, paired with the same test on an arm
  trained without this substitution.

| Size | Start | Batch | Updates | Peak LR | Warmup | Compressed in repair arm | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 500M | 0154 | 1 | 26,400 | 1.6e−5 | 1,056 | 848 / 26,400 | 22.63 |
| 100M | 0155 | 2 | 27,840 | 1.8e−5 | 1,112 | 1,832 / 55,680 | 21.91 |
| 20M | 0158 | 2 | 32,800 | 2.1e−5 | 1,312 | 2,125 / 65,600 | 17.69 |

Hold through 45% and decay linearly. Save an EMA with decay .99
every eight steps at the midpoint and end. All 16 snapshots preserve
the manual HFF projection and calibration tensors. Final weight
change relative to the initialization was 2.59–2.62% at 500M,
1.28–1.31% at 100M and 1.49–1.51% at 20M. The compression arm
and the plain continuation have cosine .688, .871 and .914 between
those changes. Parameter movement alone does not imply better quality.

### Primary screen

Axis first 192, released one-call H3, FLUX.2 and Wan translators or
direct Ay, one-step student at every enlargement, frozen High decoder,
null HFF, guidance 1, translation seed 917 on CUDA, image index plus
100,000 per subsequent enlargement. Geometric means of patch FID
ratios to the corresponding release, mean differences for fidelity.
For an intervention, parent names the matched comparison. See the
table above for the actual weight initialization.

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0160 | 0154 | 500M · Continue the long EMA | -16.3% | -27.2% | -21.9% | -9.6% | -15.7% | +0.54 | -0.0235 | 237.9 | 105.6 |
| 0161 | 0160 | 500M · Penalize retained error | -15.7% | -26.3% | -21.2% | -8.9% | -15.2% | +0.61 | -0.0216 | 236.0 | 105.1 |
| 0162 | 0160 | 500M · Compressed native round trips | -16.3% | -27.1% | -21.9% | -9.4% | -15.9% | +0.53 | -0.0231 | 226.3 | 102.8 |

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0163 | 0155 | 100M · Continue the long EMA | -12.6% | -22.2% | -17.5% | -5.7% | -12.3% | +0.63 | -0.0184 | 127.3 | 105.1 |
| 0164 | 0163 | 100M · Penalize retained error | -11.9% | -20.9% | -16.5% | -4.4% | -10.9% | +0.72 | -0.0168 | 128.7 | 107.1 |
| 0165 | 0163 | 100M · Compressed native round trips | -12.2% | -21.7% | -17.1% | -5.1% | -11.8% | +0.64 | -0.0183 | 128.2 | 106.3 |

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0166 | 0158 | 20M · Continue the long EMA | -17.7% | -26.1% | -22.0% | -16.0% | -23.3% | +0.40 | -0.0088 | 109.0 | 105.5 |
| 0167 | 0166 | 20M · Compressed native round trips | -17.6% | -25.6% | -21.7% | -15.8% | -23.0% | +0.39 | -0.0088 | 112.8 | 108.1 |

| Run | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Wan 2× | Wan 4× | Ay 2× | Ay 4× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock 500M | 17.617 | 38.915 | 8.024 | 22.520 | 10.345 | 27.506 | 6.290 | 18.418 |
| 160 | 14.458 | 28.002 | 6.978 | 17.169 | 8.503 | 19.361 | 5.686 | 15.519 |
| 161 | 14.548 | 28.517 | 7.005 | 17.358 | 8.604 | 19.516 | 5.727 | 15.621 |
| 162 | 14.440 | 28.013 | 7.021 | 17.246 | 8.468 | 19.330 | 5.700 | 15.485 |
| Stock 100M | 17.641 | 38.587 | 8.078 | 22.285 | 10.381 | 26.911 | 6.510 | 18.903 |
| 163 | 15.055 | 29.020 | 7.391 | 18.408 | 8.870 | 20.436 | 6.142 | 16.575 |
| 164 | 15.211 | 29.483 | 7.452 | 18.732 | 8.921 | 20.719 | 6.221 | 16.847 |
| 165 | 15.113 | 29.234 | 7.429 | 18.471 | 8.915 | 20.541 | 6.180 | 16.666 |
| Stock 20M | 19.544 | 43.175 | 10.141 | 28.032 | 12.350 | 32.240 | 8.689 | 25.374 |
| 166 | 16.174 | 31.402 | 8.438 | 21.367 | 9.994 | 23.503 | 7.295 | 19.452 |
| 167 | 16.177 | 31.564 | 8.465 | 21.470 | 10.014 | 23.704 | 7.318 | 19.549 |

All 64 final endpoints improve over release. The additional projection
constraint recovers .07–.09 dB, but loses on every 2× and 4× translated
path against its matched control. The compression exposure changes
clean translated scores by much less. Compare the paired 1k results and
the separate restoration tests before choosing weights.

### Compression reverses the JPEG regression

Same 192-image protocol and seed as above. For each scale use the
quality-72 native round trip, terminate in the same frozen High
decoder and score against the undamaged 1024² originals. Direct
comparison of the two continuations from each starting point.
Show absolute patch FID by path. Fidelity changes average the four
paths against the same-size released checkpoints.

| Student | Size | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Δ dB | Δ LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 500M | 23.896 | 49.706 | 15.471 | 36.565 | 0 | 0 |
| 0160 | 500M | 25.665 | 41.551 | 21.051 | 35.267 | 0.457 | -0.01080 |
| 0162 | 500M | 18.801 | 33.224 | 13.111 | 25.147 | 0.422 | -0.03641 |
| Release | 100M | 23.416 | 47.410 | 15.188 | 35.295 | 0 | 0 |
| 0163 | 100M | 24.513 | 40.378 | 20.502 | 34.397 | 0.551 | -0.00591 |
| 0165 | 100M | 19.981 | 34.548 | 14.426 | 27.360 | 0.501 | -0.02891 |
| Release | 20M | 26.393 | 52.970 | 18.832 | 43.450 | 0 | 0 |
| 0166 | 20M | 25.670 | 44.174 | 20.231 | 38.149 | 0.474 | 0.00494 |
| 0167 | 20M | 21.456 | 38.450 | 15.408 | 30.847 | 0.362 | -0.01600 |

Without the substitution, FLUX.2 at 2× has 36.06%, 34.99% and 7.43%
higher patch FID than release for 500M, 100M and 20M. With it the
three scores are **15.26%, 5.02% and 18.18% lower**. All twelve
JPEG routes improve on stock for 0162, 0165 and 0167. Both 2×
FLUX.2 LPIPS and patch FID improve on every size. The mean PSNR
after JPEG is slightly below that of the plain continuations.
The tradeoff favors exposure to the defect at all three sizes.

The remaining stress tables use identical draws with the same
released RF1 translations, pooling each 2× and 4× path with equal
weight for H3 and FLUX.2. The adjusted column divides the damaged
candidate / stock ratio by the clean candidate / stock ratio.

#### 500M

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 160 | flux2, h3image | -20.90% | -20.86% | -43.14% | +4.18% | -22.50% | -22.36% | -1.85% | +0.768 | +0.223 | -0.03264 | -0.00991 |
| 161 | flux2, h3image | -20.12% | -20.45% | -42.13% | +4.81% | -22.46% | -21.79% | -2.09% | +0.799 | +0.187 | -0.03092 | -0.01008 |
| 162 | flux2, h3image | -20.71% | -20.99% | -42.83% | -25.59% | -23.28% | -28.74% | -10.13% | +0.760 | +0.220 | -0.03946 | -0.01728 |

#### 100M

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 163 | flux2, h3image | -16.55% | -16.43% | -30.20% | +4.07% | -19.59% | -16.42% | +0.15% | +0.773 | +0.138 | -0.02390 | -0.00600 |
| 164 | flux2, h3image | -15.46% | -15.94% | -30.16% | +4.69% | -19.32% | -16.08% | -0.74% | +0.854 | +0.138 | -0.02247 | -0.00621 |
| 165 | flux2, h3image | -16.13% | -16.43% | -29.89% | -17.74% | -20.12% | -21.23% | -6.08% | +0.764 | +0.125 | -0.03053 | -0.01269 |

#### 20M

| Change | Sources | Clean | mild | noisy | jpeg | relay | Damaged | Adjusted Δ | Δ dB | Extra dB | Δ LPIPS | Extra LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 166 | flux2, h3image | -21.40% | -20.14% | -21.10% | -6.48% | -18.95% | -16.87% | +5.77% | +0.509 | +0.113 | -0.00833 | -0.00004 |
| 167 | flux2, h3image | -21.14% | -19.95% | -20.66% | -23.48% | -19.45% | -20.90% | +0.30% | +0.479 | +0.088 | -0.01412 | -0.00578 |

All 96 tests with mild or severe noise or a released previous upscale
exported through RGB improve on release. Severe damage can remain
conspicuous even when its relative gain is large.

### Midpoints and transfer

Measure the same three released RF1 anchor sources at 2× and 4×.
On 20M, the differences between the midpoint and final are small,
with 0167 giving up a little 4× in exchange for 2×. Prefer the final
EMA unless there is stronger evidence for a midpoint.

#### 500M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.148 | 0.385 |
| 0160 · 13200 | -14.89% | -25.47% | -20.35% | +0.583 | -0.02299 | 0.096 | 0.404 |
| 0160 · 26400 | -16.29% | -27.18% | -21.92% | +0.542 | -0.02355 | 0.089 | 0.414 |
| 0161 · 13200 | -14.53% | -24.74% | -19.80% | +0.651 | -0.02116 | 0.109 | 0.411 |
| 0161 · 26400 | -15.68% | -26.27% | -21.15% | +0.614 | -0.02157 | 0.101 | 0.417 |
| 0162 · 13200 | -15.51% | -25.80% | -20.82% | +0.576 | -0.02280 | 0.103 | 0.407 |
| 0162 · 26400 | -16.27% | -27.10% | -21.87% | +0.535 | -0.02305 | 0.093 | 0.414 |

#### 100M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.192 | 0.402 |
| 0163 · 13920 | -12.06% | -21.90% | -17.13% | +0.643 | -0.01828 | 0.082 | 0.425 |
| 0163 · 27840 | -12.62% | -22.15% | -17.52% | +0.633 | -0.01840 | 0.079 | 0.403 |
| 0164 · 13920 | -11.52% | -20.78% | -16.28% | +0.730 | -0.01682 | 0.086 | 0.425 |
| 0164 · 27840 | -11.91% | -20.92% | -16.54% | +0.718 | -0.01680 | 0.090 | 0.411 |
| 0165 · 13920 | -11.96% | -21.61% | -16.92% | +0.638 | -0.01782 | 0.080 | 0.425 |
| 0165 · 27840 | -12.21% | -21.74% | -17.11% | +0.638 | -0.01832 | 0.076 | 0.402 |

#### 20M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.409 | 0.452 |
| 0166 · 16400 | -17.32% | -26.12% | -21.85% | +0.394 | -0.00879 | 0.109 | 0.420 |
| 0166 · 32800 | -17.71% | -26.07% | -22.00% | +0.399 | -0.00878 | 0.113 | 0.415 |
| 0167 · 16400 | -17.30% | -26.04% | -21.79% | +0.386 | -0.00881 | 0.109 | 0.438 |
| 0167 · 32800 | -17.57% | -25.61% | -21.69% | +0.394 | -0.00881 | 0.113 | 0.419 |

All eleven released one-call sources, 176 of 176 improvements.

#### 500M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.161 | 0.679 |
| 160 | -17.36% | -28.95% | -23.38% | +0.548 | -0.02496 | 0.091 | 0.708 |
| 161 | -16.63% | -27.96% | -22.50% | +0.609 | -0.02273 | 0.102 | 0.719 |
| 162 | -17.39% | -28.85% | -23.33% | +0.542 | -0.02441 | 0.094 | 0.706 |

#### 100M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.207 | 0.702 |
| 163 | -13.68% | -23.85% | -18.92% | +0.636 | -0.01964 | 0.080 | 0.703 |
| 164 | -12.97% | -22.68% | -17.97% | +0.724 | -0.01786 | 0.088 | 0.714 |
| 165 | -13.36% | -23.47% | -18.57% | +0.640 | -0.01957 | 0.077 | 0.700 |

#### 20M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.418 | 0.760 |
| 166 | -18.28% | -26.94% | -22.73% | +0.391 | -0.00892 | 0.120 | 0.730 |
| 167 | -18.18% | -26.52% | -22.47% | +0.387 | -0.00900 | 0.118 | 0.730 |

Four-call H3, FLUX.2 and Wan, 48 of 48 improvements.

#### 500M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.141 | 0.368 |
| 160 | -16.23% | -27.13% | -21.87% | +0.508 | -0.02295 | 0.087 | 0.402 |
| 161 | -15.70% | -26.24% | -21.15% | +0.581 | -0.02113 | 0.100 | 0.405 |
| 162 | -16.37% | -27.04% | -21.89% | +0.501 | -0.02251 | 0.091 | 0.401 |

#### 100M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.182 | 0.389 |
| 163 | -12.48% | -22.02% | -17.39% | +0.604 | -0.01781 | 0.080 | 0.387 |
| 164 | -12.10% | -20.90% | -16.62% | +0.687 | -0.01642 | 0.091 | 0.395 |
| 165 | -12.15% | -21.52% | -16.97% | +0.610 | -0.01778 | 0.076 | 0.387 |

#### 20M

| U | 2× | 4× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.404 | 0.444 |
| 166 | -17.37% | -25.63% | -21.61% | +0.386 | -0.00841 | 0.110 | 0.404 |
| 167 | -17.25% | -25.22% | -21.34% | +0.381 | -0.00843 | 0.112 | 0.406 |

Extend the three one-call anchor sources to 8× and 16× while
retaining the same target. Each size uses the same weights at
every pass. All 48 deeper paths improve on stock.

#### 500M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.135 | 1.052 |
| 160 | -16.29% | -27.18% | -37.11% | -37.07% | -29.92% | +0.576 | -0.05517 | 0.130 | 1.089 |
| 161 | -15.68% | -26.27% | -36.00% | -37.02% | -29.25% | +0.683 | -0.05302 | 0.128 | 1.082 |
| 162 | -16.27% | -27.10% | -36.80% | -37.49% | -29.92% | +0.575 | -0.05463 | 0.131 | 1.089 |

#### 100M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.187 | 1.053 |
| 163 | -12.62% | -22.15% | -30.24% | -33.54% | -25.06% | +0.729 | -0.04442 | 0.094 | 1.057 |
| 164 | -11.91% | -20.92% | -28.60% | -32.40% | -23.85% | +0.842 | -0.04198 | 0.105 | 1.067 |
| 165 | -12.21% | -21.74% | -29.93% | -33.51% | -24.78% | +0.729 | -0.04417 | 0.093 | 1.058 |

#### 20M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.424 | 1.144 |
| 166 | -17.71% | -26.07% | -31.85% | -30.36% | -26.70% | +0.469 | -0.01999 | 0.124 | 1.094 |
| 167 | -17.57% | -25.61% | -31.28% | -29.96% | -26.29% | +0.469 | -0.01950 | 0.121 | 1.090 |

Direct Ay at the same four scales. All 16 deeper paths improve.

#### 500M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.113 | 0.242 |
| 160 | -9.60% | -15.74% | -29.66% | -36.05% | -23.49% | +0.524 | -0.04914 | 0.114 | 0.346 |
| 161 | -8.95% | -15.19% | -28.74% | -35.19% | -22.72% | +0.560 | -0.04698 | 0.124 | 0.358 |
| 162 | -9.38% | -15.92% | -28.98% | -35.95% | -23.27% | +0.519 | -0.04807 | 0.111 | 0.348 |

#### 100M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.158 | 0.327 |
| 163 | -5.65% | -12.32% | -22.74% | -32.01% | -18.81% | +0.740 | -0.03745 | 0.087 | 0.343 |
| 164 | -4.43% | -10.88% | -20.81% | -30.31% | -17.20% | +0.773 | -0.03429 | 0.101 | 0.382 |
| 165 | -5.07% | -11.84% | -22.56% | -31.67% | -18.42% | +0.739 | -0.03748 | 0.084 | 0.332 |

#### 20M

| U | 2× | 4× | 8× | 16× | All | Δ dB | Δ LPIPS | Grid RMS | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 | 0.413 | 0.629 |
| 166 | -16.04% | -23.34% | -32.31% | -32.04% | -26.23% | +0.522 | -0.02213 | 0.109 | 0.474 |
| 167 | -15.78% | -22.96% | -31.85% | -31.43% | -25.80% | +0.516 | -0.02188 | 0.112 | 0.476 |

### Full Axis v1 1k matched comparison

Use the complete clean set at 1024², seed 917 with per-index enlargement
noise and a 100,000 offset at the next scale. Freeze the released
RF1 translation. Keep the same upscaler at every scale, guidance 1,
null HFF and the frozen High decoder. Δ 2× and Δ 4× use geometric
means of ratios against the corresponding released student over
H3, FLUX.2 and Wan. Net pools all six translated routes. Fidelity
differences are arithmetic means over the same routes.

| U | Size | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Wan 2× | Wan 4× | Δ 2× | Δ 4× | Net | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Release | 500M | 6.308 | 21.140 | 2.030 | 9.259 | 2.990 | 12.911 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0154 | 500M | 4.147 | 9.769 | 1.668 | 5.359 | 2.139 | 6.148 | -27.17% | -49.69% | -39.47% | +0.552 | -0.02118 |
| 0160 | 500M | 4.137 | 9.983 | 1.640 | 5.308 | 2.112 | 6.235 | -27.93% | -49.25% | -39.52% | +0.578 | -0.02161 |
| 0161 | 500M | 4.195 | 10.249 | 1.644 | 5.340 | 2.155 | 6.346 | -27.07% | -48.39% | -38.65% | +0.652 | -0.01998 |
| 0162 | 500M | 4.149 | 10.063 | 1.647 | 5.371 | 2.115 | 6.260 | -27.74% | -48.84% | -39.20% | +0.569 | -0.02125 |
| Release | 100M | 6.240 | 20.392 | 2.036 | 8.932 | 2.956 | 12.348 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0155 | 100M | 4.430 | 10.520 | 1.794 | 5.818 | 2.261 | 6.659 | -21.78% | -43.41% | -33.47% | +0.598 | -0.01715 |
| 0163 | 100M | 4.454 | 10.405 | 1.789 | 5.822 | 2.277 | 6.711 | -21.52% | -43.46% | -33.39% | +0.631 | -0.01789 |
| 0164 | 100M | 4.533 | 10.746 | 1.809 | 5.960 | 2.298 | 6.864 | -20.52% | -41.96% | -32.08% | +0.713 | -0.01651 |
| 0165 | 100M | 4.464 | 10.422 | 1.794 | 5.832 | 2.287 | 6.746 | -21.28% | -43.30% | -33.19% | +0.631 | -0.01784 |
| Release | 20M | 7.372 | 24.160 | 2.930 | 13.254 | 3.902 | 16.395 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0158 | 20M | 5.200 | 12.911 | 2.221 | 7.383 | 2.754 | 8.611 | -27.73% | -46.13% | -37.60% | +0.374 | -0.00809 |
| 0166 | 20M | 5.116 | 12.520 | 2.196 | 7.263 | 2.730 | 8.500 | -28.60% | -47.19% | -38.60% | +0.417 | -0.00903 |
| 0167 | 20M | 5.106 | 12.479 | 2.196 | 7.269 | 2.729 | 8.495 | -28.67% | -47.25% | -38.66% | +0.410 | -0.00911 |

Direct Ay inputs remove translation from the comparison.

| U | Size | Ay 2× | Ay 4× | Δ 2× | Δ 4× | Net | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Release | 500M | 1.451 | 6.160 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0154 | 500M | 1.326 | 4.617 | -8.60% | -25.05% | -17.23% | +0.504 | -0.01655 |
| 0160 | 500M | 1.303 | 4.517 | -10.20% | -26.67% | -18.85% | +0.540 | -0.01739 |
| 0161 | 500M | 1.306 | 4.587 | -10.04% | -25.53% | -18.15% | +0.521 | -0.01621 |
| 0162 | 500M | 1.307 | 4.562 | -9.94% | -25.94% | -18.33% | +0.533 | -0.01711 |
| Release | 100M | 1.510 | 6.350 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0155 | 100M | 1.493 | 5.093 | -1.16% | -19.80% | -10.97% | +0.630 | -0.01311 |
| 0163 | 100M | 1.475 | 5.118 | -2.36% | -19.40% | -11.29% | +0.665 | -0.01410 |
| 0164 | 100M | 1.493 | 5.242 | -1.16% | -17.46% | -9.68% | +0.641 | -0.01279 |
| 0165 | 100M | 1.475 | 5.126 | -2.30% | -19.27% | -11.19% | +0.657 | -0.01393 |
| Release | 20M | 2.356 | 11.073 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0158 | 20M | 1.903 | 6.497 | -19.24% | -41.33% | -31.16% | +0.452 | -0.00811 |
| 0166 | 20M | 1.866 | 6.442 | -20.83% | -41.82% | -32.13% | +0.506 | -0.00922 |
| 0167 | 20M | 1.868 | 6.448 | -20.72% | -41.77% | -32.05% | +0.500 | -0.00920 |

### Separating time, directional feedback and compression

The next table uses the reference in each row. Positive percentages
mean worse patch FID. ± is one first-order paired standard error for
resampling benchmark images, keeping all routes and patches of an
image together. It excludes training and sampler seed variation.
LPIPS tail counts images whose average LPIPS increased more than .02.

| Size | Reference | Trial | 2× % | 4× % | Net % | Δ dB | Δ LPIPS | LPIPS tail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500M | 154 | 160 | -1.05 ± 0.55 | 0.88 ± 0.81 | -0.09 ± 0.58 | 0.026 | -0.00044 | 1 |
| 500M | 160 | 161 | 1.20 ± 0.26 | 1.68 ± 0.33 | 1.44 ± 0.24 | 0.074 | 0.00163 | 0 |
| 500M | 160 | 162 | 0.27 ± 0.19 | 0.79 ± 0.31 | 0.53 ± 0.21 | -0.009 | 0.00036 | 0 |
| 100M | 155 | 163 | 0.33 ± 0.41 | -0.08 ± 0.57 | 0.12 ± 0.43 | 0.033 | -0.00074 | 0 |
| 100M | 163 | 164 | 1.27 ± 0.17 | 2.64 ± 0.26 | 1.95 ± 0.18 | 0.082 | 0.00138 | 0 |
| 100M | 163 | 165 | 0.31 ± 0.12 | 0.28 ± 0.16 | 0.30 ± 0.12 | -0.000 | 0.00005 | 0 |
| 20M | 158 | 166 | -1.21 ± 0.36 | -1.98 ± 0.55 | -1.59 ± 0.40 | 0.043 | -0.00094 | 0 |
| 20M | 166 | 167 | -0.09 ± 0.09 | -0.10 ± 0.13 | -0.10 ± 0.09 | -0.007 | -0.00008 | 0 |

- Additional steps alone helped the 20M student most. For 500M and
  100M the net change in patch FID is too small to call.
- Projected residual feedback increased PSNR by .074–.082 dB and
  worsened both LPIPS and patch FID. Keep the earlier drift penalty.
- The JPEG substitution costs .53% / .30% / −.10% on clean
  translated patch FID vs the matched continuation. This is small
  beside the 192-image restoration gain. Use 0162, 0165 and 0167
  as starting points. Retain 0154 as the best clean 500M 4×
  reference across these three sources.

### What the aggregate misses

Average within each image over the three released translators.
The last columns give the ratio of summed adjacent-pixel gradient
magnitudes to those in the target, in the smoothest and most highly
textured 100 targets. An exact match in amount does not establish
that details are in the right places. Compare LPIPS and PSNR too.

| U | Scale | LPIPS worse | By >.02 | Lost >1 dB | Smooth stock → tuned | Textured stock → tuned | Textured Δ dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 162 | 2× | 19 | 0 | 0 | 112.2% → 103.0% | 77.7% → 85.2% | 0.159 |
| 162 | 4× | 73 | 20 | 11 | 129.0% → 109.9% | 55.6% → 78.1% | -0.107 |
| 165 | 2× | 31 | 1 | 0 | 110.6% → 103.4% | 80.5% → 84.0% | 0.262 |
| 165 | 4× | 65 | 15 | 3 | 129.8% → 111.8% | 58.9% → 75.2% | 0.073 |
| 167 | 2× | 103 | 2 | 0 | 112.7% → 102.1% | 80.0% → 83.6% | 0.088 |
| 167 | 4× | 174 | 46 | 1 | 131.7% → 110.6% | 58.3% → 74.3% | -0.041 |

At 4× the 500M model reduces excess texture on smooth images
and restores more contrast on the most textured tenth. The latter
group loses .107 dB despite an average .102 reduction in LPIPS.
In 20M there are 46 out of 1,000 images with more than .02 worse
LPIPS. Aggregate patch FID alone would hide these regressions.

### Decision

Run eight matched continuations. Compare a local contrast loss with
the unmodified objective across the three sizes. For 100M and 20M
also supervise the last prediction with a frozen 0162 teacher fed
the state reached by that student. Use the same input and noise.
Retain separate primary 2× and 4× scores, deeper probes and the four
stress tests. Confirm every primary path on 1,000 images. Stock
integration and opacity reference generation also completed.

## Round 20 · how much fine detail to recover, 2026-12-25

On Axis 1k the 4× LPIPS change is different between the easiest
and hardest groups for 0167. Before encoding, compute raw Immerkaer
on the clean reference and its bilinear 256² input. Add .1 byte levels
to each and rank the ratio of reference to input. In the bottom
tenth 17 images regress by more than .02 and mean LPIPS increases
by .0011. In the top tenth two regress by more than .02 and the
mean falls by .0232. These exploratory groups come from the reference,
independent of both models. They are not training examples.
The three-source means for 0162 and 0165 improved in both groups.

All three student sizes continue from the JPEG-trained EMAs using
seed 106657, 512² training crops, 80% first, 14% second and 6%
third pass and the same data sources as in round 19. A no-change
continuation per size controls for longer training. Two separate
hypotheses change only the loss.

- [Local contrast](texture_v28.py) adds .85 times the absolute
  difference in high-pass luminance RMS over aligned 32² tiles.
  At each of three octaves subtract a 3×3 mean and compare with
  the same target bands using a floor of .3 byte levels. This
  penalizes both excess and missing texture. Do not apply to alpha.
- [Distillation](distillation_v29.py) on 100M and 20M adds .075
  times a normalized absolute difference over the 32 color latent
  channels. Use the frozen 500M model 0162. It receives exactly
  the same observation, crop and noise as the student on its last
  step. On 4× and 8× inputs the *student* produced the previous
  images. This isolates whether a larger model can teach recovery
  under the smaller model's own errors. Inference has one model.

The standard Axis v1 192 screen uses released RF1 for H3, FLUX.2
and Wan, a frozen High decoder, guidance 1, null HFF, translation
seed 917 and image-index enlargement noise with a 100,000 offset
per additional pass. Use the final EMA on every step. Each relative
patch FID is the geometric mean against the same released student.
Average fidelity over the matched routes. Report separate direct-Ay
columns and batch-one latency for the translated routes.

| U | Size | Start | Batch | Updates | Warmup | LR | Min | GiB | 2048² % | RGBA % | RF4 % | JPEG % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0168 | 500M | 162 | 1 | 18400 | 736 | 1.18e-5 | 73.5 | 22.63 | 10.038 | 11.359 | 9.712 | 3.239 |
| 0169 | 500M | 162 | 1 | 18400 | 736 | 1.18e-5 | 73.1 | 22.63 | 10.038 | 11.359 | 9.712 | 3.239 |
| 0170 | 100M | 165 | 2 | 15200 | 608 | 1.3e-5 | 57.9 | 21.91 | 9.98 | 11.283 | 9.572 | 3.257 |
| 0171 | 100M | 165 | 2 | 15200 | 608 | 1.3e-5 | 57.4 | 21.91 | 9.98 | 11.283 | 9.572 | 3.257 |
| 0172 | 100M | 165 | 2 | 15200 | 608 | 1.3e-5 | 71.8 | 22.85 | 9.98 | 11.283 | 9.572 | 3.257 |
| 0173 | 20M | 167 | 2 | 17120 | 688 | 1.6e-5 | 61.9 | 17.69 | 10.076 | 11.256 | 9.471 | 3.245 |
| 0174 | 20M | 167 | 2 | 17120 | 688 | 1.6e-5 | 59.6 | 17.69 | 10.076 | 11.256 | 9.471 | 3.245 |
| 0175 | 20M | 167 | 2 | 17120 | 688 | 1.6e-5 | 72.7 | 18.63 | 10.076 | 11.256 | 9.471 | 3.245 |

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0168 | 0162 | 500M · Matched continuation | -16.4% | -27.4% | -22.1% | -10.5% | -16.0% | +0.59 | -0.0233 | 237.3 | 73.5 |
| 0169 | 0168 | 500M · Match local contrast | -17.0% | -28.0% | -22.7% | -11.0% | -16.7% | +0.41 | -0.0246 | 236.1 | 73.1 |

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0170 | 0165 | 100M · Matched continuation | -12.3% | -21.8% | -17.1% | -5.1% | -12.1% | +0.67 | -0.0180 | 128.0 | 57.9 |
| 0171 | 0170 | 100M · Match local contrast | -12.7% | -22.3% | -17.6% | -6.0% | -13.1% | +0.47 | -0.0193 | 128.2 | 57.4 |
| 0172 | 0170 | 100M · 500M on the student’s own input | -12.1% | -21.3% | -16.8% | -4.6% | -11.0% | +0.66 | -0.0188 | 129.0 | 71.8 |

| Run | Parent | Change | 2× | 4× | 2× & 4× | Ay 2× | Ay 4× | Δ PSNR | Δ LPIPS | ms | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0173 | 0167 | 20M · Matched continuation | -17.6% | -25.9% | -21.8% | -15.5% | -22.9% | +0.42 | -0.0085 | 108.5 | 61.9 |
| 0174 | 0173 | 20M · Match local contrast | -17.9% | -26.2% | -22.1% | -16.2% | -23.4% | +0.24 | -0.0096 | 108.7 | 59.6 |
| 0175 | 0173 | 20M · 500M on the student’s own input | -15.7% | -24.4% | -20.1% | -13.5% | -21.6% | +0.43 | -0.0094 | 112.8 | 72.7 |

### Continuations against the measured parents

| U | Size | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Wan 2× | Wan 4× | Δ 2× | Δ 4× | Net | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Release | 500M | 17.617 | 38.915 | 8.024 | 22.520 | 10.345 | 27.506 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0162 | 500M | 14.440 | 28.013 | 7.021 | 17.246 | 8.468 | 19.330 | -16.27% | -27.10% | -21.87% | +0.535 | -0.02305 |
| 0168 | 500M | 14.497 | 27.973 | 6.945 | 17.032 | 8.481 | 19.370 | -16.42% | -27.39% | -22.10% | +0.587 | -0.02326 |
| 0169 | 500M | 14.380 | 27.625 | 6.909 | 16.955 | 8.428 | 19.242 | -16.96% | -27.96% | -22.66% | +0.406 | -0.02458 |
| Release | 100M | 17.641 | 38.587 | 8.078 | 22.285 | 10.381 | 26.911 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0165 | 100M | 15.113 | 29.234 | 7.429 | 18.471 | 8.915 | 20.541 | -12.21% | -21.74% | -17.11% | +0.638 | -0.01832 |
| 0170 | 100M | 15.066 | 29.150 | 7.441 | 18.500 | 8.911 | 20.557 | -12.27% | -21.75% | -17.15% | +0.667 | -0.01803 |
| 0171 | 100M | 15.021 | 29.109 | 7.383 | 18.303 | 8.878 | 20.381 | -12.69% | -22.29% | -17.63% | +0.471 | -0.01932 |
| 0172 | 100M | 15.051 | 29.326 | 7.467 | 18.640 | 8.943 | 20.660 | -12.09% | -21.27% | -16.81% | +0.655 | -0.01875 |
| Release | 20M | 19.544 | 43.175 | 10.141 | 28.032 | 12.350 | 32.240 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0167 | 20M | 16.177 | 31.564 | 8.465 | 21.470 | 10.014 | 23.704 | -17.57% | -25.61% | -21.69% | +0.394 | -0.00881 |
| 0173 | 20M | 16.179 | 31.407 | 8.469 | 21.419 | 10.013 | 23.580 | -17.55% | -25.92% | -21.85% | +0.416 | -0.00849 |
| 0174 | 20M | 16.184 | 31.530 | 8.393 | 21.230 | 9.970 | 23.473 | -17.91% | -26.16% | -22.14% | +0.238 | -0.00961 |
| 0175 | 20M | 16.520 | 32.166 | 8.661 | 21.774 | 10.267 | 24.105 | -15.65% | -24.37% | -20.13% | +0.433 | -0.00938 |

### Allocation change

At 12:14 UTC the remaining allocation changed to about an hour.
Complete the primary round 20 screens. Skip additional continuations,
repeated native corruption and the expanded round 20 matrix. Freeze
selection on the round 19 models with full Axis confirmation and the
compression check. Reserve the remaining time for restoring the manual
detail response and validating the exports. Runs 0173 and 0174 shared
their GPUs for part of training with round 21. Keep measured time
for accounting only.

### Decision

In the three tables headed Run, Parent identifies the matched control.
Start in the schedule is the actual initialization. The .85 contrast
term improves the pooled reduction relative to release by .56, .48
and .29 percentage points over the unchanged continuations. LPIPS
also improves, at a cost of .181, .196 and .178 dB respectively.
The 500M teacher slightly improves LPIPS for both smaller students
but reduces the patch FID gain by .34 and 1.72 percentage points.

Keep local contrast as a candidate for a future controlled comparison.
The small differences here lack the full 1,000-image, compression,
manual control and generated-input checks completed on the selected
family. Keep the release choice fixed.

## Round 21 · manual detail calibration, 2026-12-25

The upscalers learned the automatic path. The control study in round 17
showed that its new features can weaken the response to the old manual
projection. Restore the change in detail on the three round 19 EMAs
while fixing their automatic predictions. Test two response scales for
500M. Prefer the scale with a monotone, useful response near the released
range at both 2× and 4×. Consider level errors, clipping and the guidance
response as well.

Use [calibration_v22](calibration_v22.py) with 2,000 updates per run,
seed 19590, a peak rate of 3e−4, 96 warmup steps and .96 EMA every
eight updates. Use single-pass 512² crops on the training mix. With
identical inputs and noise, take a released student's guided minus
automatic output in the first 32 Ay channels. Multiply by the specified
gain. Train just the four HFF projection tensors to reproduce this
difference relative to the recursive student's own automatic output.
Use absolute deviation divided by the original residual scale. Skip
the decoded term, feature losses and critic. No benchmark image enters
calibration.

Each pair passed the smoke test before training. Runs 0176 and 0177
shared GPUs 5 and 6 with 0173 and 0174. Runs 0178 and 0179 use GPUs 2
and 3 after 0170 and 0171. The primary test uses the standard Axis
192 release RF1 renderer, seed 917, per-index enlargement noise,
guidance 1, null HFF, EMA and High. Both patch FIDs in each row are
also the parent values. The latency column records the actual test
conditions. Do not use the shared-device rows for speed comparisons.

| U | Parent | Size | Batch | Gain | Minutes | GiB | FLUX.2 2× | H3 4× | Δ dB | Δ LPIPS | ms 2× / 4× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0176 | 0165 | 100M | 2 | 1.17 | 6.25 | 5.42 | 7.4293 | 29.2337 | 0.000 | 0.00000 | 257.6 / 269.6 |
| 0177 | 0167 | 20M | 2 | 1.17 | 2.27 | 2.17 | 8.4648 | 31.5635 | 0.000 | 0.00000 | 219.3 / 219.8 |
| 0178 | 0162 | 500M | 1 | 1.17 | 5.63 | 11.72 | 7.0207 | 28.0133 | 0.000 | 0.00000 | 211.8 / 240.4 |
| 0179 | 0162 | 500M | 1 | 1.32 | 5.59 | 11.72 | 7.0207 | 28.0133 | 0.000 | 0.00000 | 213.4 / 241.7 |

Every pair had identical patch FID and whole FID. PSNR and LPIPS
were unchanged. The verified exports preserve every default parameter
and all nine per-image measurement arrays in both Axis screens.
Only the two weights and two biases in the manual projection changed.

### Manual response on the public runtime

Use released one-call translation, the public CPU draws and High.
For each scale use the same 32 evenly spaced Axis examples in each
of three groups, direct Ay, H3 and FLUX.2. At 4× set the same label
on both calls. The span is mean decoded normalized Immerkaer at .90
minus that at .25. Retained averages the group ratios to Steppe 2.0.
Minimum monotonicity is the lowest fraction of images in a group with
strict increases over .25, .55, .80 and .90 at guidance 1. Level MAE
compares the four group means with their release counterparts.
Guidance Δ is the response to 1 → 1.6 at .90. Compare clipped pixel
fractions at this upper setting to release in percentage points.
The PSNR change compares .90 at guidance 1 to automatic detail on
the same candidate.

| Size | U | Gain | Scale | N | Stock span | New span | Retained | Min monotone | Level MAE | Guidance Δ | Clip Δ pp | PSNR .90 vs null |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100M | 176 | 1.17 | 2× | 3 | 0.274 | 0.258 | 94.2% | 100.0% | 0.0133 | 0.036 | -0.108 | -0.28 |
| 100M | 176 | 1.17 | 4× | 3 | 0.551 | 0.528 | 95.8% | 100.0% | 0.0339 | 0.052 | -0.228 | -0.44 |
| 20M | 177 | 1.17 | 2× | 3 | 0.261 | 0.244 | 93.4% | 100.0% | 0.0198 | 0.034 | -0.113 | -0.31 |
| 20M | 177 | 1.17 | 4× | 3 | 0.535 | 0.489 | 91.4% | 100.0% | 0.0225 | 0.047 | -0.199 | -0.43 |
| 500M | 178 | 1.17 | 2× | 3 | 0.281 | 0.159 | 56.3% | 100.0% | 0.0492 | 0.005 | -0.102 | -0.10 |
| 500M | 178 | 1.17 | 4× | 3 | 0.541 | 0.364 | 67.3% | 100.0% | 0.0942 | 0.010 | -0.238 | -0.21 |
| 500M | 179 | 1.32 | 2× | 3 | 0.281 | 0.191 | 67.6% | 100.0% | 0.0400 | 0.006 | -0.104 | -0.13 |
| 500M | 179 | 1.32 | 4× | 3 | 0.541 | 0.420 | 77.7% | 100.0% | 0.0786 | 0.011 | -0.240 | -0.26 |

Use 0179 for 500M, 0176 for 100M and 0177 for 20M. The higher 500M gain retains 67.6% and 77.7% of the
released slider span at 2× and 4×, compared with 56.3% and 67.3% for
0178. It also gives smaller level errors. Every tested image showed a
strictly increasing response across the four settings. The 100M and
20M models retain 91–96% of the original span. Expect a narrower range
and weaker guidance response on 500M. Use automatic detail for the
benchmark operating point.

[Public runtime, restoration, transparency and weight checks](../../reports/ayvae/recursive.md) cover the selected exports. [The artifact inventory](artifacts.json) records all three private R2 prefixes and file digests.

## Final recipe

### What to ship

Use the three one-step upscalers with the existing Steppe 2.0 translators,
the existing AyVAE and the unchanged public sampling interface.
[Results, checksums and recovery](../../reports/ayvae/recursive.md)
and [the optional translator candidates](../../reports/ayvae/recursive_components.md)
are separate. The translator experiments measured real improvements in
some chains. They are unnecessary for the selected default. Leaving the
translator alone also preserves the original 1× path.

### Model and inference

The 500M model starts from `ayvae_rf_v1`. The 100M and 20M start from
`ayvae_dmd_100_double_v1` and `ayvae_dmd_20_double_v1`. The networks have
502,696,800 / 102,556,032 / 20,277,160 parameters. Preserve the original
48 channels, stride eight, calibration tensors, condition embeddings and
single flow prediction with its bilinear baseline. Each call doubles both
dimensions. Translate once if necessary, stay in Ay latent space for all
doublings and decode only the final result. There is no new network at
inference.

Use the released one-call translator, guidance 1, automatic detail
(null HFF), High and independent unit Gaussian starts. Use zero translator
opacity noise. In the research benchmark the translator seed is 917.
The first enlargement uses the image index and each subsequent seed
adds 100,000. Keep public CPU draws separate from research CUDA draws.
The four-call translator also works with the same upscaler.

### Data and self-conditioning

- Freeze all native encoders, translators and AyVAE. Store outputs of
  both released translator versions for all eleven spaces, plus direct
  Ay examples. Screen benchmark and holdout images out of every source.
  Combine 4klsdb, ReLAION, Danbooru and Prism. Keep 512², 768² and 1024²
  scenes, original 2048² photos and transparent examples. The delivered
  plans use 512² output crops. [Input preparation](instruction.md#inputs)
  and [exact mixture](runs/run_0162.py) give the separate source weights.
- Draw the supervised pass with probabilities .80, .14, .06. For the
  latter two, start at quarter or eighth scale and have the current
  student make the preceding predictions with fresh noise and stopped
  gradients. Align the terminal crop with the true target. Reuse the
  student at every depth. A perceptual loss can then reward useful
  texture without accumulating the previous predictions' mistakes.
- Include real native decode and re-encode errors, previous upscales,
  simulated latent disturbances and alpha examples. On eligible opaque
  first and second passes, perturb the normalized 32 color channels
  with probability .21, maximum noise coefficient .12 and signed
  local contrast coefficient up to .15. Keep opacity intact.
- In the continuation, substitute a native decode, variable JPEG quality,
  native re-encode and released translation for about 3.2% of draws.
  This addresses the large FLUX.2 compression regression on the clean
  recipe. Keep the held-out quality-72 test separate.

### Objective and optimizer

Decode the terminal prediction with frozen High and backpropagate
through it. Use .65 times signed RGB L1 and .25 times the perceptual
term with normalized VGG features, Gram coefficient .6 and a unit
penalty on the mean residual over the 16×16 synthesis grid. Shift the
two images together over 16 offsets per axis for feature comparisons.
The feature critic ramps to .01 generator weight. Apply the DINOv2
moment loss at .5 for 500M and .2 for both smaller models.
For transparent layers, compare random-background composites and
supervise opacity. See [training](training_v1.py), [scale sampling](detail_v25.py),
[depth](deep_v21.py) and [the drift penalty](feedback_v23.py).

For drift, average the predicted and real RGB over 2×2 pixels to
return to the preceding resolution. Compare their error to the error
of the preceding decoded input, detached. Pool both signed errors
over 2², 8² and 32² regions before taking magnitudes. Penalize the
positive part of current magnitude minus .8 times preceding magnitude
with weight .6. This targets growing coarse errors without asking the
student to reproduce every artifact.

Use BF16 autocast with AdamW, betas .9 and .99, weight decay .01 and
global gradient norm limit 1. Train each size independently. The first
stage starts from the release, then initialize the continuation from
the corresponding EMA. Use seeds 63977 and 90101. Warm up for about
3.5% and 4%, hold until 45%, then decay linearly to 1% of peak rate.
Update the .99 EMA every eight steps.

| Size | Batch | Initial run | Updates | Peak rate | JPEG continuation | Updates | Peak rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500M | 1 | [0154](runs/run_0154.py) | 39,200 | 3e−5 | [0162](runs/run_0162.py) | 26,400 | 1.6e−5 |
| 100M | 2 | [0155](runs/run_0155.py) | 40,000 | 3.5e−5 | [0165](runs/run_0165.py) | 27,840 | 1.8e−5 |
| 20M | 2 | [0158](runs/run_0158.py) | 48,800 | 4e−5 | [0167](runs/run_0167.py) | 32,800 | 2.1e−5 |

Calibrate the manual control separately. Keep all other tensors
fixed, including the embedding for automatic detail. Match the change
in the released student's output when the user sets an explicit HFF,
using the same noise and inputs for the automatic and guided calls.
[Round 21](#round-21--manual-detail-calibration-2026-12-25) reports
the settings, independent slider checks and default-path verification.

### Decisions and open questions

On full clean Axis v1 1k at 1024² with the sampler above, geometric
mean patch FID over H3, FLUX.2 and Wan falls 27.74% / 21.28% / 28.67%
at 2× and 48.84% / 43.30% / 47.25% at 4× against released Steppe 2.0
at the same size, in descending size order. All six direct Ay routes
improve too. Prioritize 500M for quality. Use 100M or 20M where model
size and inference time dominate.

- Training with the released translations helped most when those same
  translators were used at inference. Changing both components can cost
  standalone fidelity. Keep the optional translator exports separate.
- Earlier predictions from the current student help it learn to correct
  typical errors. Projecting away more of their residual increased PSNR
  but worsened both patch FID and LPIPS. Increasing the weight on third
  and fourth passes can trade away 2× quality.
- Clean training alone did not protect against compression. The small
  JPEG mixture gave a much better balance. Severe H3 noise still needs
  work. Watch per-image LPIPS regressions, especially for 20M.
- Validate all release combinations on a disjoint full set and extend the
  native Steppe 1.x comparisons. Use independent samples and real photos
  for difficult faces, text, repeated texture and transparency. The 16×
  zoom evaluates stability. It cannot verify newly synthesized detail.
