# Q013 · One matched training comparison

2026-12-24 · [Question](../q013_taiga_components.md) ·
[Protocol](instruction.md) ·
[Analysis](../../../reports/vaes/taiga_components.md)

## Training

The owner approved a separate follow-up after AR12 closed. The eight
single-device jobs began at 13:35:57 UTC and all had saved their raw
weights by 14:01:32. The graph warmups ran at zero rate and tested every
geometry. Both sources used the same 20,717 crop draws in 5,600 optimizer
steps. All input digests agree within each source, including native code
fields, pixel values, origins and geometry order. All initial and final
random states match, and the inactive weights remain unchanged.

## Round 1

For H3 use the AR12 0056 initialization and for FLUX.2 use 0057.
All entries use native means at 1024², full Axis v1 1k, BF16 eager,
no HFF, raw weights and four corrected calls at shift 1.25, correction
0.55, unit noise and seed 917. Median batch-one latency in ms on
one RTX 5090. Each active arm starts from the original pair.

| Encoder | Weights updated | Peak LR | Patch FID ↓ | PSNR ↑ | ms | GPU min |
|---|---|---:|---:|---:|---:|---:|
| H3 | Original pair | — | 1.5864 | 29.913 | 195.94 | 0 |
| H3 | Translator | 6e−6 | 1.3420 | 30.730 | 198.91 | 20.32 |
| H3 | Ay decoder | 6e−6 | 1.5558 | 30.000 | 197.82 | 20.89 |
| H3 | Both | 6e−6 | 1.3311 | 30.917 | 205.80 | 24.91 |
| H3 | Translator | 2e−5 | 1.2806 | 30.920 | 199.27 | 20.55 |
| FLUX.2 | Original pair | — | 0.5412 | 35.808 | 196.28 | 0 |
| FLUX.2 | Translator | 6e−6 | 0.4858 | 36.316 | 196.19 | 20.17 |
| FLUX.2 | Ay decoder | 6e−6 | 0.5370 | 35.560 | 210.85 | 20.80 |
| FLUX.2 | Both | 6e−6 | 0.4689 | 36.417 | 203.48 | 24.80 |
| FLUX.2 | Translator | 2e−5 | 0.4712 | 36.396 | 196.66 | 21.21 |

## Verification

All eight GPUs were released by 14:16:05 UTC, within the extension
approved at 13:32:46. The study completed 32 full evaluations. Each
one covered all 1,000 images. The same eight component pairs per
source were evaluated on Axis and on reserved 4KLSDB photos.
The latter check gave 1.1636 and 0.4839 for the higher-rate
translator-only pair, against 1.2776 and 0.4968 for the joint pair
and 1.4277 and 0.5481 at initialization. The sampler, HFF setting
and precision are the same as above. [Numeric archive](results.json)

## Decision

Train through a frozen Ay readout in the first RGB comparison.
At the matched rate this gives nearly all of the H3 patch FID gain
and most of the FLUX.2 gain. At 2e−5 it leads H3 and is within one
local standard error of joint training on FLUX.2. A separate learning
rate sweep for joint training and independent training seeds would
be needed to choose an optimum. Keep the two components of any joint
solution together. All AR12 deployment choices remain unchanged.
