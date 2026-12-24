# q013 · Which part of Taiga benefits from fine-tuning?

2026-12-24 · Asked by the project owner · Answered

## Question

Given the released Steppe translator and AyVAE RGB decoder, how
much improvement comes from tuning the translator, the RGB decoder
or both together? The source VAE encoder stays frozen in every case.

## Answer

On Axis v1 1k, most of the extra patch FID gain comes from training
the translator through the frozen RGB decoder. At the same peak LR of 6e−6, translator-only
captures 96% of the joint improvement on H3 and 77% on FLUX.2. At
2e−5 the translator with a frozen RGB decoder reaches 1.2806 and 0.4712,
compared with 1.3311 and 0.4689 for joint training at 6e−6. The
higher-rate translator wins on both reserved comparisons. Confidence
is strongest about the direction of the translator benefit. We tested
one training seed and only the translator at the higher rate.

[Full results and controls](../../reports/vaes/taiga_components.md)

## Decision

For a new latent space with a strong Steppe base, screen RGB
fine-tuning of the translator with Ay frozen at peak LR 2e−5.
Compare against joint training for fidelity. If training both parts,
keep them together. Combining separately tuned components yields
1.6191 and 0.5600 on Axis against 1.5864 and 0.5412 originally.

## Evidence

All Axis rows use 1,000 native posterior means per source at 1024²,
raw BF16, seed 917, and no HFF. Q013 uses four corrected calls with
shift 1.25, correction 0.55 and unit noise. The two sources are H3
then FLUX.2 throughout. The [round log](q013_taiga_components/log.md)
includes the matched baselines and timings.

AR12 [round 5](../ar12_taiga/log.md#round-5-results) compared tuning
the RGB layers with tuning both parts in one-call decoders. The Medium
pair went from 1.9786 and 0.7439 patch FID to 1.9353 and 0.7208 with
only the RGB layers trainable, or 1.6741 and 0.6241 with both trainable.
The runs had equal duration and different step counts.

AR12 [round 8](../../reports/vaes/taiga_objectives.md#where-should-the-rgb-gradient-enter-the-flow)
trained only the translator in 0052/53 with an Ay velocity objective.
The RGB layers match the original teacher bit for bit. Both modules
received RGB supervision in 0056/57, with a different learning rate and
crop schedule. That comparison mixes several changes.

## Matched follow-up

The owner approved one additional comparison on eight RTX 5090s
after the 24-hour AR12 budget. This is a separate study. It leaves the
216 AR12 runs, locked efforts and frontier unchanged.

The [protocol](q013_taiga_components/instruction.md) holds training
examples, crops, noise schedule, 5,600 updates and RGB losses fixed.
All 20,717 crops per arm matched by digest within each source. With
only the decoder trainable, patch FID reached 1.5558 and 0.5370 on
Axis and got worse on both reserved comparisons. On 1,000 reserved
4KLSDB photos under the same settings, the original pair scored
1.4277 and 0.5481. The higher-rate translator-only arm scored 1.1636
and 0.4839 versus 1.2776 and 0.4968 jointly. Joint training retained
0.019 and 0.063 dB more PSNR.

This comparison uses the common base-model architecture. The
selected High models use different samplers and the selected FLUX.2
predictor is larger. Their component swaps test compatibility after
training. Their best frozen-decoder learning rates remain unknown.
