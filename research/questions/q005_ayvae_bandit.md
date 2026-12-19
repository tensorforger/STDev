# q005: Can BanDiT replace the small Steppe–AyVAE students?

2026-12-17 · Asked by the user · Answered for the proposed sizes.

## Answer

**Keep the independent compact students.** At 512→1024, the proposed RGBA tiny student costs 0.412 TFLOP per call. Even an impractical BanDiT variant retaining just one 64-wide head and one MLP channel per block costs 0.543 TFLOP. Matching medium requires cutting 84.85% of prunable work throughout the model. Confidence is high about this geometry. Quality and speed at moderate pruning remain open. The user chose to stop here given the size mismatch.

## What is different from AR11?

[BanDiT, §§4–5](https://arxiv.org/pdf/2612.25139#page=4) estimates how much each head or MLP channel changes the final latent through all sampler calls. It builds one nested removal order, allows different budgets by time, and distills a budget-conditioned adapter on a frozen backbone. The trained adapter matters. In [Table 1](https://arxiv.org/pdf/2612.25139#page=11), the paper's scheduled 40% setting gives ImageNet FID 2.32 with it and 192.31 without it. Constant 40% gives 7.37 with the adapter. [Appendix A.7–8](https://arxiv.org/pdf/2612.25139#page=21) reports 1.18× batch-one speedup for DiT-XL/2 on A6000, excluding decoding, and a separate two-call flow-model experiment that prunes the first call. A one-call student has no later dense call to recover detail.

[AR11 round 9](../ar11_ayvae/log.md#round-9-results) tried sharing structured prefixes while jointly training several sizes. Its best shared variant, 0033, reached 4.0509 / 6.7804 medium / tiny patch FID. [Round 14](../ar11_ayvae/log.md#round-14-results) used pruned initialization from an already distilled one-call teacher, independent updates, shared targets and paired distribution matching. The 0053 pair reached 2.7983 / 4.1085 versus 2.8858 / 4.1442 with scratch initialization, 0052. Axis v1 1k, raw, one call, T1, seed 0, no HFF. These are RGB proxy results. Teacher costs and training exposure differed across rounds. Neither round tested the paper's ranking.

## Geometry check

I counted the [actual RGBA model](../../src/stdev/pipelines/ayvae/model.py) and adapted [AR11’s proposed sizes](../ar11_ayvae/log.md#production-size-geometry-check) to the same 48 channels and HFF path. A second count over the shapes of the convolution and linear modules on the PyTorch meta device matched. This is an operation count, independent of the weights. All rows use one call with one source encoding and no VAE. A four-call trajectory repeats the work.

| Width × depth, source and condition widths | Parameters before folding | TFLOP per call |
|---|---:|---:|
| Base 1152 × 24, 640 and 512 | 502.30M | 12.977 |
| Base with 40% of prunable work removed | Full weights retained for elastic use | 7.907 |
| Base with one head and 64 MLP channels per block | — | 0.657 |
| Base with one head and one MLP channel per block | — | 0.543 |
| Proposed medium 576 × 16, 320 and 512 | 102.16M | 2.222 |
| Proposed tiny 256 × 14, 192 and 256 | 20.15M | 0.412 |

Following [Appendix B.1](https://arxiv.org/pdf/2612.25139#page=24), count two FLOPs per multiply-add and three per softmax entry. Per target token, one Steppe head costs 8 × 1152 × 64 + (4 × 64 + 3) × 64 for projection and local 8×8 attention. One MLP channel costs 4 × 1152 + 18 including the [depthwise 3×3 convolution](../../src/stdev/pipelines/flux2/model.py). There are 16,384 tokens, 432 heads and 110,592 MLP channels. The prunable total is 12.674 TFLOP. The fixed source path, stem, conditioning and output cost 0.303 TFLOP. The estimates omit adapter overhead, other elementwise work and hardware padding. Even eliminating all prunable parameters would leave 118.7M parameters before fixed-time folding. Dynamic budgets retain the full checkpoint.

The authors' [repository](https://github.com/WalterSimoncini/bandit) contained only the README at review time. No Steppe saliency run, adapter training or latency benchmark was performed. The queued GPU probe was cancelled before it acquired the encoder. If a faster large model becomes a goal, compare modest pruning of the [four-call sampler](../../src/stdev/pipelines/ayvae/sampling.py) against fewer dense calls at matched measured latency. Recalibrate on mixed RGBA data and inspect text, textures and alpha separately. Keep this outside the current post-training budget.
