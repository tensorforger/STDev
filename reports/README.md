# Reports

Detailed results: setups, tables, numbers, decisions, script entry points. `CONTEXT.md` summarizes them; research
phase logs (`research/*/log.md`) hold the round-by-round evidence. Status: **current** (describes released / default
work), **reference** (still valid knowledge, not the current line), **superseded** (replaced by a later report),
**legacy** (code removed in the restructure; tag `pre-restructure`).

## AyVAE Steppe (`ayvae/`)

| Report | Date | Status | Content |
|---|---|---|---|
| [Steppe-AyVAE-Recursive](ayvae/recursive.md) | 2026-12-25 | current | AR13 one-step 500M, 100M and 20M candidates with released translators. Full Axis 1k at 2× and 4×, artifact resistance, manual detail and private recovery. |
| [AR13 component study](ayvae/recursive_components.md) | 2026-12-25 | reference | Frozen AyVAE, joint and separate tuning of translators and one-step upscalers, component exchanges, H3 and FLUX.2 2× and 4× results. |
| [Steppe 2.0 release benchmark](ayvae/release_benchmark.md) | 2026-12-21 | current | Axis 1k 2× quality and latency for 18 AyVAE paths, 34 paired 1.x and 2.0 paths and four extra H3 settings. Includes isolated timing for all 22 translators and a 16 MP VRAM check. |
| [Fixed-grid fine-tune](ayvae/grid_finetune.md) | 2026-12-18 | current | 30 minutes on eight GPUs, paired low-step Axis v1 results and the tuned weights. |
| [AyVAE noise distributions](ayvae/noise_sampling.md) | 2026-12-18 | current | Matched continuous, plateau, endpoint and grid fine-tunes with full Axis and velocity diagnostics. |
| [AyVAE initial noise](ayvae/initial_noise.md) | 2026-12-18 | current | Eight full Axis samplers, paired edge errors and seed selection on 30 crops. |
| [AyVAE edge fine-tune](ayvae/edge.md) | 2026-12-18 | current | One-hour eight-GPU endpoint run, final raw and EMA Axis results and R2 artifacts. |
| [AyVAE one-step RF](ayvae/rf.md) | 2026-12-18 | current | Guided single-step teacher candidate, full Axis comparison and generation speed. |
| [AyVAE compact students](ayvae/compact.md) | 2026-12-18 | current | Five-hour pruned one-step runs, 80/20 shared targets, full Axis curves and measured latency. |
| [Compact DMD](ayvae/dmd.md) | 2026-12-18 | current | Paired control and three DMD strengths per one-step student. |
| [FLUX.2 to Ay RGB pilot](ayvae/flux_translator.md) | 2026-12-18 | current | Four sizes, direct compact training and the 2026-12-19 multiresolution production candidate. |
| [Qwen Image 2.1 to Ay RGBA](ayvae/qwen_translator.md) | 2026-12-19 | current | 102M two-hour transfer, Axis 1k, layer transparency, noise, paired High/Medium latency and ten-minute RF self-distillation. |
| [Ming Image 0.2 to Ay RGBA](ayvae/ming_translator.md) | 2026-12-19 | current | 102M two-hour transfer, Axis 1k and held-out layer fidelity across 16 settings. |
| [Eight compact RGB translators](ayvae/rgb_translators.md) | 2026-12-19 | current | Two-stage transfer, native references and seven Axis sampler configurations per source. |
| [Translator release pairs](ayvae/translator_release.md) | 2026-12-20 | current | 11 VAE bases and one-step students, 44 High and Medium comparisons with native references, R2 keys. |
| [pretrain](ayvae/pretrain.md) | 2026-12-18 | current | Completed 502M RGBA pretrain, validation against the scaling fit, and eight Axis 1k samplers with raw and EMA weights. |
| [Internals at hour 20](ayvae/internals.md) | 2026-12-17 | reference | Head and block removals, 2×2 attention, texture responses and opacity in the 502M RGBA model. |
| [scaling](ayvae/scaling.md) | 2026-12-16 | reference | Eight one-hour mixed RGBA trials, Axis 1k and measured seven-GPU throughput for a 48-hour base pretrain. |
| [ar11_recipe](ayvae/ar11_recipe.md) | 2026-12-15 | reference | AR11 training recipe for three AyVAE upscalers and two translators, including schedules, cost and production checks. |
| [ar11_pipeline](ayvae/ar11_pipeline.md) | 2026-12-15 | reference | AR11 results across 15 rounds. Sampling, pruning, distribution matching and Qwen Image 2.1 / FLUX.2 translation. |

## FLUX.2 upscaler (`flux2/`)

| Report | Date | Status | Content |
|---|---|---|---|
| [pretrain](flux2/pretrain.md) | 2026-11-23 | current | 192M, 24 h, raw patch_fid 1.69; LR decay essential |
| [rf_distillation](flux2/rf_distillation.md) | 2026-11-24 | current | 1-step 192M student, 1.76 |
| [small_student](flux2/small_student.md) | 2026-11-24 | current | 20.2M 1-step student, 2.21 |
| [comparison_benchmark](flux2/comparison_benchmark.md) | 2026-11-25 | current | vs FlowUpscaler, SPAN, SesquiLSR, VOSR, Hildegard, bicubic |

Pipeline how-to (code map, commands, pitfalls, throughputs): `docs/pipelines/flux2.md`.

## Wan 2.1 upscaler (`wan2_1/`)

| Report | Date | Status | Content |
|---|---|---|---|
| [pretrain](wan2_1/pretrain.md) | 2026-11-16 | current | 222M, 45.7 h, fid_patch 2.76 (wan_eval_1000) |
| [rf_distillation](wan2_1/rf_distillation.md) | 2026-11-18 | current | 1-step student from 40k offline pairs, 2.87 |
| [small_students](wan2_1/small_students.md) | 2026-11-19 | current | size ladder 19.5M -> 0.52M; ~2M beats bicubic |
| [comparison_benchmark](wan2_1/comparison_benchmark.md) | 2026-11-20 | current | vs spacepxl, SPAN, Real-ESRGAN, latent upscalers |

## H3 -> FLUX.2 translator (`h3_translator/`)

| Report | Date | Status | Content |
|---|---|---|---|
| [pretrain](h3_translator/pretrain.md) | 2026-11-28 | superseded by multires_finetune | 192M from Steppe-Flux.2, 1.57; 1-step 1.67 |
| [resolution_glitches](h3_translator/resolution_glitches.md) | 2026-11-28 | reference | colour glitches at resolutions other than 1024 |
| [residual_distributions](h3_translator/residual_distributions.md) | 2026-11-28 | reference | cross-VAE residual target is not the cause |
| [weight_editing](h3_translator/weight_editing.md) | 2026-11-28 | reference | weight-space editing of glitch neurons |
| [finetune_variants](h3_translator/finetune_variants.md) | 2026-11-30 | reference | four 30 min fine-tunes |
| [finetune_glitch_check](h3_translator/finetune_glitch_check.md) | 2026-11-30 | reference | only multi-resolution training fixes the glitches |
| [multires_finetune](h3_translator/multires_finetune.md) | 2026-11-30 | current | multi-resolution fine-tune 1.64, 1-step 1.70, glitches gone |
| [border_errors](h3_translator/border_errors.md) | 2026-12 | reference | narrow edge error at 1024 (translator and upscalers) |
| [border_multires](h3_translator/border_multires.md) | 2026-12 | current | border defect at non-64-aligned resolutions; workaround |

## MiniMax-H3 video upscaler (`h3_video/`)

| Report | Date | Status | Content |
|---|---|---|---|
| [ar08_research](h3_video/ar08_research.md) | 2026-12-04 | current | AR8: 2x space + 2x time recipe, 60M at 60 min patch_fid 9.19 / fvd 42.4 (trilinear 13.81 / 96.9) |
| [pretrain](h3_video/pretrain.md) | 2026-12-06 | current | 259M, 24 trainer-hours, AR8 square joint benchmark on 1,000 clips. Final raw patch FID 6.62, FVD 29.50, motion FVD 125.10. |
| [rf_distillation](h3_video/rf_distillation.md) | 2026-12-06 | current | AR8 raw students. One step patch FID / FVD 7.99 / 44.42, two steps 7.49 / 38.45, four steps 7.55 / 36.23. |

## VAEs (`vaes/`)

| Report | Status | Content |
|---|---|---|
| [Taiga v1 selections](vaes/taiga.md) | current | 2026-12-24 · Six H3 Image and FLUX.2 decoders, frozen choices, independent confirmation, deployment and R2 recovery |
| [Taiga v1 verification](vaes/taiga_verification.md) | current | 2026-12-24 · Axis and reserved scores, paired changes, decoder seed variation, timings, corrected tiling and six hashes |
| [Taiga training recipe](vaes/taiga_recipe.md) | current | 2026-12-24 · AR12 shared architecture choices, training losses, inference and tiling |
| [Taiga component comparison](vaes/taiga_components.md) | reference | 2026-12-24 · Q013 matched translator-only, Ay decoder-only and joint RGB training on H3 and FLUX.2. Frozen weights and component swaps |
| [Taiga on generated latents](vaes/taiga_generated.md) | reference | 2026-12-24 · Native generator outputs, matched crops and re-encoding controls, separate from Axis reconstruction. Arithmetic precision near tile joins |
| [Taiga decoder transfer](vaes/taiga_transfer.md) | reference | 2026-12-23 · AR12 first five rounds, frozen H3 and FLUX.2, direct AyVAE transfer, feature critics and one-pass tuning. 2026-12-24 updates on cross-encoder transfer, input calibration, training crops and data mix. Matched velocity and RGB budgets and readout swaps |
| [Taiga training losses](vaes/taiga_objectives.md) | reference | 2026-12-23 · AR12 rounds 6–9, DINOv2 moments, RGB supervision through the last flow call and preview compression. 2026-12-24 updates on gradient depth, DINOv2 moments and critics, mixtures and grid penalties |
| [Taiga context and sampling](vaes/taiga_context.md) | reference | 2026-12-23 · AR12 rounds 10–12, grid bias, Medium capacity, token critics and two-call calibration. 2026-12-24 updates on crop borders, retraining at two calls, predictor width, RGB readout quality, sampling noise, three-call timing and per-image fidelity. Squared RGB error by spatial scale on both sets |
| [Taiga inference](vaes/taiga_inference.md) | reference | 2026-12-24 · Low channel reduction, subpixel kernels, E4M3 projections and keeping global state during 4K and 8K tiled decoding |
| [all_vaes_test](vaes/all_vaes_test.md) | reference | 8 VAEs + tiny VAEs: statistics, roundtrip, frame rules, speed |
| [flux2_vae_speed](vaes/flux2_vae_speed.md) | reference | FLUX.2 VAE throughput (encode / decode, compile) |
| [ming_image_vae_check](vaes/ming_image_vae_check.md) | reference | Ming-Image 0.2 VAE vs Qwen-Image 2.1 problems |
| [kvae_2d_3_0_roundtrip](vaes/kvae_2d_3_0_roundtrip.md) | reference | KVAE-2D-3.0 vs FLUX.2 roundtrip |
| [ar09_vae](vaes/ar09_vae.md) | current | [Training recipe](../research/ar09_vae/log.md#final-recipe-and-open-questions), Axis reconstruction, tile margins and data audit |
| [ar09_noise](vaes/ar09_noise.md) | current | AR09, FLUX.2 and Qwen-Image 2.1 decoder sensitivity to latent errors |
| [ar09_worst](vaes/ar09_worst.md) | current | Adversarial RGB roundtrips, periodic patterns and bounded photo changes |
| [image_vae_roundtrip](vaes/image_vae_roundtrip.md) | current | 2026-12-15: all 15 image VAE rows (3 AyVAE decoders, FLUX.2 full / small / tiny, 9 others) on Axis v1 1k in one pipeline: patch FID, FID, PSNR, LPIPS, ΔE00, color shift, time, memory |
| [imagenette_linear_probe](vaes/imagenette_linear_probe.md) | current | Imagenette 256² RGB classification across all 15 roundtrip rows. AyVAE 71.11% on spatial means and 75.34% on the full grid, FLUX.2 67.29% and 76.10% |
| [imagenette_dit](vaes/imagenette_dit.md) | current | 256² RGB Imagenette, 16×16 grid and matched 30,720-update DiTs. Generation FID for H3 117.01, KVAE 122.53, FLUX.2 128.50 and AyVAE teacher 145.76 |
| [imagenette_steppe](vaes/imagenette_steppe.md) | current | Matched Steppe 128→256 on Imagenette, 32,768 updates. FLUX.2 8.144 FID, KVAE 8.324, AyVAE teacher 8.819. Paired comparison with FLUX.2 |
| [ar09_generation](vaes/ar09_generation.md) | current | Matched 30-minute and five-minute DiTs on frozen VAE representations |
| [ar09_frozen_decoders](vaes/ar09_frozen_decoders.md) | current | Frozen KVAE encoders with local WiT decoders, normalization, fixed Steppe and DiT predictions, short joint tuning |
| [ar09_responses](vaes/ar09_responses.md) | current | One-hour WiT continuations, encoder unfreezing, noise and Steppe denoising, DiT detail swaps and posterior sampling |
| [ar09_distillation](vaes/ar09_distillation.md) | current | Frozen 0133 codes, RGB and hidden supervision, fast decoder families and live preview checks |
| [ar09_steppe](vaes/ar09_steppe.md) | current | 2× prediction from frozen AR09 latents and matched Steppe evaluation |
| [ar10_rgba](vaes/ar10_rgba.md#2026-12-14--ar10-summary-after-seven-rounds) | current | Final AR10 comparison of 0042 (16 alpha codes) and 0041 (8). [Production handoff](../research/ar10_rgba/handoff.md) · [All measured runs](vaes/ar10_rgba.csv) |
| [production](vaes/production.md) | current | Steppe RGBA V1, RGB and opacity teachers, WiT and preview. [Decoder metrics](vaes/production.csv) · [30-minute DiTs against FLUX.2 and KVAE](vaes/production.md#2026-12-14--rgb-generation-against-flux2-and-kvae) · [Restore and inference](../docs/pipelines/vae.md#use-the-trained-v1-models) |
| [flux2_small_decoder_tiling](vaes/flux2_small_decoder_tiling.md) | reference | tiled-decode color shift cause, anchored-GroupNorm tile-exact file, fine-tune probes and options |
| [flux2_lowvram_decoding](vaes/flux2_lowvram_decoding.md) | reference | 4096² decoding: native, tiled, TAEF2, our local decoder; VRAM / latency / tone drift |

## Strategy (`strategy/`)

| Report | Status | Content |
|---|---|---|
| [vae_demand_priorities](strategy/vae_demand_priorities.md) | reference | which VAEs to support first (external agent report; its `research/*.py` scripts were never in this repo) |
| [multi_vae_vs_single_vae](strategy/multi_vae_vs_single_vae.md) | reference | per-VAE models beat one shared model on all 9 VAEs |
| [hf_downloads.csv](strategy/hf_downloads.csv) | current | HF download / like counters of all TensorForger repos, snapshot every 6 h (`scripts/analysis/hf_downloads/snapshot.py`, systemd user timer `hf-downloads-snapshot` on the workstation) |

## Legacy (`legacy/`, AR1 era FLUX.2 SFT line, code in tag `pre-restructure`)

| Report | Content |
|---|---|
| [flux_three_stage_pretrain_plan](legacy/flux_three_stage_pretrain_plan.md) | three stage resolution pretraining plan |
| [flux_stage1_pretrain](legacy/flux_stage1_pretrain.md) | stage 1, 256 -> 512 |
| [flux_stage2_pretrain](legacy/flux_stage2_pretrain.md) | stage 2, 512 -> 1024 (forgot 256 -> 512) |
| [flux_sft_vs_stage2_pretrain](legacy/flux_sft_vs_stage2_pretrain.md) | SFT on generated data: fits the generated distribution only |
| [flux_sft_rf_distillation](legacy/flux_sft_rf_distillation.md) | 1-4 step distillation of the SFT model |
| [flux_sft_small_single_step](legacy/flux_sft_small_single_step.md) | 48.6M single step student |
| [flow_upscaler_architecture_vs_training](legacy/flow_upscaler_architecture_vs_training.md) | FlowUpscaler architecture vs recipe |

## Writing a report

Path: `reports/<subject>/<topic>.md` (existing subject folder, or a new one per model line); add a row above. Header:

```markdown
# <Model / subject>: <what was done> (<date>, <hardware>)

Question / goal in one or two sentences. Code: `<module>`, launcher `<script>`; runs `outputs/training/<run>`,
R2 `checkpoints/<run>/`.

## Summary
3-6 bullets: the numbers that matter with their references (bicubic, oracle, previous best), the decision.

## Setup / Results / Findings
Tables with the benchmark set named; every number states weights (raw / EMA), sampler and hff setting.
```

Numbers in a report are final when written; later corrections go into a dated "Update" section, not over the old
numbers.
