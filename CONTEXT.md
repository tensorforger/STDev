# Research context

Long-term knowledge of the project for agents and decisions: what exists, what works, what does not, what is next.
Read sections 1-6 before planning any research or training; section 9 is the dated history ("history N" = its block N) with links to the
evidence (`reports/`, `research/*/log.md`). This file does not describe the code (see `AGENTS.md`, `docs/`).

Editing rules:
- Agents may update the **Current state** table (history 2) on their own, following the rules below it.
- Every other section changes only when the user asks ("add a block to CONTEXT.md"). A new history block is a short
  paragraph or a few bullets: setup in one line, key numbers with their references, the decision, links to the
  report / log. No commands, no code maps, no round-by-round details.

## 1. Goals

- Explore generative latent upscalers ("Steppe") in different VAE latent spaces: a small generative model that
  upscales latents (between "diffusion model as upscaler" and deterministic latent upscale adapters).
- Find what is practical, scale it up, release it (ComfyUI-Steppe, Hugging Face).
- Related: generative "VAE translators" (latents of one VAE -> latents of a better decoder's VAE).

## 2. Current state

| Line | Status | Quality (canonical benchmark, patch_fid) | Artifacts | Details |
|---|---|---|---|---|
| Wan 2.1 VAE 2x (images, videos 2x in time) | released (Steppe-Wan2.1) | Axis 1k (`axis_v1_1k_wan_2x`, null hff): base 20 steps 4.31, 1-step 200M 4.36, 1-step 20M 5.85; bicubic 14.13 | HF `TensorForger/Steppe-Wan2.1`; R2 `wan_pretrain_v1`, `wan_distill_v1`, `wan_small_*` | `reports/wan2_1/` |
| FLUX.2 VAE 2x (images) | released (Steppe-Flux.2) | Axis 1k (`axis_v1_1k_flux2_2x`, null hff): base 30 steps 1.72, 1-step 200M 1.75, 1-step 20M 2.20; bicubic 8.12, oracle 0.71 | HF `TensorForger/Steppe-Flux.2`; R2 `flux_pretrain_v1`, `flux_distill_v1`, `flux_small_s20m` | `reports/flux2/` |
| MiniMax-H3-Image -> FLUX.2 translator | released (ComfyUI-Steppe, 2026-12-01); multi-resolution versions | Axis 1k (`axis_v1_1k_h3_flux2`, small decoder, null hff): multires 1.64, 1-step multires 1.70; native H3 2.47 | R2 `h3_translator_v1_multires`, `h3_distill_multires` | `reports/h3_translator/` |
| Qwen-Image 2.1 VAE 2x | dropped (VAE problematic) | Axis 1k: best 5.75 (bicubic 8.69, oracle 1.07 texture-fix decoder) | none | `research/ar04_qwen_image_2_1/log.md` |
| Ming-Image 0.2 Design VAE 2x | research (1 round) | Axis 1k: 6.34 at 30 min (bicubic 10.58, oracle 3.57) | none | `research/ar05_ming_image/log.md` |
| KVAE-2D-3.0 | VAE checked only | roundtrip patch_fid 1.70 (FLUX.2 0.71), PSNR 37.3 (FLUX.2 36.6) | none | `reports/vaes/kvae_2d_3_0_roundtrip.md` |
| MiniMax-H3 video VAE 2x space + 2x frame rate (256x22 -> 512x39) | released (Steppe-H3-Video, 2026-12-08) | `vk50k_1k_h3_video`, null HFF, raw patch_fid / fvd: teacher 30 steps / shift 2 6.62 / 29.50, one-step student 7.99 / 44.42, multistep student 2 steps 7.49 / 38.45, 4 steps 7.55 / 36.23 (AR8 run_0016 9.19 / 42.4, trilinear 13.81 / 96.9, oracle 1.40 / 3.1) | HF `TensorForger/Steppe-H3-Video`; R2 `h3_video_pretrain_1gpu_v1` step 105670, `h3_video_distill_1gpu_v1` step 1123, `h3_video_multistep_distill_1gpu_v1` step 1090 | [production pretrain](reports/h3_video/pretrain.md) |
| FLUX.2 small decoder, tile-exact (anchored GroupNorm) | dropped (in-image tone drift inherent to a local decoder; dominated by the Tiled VAE node) | Axis 1k roundtrip (1024 px, bf16): local v1 patch_fid 2.37 / PSNR 30.6, v2 2.48 / 30.4 (original small 0.68 / 36.5); ComfyUI 4096² tiled vs untiled 47.7-49.7 dB (original 25.6); Tiled VAE fast 512 px 36.7 vs ours 30.5 dB to the untiled decode | none (local exports only) | `reports/vaes/flux2_small_decoder_tiling.md` |
| Custom local RGBA VAE (8×, 32 RGB + 8 or 16 alpha) | research (AR10 complete) | Raw bf16 posterior means, no HFF. Axis v1 1k RGB patch_fid 0.3076 for both (0133 identical). Native RGBA 1,024 layers × 8 renders, composite patch_fid 2.905 for 0041 and 1.960 for 0042 (Ming 2.788, 0133 with true alpha 1.365) | none published | [AR10 handoff and results](research/ar10_rgba/handoff.md) |
| AyVAE = Steppe RGBA VAE V1 (8×, 32 RGB + 16 alpha, joint decoders) | trained (ComfyUI-Steppe 2.0.0 and AyVAE-2D drafted locally) | Axis v1 1k RGB / AR10 native composite patch_fid, bf16 posterior means, no HFF. Teacher (raw RGB, EMA alpha) 0.2948 / 1.418, joint WiT EMA 0.4744 / 3.363, preview raw 2.8873 / 10.055 (AR10 0042 raw 0.3076 / 1.960) | R2 `vae_rgb_v1`, `vae_alpha_v1`, `vae_wit_v1`, `vae_preview_v1` | [Production VAE and decoder comparison](reports/vaes/production.md) |
| AyVAE RGB 2× upscaling and Qwen Image 2.1 / FLUX.2 → AyVAE translation | research (AR11 complete) | `axis_v1_1k_ayvae`, raw, T1, no HFF. One-call 0053 at 47.57M / 9.89M / 2.65M gives 2.5551 / 2.7983 / 4.1085 (decoded Ay + bicubic 7.6734, oracle 0.2945). Translators 0016 / 0019, 30 Euler steps at shift 2, give 0.8065 / 0.6809 (native 2.4406 / 0.6808) | none published | [AR11 recipe](reports/ayvae/ar11_recipe.md) |
| Steppe–AyVAE RGBA 2× upscaling | trained | Axis v1 1k (`axis_v1_1k_ayvae`, RGB, null HFF), endpoint EMA patch FID 1.3636 at 6 corrected calls, 1.3991 at 4, 1.4352 at 3. One-call RF EMA 1.4533, 102.56M raw 1.6786, 20.28M EMA 2.6747. Double DMD EMA 1.5188 / 2.3611 at 102M / 20M. Previous raw grid 1.3782 at 6, decoded Ay + bicubic 7.6734, oracle 0.2945 | R2 `ayvae_pretrain_v1` step 165351, `ayvae_grid_v1/final.safetensors`, `ayvae_edge_v1/final.safetensors`, `ayvae_rf_v1/final.safetensors`, `ayvae_s100m_v1/final.safetensors`, `ayvae_s20m_v1/final.safetensors`, `ayvae_dmd_{100,20}_double_v1/final.safetensors` | [Edge fine-tune](reports/ayvae/edge.md) · [One-step RF](reports/ayvae/rf.md) · [Compact students](reports/ayvae/compact.md) · [DMD](reports/ayvae/dmd.md) |
| FLUX.2 → Ay RGB translation | trained | Axis v1 1k RGB 1024², null HFF, zero start, corrected steps. Compact 102M EMA / raw at two steps patch FID .6564 / .6532, FID .8817 / .8880, PSNR 36.66 / 36.64. 502M EMA at four steps .5891 / .7719 / 36.82. Native small .6805 / .7821 / 36.53. | R2 `ayvae_flux_v1_production/{final,raw}.safetensors`, `ayvae_flux_v1_quality/{final,raw}.safetensors`, `ayvae_flux_v1_{flow,rf,100,20}/final.safetensors` | [Pilot and multiresolution refinement](reports/ayvae/flux_translator.md) |
| Qwen Image 2.1 → Ay RGBA translation | trained | Axis v1 1k RGB 1024² null HFF, corrected zero-start 102M two-step EMA / raw patch FID 1.7330 / 1.7565, four-step EMA 1.6799, native 2.4413. Four-step EMA alpha MAE .001046 vs native .005069 on 64 held-out Prism layers, edge MAE .02220 vs .01910. Two-step EMA Medium with .5 RGB noise and zero alpha noise gives 1.6131 patch FID at 78.4 ms vs 221.2 ms native (RTX 5090, batch one). One-call RF Medium with unit RGB noise gives EMA / raw .9723 / .9717 vs undistilled 2.1025. | R2 `ayvae_qwen_v1_rf4`, `ayvae_qwen_v1/{final,raw}.safetensors` | [Qwen RGBA](reports/ayvae/qwen_translator.md) |
| Ming Image 0.2 → Ay RGBA translation | trained | Axis v1 1k RGB 1024² null HFF, corrected zero-start 102M two-step EMA / raw patch FID 2.6054 / 2.5688, four-step EMA 2.4869, native 3.5724. Four-step EMA alpha MAE .000938 vs native .002163 on 64 Prism layers, edge MAE .01936 vs .02335. | R2 `ayvae_ming_v1/{final,raw}.safetensors` | [Ming RGBA](reports/ayvae/ming_translator.md) |
| Wan 2.1 image → Ay RGB translation | trained | Axis v1 1k 1024², corrected four-step zero-start null HFF, compact EMA / raw patch FID 2.3343 / 2.3088 vs native 2.2961. | R2 `ayvae_wan21_v1/{final,raw}.safetensors` | [RGB series](reports/ayvae/rgb_translators.md) |
| MiniMax-H3-Image → Ay RGB translation | trained | Axis v1 1k 1024², corrected four-step zero-start null HFF, compact EMA / raw patch FID 9.4820 / 9.4347 vs native 2.4785. | R2 `ayvae_h3image_v1/{final,raw}.safetensors` | [RGB series](reports/ayvae/rgb_translators.md) |
| SDXL → Ay RGB translation | trained | Axis v1 1k 1024², corrected four-step zero-start null HFF, compact EMA / raw patch FID 14.1500 / 14.1739 vs native 1.7371. | R2 `ayvae_sdxl_v1/{final,raw}.safetensors` | [RGB series](reports/ayvae/rgb_translators.md) |
| FLUX.1 → Ay RGB translation | trained | Axis v1 1k 1024², corrected four-step zero-start null HFF, compact EMA / raw patch FID 1.3226 / 1.3521 vs native 0.5778. | R2 `ayvae_flux1_v1/{final,raw}.safetensors` | [RGB series](reports/ayvae/rgb_translators.md) |
| SD 1.5 → Ay RGB translation | trained | Axis v1 1k 1024², corrected four-step zero-start null HFF, compact EMA / raw patch FID 15.5375 / 15.5735 vs native 2.5694. | R2 `ayvae_sd15_v1/{final,raw}.safetensors` | [RGB series](reports/ayvae/rgb_translators.md) |
| SD 3.5 → Ay RGB translation | trained | Axis v1 1k 1024², corrected four-step zero-start null HFF, compact EMA / raw patch FID 2.0861 / 2.1169 vs native 1.0085. | R2 `ayvae_sd35_v1/{final,raw}.safetensors` | [RGB series](reports/ayvae/rgb_translators.md) |
| KVAE 3.0 2D → Ay RGB translation | trained | Axis v1 1k 1024², corrected four-step zero-start null HFF, compact EMA / raw patch FID 0.4794 / 0.4863 vs native 1.6984. | R2 `ayvae_kvae30_v1/{final,raw}.safetensors` | [RGB series](reports/ayvae/rgb_translators.md) |
| dinac3_96 → Ay RGB translation | trained | Axis v1 1k 1024², corrected four-step zero-start null HFF, compact EMA / raw patch FID 3.0606 / 3.0766 vs native 0.6835. | R2 `ayvae_dinac3_v1/{final,raw}.safetensors` | [RGB series](reports/ayvae/rgb_translators.md) |
| AyVAE compact translator release pairs | trained | Axis v1 1k 1024², EMA, null HFF, corrected 4 vs 1 call, RGB noise 1 and alpha noise 0. Median relative patch FID increase with distillation 6.3% High and 6.4% Medium. One-step High beats native patch FID on 8 of 11 sources, Medium on 6. | R2 base prefixes and `_rf4` siblings, each with `final.safetensors` and `raw.safetensors` | [Benchmarks and keys](reports/ayvae/translator_release.md) |
| Steppe-AyVAE-Recursive 500M / 100M / 20M | trained | Axis v1 1k 1024², EMA 0162 / 0165 / 0167, released RF1, one step per doubling, High, guidance 1, null HFF. Geometric mean patch FID over H3, FLUX.2 and Wan 2.1 at 2× is 2.436 / 2.636 / 3.127 vs Steppe 2.0 3.371 / 3.349 / 4.384. At 4× it is 6.968 / 7.429 / 9.168 vs 13.621 / 13.102 / 17.380. | R2 `ar13_recursive_upscalers_20261225` with manual detail EMAs 0179 / 0176 / 0177 | [Recursive upscalers](reports/ayvae/recursive.md) |
| Taiga v1 · MiniMax-H3-Image decoder | trained | Axis v1 1k 1024², native means, BF16, no HFF, seed 917, RTX 5090 CUDA graphs. High 0188 EMA 2 calls (shift 2/3, correction 0.66, noise 1), Medium 0194 raw single call (noise 1), Low 0192 EMA direct. Patch FID 1.0694 / 1.1572 / 4.5290 at 95.48 / 23.16 / 0.230 ms vs stock 2.4689 at 45.87 ms. | R2 `taiga_h3_v1_{high,medium,low}` | [Taiga v1](reports/vaes/taiga.md) |
| Taiga v1 · FLUX.2 decoder | trained | Axis v1 1k 1024², native means, BF16, no HFF, seed 917, RTX 5090 CUDA graphs. Raw High 0189 and Medium 0191 use 3 calls (shift 5/6, correction 0.40 / 0.55, noise 0.75 / 0.3), raw Low 0193 direct. Patch FID 0.3444 / 0.3675 / 4.0099 at 316.21 / 113.40 / 0.146 ms vs stock 0.7128 at 173.19 ms. | R2 `taiga_flux_v1_{high,medium,low}` | [Taiga v1](reports/vaes/taiga.md) |
| AR09 local RGB VAE (8×, 32 channels) | research | Axis v1 1k roundtrip (1024², posterior means, no HFF), 30-minute fine-tunes 0103 and 0111 mean patch_fid 0.2788, PSNR 38.30 dB (FLUX.2 full 0.7150 / 36.57, small decoder 0.6811 / 36.53) | none published | [paired conversions and evaluation](reports/vaes/ar09_vae.md) |

Rules for updating this table:
- One row per line of work (VAE / task). Status is one of: idea, research, training, trained, released, dropped.
  Never delete a row; mark it dropped with the reason in the details link.
- Numbers come only from the line's canonical benchmark (name the set) after the result is written in a report or
  research log; give the reference rows (bicubic, oracle or native decoder) for scale. No in-progress, partial-set or
  single-snapshot numbers.
- Artifacts: where the weights are (HF repo, R2 run names), not local paths. Details: one link.
- Do not put plans, hypotheses, commands or history here.

## 3. Default recipe (what a new model starts from)

Use it as the baseline of a new research phase, not as a substitute for one (`research/README.md`).

- Model: plain window transformer at full latent resolution (DiT adaLN-zero, shifted 8x8 windows, QK-norm, RMS norm of
  the sigma + hff condition, GELU MLP + depthwise conv), learned source path (pixel shuffle source encoder), rectified
  flow on the per channel normalized residual over the upsampled source (residual table measured per VAE and bucket).
  Base size ~200M (width 768, depth 16-18).
- Conditioning: Immerkaer hff (`src/stdev/hff/immerkaer.py`) with 10% dropout to a learned null (CFG on hff); null hff
  is enough at inference. No text conditioning.
- Data: online producer, ReLAION + 4KLSDB (1 : 1 in pretrains, 1 : 2 best in research), large crops, 20% input
  corruption (JPEG weighted). **Multi-resolution whole images up to ~4 MP, any aspect ratio, targets encoded at the
  training resolution** (default since history 25).
- Training: DDP, fixed time schedule, batch ramp by accumulation with sqrt LR (keep the x2 LR for the x4 step), weight
  decay 0.05, linear decay over the last 30-50% (essential on FLUX.2), save and evaluate raw and EMA (raw usually wins).
- Sampling: VAE specific, sweep on an early checkpoint (Wan 20 steps / shift 4; FLUX.2 30 / 2, temperature 1.0).
- Distillation: 1-step rectified flow distillation (student = teacher + zero initialized guidance input), online
  teacher pairs, 20-40 min: keeps 96-99% of the gain. Small student ~20M from scratch on online pairs of the 1-step
  student, 6 h or more.
- Pipelines and their measured throughputs: `docs/training_pipeline.md`, `docs/pipelines/`.

## 4. Established negatives (do not retry without a new reason)

- Sequential resolution stages (the model forgets earlier ones): use mixed buckets (history 2).
- SFT on generated data: fits the generated distribution only, no visual gain on real images (history 3).
- One shared multi-VAE model: per-VAE models were better on all 9 VAEs (history 6).
- Text / prompt conditioning: no impact even with strong CFG (history 3).
- No gain per step (AR1): REPA, global tokens, text cross-attention, coupled noise, 2x2 patchify, flip augmentation,
  EMA for short runs.
- FLUX.2: initial noise temperature < 1, sampling shift 4 (history 15).
- Decoder-in-the-loop losses (Qwen-Image 2.1); FP8 training (+1-5% speed only); torchao MXFP8 / NVFP4 training does
  not run on this stack (history 21).
- Learned mean models as flow bases: no gain for strong generators (AR7); low-frequency weighted loss, H3 decoder
  features as conditioning (AR6).
- Third-party latent upscalers without a refinement pass; VOSR at 2x on clean inputs (history 13, 19).
- Untiled H3 encode or decode (history 23).
- Weights-only tile-exact FLUX.2 decoder (anchored GroupNorm, attention off, distilled): tiling exact but an in-image
  tone drift is inherent and quality drops (patch_fid 0.68 -> 2.4); GroupNorm statistics shared across tiles (Tiled VAE
  node) is better (history 29).

## 5. VAE facts

| VAE | Compression, channels | Notes |
|---|---|---|
| Wan 2.1 | 8x, 16 | smooth latents (HR vs upsampled LR correlation 0.95): residual flow essential; tiny `taew2_1` costs +78% patch_fid |
| FLUX.2 | 8x, 32 | not smooth (0.69); oracle 0.71; `FLUX.2-small-decoder` same latents, -28% latency (quality decoder of the project); TAEF2 +~1.5 patch_fid; not local (whole-image GroupNorm + mid attention); encoder also global (crop vs whole-image latents differ ~25% in low frequencies); ComfyUI untiled 4096² decode 6.5 GiB (small) / 8.6 GiB (full), native tiled decode shifts tone (-10 dB), use the Tiled VAE node; TAEF2 has mid-block GroupNorm (not tile-safe) |
| Qwen-Image 2.1 | 16x, 64 | decoder turns small latent errors into colour blotches; problematic for latent upscaling |
| Ming-Image 0.2 Design | 8x, 16 | = Qwen-Image-Layered RGBA VAE, own statistics; lossy on photos (oracle 3.57) |
| MiniMax-H3-Image | 16x, 24 | ViT decoder, must run tiled (256 px tiles); loses small faces and text |
| KVAE-2D-3.0 | 8x, 32 | more faithful than FLUX.2 (PSNR +0.8 dB) but 2.4x worse patch_fid, slower decode |

Full VAE test: `reports/vaes/all_vaes_test.md`.

## 6. Feedback from releases and users

- Requested: FLUX.2 VAE (done), Qwen-Image 2.1 VAE (dropped), MiniMax-H3 (translator done), lower VRAM.
- Request: the FLUX.2 (small) VAE is VRAM heavy at 4096²+ in ComfyUI and its tiled decode shifts colors (history 29).
- Data: more anime and vector images needed.
- ComfyUI tests (user preference, history 3): CFG works through hff, not the prompt; best CFG ~6 with negative = null
  hff and positive hff ~0.9 (FlowUpscaler era); released models use guidance 1, hff 0.9.
- Non-64-aligned output resolutions show a border defect in the translator and both upscalers; workaround: sizes
  divisible by 64 (`reports/h3_translator/border_multires.md`).
- Downloads (HF, 2026-12-10; counts `config.json` requests, i.e. model loads by the node, not users): Steppe-Wan2.1
  8,559 (19 days), Steppe-Flux.2 8,353 (16 days), Steppe-H3-to-Flux.2 5,365 (10 days), Steppe-H3-Video 2,234 (2 days).
  The daily rate of the older repos grew with every release (~280/day each on 11-27 -> ~530-575/day), so new models
  add traffic instead of taking it. No public daily history: snapshots every 6 h in `reports/strategy/hf_downloads.csv`. After 30 days the `downloads`
  field becomes a rolling window; compare with `downloadsAllTime`.
- Translators show no adoption friction: translator loads match native upscalers, and no comment asks for a native
  upscaler instead. Users ask for translators from other latents, e.g. Qwen-Image 2.1 (grid artifacts in stock decoding).

## 7. Open problems

1. Is there one optimal parameterization for all VAEs? Residual generation is essential on smooth VAEs (Wan) and never
   hurts on others (FLUX.2), so far.
2. Small important details (text, background faces) are where upscalers fail. Hypothesis: they are rare per pixel area
   in high resolution training images, so their prior is undertrained (`research/ar02_wan2_1/log.md`, "OPEN QUESTION").
3. Faster training for the same budget: FP8 gives +1-5% at these sizes; compile and kernel-friendly attention give more.
4. Border defect at non-64-aligned resolutions (padding / partial windows), not fixed in production.
5. Low-VRAM tiled decoding for all VAEs, including the tiny ones: native ComfyUI tiling shifts tone for every VAE with
   GroupNorm (FLUX.2 full / small, TAEF2 mid blocks), the Tiled VAE node supports only the KL decoder layout, and tiled
   TAEF2 is broken natively (8x instead of 16x ratio). Candidate: our own node pack with tiled decode that shares
   normalization statistics across tiles for all decoders we use (`reports/vaes/flux2_lowvram_decoding.md`).

## 8. Plan

Strategy (history 30): one hub latent space with strong upscalers, and translators from other latents into it,
instead of a native upscaler per VAE.

1. Custom VAE autoresearch: 8x compression, 32-48 channels, RGBA, tile-native (local by construction). It continues
   BFL's FLUX.2 VAE recipe (their paper; KL loss for diffusability) with a different architecture, including non-default
   window transformer stacks. Budget ~4 GPUs x 24 h, ~100 runs of 30-120 min. Metric: Axis 1k roundtrip patch_fid at
   1024 px. Research gate: <= 1.0 -> train the full version; > 1.0 is not an automatic drop, decide from the progress
   curve. Gate of the full long training: <= 0.75. RGBA is optional: drop it if it causes problems.
2. a. The VAE passes: it becomes the hub. Train upscalers for it (larger ones too), then translators into it.
   b. It does not: FLUX.2 stays the hub, with upgrades: a larger upscaler with RGBA support and a fixed data
      distribution (more anime / vector, section 6); tiled decode stays with a node (open problem 5).
3. Translators from other latents into the hub (requested first: Qwen-Image 2.1).
4. New base models keep the default recipe (multi-resolution) with more training than before.

## 9. History

### 1. Autoresearch on FLUX.2 latents (2x, 512 -> 1024 px)

Setup: agent-driven rounds of 8 parallel runs, 20k FLUX.2-klein-generated samples, trade-off of patch FID (primary metric, native 256 px tiles) and latency. About 12 h on 8x RTX 5090. Log and final recipe: `research/ar01_flux2_unet/log.md` (section "RECOMMENDED SOLUTION FOR SCALING").

Key insights:
- Capacity belongs at full latent resolution: a deep and wide decoder there matters most. Depth is more latency efficient than width. Parameters at low resolution do not pay off.
- Local context reasoning matters: window attention (8x8) helps. SDXL-style window transformer blocks everywhere are best per step and the best option for larger budgets.
- Optimal LR (4e-4 with a linear decay over the last ~30%, the decay is essential) and sigma shifts were found. Sampling step optimum grows with model quality.
- Negative (no gain per step): REPA, global tokens, text cross-attention, coupled noise, 2x2 patchify, flip augmentation, EMA for short runs.
- Compute-optimal size grows with budget. Patch FID: baseline 4.54, best 1.30 (304M SDXL-style or 88M deep decoder, 2 h on one GPU).
- Caveat: 20k samples is small, the smallest models start to saturate.

### 2. Pretraining on ReLAION (online pipeline)

Model: 451M UNet combining the best autoresearch findings, conditioned on a pooled text embedding and 4 high frequency (HF) features. About 18 h on 8x RTX 5090 in total. Pipeline: `reports/legacy/flux_three_stage_pretrain_plan.md`.

- Phase 1, 256 -> 512: patch FID 2.42 (EMA) after 9.7 h. Saturated before the decay. `reports/legacy/flux_stage1_pretrain.md`.
- Phase 2, 512 -> 1024: patch FID 1.72 (EMA) after 8.7 h. Almost no improvement during training (flat from 30 min, only the LR decay helped), and the run was data starved (each sample seen ~6x). `reports/legacy/flux_stage2_pretrain.md`.
- Later evaluation showed that the phase 2 model forgot 256 -> 512 upscaling.
- Conclusion: sequential resolution phases are wrong. Move to mixed training with resolution buckets, where the highest resolution is the rarest.

### 3. Post-training experiments (FLUX-generated data, stage 2 model as start)

- SFT on FLUX-generated data (`reports/legacy/flux_sft_vs_stage2_pretrain.md`): patch FID 1.90 -> 0.82 on the FLUX benchmark, but almost no visual improvement on real images. It only fits the generated distribution and makes CFG less robust. Not recommended as a general step.
- Rectified flow distillation to 1-4 steps (`reports/legacy/flux_sft_rf_distillation.md`): works well, keeps ~98% of the teacher gain. 1 step is enough.
- Distillation into a small model (`reports/legacy/flux_sft_small_single_step.md`): 48.6M, single forward pass, ~98x faster than the 20-step teacher, still works well.
- Architecture vs training recipe (`reports/legacy/flow_upscaler_architecture_vs_training.md`): both the architecture and the training recipe improved over the earlier FlowUpscaler.
- CFG (judged visually in ComfyUI, "user preference"):
  - Prompt conditioning has almost no impact, even with strong CFG. CFG works through HF conditioning.
  - Without CFG, results are sometimes slightly blurry.
  - Best: CFG ~6.0, negative = no HF conditioning, positive = ~0.9 on all HF features. 1.0 is too noisy, larger CFG gives grid artifacts.
  - Only the first two features matter ("noise_level", "edge_sharpness") and the model barely distinguishes them. "texture_detail" and "detail_scale" have almost no impact.
  - Suggested simplification: one "sharpness" scalar condition (CPBD or similar).

### 4. HFF conditioning standard

Sharpness metric comparison on 1000 ReLAION samples (`notebooks/relaion_sharpness_metrics.ipynb`): the Immerkaer estimator (whole image, luminance) best captures the high frequency content the model needs. It is now the standard high frequency feature (HFF) conditioning for future models: `src/stdev/hff/immerkaer.py` (batched torch, images and videos, output [0...1]). It is quantile-normalized with a fixed table calibrated once on ~10k ReLAION images (`scripts/analysis/hff/calibrate_immerkaer.py`), so values are absolute and independent of any later dataset.

### 5. VAE wrappers

8 VAEs (images and videos) behind a common interface, plus 3 tiny VAEs for the video ones. Latent statistics, roundtrip quality, frame rules and speed: `reports/vaes/all_vaes_test.md`.
Notable: latent std ranges 0.7-1.3 and channels 4-128 across VAEs, Wan 2.1 is under-scaled, MiniMax-H3 needs T = 5 + 17n.

### 6. Multi-VAE vs per-VAE test

Test of the hypothesis "one model for many VAEs": 53M UNet with shared core and per-VAE adapters ((code removed in the restructure, tag `pre-restructure`)), trained on 9 VAEs at once, against a fresh same-seed model per VAE with the same step budget. Details: `reports/strategy/multi_vae_vs_single_vae.md`.

- Per-VAE models are better on all 9 VAEs (patch FID 1-48% lower, mostly 25-48%). The VAEs interfere inside the shared model; interference is small only for tiny_minimax_h3 and tiny_wan_2_1.
- Caveats: single runs got ~10% more steps, evaluation on a training shard, both settings are undertrained (most are still worse than bilinear).
- Decision: train separate models from scratch for every VAE.

### 7. VAE implementation priority list

Two agents did deep research on which VAEs to implement first. More detailed analysis: `reports/strategy/vae_demand_priorities.md`

Summarizing it, we should start from **Wan2.1-VAE**, then **MiniMax-H3 VisualVAE** and **Qwen-Image-2.1 VAE**. 

### 8. Autoresearch on Wan 2.1 latents (phase 2: images 2x, videos 2x in time)

Setup: agent-driven rounds of 4 parallel 30 min runs (plus two 2 h rounds), Wan 2.1 VAE, 19k images + 9k videos, benchmark image 512 -> 1024 (full VAE) and video 17 -> 33 frames at 512 (tiny VAE), primary metric image patch FID. ~70 runs (run_0000 - run_0072). Log, results and the production recommendation: `research/ar02_wan2_1/log.md` (section "PRODUCTION RECOMMENDATION").

Key insights:
- Wan latents are smooth (HR latents correlate 0.95 with the upsampled LR; residual std 0.22 vs 0.79 for FLUX.2). The flow must run on the per channel normalized residual over the aligned LR latents; on raw latents the detail is buried under the noise (-3 patch FID). The same applies to any smooth / low channel VAE.
- The LR input path matters: a learned LR encoder (pixel shuffle, causal phase temporal upsampling) halved patch FID vs. bilinear latent upsampling. Causal frame alignment is exact for the Wan VAE (target frame j <- source frame ceil(j / 2), frame 0 identical).
- A plain window transformer at full latent resolution (DiT style adaLN-zero, shifted 8x8 windows) beats the UNet; a causal depthwise temporal convolution (previous frame only) replaces temporal attention with no loss (temporal locality works). SwiGLU / GELU equal; RoPE = relative bias; AttnRes better per step but costs memory (rejected: inference buffers).
- Stability needs two fixes: RMS norm of the sigma / hff condition vector (single-sample loss spikes from narrow sigma bands at high LR) and QK-norm (slow attention logit growth over long training).
- Inference memory: 5D window attention silently fell back to the math SDPA path; folding windows into the batch halved the memory peak (-7% latency). The FFN hidden is the remaining peak.
- Batch scaling: square root LR rule with long warmup; the critical batch grows during training; a ramp 16 -> 64 matches constant 16 per sample; do not start large. 30 min runs are step limited (small batch, fast models win); training seed noise ~0.1-0.3 patch FID.
- Sampling: few steps (14-20), shift ~4, initial noise temperature < 1 (0.9-1.0 images, 0.7-0.8 video); optimum moves towards more steps / temperature 1 with training.
- Results: image / video patch FID 49.1 / 13.9 (baseline) -> 3.77 / 4.98 (45M, 2 h on one GPU); pixel bicubic 8.21, LR frame copy 5.69, VAE oracle 1.30 / 3.98.

### 9. Wan 2.1 pretraining (started 2026-11-16, 8x RTX 5090)

222M window transformer (autoresearch_2 recipe at width 768, depth 16) + 10% hff dropout to a null embedding (CFG). Online pipeline: GPUs 6-7 encode ReLAION images (full VAE; 90% 512 -> 1024, 10% 256 -> 512) and vk-50k clips from S3 (tiny VAE; mostly 17 -> 33 frames at 512, rare 1024 / combined temporal + spatial pairs) into a rolling cache and runs an hourly 100-image patch FID benchmark; 6 GPUs train (DDP, same pair type per micro-step on all ranks, batch ramp by accumulation, sqrt LR). Open-ended: LR decay over 30% more steps starts on a control file. Plan, measurements and LR probe: `reports/wan2_1/pretrain.md`; code `src/stdev/pipelines/wan2_1/pretrain/`, launcher `scripts/pipelines/wan2_1/pretrain.py`.

Status at 26.8 h (before decay, `reports/wan2_1/pretrain.md`): 1000-image image fid_patch 2.78 (EMA) vs oracle 1.37 / pixel bicubic 5.49; research best 3.77 (oracle 1.30). Still improving log-linearly in time. The 100-image hourly benchmark is strongly biased (model looks near bicubic there): trends only. Noted: video 512 loss flat since ~16 h (50k clips), wrong residual table for tiny-VAE spatial video (target std 1.5-2), steady weight norm growth (wd 0.01 too weak), small text still garbled.

Finished 2026-11-18 at 45.7 h (step 161.6k, stopped mid LR decay: no gain). Final EMA fid_patch 2.76 on the fixed 1000-image set (oracle 1.37, bicubic 5.49). Patch FID saturated from ~1 day on (paired eval: -0.02 to -0.04 over the last 47k steps); the decay still lowered the training loss and mse_lr, but not patch FID or visuals (90k vs 150k nearly identical). Internals: no dead blocks, feed forward adaLN gates up to ~15 in deep blocks, last block feed forward off, hff changes the velocity by only 1-4% (CFG needs large scales). Checkpoint on R2 `checkpoints/wan_pretrain_v1/checkpoint_000161590.pt`; latent cache kept for distillation. Unpaired 1000-image evals on rebuilt sets are not comparable (only the first ~99 images match): always reuse `wan_eval_1000`.

### 10. ComfyUI development node pack

The repository root doubles as a ComfyUI custom node pack for local testing of the pretraining checkpoints: clone to `custom_nodes/`, put checkpoints into ComfyUI's `models/latent_upscale_models/` (exported to `outputs/exports/`). Entry points `__init__.py` / `nodes.py` only register modules; logic lives in `src/stdev/comfy_nodes/<vae>/`, one mostly independent node set per VAE upscaler (new ones are added to `NODE_MODULES`). Checkpoints are safetensors with metadata (`vae`, `model_config`), converted by `scripts/storage/export_checkpoint.py` (newest EMA weights of a run from the `checkpoints` bucket). 

Supported packs:

1. Wan 2.1 (load, image, video nodes; steps, CFG on the hff condition, shift, noise scale, spatial / temporal toggles). Distilled single step students (large and small, `architecture` metadata `WanStudentTransformer`) have their own load / image / video nodes (guidance, hff, seed); `scripts/storage/export_checkpoint.py --run wan_distill_v1 wan_small_s20m ...` converts them.

### 11. Wan 2.1 single step rectified flow distillation (2026-11-18)

40k teacher pairs from the pretraining cache (pretraining type shares; hff true / random / null, CFG 1-3 on half of the non-null, negative = null hff), 2 h on 8 GPUs. Student = teacher + zero initialized guidance condition, trained from the teacher EMA on sigma 1 only. One epoch (~15 min) is enough: 1-step EMA fid_patch 2.87 vs teacher 2.76 with 20 steps (~96% of the gain over bicubic), same mse_lr. Raw weights oscillate (lr 1e-3 is high), the guidance input changes little. Report: `reports/wan2_1/rf_distillation.md`; code `src/stdev/pipelines/wan2_1/distill/`; checkpoint `outputs/training/wan_distill_v1` (R2 `checkpoints/wan_distill_v1/`).

### 12. Small single step students (size ladder, 2026-11-19)

The large student architecture scaled down (19.5M -> 0.52M), trained from scratch on one GPU each for ~9 h on pairs generated online by the large 1-step student. Final 1-step fid_patch: 19.5M 3.79, 10.8M 3.98, 5.0M 4.46, 2.3M 5.09, 1.1M 6.22, 0.52M 8.00 (bicubic 5.49): ~2M is the smallest size that beats bicubic. Not saturated at 7 h (decay still gave -0.25 to -0.9). Below 20M the models are overhead bound (6-9 ms vs 4.6 ms for 20M at 1024 px; head dim 32 slower): smaller is not faster without CUDA graphs. Small text degrades with size. Report: `reports/wan2_1/small_students.md`.

### 13. Unified benchmark against other 2x upscaling solutions (2026-11-20)

All solutions get only the 64x64 Wan 2.1 latent of a 512 image and return the decoded 1024 image; 1000 Axis-V1 photos, metrics fid, patch_fid, roundtrip MSE / CIEDE2000, batch 1 latency (decode included, eager bf16, RTX 5090), peak VRAM. Compared: our base (20 steps) and students (200M, 20M, 2M; null hff, guidance 1, full or tiny VAE decoder) against bicubic, SPAN, Real-ESRGAN, spacepxl Wan2.1-VAE-upscale2x, bicubic / NN (ComfyUI-VAE-Utils) / SesquiLSR latent upscalers. Patch FID: base 4.31, 200M 4.36, 20M 5.85, spacepxl 6.33 (29 ms), 20M + tiny VAE 10.43 (26 ms), SPAN 11.19, Real-ESRGAN 13.83, bicubic 14.13, SesquiLSR 29, NN latent 51.
- Ours is best at >= 140 ms (-70% patch FID vs bicubic on this sharper domain, -50% on ReLAION); 1 step distillation costs +1%.
- Latency is dominated by the full VAE decode at 1024 (~115 ms more than the tiny decoder), not by the upscaler; the tiny decoder costs +78% patch FID and makes model size irrelevant (2M 11.60 vs 20M 10.43). spacepxl's decoder (integrated 2x at the cost of a 512 decode) is the best low latency option; nothing of ours lies between 30 and 140 ms.
- Feeding our latents to the spacepxl decoder (4x, downscaled back) is worse than the original VAE (4.51 vs 4.36). Ground truth hff does not help at guidance 1 (+-0.1 patch FID), null hff is enough. Third party latent upscalers are unusable without a refinement pass.
- Next: a fast decoder for our latents. Report: `reports/wan2_1/comparison_benchmark.md`; code `scripts/pipelines/wan2_1/comparison_benchmark.py`, `src/stdev/pipelines/wan2_1/comparison/`; plot `scripts/pipelines/wan2_1/plot_comparison.py`.

### 14. Public release "Steppe" (2026-11-21 / 22)

Released under the "Steppe" brand (MIT, Wan VAE Apache-2.0 credited in NOTICE) on the TensorForger accounts. Production ComfyUI node pack [ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe): a clean reimplementation, independent of this repo (pure PyTorch `steppe` package plus thin ComfyUI nodes: loader, basic/advanced upscale for images and videos, spatial and temporal, measure hff). It is in the Comfy registry and ComfyUI-Manager (`steppe`, v1.0.3) and auto-downloads models. Three models were uploaded to [TensorForger/Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1): 200M base (teacher, 20 steps), 200M 1-step (default) and 20M 1-step (lite). Its `config.json` is the model catalog the node fetches, which makes HF count downloads. A Gradio ZeroGPU demo Space, [TensorForger/Steppe](https://huggingface.co/spaces/TensorForger/Steppe), runs 2x and chained 4x image upscaling with the 200M 1-step model. Defaults: guidance 1, hff 0.9. Verified in ComfyUI with `wan_2.1_vae` / `qwen_image_vae`, chained 2x and any aspect ratio. Card and image generators are in `scripts/release/cards/`.

New insights from release: community asks for a bit different VAE support than the initial plan, most liked comment asks for MOSS-Image (**Flux.2 VAE**) and Qwen Image 2.1 (**Qwen Image 2.1 VAE**)

### 15. Autoresearch on FLUX.2 latents (phase 3: 512 -> 1024, 2026-11-22 / 23)

Setup: 5 rounds of 4 parallel 30 min runs (run_0000 - run_0019, ~50M models), 20k ReLAION + 20k 4KLSDB images (center crop, FLUX.2 VAE; low resolution inputs also stored with other downscaling filters and JPEG), fixed Axis-V1 1k benchmark (patch FID, FID, low res MSE, chroma dE00, single forward latency p95, peak VRAM). Log, answers and the pretrain recipe: `research/ar03_flux2/log.md` ("RECOMMENDED PRETRAIN RECIPE"); code `research/ar03_flux2/runs/`, `src/stdev/benchmark/latent_upscale.py`, `research/infra/`; data `scripts/data/download_flux2_sources.py`, `scripts/data/encode_flux2_datasets.py`.

- Phase 1 and 2 findings compound: the phase 2 plain window transformer + normalized residual + learned source path beats the phase 1 UNet on FLUX.2 too (2.45 vs 2.95 with all shifts on both). The residual gain is small on FLUX.2 (-0.3 vs -3 on Wan) because FLUX.2 latents are not smooth (HR / upsampled LR correlation 0.69 vs 0.95), but it never hurts: residual is the universal parameterization (open problem 1).
- Do not transfer: initial noise temperature < 1 and sampling shift 4 (FLUX.2: 30 steps, shift 2, temperature 1.0).
- Data: 4KLSDB is worth more per sample than ReLAION; ReLAION : 4KLSDB = 1 : 2 is best (small, replicated gain).
- Input corruption: clean-trained models collapse on JPEG inputs (patch FID 47 vs 2.5) and degrade on blurry inputs; 20% corruption (JPEG weighted) costs +0.11 on the bilinear benchmark and fixes most of it (JPEG 10.4). Adopted for the pretrain.
- References: VAE oracle 0.71 (Wan 1.30), pixel bicubic 8.12; best 30 min model 2.45 (clean) / 2.55 (with corruption).
- Fixed: `crop_maximal_rectangle` silently used INTER_LINEAR (the cv2 flag was passed as `dst`); it is now antialiased by default, so new benchmark sets differ slightly from the Wan axis set.

### 16. FLUX.2 pretraining (2026-11-23 / 24, 8x RTX 5090)

192M window transformer (run_0016 recipe at width 768, depth 18) with hff (10% dropout to null, CFG), trained for a fixed 24 h. Online pipeline: 1 encoder GPU (compiled FLUX.2 encoder, 19 samples/s, ~3x reuse) and 7 training GPUs. Data: ReLAION : 4KLSDB = 1 : 1, with 4KLSDB streamed from the HF Hub (879 GB, no local copy). Large square crops (>= 50% of the short side, median ~85%). Buckets: 90% 512 -> 1024, 10% 256 -> 512, with one residual table for both. Input corruption: 20% (JPEG quality spread 95 -> 20, mostly light). Schedule set by training time: batch ramp x1 -> x2 (3.6 h) -> x4 (10.8 h) with sqrt LR (peak 2.6e-3), linear decay over the last 30%, weight decay 0.05. Report: `reports/flux2/pretrain.md`; code `src/stdev/pipelines/flux2/pretrain/`, launcher `scripts/pipelines/flux2/pretrain.py`; checkpoint R2 `checkpoints/flux_pretrain_v1/checkpoint_000129590.pt`.

- Full autoresearch_3 benchmark (1000 Axis images, ground truth hff, 30 steps / shift 2): final raw patch_fid **1.69** / fid 1.93 (EMA 1.89 / 1.95); oracle 0.71, pixel bicubic 8.12, best 30 min research model 2.45.
- The LR decay was essential: patch FID was flat at 2.15-2.18 at constant LR (8.5 -> 14 h) and fell 22% in the decay. This is unlike Wan, where the decay did not help patch FID. After the decay the raw weights beat EMA 0.9999, so use raw.
- The x4 batch step (LR x sqrt) slightly raised fidelity errors (visual low_res_mse +1.5%, weight norm jump) without hurting patch FID. Next run: keep the x2 LR for the x4 step and try a longer decay.
- Stability is fixed by weight decay 0.05 + QK-norm + condition norm: weight norm plateaued (~1365 vs Wan 3162 and growing); max adaLN gate ~7 (Wan 15); all 216 attention heads are active, with no collapse. No memorization at 3x reuse (paired loss on seen vs unseen shards).
- hff has a much stronger effect than in Wan: 0.9 vs 0.1 changes the velocity by 8-10% (Wan 2-4%).

### 17. FLUX.2 single step rectified flow distillation (2026-11-24)

Same sized student (192M, teacher + zero-initialized guidance input, initialized from the teacher's raw weights), trained online: 7 GPUs generate teacher pairs and 1 GPU trains at the same time. The teacher runs 30 steps at shift 2, with CFG uniform in [1, 2] on half of the non-null samples (negative = null hff); hff is true 45% / random 45% / null 10%. Training ran for 20 min (lr 3e-4, decay over the last 30%) on 9.4k samples (7.4k pairs, reuse 1.26), ~35 min of wall time in total. Result: 1-step raw patch_fid **1.76** / fid 2.02 vs teacher 1.69 / 1.93 (30 steps), i.e. ~99% of the gain over bicubic. It was still improving at the end, and raw beats EMA. cfg 2 costs +0.02 patch_fid (its visual effect needs checking in ComfyUI). Report: `reports/flux2/rf_distillation.md`; code `src/stdev/pipelines/flux2/distill/`, launcher `scripts/pipelines/flux2/distill.py`; checkpoint `outputs/training/flux_distill_v1` (R2 `checkpoints/flux_distill_v1/`).

### 18. FLUX.2 small single step student (20.2M, 2026-11-24)

The Wan small-student recipe at 256 x 14 (head dim 64), trained from scratch for a fixed 6 h. Pairs are generated online by the large 1-step student on 4 GPUs (~30 pairs/s each), while 4 GPUs train with DDP (~177 samples/s, near-linear scaling, global batch 32 @1024, LR 2.1e-3). Pairs were reused 1.48x; 3.79M samples were seen. 4 + 4 was the measured balance point; putting a generator and a trainer on every GPU gave no extra training throughput. Generator input loading must decode only the source latents: full pretraining cache shards are ~80 MB, and decoding them halved generation. Development notes for porting the whole pipeline (pretrain + both distillations) to the next VAE (code map, commands, pitfalls, measured throughputs): `docs/pipelines/flux2.md`. Result: 1-step patch_fid **2.21** / fid 2.62 (large student 1.76, teacher 1.69, bicubic 8.12), i.e. ~93% of the large student's gain (Wan s20m: ~65%). Model latency is 5.9 ms vs 36.6 ms for the large student (512 -> 1024, compiled, batch 1). It was still improving at the end (-0.03 per 30 min in the decay). Report: `reports/flux2/small_student.md`; launcher `scripts/pipelines/flux2/small_student.py`; checkpoint `outputs/training/flux_small_s20m` (R2 `checkpoints/flux_small_s20m/`).

### 19. Unified benchmark of FLUX.2 2x upscaling solutions (2026-11-25)

Same pattern as section 13: the normalized FLUX.2 latent of a 512 image in (no prompt, no hff, no ground truth), the decoded 1024 image out; the 1000 image autoresearch_3 Axis set (`axis_v1_1k_flux2_2x`), patch FID primary, roundtrip MSE / ΔE00, batch 1 latency with decode, peak VRAM, RTX 5090. Ours with raw weights, null hff, guidance 1: base 30 steps 1.72, 200M 1 step 1.75 (172 ms), 20M 2.20 (131 ms); with the tiny TAEF2 decoder 3.22 (60 ms) / 3.81 (19 ms). Others: FlowUpscaler 4.28 (4.45 with TAEF2, 16 ms), SPAN 6.18, SesquiLSR FLUX.2 7.71, bicubic 8.12, Real-ESRGAN 9.03, VOSR 25.9-33.6, latent bicubic 114.
- Ours is the best at every latency above 17 ms (-78% vs bicubic, -59% vs FlowUpscaler). Distillation costs +2%, the 20M student +26%. The full decode (~110 ms) still dominates latency. TAEF2 costs only ~+1.5 patch FID (Wan tiny VAE: +78%), and the 20M + TAEF2 pipeline beats every third party solution at any latency.
- VOSR (4x real world restorer) fails at 2x on clean inputs: it repaints fine detail. 256 -> 4x looks cleaner but scores worse. Verified with the official script.
- Hildegard (klein 9B fp8 + LoRA, ComfyUI, constant README prompt) was measured on 30 images only, without FID (~7 s per image, 11.9 GB). With the official reference weights (0.9 / 0.8 / 0.8) it redraws subjects (ΔE00 6.6). With weights 1.0 it is aligned and detailed, but ΔE00 3.8 vs 2.2 for ours.
- Report: `reports/flux2/comparison_benchmark.md`. Code: `scripts/pipelines/flux2/comparison_benchmark.py`, `src/stdev/pipelines/flux2/comparison/`, `scripts/pipelines/flux2/comparison_hildegard.py` (ComfyUI venv), `src/stdev/vaes/tiny_flux_2_vae.py`. Results: `outputs/benchmarks/flux_upscale_benchmark_axis_v1_1k/`.

### 20. Public release "Steppe-Flux.2" (2026-11-26)

- Steppe-ComfyUI was updated to support new models
- New weights were uploaded to [Steppe-Flux.2](https://huggingface.co/TensorForger/Steppe-Flux.2)

New insights from release and testing: 

- Community asks for **Minimax-H3** VAE support.
- There was also a request to lower VRAM requirements.
- From testing: requires more anime and vector images in dataset.

### 21. Autoresearch on Qwen-Image 2.1 latents (phase 4: 512 -> 1024, 2026-11-26 / 27): VAE marked problematic

Setup: 8 rounds on 4 RTX 5090 (run_0000 - run_0030, mostly 30 min, last round 1 h), 40k 4KLSDB images, fixed Axis-V1 1k benchmark decoded with the texture-fix decoder (the official one roughly doubles the oracle patch FID: 2.44 vs 1.07). New research setup: single dataset, no hff, no corruption, ~50M model, single resolution. Log and final summary: `research/ar04_qwen_image_2_1/log.md` ("FINAL SUMMARY"); code `research/ar04_qwen_image_2_1/runs/`, `src/stdev/benchmark/latent_upscale.py` (suite `qwen_image_2_1`), `research/infra/`, data `scripts/data/encode_qwen_datasets.py`.

- The VAE is Qwen-Image-VAE-2.0 f16c64 (arXiv 2605.13565): 64 channels, 16x, no KL, DINOv2 aligned latents, decoder without GAN. A token covers 16x16 px, so the "high" latent band holds coarse, input-determined content, and the decoder turns any small off-manifold latent error into colour blotches (10% relative noise: 29.7 dB vs FLUX.2 40.2 / Wan 33.3). Latent L2 is a poor proxy: a re-encoded bicubic image is further away in L2 than the models but decodes far better.
- Best latent-only result: patch FID 5.75 (97M, 1 h; bicubic 8.69), but FID 4.4 vs bicubic 2.2 and worse colour. It is a hard plateau: neither 4x tokens, nor 6x parameters, nor 2x time move it (flow loss and latent MSE keep improving, decoded quality does not). Decoder-in-the-loop losses fail in every form (implementation verified).
- Transferable findings: per-channel shift + scale residual normalization, a frequency weighted flow loss (velocity error above half Nyquist x16), sampling shift 3-4, RoPE + mask-free shifted windows (+5% speed, slightly better), whole-model compile with max-autotune (+14% training speed).
- Precision: FP8 training keeps quality but gives only +1-5% speed (GEMMs are ~36% of a step); torchao MXFP8 / NVFP4 training does not run on this stack. FP8 post-training quantization is lossless and -22% latency.
- A factorization diagnosis (decode -> bicubic -> encode base + generated delta) reaches 4.71, but it needs the VAE round trip at inference and was rejected as a recipe. Next pretrain uses another VAE; ideas for a revisit are in the log.

### 22. Ming-Image 0.2 Design VAE check (2026-11-27)

Quick check of the new RGBA VAE of Ming-Image-0.2-Design (released 2026-11-25), whether it shares the Qwen-Image 2.1 problems. It is byte-identical to the Qwen-Image-Layered RGBA VAE (Wan 2.1 / Qwen-Image 1 architecture, 8x, 16 channels), but its latent space differs from Wan's (raw std ~0.116, per channel linear R2 0.80 to Wan). Verdict: not likely problematic. Robust decoder (10% latent noise 39.5 dB vs Qwen-Image 2.1 29.8, FLUX.2 40.6), band tests like Wan / FLUX.2. The 2x task is detail heavy like FLUX.2 (the bilinear source explains 21% of the target variance; FLUX.2 41%, Wan 85%). KL use cannot be determined (unconstrained log-variance head), but Wan 2.1 is effectively KL-free too, so this is not the deciding factor. Report: `reports/vaes/ming_image_vae_check.md`; wrapper `src/stdev/vaes/ming_image_vae.py` (own per channel statistics; the Qwen-Image-Layered config's Wan statistics do not fit). One 30 min round (`research/ar05_ming_image/log.md`, 40k 4KLSDB, Axis 1k): the VAE round trip is lossy on photos (oracle patch FID 3.57 vs FLUX.2 0.71; pixel bicubic 10.58). The FLUX.2 recipe transfers as is (6.92); with the autoresearch_4 package (mean centered residual, RoPE / mask-free windows, full compile) and initial noise temperature 0.9 the best is 6.34 / fid 3.25, ~60% of the bicubic -> oracle gap (FLUX.2 77%, Qwen-Image 2.1 36%). Residual vs direct: no difference; the frequency weighted loss does not help on this VAE.

### 23. Autoresearch 6: MiniMax-H3-Image latents -> FLUX.2 latents (2026-11-27, 4x RTX 5090)

Experimental side project: a generative "VAE translator" (no pixel upscaling) that turns the H3-Image latent (16x, 24 channels; its ViT decoder loses small faces and text, the ostris fine-tune oversmooths) into the FLUX.2 latent of the same image, decoded by a FLUX.2 decoder. Viability tiers set by the user: beat the native H3 decoder on latency, VRAM, fid and patch_fid (fully viable), or on quality only (still useful). Setup, references and log: `research/ar06_h3_translator/instruction.md`, `research/ar06_h3_translator/log.md`; code `research/ar06_h3_translator/runs/`, `src/stdev/benchmark/latent_translation.py`, `research/infra/`, data `scripts/data/encode_h3_datasets.py` (40.9k 4KLSDB 1024 crops), wrapper `src/stdev/vaes/minimax_h3_image_vae.py`.

- The H3 decoder must run tiled (released 256 px tiles; untiled decode collapses). Its diffusers decode is launch bound; batching the tiles gives the fair baseline: 40 / 207 / 763 ms at 1024 / 2048 / 4096, ~1-1.5 GB. Axis 1k: H3 patch_fid 2.47 / fid 4.37, ostris 2.92 / 2.85, FLUX.2 oracle 0.71 / 0.72, TAEF2 oracle 2.25 / 3.62.
- `black-forest-labs/FLUX.2-small-decoder` shares the FLUX.2 encoder and latent space (equal after bf16 rounding): same quality as the full decoder (oracle 0.68 / 0.78) at -28% latency and -26% VRAM. It is the quality decoder of this project.
- An H3 latent of a 1024 image has the 64x64 grid of the Steppe-Flux.2 input, so the Steppe model transfers with only the source input conv replaced. A linear 3x3 H3 -> FLUX.2 map explains 36% of the target variance (Steppe's bilinear source: 41%) and serves as the residual base.
- Two rounds (8 runs): the direct approach learns; Steppe-Flux.2 200M init is best: 60 min, patch_fid 1.84 / fid 4.10 vs H3 2.47 / 4.37, still improving; a 47.5M scratch model reaches 2.03 / 4.26 in 60 min. Remaining gap: low-frequency colour drift (PSNR 29.46 vs 29.78, ΔE00 2.49 vs 2.29), which shrinks with training time. A low-frequency weighted loss, a lower sampling temperature, and H3 decoder features as conditioning do not help; training sigma shift 2 helps slightly. TAEF2 decoding still loses to H3.
- Verdict so far: "still useful" (better patch_fid / fid with the small decoder, but 1024 end to end ~77-103 ms and ~2.6 GB vs 40 ms / ~1 GB for batched H3). Moved to a full 8 GPU training run on another machine.

### 24. H3 -> FLUX.2 translator pretraining and distillation (2026-11-28, 8x RTX 5090)

192M run_0006 translator (Steppe-Flux.2 base init: 308 / 309 tensors incl. the hff projection; linear 3x3 residual base, training sigma shift 2) trained with the FLUX.2 pretrain recipe: online ReLAION : 4KLSDB = 1 : 1, buckets 90% 1024 / 10% 512 px, hff with 10% dropout, 20% corruption of the H3 encoder input (JPEG / other resize filters; target clean). 6 training + 2 encoder GPUs (~19 samples/s, reuse ~2.2). The H3 encoder was made 4.7x faster exactly: all 256 px tiles in one compiled call, and its causal 3D convolutions run as 2D convolutions on a single frame (zero causal padding: only the last temporal slice touches data); bf16 (1.7% latent error). Untiled H3 encoding is not usable (30% different latents). Open ended schedule: peak LR 6e-4, batch x2 at 1.5 h (LR held), manual decay via `control/decay` (hours): 3.66 h constant + 2 h decay = 5.66 h. Report: `reports/h3_translator/pretrain.md`; code `src/stdev/pipelines/h3_translator/pretrain/`, `src/stdev/pipelines/h3_translator/distill/`, launchers `scripts/pipelines/h3_translator/pretrain.py`, `scripts/pipelines/h3_translator/distill.py`, full benchmark on all GPUs `scripts/pipelines/h3_translator/full_benchmark.py`; checkpoints R2 `checkpoints/h3_translator_v1/`, `checkpoints/h3_distill_v1/`, `checkpoints/h3_distill_v2/` (linear base and residual statistics stored as buffers).

- Axis 1k, FLUX.2 small decoder, 30 steps, null hff: patch_fid **1.57** / fid **2.92** / PSNR 30.34 / ΔE00 2.13 vs native H3 2.47 / 4.37 / 29.78 / 2.29 and autoresearch_6 best 1.84 / 4.10. **Beats the H3 decoder on every quality metric**; the colour / fidelity gap of autoresearch_6 is closed. As in the FLUX.2 pretrain, metrics plateaued at constant LR (~2 h) and the decay gave most of the late gain; raw ≈ EMA (use raw). Ground truth hff barely matters (-0.02): null hff is fine for generated latents.
- 1-step distillation (FLUX.2 recipe, 7 generator GPUs + 1 trainer, ~42 min): patch_fid **1.67** / fid 3.17, PSNR / ΔE00 equal to the teacher (+6% / +9% vs teacher, ~89% of the gain over H3). A 60 min run with 80% decay did not improve it (1.73 / 3.15; single evaluation patch_fid noise ~0.1-0.3): the remaining gap is not a training length problem.
- Viability unchanged: "still useful" (better quality; 1024 end to end ~103 ms and ~2.6 GB vs 40 ms / ~1 GB for batched H3 tiles). TAEF2 decoding still loses to H3 (3.06 / 5.17).

### 25. Translator colour glitches and their fix (2026-11-30, 4x RTX 5090)

- Manual experiments with trained translator show some small colour glitches, where model predicts colour significantly incorrect. 
- Explored them in `reports/h3_translator/resolution_glitches.md` 
- Tried to fix them through weight editing in `reports/h3_translator/weight_editing.md`
- Autoresearch 7 explores the effect of a linear vs non-linear base `research/ar07_mean_bases/log.md`
- Fine-tuning the model with different approaches in `reports/h3_translator/finetune_variants.md`

Results of visual checks: `h3_ft_resolutions` approach fixes glitches entirely. All other three approaches make them slightly better or don't change anything. Even `h3_ft_random_init` is more blurry but has slightly visible colored areas where other models have sharp glitches.

Glitch tests of the fine-tunes (`reports/h3_translator/finetune_glitch_check.md`):
- `h3_ft_resolutions` is the only clear improvement: -79% spot excess on 12 labelled glitch spots (visually almost all gone) and the only variant better than the base on real photos vs ground truth (tokens with dE > 6: -24% at 1 MP, -37% at 4 MP). `h3_ft_input_noise` (closest control) is slightly worse than the base; `mlp_base` / `random_init` are much worse in colour.
- The fix lives in the early blocks (resolution blocks 0-5 transplanted into the base recover all of it, 0-2 already 84%; the colour writing late blocks, source encoder and head contribute nothing) and acts selectively on glitch inputs (residual stream change 1.4-1.8x larger at glitch tokens from block 2 on; the control changes all tokens uniformly), with the same weight change magnitude as the control (~4-5% per block). The glitch colour is decided at the first sampling step (deterministic mean prediction error).
- Why resolution matters for a local model: the FLUX.2 VAE is not local (whole image GroupNorm statistics + global mid-block attention: the same 1024 region gets a 16% different latent, mean dE 2.6, inside a 4 MP image vs encoded alone), and only this run trained on whole image targets at 0.6-4.2 MP; plus a wider local content mix. The H3 tile layout is ruled out. Target context vs content mix are not separated yet (ablation plan in the report).

**Default from now on:** every pretrain run trains with random aspect ratios and resolutions up to ~4 MP (whole images, targets encoded at the training resolution), not only fixed size square crops.


### 26. Multi-resolution fine-tune and 1-step distillation of the H3 translator (2026-11-30, 8x RTX 5090)

- `h3_translator_v1` (raw, step 50,590) was fine-tuned for 2 h with the pretrain data and recipe (ReLAION : 4KLSDB online,
  corruption, hff dropout, 6 training + 2 encoder GPUs). Every target has a random resolution: log-uniform area of
  0.26-4.2 MP, aspect ratio from the source image or 1:4-4:1, sides 512-4096 px (multiples of 64), with whole-image
  encodes at the training resolution. Ranks are synchronized by 8 area classes (batch 1 per rank), the loss is token
  weighted, and the model is compiled shape-agnostic (`dynamic=True`: no recompiles, 1.5x faster than eager). LR 3e-4,
  automatic linear decay over the last 0.8 h. Code: `--multires` in `src/stdev/pipelines/h3_translator/{pretrain,distill}/` and both
  launchers.
- **The colour glitches are gone:** the user found none on ~20 generated images at 1-8 MP and any aspect ratio. Every
  known glitch spot of the base is clean, already after 0.5 h. Base glitch areas correlate with blurry, mostly
  invisible anomalies of the P-H3-Image VAE decode, so both are likely exposed to the same high resolution issue.
- Axis 1k (1024 squares, null hff): patch_fid 1.64 / fid 3.02 (EMA 1.62 / 3.00) vs base 1.57 / 2.92. That is a small cost
  on the base's own training distribution, and it still beats the H3 decoder on every quality metric.
- 1-step distillation (v1 recipe, 30 min, teacher and student init = fine-tune EMA, multi-resolution online pairs, warmup then a
  full linear decay): patch_fid 1.70 / fid 3.19 (+5% / +6% vs its teacher; v1 student 1.67 / 3.17, within noise). No glitches
  in ComfyUI. It replaces the v1 student.
- Report: `reports/h3_translator/multires_finetune.md`. Checkpoints on R2: `checkpoints/h3_translator_v1_multires/`,
  `checkpoints/h3_distill_multires/`.

### 27. Autoresearch 8: MiniMax-H3 video latent upscaler, 2x space + 2x frame rate (2026-12-04, 8x RTX 5090)

Pretrain recipe for H3 video VAE latents: 256x256 at 22 frames (12 fps, 7 latents) -> 512x512 at 39 frames (24 fps, 12
latents), exact 2x pairing. 32 runs of 60 min (4 rounds x 8, ~60M window transformer) on 5000 vk-50k clips; benchmark
`vk50k_1k_h3_video` (1000 clips, full H3 decode, patch_fid + I3D fvd) plus a 200-clip off-size set. Setup and log:
`research/ar08_h3_video/instruction.md`, `research/ar08_h3_video/log.md`; report `reports/h3_video/ar08_research.md`.

- References (patch_fid / fvd): oracle 1.40 / 3.1, trilinear from 22 frames 13.81 / 96.9, bilinear on all 39 frames
  12.59 / 25.8, LBH `Minimax_h3_latent_Upscaler` (spatial only, needs doubly normalized latents) 12.94 / 62.8.
- H3 video latents: R2 0.51 for the aligned source; temporal 2x alone is easy (0.86), spatial is the hard part; large
  residual means; the decoder is noise sensitive.
- Recipe (`research/ar08_h3_video/runs/run_0016.py`, 9.19 / 42.4): the default window transformer plus a bidirectional
  gated temporal conv in every block and a full 3D window attention layer (8x8 over all frames) every 4th block. Not
  causal: causality costs +0.4 patch_fid / +4 fvd / +12 motion_fvd. 8x8 windows with random crop + replicate padding
  training fix most of the border defect at no cost. Full VAE latents (tiny latents at most for the first ~50%).
  Training sigma shift 1, LR 1e-3-2.5e-3 equal, sampler 30 steps / shift 2 / temperature 1.
- Negatives: local temporal attention and halo cross attention, a +-2 latent band, a low-frequency loss, a tiny/full
  mix with a VAE condition, training sigma shift 2. 16x16 2D windows gain ~0.3 only without padding augmentation.
- Generalization check (inference only): length agnostic up to 107 frames (no degradation, no chunking needed); not
  resolution agnostic (384 / 512 input degrade, textures get blotchy at 1024 output), so the pretrain needs
  multi-resolution training.
- Open: padding-free partial windows, a colour / low-frequency gap vs pixel baselines (psnr 25.1 vs trilinear 26.5),
  size and length at multi-hour runs. Weights not uploaded (research only).

### 28. MiniMax-H3 video upscaler production pretrain and distillation (2026-12-05–06, 2× RTX 5090)

One GPU trained the 259M upscaler for 24 hours (7.14B target tokens) and one encoded vk-50k clips. This used one fifth of the planned 120 trainer-GPU-hours. The run kept all three modes (50% joint, 25% spatial, 25% temporal), the full 256–1024 px resolution distribution and all input corruptions. It reduced the 73-frame share from 20% to 10%, used 39 frames for the balance and decayed the learning rate over the final 12 hours. [Compute allocation](research/questions/q001_h3_video_single_trainer.md)

Use the final raw teacher at step 105,670. On `vk50k_1k_h3_video` (1,000 clean clips, 22 frames at 256² to 39 at 512², null HFF), 30 Euler steps at shift 2 gave **patch FID 6.62 / FVD 29.50**, ahead of final EMA (6.79 / 29.83), the AR8 handoff (9.19 / 42.4) and trilinear (13.81 / 96.9). These scores cover joint spatial and temporal upscaling at that resolution. [Pretrain results and checkpoint](reports/h3_video/pretrain.md)

Two 30-minute distillations started from that raw checkpoint. On the same benchmark the dedicated one-step student scored 7.99 / 44.42. The timestep-conditioned student at two uniform Euler steps scored **7.49 / 38.45** in 69 ms, and at four steps **7.55 / 36.23** in 138 ms (raw, batch-one p95, VAE excluded). Use two steps for the faster setting and four when motion quality takes priority (high-motion FVD 152.55 and 147.65 respectively). [Distillation results and checkpoints](reports/h3_video/rf_distillation.md)

### 29. FLUX.2 small decoder: tiled-decode color shift and low-VRAM decoding (2026-12-06, 1x RTX 5090)

Request: the FLUX.2 small VAE needs much VRAM at 4096² in ComfyUI and its tiled decode shifts colors; task: fix it
with a new weight file for the native nodes.
- Cause: whole-image GroupNorm statistics (mostly `norm_out` and the 96-channel full-resolution level) and the mid
  attention; ComfyUI 4096² untiled decode peaks at 6.5 GiB, native tiled (0.35 GiB) is -10 dB with a tone shift.
- Weights-only fix: anchored GroupNorm (two anchor channels per group make every GroupNorm a fixed affine map, exact in
  fp16 / bf16), attention off, effective widths 32/128/320/320, distilled from the original (two 4 h runs: crop targets,
  then whole-image targets; pixel, Laplacian, full-res feature alignment, LPIPS teacher <-> student, no GAN). ComfyUI
  tiled vs untiled 47.7-49.7 dB (original 25.6), but Axis 1k roundtrip patch_fid 2.37 / PSNR 30.6 (original 0.68 / 36.5)
  and an in-image tone drift that whole-image targets did not reduce: the FLUX.2 encoder is global too, so a local
  decoder cannot recover the image statistics. Dropped.
- Low-VRAM comparison at 4096²: the Tiled VAE node (DazzleNodes fork of TiledDiffusion, GroupNorm statistics shared
  across tiles) fast mode, 512 px tiles: 0.95 GiB, 2.5 s, 36.7 dB to the untiled decode (ours 30.5, native tiled 24.1).
  Recommendation: untiled `VAEDecode` with >= ~7 GB free, otherwise Tiled VAE fast. TAEF2 has no working tiled path.
- Reports: `reports/vaes/flux2_small_decoder_tiling.md`, `reports/vaes/flux2_lowvram_decoding.md`. New open problem 5.

### 30. Direction after four releases: hub latent space + translators, custom VAE research (decision, 2026-12-10)

- Evidence (section 6): HF loads per day grew with every release and the translator is used as much as the native
  upscalers (Steppe-H3-to-Flux.2 ~535/day vs Wan / FLUX.2 ~530-575/day), with no complaints that it is not native and
  requests for more translators (Qwen-Image 2.1). Native upscalers fail on some VAEs (Qwen-Image 2.1, history 21);
  translators avoid the problem decoder.
- Decision: one hub latent space with strong upscalers and translators into it. Requirements for the hub: FLUX.2
  fidelity or better, native tiling, RGBA (optional). FLUX.2 meets only the first (no alpha; whole-image GroupNorm and
  attention, history 29). Positioning (Steppe vs a separate project) is decided after the VAE research.
- Weighed: VAE fidelity is not the main loss (FLUX.2 oracle 0.71 vs upscaler 1.72: the generator gap is larger), so 4x
  compression would buy little and cost ~4x tokens for every downstream model; chosen 8x with 32-48 channels.
- Plan (section 8): custom VAE autoresearch (~4 GPUs x 24 h, ~100 runs; research gate patch_fid <= 1.0, judged on the
  curve; full training gate <= 0.75), then upscalers and translators for it; otherwise FLUX.2 stays the hub with a
  larger RGBA upscaler and fixed data distribution. Pixel flow decoders (PiD style) stay a research option.

### 31. AR10 finished with separate local RGB and alpha VAEs (2026-12-14, 4× RTX 5090)

Seven rounds of four 30-minute trials plus an untuned control. Keep the 8×, 32-channel AR09 0133 RGB model
frozen. Train a second copy on grayscale opacity with a reversible curve near the endpoints, learned projections,
L1 and KL in the narrow posterior. Use **0042 with 16 alpha channels** for the quality teacher. Keep **0041 with
eight** for the stronger short generation result.

- Raw bf16 posterior means, no HFF. Both preserve 0133 at 0.3076 Axis v1 1k RGB patch FID (FLUX.2 full 0.7150).
  On 1,024 held-out native layers × eight renders, composite patch FID was 1.960 for 0042 and 2.905 for 0041
  (Ming 2.788, 0133 with supplied alpha 1.365).
- Separate 128² DiTs, 15,136 updates, EMA, 24 uniform Euler steps, no guidance or HFF. Generated layer FID
  was 74.44 for 0042 and 69.84 for 0041 (Ming 74.93). One training seed. The unchanged RGB branch scored
  122.35 on Imagenette. Timed RGBA Steppe transfer and alpha decoder distillation remain unmeasured.
- [Final comparison](reports/vaes/ar10_rgba.md#2026-12-14--ar10-summary-after-seven-rounds) · [Recipe and production handoff](research/ar10_rgba/handoff.md).

### 32. Image VAE roundtrip comparison of all image VAEs (2026-12-15, 1× RTX 5090)

One evaluation pipeline for every image VAE of the project. Each VAE encodes and decodes the 1,000 ground truths of
`axis_v1_1k_flux2_2x` at 1024², with bf16 weights, deterministic latents and no HFF. RGBA VAEs get opaque alpha. Time
and memory are measured at batch 1, eager. The suite reproduced every earlier Axis number; FLUX.2 full (0.715) is the
reference.

- **AyVAE high (teacher) is the best VAE on every quality metric:**
  - patch FID 0.295 (FLUX.2 0.715; FLUX.1, the best third-party VAE, 0.580);
  - PSNR 38.44 dB (KVAE 37.33, FLUX.2 36.57);
  - LPIPS 0.0084 (FLUX.2 0.0125);
  - low-frequency color shift 0.109 (FLUX.2 0.414).
- **AyVAE medium (WiT) is second:** patch FID 0.474 / 37.14 dB with a 6.3 ms, 261 MiB decode. FLUX.2 needs 121 ms /
  2.4 GiB and the small decoder 86 ms / 1.8 GiB.
- **AyVAE low (preview)** scores 2.89 at 0.4 ms decode, near Wan 2.1, Qwen-Image 2.1 and H3 (2.30-2.47), which decode
  more than 300× slower.
- **Encoding:** AyVAE (63 ms, both encoders) matches the FLUX-family encoders.
- **Other ranks:** SD 3.5 1.01, Qwen-Image 2.1 texture-fix 1.07 (official 2.44, 6.7 GiB decode peak), KVAE 1.70,
  SDXL 1.74, TAEF2 1.98 (largest color shift, 1.05), Wan 2.1 2.30, H3 2.47 (released tiled path, 305 ms encode),
  Ming 3.57.
- [Report, full table and plot](reports/vaes/image_vae_roundtrip.md).

### 33. AR11 · AyVAE Steppe upscalers and translators (2026-12-15, 4× RTX 5090)

15 rounds × four 30-minute trials on 20,000 clean 4KLSDB crops, 512² → 1024² RGB upscaling and matched 1024² translation. Axis v1 1k, raw weights, seed 0, no HFF.

Keep the 47.57M residual flow base. At T1, four corrected calls (shift 1.25, correction .55) match 30 Euler calls (shift 2) at 2.3476 vs 2.3533 patch FID in 27.8 vs 204.7 ms. Decoded Ay plus bicubic scores 7.6734, the Ay oracle .2945.

For one call use short RF, prune the resulting teacher into independent 9.89M and 2.65M students, share the targets and finish with brief paired distribution matching. The three 0053 paths score 2.5551 / 2.7983 / 4.1085 vs 2.5051 / 3.0809 / 4.1622 for the long chain. Tiny loses .24 dB. The nested models trailed both independent students.

Tune Qwen Image 2.1 and FLUX.2 separately from the original base in parallel. Two calls fitted to teacher outputs score .8381 / .7261 at T1 (native 2.4406 / .6808). All five outputs cost 125.93 vs 240.06 GPU minutes including fitting. For one call each, use short Qwen RF and direct FLUX.2 with covariance correction (130.21), or short RF for both (135.04).

These are proxy stage times. Production scale, generated inputs, corruption, HFF and alpha remain open. [Recipe](reports/ayvae/ar11_recipe.md) · [Results](reports/ayvae/ar11_pipeline.md) · [Log](research/ar11_ayvae/log.md#final-recipe).

### 34. AR12 · Taiga image decoders (2026-12-23–24, 8× RTX 5090)

Freeze the native encoder and cache clean full-frame means. Train the last Steppe prediction and Ay RGB renderer
together on mixed scales and sources. Keep global context, mask partial windows and train Low separately against RGB.
Use independent weights for each effort.

Axis v1 1k at 1024², BF16 graphs, seed 917, no HFF. High / Medium / Low patch FID and batch-one median latency
on H3 are 1.069 / 1.157 / 4.529 at 95.48 / 23.16 / 0.230 ms vs native 2.469 at 45.87 ms. FLUX.2 reaches
0.344 / 0.367 / 4.010 at 316.21 / 113.40 / 0.146 ms vs 0.713 at 173.19 ms. Section 2 lists checkpoints and samplers.

Start with Medium. Use High for best patch FID and Low for previews. A second 1,000 photos confirmed the ordering.
FLUX.2 Medium trails stock on whole-image FID. Direct H3 samples can amplify grain. Recheck those tradeoffs on new
encoders. [Selections](reports/vaes/taiga.md) · [Recipe](reports/vaes/taiga_recipe.md) · [Log](research/ar12_taiga/log.md#final-recipe).

### 35. AR13 · Steppe-AyVAE-Recursive (2026-12-24–25, 8× RTX 5090)

Keep AyVAE frozen. After testing all 11 translator pairs, retain the released translators and train the one-step
upscalers on their errors and on the students’ own outputs. Supervise the first, second and third enlargement
on 80%, 14% and 6% of updates. A small fraction of compressed native round trips improves JPEG recovery.

Axis v1 1k at 1024², released RF1 for H3, FLUX.2 and Wan 2.1, EMA, High, null HFF, guidance 1.
Against the same Steppe 2.0 sizes, geometric mean patch FID falls 27.7% / 21.3% / 28.7% at 2× and
48.8% / 43.3% / 47.3% at 4× for 500M / 100M / 20M. Prefer 500M for quality. Severe H3 noise remains difficult.
[Results and weights](reports/ayvae/recursive.md) · [Component tests](reports/ayvae/recursive_components.md) · [Recipe](research/ar13_recursive/log.md#final-recipe).
