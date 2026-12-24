# Decoder inventory · 2026-12-23

Searched the web, Hugging Face model index, model cards, GitHub and the Steppe
repository for H3 Image, MiniMax-H3, FLUX.2, Klein, VAE, decoder, single frame,
tiny, TAE, preview and translation variants. The scope is a single image at
the native image size, given only that encoder's clean posterior mean.
All results are local measurements. The [adapters](references.py) use the
[weight registry](../../src/stdev/weights.py). Short revisions identify the
downloads used here. See the [protocol](instruction.md) and [results](results.json).

## MiniMax-H3-Image

| Benchmark key | Primary source | Revision | Input and output handling |
|---|---|---|---|
| h3_stock | [MiniMaxAI](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | 8ced6006 | Native Image ViT, 256² tiles with released overlap |
| h3_ostris | [Ostris](https://huggingface.co/ostris/ostris_h3_image_vae) | 98d01c45 | Same layout and tiling |
| h3_pruna | [Pruna P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image) | e6030847 | PH3 decoder, one input frame, same tiling |
| h3_taeh3 | [madebyollin TAEHV](https://github.com/madebyollin/taehv) | SHA-256 4fd022bf | Leading causal frame, normalized code, native 16× |
| h3_kijai | [Kijai](https://huggingface.co/Kijai/MiniMax-H3-TAE) | bcec7bc2 | Image preview 8×, bilinear 512 → 1024 for comparison |
| h3_mamad | [Mamad8](https://huggingface.co/Mamad8/MiniMax-H3-Image-VAE) | c7b9252c | Single-frame fine-tune, step 1597 |
| h3_dully | [Dully](https://huggingface.co/dully3865/Minimax_H3_seamless_anime_VAE) | 4609f584 | Seamless anime fine-tune with T=1 training |
| h3_500k | [iamkaikai](https://huggingface.co/iamkaikai/MiniMax-H3-Single-Frame-VAE-500K) | 38a98076 | Single-frame 500K |

The last three use the [H3 video decoder configuration](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/vae)
at 12253298. Decode one temporal slice and take output index 3. The H3 Image
source stays fixed. On the first four training photographs, direct vs 256²
tiled PSNR was 22.94 vs 35.07 dB for Mamad8, 21.97 vs 34.45 for Dully and
29.88 vs 31.93 for 500K. The last output had highest PSNR in each test.
Use the same 25 overlapping tiles and diffusers blend for all three.
The explicitly image-oriented release and these single-frame adaptations
have different decoder architectures.

## FLUX.2

| Benchmark key | Primary source | Revision | Adapter |
|---|---|---|---|
| flux_stock | [BFL Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | e7b7dc27 | Native KL decoder |
| flux_small | [BFL Small](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) | a3efc24f | Smaller official decoder |
| flux_moss_sft | [OpenMOSS SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/tree/main/vae) | f972bd4b | Follow-up normalization control, same decoder tensors as Small, Klein running statistics |
| flux_taef2 | [madebyollin TAEF2](https://huggingface.co/madebyollin/taef2) | bd244ebf | Repository tiny wrapper |
| flux_fal | [fal](https://huggingface.co/fal/FLUX.2-Tiny-AutoEncoder) | 9f80e4d6 | Packed input, transposed convolution, residual and tiny decoder |
| flux_academia | [AcademiaSD](https://huggingface.co/AcademiaSD/TAE_Flux2_AcademiaSD) | e74ca1b5 | Packed preview, full output head |
| flux_anime | [CabalResearch](https://huggingface.co/CabalResearch/Flux2VAE-Anime-Decoder-Tune) | 8b2436ab | Anime DecB1 |
| flux_colorfix | [yeyize](https://huggingface.co/yeyize/flux2-vae-colorfix) | a15d884b | Step 25800 |
| flux_hdr | [Felldude](https://huggingface.co/Felldude/FLUX.2-HDR-VAE) | 9775fbea | SDR reconstruction with the common byte clamp |
| flux_mossfet, flux_mossfet_v2, flux_mossfet_pruned | [MOSSFET](https://huggingface.co/wertz6969/MOSSFET) | fd1933f3 | Released original, v2, v2 pruned with their residual block counts |
| flux_capacitor, flux_capacitor_2, flux_capacitor_4, flux_capacitor_8 | [Capacitor](https://huggingface.co/data-archetype/capacitor_decoder) | 1dada1b8 | Linear DDIM schedule, 1, 2, 4 or 8 evaluations, no guidance, on-device Gaussian |

Packed FLUX.2 uses the official 2 × 2 permutation and 128-channel normalization.
Decoder variants never change the benchmark encoder. Capacitor uses its own
unwhitening after packing. Its audited inference sources are digest-checked
before importing. Texture and style specializations may score poorly on
ordinary SDR photos. The scores only address the requested task.

## Steppe translators

| Keys | Weights | Revision | Sampling |
|---|---|---|---|
| h3_flux_* | [H3 → FLUX.2](https://huggingface.co/TensorForger/Steppe-H3-to-Flux.2) | 1691717f | 1 step with stock, Small or TAEF2. Euler 4 and 30 at shift 2 with Small |
| h3_ay_* | [H3 → AyVAE](https://huggingface.co/TensorForger/Steppe-H3-to-AyVAE-2D) | e8f32f77 | Base 4 and one-step release, each on all three efforts |
| flux_ay_* | [FLUX.2 → AyVAE](https://huggingface.co/TensorForger/Steppe-Flux.2-to-AyVAE-2D) | e81f3ae4 | Same, plus 2 calls starting at zero, High and Medium |
| flux_ay_quality_high, flux_ay_20_*, flux_ay_rf_high | Project checkpoints ayvae_flux_v1_{quality,20,rf} | final.safetensors | Additional size and distillation controls |

[AyVAE-2D](https://huggingface.co/TensorForger/AyVAE-2D) uses the released high
RGB branch and joint medium or preview low branches with the actual opaque
alpha code. Multiple Ay calls use shift 1.25 and correction 0.55. T=1 means
unit initial noise. The two-call and 502M quality controls start at zero.
All latency values include the final renderer. See [the adapters](references.py)
for the exact keys and [the AyVAE pipeline](../../docs/pipelines/ayvae.md)
for restoring the models.

## Scope decisions

The search also returned model mirrors, alternate precision copies, generation
LoRAs, video-only VAEs requiring temporal context and super-resolution decoders.
Examples include [CodecOPSD](https://huggingface.co/HikariDawn/CodecOPSD-H3-Image),
[H3 X2](https://huggingface.co/speach1sdef178/MiniMax-H3-X2-Detail-VAE)
and [PiD](https://huggingface.co/nvidia/PiD). These are outside the matched
single-image inventory. A one-frame preview is included when an explicit
compatible input or image head exists.

### Rechecking one-code paths in video releases

Two video releases have inference code capable of producing a single
image. For the original video decoder and the multi-turn fine-tune,
use the same temporal padding as Crisp. This was selected on training
crops. Take the first valid output after leading frame removal. All
copies have the exact same native image posterior mean. No audio,
other video codes or new encoder evaluations enter this comparison.
Check the code digests for Crisp and Sol before importing them with
isolated Python.

| Key | Source | Revision | Still-image convention |
|---|---|---|---|
| h3_crisp | [CrispVAE](https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE/blob/main/ComfyUI-H3-CrispVAE/crispvae.py) | 990ab232 | Official still branch in `decode_latent`. Repeat one latent five times and use the first output from the BF16 model. Keep it on GPU. |
| h3_sol, h3_sol_single | [Sol-H3](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE/blob/main/code/sol_h3_vae/decoder.py) | 6a8a33fc | PyTorch reference engine with five copies or a single temporal position. |
| h3_video | [H3 video](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/vae) | 12253298 | Five copies per tile on 25 overlapping tiles. |
| h3_mt | [H3-VAE-MT](https://huggingface.co/lovartai/H3-VAE-MT/tree/main/vae) | c84c171c | Same adaptation of the multi-turn video fine-tune. |

### Additional controls

The first 46 include the full released Steppe translator pairs and the
90-minute FLUX.2 quality checkpoint at its reconstruction setting. The
[original quality ablation](../../reports/ayvae/flux_translator.md)
also reported a stronger patch FID at unit initial noise. Add the
following controls to cover that setting, the earlier 60-minute flow,
the smaller RF pilot and the effect of noise on H3.

| Keys | Weights | Sampling |
|---|---|---|
| flux_ay_quality1_high | ayvae_flux_v1_quality | 502M EMA, four corrected calls, unit noise |
| flux_ay_flow_high | ayvae_flux_v1_flow | 502M EMA, four corrected calls, unit noise |
| flux_ay_100_high, flux_ay_100_medium | ayvae_flux_v1_100 | 103M pilot EMA, one call, unit noise |
| h3_ay_zero_high | Released Steppe H3 → Ay base | Four corrected calls, zero start |

The extra OpenMOSS SFT control has 138 decoder tensors and two post-quant
tensors that match BFL Small exactly. Its running mean and variance match
Klein 4B. Using those statistics instead of using the Small bundle changes
patch FID by +0.00042 and PSNR by +0.00003 dB on Axis v1 1k, direct BF16,
native clean means, no HFF. The 12 saved PNG pairs differ by 0.100 levels
on average.
