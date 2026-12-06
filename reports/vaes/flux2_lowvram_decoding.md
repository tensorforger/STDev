# FLUX.2 decoding at 4096² on low VRAM: native paths, third-party nodes, our local decoder

Date: 2026-12-06. Status: reference.

Setup: ComfyUI 720e92363 (comfy-kitchen 0.2.42), RTX 5090, fp16 (ComfyUI's default VAE dtype on NVIDIA), 3 4KLSDB
images center-cropped and resized to 4096², encoded with the FLUX.2 encoder (latent 128 x 256 x 256). Every method runs
through ComfyUI's own code (`VAE.decode`, `VAE.decode_tiled`, node classes). Latency: second run on the first image.
VRAM: peak allocated during the call with all models unloaded before (weights included; CUDA context and display
memory not included). Reference: the original small decoder, untiled `VAEDecode`. Low-pass drift: mean abs difference
after 32 px average pooling ([0, 1] scale). Script: `scripts/analysis/flux2_small_decoder/lowvram/compare_decoders.py`; results and
center crops: `outputs/benchmarks/flux2_lowvram_decode_4096/`.

| Decoder, node | time s | peak VRAM GiB | PSNR vs reference | PSNR vs GT | mean color shift | low-pass drift |
|---|---|---|---|---|---|---|
| small, `VAEDecode` (reference) | 1.98 | 6.46 | - | 34.26 | - | - |
| small, `VAEDecodeTiled` 512 / 64 | 3.63 | 0.35 | 24.13 | 23.71 | 0.0056 | 0.0479 |
| small, `VAEDecodeTiled` 1024 / 128 | 3.73 | 0.66 | 25.37 | 24.67 | 0.0040 | 0.0414 |
| small, automatic OOM fallback (3-pass 1024 px tiles) | 5.52 | 0.66 | 25.27 | 24.61 | 0.0043 | 0.0418 |
| full FLUX.2, `VAEDecode` | 2.90 | 8.57 | 36.12 | 34.03 | 0.0008 | 0.0020 |
| full FLUX.2, `VAEDecodeTiled` 512 / 64 | 5.11 | 0.45 | 23.88 | 23.73 | 0.0066 | 0.0475 |
| TAEF2, `VAEDecode` | 0.22 | 10.05 | 30.92 | 30.54 | 0.0036 | 0.0079 |
| local v1 (ours), `VAEDecode` | 1.97 | 6.46 | 30.03 | 29.12 | 0.0060 | 0.0212 |
| local v1 (ours), `VAEDecodeTiled` 512 / 64 | 3.68 | 0.35 | 30.27 | 29.31 | 0.0055 | 0.0207 |
| local v2 (ours), `VAEDecodeTiled` 512 / 64 | 3.66 | 0.35 | 30.54 | 29.51 | 0.0063 | 0.0201 |

- The original small decoder untiled is the quality reference and needs 6.46 GiB at 4096² (the fused strip path; the
  peak is the 192-channel full-resolution upsample output, so ~26 GiB at 8192²). Below that, ComfyUI falls back to
  tiled decode (OOM fallback: 3 passes of 1024 px tiles), which loses 9-10 dB and shifts tone (low-pass drift 0.04-0.05);
  bigger tiles help little. The full FLUX.2 decoder behaves the same tiled.
- Our local decoder tiled: same VRAM and latency as native tiling, +6 dB vs the reference and less than half the
  low-pass drift of any native tiled path, no seams; but -4 dB vs untiled decoding and an in-image tone drift (0.02).
- TAEF2: fastest (0.22 s) and better tone than our decoder (drift 0.008), but in ComfyUI it decodes untiled with 10 GiB
  at 4096². Correction (same day): TAEF2 is **not** free of global normalization: ComfyUI's `DecoderFlux2` uses
  `use_gn=True`, i.e. 3 mid-block GroupNorms (`Block.pool`, `GroupNorm(4, ...)`); a lone 512 px tile is spatially
  aligned with the full decode but shifts color (-0.020 / -0.015 / -0.007; `scripts/analysis/flux2_small_decoder/lowvram/taef2_tile_check.py`).
  Roundtrip texture: TAEF2 +~1.5 patch_fid over the full decoder (`CONTEXT.md` section 5), our local decoder 2.4 vs
  0.68 (`flux2_small_decoder_tiling.md`).

## Third-party nodes (run 2026-12-06, same setup)

Clones in `dev/flux2_small_vae/third_party/` (not in git: DazzleNodes/Dazzle-ComfyUI-TiledDiffusion, TBG ColorFix,
ComfyUI-VAE-Utils), loaded through `importlib` (the Dazzle pack's `utils.py` shadows ComfyUI's
`utils` package when its directory is put on `sys.path`; inside ComfyUI it loads as a package and does not clash).

| Decoder, node | time s | peak VRAM GiB | PSNR vs reference | PSNR vs GT | mean color shift | low-pass drift |
|---|---|---|---|---|---|---|
| small, Tiled VAE (Dazzle) fast, tile 512 | 2.53 | 0.95 | 36.70 | 31.53 | 0.0027 | 0.0097 |
| small, Tiled VAE fast, tile 768 | 2.51 | 1.47 | 38.09 | 32.04 | 0.0021 | 0.0079 |
| small, Tiled VAE fast, tile 1024 | 2.33 | 2.16 | 39.37 | 32.45 | 0.0017 | 0.0065 |
| small, Tiled VAE exact, tile 512 | 18.87 | 0.84 | 38.98 | 32.22 | 0.0026 | 0.0084 |
| small, Tiled VAE exact, tile 1024 | 14.26 | 2.23 | 40.80 | 32.69 | 0.0023 | 0.0063 |
| small, TBG VAEDecodeColorFix | 2.26 | 0.21 | 23.05 | 22.77 | 0.0074 | 0.0536 |

- Tiled VAE (GroupNorm statistics shared across tiles) keeps the original weights and beats every other low-VRAM path:
  fast mode at 512 px tiles is +6 dB over our local decoder (36.7 vs 30.5 vs the reference), half its tone drift, at
  0.95 GiB and 2.5 s (our decoder tiled: 0.35 GiB, 3.7 s). Exact mode adds ~1-2 dB at 7x the time. Visually (center crops,
  `compare_ref_tiledvaefast_localv2_nativetiled.png`) fast mode is close to the reference, slightly more contrast; our
  decoder is lighter / less saturated; native tiling shifts warm.
- TBG ColorFix is native tiling with 256 px tiles: worse than native 512 px tiling for this decoder.

## Recommendation for low VRAM (FLUX.2 small decoder, 4096²)

1. Free VRAM >= ~7 GB at decode time: native `VAEDecode` (6.5 GiB peak, exact, 2 s). Do not tile.
2. Otherwise: Tiled VAE Decode (`DazzleNodes/Dazzle-ComfyUI-TiledDiffusion`), `fast` on, tile 768-1024 px if 1.5-2.2 GiB
   are free, 512 px down to ~1 GiB; `fast` off for the last ~1-2 dB if time does not matter.
3. Avoid native `VAEDecodeTiled`, the automatic OOM fallback and TBG ColorFix (-10 dB, visible tone shift); TAEF2 is not a
   low-VRAM option in ComfyUI as of this version (untiled 10 GiB, no working tiled path, see below).
4. Our tile-exact local decoder is dominated by Tiled VAE fast on quality, drift and speed; it only wins on VRAM
   (0.35 vs 0.95 GiB) and needs no custom node. Recommended only where custom nodes are not possible and native tiling
   is required; not as a general replacement.

## TAEF2 tiled decoding: no working node (checked 2026-12-06)

`scripts/analysis/flux2_small_decoder/lowvram/taef2_nodes_check.py`, 2048² latent:

| Node | result |
|---|---|
| native `VAEDecode` | correct, 2048² (untiled, 10 GiB at 4096²) |
| native `VAEDecodeTiled` | wrong size, 1024²: `comfy/sd.py` sets the 16x ratio only for the 64-channel TAE, TAEF2 keeps 8x |
| TBG `VAEDecodeColorFix` | wrong size, 1024² (uses the same `vae.upscale_ratio`) |
| Dazzle / shiimizu Tiled VAE | fails (`'TAESD' object has no attribute 'encoder'`): supports only the KL decoder layout |
| ComfyUI-VAE-Utils `VAE Decode (VAE Utils)` (tiling option) | own copy of `comfy.sd.VAE`, TAESD branch with ratio 8 and 32 latent channels: no TAEF2 handling |

With the ratio patched to 16 (one line in `comfy/sd.py`, harness only) native tiling runs but scores 23.5 dB vs the small
decoder reference (low-pass drift 0.046), as bad as native tiling of the KL decoders, because of the mid-block GroupNorms.
A usable tiled TAEF2 would need both the ratio fix and GroupNorm statistics shared across tiles (as Tiled VAE does for
the KL decoder).
