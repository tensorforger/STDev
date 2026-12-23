# Steppe cards

Generators of the Steppe release visuals: README cards, covers, the registry icon and comparison videos. Pure PIL
(+ ffmpeg for videos), one shared style in `style.py` (palette, fonts, supersampled layers, grids, the Steppe mark).

```bash
python scripts/release/cards/make_all.py            # everything -> ../tensorforger/assets/steppe
python scripts/release/cards/make_hero.py --output-directory dev/cards_preview/out   # one card
```

Inputs: ComfyUI results in `../comfyui_results` (`--input-directory`), benchmark results and predictions in
`outputs/benchmarks/upscale_benchmark_axis_v1_1k`, ground truth in `data/benchmarks/axis_v1_1k_wan_2x`, autoresearch logs.

| script | output | size |
|---|---|---|
| `make_hero.py` | `hero_cat` | 2400x1350 |
| `make_benchmark_plot.py` | `benchmark_plot` | 2400x1350 |
| `make_benchmark_table.py` | `benchmark_table` | 2400x1350 |
| `make_benchmark_gallery.py` | `benchmark_gallery` | 2400x1350 |
| `make_hff.py` | `hff_portrait` | 2400x1350 |
| `make_autoresearch.py` | `autoresearch` (+ `autoresearch_data.py` log parser) | 2400x1350 |
| `make_comparisons.py` | `compare_anime`, `compare_cloth`, `compare_leaves` | 2400x1350 |
| `make_how_it_works.py` | `how_it_works` | 2400x1350 |
| `make_models_lineup.py` | `models_lineup` | 2400x1350 |
| `make_workflow.py` | `workflow` (screenshot at native resolution) | 1920x(fit) |
| `make_covers.py` | `cover_banner_21x9`, `cover_16x9`, `cover_social_2x1`, `icon_400` | 2520x1080, 1920x1080, 1280x640, 400x400 |
| `make_flux2_comparisons.py` | `flux2_compare_{cat,neon,steppe,coffee,gulls,food,newspaper}` (input `../comfy_results_flux_2`, zooms from `flux2_zooms.json`) | 2400x1350 |
| `make_flux2_benchmark_plot.py` | `flux2_benchmark_plot` (`outputs/benchmarks/flux_upscale_benchmark_axis_v1_1k`) | 2400x1350 |
| `make_ayvae_benchmark_plot.py` | `ayvae_benchmark_plot` (`outputs/benchmarks/vae_roundtrip_axis_v1_1k_suite`, written to `../AyVAE-2D/assets`) | 2400x1350 |
| `make_steppe_1_3_0_card.py` | `steppe_1_3_0_vram_speed` (ComfyUI-Steppe 1.3.0 memory and latency, numbers inlined from its README) | 2400x1350 |
| `make_video.py` | `video_compare.mp4`, `video_compare_zoom.mp4` | 2568x1024, 32 fps |

Zoom editor of the FLUX.2 comparison cards: `python scripts/release/cards/edit_flux2_zooms.py` (tkinter) shows the boxes of
`flux2_zooms.json` on each image: drag to move, drag a corner or use the wheel to resize, +/- for the row weight
(box shape), live bicubic | Steppe preview, `r` renders the full card, Ctrl+S saves the JSON. Then rerun
`make_flux2_comparisons.py`.

Every card is written as PNG (master) and JPG (web). Patch comparisons: the bicubic tile is upscaled by the same
factor as the Steppe output, then both get the same display resize.

Fonts: Inter and JetBrains Mono (SIL Open Font License, see `fonts/`). Benchmark images: Axis-V1 by refine-axis
(CC BY 4.0), credited on the cards that show them.

## Steppe 2.0

Run these commands from the STDev root. The Steppe 2.0 cards, benchmarks and route map use the same fonts and drawing layers as the FLUX.2 cards.

```bash
python scripts/release/cards/prepare_axis_photos.py \
  --output-directory outputs/steppe2_cards
python scripts/release/cards/make_ayvae_comparisons.py \
  --input-directory outputs/steppe2_cards --output-directory ../Steppe2HF
python scripts/release/cards/make_ayvae_benchmark_plot.py \
  --output-directory ../Steppe2HF/AyVAE-2D/assets
python scripts/release/cards/make_steppe_ayvae_benchmark_plot.py \
  --output-directory ../Steppe2HF/Steppe-AyVAE-2D/assets
python scripts/release/cards/make_steppe_route_benchmark.py \
  --output-directory ../Steppe2HF/Steppe-AyVAE-2D/assets
python scripts/release/cards/make_steppe_routes.py \
  --output-directory ../tensorforger/assets/steppe2
python scripts/release/cards/make_steppe_previews.py \
  --input-directory outputs/steppe2_cards --models-directory ../Steppe2HF \
  --example-directory ../ComfyUI-Steppe/example_workflows \
  --catalog-directory ../tensorforger/assets/steppe2/workflows
python scripts/release/cards/verify_steppe_gallery.py \
  --models-directory ../Steppe2HF --comfy-directory ../ComfyUI-Steppe \
  --assets-directory ../tensorforger/assets/steppe2
```

- [ayvae_zooms.json](ayvae_zooms.json) lists the original PNGs in column order. Each zoom is `[center_x, center_y, width]` in **source pixels**, optionally followed by a relative row height. For an upscale the first PNG is the original resolution, with bicubic interpolation applied only during rendering. For 1× translation the three columns are native, one step and four steps. For codec comparisons the four columns are the input, Low, Medium and High. The two settings cards reuse the same input and seed. `upscalers_coral` compares the four upscalers with High at 2×. `hff_globe` compares HFF and guidance during the second pass at 4×.
- [prepare_axis_photos.py](prepare_axis_photos.py) reproduces the 21 gallery photographs from [Axis-V1 1k](https://huggingface.co/datasets/refine-axis/axis-v1_1k) by refine-axis under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It reads `data/sources/axis-v1_1k` by default. Each `photo` record identifies the original JPEG, input dimensions, enlargement factor and crop centering. Fit the original to the target size with Lanczos, then downsample with Lanczos to make the input. Only the small file goes into the upscaling workflow. The columns are bicubic, Steppe and the withheld large crop. The three paired workflows show both Steppe 1.x and 2.0 between bicubic and the original crop. The 1× portrait uses a single fitted input and three decoders. This command replaces the inputs and reference crops only. Keep the source link and credit in each model card.
- Save the full-resolution images named in `images` under `outputs/steppe2_cards/`. The ComfyUI examples are in each model repository’s `examples/` folder. Use the same native reference for all branches of a graph. KVAE and dinac3 inputs come from their reference encoders and have no ComfyUI graph. All transparent images must have an alpha channel. The checkerboard is composited only for display.
- The generator writes 2400 × 1350 JPEG previews and lossless PNGs under each repository’s `assets/` folder. If `workflow` is present, it embeds that JSON in the full-size PNG. Test one comparison with `--only kingfisher --output-directory dev/cards_preview --workflow-directory ../Steppe2HF`.
- [Benchmark method and reproduction](../../../reports/ayvae/release_benchmark.md) cover the 512 → 1024 comparison. Supply `--results-directory` for a separate results tree. Check label positions after timing on a different GPU. The 1× codec plot uses the existing VAE roundtrip suite. [make_steppe_route_benchmark.py](make_steppe_route_benchmark.py) reads the 34 matched 1.x and 2.0 measurements in the `routes/` subdirectory of the same benchmark. Copy its JPEG and PNG to `../tensorforger/assets/steppe2/` for the node README.
- [make_steppe_routes.py](make_steppe_routes.py) writes the 2400 × 2078 ComfyUI overview as `latent_routes.png`.
- [make_steppe_previews.py](make_steppe_previews.py) matches each bundled 2.0 JSON to its byte-identical model repository example. It writes a square 560 px JPEG of the final result next to the workflow for **Templates → Extensions → Steppe**. For 1.x, put a rendered image or a frame from the video in `outputs/steppe2_cards/legacy/` using the JSON filename with a `.png` extension. Use `--output-directory` to check the crops before replacing previews. The node package ignores these local JPEGs. Keep public README images under `../tensorforger/assets/steppe2/` and link to that repository on GitHub.
- The optional `--catalog-directory` also writes 200 px thumbnails for every public 2.0 workflow in the index, including examples hosted only with the weights. These files belong in the GitHub assets repository. The 560 px local template thumbnails stay out of version control.
- [verify_steppe_gallery.py](verify_steppe_gallery.py) checks the model cards, embedded workflows, sample inputs, workflow index and linked assets. It also checks that Git sees no image files in ComfyUI-Steppe. After rerendering a featured card or the route benchmark, add `--refresh-copies` to replace the corresponding JPEG and PNG files in the local assets directory. The overview map and `ming_workflow.jpg` screenshot are separate originals. This command works offline.

## Steppe 2.0 hero

[make_steppe2_hero.py](make_steppe2_hero.py) draws the lettering before inference. Use the files in the local gallery’s `hero/` directory, or work on a copy in `outputs/steppe2_hero/`. The saved `steppe_nightfall.png` contains the MOSS-Image SFT workflow. To regenerate it, run `steppe_nightfall.json` in ComfyUI and save the 896 × 1152 output under that filename.

```bash
.venv/bin/python scripts/release/cards/make_steppe2_hero.py poster --directory outputs/steppe2_hero
```

Load the resulting `steppe_poster.png` in `steppe_hero_4x.json`. Run both 2× passes with 500M base, six steps each, guidance 1, HFF 0.80 then 0.62, seeds 200 and 201, and AyVAE High decoding. Save the original 3584 × 4608 PNG as `steppe_poster_4x.png` in the same directory.

```bash
.venv/bin/python scripts/release/cards/make_steppe2_hero.py card --directory outputs/steppe2_hero
```

The card uses matching crops from the full bicubic and Steppe enlargements. The script checks the poster against the typeset source and exports the PNG with its workflow, a JPEG and desktop and mobile WebP files. For the [16 MP memory check](../../../reports/ayvae/release_benchmark.md#16-mp-vram-check), use `steppe_hero_compact.json` with the same input and save its result separately.
