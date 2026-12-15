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
