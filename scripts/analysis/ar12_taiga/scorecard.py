"""Publish the paired benchmark, speed, seed and tiling records of the selected packages."""

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.vaes.taiga import EFFORTS, SOURCES, decoder_name

sys.path.insert(0, str(Path(__file__).parent))
from verify_release import (
    DATASETS,
    SEEDS,
    compare_scores,
    host_test,
    metrics,
    optimized_suffix,
    read,
    replays,
    tiles,
    timing,
    unique,
)

LABELS = {"h3": "MiniMax-H3-Image", "flux": "FLUX.2"}
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "taiga_scores.md"


@dataclass(frozen=True)
class Decoder:
    """Results for one deployed file identified by its SHA-256 digest."""

    weights: dict
    selected: dict
    scores: dict[str, list[dict]]
    latency: dict
    speedup: float
    photo: dict
    mosaic: dict
    host: dict

    @property
    def label(self) -> str:
        return LABELS[self.weights["source"]] + " " + self.weights["effort"].title()


def selections() -> tuple[list[Decoder], dict[str, dict]]:
    """Join only the final exports, requiring measured scores for all datasets and seeds."""
    choice = read("status")["selections"]
    artifacts = read("artifacts")
    rows = read("results")
    pairs = read("paired")
    times = read("timing")
    tiling = list(read("tiling").values())
    studies = read("host_state")
    result = []
    native = {}
    for source in SOURCES:
        series = times[source + "_final"]
        native[source] = series["results"][source + "_stock_graph"]
        for level in reversed(EFFORTS):
            original = unique(rows, key=choice[source][level], source=source)
            weights = unique(
                artifacts,
                kind="decoder",
                filename=decoder_name(source, level),
                source=source,
                effort=level,
                run=original["name"],
                steps=original["steps"],
            )
            scores = {
                key: replays(pairs, weights, dataset, original) for key, dataset in DATASETS.items()
            }
            axis = scores["axis"][0]
            compare_scores(original, axis["candidate"])
            compare_scores(unique(rows, key=source + "_stock"), axis["baseline"])
            context = original.get("fused_context", False)
            rgb = original.get("fused_rgb", False)
            _, gain = timing(series, weights, context, rgb)
            method = original["name"] + "_" + level + optimized_suffix(context, rgb)
            latency = series["results"][method]
            if latency["calls"] != 155:
                raise ValueError("Final tables require five complete timing blocks")
            photo, mosaic = tiles(tiling, weights)
            host = host_test(studies, weights, original, mosaic["device"])
            result.append(Decoder(weights, original, scores, latency, gain, photo, mosaic, host))
    return result, native


def graph_comparison(decoders: list[Decoder]) -> list[str]:
    """Join original graph quality to repeat timing with the same graph and reference identity."""
    methods = {
        "h3": (("h3_stock", "Stock"), ("h3_taeh3", "TAEH3")),
        "flux": (("flux_stock", "Stock"), ("flux_small", "BFL Small"), ("flux_taef2", "TAEF2")),
    }
    lines = [
        "## Quality and latency on Axis v1 1k",
        "",
        "All rows here use CUDA graphs. Compare each reference's scored graph with "
        "the corresponding timings from the same shuffled blocks as Taiga. Latency "
        "is the median of 155 synchronized batch-one calls on one RTX 5090 per encoder. "
        "Both tiny references are by madebyollin. The paired checks below use the "
        "original eager stock outputs. BF16 rounding can shift patch FID slightly.",
        "",
        "| Encoder | Decoder | Patch FID ↓ | Median ms ↓ | p95 ms | Whole FID ↓ | PSNR ↑ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    rows, blocks = read("results"), read("timing")
    for source, references in methods.items():
        comparison = []
        measures = blocks[source + "_final"]["results"]
        for key, name in references:
            score = unique(rows, key=key + "/graph", reference=True, source=source, graph=True)
            timing_row = measures[key + "_graph"]
            if not timing_row["graph"] or any(
                score[k] != timing_row[k] for k in ("sampler", "weights")
            ):
                raise ValueError(f"Mismatched reference for {key}")
            comparison.append((name, score, timing_row))
        for row in decoders:
            if row.weights["source"] == source:
                name = "Taiga " + row.weights["effort"].title()
                comparison.append((name, row.scores["axis"][0]["candidate"], row.latency))
        for name, score, times in comparison:
            metrics(score, DATASETS["axis"])
            if times["calls"] != 155 or len(times["block_medians"]) != 5:
                raise ValueError(f"Missing timing blocks for {name}")
            lines.append(
                f"| {LABELS[source]} | {name} | {score['patch_fid']:.4f} | "
                f"{times['median_ms']:.3f} | {times['p95_ms']:.3f} | "
                f"{score['fid']:.4f} | {score['psnr']:.3f} |"
            )
    return lines


def quality(decoders: list[Decoder], dataset: str) -> list[str]:
    """Summarize distribution and paired per-image measures on the same draws."""
    lines = [
        "| Decoder | Patch FID ↓ | Δ ± SE | Whole FID ↓ | PSNR ↑ | Δ dB | LPIPS ↓ | ΔE00 ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    seen = {}
    for row in decoders:
        source = row.weights["source"]
        pair = row.scores[dataset][0]
        stock = pair["baseline"]
        score = pair["candidate"]
        metrics = pair["strata"][0]["fidelity"]
        lpips = metrics["alex_lpips"]
        color = metrics["color_shift_32"]
        reference = (stock, lpips["baseline"], color["baseline"])
        if source not in seen:
            seen[source] = reference
            lines.append(
                f"| {LABELS[source]} stock | {stock['patch_fid']:.4f} | — | {stock['fid']:.4f} | "
                f"{stock['psnr']:.3f} | — | {lpips['baseline']:.4f} | {color['baseline']:.3f} |"
            )
        if reference != seen[source]:
            raise ValueError("Reference weights or fidelity measures changed across efforts")
        lines.append(
            f"| {row.label} | {score['patch_fid']:.4f} | {pair['patch_fid_difference']:+.4f} ± "
            f"{pair['patch_fid_local_se']:.4f} | {score['fid']:.4f} | {score['psnr']:.3f} | "
            f"{pair['psnr_difference']:+.3f} | {lpips['candidate']:.4f} | {color['candidate']:.3f} |"
        )
    return lines


def effort_comparison(decoders: list[Decoder]) -> list[str]:
    """Use the same scored images to compare consecutive effort levels within each family."""
    lines = [
        "## What the next effort buys",
        "",
        "Compare the larger effort with the preceding one on the same native means at seed 917. "
        "Added time uses the two median Axis latencies. A negative patch FID or LPIPS change "
        "is better. A positive PSNR change is better. The final two columns count images "
        "with lower LPIPS in the smoothest and most textured fifths of the original images.",
        "",
        "| Encoder | Set | Change | Added ms | Δ patch FID ± SE | Δ dB | Δ LPIPS × 1,000 | Lower LPIPS | Smooth | Textured |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pairs = read("paired")
    for source in SOURCES:
        levels = {d.weights["effort"]: d for d in decoders if d.weights["source"] == source}
        for split, label in (("axis", "Axis"), ("holdout", "Reserved")):
            for before, after in zip(EFFORTS[:-1], EFFORTS[1:], strict=True):
                small, large = levels[before], levels[after]
                baseline = small.scores[split][0]
                candidate = large.scores[split][0]
                item = unique(
                    pairs,
                    dataset=DATASETS[split],
                    first=baseline["second"],
                    second=candidate["second"],
                )
                difference = (
                    candidate["candidate"]["patch_fid"] - baseline["candidate"]["patch_fid"]
                )
                if (
                    item["baseline"] != baseline["candidate"]
                    or item["candidate"] != candidate["candidate"]
                    or abs(item["patch_fid_difference"] - difference) > 0.002
                    or item["images"] != 1000
                    or [r["count"] for r in item["strata"]] != [1000] + [200] * 5
                ):
                    raise ValueError("Effort comparison must reuse the package measurements")
                lpips = [r["fidelity"]["alex_lpips"] for r in item["strata"]]
                for index, score in enumerate(lpips):
                    for field, row in [("baseline", baseline), ("candidate", candidate)]:
                        expected = row["strata"][index]["fidelity"]["alex_lpips"]["candidate"]
                        if not math.isclose(expected, score[field], abs_tol=1e-7):
                            raise ValueError("The groups of images differ across efforts")
                added = large.latency["median_ms"] - small.latency["median_ms"]
                lines.append(
                    f"| {LABELS[source]} | {label} | {before.title()} → {after.title()} | "
                    f"{added:+.2f} | {item['patch_fid_difference']:+.4f} ± {item['patch_fid_local_se']:.4f} | "
                    f"{item['psnr_difference']:+.3f} | {1000 * lpips[0]['delta']:+.3f} | "
                    f"{lpips[0]['improved']:.1%} | {lpips[1]['improved']:.1%} | {lpips[5]['improved']:.1%} |"
                )
    return lines


def photo_comparison(decoders: list[Decoder], photos: dict) -> list[str]:
    """Match the 512-pixel tiled result to the native control on the same 16 real photos."""
    lines = [
        "",
        "## Reconstruction on the 16 real 4K photographs",
        "",
        "Compare tiled Taiga with native H3 tiles and full-frame FLUX.2 on the same clean "
        "posterior means. Average PSNR per photograph after clipping and before byte rounding. "
        "Use BF16, no HFF, and seed 917 plus the photo index for stochastic Taiga. Uncertainty "
        "is the paired standard error over these 16 photos.",
        "",
        "| Decoder | Stock dB | Taiga dB | Δ dB ± SE | Higher PSNR |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in decoders:
        source = row.weights["source"]
        native = photos["stock"][source]["summary"]["psnr"]
        candidates = [
            item
            for key, item in photos["pairs"].items()
            if key.endswith("_masked") == (row.weights["effort"] != "low")
            and "512" in item
            and math.isclose(item["512"]["psnr"], row.photo["psnr"])
        ]
        result = unique(
            candidates, source=source, sha256=row.weights["sha256"], run=row.weights["run"]
        )["512"]
        if not math.isclose(result["psnr"] - native, result["delta"], abs_tol=1e-10):
            raise ValueError("Mismatched native 4K comparison")
        lines.append(
            f"| {row.label} | {native:.3f} | {result['psnr']:.3f} | "
            f"{result['delta']:+.3f} ± {result['se']:.3f} | {result['wins']}/16 |"
        )
    return lines


def noise_comparison(decoders: list[Decoder]) -> list[str]:
    """Describe changes within images, retaining each measured model, seed and input digest."""
    lines = [
        "",
        "### Pixel variation across three passes",
        "",
        "Compare all three pairs of outputs for each stochastic decoder. Report pooled "
        "root mean squared changes in byte levels for individual RGB values and 32 × 32 "
        "block means. The fifths use the weakest and strongest luminance edges in the "
        "original images. The noise share estimates the fraction of squared error to "
        "the original that varies with decoder noise. It divides sample variance across "
        "seeds by the three-pass mean squared error. The paired standard error covers "
        "images at these fixed seeds. Direct decoders have no sampling step.",
        "",
        "| Decoder | Set | RMS to original | RMS between seeds | Smoothest fifth | Most textured fifth | Block RMS between seeds | Noise share |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in decoders:
        if not row.selected.get("noise"):
            continue
        for split, name in (("axis", "Axis"), ("holdout", "Reserved")):
            key = f"variation/{row.weights['source']}_{row.weights['effort']}_{split}"
            stats = read(key)
            draws = [item["candidate"] for item in row.scores[split]]
            if (
                stats["dataset"] != DATASETS[split]
                or stats["count"] != 1000
                or len(stats["groups"]) != 6
                or stats["sha256"] != row.weights["sha256"]
                or stats["selection"] != row.selected["key"]
                or stats["hff"] is not None
                or stats["seeds"] != list(SEEDS)
                or stats["bytes"] != [s["rgb_sha256"] for s in draws]
            ):
                raise ValueError(key)
            groups = stats["groups"]
            rgb = groups[0]["rgb"]
            coarse = groups[0]["block_rgb"]
            for scale in ("rgb", "block_rgb"):
                for field in ("rmse", "pair_rms", "seed_sigma"):
                    expected = sum(g[scale][field] ** 2 for g in groups[1:]) / 5
                    if not math.isclose(groups[0][scale][field] ** 2, expected, rel_tol=1e-8):
                        raise ValueError((key, field))
            lines.append(
                f"| {row.label} | {name} | {rgb['rmse']:.3f} | {rgb['pair_rms']:.3f} | "
                f"{groups[1]['rgb']['pair_rms']:.3f} | {groups[5]['rgb']['pair_rms']:.3f} | "
                f"{coarse['pair_rms']:.3f} | {100 * rgb['share']:.2f} ± {100 * rgb['se']:.2f}% |"
            )
    return lines


def render(
    decoders: list[Decoder],
    native: dict[str, dict],
    photos: dict | None = None,
    variation: bool = False,
) -> str:
    """Produce a standalone Markdown report using only recorded measurements."""
    lines = [
        "# Taiga · decoder measurements",
        "",
        "Each decoder receives the frozen native encoder’s clean posterior mean. "
        "Use 1,000 images per set, 1024² RGB, no HFF, seed 917. Each image contributes "
        "16 patches of 256². Paired differences subtract the corresponding stock score. "
        "The local patch FID standard error treats each image as one observation at fixed "
        "weights and seed. It excludes model selection and training randomness.",
        "",
        "LPIPS uses AlexNet. ΔE00 measures the CIEDE2000 color difference after averaging "
        "RGB into a 32 × 32 grid. Lower is better for both.",
        "",
        *graph_comparison(decoders),
        "",
        "## Paired comparisons on Axis v1 1k",
        "",
        "This is the selection benchmark. Reconstructions from the deployed BF16 graphs "
        "were checked against the original sweep.",
        "",
        *quality(decoders, "axis"),
        "",
        "## Reserved 4KLSDB photographs",
        "",
        "The same frozen choices and native references on separate photos held back until "
        "selection. A different image population changes the absolute FID scale.",
        "",
        *quality(decoders, "holdout"),
        "",
        *effort_comparison(decoders),
        "",
        "## Batch-one latency on RTX 5090",
        "",
        "Five shuffled blocks of 31 timed calls per method on one card per encoder. "
        "Medians and 95th percentiles use all 155 synchronized CUDA graph calls. "
        "Inference includes input copy, sampling where applicable and independent RGB output. "
        "Speedups use the corresponding captured stock decoder.",
        "",
        "| Decoder | Median ms | p95 ms | Block medians ms | Speedup |",
        "|---|---:|---:|---:|---:|",
    ]
    seen = set()
    for row in decoders:
        source = row.weights["source"]
        entries = []
        if source not in seen:
            entries.append((LABELS[source] + " stock", native[source], 1.0))
            seen.add(source)
        entries.append((row.label, row.latency, row.speedup))
        for name, timed, gain in entries:
            blocks = timed["block_medians"]
            lines.append(
                f"| {name} | {timed['median_ms']:.3f} | {timed['p95_ms']:.3f} | "
                f"{min(blocks):.3f}–{max(blocks):.3f} | {gain:.2f}× |"
            )
    lines.extend(
        [
            "",
            "## Sensitivity to decoder noise",
            "",
            "Each column is an independent pass over all 1,000 images. Direct decoders "
            "have no noise input and need one pass. The seeds control texture noise, while "
            "encoder means and trained weights stay fixed.",
            "",
            "| Decoder | Set | "
            + " | ".join("Patch FID " + str(seed) for seed in SEEDS)
            + " | Range |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in decoders:
        for split, name in (("axis", "Axis"), ("holdout", "Reserved")):
            draws = row.scores[split]
            values = [draw["candidate"]["patch_fid"] for draw in draws]
            cells = [f"{v:.4f}" for v in values] + ["—"] * (len(SEEDS) - len(values))
            spread = f"{max(values) - min(values):.4f}" if len(values) > 1 else "—"
            lines.append(f"| {row.label} | {name} | " + " | ".join(cells) + f" | {spread} |")
    if variation:
        lines.extend(noise_comparison(decoders))
    lines.extend(
        [
            "",
            "## Large images with 512-pixel tile centers",
            "",
            "All large-frame measurements below use the current runtime. High and Medium mask "
            "the final partial attention windows. Low has no such windows.",
            "",
            "The 4K test uses 16 real images in two orientations. Error is the mean absolute "
            "difference from a full-frame decode with identical noise, in 8-bit levels before "
            "clipping. Edge error compares the change in that difference across tile boundaries "
            "with adjacent-pixel differences across the full image.",
            "",
            "The 8K stress test assembles four 4K latent maps. The 8K time and memory refer "
            "to whichever orientation used more memory. Peak allocated GPU memory includes "
            "weights and input. Extra memory excludes them. CPU output and host buffers are "
            "outside these counts.",
            "",
            "| Decoder | 4K s | Peak MiB | Extra MiB | Error | Edge / all | 8K s | Peak MiB | Extra MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in decoders:
        p = row.photo
        m = row.mosaic
        lines.append(
            f"| {row.label} | {p['latency_ms'] / 1000:.3f} | {p['allocated_mib']:.0f} | "
            f"{p['workspace_mib']:.0f} | {p['mae']:.4f} | {p['seam_gradient_mae']:.4f} / "
            f"{p['gradient_mae']:.4f} | {m['median_ms'] / 1000:.3f} | {m['peak_mib']:.0f} | "
            f"{m['workspace_mib']:.0f} |"
        )
    if photos is not None:
        lines.extend(photo_comparison(decoders, photos))
    lines.extend(
        [
            "",
            "## Keep the image and sampler state in CPU RAM",
            "",
            "These measurements use the same weights, one 4K landscape photograph and "
            "an 8K mosaic. Peak memory includes the model. Extra memory counts additional "
            "GPU allocations during the call. The input and assembled output live on CPU. "
            "As in the tiled test above, the stochastic models use pinned host buffers and "
            "groups of two blocks. Prepare matched texture noise before timing. Warm up once, "
            "then take the median time and highest memory usage over two calls. "
            "Error is measured against the matching full-frame 4K reconstruction.",
            "",
            "| Model | 4K s | Peak MiB | Extra MiB | 4K MAE | 4K max | 8K s | Peak MiB | Extra MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in decoders:
        p, m = row.host["4k"], row.host["8k"]
        lines.append(
            f"| {row.label} | {p['latency_ms'] / 1000:.3f} | {p['allocated_mib']:.1f} | "
            f"{p['workspace_mib']:.1f} | {p['mae']:.4f} | {p['maximum']:.2f} | "
            f"{m['latency_ms'] / 1000:.3f} | {m['allocated_mib']:.1f} | {m['workspace_mib']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Deployed weights",
            "",
            "| Decoder | Trial and checkpoint | Parameters M | Sampler | Noise scale | File MiB |",
            "|---|---|---:|---|---:|---:|",
        ]
    )
    for row in decoders:
        r = row.selected
        checkpoint = r["variant"].split("/")[0] if "/" in r["variant"] else "model"
        lines.append(
            f"| {row.label} | {r['name'][-4:]} · {checkpoint} | {r['parameters'] / 1e6:.2f} | "
            f"{r['sampler']} | {r.get('noise') or 0:g} | {row.weights['bytes'] / 2**20:.2f} |"
        )
    for row in decoders:
        lines.extend(["", f"`{row.weights['filename']}`  ", f"SHA-256 `{row.weights['sha256']}`"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = render(*selections(), photos=read("photos"), variation=True)
    if not args.write:
        print(report, end="")
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(report)
    temporary.replace(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
