"""Check the stock and High images in two independent generated-latent studies."""

import argparse
import json
from statistics import mean

from stdev.paths import RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"


def measurements(source: str, stage: str) -> list[dict]:
    """Require identical direct decodes, controls, and generator code digests."""
    baseline = json.loads((PHASE / f"response_{stage}_{source}.json").read_text())
    data = json.loads((PHASE / f"generator_noise_{stage}_{source}.json").read_text())
    if not data:
        raise ValueError(source)
    for ref, row in zip(baseline, data, strict=True):
        if (
            ref["trial"] != row["trial"]
            or ref["seed"] != row["seed"]
            or ref["decoder"] != row["high"]
            or ref["stock"]["sha256"] != row["stock"]["sha256"]
            or ref["stage"] != row["stage"]
            or row["stage"] != stage
            or row["trial"]["source"] != source
        ):
            raise ValueError("Different inputs or weights")
        for key, reference, target in (
            ("direct", "original", "direct"),
            ("control", "reencoded", "projected"),
        ):
            test = row["tests"][key]
            if (
                ref["stock"][reference] != test["stock_png"]
                or ref["results"][target]["file"] != test["high_png"]
                or ref["cells"] != test["smooth_cells"]
            ):
                raise ValueError(f"{source} {ref['trial']['name']} {key} differs")
        row["response"] = ref
    return data


def summary(stage: str) -> str:
    """Report projection statistics and differences for each scene and arm on the same mask."""
    lines = [
        "## How much texture comes from the generator's starting noise?",
        "",
        "Each row uses the final sampled code, the clipped stock image, and its",
        "clean posterior mean. Project the change from the mean to the sampled",
        "code onto the original initial noise field. Compare the projection",
        "with an independent noise field scaled to the same length. The",
        "last two controls keep just the projected component or neither",
        "component of the change. All altered inputs are diagnostics only.",
        "",
        "The correlations use the final code and a noise field after removing a",
        "local 3×3 mean from each. Share is the fraction of the squared",
        "round-trip change explained by the projection, without filtering.",
        "The two coefficients multiply the starting noise in the sampled code",
        "and in the change, respectively.",
        "",
        "| Source | Scene | Correlation | Independent | Sample coefficient | Change coefficient | Share |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    data = {key: measurements(key, stage) for key in ("h3", "flux")}
    labels = {"h3": "H3", "flux": "Klein"}
    for key, rows in data.items():
        for row in rows:
            stats = row["stats"]
            lines.append(
                f"| {labels[key]} | {row['trial']['name']} | {stats['high_pass_match']:.3f} | "
                f"{stats['high_pass_other']:.3f} | {stats['initial_coefficient']:.3f} | "
                f"{stats['coefficient']:.3f} | {stats['fraction']:.2%} |"
            )
    lines += [
        "",
        "Texture is the RMS of neighbor differences in the same smooth cells",
        "of each image. The last two columns compare each decode with the",
        "original stock output across all pixels. Use RGB byte levels and",
        "equal image weights. Decoder noise is fixed per scene. The direct",
        "and clean-mean PNGs match the independent decoder noise study by SHA-256.",
        "",
        "| High run | Variant | Stock texture | High texture | Stock MAE | High MAE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, rows in data.items():
        (run,) = set(row["high"]["run"] for row in rows)
        prefix = labels[key] + " " + run.removeprefix("run_")
        for condition, label in (
            ("direct", "Original"),
            ("aligned", "Remove projection"),
            ("unrelated", "Remove independent noise"),
            ("remainder", "Keep projection only"),
            ("control", "Clean mean"),
        ):
            values = [
                mean(row["tests"][condition][metric] for row in rows)
                for metric in ("stock_edges", "smooth_edges", "stock_change", "high_from_stock")
            ]
            lines.append(f"| {prefix} | {label} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    lines += [
        "",
        "### Changing decoder noise alone",
        "",
        "Keep the generator code fixed. Use the same cells as above.",
        "",
        "| Source | First seed | Second seed | Half noise | Zero noise | Halfway to mean with full noise |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, rows in data.items():
        values = [
            mean(row["response"]["results"][variant]["smooth_edges"] for row in rows)
            for variant in ("direct", "repeat", "half_noise", "zero_noise", "half_projected")
        ]
        lines.append(f"| {labels[key]} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    print(summary("preview" if args.preview else "selected"))
