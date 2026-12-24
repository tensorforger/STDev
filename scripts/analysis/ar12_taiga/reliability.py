"""Summarize repeated PSNR losses and the paired check on six unusually shaped photographs."""

import argparse
import json
import math
from statistics import mean

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
LABELS = {"h3": "H3", "flux": "FLUX.2"}


def read(name: str) -> dict | list:
    """Read an AR12 table without looking at local model files."""
    return json.loads((PHASE / (name + ".json")).read_bytes())


def case_table() -> str:
    """Separate a squared RGB error into image mean, block mean, and within-block terms."""
    selection = {(i["source"], i["effort"]): i for i in read("outcomes") if i["dataset"] == "axis"}
    groups = []
    for source in LABELS:
        item = read("reconstruction_cases_" + source)
        assert item["seed"] == 917 and item["reference"] == source + "_stock_917"
        for effort in ("medium", "high"):
            model = selection[source, effort]
            assert model["sha256"] == item["files"][effort]
            failures = [r for r in item["rows"] if effort + "_persistent" in r["reasons"]]
            assert len(failures) == model["all_images"]["persistent"]
            if not failures:
                continue
            lines = [
                f"### {LABELS[source]} {effort.title()} · {len(failures)} repeated losses",
                "",
                "| Axis image | Stock dB | Taiga dB | Δ dB | Δ MSE | Image mean | Local means | Within blocks |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            totals = []
            for row in sorted(failures, key=lambda item: item["index"]):
                stock = row["scores"]["stock"]
                model = row["scores"][effort]
                for r in (model, stock):
                    assert 0 <= r["constant_mse"] <= r["block_mse"] <= r["mse"]
                    assert math.isclose(r["mse"], 255**2 * 10 ** (-r["psnr"] / 10), rel_tol=1e-8)
                delta = model["psnr"] - stock["psnr"]
                assert delta < -1
                total, block, constant = (
                    model[k] - stock[k] for k in ("mse", "block_mse", "constant_mse")
                )
                parts = (total, constant, block - constant, total - block)
                totals.append(parts)
                lines.append(
                    f"| {row['index']:04d} · {row['name'].split('/')[-1].removesuffix('.jpg')} | {stock['psnr']:.2f} | {model['psnr']:.2f} | {delta:+.2f} | "
                    + " | ".join(f"{x:+.3f}" for x in parts)
                    + " |"
                )
            averages = [mean(items) for items in zip(*totals, strict=True)]
            assert math.isclose(averages[0], sum(averages[1:]))
            lines += [
                "| Mean | | | | " + " | ".join(f"{x:+.3f}" for x in averages) + " |",
                "",
                f"The change in squared error of block averages accounts for {100 * sum(averages[1:3]) / averages[0]:.1f}% of the total excess MSE. The image-wide mean alone accounts for {100 * averages[1] / averages[0]:.1f}%.",
            ]
            groups.append("\n".join(lines))
    return "\n\n".join(groups)


def photo_table() -> str:
    """Compare both edge modes to ground truth using matched weight, scene and seed identities."""
    weights = {
        (r["source"], r["effort"]): r["sha256"] for r in read("artifacts") if r["kind"] == "decoder"
    }
    lines = [
        "| Encoder | MP | Decoder | Old dB | Current dB | Δ vs stock | Beat stock | Worst Δ | Photo | Peak flat color |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for source, label in LABELS.items():
        original = read("photo_spots_selected_" + source)
        final = read("photo_spots_masked_" + source)
        assert final["mask_partial"] and not original.get("mask_partial")
        assert original["weights"] == final["weights"]
        assert final["seed"] == original["seed"] == 917 and final["hff"] is None
        for effort in ("high", "medium", "low"):
            assert weights[source, effort] == final["weights"][effort]["sha256"]
        for area in (1, 4):
            old = [i for i in original["rows"] if i["megapixels"] == area]
            new = [i for i in final["rows"] if i["megapixels"] == area]
            assert len(old) == len(new) == 6
            for a, b in zip(old, new, strict=True):
                assert (a["name"], a["rgb_sha256"]) == (b["name"], b["rgb_sha256"])
                assert math.isclose(
                    a["scores"]["stock"]["psnr"], b["scores"]["stock"]["psnr"], abs_tol=1e-5
                )
            for key in new[0]["scores"]:
                before = mean(r["scores"][key]["psnr"] for r in old)
                after = mean(r["scores"][key]["psnr"] for r in new)
                shifts = [
                    (r["scores"][key]["psnr"] - r["scores"]["stock"]["psnr"], r["name"])
                    for r in new
                ]
                diff, name = min(shifts)
                chroma = max(r["scores"][key]["flat"]["magnitude"] for r in new)
                success = sum(d > 0 for d, _ in shifts)
                reference = (
                    "— | — | — | —"
                    if key == "stock"
                    else f"{mean(d for d, _ in shifts):+.3f} | {success}/6 | {diff:+.3f} | {name}"
                )
                lines.append(
                    f"| {label} | {area} | {key.title()} | {before:.3f} | {after:.3f} | {reference} | {chroma:.2f} |"
                )
    return "\n".join(lines)


def report() -> str:
    """Format the two independently selected stress studies."""
    return (
        """# Taiga · Repeated reconstruction losses and historical photos

Use BF16 and no HFF for the selected models at decoder seed 917. H3 uses
0188 EMA High at two calls, shift 2/3, correction 0.66, and 0194 raw Medium
at one call, both with unit noise. FLUX.2 uses raw High 0189 and Medium
0191 at three calls, shift 5/6, correction 0.4 and 0.55, noise 0.75 and
0.3. Low is direct 0192 EMA and 0193 raw respectively.

## Axis v1 1k · Persistent PSNR losses

Select every image more than 1 dB below the native eager decoder on
each of seeds 917, 6129 and 9337. All rows use
the same 1024² RGB target, clean native mean and rounded RGB outputs.
Compute the displayed errors on seed 917 only. Each change is Taiga
minus stock. For each decoder subtract the target, average each channel
in nonoverlapping 32² blocks, then average over the frame. The mean
squared error in 8-bit levels squared splits exactly into the squared
frame mean, variance of the block means and mean within-block variance.
The last three columns are the changes to those terms. A component may
improve even as the total increases. These cases were chosen for large
PSNR losses and cannot estimate the typical change.

"""
        + case_table()
        + """

## Six Axis originals with native aspect ratios

Revisit the same six difficult images from the earlier translator check.
Resize the originals near 1 and 4 MP and re-encode the whole frame. Use
accelerated full-frame Taiga with the original replicated boundaries and
then the current handling of partial windows. Measure against the original
resized RGB before rounding. Stock, Low and the one-step Steppe H3 to
FLUX.2 translator into BFL Small are unchanged. The translator uses HFF
0.9, guidance 1, unit noise and seed 4. Peak flat color gives the largest
channel range of a 16² mean RGB error after subtracting a local 80²
mean. Include only cells with original RGB RMS variation below six
levels. Each group has only six photographs.

"""
        + photo_table()
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.cases and args.write:
        parser.error("Write only a complete report")
    text = case_table() if args.cases else report()
    if args.write:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / "taiga_reliability.md").write_text(text)
    print(text)
