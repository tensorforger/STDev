"""Report side-specific RGB changes for the final Taiga decoders."""

import argparse
import json
from pathlib import Path

import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
LABELS = {"h3": "H3 Image", "flux": "FLUX.2"}
EFFORTS = ("high", "medium", "low")


def load(study: str, source: str, masked: bool = False) -> dict:
    """Check the test identity, geometric coverage and hash of every decoder."""
    suffix = "_masked" if masked else ""
    result = json.loads((PHASE / f"borders_{study}_{source}{suffix}.json").read_bytes())
    if result.get("mask_partial", False) != masked:
        raise ValueError("Wrong boundary configuration")
    if (result["study"], result["source"], result["hff"]) != (study, source, None):
        raise ValueError("Wrong experiment")
    if tuple(result["sides"]) != ("top", "bottom", "left", "right"):
        raise ValueError("Wrong side order")
    items = json.loads((PHASE / "artifacts.json").read_bytes())
    for level in EFFORTS:
        (item,) = [
            r
            for r in items
            if r["kind"] == "decoder" and r["source"] == source and r["effort"] == level
        ]
        if result["weights"][level]["sha256"] != item["sha256"]:
            raise ValueError("Wrong checkpoint")
    keys = [(r["name"], r["height"], r["width"]) for r in result["rows"]]
    if len(keys) != len(set(keys)) or len(keys) != (56 if study == "photos" else 8):
        raise ValueError("Incomplete test")
    return result


def values(rows: list[dict], level: str, field: str = "excess_16") -> np.ndarray:
    """Collect one value per edge and image."""
    result = np.array([r["scores"][level][field] for r in rows])
    if result.shape != (len(rows), 4) or not np.isfinite(result).all():
        raise ValueError((level, field))
    return result


def four(array: np.ndarray) -> str:
    return " / ".join(f"{x:+.2f}" for x in array)


def photos(source: str) -> str:
    """Measure clean reconstruction against original pixels on the matching eight photographs."""
    result = load("photos", source)
    rows = result["rows"]
    levels = ["stock"] + (["translator"] if source == "h3" else []) + list(EFFORTS)
    text = [
        "### " + LABELS[source] + " photographs",
        "",
        "| H × W | Decoder | 4 px | 16 px | Blue minus red, 16 px | Max 16 px over images |",
        "|---|---|---|---|---|---|",
    ]
    groups = {}
    for r in rows:
        groups.setdefault((r["height"], r["width"]), []).append(r)
    if len(groups) != 7 or any(
        sorted(x["name"] for x in g) != sorted(x["name"] for x in groups[(1024, 1024)])
        for g in groups.values()
    ):
        raise ValueError("Missing paired image")
    for (height, width), group in groups.items():
        for key in levels:
            first = values(group, key, "excess_4").mean(0)
            edge = values(group, key)
            color = values(group, key, "blue_red_16").mean(0)
            text.append(
                f"| {height} × {width} | {key.title()} | {four(first)} | {four(edge.mean(0))} | {four(color)} | {four(edge.max(0))} |"
            )
    return "\n".join(text) + "\n"


def drawings(source: str) -> str:
    """Compare sampled images and their native re-encodes with the corresponding stock images."""
    result = load("draws", source)
    text = [
        "### " + LABELS[source] + " generator draws",
        "",
        "| Side | Decoder | 4 px | 16 px | Re-encode, 16 px | Second seed, 16 px |",
        "|---:|---|---|---|---|---|",
    ]
    rows = result["rows"]
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        x, y = a["trial"]["settings"], b["trial"]["settings"]
        if (
            any(x["trial"][k] != y["trial"][k] for k in ("prompt", "seed", "source", "revision"))
            or x["seed"] != y["seed"]
        ):
            raise ValueError("Missing matched prompt")
    for width in (1024, 1056):
        chosen = [r for r in rows if r["width"] == width and r["height"] == width]
        if len(chosen) != 4:
            raise ValueError("Missing generator comparison")
        for key in EFFORTS:
            direct = four(values(chosen, key).mean(0))
            first = four(values(chosen, key, "excess_4").mean(0))
            control = four(values(chosen, key + "_mean").mean(0))
            repeat = four(values(chosen, key + "_repeat").mean(0)) if key != "low" else "—"
            text.append(f"| {width} | {key.title()} | {first} | {direct} | {control} | {repeat} |")
    return "\n".join(text) + "\n"


def matched(source: str, study: str) -> list[tuple[dict, dict]]:
    """Require identical pixels, samplers and outputs where no partial window is present."""
    original = load(study, source)
    corrected = load(study, source, True)
    if original["weights"] != corrected["weights"]:
        raise ValueError("Weights changed")
    pairs = list(zip(original["rows"], corrected["rows"], strict=True))
    for a, b in pairs:
        if any(a.get(k) != b.get(k) for k in ("height", "width", "name", "sha256")):
            raise ValueError("Inputs changed")
        if study == "draws" and a["trial"]["settings"]["trial"] != b["trial"]["settings"]["trial"]:
            raise ValueError("Generator changed")
        aligned = a["width"] % 64 == 0 and a["height"] % 64 == 0
        for level, values_before in a["scores"].items():
            if (aligned or level in ("stock", "translator", "low", "low_mean")) and b["scores"][
                level
            ] != values_before:
                raise ValueError((level, "Control changed"))
        old = a["trial" if study == "draws" else "files"]
        new = b["trial" if study == "draws" else "files"]
        if study == "draws":
            old, new = old["files"], new["files"]
        for key in old:
            if (aligned or key.startswith(("stock", "low", "target", "translator"))) and old[
                key
            ] != new[key]:
                raise ValueError("Control pixels changed")
    return pairs


def comparison() -> str:
    """Aggregate the same weights and inputs with and without artificial positions."""
    text = [
        "## Correction for partial windows",
        "",
        "The exported weights are unchanged. The runtime now excludes out-of-frame",
        "keys from attention, skips invalid queries, and ends each depthwise convolution",
        "at the image boundary. Each window stays in its original stride-eight coordinate",
        "system. Compare the former replicated boundary with the current runtime.",
        "The rows below use the 16-pixel statistic, averaged over the same images.",
        "All available aligned control images match by SHA-256. Low is unchanged.",
        "",
        "| Source | Target | H × W | N | Decoder | Replicated boundary | Masked boundary |",
        "|---|---|---|---:|---|---|---|",
    ]
    for study in ("photos", "draws"):
        target = "RGB" if study == "photos" else "Stock"
        for source in LABELS:
            groups = {}
            for a, b in matched(source, study):
                h, w = a["height"], a["width"]
                if h % 64 or w % 64:
                    groups.setdefault((h, w), []).append((a, b))
            for (h, w), pairs in groups.items():
                before, after = zip(*pairs, strict=True)
                for key in ("high", "medium"):
                    first = four(values(list(before), key).mean(0))
                    second = four(values(list(after), key).mean(0))
                    text.append(
                        f"| {LABELS[source]} | {target} | {h} × {w} | {len(pairs)} | {key.title()} | {first} | {second} |"
                    )
    return "\n".join(text) + "\n"


def report() -> str:
    left, right = (load("photos", family) for family in LABELS)
    if [r["sha256"] for r in left["rows"]] != [r["sha256"] for r in right["rows"]]:
        raise ValueError("Photos do not match")
    return (
        """# Taiga · Do dimensions divisible by 16 but not by 64 change the borders?

Read every tuple as **top / bottom / left / right**. For one image and
side, take the mean absolute RGB error within 4 or 16 pixels of the
edge, minus that at distances 32 through 63. Exclude 64 pixels at
both ends. Positive values mean more error near the edge. Units are
8-bit levels. Average per-image differences. Blue minus red uses
signed error instead. Max uses the worst per-image mean on each side.

Use the selected BF16 decoders, no HFF, and the deployment samplers.
H3 uses High 0188 EMA at two calls with shift 2/3 and correction
0.66, Medium 0194 raw at one call and Low 0192 EMA direct. Both
stochastic models use unit noise. FLUX.2 uses raw High 0189 and
Medium 0191 at three calls and shift 5/6 with correction 0.4 and
0.55 and noise 0.75 and 0.3 respectively. Low 0193 is raw and direct.

"""
        + comparison()
        + """
## Original RGB targets before correction

Take the first Axis v1 1k photo with both dimensions at least 4096
in each of the eight categories. Center-fit each to each size with
Lanczos, then use only its native full-image mean. Compare clipped
unquantized RGB. Use accelerated eager Taiga and seed 917.
Stock is the native VAE for that source. The additional H3 control
is the earlier Steppe single-step H3 to FLUX.2 translator into BFL
Small, HFF 0.9, guidance 1, unit noise, seed 4. These are auxiliary
diagnostics outside the 1,000-image leaderboard.

"""
        + "\n".join(photos(s) for s in LABELS)
        + """
## Native generator outputs before correction

Repeat the portrait, lettering, fog and line-art prompts at 1056².
Reuse the generator seed and schedule at both sizes. The composition
can change. Compare the saved RGB PNGs with stock decoded from exactly
the same latent. Stock defines zero error here. The re-encode column
uses native means of the generated stock RGB, with a fresh stock
decode of those means. All Taiga images use the deployed CUDA graphs
and the same 917 plus prompt index, or 6129 plus index for repeats.
The extra eight draws are separate from the 72-image study.

"""
        + "\n".join(drawings(s) for s in LABELS)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("photos", "draws"))
    parser.add_argument("--source", choices=LABELS)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.study:
        if not args.source or args.write:
            parser.error("Use --study with --source for a partial read")
        print((photos if args.study == "photos" else drawings)(args.source))
    elif args.write:
        path: Path = OUTPUT / "taiga_borders.md"
        path.write_text(report())
        print(path)
    else:
        print(report())
