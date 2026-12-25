"""Summarize four-pass consistency and prepare matched examples for the zoom viewer."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"
CASES = ROOT / "zoom_panel"
NAMES = {"h3image": "MiniMax H3", "flux2": "FLUX.2"}


def records(labels: list[str]) -> list[tuple[str, Path, dict]]:
    """Use completed 48-scene groups. Exclude partial or incompatible model comparisons."""
    results = []
    for label in labels:
        for file in sorted((CASES / label).glob("*/summary.json")):
            group = json.loads(file.read_text())
            info = group["identity"]
            if len(group["rows"]) != 48 or len({item["key"] for item in group["rows"]}) != 48:
                raise ValueError(file)
            if any(item["identity"] != info for item in group["rows"]):
                raise ValueError(file)
            results.append((label, file.parent, group))
    return results


def identity(row: dict) -> dict:
    """Match every input, scale, seed, revision and crop setting independently of model choice."""
    parameters = row["identity"]
    config = {k: v for k, v in parameters.items() if k not in ("spec", "files")}
    source = parameters["spec"].split(":")[0]
    return dict(**config, key=row["key"], source=source, inputs=row["inputs"], seeds=row["seeds"])


def model(label: str, info: dict) -> tuple[str, str]:
    source, size, kind = info["spec"].split(":")
    if source not in NAMES:
        raise ValueError(source)
    if kind == "native":
        return ("native" if size == "200" else "native" + size), f"Native 1.x · {size}M"
    if kind == "control":
        return ("stock" if size == "100" else "stock" + size), f"Stock 2.0 · {size}M"
    if kind == "upscaler":
        return label + size, f"{'Recursive' if label == 'final' else label} · {size}M"
    if kind == "candidate":
        return label + "pair" + size, f"{label} pair · {size}M"
    raise ValueError(info)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def examples(labels: list[str]) -> dict:
    """Load only example rows with identically rendered inputs across at least two models."""
    data = {}
    hashes = {}
    for label, folder, group in records(labels):
        info = group["identity"]
        key, title = model(label, info)
        for row in group["rows"]:
            files = folder / row["key"]
            if not files.is_dir():
                continue
            meta = identity(row)
            reference = files / "input.png"
            token = meta["source"] + "/" + row["key"]
            case = data.setdefault(
                token,
                dict(
                    reference=reference.relative_to(ROOT).as_posix(),
                    meta=meta,
                    cases={},
                    label=NAMES[meta["source"]] + " · " + row["key"].replace("_", " "),
                ),
            )
            fingerprint = digest(reference)
            if hashes.setdefault(token, fingerprint) != fingerprint or case["meta"] != meta:
                raise ValueError(token)
            levels = {}
            for factor in [1, 2, 4, 8, 16]:
                image = files / f"{factor}x.png"
                if not image.is_file() or image.stat().st_size == 0:
                    raise FileNotFoundError(image)
                levels[str(factor)] = dict(
                    path=image.relative_to(ROOT).as_posix(), **row["values"][str(factor)]
                )
            translator = info["files"].get("translator")
            if not key.startswith("native") and translator:
                one = digest(files / "1x.png")
                if hashes.setdefault((token, translator), one) != one:
                    raise ValueError("The same translator produced different 1× crops")
            if key in case["cases"]:
                raise ValueError((key, token))
            case["cases"][key] = dict(label=title, models={}, levels=levels)
    return {k: v for k, v in sorted(data.items()) if len(v["cases"]) > 1}


def summarize(labels: list[str], factor: int) -> list[dict]:
    """Keep native projection and translated drift separate. Match each subject before pairing."""
    inputs = records(labels)
    stock = {}
    for label, folder, group in inputs:
        source, size, kind = group["identity"]["spec"].split(":")
        if kind == "control":
            stock[source, size] = group
    summary = []
    for label, folder, group in inputs:
        source, size, kind = group["identity"]["spec"].split(":")
        control = stock.get((source, "100" if size == "200" else size))
        if control:
            if [identity(x) for x in group["rows"]] != [identity(x) for x in control["rows"]]:
                raise ValueError((source, size, kind))
            if kind == "upscaler":
                first = group["identity"]["files"]["translator"]
                if first != control["identity"]["files"]["translator"]:
                    raise ValueError("Expected released translator")
        for split in ("axis", "generated"):
            section = group["summary"][split][str(factor)]
            metric = section["metrics"]
            row = dict(
                label=label,
                name=model(label, group["identity"])[1],
                source=source,
                size=int(size),
                kind=kind,
                split=split,
                count=section["count"],
                factor=factor,
                p90=metric["input_rms"][2],
                **{key: values[1] for key, values in metric.items()},
            )
            if control and kind not in ("native", "control"):
                deltas = {}
                for left, right in zip(control["rows"], group["rows"], strict=True):
                    if left["key"].split("_", 1)[0] != split:
                        continue
                    before, after = left["values"][str(factor)], right["values"][str(factor)]
                    deltas[left["key"]] = after["input_rms"] - before["input_rms"]
                if len(deltas) != section["count"]:
                    raise ValueError("Mismatched evaluation set")
                row["lower"] = sum(x < 0 for x in deltas.values())
                row["mean_change"] = statistics.mean(deltas.values())
                row["median_change"] = statistics.median(deltas.values())
                row["worst"] = max(deltas, key=deltas.get)
                row["worst_change"] = max(deltas.values())
            summary.append(row)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", nargs="+", default=["reference", "final"])
    parser.add_argument("--factor", type=int, choices=[2, 4, 8, 16], default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = summarize(args.labels, args.factor)
    if not rows:
        raise ValueError("No complete zoom measurements found")
    print(
        "| Source | Images | Model | Input RMS | p90 | After 1× | Last step | Bias | Detail | Clipped | Lower |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in sorted(rows, key=lambda r: (r["source"], r["split"], r["size"], r["kind"])):
        cells = [
            NAMES[row["source"]],
            row["split"],
            row["name"],
            *[
                f"{row[key]:.2f}"
                for key in (
                    "input_rms",
                    "p90",
                    "translation_drift",
                    "previous_rms",
                    "absolute_bias",
                    "detail_rms",
                )
            ],
            f"{row['clipped']:.2%}",
            f"{row['lower']}/{row['count']}" if "lower" in row else "—",
        ]
        print("| " + " | ".join(cells) + " |")
    if args.output:
        args.output.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
