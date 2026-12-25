"""Build a local side-by-side inspector from existing full-size benchmark PNGs."""

import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table import deployment_label

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"
SETS = {"axis_v1_1k_recursive": "Axis", "taiga_holdout_4klsdb_1k": "4klsdb"}
STAGES = {
    "native": "Steppe 1.x",
    "control": "Steppe 2.0",
    "candidate": "AR13",
    "translator": "AR13 translator",
    "upscaler": "AR13 upscaler",
}


def describe(record: dict) -> dict:
    """Render sampler and component provenance without pooling distinct benchmarks."""
    if "spec" in record:
        source, size, factor, kind, *more = record["spec"].split(":")
        calls, variant, effort = more + ["1", "", "high"][len(more) :]
        label = STAGES[kind]
        if source != "ay" and (source == "h3image" or kind != "native"):
            label += f" · T{calls}"
        if factor != "1":
            label += f" · {size}M"
        if kind != "native" and effort != "high":
            label += " · " + effort
        return dict(
            source=source,
            factor=int(factor),
            variant=variant,
            method="Public",
            size=int(size) if factor != "1" else 0,
            calls=int(calls),
            effort=effort,
            label=label,
            order={"control": 0, "native": 1, "candidate": 2}.get(kind, 3),
        )
    route = record["route"]
    t, u = route["translator"], route["upscaler"]
    label = []
    if route["source"] != "ay":
        label.append(f"T{route['calls']} " + ("stock" if t is None else f"#{t:04d}"))
    if route["factor"] != 1:
        label.append(f"U{route['size']} " + ("stock" if u is None else f"#{u:04d}"))
    if route["weights"] != "ema":
        label.append(route["weights"])
    return dict(
        source=route["source"],
        factor=route["factor"],
        variant=route["variant"],
        method="Research",
        size=route["size"] if route["factor"] != 1 else 0,
        calls=route["calls"],
        effort="high",
        label=" · ".join(label),
        order=0 if t is None and u is None else 2,
    )


def trace_frames(folder: Path, data: dict, frames: dict) -> dict:
    """Link the intermediate images only if the final prediction matches the displayed endpoint."""
    if "spec" not in data:
        return {}
    directory = ROOT / "chain" / folder.relative_to(ROOT)
    traced = {}
    for description in sorted(directory.glob("*/trace.json")):
        key = description.parent.name
        if key not in frames:
            continue
        item = json.loads(description.read_text())
        if any(item[k] != data[k] for k in ("spec", "files", "dataset")) or item["index"] != int(
            key
        ):
            raise ValueError(description)
        stages = item["stages"]
        depth = int(data["spec"].split(":")[2]).bit_length() - 1
        names = ["native", "translated", *(f"pass{step + 1}" for step in range(depth))]
        if abs(stages[names[-1]]["db"] - frames[key][0]) > 0.002:
            raise ValueError(description)
        selected = []
        for stage in names:
            values = stages[stage]
            image = description.with_name(stage + ".png")
            if not image.is_file():
                raise FileNotFoundError(image)
            selected.append(
                [stage, image.relative_to(ROOT).as_posix(), values["side"], round(values["db"], 2)]
            )
        traced[key] = selected
    return traced


def collect() -> list[dict]:
    """Require the reference and both fidelity measurements for every selectable frame."""
    items = []
    selection = ROOT / "selection_r19.json"
    if not selection.exists():
        selection = ROOT / "selection.json"
    choices = json.loads(selection.read_text()) if selection.is_file() else {}
    chosen = choices.get("models", choices)
    for path in sorted([*ROOT.glob("*/*/1000/*.json"), *ROOT.glob("*/*/*.json")]):
        folder = path.with_suffix("")
        if not folder.is_dir():
            continue
        data = json.loads(path.read_text())
        if data.get("dataset") not in SETS or data.get("count") != 1000:
            continue
        if not ("spec" in data or "route" in data):
            continue
        if data.get("route", {}).get("seed", 917) != 917:
            continue
        split = data["dataset"]
        reference = BENCHMARK_DATA_DIRECTORY / split / "ground_truth"
        target = ROOT / "examples" / split
        target.mkdir(exist_ok=True, parents=True)
        case = describe(data)
        if "spec" in data and (label := deployment_label(path.parent.parent.name)):
            case["label"] += " · " + label
        case["chosen"] = False
        if "route" in data:
            route = data["route"]
            picked = chosen.get(f"ay_{case['size']}")
            if (
                picked
                and route["translator"] is None
                and picked["run"] == route["upscaler"]
                and picked.get("weights", "ema") == route["weights"]
            ):
                case["label"] += " · Selected"
                case["chosen"] = True
        elif path.parent.parent.name == "final" and data["spec"].split(":")[3] == "upscaler":
            case["chosen"] = True
        frames = {}
        with safe_open(path.with_suffix(".safetensors"), framework="numpy") as arrays:
            psnr = arrays.get_tensor("psnr")
            lpips = arrays.get_tensor("alex_lpips")
        for file in sorted(folder.glob("*.png")):
            if not file.stem.isdigit():
                continue
            i = int(file.stem)
            truth = reference / file.name
            if not truth.exists():
                raise ValueError(truth)
            if not (target / file.name).exists():
                shutil.copyfile(truth, target / file.name)
            frames[file.stem] = [round(float(psnr[i]), 3), round(float(lpips[i]), 5)]
        if frames:
            items.append(
                dict(
                    dataset=SETS[split],
                    root=folder.relative_to(ROOT).as_posix(),
                    truth=target.relative_to(ROOT).as_posix(),
                    fid=data["patch_fid"],
                    frames=frames,
                    traces=trace_frames(folder, data, frames),
                    **case,
                )
            )
    return items


def registered() -> list[dict]:
    """Expose the four fixed scenes for every paired 2048² public run at native resolution."""
    summary = ROOT / "detail_pairs.json"
    if not summary.exists():
        return []
    cases = {}
    for match in json.loads(summary.read_text()):
        for label, kind, field in (
            ("reference", "control", "stock"),
            (match["label"], "upscaler", "recursive"),
        ):
            spec = match["spec"].replace("upscaler", kind)
            path = ROOT / "detail" / label / spec.replace(":", "_")
            if path in cases:
                continue
            record = json.loads(path.with_suffix(".json").read_text())
            info = record["identity"]
            if (
                info["spec"] != spec
                or info["count"] != match["count"]
                or record["patch_fid"] != match[field]["patch_fid"]
            ):
                raise ValueError(path)
            case = describe(info)
            case["chosen"] = kind == "upscaler"
            if case["chosen"]:
                case["label"] = case["label"].replace("AR13 upscaler", "Recursive")
            with safe_open(path.with_suffix(".safetensors"), framework="np") as arrays:
                psnr = arrays.get_tensor("psnr")
                lpips = arrays.get_tensor("alex_lpips")
            examples = {p.name for p in path.glob("*.png")}
            truth = ROOT / "detail" / "real"
            if examples != {p.name for p in truth.glob("*.png")} or not examples:
                raise ValueError(f"Incomplete registered examples for {path}")
            frames = {}
            for file in sorted(examples):
                index = Path(file).stem
                row = int(index)
                frames[index] = [round(float(psnr[row]), 3), round(float(lpips[row]), 5)]
            cases[path] = dict(
                dataset="4klsdb · 2048²",
                root=path.relative_to(ROOT).as_posix(),
                truth=truth.relative_to(ROOT).as_posix(),
                fid=record["patch_fid"],
                frames=frames,
                traces={},
                **case,
            )
    return list(cases.values())


def main() -> None:
    items = collect() + registered()
    if not items:
        raise ValueError("First run examples.py on the desired measurement records")
    page = Path(__file__).with_name("compare.html").read_text()
    block = json.dumps(items, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path = ROOT / "compare.html"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(page.replace("__FRAMES__", block.replace("<", "\\u003c")))
    tmp.replace(path)
    print(path, len(items), sum(len(d["frames"]) for d in items), "frames")


if __name__ == "__main__":
    main()
