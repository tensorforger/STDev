"""Cross-check the four frozen-encoder comparisons and aggregate their saved measurements."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY, research_run_directory

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import write_json
from fidelity import image_folder
from frequency import ratios
from frozen_curve import NAMES, PAIRS, PARENT, ROOT, ROWS, read
from paired_axis import stats
from patch_effect import DESTINATION
from steppe_steps import estimate


def curves(minutes: int) -> dict:
    records = {}
    identities = {}
    for name in (*PAIRS, *NAMES):
        parent = PARENT.get(name, name)
        for t in (0,) if name in PAIRS else range(10, minutes + 1, 10):
            data = read(ROOT / "curves" / f"{name}_{t}.json")
            assert data["rows"] == ROWS and data["minute"] == t and data["parent"] == parent
            for key, group in [("rgb", "all"), ("noise", "all"), ("codes", parent)]:
                assert identities.setdefault((key, group), data[key]) == data[key]
            row = [
                data[key]
                for key in ["psnr", "power", "correlation", "noise_psnr", "boundary", "spread"]
            ]
            records[f"{name}_{t}"] = row
            print(name, t, *np.round(row, 4))
    return records


def extra() -> dict:
    rows = {}
    cohort = set()
    for name in ("0140", "0141"):
        items = [
            read(ROOT / "adaptation" / name / arm / "metrics.json") for arm in ("decoder", "joint")
        ]
        base, test = items
        for key in [
            "initial",
            "schedule",
            "decoder",
            "encoder",
            "steps",
            "rgb",
            "baseline_codes",
            "decoder_lr",
            "before",
        ]:
            assert base[key] == test[key], key
        cohort.add((base["schedule"], base["rgb"]))
        assert not base["tune"] and test["tune"] and base["drift"] == 0 and test["drift"] > 0
        data = [base["before"], base["after"], test["after"]]
        gap = np.subtract(data[2]["per_photo"], data[1]["per_photo"])
        rows[name] = dict(
            steps=test["steps"],
            drift=test["drift"],
            wins=int((gap > 0).sum()),
            difference=float(gap.mean()),
            se=float(gap.std(ddof=1) / np.sqrt(len(gap))),
            **{
                key: [item[key] for item in data]
                for key in ("psnr", "pooled32_rms", "remote_rgb", "remote_code")
            },
        )
        print(name, rows[name])
    assert len(cohort) == 1
    return rows


def steppe() -> dict:
    result = {}
    settings = set()
    for name in ("0133", "0141", "0143"):
        path = ROOT / "steppe" / name
        record = read(path / "metrics.json")
        settings.add((record["settings"]["weights"], record["settings"]["predictions"]))
        per_image = read(path / "per_image.json")
        assert per_image["sample_names"] == [f"{i:04d}" for i in range(1000)]
        steps = torch.tensor(per_image["color_steps"], dtype=torch.double)
        assert steps.shape == (1000, 3, 2, 4)
        own, _ = estimate(steps[:, 1])
        fixed, _ = estimate(steps[:, 2])
        frequencies = ratios(np.load(path / "frequency.npy").sum(0))[3]
        row = dict(
            **record["quality"],
            power=float(frequencies[0]),
            correlation=float(frequencies[4]),
            grid=per_image["seams"]["ratio"],
            excess=own["excess"],
            fixed_excess=fixed["excess"],
        )
        if name == "0133":
            comparison = read(DESTINATION / "0133_120.json")
            reference = per_image
        else:
            assert reference["latent_mse_hr"] == per_image["latent_mse_hr"]
            scores = read(DESTINATION / f"0133_{name}_120.json")
            assert (
                comparison["indices"] == scores["indices"]
                and comparison["reference"] == scores["reference"]
            )
            changes = np.subtract(scores["removed"], comparison["removed"])
            delta = np.subtract(per_image["psnr"], reference["psnr"])
            row.update(
                jackknife_se=float(changes.std() * np.sqrt(len(changes) - 1)),
                difference=scores["full"] - comparison["full"],
                psnr_wins=int((delta > 0).sum()),
            )
        result[name] = row
        print("Steppe", name, {key: round(x, 5) for key, x in row.items()})
    assert len(settings) == 1
    return result


def axis() -> dict:
    timings = {
        name: read(research_run_directory("ar09_vae", "run_" + name) / "train.json")
        for name in NAMES
    }
    assert len({record["first_batch"][0] for record in timings.values()}) == 1
    for parent, (small, large) in PAIRS.items():
        a, b = timings[small], timings[large]
        assert a["encoder"] == b["encoder"] == parent and a["encoder_sha256"] == b["encoder_sha256"]
        assert a["first_batch"] == b["first_batch"]
    for first, second in [("0140", "0141"), ("0142", "0143")]:
        assert timings[first]["decoder_initial"] == timings[second]["decoder_initial"]
        assert timings[first]["decoder_parameters"] == timings[second]["decoder_parameters"]
    records = {}
    for name in (*PAIRS, *NAMES):
        data = read(image_folder(name).parent / "metrics.json")
        assert data["settings"]["num_samples"] == 1000
        row = dict(**data["quality"], latency=data["speed"]["decode"]["latency_ms_mean"])
        if name in PARENT:
            train = timings[name]
            paired, _, _ = stats(name, PARENT[name])
            row.update(
                steps=train["steps"],
                snapshots=train["snapshots"],
                psnr_wins=paired["psnr"]["better"],
                color_wins=paired["ciede2000"]["better"],
            )
            assert 1800 <= train["seconds"] < 1805 and len(train["snapshots"]) == 2
        records[name] = row
        print(
            name,
            *(round(row[k], 5) for k in ("patch_fid", "psnr", "ciede2000", "latency")),
            row.get("steps"),
            row.get("psnr_wins"),
        )
    return records


def replay() -> dict:
    results = {}
    for name in ("0133", *NAMES):
        timing = read(DESTINATION / f"{name}_timings.json")
        assert len(timing) == 3
        median = float(np.median([item["decode"]["latency_ms_mean"] for item in timing]))
        bands = ratios(np.load(DESTINATION / f"{name}_frequency.npy").sum(0))
        data = read(DESTINATION / f"{name}_0.json")
        row = dict(decode=median, power=float(bands[3, 0]), correlation=float(bands[3, 4]))
        if name in PARENT:
            control = "0133" if PARENT[name] == "0133" else "0140"
            reference = read(DESTINATION / f"{control}_0.json")
            assert (
                data["indices"] == reference["indices"]
                and data["reference"] == reference["reference"]
            )
            change = np.subtract(data["removed"], reference["removed"])
            row.update(
                control=control,
                difference=data["full"] - reference["full"],
                se=float(change.std() * np.sqrt(len(change) - 1)),
            )
        results[name] = row
        print(name, row)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sections", nargs="+", choices=["axis", "curves", "steppe", "adapt", "replay"]
    )
    parser.add_argument("--minute", choices=(10, 20, 30), type=int, default=30)
    args = parser.parse_args()
    for key in args.sections:
        if key == "curves":
            result = curves(args.minute)
        else:
            result = dict(axis=axis, adapt=extra, steppe=steppe, replay=replay)[key]()
        write_json(ROOT / f"summary_{key}.json", result)


if __name__ == "__main__":
    main()
