"""Check matched AR13 training continuations and compare their measured chains on the same images."""

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from stdev.paths import RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_panel import Inputs, differences, pool
from panel import AXIS, Chain, measurements, spelling

RUNS = RESEARCH_OUTPUTS_DIRECTORY / "ar13_recursive"


@dataclass(frozen=True)
class Continuation:
    """An optimizer ablation with both the starting and joint states held fixed."""

    name: str
    start: Chain
    joint: int
    train_translator: int
    train_upscaler: int
    cut: int | None = None
    peer: bool = False

    def cases(self) -> dict[str, Chain]:
        weights = "peer_ema" if self.peer else "ema"
        translator = replace(self.start, translator=self.train_translator, weights=weights)
        options = {
            "Start": self.start,
            "T only": translator,
            "U only": replace(self.start, upscaler=self.train_upscaler),
            "Separate": replace(translator, upscaler=self.train_upscaler),
        }
        if self.cut:
            options["Stop"] = replace(self.start, translator=self.cut, upscaler=self.cut)
        options["Joint"] = replace(
            self.start, translator=self.joint, upscaler=self.joint, weights=weights
        )
        return options

    def audit(self) -> None:
        """Verify initialization and the schedule of paired training examples for every arm."""

        def read(run: int, file: str) -> dict:
            return json.loads((RUNS / f"run_{run:04d}" / (file + ".json")).read_text())

        baseline = read(self.joint, "training")
        setup = read(self.joint, "plan")
        expected = {"translator", "peer"} if "peer" in setup["options"] else {"translator"}
        for run, parts in [
            (self.joint, expected | {"upscaler"}),
            (self.train_translator, expected),
            (self.train_upscaler, {"upscaler"}),
            (self.cut, expected | {"upscaler"}),
        ]:
            if not run:
                continue
            data = read(run, "training")
            settings = read(run, "plan")
            changing = {k for k, value in data["initial"].items() if data["final"][k] != value}
            if changing != parts:
                raise ValueError((run, changing, parts))
            for key in (
                "initial",
                "samples",
                "pixels",
                "order",
                "steps_per_bucket",
                "samples_per_input",
            ):
                if baseline[key] != data[key]:
                    raise ValueError((run, key))
            if settings["options"].pop("stop_feedback", False) != (run == self.cut):
                raise ValueError((run, "stop_feedback"))
            for key in setup:
                if key not in ("label", "parent", "number", "task", "trainer", "tests"):
                    if setup[key] != settings[key]:
                        raise ValueError((run, key))


H3 = Chain("h3image", 1, 100, 29, 70)
FLUX = Chain("flux2", 1, 100, 25, 70)
COHORT = [
    Continuation("H3", H3, 86, 128, 129, 130),
    Continuation("FLUX.2", FLUX, 87, 131, 132, 133),
    Continuation("Shared H3", H3, 83, 134, 135),
    Continuation("Shared FLUX.2", FLUX, 83, 134, 135, peer=True),
]


def panel(size: int, missing: bool, seeds: list[int], paired: bool) -> None:
    """Report 1× separately and the two translated enlargements at equal log weight."""
    rows = {spelling(**row["route"]): row for row in measurements(AXIS, size)}
    required = dict.fromkeys(
        chain.endpoint(factor, "", seed)
        for test in COHORT
        for chain in test.cases().values()
        for seed in seeds
        for factor in (1, 2, 4)
    )
    absent = [key for key in required if key not in rows]
    if missing:
        for route in absent:
            print(route)
        return
    if absent:
        raise ValueError(f"Missing {len(absent)} outcomes, including {absent[0]}")
    if paired and size != 1000:
        raise ValueError("The paired influence calculation requires all 1,000 images")
    inputs = Inputs(AXIS) if paired else None
    print("| Source | Update | T | U | Patch FID 1× | 2× | 4× | 2×+4× vs start | Δ dB | Δ LPIPS |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    contrasts = []
    for test in COHORT:
        test.audit()
        cases = test.cases()
        for label, case in cases.items():

            def average(factor: int) -> float:
                return sum(
                    rows[case.endpoint(factor, "", seed)]["patch_fid"] for seed in seeds
                ) / len(seeds)

            def compare(
                left: Chain, right: Chain, factors: tuple[int, ...] = (2, 4)
            ) -> tuple[str, str, str]:
                keys = [
                    (left.endpoint(factor, "", seed), right.endpoint(factor, "", seed))
                    for factor in factors
                    for seed in seeds
                ]
                if inputs is not None:
                    matched = pool([differences(inputs.get(a), inputs.get(b)) for a, b in keys])
                    pct = f"{matched['percent']:+.2f}% ± {matched['percent_local_se']:.2f}"
                    psnr = matched["psnr_change"]
                    lpips = matched["lpips_change"]
                else:
                    ratio = 1.0
                    psnr = lpips = 0.0
                    for a, b in keys:
                        ratio *= rows[b]["patch_fid"] / rows[a]["patch_fid"]
                        psnr += (rows[b]["psnr"] - rows[a]["psnr"]) / len(keys)
                        lpips += (rows[b]["alex_lpips"] - rows[a]["alex_lpips"]) / len(keys)
                    pct = f"{100 * (ratio ** (1 / len(keys)) - 1):+.2f}%"
                return pct, f"{psnr:+.3f}", f"{lpips:+.5f}"

            values = [
                test.name,
                label,
                f"{case.translator:04d}",
                f"{case.upscaler:04d}",
                *[f"{average(f):.4f}" for f in (1, 2, 4)],
                *compare(test.start, case),
            ]
            print("| " + " | ".join(values) + " |")
            if label not in ("Joint", "Start"):
                contrasts.append([test.name, label, *compare(case, cases["Joint"])])
    print("\n| Source | Joint relative to | 2×+4× | Δ dB | Δ LPIPS |")
    print("|---|---|---:|---:|---:|")
    for values in contrasts:
        print("| " + " | ".join(values) + " |")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--missing", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[917])
    parser.add_argument("--count", type=int, choices=(192, 1000), default=1000)
    args = parser.parse_args()
    panel(args.count, args.missing, args.seeds, args.paired)


if __name__ == "__main__":
    main()
