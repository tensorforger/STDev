"""Check the actual deployment hashes and compare with Steppe 2.0 and the legacy native route."""

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from stdev.paths import EXPORTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel import AXIS, HOLDOUT
from runtime import COMMIT
from table import ANALYSIS


@dataclass(frozen=True, order=True)
class Case:
    source: str
    size: int
    factor: int
    kind: str
    calls: int
    variant: str
    effort: str

    @classmethod
    def parse(cls, spec: str) -> "Case":
        source, size, factor, kind, *tags = spec.split(":")
        calls, variant, effort = tags + ["1", "", "high"][len(tags) :]
        return cls(source, int(size), int(factor), kind, int(calls), variant, effort)

    def spelling(self) -> str:
        fields = [
            self.source,
            self.size,
            self.factor,
            self.kind,
            self.calls,
            self.variant,
            self.effort,
        ]
        for implicit in ["high", "", 1]:
            if fields[-1] != implicit:
                break
            fields.pop()
        return ":".join(map(str, fields))

    def native(self) -> "Case":
        return replace(
            self, kind="native", calls=1, size=20 if self.size == 20 else 200, effort="high"
        )

    def weights(self, base: dict, trial: dict) -> dict:
        """Use only the parts that actually participate in the public replay."""
        expected = {}
        if self.source != "ay":
            origin = trial if self.kind in ("translator", "candidate") else base
            expected["translator"] = origin[f"{self.source}_{self.calls}"]
        if self.factor > 1:
            origin = trial if self.kind in ("upscaler", "candidate") else base
            expected["upscaler"] = origin[f"ay_{self.size}"]
        return expected


def results(folder: str, dataset: str, base: dict, trial: dict) -> dict:
    selected = {}
    for path in sorted((ANALYSIS / folder / dataset).glob("*.json")):
        row = json.loads(path.read_text())
        if "spec" not in row:
            continue
        if row["runtime"] != COMMIT or row["count"] != 1000 or row["dataset"] != dataset:
            raise ValueError(path)
        case = Case.parse(row["spec"])
        if case.kind != "native":
            files = case.weights(base, trial)
            if row["files"] != {k: v["sha256"] for k, v in files.items()}:
                raise ValueError(f"Unexpected public weights in {path}")
            row["runs"] = "/".join(str(v.get("run", "—")) for v in files.values())
        if case in selected:
            raise ValueError(f"Duplicate deployment record {case.spelling()}")
        selected[case] = row
    return selected


def table(args: argparse.Namespace) -> list[str]:
    split = HOLDOUT if args.holdout else AXIS
    base = json.loads((ANALYSIS / "release_control" / "manifest.json").read_text())
    trial = json.loads((args.release / "manifest.json").read_text())
    if (
        base["runtime"] != COMMIT
        or trial["runtime"] != COMMIT
        or trial["ayvae_sha256"] != base["ayvae_sha256"]
    ):
        raise ValueError(args.release)
    stock = results("deployment", split, base["models"], trial["models"])
    items = results(args.folder, split, base["models"], trial["models"])
    lines = [
        "| Public chain | T/U | 1.x | 2.0 | AR13 | vs 1.x | vs 2.0 | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    missing = set()
    for case, result in sorted(items.items()):
        if case.kind in ("native", "control") or args.sources and case.source not in args.sources:
            continue
        control = replace(case, kind="control")
        if control not in stock:
            missing.add(control.spelling())
            continue
        baseline = stock[control]
        native = stock.get(case.native()) if case.factor > 1 else None
        if (
            args.native
            and case.factor > 1
            and case.source in ("h3image", "flux2", "wan21")
            and not native
        ):
            missing.add(case.native().spelling())
        fid = result["patch_fid"]
        origin = baseline["patch_fid"]
        old = f"{native['patch_fid']:.4f}" if native else "—"
        delta = f"{100 * (fid / native['patch_fid'] - 1):+.1f}%" if native else "—"
        lines.append(
            f"| {case.spelling()} | {result['runs']} | {old} | {origin:.4f} | {fid:.4f} | {delta} | "
            f"{100 * (fid / origin - 1):+.1f}% | {result['psnr']:.2f} | {result['psnr'] - baseline['psnr']:+.2f} | "
            f"{result['alex_lpips']:.4f} | {result['alex_lpips'] - baseline['alex_lpips']:+.4f} | {result['latency_ms']:.1f} |"
        )
    if args.missing:
        return sorted(missing)
    if missing:
        raise FileNotFoundError(sorted(missing))
    if len(lines) == 2:
        raise ValueError("No paired candidate samples")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="final")
    parser.add_argument(
        "--release", type=Path, default=EXPORTS_DIRECTORY / "Steppe-AyVAE-Recursive"
    )
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--missing", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    print(*table(parser.parse_args()), sep="\n")


if __name__ == "__main__":
    main()
