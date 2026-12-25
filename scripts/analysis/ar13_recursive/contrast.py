"""Pair two measured chains directly to compare differences on the same 1,000 images."""

import argparse
import json
import sys
from pathlib import Path

from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import ANALYSIS, difference
from panel import AXIS, HOLDOUT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pairs", nargs="+", required=True, help="left_key:right_key from paired.py"
    )
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    root = ANALYSIS / "paired" / (HOLDOUT if args.holdout else AXIS)
    contrasts = []
    for spec in args.pairs:
        a, b = spec.split(":")

        def resolve(name: str) -> str:
            export = root / (name + ".json")
            if not export.exists():
                return name
            pair = json.loads(export.read_text())
            if pair["count"] != 1000 or pair["candidate"] != name:
                raise ValueError(name)
            return pair["stock"]

        if resolve(a) != resolve(b):
            raise ValueError("The controls for the specified chains do not match")
        first, second = [load_file(root / (key + ".safetensors")) for key in (a, b)]
        changes = difference(first, second)
        contrasts.append(dict(first=a, second=b, **changes))
        if not args.json:
            print(
                a,
                "→",
                b,
                *[
                    f"{metric} {changes[metric + '_delta']:+.4f} ± {changes[metric + '_local_se']:.4f}"
                    for metric in ("patch_fid", "psnr", "alex_lpips")
                ],
            )
    if args.json:
        print(json.dumps(contrasts, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
