"""Reconstruct the commands for a fixed Taiga selection and run one stage on the visible GPU."""

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

from stdev.paths import EXPORTS_DIRECTORY, REPOSITORY_ROOT
from stdev.vaes.taiga import EFFORTS, SOURCES, decoder_name

sys.path.insert(0, str(Path(__file__).parent))
from verify_release import DATASETS, metrics, optimized_suffix, read, unique

ANALYSIS = "scripts/analysis/ar12_taiga"
EXPORT = "scripts/pipelines/taiga/export.py"


def export_arguments(row: dict, effort: str) -> list[str]:
    """Recover exactly the checkpoint and sampling overrides from a selected evaluation."""
    metrics(row, DATASETS["axis"])
    if row["reference"] or not row.get("optimized") or not row["graph"]:
        raise ValueError("Use a scored Taiga deployment graph")
    if not re.fullmatch(r"run_\d{4}", row["name"]):
        raise ValueError(row["name"])
    fields = row["variant"].split("/")
    variant = fields.pop()
    checkpoint = fields[0] if fields else "model"
    if len(fields) > 1 or not re.fullmatch("model|ema|minute_[0-9]{4}(_ema)?", checkpoint):
        raise ValueError(row["variant"])
    suffix = optimized_suffix(row.get("fused_context", False), row.get("fused_rgb", False))
    if not variant.startswith("bfloat16") or not variant.endswith(suffix):
        raise ValueError(variant)
    options = variant.removeprefix("bfloat16").removesuffix(suffix)
    result = [EXPORT, row["name"][4:], "--checkpoint", checkpoint, "--effort", effort]
    for token in options.split("_"):
        if token:
            match = re.fullmatch(r"(noise|calls|shift|correction)([-+0-9.e]+)", token)
            if not match:
                raise ValueError(token)
            result.extend(["--" + match[1], match[2]])
    return result


def commands(
    stage: str,
    source: str,
    effort: str | None,
    dataset: str,
    seed: int,
    selection: dict,
    results: list[dict],
) -> list[list[str]]:
    """One invocation per decoder for export and quality, one per source for timing and pairing."""
    names = []
    paths = []
    jobs = []
    use_context = False
    use_rgb = False
    for level in [effort] if effort else EFFORTS:
        row = unique(results, source=source, key=selection[source][level])
        job = export_arguments(row, level)
        path = EXPORTS_DIRECTORY / decoder_name(source, level)
        paths.append(str(path.relative_to(REPOSITORY_ROOT)))
        context = bool(row.get("fused_context"))
        if context and level != "low":
            raise ValueError("The global descriptor applies only to Low previews")
        use_context |= context
        rgb = bool(row.get("fused_rgb"))
        use_rgb |= rgb
        suffix = optimized_suffix(context, rgb)
        names.append(f"{path.stem}{suffix}_{seed}")
        if stage == "export":
            jobs.append(job)
        elif stage == "state":
            args = [
                f"{ANALYSIS}/check_state.py",
                paths[-1],
                "--large",
                "--repeats",
                "2",
                "--tag",
                "masked" if row.get("noise") is not None else "final",
                "--reuse",
            ]
            if row.get("noise") is not None:
                args.extend(["--pin", "--group", "2", "--mask-partial"])
            jobs.append(args)
        elif stage == "variation" and row.get("noise"):
            jobs.append([f"{ANALYSIS}/seed_variation.py", dataset, source, level, "--write"])
        elif stage == "quality":
            args = [
                f"{ANALYSIS}/confirm.py",
                "--package",
                paths[-1],
                "--graph",
                "--optimized",
                "--dataset",
                dataset,
                "--seed",
                str(seed),
            ]
            if context:
                args.append("--fused-context")
            if rgb:
                args.append("--fused-rgb")
            if row.get("noise", 0):
                args.append("--record-rgb")
            if seed == 917:
                args.append("--fidelity")
            jobs.append(args)
    if stage == "paired":
        jobs.append([f"{ANALYSIS}/paired.py", "--dataset", dataset, source + "_stock_917", *names])
        jobs.append(
            [f"{ANALYSIS}/stratify.py", "--dataset", dataset, source + "_stock_917", *names]
        )
        for before, after in zip(names[:-1], names[1:], strict=True):
            jobs.append([f"{ANALYSIS}/paired.py", "--dataset", dataset, "--reuse", before, after])
            jobs.append([f"{ANALYSIS}/stratify.py", "--dataset", dataset, before, after])
    if stage == "timing":
        if effort:
            raise ValueError("Time all three efforts on the same GPU")
        args = [
            f"{ANALYSIS}/compare_time.py",
            source,
            *paths,
            "--name",
            "final",
            "--also",
            *(["h3_taeh3"] if source == "h3" else ["flux_small", "flux_taef2"]),
            "--capture",
            *EFFORTS,
            "--capture-baselines",
            "--optimized",
            "--repeats",
            "5",
        ]
        if use_context:
            args.append("--fused-context")
        if use_rgb:
            args.append("--fused-rgb")
        jobs.append(args)
    if stage in ("photos", "landscape", "portrait"):
        for level, path in zip([effort] if effort else EFFORTS, paths, strict=True):
            if stage == "photos":
                args = [
                    f"{ANALYSIS}/check_uhd.py",
                    "--packages",
                    path,
                    "--cores",
                    "512",
                    "1024",
                    "--count",
                    "16",
                    "--device",
                    "cpu",
                ]
            else:
                args = [f"{ANALYSIS}/check_8k.py", path, "--core", "512", "--repeats", "3"]
                if stage == "portrait":
                    args.append("--portrait")
            args.extend(["--optimized", "--reuse"])
            if level != "low":
                args.extend(
                    ["--offload-tokens", "--pin-tokens", "--token-group", "2", "--mask-partial"]
                )
            jobs.append(args)
    if not jobs:
        raise ValueError(stage)
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "export",
            "quality",
            "paired",
            "variation",
            "timing",
            "photos",
            "landscape",
            "portrait",
            "state",
        ),
    )
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--effort", choices=EFFORTS)
    parser.add_argument("--dataset", choices=DATASETS, default="axis")
    parser.add_argument("--seed", type=int, default=917)
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    if args.dataset != "axis" and args.stage not in ("quality", "paired", "variation"):
        parser.error("Only quality, paired and variation accept a dataset change")
    if args.seed != 917 and args.stage not in ("quality", "paired"):
        parser.error("Only quality and paired accept a seed change")
    choices = read("status").get("selections")
    if not choices:
        parser.error("No final selection has been recorded")
    for job in commands(
        args.stage, args.source, args.effort, args.dataset, args.seed, choices, read("results")
    ):
        command = [sys.executable, "-I", *job]
        print(shlex.join(command), flush=True)
        if not args.print_only:
            subprocess.run(command, cwd=REPOSITORY_ROOT, check=True)


if __name__ == "__main__":
    main()
