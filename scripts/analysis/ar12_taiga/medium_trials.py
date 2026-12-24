"""Keep the two contrasting Medium designs per source separate from the selected packages."""

import hashlib
import sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.vaes.taiga import SOURCES, decoder_name, read_metadata

sys.path.insert(0, str(Path(__file__).parent))
from verify_release import DATASETS, metrics, read, unique

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def package() -> Path:
    """Match each trial to the same raw weights in the score and randomized timing records."""
    timers, scores = read("timing"), read("results")
    target = ROOT / "taiga_medium_trials.zip"
    temporary = target.with_suffix(".part")
    hashes = []
    lines = [
        "# Taiga · Medium architecture trials",
        "",
        "Four research models with the raw weights and training samplers.",
        "Each subfolder has its own weights. Keep them separate from the selected exports.",
        "Use the matching Taiga runtime and native latent normalization.",
        "See the final scorecard for the selected checkpoint at each effort.",
        "",
        "Axis v1 1k, 1,000 images at 1024², native posterior means, no HFF.",
        "Optimized BF16 CUDA graphs with unit noise at seed 917 for all four trials.",
        "Timing uses 155 synchronized batch-one calls per method in shuffled blocks",
        "on one RTX 5090 per encoder. The two stock rows also use graphs.",
        "",
        "| Model | Run | Sampler | Patch FID | Whole FID | PSNR | LPIPS | Median ms |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    with ZipFile(temporary, "w", compression=ZIP_STORED) as bundle:
        for source in SOURCES:
            series = timers[source + "_shortlist"]
            if (
                series["dataset"] != DATASETS["axis"]
                or series["hff"] is not None
                or series["seed"] != 917
            ):
                raise ValueError("Unexpected timing reference")
            table = series["results"]
            label = "H3" if source == "h3" else "FLUX.2"
            stock = unique(scores, source=source, key=source + "_stock/graph")
            native = table[source + "_stock_graph"]
            metrics(stock, DATASETS["axis"])
            if native["weights"] != stock["weights"] or native["calls"] != 155:
                raise ValueError("Missing native timing")
            lines.append(
                f"| {label} stock | — | {stock['sampler']} | {stock['patch_fid']:.4f} | {stock['fid']:.4f} | {stock['psnr']:.3f} | — | {native['median_ms']:.3f} |"
            )
            for number in (194, 190) if source == "h3" else (195, 191):
                run = f"run_{number:04d}"
                path = ROOT / "packages" / run / decoder_name(source, "medium")
                meta = read_metadata(path)
                sha = digest(path)
                score = unique(scores, source=source, key=run + "/bfloat16_optimized_graph")
                metrics(score, DATASETS["axis"])
                timing = table[run + "_medium_optimized_graph"]
                if (
                    sha != timing["sha256"]
                    or timing["calls"] != 155
                    or timing["network"] != meta["network"]
                    or meta["source"] != source
                    or meta["run"] != run
                    or meta["checkpoint"] != "model"
                    or meta["effort"] != "medium"
                    or meta["steps"] != score["steps"]
                    or score["noise"] != 1
                    or not score["optimized"]
                ):
                    raise ValueError(f"Different Medium trial at {run}")
                name = run + "/" + path.name
                hashes.append(sha + "  " + name)
                bundle.write(path, name)
                lines.append(
                    f"| {label} | {number:04d} | {score['sampler']} | {score['patch_fid']:.4f} | {score['fid']:.4f} | {score['psnr']:.3f} | {score['alex_lpips']:.5f} | {timing['median_ms']:.3f} |"
                )
        lines += [
            "",
            "The fixed readout predicts once. The two-call H3 decoder and",
            "three-call FLUX.2 decoder integrate the latent velocity.",
            "Extract beside decode.py and, for example, run",
            "",
            "```bash",
            "python -I decode.py run_0195/taiga_flux_v1_medium_bf16.safetensors flux/latents/portrait.safetensors --key codes --layout normalized --graph --seed 917 --name klein_0195",
            "```",
            "",
            "Use flux/latents from the separate generator input archive or supply your own inputs.",
            "",
        ]
        bundle.writestr("README.md", "\n".join(lines))
        bundle.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
    with ZipFile(temporary) as bundle:
        if len(hashes) != 4 or len(bundle.namelist()) != 6:
            raise ValueError("Incomplete trial archive")
        for row in hashes:
            expected, key = row.split("  ", 1)
            with bundle.open(key) as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                    raise ValueError(key)
    temporary.replace(target)
    return target


if __name__ == "__main__":
    print(package())
