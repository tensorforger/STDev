"""Compare linear probes on the full RGB latent caches from encode_imagenette.py."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import one_hot, pixel_unshuffle

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_imagenette import CACHE, SPLITS, VAES

OUTPUT = BENCHMARK_OUTPUTS_DIRECTORY / CACHE.name
PENALTY = 0.01
PROBES = ("mean", "flat", "mean_std")


def ridge(train: torch.Tensor, validation: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Fit on [N,D] features and int64 labels [N] in 0..9, score [M,D] as [M,10]."""
    scale, center = torch.std_mean(train, dim=0)
    scale = scale.clamp_min(1e-8)
    design = (train - center) / scale
    test = (validation - center) / scale
    target = one_hot(labels, 10).to(design)
    bias = target.mean(0)
    target = target - bias
    dual = design.shape[1] > len(design)
    gram = design @ design.T if dual else design.T @ design
    gram.diagonal().add_(len(train) * PENALTY)
    right = target if dual else design.T @ target
    solution = torch.cholesky_solve(right, torch.linalg.cholesky(gram))
    weights = design.T @ solution if dual else solution
    return test @ weights + bias


def common_grid(latents: torch.Tensor) -> torch.Tensor:
    """Rearrange [N,C,S,S] for S=32 or 16 to [N,C*(S/16)^2,16,16] without pooling."""
    if latents.shape[-2:] == (32, 32):
        return pixel_unshuffle(latents, 2)
    if latents.shape[-2:] != (16, 16):
        raise ValueError(latents.shape)
    return latents


def features(latents: torch.Tensor, patchify: bool = False) -> dict[str, torch.Tensor]:
    """Pool [N,C,H,W] codes on the chosen grid, keeping native order for the flat fit."""
    flat = latents.flatten(1)
    if patchify:
        latents = common_grid(latents)
    deviation, mean = torch.std_mean(latents, dim=(-2, -1))
    return dict(
        mean=mean.double(),
        flat=flat,
        mean_std=torch.cat((mean, deviation), dim=1).double(),
    )


def load_split(name: str, split: str, manifest: dict) -> torch.Tensor:
    """Check cached order and return finite FP32 CUDA codes [N,C,H,W]."""
    data = load_file(CACHE / name / f"{split}.safetensors")
    if data["labels"].tolist() != manifest["splits"][split]["labels"]:
        raise ValueError(f"Label mismatch in {name} {split}")
    codes = data["latents"].cuda()
    if codes.ndim != 4 or len(codes) != SPLITS[split] or not codes.isfinite().all():
        raise ValueError(f"Invalid codes for {name} {split}")
    return codes


@torch.inference_mode()
def evaluate(name: str, manifest: dict, patchify: bool, output: Path) -> dict:
    train_codes = load_split(name, "train", manifest)
    validation_codes = load_split(name, "val", manifest)
    train, validation = features(train_codes, patchify), features(validation_codes, patchify)
    shape = common_grid(train_codes[:1]).shape if patchify else train_codes.shape
    labels = torch.tensor(manifest["splits"]["train"]["labels"], device="cuda")
    truth = torch.tensor(manifest["splits"]["val"]["labels"])
    results = {"name": name, "label": VAES[name].label, "shape": list(shape[1:])}
    scores = {}
    for probe in PROBES:
        scores[probe] = ridge(train[probe], validation[probe], labels).cpu()
        if not scores[probe].isfinite().all():
            raise ValueError(f"Nonfinite scores for {name} {probe}")
        correct = scores[probe].argmax(1) == truth
        results[probe] = dict(
            dimensions=train[probe].shape[1],
            correct=int(correct.sum()),
            accuracy=float(correct.double().mean()),
        )
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    save_file(dict(labels=truth, **scores), directory / "validation.safetensors")
    return results


def paired_differences(name: str, reference: str, output: Path) -> dict:
    """Compare top-1 correctness on paired validation images, in percentage points."""
    first = load_file(output / name / "validation.safetensors")
    second = load_file(output / reference / "validation.safetensors")
    truth = first["labels"]
    if not torch.equal(truth, second["labels"]):
        raise ValueError("Validation labels differ")
    differences = {}
    for probe in PROBES:
        correct = (first[probe].argmax(1) == truth).double()
        baseline = (second[probe].argmax(1) == truth).double()
        delta = (correct - baseline) * 100
        mean = float(delta.mean())
        half_width = 1.96 * float(delta.std()) / len(delta) ** 0.5
        differences[probe] = dict(points=mean, interval_95=[mean - half_width, mean + half_width])
    return differences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patchify", action="store_true", help="Use the common 16×16 DiT grid")
    args = parser.parse_args()
    output = OUTPUT / "grid16" if args.patchify else OUTPUT
    torch.set_num_threads(4)
    manifest = json.loads((CACHE / "manifest.json").read_text())
    rows = []
    for name in VAES:
        row = evaluate(name, manifest, args.patchify, output)
        print(row, flush=True)
        rows.append(row)
    records = dict(splits=SPLITS, penalty=PENALTY, classes=manifest["classes"], results=rows)
    records["ayvae_minus_reference"] = {
        name: paired_differences("steppe_teacher", name, output) for name in VAES
    }
    (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    table = [
        "| VAE | C × H × W | Mean (%) | Flat (%) | Mean + std (%) |",
        "|---|---|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda row: -row["mean"]["accuracy"]):
        shape = " × ".join(map(str, row["shape"]))
        values = " | ".join(f"{100 * row[probe]['accuracy']:.2f}" for probe in PROBES)
        table.append(f"| {row['label']} | {shape} | {values} |")
    (output / "summary.md").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    main()
