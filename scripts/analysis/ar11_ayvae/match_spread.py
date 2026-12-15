"""Fit two inference controls that change noise response without further student training."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from calibrate_sampler import COUNT, FOLDER, PHASE, SEED, filename, images
from fold import Sampler, original

TRAIN = 12
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "spread"


def square_root(matrix: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Symmetric root of a [C,C] FP64 matrix after projection onto the positive semidefinite cone."""
    values, vectors = torch.linalg.eigh((matrix + matrix.T) / 2)
    roots = values.clamp_min(0).sqrt()
    if inverse:
        roots = roots.clamp_min(1e-8).reciprocal()
    return (vectors * roots) @ vectors.T


def differences(values: torch.Tensor) -> torch.Tensor:
    """[N,2,C,H,W] pairs of independent draws to FP64 [C,N*H*W] differences."""
    return values.diff(dim=1).movedim(2, 0).flatten(1).double()


def fit(student: torch.Tensor, teacher: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Three [N,2,C,H,W] matched residual and Gaussian tensors to a [C,C,1,1] noise correction.

    Decompose the student's variation into its linear response to the
    Gaussian and an orthogonal remainder. Change only the linear response
    to match the teacher's channel covariance across paired differences.
    """
    output, reference, inputs = map(differences, (student, teacher, noise))
    projection = torch.linalg.solve(inputs @ inputs.T, inputs @ output.T).T
    linear = projection @ inputs
    remainder = output - linear
    current = linear @ linear.T / linear.size(1)
    target = (reference @ reference.T - remainder @ remainder.T) / linear.size(1)
    root = square_root(current)
    inverse = square_root(current, inverse=True)
    transform = inverse @ square_root(root @ target @ root) @ inverse
    return (transform @ projection - projection).float()[:, :, None, None].contiguous()


def metrics(student: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """Two [N,2,C,H,W] paired samples in normalized residual coordinates to scalar diagnostics."""
    first = differences(student)
    second = differences(reference)
    return dict(
        mse=(student - reference).square().mean().item(),
        spread=(first.norm() / second.norm()).item(),
        correlation=(first.flatten() @ second.flatten() / first.norm() / second.norm()).item(),
        covariance_error=(
            (first @ first.T - second @ second.T).norm() / (second @ second.T).norm()
        ).item(),
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student")
    parser.add_argument("--effort", type=int)
    args = parser.parse_args()
    start = time.monotonic()
    run = load_run(RESEARCH_DIRECTORY / PHASE / f"runs/run_{args.student}.py")
    if run.source != "low" or run.steps != 1:
        raise ValueError("This diagnostic uses one-step Ay upscalers")
    source, base, _ = images(COUNT, 16, SEED)
    source = source.repeat_interleave(2, dim=0)
    base = base.repeat_interleave(2, dim=0)
    noise = torch.randn(base.shape, generator=torch.Generator().manual_seed(SEED + 1))
    pairs = noise.unflatten(0, (COUNT, 2))
    effort = args.effort or run.efforts[0]

    def predict(parent: str, size: int, temperatures: list[float]) -> dict[float, torch.Tensor]:
        """One-step velocity or endpoint outputs [N,2,32,32,32] by temperature on the fixed 4KLSDB crops."""
        model, factory = original(parent, "model", size)
        results = {t: [] for t in temperatures}
        for batch, anchor, latent in zip(source.split(4), base.split(4), noise.split(4)):
            features = model.source_encoder(batch)
            for temperature in temperatures:
                inputs = temperature * latent
                output = model.velocity(inputs, torch.ones(len(batch)), features, anchor)
                results[temperature].append(inputs - output if factory is Sampler else output)
        return {key: torch.cat(values).unflatten(0, (COUNT, 2)) for key, values in results.items()}

    references = {
        "0009": predict("0009", 12, [1.0])[1.0],
        "0000": load_file(FOLDER / (filename(30, 2, 0, 1) + ".safetensors"))["residual"],
    }
    start_student = time.monotonic()
    temperatures = [i / 100 for i in range(90, 166, 5)]
    students = predict(args.student, effort, temperatures)
    student = students[1.0]
    digest = hashlib.sha256(
        (run.directory() / "checkpoints/model.safetensors").read_bytes()
    ).hexdigest()
    split = slice(TRAIN, None)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for name, reference in references.items():
        weight = fit(student[:TRAIN], reference[:TRAIN], pairs[:TRAIN])
        corrected = student + functional.conv2d(noise.bfloat16().float(), weight).unflatten(
            0, (COUNT, 2)
        )
        series = {key: metrics(value[:TRAIN], reference[:TRAIN]) for key, value in students.items()}
        selected = min(series, key=lambda t: abs(series[t]["spread"] - 1))
        tag = f"{args.student}_{effort}_to_{name}"
        file = OUTPUT / f"{tag}.safetensors"
        save_file({"weight": weight}, file)
        record = dict(
            student=args.student,
            effort=effort,
            sha256=digest,
            reference=name,
            temperatures=series,
            best_temperature=selected,
            test_original=metrics(student[split], reference[split]),
            test_temperature=metrics(students[selected][split], reference[split]),
            test_correction=metrics(corrected[split], reference[split]),
            reference_seconds=start_student - start,
            student_seconds=time.monotonic() - start_student,
            seed=SEED,
            fit_images=TRAIN,
            test_images=COUNT - TRAIN,
        )
        file.with_suffix(".json").write_text(json.dumps(record, indent=2))
        print(
            tag,
            selected,
            {key: value for key, value in record.items() if key.startswith("test_")},
            flush=True,
        )


if __name__ == "__main__":
    main()
