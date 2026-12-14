"""Evaluate saved VAE snapshots on fixed CPU subsets for latent structure and noise response."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, research_run_directory

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import TRAIN, VALIDATION, labels, pixels, write_json
from latent_probe import pooled
from noise import model_for
from seams import gradient_profile, phase_profile, summarize
from teacher_context import INDICES, center, load, training_images

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "latent_curve"
REFERENCES = ("flux2", "kvae")


def sample(folder: Path, count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get [10×count,3,128,128] CPU RGB on [-1,1] and integer labels plus row indices."""
    target = labels(folder)
    generator = torch.Generator().manual_seed(272)
    chosen = []
    for category in range(10):
        subset = torch.where(target == category)[0]
        chosen.append(subset[torch.randperm(len(subset), generator=generator)[:count]])
    rows = torch.cat(chosen).sort().values
    assert len(rows.unique()) == 10 * count
    data = pixels(folder)[0, rows.numpy()]
    return torch.from_numpy(data).permute(0, 3, 1, 2).float() / 127.5 - 1, target[rows], rows


def classify(features: torch.Tensor, truth: torch.Tensor, count: int) -> dict:
    """Ridge on [N,64] center-crop mean/std features, labels [N], first count rows for training."""
    train, test = features[:count], features[count:]
    targets = torch.nn.functional.one_hot(truth[:count], 10).double()
    spread, mean = torch.std_mean(train, 0)
    design = (train - mean) / spread.clamp_min(1e-8)
    bias = targets.mean(0)
    covariance = design.T @ design
    fit = torch.linalg.solve(
        covariance + len(train) * 0.01 * torch.eye(len(covariance), dtype=features.dtype),
        design.T @ (targets - bias),
    )
    scores = (test - mean) / spread.clamp_min(1e-8) @ fit + bias
    guess = scores.argmax(1)
    return dict(
        accuracy=float((guess == truth[count:]).double().mean()), predictions=guess.tolist()
    )


def evaluate(model: torch.nn.Module, name: str) -> dict:
    """Compare raw local posterior means, VAE noise and the 2,240-photo class probe."""

    def posterior(batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Centered float32 RGB [N,3,H,W] to raw mean and log variance [N,32,H/8,W/8]."""
        if name in REFERENCES:
            output = model.encoder(batch)
            if name == "flux2":
                output = model.quant_conv(output)
            mean, logvar = output.chunk(2, dim=1)
            return mean, logvar.clamp(-30, 20)
        return model.posterior(batch)

    def decode(z: torch.Tensor) -> torch.Tensor:
        """Raw float32 [N,32,32,32] to clipped [N,3,256,256] CPU RGB on [0,1]."""
        output = []
        for batch in z.split(4):
            if name == "flux2":
                rgb = model.decoder(model.post_quant_conv(batch))
            elif name == "kvae":
                rgb = model.decode(batch)
            else:
                rgb = model.reconstruct(batch)
            output.append((rgb * 0.5 + 0.5).clamp(0, 1))
        return torch.cat(output)

    images = center(training_images(), 256)
    pairs = [posterior(x) for x in images.split(4)]
    codes, variances = [torch.cat(items) for items in zip(*pairs, strict=True)]
    deviations = codes.std((0, 2, 3), keepdim=True)
    reference = decode(codes)
    target = images * 0.5 + 0.5
    error = (reference - target).square().mean((1, 2, 3))
    psnr = -10 * error.clamp_min(1e-12).log10()
    white = torch.randn(codes.shape, generator=torch.Generator().manual_seed(9))
    changed = decode(codes + 0.1 * white * deviations)
    delta = changed - reference
    noise = -10 * delta.square().mean((1, 2, 3)).clamp_min(1e-12).log10()
    seams = summarize(gradient_profile(delta, 8), phase_profile(delta, 8))
    output = dict(
        photos=INDICES.tolist(),
        psnr=float(psnr.mean()),
        psnr_images=psnr.tolist(),
        noise_psnr=float(noise.mean()),
        boundary=seams["ratio"],
        phase=seams["max_min"],
        posterior=float(((0.5 * variances).exp() / deviations).median()),
    )
    for anchor in REFERENCES:
        comparison = load(anchor, 256)
        output[anchor] = float((codes.double() - comparison).square().mean())
        if anchor == name:
            assert output[anchor] < 1e-10
    train, train_labels, train_rows = sample(TRAIN, 128)
    validate, validate_labels, validate_rows = sample(VALIDATION, 96)
    target = torch.cat((train_labels, validate_labels))
    statistics = []
    for batch in torch.cat([train, validate]).split(8):
        means = posterior(batch.contiguous(memory_format=torch.channels_last))[0]
        statistics.append(pooled(means))
    record = classify(torch.cat(statistics), target, len(train))
    output.update(record, train_rows=train_rows.tolist(), validation_rows=validate_rows.tolist())
    return output


@torch.inference_mode()
def measure(name: str, minute: int) -> dict:
    start = time.monotonic()
    if name in REFERENCES:
        assert minute == 0
        signature = name
    else:
        directory = research_run_directory("ar09_vae", "run_" + name)
        run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
        module = sys.modules[type(run).__module__]
        total = module.SECONDS // 60
        assert 0 < minute <= total
        path = (
            directory
            / "checkpoints"
            / ("model.pt" if minute == total else f"minute_{minute:02d}.pt")
        )
        with path.open("rb") as stream:
            signature = hashlib.file_digest(stream, "sha256").hexdigest()
    destination = OUTPUT / name / f"{minute:03d}.json"
    if destination.exists():
        record = json.loads(destination.read_text())
        assert record["weights"] == signature
        return record
    if name in REFERENCES:
        network = model_for(name, "cpu").model
    else:
        network = run.build()
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        network.load_state_dict(state, strict=True, assign=True)
    network.eval().to(memory_format=torch.channels_last)
    schedule = evaluate(network, name)
    schedule.update(weights=signature, name=name, minute=minute, elapsed=time.monotonic() - start)
    write_json(destination, schedule)
    return schedule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--minutes", nargs="+", type=int, default=[30, 60, 90, 120])
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    print("model minute accuracy psnr noise_psnr boundary phase posterior flux2 kvae seconds")
    for name in args.models:
        for minute in [0] if name in REFERENCES else args.minutes:
            if args.report_only:
                record = json.loads((OUTPUT / name / f"{minute:03d}.json").read_text())
            else:
                record = measure(name, minute)
            print(
                name,
                minute,
                *(
                    round(record[key], 5)
                    for key in [
                        "accuracy",
                        "psnr",
                        "noise_psnr",
                        "boundary",
                        "phase",
                        "posterior",
                        "flux2",
                        "kvae",
                        "elapsed",
                    ]
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
