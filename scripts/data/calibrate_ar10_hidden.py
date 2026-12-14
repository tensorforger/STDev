"""Collect local grayscale activation moments to initialize structurally narrower residual blocks."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

from stdev.paths import RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY, research_run_directory

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from calibrate_ar10_gray import DESTINATION as GRAY
from calibrate_ar10_gray import signature, sources
from interface import LocalKVAE, ResnetBlock2D

DESTINATION = TRAINING_DATA_DIRECTORY / "ar10_gray_hidden_0133"
RANKS = (2, 4, 8)


class Stats:
    """Track training-only second moments at the input to each residual output projection."""

    def __init__(self, width: int, device: str) -> None:
        self.moment = torch.zeros((width, width), dtype=torch.float64, device=device)
        self.count = 0
        self.energy = torch.zeros(2, dtype=torch.float64, device=device)
        self.rng = torch.Generator().manual_seed(4103 + width)

    def inputs(self, module: nn.Module, args: tuple[torch.Tensor]) -> None:
        """Subsample 256 common positions per [B,C,H,W] activation for the folded channel map."""
        x = args[0].permute(0, 2, 3, 1)
        batch, height, width, channels = x.shape
        rows = torch.randperm(height * width, generator=self.rng)[:256].to(x.device)
        matrix = x.reshape(batch, -1, channels).index_select(1, rows).reshape(-1, channels).float()
        self.moment.addmm_(matrix.T.double(), matrix.double())
        self.count += matrix.size(0)

    def skip(self, module: nn.Module, args: tuple[torch.Tensor, ...], result: torch.Tensor) -> None:
        """Compare residual contribution to [B,C,H,W] output energy where identity is legal."""
        if module.in_channels == module.out_channels:
            y = result.float()
            self.energy[0].add_((y - args[0].float()).square().sum())
            self.energy[1].add_(y.square().sum())


def choose(covariance: torch.Tensor, weight: torch.Tensor) -> dict:
    """Greedy regression of a [D,C,3,3] output operator on selected channels given [C,C] moments."""
    c = covariance.shape[0]
    assert covariance.shape == (c, c) and weight.shape[1] == c
    flattened = weight.double().movedim(1, -1).reshape(-1, c)
    importance = flattened.T @ flattened
    ridge = covariance.diagonal().mean() * 1e-6
    matrix = covariance.clone()
    matrix.diagonal().add_(ridge)
    residual = matrix.clone()
    effect = residual @ importance @ residual
    error = (matrix * importance).sum()
    assert error > 0
    selected = []
    for _ in range(c // 2):
        diagonal = residual.diagonal()
        ratio = effect.diagonal() / diagonal.clamp_min(1e-16)
        ratio[diagonal < ridge * 0.1] = -1
        pivot = int(ratio.argmax())
        assert pivot not in selected
        selected.append(pivot)
        v = residual[:, pivot] / residual[pivot, pivot]
        p = effect[:, pivot].clone()
        effect.addr_(v, p, alpha=-1).addr_(p, v, alpha=-1).addr_(v, v, alpha=float(p[pivot]))
        residual.addr_(residual[:, pivot].clone(), v, alpha=-1)
        residual[pivot] = 0
        residual[:, pivot] = 0
        effect[pivot] = 0
        effect[:, pivot] = 0
    report = {}
    for factor in RANKS:
        keep = torch.tensor(sorted(selected[: c // factor]), dtype=torch.long)
        rows = matrix[keep]
        lift = torch.linalg.solve(rows[:, keep], rows).T
        lift[keep] = torch.eye(len(keep), dtype=torch.float64)
        residual = matrix - lift @ rows
        ratio = float((residual * importance).sum() / error)
        assert 0 <= ratio <= 1 and torch.isfinite(lift).all()
        report[str(factor)] = dict(indices=keep, lift=lift.float().contiguous(), relative_mse=ratio)
    assert report["2"]["relative_mse"] <= report["4"]["relative_mse"] <= report["8"]["relative_mse"]
    return report


@torch.inference_mode()
def measure(device: str, smoke: bool) -> None:
    torch.set_num_threads(5 if smoke else 12)
    torch.manual_seed(9003)
    checkpoint = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
    prior = json.loads((GRAY / "manifest.json").read_text())
    alpha, manifest = sources()
    assert prior["weights"] == signature(checkpoint)
    assert all(prior[k] == value for k, value in manifest.items())
    file = DESTINATION / "blocks.pt"
    if not smoke:
        assert not file.exists()
    model = LocalKVAE().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
    stats = {}
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, ResnetBlock2D):
            current = Stats(module.conv2.in_channels, device)
            hooks.append(module.conv2.register_forward_pre_hook(current.inputs))
            hooks.append(module.register_forward_hook(current.skip))
            stats[name] = current
    assert len(stats) == 24
    model.to(device=device, dtype=torch.float32)
    if smoke:
        alpha = alpha[:4]
    for planes in alpha.split(4):
        pixels = (
            (planes.to(device).float() / 127.5 - 1)
            .expand(-1, 3, -1, -1)
            .contiguous(memory_format=torch.channels_last)
        )
        means, _ = model.posterior(pixels)
        decoded = model.reconstruct(means)
        assert decoded.isfinite().all() and decoded.shape == pixels.shape
    for hook in hooks:
        hook.remove()
    model.cpu()
    results = {}
    for name, current in stats.items():
        assert current.count == len(alpha) * 256
        moment = current.moment.cpu() / current.count
        assert moment.isfinite().all()
        layer = model.get_submodule(name)
        record = choose(moment, layer.conv2.weight)
        energy = current.energy.cpu().tolist()
        skip = (energy[0] / energy[1]) ** 0.5 if energy[1] else None
        results[name] = dict(maps=record, skip_relative=skip, samples=current.count)
        print(
            name,
            round(skip, 4) if skip is not None else "-",
            *[round(item["relative_mse"], 6) for item in record.values()],
            flush=True,
        )
    if not smoke:
        DESTINATION.mkdir(exist_ok=True, parents=True)
        record = dict(weights=prior["weights"], source=prior["alpha"], blocks=results)
        torch.save(record, file.with_suffix(".tmp"))
        file.with_suffix(".tmp").replace(file)
        metadata = dict(
            weights=prior["weights"],
            source=prior["alpha"],
            device=device,
            precision="fp32",
            sha256=signature(file),
            count=len(alpha),
            seed=9003,
        )
        (DESTINATION / "manifest.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    measure(args.device, args.smoke)


if __name__ == "__main__":
    main()
