"""Choose shared residual channels and operator-specific projections for the grayscale KVAE."""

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
from calibrate_ar10_hidden import RANKS, Stats
from interface import LocalKVAE, PXSDownsample, PXSUpsample, ResnetBlock2D

DESTINATION = TRAINING_DATA_DIRECTORY / "ar10_gray_trunk_0133"


def fused(layer: nn.Module) -> nn.Conv2d:
    """Fold resampling, skip and linear projections exactly into a single spatial convolution."""
    down = isinstance(layer, PXSDownsample)
    assert down or isinstance(layer, PXSUpsample)
    spatial = layer.spatial_conv
    width = spatial.in_channels
    assert spatial.padding_mode == "zeros"
    weight = spatial.weight.double().clone()
    diagonal = torch.arange(width)
    if down:
        weight[diagonal, diagonal, 1:, 1:] += 0.25
    else:
        weight[diagonal, diagonal, 1, 1] += 1
    matrix = layer.linear.weight[:, :, 0, 0].double()
    result = nn.Conv2d(width, width, 3, padding=1, stride=spatial.stride)
    result.weight.copy_(torch.einsum("oc,ckij->okij", matrix, weight))
    result.bias.copy_(matrix @ spatial.bias.double() + layer.linear.bias.double())
    test = torch.randn(1, width, 12, 16)
    x = test if down else torch.nn.functional.interpolate(test, scale_factor=2, mode="nearest")
    torch.testing.assert_close(layer(test), result(x), atol=2e-4, rtol=2e-4)
    return result


def greedy(rows: list[tuple[str, torch.Tensor, torch.Tensor]]) -> dict:
    """Fit one nested channel set to multiple sites with [C,C] moments and [D,C,H,W] weights."""
    matrices = []
    metrics = []
    residuals = []
    effects = []
    for _, moment, weight in rows:
        matrix = moment.double().clone()
        matrix.diagonal().add_(matrix.diagonal().mean() * 1e-6)
        c = len(matrix)
        assert weight.shape[1] == c
        w = weight.double().movedim(1, -1).reshape(-1, c)
        metric = w.T @ w
        metric /= (metric * matrix).sum()
        matrices.append(matrix)
        metrics.append(metric)
        residuals.append(matrix.clone())
        effects.append(matrix @ metric @ matrix)
    selected = []
    c = len(matrices[0])
    for _ in range(c // 2):
        gains = sum(
            effect.diagonal() / residual.diagonal().clamp_min(1e-20)
            for residual, effect in zip(residuals, effects, strict=True)
        )
        gains[selected] = -1
        pivot = int(gains.argmax())
        assert pivot not in selected
        selected.append(pivot)
        for residual, effect in zip(residuals, effects, strict=True):
            column = residual[:, pivot].clone()
            v = column / column[pivot]
            u = effect[:, pivot].clone()
            effect.addr_(v, u, alpha=-1).addr_(u, v, alpha=-1).addr_(v, v, alpha=float(u[pivot]))
            residual.addr_(column, v, alpha=-1)
            residual[pivot] = 0
            residual[:, pivot] = 0
            effect[pivot] = 0
            effect[:, pivot] = 0
    report = {}
    for factor in RANKS:
        keep = torch.tensor(sorted(selected[: c // factor]), dtype=torch.long)
        sites = {}
        for (name, _, _), matrix, metric in zip(rows, matrices, metrics, strict=True):
            columns = matrix[keep]
            lift = torch.linalg.solve(columns[:, keep], columns).T
            lift[keep] = torch.eye(len(keep), dtype=torch.float64)
            unexplained = matrix - lift @ columns
            ratio = float((unexplained * metric).sum())
            assert -1e-9 <= ratio <= 1.00001 and lift.isfinite().all()
            sites[name] = dict(lift=lift.float().contiguous(), relative_mse=ratio)
        loss = sum(site["relative_mse"] for site in sites.values()) / len(sites)
        report[str(factor)] = dict(indices=keep, sites=sites, mean_relative_mse=loss)
    assert (
        report["2"]["mean_relative_mse"]
        <= report["4"]["mean_relative_mse"]
        <= report["8"]["mean_relative_mse"]
    )
    return report


@torch.inference_mode()
def measure(smoke: bool) -> None:
    torch.set_num_threads(10)
    torch.manual_seed(9003)
    checkpoint = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
    prior = json.loads((GRAY / "manifest.json").read_text())
    alpha, manifest = sources()
    assert prior["weights"] == signature(checkpoint)
    assert all(prior[key] == value for key, value in manifest.items())
    file = DESTINATION / "maps.pt"
    if not smoke:
        assert not file.exists()
    else:
        alpha = alpha[:4]
    model = LocalKVAE().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
    hooks = []
    stats = {}
    weights = {}
    for name, module in model.named_modules():
        sites = []
        if isinstance(module, ResnetBlock2D):
            sites.append((name + ".conv1", module.conv1, module.conv1))
            if module.in_channels != module.out_channels:
                sites.append((name + ".nin_shortcut", module.nin_shortcut, module.nin_shortcut))
        elif isinstance(module, (PXSDownsample, PXSUpsample)):
            sites.append((name, module, fused(module)))
        elif name in ("encoder.conv_out", "decoder.conv_out"):
            sites.append((name, module, module))
        for key, source, op in sites:
            current = Stats(op.in_channels, "cpu")
            hooks.append(source.register_forward_pre_hook(current.inputs))
            stats[key] = current
            weights[key] = op.weight.detach()
    assert len(stats) == 36
    for planes in alpha.split(4):
        pixels = (
            (planes.float() / 127.5 - 1)
            .expand(-1, 3, -1, -1)
            .contiguous(memory_format=torch.channels_last)
        )
        means, _ = model.posterior(pixels)
        decoded = model.reconstruct(means)
        assert decoded.isfinite().all() and decoded.shape == pixels.shape
    for hook in hooks:
        hook.remove()
    groups = {}
    for name, current in stats.items():
        assert current.count == len(alpha) * 256
        moment = current.moment / current.count
        assert moment.isfinite().all()
        group = name.split(".")[0] + str(len(moment))
        groups.setdefault(group, []).append((name, moment, weights[name]))
    assert len(groups) == 6
    result = {}
    for group, rows in groups.items():
        maps = greedy(rows)
        print(
            group, len(rows), *[round(v["mean_relative_mse"], 6) for v in maps.values()], flush=True
        )
        result[group] = maps
    if not smoke:
        DESTINATION.mkdir(exist_ok=True, parents=True)
        record = dict(weights=prior["weights"], source=prior["alpha"], groups=result)
        torch.save(record, file.with_suffix(".tmp"))
        file.with_suffix(".tmp").replace(file)
        metadata = dict(
            weights=prior["weights"],
            source=prior["alpha"],
            device="cpu",
            precision="fp32",
            sha256=signature(file),
            count=len(alpha),
            seed=9003,
        )
        (DESTINATION / "manifest.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    measure(args.smoke)


if __name__ == "__main__":
    main()
