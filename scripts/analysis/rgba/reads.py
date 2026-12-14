"""Audit one-way RGB conditioning and layer contributions without changing saved weights."""

import argparse
import json
import re
import sys

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE))
from interface import MixedCrops


def audit(name: str, initial: bool) -> None:
    """Check all active projections with a real training batch and nonuniform posterior noise."""
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(experiment).__module__]
    torch.manual_seed(203)
    model = config.TransparentKVAE(pretrained=True).eval()
    if not initial:
        state = torch.load(
            experiment.directory() / "checkpoints" / "model.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        for key, value in model.rgb.state_dict().items():
            assert torch.equal(state["rgb." + key], value)
        model.load_state_dict(state)
    model.to(memory_format=torch.channels_last)
    assert not any(p.requires_grad for p in model.rgb.parameters())
    if initial:
        torch.nn.init.normal_(model.alpha.output[-1].weight, std=0.05)
    links = {"encoder": list(model.alpha.encode_links), "decoder": list(model.alpha.decode_links)}
    assert (len(links["encoder"]), len(links["decoder"])) == (26, 34)
    for blocks in links.values():
        for layer in blocks:
            if layer.projection is None:
                continue
            if initial:
                assert not torch.count_nonzero(layer.projection.weight)
                torch.nn.init.normal_(layer.projection.weight, std=0.003)
    stream = iter(MixedCrops(0))
    image = (
        torch.from_numpy(next(stream)[0][:, 64:192, 64:192].copy()).permute(0, 3, 1, 2).float()
        / 127.5
        - 1
    )
    means, var = model.posterior(image)
    noise = torch.randn_like(means)
    latents = means + noise * (0.5 * var).exp()
    result = model.reconstruct(latents)
    with torch.no_grad():
        original, variance = model.rgb.posterior(
            image[:, :3].contiguous(memory_format=torch.channels_last)
        )
        predicted = model.rgb.reconstruct(
            latents[:, :32].contiguous(memory_format=torch.channels_last)
        )
        assert torch.equal(means[:, :32], original) and torch.equal(var[:, :32], variance)
        assert torch.equal(result[:, :3], predicted)
        other = image.clone()
        other[:, 3:] = torch.rand_like(image[:, 3:]) * 2 - 1
        assert torch.equal(model.posterior(other)[0][:, :32], original)
        changed = latents.clone()
        changed[:, 32:] = torch.randn_like(changed[:, 32:])
        assert torch.equal(model.reconstruct(changed)[:, :3], predicted)
    (result[:, 3:] - image[:, 3:]).abs().mean().backward()
    report = {}
    for key, blocks in links.items():
        stats = []
        for index, block in enumerate(blocks):
            if block.projection is None:
                continue
            p = block.projection.weight
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert p.grad.abs().max().item() > 0
            stats.append(
                dict(
                    index=index,
                    parameters=p.numel(),
                    gradient=float(p.grad.norm()),
                    weight=float(p.detach().norm()),
                )
            )
        report[key] = stats
        print(
            name,
            key,
            len(stats),
            "links,",
            sum(x["parameters"] for x in stats),
            "parameters, min gradient",
            min((x["gradient"] for x in stats), default=None),
            flush=True,
        )
    tag = "initial" if initial else "trained"
    out = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "reads" / (name + "_" + tag + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--initial", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    for name in args.models:
        audit(name, args.initial)


if __name__ == "__main__":
    main()
