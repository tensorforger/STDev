"""Check structural pruning against explicit retained channels and count convolution work."""

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(PHASE))
from interface import MixedCrops, ResnetBlock2D, apply_norm

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "structure"


def module(name: str) -> ModuleType:
    if re.fullmatch(r"[0-9]{4}", name):
        path = PHASE / "runs" / f"run_{name}.py"
    else:
        assert re.fullmatch("[a-z_]+", name)
        path = DEV_DIRECTORY / "ar10_rgba" / (name + ".py")
    run = load_run(path)
    return sys.modules[type(run).__module__]


@torch.no_grad()
def verify(base: nn.Module, model: nn.Module, config: ModuleType) -> dict:
    """Compare every compressed block on small FP32 features against an explicit channel expansion."""
    record = torch.load(
        TRAINING_DATA_DIRECTORY / "ar10_gray_hidden_0133" / "blocks.pt",
        weights_only=True,
        map_location="cpu",
    )
    differences = []
    selected = 0
    for name, current in model.named_modules():
        if not isinstance(current, ResnetBlock2D):
            continue
        parent = base.get_submodule(name)
        x = torch.randn(1, current.in_channels, 8, 8)
        code = torch.randn(1, config.EXTRA, 2, 2) if name.startswith("decoder") else None
        original = parent.conv1(parent.nonlinearity(apply_norm(parent.norm1, x, code)))
        hidden = parent.nonlinearity(apply_norm(parent.norm2, original, code))
        if current.conv1.out_channels != parent.conv1.out_channels:
            item = record["blocks"][name]["maps"][str(config.SHRINK)]
            indices = item["indices"]
            lift = item["lift"]
            expected = hidden[:, indices]
            observed = current.conv1(current.nonlinearity(apply_norm(current.norm1, x, code)))
            observed = current.nonlinearity(apply_norm(current.norm2, observed, code))
            torch.testing.assert_close(observed, expected, rtol=3e-4, atol=2e-4)
            if config.REGRESS:
                hidden = torch.einsum("ck,bkhw->bchw", lift, expected)
            else:
                hidden = torch.zeros_like(hidden).index_copy_(1, indices, expected)
            selected += 1
        skip = x if parent.in_channels == parent.out_channels else parent.nin_shortcut(x)
        explicit = skip + parent.conv2(hidden)
        folded = current(x, code)
        torch.testing.assert_close(folded, explicit, rtol=5e-4, atol=5e-4)
        differences.append(float((explicit - folded).abs().max()))
    return dict(blocks=len(differences), narrowed=selected, max_error=max(differences))


def cost(model: nn.Module, x: torch.Tensor) -> dict:
    """Test a signed [B,1,128,128] training slice and count MACs per 1024² image by spatial scaling."""
    macs = {"encoder": 0, "decoder": 0}
    handles = []

    def trace(phase: str) -> Callable[[nn.Conv2d, tuple[torch.Tensor, ...], torch.Tensor], None]:
        def hook(op: nn.Conv2d, args: tuple[torch.Tensor, ...], result: torch.Tensor) -> None:
            """Count work for [B,C,H,W] features excluding additive bias and nonlinearities."""
            operations = result.numel() // len(result) * op.weight[0].numel()
            macs[phase] += operations

        return hook

    for name, layer in model.named_modules():
        if isinstance(layer, nn.Conv2d):
            handles.append(layer.register_forward_hook(trace(name.split(".")[0])))
    means, logvar = model.encode(x)
    result = model.decode(means)
    for handle in handles:
        handle.remove()
    assert result.shape == x.shape and result.isfinite().all() and logvar.isfinite().all()
    loss = (result - x).abs().mean() + 0.0001 * (means.square() + logvar.exp() - logvar - 1).mean()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    mae = float((result.detach().clamp(-1, 1) - x).abs().mean() * 0.5)
    params = {key: sum(p.numel() for p in getattr(model, key).parameters()) for key in macs}
    model.zero_grad(set_to_none=True)
    return dict(
        alpha_mae=mae,
        parameters=params,
        total=sum(params.values()),
        gmac={k: v * 64.0 / 1e9 for k, v in macs.items()},
    )


def audit(reference: str, names: list[str]) -> None:
    config = module(reference)
    torch.manual_seed(91)
    base = config.AlphaCodec(pretrained=True).eval().to(memory_format=torch.channels_last)
    crop = iter(MixedCrops(719))
    parts = [torch.from_numpy(next(crop)[0][2:, 64:192, 64:192, 3].copy()) for _ in range(3)]
    frames = torch.cat(parts, 0)[:, None].float() / 127.5 - 1
    OUT.mkdir(exist_ok=True, parents=True)
    result = {reference: cost(base, frames)}
    print(reference, result[reference], flush=True)
    for name in names:
        candidate = module(name)
        assert candidate.EXTRA == config.EXTRA
        torch.manual_seed(91)
        model = candidate.AlphaCodec(pretrained=True).eval()
        assert not any(
            isinstance(m, (nn.GroupNorm, nn.BatchNorm2d, nn.InstanceNorm2d))
            for m in model.modules()
        )
        details = verify(base, model, candidate)
        blank = candidate.AlphaCodec(pretrained=False)
        blank.load_state_dict(model.state_dict(), strict=True)
        del blank
        metrics = cost(model.to(memory_format=torch.channels_last), frames)
        result[name] = dict(**details, **metrics)
        print(name, result[name], flush=True)
        del model
    tag = reference + "-" + names[0] + "-" + names[-1]
    (OUT / (tag + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(10)
    audit(args.reference, args.models)


if __name__ == "__main__":
    main()
