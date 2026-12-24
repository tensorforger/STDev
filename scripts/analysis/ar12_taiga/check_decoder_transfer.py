"""Check deployment-to-training transfer on known equivalent eightfold and sixteenfold codes."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from torch.nn import functional

from stdev.paths import DEV_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.direct import LatentSpace
from stdev.pipelines.taiga.transport import Transport
from stdev.vaes.taiga import FORMAT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/pipelines/taiga"))
from initialize import restore, write
from transfer import transfer


def check(root: Path, stride: int) -> None:
    """A 2×2 rearrangement and permutation of channels should preserve both learned maps."""
    donor = LatentSpace("example", 32 if stride == 8 else 128, stride)
    network = dict(readout="medium", width=64, context=64, depth=4, hidden=128, calls=2)
    parent = Transport(donor, **network).requires_grad_(False).eval()
    parent.center.uniform_(-0.25, 0.25)
    parent.scale.uniform_(0.5, 1.5)
    parent.std.uniform_(0.3, 0.8)
    parent.align.weight.zero_()
    parent.align.weight[:, :, 1, 1].copy_(torch.eye(donor.channels))
    parent.align.bias.zero_()
    spec = dict(
        source=donor.name,
        space=asdict(donor),
        effort="medium",
        input="normalized",
        architecture="transport",
        network=network,
        run="fixture",
        steps=111,
    )
    path = root / f"donor_{stride}.safetensors"
    save_file(parent.state_dict(), path, metadata={"format": FORMAT, "taiga": json.dumps(spec)})
    frames = torch.randn(84, 32, 32, 48)
    packed = functional.pixel_unshuffle(frames, 2)
    inputs, target = (frames, packed) if stride == 8 else (packed, frames)
    native = target[:, torch.randperm(target.shape[1])].contiguous()
    child, info = transfer(
        path, native.numpy(), "destination", inputs.numpy(), 80, 4, 455, torch.device("cpu")
    )
    fit = info["fit"]
    for name in ("context_r2", "baseline_r2"):
        if fit[name] < 0.999999:
            raise ValueError(fit)
    current = native[-2:]
    child.eval()
    with torch.no_grad():
        actual = child.base(current)
        expected = parent.base(inputs[-2:])
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-4)
        torch.testing.assert_close(
            child.context(current), parent.context(inputs[-2:]), rtol=1e-4, atol=2e-4
        )
        torch.testing.assert_close(child.std, parent.std)
        noise = torch.randn_like(actual)
        pixels = child.decode(current, noise=noise)
        torch.testing.assert_close(
            pixels, child.decode(current, core=128, noise=noise), rtol=1e-4, atol=1e-5
        )
        for name, value in child.state_dict().items():
            if not name.startswith(("align.", "predictor.source_encoder.input_conv.", "std")):
                torch.testing.assert_close(value, parent.state_dict()[name], rtol=0, atol=0)
    child.train()
    child(current, current).square().mean().backward()
    for key, parameter in child.named_parameters():
        if parameter.requires_grad and (
            parameter.grad is None or not parameter.grad.isfinite().all()
        ):
            raise ValueError(key)
    if child.align.weight.grad is not None:
        raise ValueError("Frozen alignment changed")
    saved = root / f"adapt_{stride}.safetensors"
    write(child, saved, info)
    torch.testing.assert_close(
        restore(saved).eval().decode(current, noise=noise), pixels, atol=1e-5, rtol=1e-5
    )
    print(stride, child.stride, fit["context_r2"], fit["baseline_r2"], flush=True)


def check_wit(root: Path, stride: int, fixed: bool, skip: bool) -> None:
    """Recover a WiT donor from differently sampled code grids with nuisance channels."""
    space = LatentSpace("donor", 8, stride)
    network = dict(readout="medium", width=64, depth=2, hidden=128, context=64, native_skip=skip)
    if fixed:
        network.update(extra_channels=16)
        parent = Bridge(space, **network)
    else:
        network.update(calls=2)
        parent = Transport(space, **network)
    parent.requires_grad_(False).eval()
    phases = (stride // 8) ** 2
    parent.align.weight.zero_()
    parent.align.weight[:, :, 1, 1].copy_((torch.randn(32, 8) * 0.2).repeat_interleave(phases, 0))
    parent.align.bias.copy_((torch.randn(32) * 0.1).repeat_interleave(phases))
    parent.scale.uniform_(0.5, 1.5)
    parent.center.uniform_(-0.3, 0.3)
    parent.std.uniform_(0.2, 0.5)
    spec = dict(
        source=space.name,
        space=asdict(space),
        effort="medium",
        input="normalized",
        architecture="bridge" if fixed else "transport",
        network=network,
        run="fixture",
        steps=9,
    )
    path = root / f"native_{stride}_{fixed}_{skip}.safetensors"
    save_file(parent.state_dict(), path, metadata={"format": FORMAT, "taiga": json.dumps(spec)})
    frame = torch.randn(68, 8, 12, 16)
    donor = functional.interpolate(frame, scale_factor=16 // stride, mode="nearest")
    mixture = torch.cat([frame, torch.randn(68, 4, 12, 16)], dim=1)[:, torch.randperm(12)]
    inputs = functional.interpolate(mixture, scale_factor=stride // 8, mode="nearest")
    model, description = transfer(
        path, inputs.numpy(), "custom", donor.numpy(), 64, 4, 1411, torch.device("cpu")
    )
    fit = description["fit"]
    for key in (
        ["context_r2", "baseline_r2", "native_r2"] if skip else ["context_r2", "baseline_r2"]
    ):
        if fit[key] < 0.999999:
            raise ValueError(fit)
    model.eval()
    with torch.no_grad():
        x, y = inputs[-2:], donor[-2:]
        noise = torch.randn(2, 32, 24, 32)
        actual = model.decode(x, noise=noise)
        expected = parent.decode(y, noise=noise)
        drift = float((actual - expected).abs().max())
        torch.testing.assert_close(actual, expected, atol=5e-4, rtol=1e-5)
        torch.testing.assert_close(
            model.decode(x, core=128, noise=noise), actual, rtol=1e-5, atol=1e-5
        )
        saved = root / ("new_" + path.name)
        write(model, saved, description)
        torch.testing.assert_close(
            restore(saved).eval().decode(x, noise=noise), actual, rtol=0, atol=0
        )
    model.train()
    model(x, x).square().mean().backward()
    for key, parameter in model.named_parameters():
        if parameter.requires_grad and (
            parameter.grad is None or not parameter.grad.isfinite().all()
        ):
            raise ValueError(key)
    print(stride, model.stride, spec["architecture"], skip, drift, flush=True)


def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(187)
    DEV_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DEV_DIRECTORY) as root:
        check(Path(root), 8)
        check(Path(root), 16)
        for stride in (8, 16):
            check_wit(Path(root), stride, True, False)
            check_wit(Path(root), stride, True, True)
            check_wit(Path(root), stride, False, True)


if __name__ == "__main__":
    main()
