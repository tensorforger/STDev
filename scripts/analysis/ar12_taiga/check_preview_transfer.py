"""Test Taiga preview transfer on equivalent code systems and genuinely different inputs."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from torch.nn import functional

from stdev.paths import DEV_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.direct import Direct, LatentSpace
from stdev.vaes.taiga import FORMAT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/pipelines/taiga"))
from initialize import restore, write
from transfer import transfer


@torch.no_grad()
def donor_file(root: Path, stride: int, packed: bool) -> tuple[Path, Direct]:
    """Choose a donor whose input features can be written exactly on both code grids."""
    factor = stride // 8
    space = LatentSpace("original", 4 * factor**2, stride)
    options = dict(
        kind="preview",
        width=16,
        middle=8,
        fine=8,
        depth=2,
        branch=8,
        direct=not packed,
        packed=packed,
        context=16,
    )
    model = Direct(space, **options).eval()
    layer = model.stem[0]
    transform = torch.randn(16, 4)
    layer.weight.zero_()
    for phase in range(factor**2):
        layer.weight[phase :: factor**2, phase :: factor**2, 1, 1] = transform
    layer.bias.copy_(torch.randn(16).repeat_interleave(factor**2))
    spec = dict(
        source=space.name,
        space=asdict(space),
        effort="low",
        input="normalized",
        architecture="direct",
        network=options,
        run="fixture",
        steps=12,
    )
    file = root / f"original_{stride}.safetensors"
    save_file(model.state_dict(), file, metadata={"format": FORMAT, "taiga": json.dumps(spec)})
    return file, model


def check(root: Path, stride: int, packed: bool, match: bool = False) -> None:
    """Verify projection shapes, holdout independence, backward gradients and exact restore."""
    path, parent = donor_file(root, stride, packed)
    images = torch.randn(100, 4, 24, 32)
    folded = functional.pixel_unshuffle(images, 2)
    donor, native = (images, folded) if stride == 8 else (folded, images)
    native = native[:, torch.randperm(native.shape[1])].contiguous()
    kernel = 5 if stride == 8 else 3
    recipe = (96, 4, 5443, torch.device("cpu"), kernel, match)
    child, info = transfer(path, native.numpy(), "target", donor.numpy(), *recipe)
    fit = info["fit"]
    assert min(fit["stem_r2"], fit["context_r2"]) > 0.9999999, fit
    assert fit["descriptor_rmse"] < 1.0e-4 and child.stride != stride
    x, y = native[-3:], donor[-3:]
    child.eval()
    with torch.no_grad():
        for a, b in [
            (child.stem(x), parent.stem(y)),
            (child.context(x), parent.context(y)),
            (child.decode(x), parent.decode(y)),
        ]:
            torch.testing.assert_close(a, b, atol=3e-4, rtol=5e-5)
        for name, value in parent.state_dict().items():
            if (
                name.startswith(("stem.0.", "context.reduce.1."))
                or name == "context.project.0.bias"
            ):
                continue
            if match and name.startswith("context.project.2."):
                continue
            torch.testing.assert_close(value, child.state_dict()[name], atol=0, rtol=0)
        torch.testing.assert_close(child.decode(x, core=128), child.decode(x), atol=1e-5, rtol=2e-5)
        held = native.clone()
        held[-4:] = torch.randn_like(held[-4:])
        changed, other = transfer(path, held.numpy(), "target", donor.numpy(), *recipe)
        assert other["fit"]["fit_sha256"] == fit["fit_sha256"]
        assert other["fit"]["stem_r2"] < 0.1
        for name, weight in changed.state_dict().items():
            torch.testing.assert_close(child.state_dict()[name], weight, rtol=0, atol=0)
        out = root / f"adapted_{stride}_{match}.safetensors"
        write(child, out, info)
        torch.testing.assert_close(restore(out).eval().decode(x), child.decode(x), rtol=0, atol=0)
    child.train()
    child(x, x).square().mean().backward()
    for name, value in child.named_parameters():
        if value.grad is None or not value.grad.isfinite().all():
            raise ValueError(name)
    print(
        stride, child.stride, fit["stem_r2"], fit["context_r2"], fit["descriptor_rmse"], flush=True
    )


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(9297)
    with TemporaryDirectory(dir=DEV_DIRECTORY) as root:
        check(Path(root), 8, False)
        check(Path(root), 16, True)
        check(Path(root), 8, False, True)
        check(Path(root), 16, True, True)


if __name__ == "__main__":
    main()
