"""Use the unmodified AR03 0016 Steppe trunk with matched input and output channel projections."""

import hashlib
import math
import sys
from types import ModuleType

import torch
from torch import nn

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
from protocol import ARCHITECTURE, architecture, file_digest

BASE = 32
SHARED = 48
CAPACITY = 64


def stem(source: nn.Conv2d, channels: int, pieces: int, seed: int) -> nn.Conv2d:
    """Preserve both halves of a stacked noisy-sample and source convolution under widening."""
    assert source.in_channels == pieces * BASE
    result = nn.Conv2d(channels * pieces, source.out_channels, 3, padding=1)
    generator = torch.Generator().manual_seed(seed)
    bound = 1 / math.sqrt(9 * BASE * pieces)
    wide = torch.empty((source.out_channels, pieces, SHARED, 3, 3)).uniform_(
        -bound, bound, generator=generator
    )
    if channels > SHARED:
        extension = torch.empty((source.out_channels, pieces, CAPACITY - SHARED, 3, 3)).uniform_(
            -bound, bound, generator=generator
        )
        wide = torch.cat((wide, extension), dim=2)
    with torch.no_grad():
        wide[:, :, :BASE] = source.weight.reshape(source.out_channels, pieces, BASE, 3, 3)
        result.weight.copy_(
            wide[:, :, :channels].reshape_as(result.weight) * math.sqrt(BASE / channels)
        )
        result.bias.copy_(source.bias * math.sqrt(BASE / channels))
    return result


def create(channels: int, seed: int) -> tuple[ModuleType, object, nn.Module, dict]:
    """Load exact AR03 architecture and adjust only the latent projections if needed."""
    assert 0 < channels <= CAPACITY
    module, run = architecture()
    torch.manual_seed(seed)
    model = module.build_model()
    assert sum(p.numel() for p in model.parameters()) == 47565288
    assert module.TRAINING_SIGMA_SHIFT == module.INITIAL_NOISE_SCALE == 1
    assert not module.GRADIENT_CHECKPOINTING
    if channels != BASE:
        model.input_conv = stem(model.input_conv, channels, 2, seed + 811)
        model.source_encoder.input_conv = stem(
            model.source_encoder.input_conv, channels, 1, seed + 812
        )
        model.output = nn.Linear(module.TRANSFORMER_WIDTH, channels)
        nn.init.zeros_(model.output.weight)
        nn.init.zeros_(model.output.bias)
    common = hashlib.sha256()
    initial = hashlib.sha256()
    for name, value in model.state_dict().items():
        raw = value.contiguous().numpy().tobytes()
        initial.update(raw)
        if not name.startswith(("input_conv.", "source_encoder.input_conv.", "output.")):
            common.update(raw)
    metadata = dict(
        trunk=common.hexdigest(),
        initial=initial.hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()),
        source=file_digest(ARCHITECTURE),
        seed=seed,
        channels=channels,
    )
    return module, run, model, metadata


def draw(
    count: int,
    channels: int,
    size: int,
    device: torch.device,
    primary: torch.Generator | None,
    extra: torch.Generator,
    tail: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared normal draw [B,32,S,S] and independent extension to [B,C,S,S] on the requested device."""
    shared = torch.randn((count, BASE, size, size), device=device, generator=primary)
    if channels <= BASE:
        return shared[:, :channels], shared
    additional = torch.randn((count, SHARED - BASE, size, size), device=device, generator=extra)
    if channels > SHARED:
        assert tail is not None and channels <= CAPACITY
        end = torch.randn((count, CAPACITY - SHARED, size, size), device=device, generator=tail)
        return torch.cat((shared, additional, end[:, : channels - SHARED]), 1), shared
    return torch.cat((shared, additional[:, : channels - BASE]), dim=1), shared


@torch.no_grad()
def sample(module: ModuleType, model: nn.Module, low: torch.Tensor) -> torch.Tensor:
    """Normalized [B,C,H,H] LR codes to 2× normalized HR via AR03 Euler with common noise."""
    count, channels, height, width = low.shape
    assert height == width
    device = low.device
    primary = torch.Generator(device=device).manual_seed(module.INFERENCE_SEED)
    extra = torch.Generator(device=device).manual_seed(module.INFERENCE_SEED + 407)
    tail = (
        torch.Generator(device=device).manual_seed(module.INFERENCE_SEED + 423)
        if channels > SHARED
        else None
    )
    state, _ = draw(count, channels, height * 2, device, primary, extra, tail)
    source = low.to(module.INFERENCE_DTYPE)
    schedule = module.shift_sigmas(
        torch.linspace(1.0, 0.0, module.NUM_SAMPLING_STEPS + 1, device=device),
        module.SAMPLING_SIGMA_SHIFT,
    )
    for current, following in zip(schedule[:-1], schedule[1:], strict=True):
        velocity = model(state.to(module.INFERENCE_DTYPE), current.expand(count), source)
        state = state + (following - current) * velocity.float()
    return module.from_flow_space(state, low.float()).to(low.dtype)


def verify() -> None:
    """CPU check of projection matching, shared draws and a bitwise AR03 sampler replay."""
    torch.set_num_threads(6)
    initial = None
    noise = None
    for channels in (32, 16, 33, 36, 48, 56, 64):
        module, run, model, metadata = create(channels, 0)
        if initial is None:
            initial = metadata["trunk"]
        assert initial == metadata["trunk"]
        dtype = torch.float32
        module.INFERENCE_DTYPE = dtype
        module.RESIDUAL_STD = tuple(1.0 + i / 100 for i in range(channels))
        module.NUM_SAMPLING_STEPS = 2
        data = torch.randn((1, channels, 8, 8))
        predicted, shared = draw(
            1,
            channels,
            16,
            data.device,
            torch.Generator().manual_seed(0),
            torch.Generator().manual_seed(407),
            torch.Generator().manual_seed(423),
        )
        if noise is None:
            noise = shared
        assert torch.equal(noise, shared) and torch.equal(predicted[:, :32], noise[:, :channels])
        model = model.eval()
        nn.init.normal_(model.output.weight, std=1e-3)
        run.model = model
        result = sample(module, model, data)
        assert result.shape == (1, channels, 16, 16) and result.isfinite().all()
        if channels == BASE:
            torch.testing.assert_close(result, run.upscale(data), rtol=0, atol=0)
        print(channels, metadata["parameters"], metadata["trunk"][:16], flush=True)


if __name__ == "__main__":
    verify()
