"""Architectural regression checks using archived RGB weights and fresh RGBA decoders."""

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY, research_run_directory
from stdev.pipelines.vae.alpha import AlphaCodec, TeacherPair
from stdev.pipelines.vae.decoder import (
    ARCHITECTURES,
    JointCodec,
    Preview,
    Pyramid,
    decoder_for,
)
from stdev.pipelines.vae.model import LocalKVAE, verify_file
from stdev.vaes.steppe_rgba_vae import DECODER_HALOS


@torch.no_grad()
def archived() -> None:
    for name in ("0165", "0168", "0170"):
        run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
        reference = run.build().decoder.eval()
        path = research_run_directory("ar09_vae", f"run_{name}") / "checkpoints" / "model.pt"
        weights = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        state = {
            key.removeprefix("decoder."): tensor
            for key, tensor in weights.items()
            if key.startswith("decoder.")
        }
        reference.load_state_dict(state, strict=True)
        if name == "0170":
            current = Preview(ARCHITECTURES["preview"], 32, 3)
        else:
            current = Pyramid(ARCHITECTURES["wit"], 32, 3, conditioned=name == "0168")
        current.eval().load_state_dict(state, strict=True)
        for height, width in ((16, 16), (13, 22), (32, 32)):
            codes = torch.randn(1, 32, height, width)
            torch.testing.assert_close(current(codes), reference(codes), rtol=0, atol=0)
        print("Exact AR9", name, "decoder", len(state), "tensors", flush=True)


def joint() -> None:
    path = research_run_directory("ar10_rgba", "run_0042") / "checkpoints" / "model.pt"
    verify_file(path, "79a458719a5318927995bbe488b03a773d3983779d57a09a71dc36a25fd0e41a")
    pair = TeacherPair(LocalKVAE(), AlphaCodec()).eval().requires_grad_(False)
    pair.load_state_dict(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
    pixels = torch.rand(2, 4, 104, 176)
    teacher_codes = pair.encode(pixels)
    for name in ARCHITECTURES:
        decoder = decoder_for(name)
        model = JointCodec.from_pair(pair, decoder)
        codes = model.encode(pixels)
        torch.testing.assert_close(codes, teacher_codes, rtol=0, atol=0)
        restored = model.decode(codes)
        if restored.shape != pixels.shape or not restored.isfinite().all():
            raise ValueError(f"{name} invalid decode")
        (restored - pixels).abs().mean().backward()
        if any(parameter.grad is not None for parameter in pair.parameters()):
            raise ValueError("Frozen weights received a gradient")
        for key, parameter in decoder.named_parameters():
            if parameter.grad is None or not parameter.grad.isfinite().all():
                raise ValueError(f"Bad gradient in {name} {key}")
        print(
            name,
            "frozen encoders and finite gradients",
            sum(p.numel() for p in decoder.parameters()),
            flush=True,
        )


@torch.no_grad()
def context() -> None:
    """Rebase an aligned central core after erasing all more distant latent cells."""
    for name in ARCHITECTURES:
        model = decoder_for(name).eval().to(memory_format=torch.channels_last)
        codes = torch.randn(1, 48, 128, 128).contiguous(memory_format=torch.channels_last)
        halo = DECODER_HALOS[name]
        start, stop = 48 - halo, 80 + halo
        smaller = codes[..., start:stop, start:stop]
        masked = torch.zeros_like(codes)
        masked[..., start:stop, start:stop] = smaller
        expected = model(codes)[..., 384:640, 384:640].clone()
        torch.testing.assert_close(model(masked)[..., 384:640, 384:640], expected, atol=0, rtol=0)
        tile = model(smaller.contiguous(memory_format=torch.channels_last))
        actual = tile[..., halo * 8 : (halo + 32) * 8, halo * 8 : (halo + 32) * 8]
        error = float((actual - expected).abs().max())
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        print("Context", name, halo, "exact outside mask, tile peak", error, flush=True)


def main() -> None:
    torch.manual_seed(0)
    archived()
    joint()
    context()


if __name__ == "__main__":
    main()
