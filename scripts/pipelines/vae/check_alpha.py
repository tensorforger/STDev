"""Cross-check the production port of the independent opacity model against AR10."""

import argparse
import sys

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY, research_run_directory
from stdev.pipelines.vae.alpha import AlphaCodec, TeacherPair, to_alpha, to_gray
from stdev.pipelines.vae.alpha_training import AlphaBatches, alpha_loss
from stdev.pipelines.vae.layers import calibrated_basis
from stdev.pipelines.vae.model import LocalKVAE, verify_file
from stdev.pipelines.vae.selection import load_state, selection


@torch.inference_mode(False)
def check_parent(run_name: str) -> None:
    """Verify all inherited weights and two stochastic updates on a real opacity training batch."""
    torch.manual_seed(0)
    parent = selection(run_name)
    basis, checksum = calibrated_basis(parent)
    model = AlphaCodec(parent, basis)
    weights = load_state(parent)
    for key, tensor in weights.items():
        side, field = key.split(".", 1)
        branch = model.encoder[0] if side == "encoder" else model.decoder[1]
        torch.testing.assert_close(branch.state_dict()[field], tensor, rtol=0, atol=0)
    print("Copied", len(weights), "RGB tensors, basis", checksum, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6, betas=(0.9, 0.99))
    data = AlphaBatches(0)
    for step in (0, 1):
        optimizer.zero_grad(set_to_none=True)
        _, pixels, counts = data[step]
        losses = alpha_loss(model, (pixels,))
        losses[0].backward()
        missing = [
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is None or not parameter.grad.count_nonzero()
        ]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        print(
            "Update",
            step + 1,
            "counts",
            counts.tolist(),
            "losses",
            losses.tolist(),
            "zero gradients",
            missing,
            flush=True,
        )
        if step and missing:
            raise ValueError(f"No gradient after two updates for {missing}")
    if any(not value.isfinite().all() for value in model.parameters()):
        raise ValueError("Nonfinite opacity model")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-initial", action="store_true")
    parser.add_argument("--rgb-run", help="Check a selected production parent only")
    args = parser.parse_args()
    if args.rgb_run:
        check_parent(args.rgb_run)
        return
    file = RESEARCH_DIRECTORY / "ar10_rgba" / "runs" / "run_0042.py"
    archive = research_run_directory("ar10_rgba", "run_0042") / "checkpoints" / "model.pt"
    verify_file(archive, "79a458719a5318927995bbe488b03a773d3983779d57a09a71dc36a25fd0e41a")
    run = load_run(file)
    reference = run.load(device="cpu", dtype=torch.float32)
    implementation = sys.modules[type(run).__module__]
    model = TeacherPair(LocalKVAE(), AlphaCodec()).eval().requires_grad_(False)
    model.load_state_dict(torch.load(archive, map_location="cpu", weights_only=True, mmap=True))
    ramp = torch.linspace(-1, 1, 65536).view(1, 1, 256, 256)
    torch.testing.assert_close(to_gray(ramp), implementation.to_gray(ramp), rtol=0, atol=0)
    torch.testing.assert_close(to_alpha(to_gray(ramp)), ramp, rtol=0, atol=2e-7)
    print("Maximum signed roundtrip error", float((to_alpha(to_gray(ramp)) - ramp).abs().max()))
    torch.manual_seed(511)
    for height, width in ((128, 128), (104, 176), (256, 192)):
        pixels = torch.rand(2, 4, height, width)
        pixels[0, 3].fill_(1)
        codes = model.encode(pixels)
        expected = reference.encode(pixels)
        assert codes.shape == (2, 48, 1, height // 8, width // 8)
        torch.testing.assert_close(codes, expected, rtol=0, atol=0)
        decoded = model.decode(codes)
        torch.testing.assert_close(decoded, reference.decode(expected), rtol=0, atol=0)
        torch.testing.assert_close(decoded[:, :3], model.rgb.decode(codes[:, :32]), rtol=0, atol=0)
        torch.testing.assert_close(
            decoded[:, 3:], model.alpha.decode(codes[:, 32:]), rtol=0, atol=0
        )
        changed = pixels.clone()
        changed[:, :3] = 1 - changed[:, :3]
        torch.testing.assert_close(model.encode(changed)[:, 32:], codes[:, 32:], rtol=0, atol=0)
        print("Exact roundtrip and independence", list(pixels.shape), flush=True)
    if args.check_initial:
        parent = selection("0133")
        basis, _ = calibrated_basis(parent)
        torch.manual_seed(0)
        initial = AlphaCodec(parent, basis)
        torch.manual_seed(0)
        control = implementation.AlphaCodec(pretrained=True)
        for key, tensor in initial.state_dict().items():
            torch.testing.assert_close(tensor, control.state_dict()[key], rtol=0, atol=0)
        print("Exact initialization", len(initial.state_dict()), "tensors", flush=True)


if __name__ == "__main__":
    main()
