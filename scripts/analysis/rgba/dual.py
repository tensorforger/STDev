"""Verify the frozen two-copy reference, including its response to changing one input plane."""

import argparse
import sys

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY, research_run_directory

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE / "learnability"))
sys.path.insert(0, str(PHASE))
from flow import model_for, noise_like, trunk_digest
from interface import LocalKVAE, MixedCrops


@torch.inference_mode()
def verify(smoke: bool) -> None:
    run = load_run(PHASE / "runs" / "run_0028.py")
    model = run.load(smoke, device="cpu", dtype=torch.float32)
    reference = LocalKVAE().eval()
    checkpoint = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
    reference.load_state_dict(
        torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    )
    for module in (model.rgb, model.alpha):
        values = module.state_dict()
        for k, v in reference.state_dict().items():
            assert v.dtype == values[k].dtype and torch.equal(v, values[k])
    reference.to(memory_format=torch.channels_last)
    x = (
        torch.from_numpy(next(iter(MixedCrops(0)))[0][:, 64:192, :192].copy())
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )
    x[1, 3] = 0
    z = model.encode(x)
    empty = model.decode(z)
    assert z.shape == (4, 64, 1, 16, 24)
    noisy = z + torch.randn_like(z) * 0.1
    rendered = model.decode(noisy)
    for indices, planes in (
        (slice(0, 32), x[:, :3]),
        (slice(32, None), x[:, 3:].expand(-1, 3, -1, -1)),
    ):
        means, logvar = reference.posterior(
            (planes * 2 - 1).contiguous(memory_format=torch.channels_last)
        )
        assert torch.equal(z[:, indices, 0], means)
        assert torch.equal(model.posterior(2 * x - 1)[1][:, indices], logvar)
        for codes, full in ((z, empty), (noisy, rendered)):
            expected = reference.reconstruct(
                codes[:, indices, 0].contiguous(memory_format=torch.channels_last)
            )
            if indices.start == 0:
                actual = full[:, :3]
            else:
                expected = expected.float().mean(1, keepdim=True)
                actual = full[:, 3:]
            assert torch.equal(actual, (expected + 1) / 2)
    other = x.roll(1, dims=0)
    y = torch.cat((x[:, :3], other[:, 3:]), 1)
    other_z = model.encode(other)
    mixed = model.encode(y)
    print("position change at encoder", float((other_z - z.roll(1, 0)).abs().max()), flush=True)
    assert torch.equal(mixed[:, :32], z[:, :32])
    assert torch.equal(mixed[:, 32:], other_z[:, 32:])
    switched = torch.cat((noisy[:, :32], noisy.roll(1, 0)[:, 32:]), 1)
    other_render = model.decode(noisy.roll(1, 0))
    mixed_render = model.decode(switched)
    print(
        "position change at decoder",
        float((other_render - rendered.roll(1, 0)).abs().max()),
        flush=True,
    )
    assert torch.equal(mixed_render[:, :3], rendered[:, :3])
    assert torch.equal(mixed_render[:, 3:], other_render[:, 3:])
    print(
        "Both branches match independent 0133 byte for byte on CPU FP32, including cross-swaps and perturbed decodes.",
        flush=True,
    )


def check_projection(cuda: bool) -> None:
    trunk = None
    shared = None
    for channels in (16, 32, 33, 36, 40, 44, 48, 56, 64):
        model = model_for(4 * channels, 910)
        digest = trunk_digest(model)
        if trunk is None:
            trunk = digest
        assert digest == trunk and torch.count_nonzero(model.output.weight) == 0
        weights = model.patch.weight.detach() * (channels / 32) ** 0.5
        if shared is not None:
            torch.testing.assert_close(shared, weights[:, : shared.shape[1]], rtol=3e-7, atol=2e-8)
        shared = weights
        print(channels, sum(p.numel() for p in model.parameters()), digest[:10], flush=True)
    if cuda:
        prefix = None
        for channels in (16, 32, 33, 36, 40, 48, 56, 64):
            engines = tuple(torch.Generator(device="cuda").manual_seed(i) for i in (412, 449, 485))
            samples = torch.cat([noise_like(3, 4 * channels, *engines)[0] for _ in range(4)])
            if prefix is not None:
                assert torch.equal(samples[:, :, : prefix.size(2)], prefix)
            prefix = samples
        print("All shared random draws agree over four successive batches.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(10)
    torch.manual_seed(60001)
    check_projection(args.cuda)
    if not args.cuda:
        verify(args.smoke)


if __name__ == "__main__":
    main()
