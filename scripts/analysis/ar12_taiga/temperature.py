"""Test decoder noise scales on screened training crops at fixed native means and Gaussian draws."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import Tensor, nn
from torchmetrics.image.fid import FrechetInceptionDistance

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, MODELS_DIRECTORY
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).parent))
from check_readout import load, pairs

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "temperature"


def paired_kernel(real: Tensor, fake: Tensor) -> Tensor:
    """Aligned [N,D] Inception activations to an unbiased [N,N] degree-three kernel contrast.

    Exclude within-image products, including matched fake-to-real pairs. Average the resulting
    matrix over N times N-1. Row means also give the first-order component of sampling error.
    """
    if real.shape != fake.shape or real.ndim != 2 or len(real) < 3:
        raise ValueError((real.shape, fake.shape))
    joined = torch.cat((real, fake)).double()
    gram = (1 + joined @ joined.T / joined.shape[1]).pow(3)
    first, second = (gram[: len(real)] - gram[len(real) :]).chunk(2, dim=1)
    difference = first - second
    difference.fill_diagonal_(0)
    return difference


def low_rank_fid(real: Tensor, fake: Tensor) -> float:
    """Exact empirical Gaussian distance for two [N,D] matrices with N much smaller than D."""
    if real.shape != fake.shape or real.ndim != 2 or len(real) < 2:
        raise ValueError((real.shape, fake.shape))
    x, y = real.double(), fake.double()
    first, second = x.mean(0), y.mean(0)
    x, y = x - first, y - second
    transport = torch.linalg.svdvals(x @ y.T).sum()
    centered = x.square().sum() + y.square().sum() - 2 * transport
    return float((first - second).square().sum() + centered / (len(real) - 1))


def encode(images: Tensor, inception: nn.Module) -> tuple[Tensor, Tensor]:
    """Signed RGB [B,3,256,256] to byte levels in FP32 and Inception activations [B,2048]."""
    rounded = (images.float().clamp(-1, 1).add(1) * 127.5).round()
    features = inception(rounded.byte().contiguous()).reshape(len(images), 2048)
    return rounded, features


def batch(
    model: Bridge | Transport,
    inception: nn.Module,
    start: int,
    size: int,
    scales: list[float],
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Return Inception [1+K,B,2048] and per-image measurements [K,B,4] at K noise scales."""
    truth, _, frame, _ = pairs(model.source, start, size, torch.device("cpu"))
    center = slice(320 // model.stride, 704 // model.stride)
    codes = frame[:, :, center, center].contiguous(memory_format=torch.channels_last)
    noise = torch.randn(size, 32, 48, 48, generator=generator)
    target, real = encode(truth, inception)
    features = [real]
    scores = []
    if isinstance(model, Transport):
        grid = model.context(frame)[:, :, 20:44, 20:44].contiguous(
            memory_format=torch.channels_last
        )
        base = model.base(frame)[:, :, 40:88, 40:88].contiguous(memory_format=torch.channels_last)
        shared = model.guidance(grid)
    else:
        grid = model.condition(frame)[:, :, 20:44, 20:44].contiguous(
            memory_format=torch.channels_last
        )
    dims = (1, 2, 3)
    for scale in scales:
        if isinstance(model, Transport):
            raw = model.sample(base, shared, noise * scale)
            image = model.rgb(model.readout_inputs(codes, raw))
        else:
            image = model.predict(codes, grid, noise * scale)
        predicted, fake = encode(image[:, :, 64:320, 64:320], inception)
        error = (predicted - target).square().mean(dims)
        psnr = -10 * (error.clamp_min(1e-10) / 255**2).log10()
        gradient = predicted.diff(dim=-1).square().mean(dims)
        expected = target.diff(dim=-1).square().mean(dims)
        scores.append(torch.stack((psnr, gradient, expected, (fake - real).square().sum(1)), 1))
        features.append(fake)
    return torch.stack(features), torch.stack(scores)


def summarize(features: Tensor, metrics: Tensor, scales: list[float]) -> list[dict]:
    """Inception [1+K,N,2048] and measurements [K,N,4] to paired changes vs unit scale."""
    real = features[0]
    index = scales.index(1.0)
    count = len(real)
    reference = paired_kernel(real, features[1 + index])
    records = []
    for scale, fake, score in zip(scales, features[1:], metrics, strict=True):
        kernel = paired_kernel(real, fake)
        change = (kernel - reference).sum(1) / (count - 1)
        psnr, gradient, expected, paired = score.unbind(1)
        diff = psnr - metrics[index, :, 0]
        row = dict(
            scale=scale,
            psnr=psnr.mean().item(),
            psnr_delta=diff.mean().item(),
            psnr_se=diff.std().item() / count**0.5,
            texture_ratio=(gradient.mean() / expected.mean()).sqrt().item(),
            paired_squared=paired.mean().item(),
            empirical_fid=low_rank_fid(real, fake),
            kernel=kernel.sum().item() / count / (count - 1),
            kernel_delta=change.mean().item(),
            kernel_se=2 * change.std().item() / count**0.5,
        )
        records.append(row)
    return records


def verify() -> None:
    """Check paired kernel exclusion and the low-rank trace against direct matrix products."""
    random = torch.Generator().manual_seed(591)
    x, y = torch.randn(2, 15, 6, dtype=torch.float64, generator=random)

    def k(a: Tensor, b: Tensor) -> Tensor:
        """[D] inputs to the scalar cubic kernel."""
        return (1 + torch.dot(a, b) / len(a)) ** 3

    known = sum(
        k(a, b) + k(c, d) - k(a, d) - k(c, b)
        for i, (a, c) in enumerate(zip(x, y, strict=True))
        for j, (b, d) in enumerate(zip(x, y, strict=True))
        if i != j
    )
    torch.testing.assert_close(paired_kernel(x, y).sum(), known)
    left, right = x.T.cov(), y.T.cov()
    root = torch.linalg.eigvals(left @ right).real.clamp_min(0).sqrt().sum()
    fid = (x.mean(0) - y.mean(0)).square().sum() + torch.trace(left + right) - 2 * root
    assert abs(low_rank_fid(x, y) - float(fid)) < 1e-10
    assert paired_kernel(x, x).abs().max().item() == 0
    assert abs(low_rank_fid(x.T, x.T)) < 1e-10


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument("--scales", type=float, nargs="+", default=[0.75, 1.0, 1.125, 1.25, 1.375])
    parser.add_argument("--seed", type=int, default=25873)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--start", type=int, default=256)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    if (
        len(set(args.scales)) != len(args.scales)
        or 1.0 not in args.scales
        or not all(0 <= x <= 2 for x in args.scales)
    ):
        parser.error("Use distinct scales in [0,2] including 1")
    if args.start < 0 or args.batch < 1 or args.count < 3 or args.count % args.batch:
        parser.error("Use complete batches with at least three examples")
    torch.set_num_threads(args.threads)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    verify()
    model = load(args.number, args.checkpoint)
    metric = FrechetInceptionDistance(feature=2048, reset_real_features=False)
    inception = metric.inception.eval().requires_grad_(False)
    random = torch.Generator().manual_seed(args.seed)
    data = []
    for start in range(args.start, args.start + args.count, args.batch):
        sample = batch(model, inception, start, args.batch, args.scales, random)
        if not all(item.isfinite().all() for item in sample):
            raise FloatingPointError(start)
        data.append(sample)
    features, scores = (torch.cat(group, 1) for group in zip(*data, strict=True))
    results = summarize(features, scores, args.scales)
    path = (
        OUTPUT / f"{args.number:04d}_{args.checkpoint}_{args.start}_{args.count}_{args.seed}.json"
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    save_file(dict(features=features, scores=scores), path.with_suffix(".safetensors"))
    record = dict(source=model.source, options=vars(args), results=results)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(path)
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
