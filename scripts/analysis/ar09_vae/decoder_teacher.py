"""Interpolate teacher and student codes at the input of a scratch WiT decoder during training."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from late_alignment import classify_codes
from pilot_teacher import TEACHER, targets
from seams import gradient_profile, phase_profile, summarize
from spatial_loss import diagnostic
from subspace_pilot import BATCH, INPUTS, N_TEST, RUN, STEPS, evaluate, load_run, write_json

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "decoder_teacher"
MODELS = DEV_DIRECTORY / "ar09_vae" / "decoder_teacher"
TEACHERS = ("kvae", TEACHER)
FRACTIONS = (0, 50, 100)


def mix(samples: torch.Tensor, target: torch.Tensor, percent: int) -> torch.Tensor:
    """Raw sampled student [4,32,h,w], teacher means [1,32,h,w] to the same student batch with a mixed first image."""
    assert samples.shape[0] == BATCH and samples[:1].shape == target.shape
    if percent == 0:
        return samples
    changed = torch.lerp(samples[:1], target, percent / 100)
    return torch.cat((changed, samples[1:]), 0)


def check() -> None:
    generator = torch.Generator().manual_seed(593)
    x = torch.randn(BATCH, 32, 16, 16, generator=generator).requires_grad_()
    y = torch.randn(1, 32, 16, 16, generator=generator)
    for percent in FRACTIONS:
        batch = mix(x, y, percent)
        torch.testing.assert_close(batch[:1], x[:1] * (1 - percent / 100) + y * (percent / 100))
        torch.testing.assert_close(batch[1:], x[1:], rtol=0, atol=0)
        grad = torch.autograd.grad(batch.sum(), (x,))[0]
        expected = torch.ones_like(grad)
        expected[:1] *= 1 - percent / 100
        assert torch.equal(grad, expected)


@torch.inference_mode()
def measure(
    network: torch.nn.Module, images: torch.Tensor, cache: dict, teachers: dict, final: bool
) -> dict:
    """Evaluate the same 192 unseen [3,128,128] training-scale RGB crops and two sets of raw 32-channel means."""
    result = evaluate(network, images, cache["white"][-N_TEST:])
    means = torch.cat([network.posterior(x)[0] for x in images.split(8)])

    def render(z: torch.Tensor) -> torch.Tensor:
        """Raw [192,32,16,16] codes to clipped [192,3,128,128] RGB in [0,1]."""
        return torch.cat([network.reconstruct(x) for x in z.split(8)]).clamp(-1, 1) * 0.5 + 0.5

    target = images * 0.5 + 0.5

    def psnr(prediction: torch.Tensor) -> torch.Tensor:
        """[192,3,128,128] clipped RGB in [0,1] to [192] per-crop PSNR values."""
        return -10 * (prediction - target).square().mean((1, 2, 3)).clamp_min(1e-12).log10()

    for teacher, codes in teachers.items():
        current = codes[-N_TEST:]
        result[f"mse_{teacher}"] = float((means - current).square().mean())
        result[f"cross_{teacher}"] = float(psnr(render(current)).mean())
    if final:
        before = render(means)
        generator = torch.Generator().manual_seed(920)
        deviation = means.std((0, 2, 3), correction=0, keepdim=True)
        changed = render(means + 0.1 * deviation * torch.randn(means.shape, generator=generator))
        delta = changed - before
        profile = summarize(gradient_profile(delta, 8), phase_profile(delta, 8))
        result.update(diagnostic(network, images))
        result.update(classify_codes(network))
        result.update(per_image=psnr(before).tolist(), ratio=profile["ratio"])
        assert abs(float(np.mean(result["per_image"])) - result["psnr"]) < 1e-4
    return result


def pilot(teacher: str, percent: int, seed: int, smoke: bool) -> None:
    start = time.monotonic()
    assert not torch.cuda.is_available()
    check()
    cache = torch.load(INPUTS, map_location="cpu", weights_only=True, mmap=True)
    pixels = cache["images"].contiguous(memory_format=torch.channels_last)
    pairs = {key: targets(cache, key) for key in TEACHERS}
    teachers = {key: pair[0] for key, pair in pairs.items()}
    codes = teachers[teacher]
    assert len(pixels) == STEPS * BATCH + N_TEST and len(codes) == STEPS + N_TEST
    run = load_run(RUN)
    config = sys.modules[type(run).__module__]
    config.SEED = seed
    torch.manual_seed(seed)
    network = run.build().to(memory_format=torch.channels_last)
    initial = hashlib.sha256()
    for parameter in network.parameters():
        initial.update(parameter.detach().numpy().tobytes())
    perceptual = (
        _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    )
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=0, betas=(0.9, 0.99), weight_decay=0.01, fused=True
    )
    generator = torch.Generator().manual_seed(seed + 3000)
    draws = hashlib.sha256()
    points = []
    for step in range((2 if smoke else STEPS) + 1):
        if not smoke and step in (0, 400, 768, STEPS):
            point = measure(network, pixels[-N_TEST:], cache, teachers, step == STEPS)
            point.update(step=step, seconds=time.monotonic() - start)
            print(
                teacher,
                percent,
                {k: round(v, 5) for k, v in point.items() if isinstance(v, (int, float))},
                flush=True,
            )
            points.append(point)
        if step == (2 if smoke else STEPS):
            break
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = config.LEARNING_RATE * min(
            1.0, ((step // 8 + 1) * 8) / 400
        )
        batch = pixels[step * BATCH : (step + 1) * BATCH]
        means, logvar = network.posterior(batch)
        eps = torch.randn(means.shape, generator=generator)
        draws.update(eps.numpy())
        latent = means + eps * (0.5 * logvar).exp()
        output = network.reconstruct(mix(latent, codes[step : step + 1], percent))
        kl = 0.5 * (means.square() + logvar.exp() - logvar - 1).mean()
        distance = config.distance_vgg(perceptual, output, batch)
        alignment = (means[0] - codes[step]).square().mean()
        loss = (
            (output - batch).abs().mean()
            + config.PERCEPTUAL_WEIGHT * distance
            + config.KL_WEIGHT * kl
            + 0.1 * alignment
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1, error_if_nonfinite=True)
        if step == 0:
            assert all(
                p.grad is not None and p.grad.abs().max().item() > 0 for p in network.parameters()
            )
            assert not codes.requires_grad and not any(
                p.grad is not None for p in perceptual.parameters()
            )
        optimizer.step()
    if smoke:
        print(
            teacher, percent, float(loss.detach()), initial.hexdigest()[:10], draws.hexdigest()[:10]
        )
        return
    key = f"{teacher}_{percent}_{seed}"
    MODELS.mkdir(parents=True, exist_ok=True)
    temporary = MODELS / f"{key}.tmp"
    torch.save(network.state_dict(), temporary)
    with temporary.open("rb") as stream:
        checkpoint = hashlib.file_digest(stream, "sha256").hexdigest()
    temporary.replace(MODELS / f"{key}.pt")
    write_json(
        OUTPUT / f"{key}.json",
        dict(
            teacher=teacher,
            percent=percent,
            seed=seed,
            initial=initial.hexdigest(),
            draws=draws.hexdigest(),
            images=cache["signature"],
            targets={k: v[1] for k, v in pairs.items()},
            points=points,
            checkpoint=checkpoint,
        ),
    )


def report(seed: int) -> None:
    records = {}
    for name in TEACHERS:
        for fraction in FRACTIONS:
            key = f"{name}_{fraction}_{seed}"
            result = json.loads((OUTPUT / f"{key}.json").read_text())
            assert (name, fraction, seed) == (result["teacher"], result["percent"], result["seed"])
            with (MODELS / f"{key}.pt").open("rb") as stream:
                assert result["checkpoint"] == hashlib.file_digest(stream, "sha256").hexdigest()
            records[key] = result
    ref = next(iter(records.values()))
    print(
        "Teacher, % mixed, PSNR, change SE, first, last, error, cross dB, local error, local dB, rank, D, G10, class"
    )
    for record in records.values():
        for key in ("draws", "initial", "targets", "images"):
            assert record[key] == ref[key]
        assert abs(record["points"][0]["psnr"] - ref["points"][0]["psnr"]) < 1e-5
        row = record["points"][-1]
        control = records[f"{record['teacher']}_0_{seed}"]["points"][-1]
        diff = np.subtract(row["per_image"], control["per_image"])
        print(
            record["teacher"],
            record["percent"],
            round(row["psnr"], 5),
            round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 5),
            *(
                round(row[k], 5)
                for k in (
                    "first",
                    "last",
                    "mse_kvae",
                    "cross_kvae",
                    "mse_0133",
                    "cross_0133",
                    "rank",
                    "native",
                    "ratio",
                    "accuracy",
                )
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=TEACHERS, default="kvae")
    parser.add_argument("--percent", type=int, choices=FRACTIONS, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.seed)
    else:
        pilot(args.teacher, args.percent, args.seed, args.smoke)


if __name__ == "__main__":
    main()
