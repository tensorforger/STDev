"""Measure the short-run effects of relaxing an existing KVAE target in the trained scratch WiT."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, research_run_directory

sys.path.insert(0, str(Path(__file__).parent))
from scratch_alignment import model_for, source
from subspace_pilot import (
    BATCH,
    DESTINATION,
    INPUTS,
    N_TEST,
    STEPS,
    TRAIN,
    VALIDATION,
    classify,
    evaluate,
    pooled,
    sample,
    write_json,
)

if TYPE_CHECKING:
    from late_phase import PhaseTrial

BASE = "0131"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "late_alignment"
MODES = ("raw", "weak", "none", "last", "complement", "decoder", "texture")


def projection(mode: str) -> torch.Tensor:
    """Get the symmetric [32,32] multiplier on posterior error in raw KVAE coordinates."""
    last = torch.load(DESTINATION, map_location="cpu", weights_only=True)["pixels"][:, 16:].double()
    basis = torch.linalg.qr(last, mode="reduced").Q
    identity = torch.eye(32, dtype=torch.float64)
    keep = basis @ basis.T
    other = identity - keep
    torch.testing.assert_close(keep @ last, last)
    torch.testing.assert_close(keep @ other, torch.zeros_like(keep))
    masks = {"last": keep, "complement": other, "raw": identity, "weak": identity * 0.2**0.5}
    return masks.get(mode, torch.zeros_like(identity)).float()


@torch.inference_mode()
def classify_codes(model: torch.nn.Module) -> dict:
    """Fit the balanced Imagenette channel mean and deviation readout on fixed image rows."""
    a, left, _ = sample(TRAIN, 128)
    b, right, _ = sample(VALIDATION, 96)
    codes = [
        pooled(model.posterior(batch.contiguous(memory_format=torch.channels_last))[0])
        for batch in torch.cat([a, b]).split(8)
    ]
    return classify(torch.cat(codes), torch.cat([left, right]), len(a))


@torch.inference_mode()
def quality(model: torch.nn.Module, cache: dict, perceptual: _LPIPS, metrics: tuple) -> dict:
    """Report mean-code quality on the same 192 held-out pilot crops with and without texture terms."""
    images = cache["images"][-N_TEST:]
    result = evaluate(model, images, cache["white"][-N_TEST:])
    scores, distances, teacher = [], [], []
    for index, batch in enumerate(images.split(4)):
        means = model.posterior(batch)[0]
        target = cache["raw"][STEPS + 4 * index : STEPS + 4 * (index + 1)]
        teacher.append((target - means).square().mean())
        decoded = model.reconstruct(means)
        scores.append(
            -10 * (((decoded.clamp(-1, 1) - batch) * 0.5).square().mean((1, 2, 3))).log10()
        )
        distances.append(torch.stack([metric(perceptual, decoded, batch) for metric in metrics]))
    psnr = torch.cat(scores)
    assert abs(float(psnr.mean()) - result["psnr"]) < 1e-4
    mild, strong = torch.stack(distances).mean(0)
    gram = (strong - mild) / 1.8
    lpips = mild - 0.6 * gram
    assert min(lpips, gram) > 0
    return dict(
        **result,
        lpips=lpips.item(),
        gram=gram.item(),
        per_image=psnr.tolist(),
        teacher=torch.stack(teacher).mean().item(),
    )


def pilot(mode: str, seed: int, smoke: bool, phase: "PhaseTrial | None" = None) -> None:
    start = time.monotonic()
    torch.manual_seed(seed)
    cache = torch.load(INPUTS, map_location="cpu", weights_only=True, mmap=True)
    pixels = cache["images"].contiguous(memory_format=torch.channels_last)
    model = model_for(BASE, "cpu")
    frozen = mode in ("decoder", "texture")
    if frozen:
        model.encoder.requires_grad_(False)
    metrics = (source(BASE).distance_vgg, source("0115").distance_vgg)
    objective = metrics[mode == "texture" or (phase is not None and phase.strong_texture)]
    mask = projection(mode)
    perceptual = (
        _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    )
    trainable = [item for item in model.parameters() if item.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    generator = torch.Generator().manual_seed(seed + 5000)
    order = np.random.default_rng(seed + 5300).permutation(STEPS)
    points = []
    draws = hashlib.sha256()
    total = 2 if smoke else STEPS
    for step in range(total + 1):
        if step in (0, total // 2, total):
            point = quality(model, cache, perceptual, metrics) if not smoke else {}
            if step == total and not smoke:
                point.update(classify_codes(model))
            if phase is not None and step == total and not smoke:
                point.update(phase.evaluate(model, cache))
            point.update(step=step, seconds=time.monotonic() - start)
            points.append(point)
            print(
                mode,
                {k: round(v, 5) for k, v in point.items() if isinstance(v, (int, float))},
                flush=True,
            )
        if step == total:
            break
        optimizer.zero_grad(set_to_none=True)
        warmup = min(1.0, (step + 1) / 80)
        decay = min(1.0, max(0.01, 2 * (1 - step / STEPS)))
        optimizer.param_groups[0]["lr"] = 3e-5 * warmup * decay
        example = int(order[step])
        image = pixels[BATCH * example : BATCH * (example + 1)]
        mean, logvar = model.posterior(image)
        noise = torch.randn(mean.shape, generator=generator)
        draws.update(noise.numpy())
        latents = mean + noise * (logvar * 0.5).exp()
        output = model.reconstruct(latents)
        kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean()
        error = (mean[0] - cache["raw"][example]).movedim(0, -1)
        anchor = (error @ mask).square().mean()
        loss = (
            (output - image).abs().mean()
            + 0.25 * objective(perceptual, output, image)
            + 1e-4 * kl
            + 0.1 * anchor
        )
        if phase is not None:
            phase.update(model, latents, output)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1, error_if_nonfinite=True)
        if not step:
            assert all(p.grad is not None and p.grad.abs().max().item() > 0 for p in trainable)
            assert all((p.grad is None) == frozen for p in model.encoder.parameters())
        optimizer.step()
    if smoke:
        return
    path = research_run_directory("ar09_vae", "run_" + BASE) / "checkpoints" / "model.pt"
    with path.open("rb") as stream:
        weights = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        name=BASE,
        weights=weights,
        mode=mode,
        seed=seed,
        points=points,
        samples=cache["signature"],
        draws=draws.hexdigest(),
        order=hashlib.sha256(order.tobytes()).hexdigest(),
    )
    if phase is not None:
        phase.record(result, model)
    else:
        write_json(OUTPUT / f"{mode}_{seed}.json", result)


def report(modes: list[str], seed: int) -> None:
    rows = [json.loads((OUTPUT / f"{mode}_{seed}.json").read_text()) for mode in modes]
    assert all(len({r[key] for r in rows}) == 1 for key in ("draws", "samples", "order", "weights"))
    before = rows[0]["points"][0]
    print("mode PSNR delta SE LPIPS Gram teacher_MSE first16 last16 accuracy")
    for record in rows:
        first, _, last = record["points"]
        assert abs(first["psnr"] - before["psnr"]) < 1e-5
        errors = np.subtract(last["per_image"], before["per_image"])
        print(
            record["mode"],
            *(
                round(v, 5)
                for v in [
                    last["psnr"],
                    errors.mean(),
                    errors.std(ddof=1) / len(errors) ** 0.5,
                    *(last[k] for k in ("lpips", "gram", "teacher", "first", "last", "accuracy")),
                ]
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="+", choices=MODES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        report(args.modes, args.seed)
    else:
        for mode in args.modes:
            pilot(mode, args.seed, args.smoke)


if __name__ == "__main__":
    main()
