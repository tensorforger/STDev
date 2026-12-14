"""Audit hidden RGB, code perturbations, branch dependence, and locality for AR10 candidates."""

import argparse
import hashlib
import json
import sys

import numpy as np
import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
    research_run_directory,
)

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from interface import TEST, TRAIN
from seams import gradient_profile
from transparent import AXIS, zones

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "response"
CATEGORIES = ("text", "art", "cutout", "soft", "fur", "aim_transparent", "photo")
LEVELS = (0.02, 0.1, 0.2, 0.5)


class RawMing(nn.Module):
    """Expose the reference's unstandardized posterior with the AR10 tensor convention."""

    separate = False
    latent_channels = 16

    def __init__(self, device: str) -> None:
        super().__init__()
        from stdev.vaes.ming_image_vae import MingImageVAE

        self.folder = MODELS_DIRECTORY / "Ming-Image-0.2-Design" / "vae"
        self.model = MingImageVAE(
            str(self.folder),
            device=device,
            dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        ).model

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed [B,4,H,W] RGBA to raw [B,16,H/8,W/8] FP32 means and log variances."""
        dist = self.model.encode(image.unsqueeze(2)).latent_dist
        return dist.mean[:, :, 0].float(), dist.logvar[:, :, 0].float()

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,16,1,h,w] codes to [B,4,8h,8w] FP32 output in unclamped [0,1] units."""
        image = self.model.decode(
            latents.to(next(self.model.parameters()).dtype), return_dict=False
        )[0]
        return (image[:, :, 0].float() + 1) * 0.5


def corpus(tiny: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A fixed stratified calibration pool, test cases and group labels, byte [N,256,256,4]."""
    rng = np.random.default_rng(815)
    calibration = np.load(TRAIN / "rgba.npy", mmap_mode="r")
    held = np.load(TEST / "rgba.npy", mmap_mode="r")
    rows = json.loads((TEST / "manifest.json").read_text())["assets"]
    names = np.array([row["kind"] for row in rows])
    sources = json.loads((TRAIN / "manifest.json").read_text())["assets"]
    train_names = np.array([row["kind"] for row in sources])
    arrays = []
    labels = []
    cases = 1 if tiny else 32
    for name in CATEGORIES[:-1]:
        subset = rng.choice(np.flatnonzero(names == name), cases, replace=False)
        arrays.append(held[subset, np.arange(cases) % 2])
        labels.extend([name] * cases)
    axis = np.load(AXIS, mmap_mode="r")
    opaque = np.full((cases, 256, 256, 4), 255, dtype=np.uint8)
    opaque[:, :, :, :3] = axis[rng.choice(len(axis), cases, replace=False), 384:640, 384:640]
    arrays.append(opaque)
    labels.extend(["photo"] * cases)
    size = 2 if tiny else 64
    selection = np.concatenate(
        [
            rng.choice(np.flatnonzero(train_names == key), size, replace=False)
            for key in ("text", "art", "cutout", "soft", "fur")
        ]
    )
    data = calibration[selection, rng.integers(4, size=len(selection))]
    return data, np.concatenate(arrays), np.asarray(labels)


def pixels(data: np.ndarray, device: str) -> torch.Tensor:
    """[B,H,W,4] uint8 straight RGBA to device FP32 [B,4,H,W] in [0,1]."""
    return torch.from_numpy(data).to(device).permute(0, 3, 1, 2).float() / 255.0


def posterior(
    model: nn.Module, data: torch.Tensor, batch: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """[B,4,H,W] straight RGBA in [0,1] to two raw FP32 [B,C,H/8,W/8] parameters."""
    pairs = [
        model.posterior(
            (chunk * 2 - 1)
            .to(next(model.parameters()).dtype)
            .contiguous(memory_format=torch.channels_last)
        )
        for chunk in data.split(batch)
    ]
    return torch.cat([x for x, _ in pairs]), torch.cat([v for _, v in pairs])


def render(model: nn.Module, codes: torch.Tensor, batch: int) -> torch.Tensor:
    """Raw [B,C,h,w] means or perturbed codes to clipped [B,4,8h,8w] FP32 RGBA in [0,1]."""
    images = torch.cat(
        [model.decode(values.unsqueeze(2)).float().clamp(0, 1) for values in codes.split(batch)]
    )
    assert images.isfinite().all()
    return images


def average(x: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Per-sample average of [B,C,H,W] errors over [B,1,H,W] regions or NaN on empty."""
    return (x.mean(1, keepdim=True) * bits).flatten(1).sum(1) / bits.flatten(1).sum(1)


def spatial(error: torch.Tensor) -> dict:
    """Pooled stride-8 gradient RMS ratios for a [B,C,H,W] float difference."""
    energies = gradient_profile(error, 8).mean(0)
    if energies.max() == 0:
        return dict(boundary=None, alternating=None, phases=[0.0] * 8)
    return dict(
        boundary=float((energies[0] / energies[1:].mean().clamp_min(1e-14)).sqrt()),
        alternating=float((energies[::2].mean() / energies[1::2].mean().clamp_min(1e-14)).sqrt()),
        phases=energies.sqrt().tolist(),
    )


def change(
    source: torch.Tensor, clean: torch.Tensor, altered: torch.Tensor, labels: np.ndarray
) -> dict:
    """Three straight RGBA [B,4,H,W] tensors in [0,1] to changes and residual reconstruction errors."""
    alpha = source[:, 3:]
    masks = zones(alpha)
    delta = altered - clean
    error = delta[:, 3:]
    residual = altered[:, 3:] - alpha
    rgb = delta[:, :3]
    premul = altered[:, :3] * altered[:, 3:] - clean[:, :3] * clean[:, 3:]
    composite = (premul.abs() + (premul - error).abs()) * 0.5
    near = torch.nn.functional.max_pool2d(masks["edge"].float(), 9, 1, 4) > 0
    fields = dict(
        near_area=near.float().mean((1, 2, 3)),
        near_change=average(error.abs(), near),
        far_change=average(error.abs(), ~near),
        far_empty_change=average(error.abs(), ~near & masks["empty"]),
        far_opaque_change=average(error.abs(), ~near & masks["opaque"]),
        near_energy=(error.square() * near).sum((1, 2, 3)) / error.square().sum((1, 2, 3)),
        alpha_change=error.abs().mean((1, 2, 3)),
        alpha_peak=error.abs().amax((1, 2, 3)),
        alpha_mae=residual.abs().mean((1, 2, 3)),
        edge_mae=average(residual.abs(), masks["edge"]),
        edge_change=average(error.abs(), masks["edge"]),
        empty_leak=average(altered[:, 3:], masks["empty"]),
        opaque_leak=average(1 - altered[:, 3:], masks["opaque"]),
        rgb_change=rgb.abs().mean((1, 2, 3)),
        visible_change=(rgb.abs() * alpha).mean((1, 2, 3)),
        composite_change=composite.mean((1, 2, 3)),
        fringe_change=average(composite, masks["edge"]),
    )
    matrix = torch.stack(list(fields.values()), dim=1).cpu().numpy()
    summary = {}
    groups = {key: np.where(labels == key)[0] for key in CATEGORIES}
    groups["native"] = np.flatnonzero(np.isin(labels, CATEGORIES[:4]))
    groups["nonphoto"] = np.flatnonzero(labels != "photo")
    for group, ids in groups.items():
        subset = matrix[ids]
        values = {
            key: float(np.nanmean(column))
            for key, column in zip(fields, subset.T, strict=True)
            if np.isfinite(column).any()
        }
        values["alpha_max"] = float(subset[:, list(fields).index("alpha_peak")].max())
        summary[group] = values
    native = groups["native"]
    summary["grid"] = {
        "alpha": spatial(error[native]),
        "premul": spatial(premul[native]),
        "photo_rgb": spatial(rgb[groups["photo"]]),
    }
    return summary


def constant_planes(model: nn.Module, batch: int, device: str, tiny: bool) -> dict:
    """Check opacity calibration and hidden-color shortcuts at eight fixed levels."""
    levels = (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0)
    size = 64 if tiny else 256
    foreground = (
        torch.tensor([0.0, 128 / 255, 1.0], device=device)
        .view(-1, 1, 1, 1)
        .expand(-1, 3, size, size)
    )
    rng = torch.Generator(device=device).manual_seed(4158)
    foreground = torch.cat(
        [foreground, torch.rand((1, 3, size, size), generator=rng, device=device)]
    )
    images = torch.cat(
        [torch.cat([foreground, torch.full_like(foreground[:, :1], a)], 1) for a in levels]
    )
    means, _ = posterior(model, images, batch)
    alpha = render(model, means, batch)[:, 3:].reshape(len(levels), 4, size, size)
    rounded = (alpha * 255).round() / 255
    return {
        str(a): dict(
            mean=alpha[i].mean((1, 2)).tolist(),
            mae=(alpha[i] - a).abs().mean((1, 2)).tolist(),
            maximum=(alpha[i] - a).abs().amax((1, 2)).tolist(),
            roundtrip_wrong=(rounded[i] != (round(a * 255) / 255)).float().mean((1, 2)).tolist(),
        )
        for i, a in enumerate(levels)
    }


def locality(model: nn.Module, device: str) -> dict:
    """Perturb all values outside a 256-pixel context without changing tensor shapes."""
    rng = torch.Generator(device=device).manual_seed(274)
    samples = torch.rand((1, 4, 896, 960), generator=rng, device=device)
    regions = (slice(64, 832), slice(64, 832))
    center = (slice(320, 576), slice(320, 576))
    codes = (slice(8, 104), slice(8, 104))
    target = (slice(40, 72), slice(40, 72))
    isolated = torch.zeros_like(samples)
    isolated[..., regions[0], regions[1]] = samples[..., regions[0], regions[1]]
    means, logvar = posterior(model, samples, 1)
    alt, variance = posterior(model, isolated, 1)
    diff = torch.cat([alt - means, variance - logvar], dim=1)[..., target[0], target[1]]
    modified = torch.zeros_like(means)
    modified[..., codes[0], codes[1]] = means[..., codes[0], codes[1]]
    whole = model.decode(means.unsqueeze(2))[..., center[0], center[1]]
    changed = model.decode(modified.unsqueeze(2))[..., center[0], center[1]]
    error = (changed - whole).abs()
    cropped = samples[..., regions[0], regions[1]]
    partial = posterior(model, cropped, 1)[0][..., 32:64, 32:64]
    decoded = model.decode(means[..., codes[0], codes[1]].unsqueeze(2))[..., 256:512, 256:512]
    if not isinstance(model, RawMing):
        assert not diff.count_nonzero() and not error.count_nonzero()
    return dict(
        input_size=list(samples.shape[-2:]),
        context=256,
        encoder_max=float(diff.abs().max()),
        decoder_max=float(error.max()),
        crop_encode_rms=float((partial - means[..., target[0], target[1]]).square().mean().sqrt()),
        crop_decode_rms=float((decoded - whole).square().mean().sqrt()),
    )


def difference(first: torch.Tensor, second: torch.Tensor, scale: torch.Tensor) -> dict:
    """RMS motion of [B,C,H,W] codes in units of [1,C,1,1] calibration deviations."""
    delta = (first - second) / scale.clamp_min(1e-6)
    return dict(
        first32=float(delta[:, :32].square().mean().sqrt()),
        extra=float(delta[:, 32:].square().mean().sqrt()) if delta.size(1) > 32 else None,
    )


@torch.inference_mode()
def measure(name: str, device: str, tiny: bool, smoke: bool) -> None:
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    if name == "ming":
        model = RawMing(device).eval()
        file = model.folder / "diffusion_pytorch_model.safetensors"
    elif name == "full":
        from benchmark import ColorOnly

        model = (
            ColorOnly(True).to(device=device, dtype=dtype, memory_format=torch.channels_last).eval()
        )
        model.separate = False
        file = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
    else:
        experiment = load_run(PHASE / "runs" / f"run_{name}.py")
        model = experiment.load(smoke, device=device, dtype=dtype)
        file = experiment.directory(smoke) / "checkpoints" / "model.pt"
    with file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    training, held, labels = corpus(tiny)
    if tiny:
        training = training[:, :64, :64].copy()
        held = held[:, :64, :64].copy()
    batch = 8 if device == "cuda" else 4
    calibration, variance = posterior(model, pixels(training, device), batch)
    scale, center = torch.std_mean(calibration, (0, 2, 3), keepdim=True)
    kl = 0.5 * (calibration.square() + variance.exp() - variance - 1).mean((0, 2, 3))
    record = dict(
        name=name,
        separate=model.separate,
        device=device,
        weights=digest,
        tiny=tiny,
        smoke=smoke,
        count=len(labels),
        calibration=len(training),
        kl=kl.tolist(),
        scale=scale.flatten().tolist(),
        center=center.flatten().tolist(),
    )
    source = pixels(held, device)
    mean, variance = posterior(model, source, batch)
    clean = render(model, mean, batch)
    mask = zones(source[:, 3:])["edge"]
    complexity = mask.float().mean((1, 2, 3)).cpu().numpy()
    examples = []
    for group in CATEGORIES:
        ids = np.flatnonzero(labels == group)
        examples.append(int(ids[complexity[ids].argmax()]))
    record["examples"] = examples

    def select(images: torch.Tensor) -> np.ndarray:
        """Gather fixed examples from [B,4,H,W] in [0,1] as unrounded host FP16 [K,H,W,4]."""
        return images[examples].permute(0, 2, 3, 1).half().cpu().numpy()

    snapshots = {"source": select(source), "clean": select(clean)}
    results = {"clean": change(source, source, clean, labels)}
    rng = torch.Generator().manual_seed(765)
    noise = torch.randn((len(labels), 48, *mean.shape[-2:]), generator=rng).to(device)[
        :, : mean.size(1)
    ]
    if mean.size(1) > 48:
        tail = torch.Generator().manual_seed(798)
        additional = torch.randn((len(labels), 16, *mean.shape[-2:]), generator=tail).to(device)
        assert mean.size(1) <= 64
        noise = torch.cat((noise, additional[:, : mean.size(1) - 48]), 1)
    assert noise.shape == mean.shape
    perturbed = render(model, mean + noise * (0.5 * variance).exp(), batch)
    snapshots["posterior"] = select(perturbed)
    results["posterior"] = change(source, clean, perturbed, labels)
    for fraction in LEVELS:
        perturbation = noise * scale * fraction
        perturbed = render(model, mean + perturbation, batch)
        snapshots[f"noise_{int(fraction * 100)}"] = select(perturbed)
        results[f"noise_{int(fraction * 100)}"] = change(source, clean, perturbed, labels)
        if fraction == 0.1 and mean.size(1) > 32:
            for label, region in [("rgb", slice(0, 32)), ("extra", slice(32, None))]:
                selected = mean.clone()
                selected[:, region] += perturbation[:, region]
                results[label + "_10"] = change(
                    source, clean, render(model, selected, batch), labels
                )
    hidden = source[:, 3:] == 0
    for mode, value in [
        ("black", 0.0),
        ("white", 1.0),
        ("random", torch.rand(source[:, :3].shape, generator=rng).to(device)),
    ]:
        changed = source.clone()
        changed[:, :3] = torch.where(hidden, value, source[:, :3])
        codes, _ = posterior(model, changed, batch)
        altered = render(model, codes, batch)
        if mode == "random":
            snapshots["hidden_random"] = select(altered)
        results["hidden_" + mode] = change(source, clean, altered, labels)
    changed = source.clone()
    changed[:, 3:] = 1.0
    opaque, _ = posterior(model, changed, batch)
    changed = source.clone()
    changed[:, :3] = 1 - source[:, :3]
    inverted, _ = posterior(model, changed, batch)
    record["encoder"] = dict(
        alpha_changed=difference(mean, opaque, scale), rgb_changed=difference(mean, inverted, scale)
    )
    if model.separate:
        swapped_rgb = torch.cat([inverted[:, :32], mean[:, 32:]], 1)
        swapped_alpha = torch.cat([mean[:, :32], opaque[:, 32:]], 1)
        other_rgb = render(model, swapped_rgb, batch)
        other_alpha = render(model, swapped_alpha, batch)
        record["decoder"] = dict(
            rgb_to_alpha=float((other_rgb[:, 3:] - clean[:, 3:]).abs().mean()),
            alpha_to_rgb=float((other_alpha[:, :3] - clean[:, :3]).abs().mean()),
        )
    record["planes"] = constant_planes(model, batch, device, tiny)
    if not tiny:
        record["locality"] = locality(model, device)
    record["metrics"] = results
    target = OUT / ("test" if tiny or smoke else "full")
    target.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(target / (name + ".npz"), **snapshots)
    (target / (name + ".json")).write_text(json.dumps(record, indent=2, allow_nan=False))
    print(
        name,
        record["encoder"],
        record.get("decoder"),
        {key: round(value["native"]["alpha_change"], 6) for key, value in results.items()},
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for name in args.names:
        measure(name, args.device, args.tiny, args.smoke)


if __name__ == "__main__":
    main()
