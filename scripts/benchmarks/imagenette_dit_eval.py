"""Evaluate matched RGB DiTs and their frozen decoders against held-out Imagenette."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision.utils import save_image

from stdev.benchmark.fid import REAL_STATE_NAMES, FIDEvaluator, FIDReference
from stdev.paths import DEV_DIRECTORY, MODELS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_imagenette import prepare
from imagenette_dit import (
    CACHE,
    MAX_CHANNELS,
    OUTPUT,
    SHARED,
    UPDATES,
    VAES,
    load_split,
    make_model,
    tokens,
    write_json,
)
from metrics import classify, kernel_average, nearest

STEPS = 24
BATCH = 64
FEATURES = CACHE / "inception.safetensors"
STATS = CACHE / "fid_val_3925.pt"


@torch.inference_mode()
def reference() -> None:
    """Inception reference and class centers from the exact images used to build the caches."""
    if FEATURES.exists() and STATS.exists():
        return
    data = prepare()
    metric = FrechetInceptionDistance(feature=2048).cuda()
    features = {}
    for split, (images, labels) in data.items():
        parts = []
        for batch in images.split(BATCH):
            pixels = batch.cuda().permute(0, 3, 1, 2).contiguous()
            parts.append(metric.inception(pixels).reshape(len(batch), 2048))
        features[split] = torch.cat(parts)
    train = functional.normalize(features["train"], dim=1)
    labels = data["train"][1].cuda()
    centers = functional.normalize(
        torch.stack([train[labels == i].mean(0) for i in range(10)]), dim=1
    )
    real = features["val"]
    real_labels = data["val"][1].cuda()
    stats = dict(
        real_features_sum=real.double().sum(0),
        real_features_cov_sum=real.double().T @ real.double(),
        real_features_num_samples=torch.tensor(len(real)),
    )
    assert set(stats) == set(REAL_STATE_NAMES)
    torch.save({k: v.cpu() for k, v in stats.items()}, STATS)
    save_file(dict(real=real, centers=centers, train=train), FEATURES)
    print("Real validation class accuracy", classify(real, real_labels, centers), flush=True)


def native(patches: torch.Tensor, side: int) -> torch.Tensor:
    """Restore [B,256,D] token sequences to [B,C,side,side] codes for the decoder."""
    grid = patches.transpose(1, 2).reshape(len(patches), -1, 16, 16)
    return functional.pixel_shuffle(grid, side // 16).contiguous()


@torch.inference_mode()
def generate(directory: Path, manifest: dict, smoke: bool) -> None:
    """Sample one set of EMA latents per unique encoder and check held-out flow errors."""
    record = json.loads((directory / "train.json").read_text())
    assert record["updates"] == (160 if smoke else UPDATES)
    checkpoint = load_file(directory / "ema.safetensors", device="cuda")
    center, scale = checkpoint.pop("center"), checkpoint.pop("scale")
    width = len(center)
    model = make_model(width).eval()
    model.load_state_dict(checkpoint)
    truth = torch.tensor(manifest["splits"]["val"]["labels"])
    order = torch.randperm(len(truth), generator=torch.Generator().manual_seed(710))
    labels = truth[order[:32] if smoke else order].cuda()
    generator = torch.Generator(device="cuda").manual_seed(810)
    generated = []
    with torch.autocast("cuda", torch.bfloat16):
        for target in labels.split(BATCH):
            state = torch.randn(len(target), 256, MAX_CHANNELS, device="cuda", generator=generator)[
                :, :, :width
            ]
            for step in range(STEPS, 0, -1):
                fraction = torch.full((len(target),), step / STEPS, device="cuda")
                state = state - model(state, fraction, target) / STEPS
            generated.append(state * scale + center)
    errors = {}
    for split in ("train", "val"):
        codes = load_split(record["encoder"], split, manifest)
        side = codes.shape[-1]
        classes = torch.tensor(manifest["splits"][split]["labels"])
        sampler = torch.Generator().manual_seed(192)
        selected = []
        for i in range(10):
            indices = torch.where(classes == i)[0]
            selected.append(
                indices[torch.randperm(len(indices), generator=sampler)[: 4 if smoke else 100]]
            )
        index = torch.cat(selected)
        target = classes[index].cuda()
        clean = ((tokens(codes[index.cuda()]) - center) / scale).bfloat16().float()
        generator = torch.Generator(device="cuda").manual_seed(411)
        noise = torch.randn(len(clean), 256, MAX_CHANNELS, device="cuda", generator=generator)[
            :, :, :width
        ]
        errors[split] = {}
        with torch.autocast("cuda", torch.bfloat16):
            for fraction in (0.2, 0.5, 0.8):
                state = clean.lerp(noise, fraction)
                prediction = torch.cat(
                    [
                        model(part, torch.full((len(part),), fraction, device="cuda"), category)
                        for part, category in zip(
                            state.split(BATCH), target.split(BATCH), strict=True
                        )
                    ]
                )
                errors[split][str(fraction)] = float((prediction - (noise - clean)).square().mean())
    latents = native(torch.cat(generated), side)
    assert latents.isfinite().all() and torch.equal(native(tokens(codes[:4]), side), codes[:4])
    save_file(dict(latents=latents, labels=labels), directory / "generated.safetensors")
    write_json(directory / "flow.json", dict(steps=STEPS, seed=810, velocity_mse=errors))


def decode(name: str, vae: torch.nn.Module, latents: torch.Tensor) -> torch.Tensor:
    """Normalized [B,C,H,W] to unclipped RGB FP32 [B,3,256,256] in [0,1] units."""
    codes = latents.unsqueeze(2)
    if not name.startswith("steppe_"):
        return vae.decode(codes)
    bundle = vae.rgba
    raw = codes * bundle.scale[:, :32] + bundle.center[:, :32]
    if bundle.preset == "teacher":
        return bundle.model.rgb.decode(raw)
    return bundle.decode_raw(bundle.with_opaque_alpha(raw))[:, :3]


class Evaluation:
    """Reuse the repository FID features for KID, class accuracy and nearest training cosine."""

    def __init__(self) -> None:
        self.fid = FIDEvaluator([FIDReference("fid", "", str(STATS))])
        data = load_file(FEATURES, device="cuda")
        self.real = data["real"]
        self.centers = data["centers"]
        self.train = data["train"]
        self.real_kernel = kernel_average(self.real, self.real, True)
        self.parts = []
        self.fid.metrics[None].inception.register_forward_hook(self.collect)

    def collect(self, layer: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        """Save [B,2048] Inception features from a batch of RGB bytes."""
        self.parts.append(output.reshape(-1, 2048))

    @torch.inference_mode()
    def score(
        self,
        name: str,
        vae: torch.nn.Module,
        codes: torch.Tensor,
        labels: torch.Tensor,
        directory: Path,
        tag: str,
    ) -> dict:
        """Score [N,C,H,W] cached codes and corresponding class IDs [N] in 0..9."""
        for index, batch in enumerate(codes.split(16)):
            pixels = decode(name, vae, batch)
            if not pixels.isfinite().all():
                raise ValueError(f"Nonfinite decoded pixels for {name}")
            if index == 0:
                save_image(pixels.clamp(0, 1), directory / f"{tag}.png", nrow=4)
            self.fid.update(pixels.contiguous())
        values = self.fid.compute()
        fake = torch.cat(self.parts)
        self.parts.clear()
        assert len(fake) == len(labels)
        save_file(dict(features=fake, labels=labels), directory / f"{tag}_features.safetensors")
        kid = (
            self.real_kernel
            + kernel_average(fake, fake, True)
            - 2 * kernel_average(fake, self.real)
        )
        similarity = nearest(fake, self.train)
        values.update(
            samples=len(fake),
            kid=float(kid),
            accuracy=classify(fake, labels, self.centers),
            nearest_cosine=float(similarity.mean()),
            above_09=float((similarity > 0.9).float().mean()),
        )
        return values


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    root = DEV_DIRECTORY / "imagenette_dit_smoke" if args.smoke else OUTPUT
    reference()
    manifest = json.loads((CACHE / "manifest.json").read_text())
    evaluator = Evaluation()
    target = torch.tensor(manifest["splits"]["val"]["labels"], device="cuda")
    rows = []
    for name, entry in VAES.items():
        encoder = SHARED.get(name, name)
        source = root / encoder
        if args.smoke and not (source / "train.json").exists():
            continue
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        result = directory / "metrics.json"
        if not result.exists() or args.smoke:
            if name == encoder and (args.smoke or not (source / "flow.json").exists()):
                generate(source, manifest, args.smoke)
            samples = load_file(source / "generated.safetensors", device="cuda")
            vae = entry.load().eval()
            validation = load_split(name, "val", manifest)
            if name != encoder:
                for split in ("train", "val"):
                    assert torch.equal(
                        load_split(name, split, manifest), load_split(encoder, split, manifest)
                    )
            count = len(samples["labels"])
            baseline = evaluator.score(
                name, vae, validation[:count], target[:count], directory, "roundtrip"
            )
            scores = evaluator.score(
                name, vae, samples["latents"], samples["labels"], directory, "generation"
            )
            row = dict(name=name, encoder=encoder, roundtrip=baseline, generation=scores)
            write_json(result, row)
            del vae, validation, samples
            torch.cuda.empty_cache()
        row = json.loads(result.read_text())
        print(row, flush=True)
        rows.append(row)
    write_json(
        root / "results.json", dict(results=sorted(rows, key=lambda r: r["generation"]["fid"]))
    )


if __name__ == "__main__":
    main()
