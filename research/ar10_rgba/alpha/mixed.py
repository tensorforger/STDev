"""Train one class-conditional DiT on a 50/50 mix of RGB photos and transparent layers."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    DEV_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)
from stdev.training.ema import ModelEMA

sys.path.insert(0, str(Path(__file__).parent.parent / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from flow import (
    BASE,
    BATCH,
    EMA,
    SECONDS,
    STEPS,
    SUPPLEMENT,
    UPDATES,
    Probe,
    generate,
    model_for,
    noise_like,
)

sys.path.insert(0, str(Path(__file__).parent))
from generation import (
    DATASET,
    Separate,
    decode,
    encode,
    evaluate_layers,
    evaluation_reference,
    extract,
    identity,
    network,
    pack,
    source,
    write_json,
)
from padded_training import PaddedRGB
from probe import evaluate_photos, prepare
from scores import render_sheet

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "opaque_zero" / "mixed"
DEV = DEV_DIRECTORY / "ar10_rgba"
PHOTOS = 10
CLASSES = 15


def mixed_model(width: int, seed: int) -> nn.Module:
    """Retain the ten photo embeddings, then add five independently initialized layer classes."""
    model = model_for(width, seed)
    initial = model.classes
    classes = nn.Embedding(CLASSES, initial.embedding_dim)
    gen = torch.Generator().manual_seed(seed + 26180)
    with torch.no_grad():
        classes.weight[:PHOTOS].copy_(initial.weight[:PHOTOS])
        classes.weight[PHOTOS:].normal_(0.0, 0.02, generator=gen)
    model.classes = classes
    return model


@torch.no_grad()
def layer_data(vae: Separate, photos: dict, scale_mode: str, smoke: bool) -> tuple[dict, dict]:
    """Use the photo RGB statistics for both tasks and fit opacity scales from train layers only."""
    train_path = TRAINING_DATA_DIRECTORY / DATASET
    test_path = BENCHMARK_DATA_DIRECTORY / DATASET
    layers, labels = source(train_path, smoke)
    validation, classes = source(test_path, smoke)
    raw = encode(vae, layers, vae.latent_channels)
    center = photos["center"].clone()
    scale = photos["scale"].clone()
    assert center[:, 32:].count_nonzero() == 0
    values = raw[:, 32:]
    if scale_mode == "rms":
        scale[:, 32:] = values.square().mean((0, 2, 3), keepdim=True).sqrt()
    elif scale_mode == "std":
        scale[:, 32:] = values.std((0, 2, 3), keepdim=True)
    else:
        raise ValueError(scale_mode)
    assert bool((scale > 1e-6).all())
    del values
    tokens = pack((raw - center) / scale).bfloat16()
    del raw
    valid = encode(vae, validation, vae.latent_channels)
    record = dict(
        train=len(tokens),
        test=len(valid),
        train_sha256=identity(train_path / "manifest.json"),
        test_sha256=identity(test_path / "manifest.json"),
        center=center.flatten().tolist(),
        scale=scale.flatten().tolist(),
    )
    return dict(
        training=tokens,
        labels=labels,
        classes=classes,
        center=center,
        scale=scale,
        raw_validation=valid,
    ), record


class MixedProbe(Probe):
    """Use 96 examples of each task per update. Keep the two objectives equally weighted."""

    def __init__(self, photos: dict, layers: dict, masked: bool, seed: int) -> None:
        self.width = photos["training"].size(-1)
        self.masked = masked
        self.model = mixed_model(self.width, seed).cuda()
        self.ema = ModelEMA(self.model, decay=EMA, warmup_updates=0)
        self.rate = torch.zeros((), device="cuda")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.rate,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=True,
            capturable=True,
        )
        self.color = photos.pop("training")
        self.opacity = layers.pop("training")
        self.color_labels = photos.pop("labels")
        self.opacity_labels = layers.pop("labels") + PHOTOS
        assert BATCH % 2 == 0 and self.color.shape[1:] == self.opacity.shape[1:] == (64, self.width)
        assert not bool(self.color[:, :, BASE:].count_nonzero())
        self.steps = 0
        self.seconds = 0.0
        self.extended = torch.Generator(device="cuda").manual_seed(seed + 37)
        self.tail = (
            torch.Generator(device="cuda").manual_seed(seed + 73)
            if self.width > BASE + SUPPLEMENT
            else None
        )
        self.graph = torch.cuda.CUDAGraph()
        self.graph.register_generator_state(self.extended)
        if self.tail is not None:
            self.graph.register_generator_state(self.tail)
        torch.cuda.manual_seed(seed + 1)
        for _ in range(5):
            self.step()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.metrics = self.step()
        self.graph.replay()
        first = self.metrics[2:].clone()
        self.graph.replay()
        assert not torch.equal(self.metrics[2:], first)
        for state in self.optimizer.state.values():
            for value in state.values():
                value.zero_()
        assert all(
            torch.equal(x, y)
            for x, y in zip(self.ema.model_params, self.ema.ema_params, strict=True)
        )
        torch.cuda.synchronize()

    def step(self) -> torch.Tensor:
        """One paired CUDA update returning [9] FP32 metrics and common noise and example IDs."""
        self.optimizer.zero_grad(set_to_none=True)
        half = BATCH // 2
        a = torch.randint(len(self.color), (half,), device="cuda")
        b = torch.randint(len(self.opacity), (half,), device="cuda")
        clean = torch.cat((self.color.index_select(0, a), self.opacity.index_select(0, b))).float()
        classes = torch.cat(
            (self.color_labels.index_select(0, a), self.opacity_labels.index_select(0, b))
        )
        noise, common = noise_like(BATCH, self.width, None, self.extended, self.tail)
        sigma = torch.randn(BATCH, device="cuda").sigmoid()
        if self.masked:
            noise[:half, :, BASE:].zero_()
        state = clean.lerp(noise, sigma[:, None, None])
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            velocity = self.model(state, sigma, classes)
        error = (velocity - (noise - clean)).square()
        color = error[:half, :, :BASE].mean() if self.masked else error[:half].mean()
        loss = 0.5 * (color + error[half:].mean())
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(self.ema.ema_params, self.ema.model_params, 1 - EMA)
        return torch.stack(
            (
                loss.detach(),
                norm,
                a[0].float(),
                a[-1].float(),
                b[0].float(),
                b[-1].float(),
                sigma[0],
                common[0, 0, 0],
                common[-1, -1, -1],
            )
        )


class PhotoMask(nn.Module):
    """Keep alpha at zero throughout the trajectory when a photograph is requested."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    @property
    def patch(self) -> nn.Module:
        return self.model.patch

    def forward(
        self, state: torch.Tensor, sigma: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Noisy [B,64,4*C] tokens and [B] time and labels to the RGB velocity with inactive side."""
        masked = state.clone()
        masked[:, :, BASE:] = 0
        velocity = self.model(masked, sigma, labels)
        velocity[:, :, BASE:] = 0
        return velocity


@torch.no_grad()
def sampled(
    model: nn.Module,
    vae: Separate,
    data: dict,
    photo: bool,
    masked: bool,
    folder: Path,
    plots: Path,
    tag: str,
    key: str,
    smoke: bool,
) -> dict:
    """Evaluate native photo and layer distributions independently with the shared DiT."""
    permutation = torch.randperm(len(data["classes"]), generator=torch.Generator().manual_seed(710))
    labels = data["classes"][permutation.cuda()]
    classes = labels if photo else labels + PHOTOS
    active = PhotoMask(model) if masked and photo else model
    standardized = generate(active, classes, seed=810)
    if masked and photo:
        standardized[:, 32:] = 0
    generated = standardized * data["scale"] + data["center"]
    pixels = decode(vae, generated, None)
    task = "photo" if photo else "layers"
    if key == "matched":
        torch.save(
            dict(latents=generated.cpu(), labels=labels.cpu()), folder / (task + "-predictions.pt")
        )
    output = folder / (task + "-" + key + "-features.pt")
    sheet = plots / f"{tag}-{task}-{key}.png"
    if photo:
        if masked:
            assert bool((pixels[:, :, :, 3] == 255).all())
        scores = evaluate_photos(pixels, labels, output, sheet, tag)
    else:
        features = extract(pixels, labels, network("cuda"))
        torch.save(features, output)
        render_sheet(sheet, pixels, labels, "AR10   /   " + tag)
        if smoke:
            rgba, target = source(BENCHMARK_DATA_DIRECTORY / DATASET, True)
            reference = extract(torch.from_numpy(rgba), target, network("cuda"))
        else:
            reference = evaluation_reference(BENCHMARK_DATA_DIRECTORY / DATASET)
        scores = evaluate_layers(reference, features)
    scores.update(sampling_seed=810, steps=STEPS)
    print(
        tag,
        task,
        key,
        {
            k: round(scores[k], 6)
            for k in ("fid", "kid", "alpha_fid", "class_accuracy", "leakage")
            if k in scores
        },
        flush=True,
    )
    return scores


def measure(name: str, masked: bool, scale: str, seed: int, smoke: bool) -> None:
    vae = Separate(name, "white", False).eval().requires_grad_(False)
    policy = "masked" if masked else "joint"
    tag = f"{name}-{scale}-{policy}"
    folder = (DEV / "smoke_mixed" if smoke else OUT) / str(seed) / tag
    folder.mkdir(exist_ok=True, parents=True)
    settings = dict(
        name=name,
        weights=vae.alpha.weights,
        policy=policy,
        scale=scale,
        seed=seed,
        smoke=smoke,
        hff=None,
        posterior="mean",
        dtype="bf16",
    )
    final = folder / "metrics.json"
    if final.exists() and not smoke:
        assert json.loads(final.read_text())["settings"] == settings
        return
    padded = PaddedRGB(vae.alpha.latent_channels).eval().requires_grad_(False)
    photo, metadata = prepare(padded, "photo", smoke, False)
    del padded, photo["raw_validation"], photo["validation"]
    layers, layer_meta = layer_data(vae, photo, scale, smoke)
    del layers["raw_validation"]
    photo["scale"] = layers["scale"]
    assert torch.equal(photo["center"], layers["center"])
    record = dict(settings=settings, photos=metadata, layers=layer_meta)
    progress = folder / "snapshots.json"
    if progress.exists() and not smoke:
        saved = json.loads(progress.read_text())
        assert saved["settings"] == settings
        record["training"] = saved["training"]
    else:
        learner = MixedProbe(photo, layers, masked, seed)
        record["training"] = learner.run(folder, smoke, UPDATES * 2, SECONDS * 2)
        del learner
        write_json(progress, record)
    for group in (photo, layers):
        group.pop("training", None)
        group.pop("labels", None)
    torch.cuda.empty_cache()
    plots = folder / "plots" if smoke else DEV / "images" / "mixed" / str(seed)
    plots.mkdir(exist_ok=True, parents=True)
    record["results"] = {}
    evaluated = {}
    for key in ("matched", "timed"):
        point = record["training"]["points"][key]
        checkpoint = folder / point["ema_file"]
        if checkpoint not in evaluated:
            model = mixed_model(vae.latent_channels * 4, seed)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.eval().cuda()
            evaluated[checkpoint] = {
                task: sampled(
                    model, vae, group, task == "photo", masked, folder, plots, tag, key, smoke
                )
                for task, group in (("photo", photo), ("layers", layers))
            }
            if not masked and key == "matched":
                evaluated[checkpoint]["photo_fixed"] = sampled(
                    model, vae, photo, True, True, folder, plots, tag, "matched-fixed", smoke
                )
            del model
        record["results"][key] = evaluated[checkpoint]
    record["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    write_json(final, record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("policy", choices=("masked", "joint"))
    parser.add_argument("--scale", choices=("rms", "std"), default="rms")
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        measure(args.name, args.policy == "masked", args.scale, args.seed, args.smoke)


if __name__ == "__main__":
    main()
