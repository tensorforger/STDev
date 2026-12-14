"""Evaluate channel padding for RGB-only pretraining with ordinary or masked rectified flow."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch import nn

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
from codec import RGBVAE, padded_rgb

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
from flow import BASE, BATCH, EMA, SECONDS, UPDATES, Probe, model_for

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
from probe import evaluate, prepare, write_json


class PaddedRGB(nn.Module):
    """Reuse the frozen 0133 VAE for RGB-only examples without loading opacity weights."""

    separate = True

    def __init__(self, width: int) -> None:
        super().__init__()
        self.latent_channels = 32 + width
        self.rgb = RGBVAE().to("cuda", memory_format=torch.channels_last, dtype=torch.bfloat16)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Straight opaque [N,4,H,W] photos to [N,32+K,1,h,w] with literal zero padding."""
        return padded_rgb(self.rgb.encode(x[:, :3]), self.latent_channels - 32)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """[N,32+K,1,h,w] to straight unit-scale RGB and known opaque [N,4,H,W]."""
        color = self.rgb.decode(codes[:, :32])
        return torch.cat((color, torch.ones_like(color[:, :1])), dim=1)


class MaskedProbe(Probe):
    """Keep the wider matrices, apply noise and loss to RGB, and leave all extra rows inactive."""

    def __init__(
        self, examples: torch.Tensor, labels: torch.Tensor, seed: int, restore: bool
    ) -> None:
        """[N,64,4*(32+K)] bf16 examples with zero padding and [N] classes on CUDA."""
        reference = model_for(BASE, seed)
        assert not bool(examples[:, :, BASE:].count_nonzero())
        super().__init__(examples, labels, seed)
        with torch.no_grad():
            for network in (self.model, self.ema.ema_model):
                network.patch.weight[:, BASE:].zero_()
                if restore:
                    network.patch.weight[:, :BASE].copy_(reference.patch.weight)
                assert network.output.weight.count_nonzero() == 0
        self.verify()

    def verify(self) -> None:
        for network in (self.model, self.ema.ema_model):
            assert network.patch.weight[:, BASE:].count_nonzero() == 0
            assert network.output.weight[BASE:].count_nonzero() == 0
            assert network.output.bias[BASE:].count_nonzero() == 0

    def step(self) -> torch.Tensor:
        """Return FP32 [7] loss, norm and standard paired AR10 draw fingerprints."""
        self.optimizer.zero_grad(set_to_none=True)
        index = torch.randint(len(self.examples), (BATCH,), device="cuda")
        clean = self.examples.index_select(0, index)[:, :, :BASE].float()
        classes = self.classes.index_select(0, index)
        noise = torch.randn((BATCH, 64, BASE), device="cuda")
        sigma = torch.randn(BATCH, device="cuda").sigmoid()
        rgb = clean.lerp(noise, sigma[:, None, None])
        state = functional.pad(rgb, (0, self.width - BASE))
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            velocity = self.model(state, sigma, classes)
        loss = (velocity[:, :, :BASE] - (noise - clean)).square().mean()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(self.ema.ema_params, self.ema.model_params, 1 - EMA)
        return torch.stack(
            (
                loss.detach(),
                norm,
                index[0].float(),
                index[-1].float(),
                sigma[0],
                noise[0, 0, 0],
                noise[-1, -1, -1],
            )
        )


def fit(width: int, policy: str, seed: int, smoke: bool) -> None:
    vae = PaddedRGB(width).eval().requires_grad_(False)
    tag = f"padded{width}-{policy}"
    base = DEV_DIRECTORY / "ar10_rgba"
    root = (
        base / "smoke_padding" if smoke else ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "padded_training"
    )
    folder = root / str(seed) / tag
    folder.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        width=width,
        policy=policy,
        seed=seed,
        smoke=smoke,
        task="photo",
        rgb="0133",
        dtype="bf16",
        posterior="mean",
        hff=None,
    )
    file = folder / "metrics.json"
    if file.exists() and not smoke:
        assert json.loads(file.read_text())["settings"] == metadata
        return
    data, meta = prepare(vae, "photo", smoke, False)
    del data["raw_validation"]
    assert meta["constant"] == list(range(32, 32 + width))
    rgb = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba" / "learnability" / "photo" / str(seed) / "full"
    original = (
        json.loads((rgb / "metrics.json").read_text()) if (rgb / "metrics.json").exists() else None
    )
    samples = data.pop("training")
    classes = data.pop("labels")
    if policy == "diffuse":
        learner = Probe(samples, classes, seed)
    else:
        learner = MaskedProbe(samples, classes, seed, policy == "preserve")
    record = dict(settings=metadata, data=meta)
    record["training"] = learner.run(folder, smoke, UPDATES, SECONDS)
    if original is not None and not smoke:
        assert record["training"]["trunk"] == original["training"]["trunk"]
        assert (
            record["training"]["points"]["matched"]["draw"]
            == original["training"]["points"]["matched"]["draw"]
        )
    if isinstance(learner, MaskedProbe):
        learner.verify()
        data["scale"][:, 32:] = 0
    del learner, samples, classes
    torch.cuda.empty_cache()
    plots = folder / "plots" if smoke else base / "images" / "padding" / str(seed)
    plots.mkdir(exist_ok=True, parents=True)
    record["results"] = {}
    done = {}
    for key in ("matched", "timed"):
        path = folder / record["training"]["points"][key]["ema_file"]
        if path not in done:
            results = evaluate(
                data, meta, vae, "photo", folder, plots, tag, key, path, seed, smoke, None
            )
            if policy != "diffuse":
                for metric in results["denoising"].values():
                    metric.pop("extra", None)
                    metric.pop("all", None)
            done[path] = results
        record["results"][key] = done[path]
    write_json(file, record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int, choices=(4, 8, 12, 16, 32))
    parser.add_argument("policy", choices=("diffuse", "mask", "preserve"))
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        fit(args.width, args.policy, args.seed, args.smoke)


if __name__ == "__main__":
    main()
