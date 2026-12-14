"""Identify the cost of diffusing a known, deterministic 16-channel opacity field."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parents[2] / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent.parent / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
import dit
from flow import LEARNING_RATE, STEPS, denoising, generate, noise_like, trunk_digest
from padded_training import (
    BASE,
    BATCH,
    EMA,
    UPDATES,
    PaddedRGB,
    Probe,
    model_for,
    prepare,
    write_json,
)
from probe import decode, evaluate_photos

DEV = DEV_DIRECTORY / "ar10_rgba"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba"
REF = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba" / "learnability" / "photo"
POLICIES = ("rgb", "full", "inert", "input", "light", "medium", "mask")
SAMPLERS = ("default", "analytic", "clamped")


class Controlled(Probe):
    """Match the original DiT stream, with changes only to padding noise and loss."""

    def __init__(
        self, examples: torch.Tensor, labels: torch.Tensor, seed: int, policy: str
    ) -> None:
        """CUDA bf16 [N,64,192] examples with zero padding and [N] classes."""
        assert examples.shape[-1] == BASE + 64 and not bool(examples[:, :, BASE:].count_nonzero())
        self.policy = policy
        selected = examples[:, :, :BASE].contiguous() if policy == "rgb" else examples
        super().__init__(selected, labels, seed)

    def step(self) -> torch.Tensor:
        """Return floating-point [7] loss, total gradient norm and five paired random draws."""
        if self.policy in ("full", "rgb"):
            return super().step()
        self.optimizer.zero_grad(set_to_none=True)
        index = torch.randint(len(self.examples), (BATCH,), device="cuda")
        clean = self.examples.index_select(0, index).float()
        classes = self.classes.index_select(0, index)
        noise, common = noise_like(BATCH, self.width, None, self.extended, self.tail)
        sigma = torch.randn(BATCH, device="cuda").sigmoid()
        if self.policy in ("inert", "mask"):
            noise[:, :, BASE:].zero_()
        state = clean.lerp(noise, sigma[:, None, None])
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            velocity = self.model(state, sigma, classes)
        error = (velocity - (noise - clean)).square()
        if self.policy in ("input", "mask"):
            loss = error[:, :, :BASE].mean()
        elif self.policy == "inert":
            loss = error.mean()
        else:
            factor = {"light": 0.01, "medium": 0.1}[self.policy]
            loss = (error[:, :, :BASE].mean() + factor * 0.5 * error[:, :, BASE:].mean()) / (
                1 + factor * 0.5
            )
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
                common[0, 0, 0],
                common[-1, -1, -1],
            )
        )


class SideRule(nn.Module):
    """Keep RGB prediction unchanged and choose how to supply the extra coordinates."""

    def __init__(self, model: nn.Module, rule: str) -> None:
        super().__init__()
        self.model = model
        self.rule = rule

    @property
    def patch(self) -> nn.Module:
        return self.model.patch

    def forward(
        self, state: torch.Tensor, sigma: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Noisy [B,64,192], sigma [B] in (0,1] and [B] classes to [B,64,192] velocity."""
        if self.rule == "clamped":
            state = state.clone()
            state[:, :, BASE:] = 0
        velocity = self.model(state, sigma, labels)
        if self.rule == "clamped":
            velocity[:, :, BASE:] = 0
        elif self.rule == "analytic":
            velocity[:, :, BASE:] = state[:, :, BASE:] / sigma[:, None, None]
        else:
            raise ValueError(self.rule)
        return velocity


def train(learner: Controlled, folder: Path, goals: list[int]) -> dict:
    """Save exponential moving averages at matched numbers of examples."""
    result = dict(
        initial=learner.weight_hash(),
        trunk=trunk_digest(learner.model),
        parameters=sum(p.numel() for p in learner.model.parameters()),
        batch=BATCH,
        ema=EMA,
        rate=LEARNING_RATE,
        points={},
    )
    torch.cuda.synchronize()
    start = time.monotonic()
    while learner.steps < max(goals):
        learner.advance(decay=1.0, warmup_steps=1000)
        steps = learner.steps
        if steps % 1024 == 0 or steps in goals:
            loss, norm = learner.metrics[:2].tolist()
            assert math.isfinite(loss + norm)
            elapsed = time.monotonic() - start
            print(
                learner.policy, steps, round(elapsed, 2), round(loss, 5), round(norm, 5), flush=True
            )
        if steps in goals:
            before = time.monotonic()
            filename = f"{steps}.pt"
            torch.save(learner.ema.state_dict(), folder / filename)
            if learner.policy in ("mask", "inert", "input"):
                model = learner.ema.ema_model
                assert not bool(model.output.weight[BASE:].count_nonzero())
                assert not bool(model.output.bias[BASE:].count_nonzero())
            result["points"][str(steps)] = dict(
                steps=steps,
                draw=learner.fingerprint(),
                seconds=elapsed,
                ema_file=filename,
                loss=loss,
            )
            write_json(folder / "training.json", result)
            torch.cuda.synchronize()
            start += time.monotonic() - before
    return result


@torch.no_grad()
def score(
    vae: PaddedRGB,
    data: dict,
    folder: Path,
    plots: Path,
    point: dict,
    policy: str,
    seed: int,
    mode: str,
    smoke: bool,
) -> dict:
    """Score identical RGB samples and common-noise denoising with optional side interventions."""
    channels = 32 if policy == "rgb" else 48
    source = model_for(4 * channels, seed)
    source.load_state_dict(
        torch.load(folder / point["ema_file"], map_location="cpu", weights_only=True)
    )
    source.eval().cuda()
    if policy in ("mask", "inert", "input"):
        assert not bool(source.output.weight[BASE:].count_nonzero())
    active = SideRule(source, mode) if mode != "default" else source
    permutation = torch.randperm(len(data["classes"]), generator=torch.Generator().manual_seed(710))
    classes = data["classes"][permutation.cuda()]
    predicted = generate(active, classes, seed=810)
    extra = float(predicted[:, 32:].square().mean().sqrt()) if channels > 32 else None
    if mode == "analytic":
        assert extra < 1e-6
    generated = predicted[:, :32] * data["scale"][:, :32] + data["center"][:, :32]
    rendered = decode(vae, generated, None)
    key = str(point["steps"]) + "-" + mode
    tag = folder.name + "-" + key
    measurements = evaluate_photos(
        rendered, classes, folder / (key + "_features.pt"), plots / (tag + ".png"), tag
    )
    losses = denoising(active, data["classes"], data["validation"][:, :, : 4 * channels], channels)
    if mode == "clamped" or policy == "input":
        for loss in losses.values():
            loss.pop("all", None)
            loss.pop("extra", None)
    measurements.update(
        denoising=losses,
        steps=STEPS,
        sampling_seed=810,
        final_side_rms=extra if mode != "clamped" else 0.0,
    )
    print(
        "scale",
        dit.WIDTH,
        policy,
        key,
        round(measurements["fid"], 5),
        round(measurements["kid"], 6),
        losses["0.5"],
        flush=True,
    )
    return measurements


def run(
    policy: str, width: int, seed: int, multiples: list[int], smoke: bool, replay: bool
) -> None:
    dit.WIDTH = width
    dit.HEADS = width // 64
    assert width % 64 == 0 and dit.DEPTH == 8
    unit = 128 if smoke else UPDATES
    goals = [unit * n for n in multiples]
    assert sorted(set(goals)) == goals and min(goals) > 0
    base = (DEV / "smoke_dit_padding" if smoke else OUT / "dit_padding") / str(seed)
    tag = f"w{width}-{policy}-" + "-".join(map(str, multiples))
    folder = base / tag
    folder.mkdir(exist_ok=True, parents=True)
    plots = folder / "plots" if smoke else DEV / "images" / "dit_padding" / str(seed)
    plots.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        policy=policy,
        width=width,
        heads=dit.HEADS,
        seed=seed,
        updates=goals,
        hff=None,
        posterior="mean",
        vae="0133",
        dtype="bf16",
        task="photo",
        smoke=smoke,
        replay=replay,
    )
    final = folder / "metrics.json"
    if final.exists() and not smoke:
        assert json.loads(final.read_text())["settings"] == metadata
        return
    vae = PaddedRGB(16).eval().requires_grad_(False)
    data, meta = prepare(vae, "photo", smoke, False)
    del data["raw_validation"]
    assert meta["constant"] == list(range(32, 48))
    record = dict(settings=metadata, data=meta, results={})
    ready = folder / "snapshots.json"
    if replay:
        assert policy == "full" and width == 384 and multiples == [1] and not smoke
        location = OUT / "padded_training" / str(seed) / "padded16-diffuse"
        original = json.loads((location / "metrics.json").read_text())
        for field in ("train_sha256", "test_sha256", "scale", "center"):
            assert original["data"][field] == meta[field]
        training = original["training"]
        point = training["points"]["matched"].copy()
        point["ema_file"] = str((location / point["ema_file"]).resolve())
        training["points"] = {str(UPDATES): point}
        record["training"] = training
    elif ready.exists() and not smoke:
        previous = json.loads(ready.read_text())
        assert previous["settings"] == metadata
        record["training"] = previous["training"]
    else:
        learner = Controlled(data.pop("training"), data.pop("labels"), seed, policy)
        record["training"] = train(learner, folder, goals)
        del learner
        write_json(ready, record)
    data.pop("training", None)
    data.pop("labels", None)
    torch.cuda.empty_cache()
    reference = REF / str(seed) / "full" / "metrics.json"
    if reference.is_file() and not smoke and UPDATES in goals:
        previous = json.loads(reference.read_text())
        if width == 384:
            assert previous["training"]["trunk"] == record["training"]["trunk"]
        assert (
            previous["training"]["points"]["matched"]["draw"]
            == record["training"]["points"][str(UPDATES)]["draw"]
        )
    for key, point in record["training"]["points"].items():
        modes = {
            "rgb": ["default"],
            "mask": ["clamped"],
            "inert": ["clamped"],
            "input": ["analytic", "clamped"],
        }.get(policy, ["default"])
        if replay:
            modes = list(SAMPLERS)
        results = {}
        for mode in modes:
            path = folder / (key + "-" + mode + ".json")
            if path.exists() and not smoke:
                item = json.loads(path.read_text())
                assert item["settings"] == metadata and item["point"] == point
                results[mode] = item["value"]
            else:
                value = score(vae, data, folder, plots, point, policy, seed, mode, smoke)
                write_json(path, dict(settings=metadata, point=point, value=value))
                results[mode] = value
        if replay:
            assert abs(results["default"]["fid"] - original["results"]["matched"]["fid"]) < 1e-4
        record["results"][key] = results
    write_json(final, record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("--width", type=int, choices=(384, 512, 576, 640, 768), default=384)
    parser.add_argument("--multiples", type=int, nargs="+", default=[1])
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.policy, args.width, args.seed, args.multiples, args.smoke, args.replay)


if __name__ == "__main__":
    main()
