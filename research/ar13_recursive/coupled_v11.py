"""Coordinate two live translators and one universal student in a single differentiable update."""

from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import torch
from crops_v1 import translate
from data_v1 import Batch, Geometry, Stage, groups
from interface import Plan
from photos_v5 import PhotoInputs, include_photos
from rehearsal_v8 import Joint
from routes import Translation, checkpoint, export, initial_translator
from torch import Tensor
from torch.utils.checkpoint import checkpoint as recompute
from training_v1 import run

from stdev.training.ema import ModelEMA


class Together:
    """Maintain independent pinned queues and count every photo contributed to a common gradient."""

    def __init__(self, stages: list[Stage]) -> None:
        self.parts = stages
        self.size = replace(stages[0].size, batch=sum(s.size.batch for s in stages))
        if any(s.size.crop != self.size.crop or s.size.alpha for s in stages):
            raise ValueError("Use compatible opaque training crops")

    @property
    def counts(self) -> Counter:
        return Counter(
            {
                f"{label}_{key}": value
                for label, stage in enumerate(self.parts)
                for key, value in stage.counts.items()
            }
        )

    def load(self, destination: list[Batch] | None = None) -> list[Batch]:
        return [
            stage.load(None if destination is None else destination[i])
            for i, stage in enumerate(self.parts)
        ]

    def close(self) -> None:
        for stage in self.parts:
            stage.close()


def companion(plan: Plan, size: Geometry, settings: dict, seed: int, replay: bool) -> Stage:
    """Assign a different task to an independently drawn scene at the same output resolution."""
    mode = settings["tasks"][size.mode]
    if mode not in (("single", "recursive") if replay else ("translate", "single", "recursive")):
        raise ValueError(mode)
    side = {str(size.side): 1.0}
    options = {
        **settings,
        **settings.get(mode + "_options", {}),
        "modes": {mode: 1.0},
        "scales": side,
        "translation_scales": side,
    }
    other = replace(
        plan,
        source="ay" if replay else settings["source"],
        task="upscaler" if replay else "joint",
        batch=settings.get("batch", plan.batch),
        options=options,
    )
    pools = [pool for original in groups(other) for pool in include_photos(original, options)]
    return Stage(pools[0].size, pools, seed)


class CoupledInputs(PhotoInputs):
    """Alternate which translator sees the direct loss, with at least one enlarged input each step."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        for i, stage in enumerate(self.stages):
            peer = companion(plan, stage.size, plan.options["peer"], plan.seed + 2400 + i, False)
            parts = [stage, peer]
            if replay := plan.options.get("rehearsal"):
                parts.append(companion(plan, stage.size, replay, plan.seed + 4800 + i, True))
            if all(p.size.mode == "translate" for p in parts):
                raise ValueError("The shared upscaler needs at least one scene per update")
            self.stages[i] = Together(parts)
            self.sizes[i] = self.stages[i].size


class Coupled(Joint):
    """Average one set of image losses over live paths and optional stored translations."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        settings = self.options["peer"]
        key = settings["source"]
        calls = settings.get("calls", plan.calls)
        if key == plan.source and calls == plan.calls:
            raise ValueError("Expected two distinct translators")
        if settings.get("run") is None:
            path = initial_translator(key, calls)
        else:
            if settings["run"] >= plan.number:
                raise ValueError(settings["run"])
            path = checkpoint(settings["run"], "translator", settings.get("weights", "ema"))
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.peer = Translation(path, True)
        if self.peer.calls != calls or self.peer.rgba or self.translator.rgba:
            raise ValueError((key, calls))
        self.active["peer"] = self.peer
        self.model["peer"] = self.peer.model
        parameters = [p for p in self.peer.model.parameters() if p.requires_grad]
        self.optimizer.add_param_group({"params": parameters})
        self.parameters.extend(parameters)
        self.average = ModelEMA(self.model, decay=self.options.get("ema", 0.98), warmup_updates=12)

    def branch(self, batch: Batch, translator: Translation | None) -> Tensor:
        """Full native codes to raw localized [B,32 or 48,h,w] Ay latents, or replay pretranslated inputs."""
        size = batch.size
        codes = batch.codes.float()
        if translator is None:
            return self.upscaled(batch, codes, False)
        count = self.options.get("gradient_calls", 1)
        if size.mode == "translate":
            noise = self.noise(size.batch, 32, size.crop // 8, True)
            return translate(translator, codes, noise, batch.origins, count)
        noise = self.noise(size.batch, 32, size.side // size.factor // 8, True)
        source = self.ay.complete(translator(codes, noise, count))
        return self.upscaled(batch, source, True)

    def objective_terms(self, batch: list[Batch]) -> tuple[Tensor, ...]:
        """Concatenate aligned signed RGB [B,3,H,W] for one perceptual, pixel and distribution update."""
        operators = (self.translator, self.peer, None)
        examples = []
        for i, scene in enumerate(batch):
            raw = self.branch(scene, operators[i])
            if self.options.get("recompute_decode"):
                values = recompute(
                    self.paired, scene, raw, use_reentrant=False, preserve_rng_state=False
                )
            else:
                values = self.paired(scene, raw)
            examples.append(values)
        prediction = torch.cat([a for a, _, _ in examples])
        truth = torch.cat([b for _, b, _ in examples])
        penalty = sum(len(a) * cost for a, _, cost in examples) / len(prediction)
        feature, generator, hinge, moments, cosine = self.objective(prediction, truth)
        error = prediction - truth
        psnr = -10 * ((error.detach().square().mean() / 4).clamp_min(1e-12)).log10()
        return error.abs().mean(), feature, generator, hinge, moments, cosine, penalty, psnr

    def save(self, directory: Path, step: int, weights: str) -> None:
        """Expose both translators in the existing loader. Both names share the exact same U file."""
        for name, component in self.active.items():
            peer = name == "peer"
            part = "translator" if peer else name
            variant = "peer_" + weights if peer else weights
            model = self.average.ema_model[name] if weights == "ema" else component.model
            data = asdict(self.plan)
            if peer:
                settings = self.options["peer"]
                data["primary"] = (data["source"], data["calls"], data["translator"])
                data.update(
                    source=settings["source"], calls=self.peer.calls, translator=settings.get("run")
                )
            info = dict(plan=data, part=part, step=step, weights=variant)
            export(
                directory / f"{part}_{variant}.safetensors",
                component.path,
                model,
                component.stats,
                info,
            )
        linked = directory / f"upscaler_peer_{weights}.safetensors"
        linked.hardlink_to(directory / f"upscaler_{weights}.safetensors")


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Coupled, CoupledInputs)
