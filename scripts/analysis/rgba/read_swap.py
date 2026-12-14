"""Swap the RGB contribution from one layer at a time between held-out subjects."""

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(PHASE / "learnability"))
sys.path.insert(0, str(PHASE))
from robustness import corpus, pixels
from transparent import zones

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "read_swap"
SPANS = dict(encoder=(0, 5, 10, 15, 26), decoder=(0, 12, 19, 26, 34))


class Contributions:
    """Save additive projections once, before any changes to the alpha state."""

    def __init__(self, model: nn.Module, source: torch.Tensor) -> None:
        """Trace a straight [N,4,H,W] unit-range batch through a model with a frozen RGB path."""
        self.model = model
        self.module = model.alpha
        self.entries: dict[str, torch.Tensor] = {}
        self.signed = (source[:, 3:] * 2 - 1).to(next(model.parameters()).dtype)
        handles = []
        for phase, links in [
            ("encoder", self.module.encode_links),
            ("decoder", self.module.decode_links),
        ]:
            assert len(links) == SPANS[phase][-1]
            for i, link in enumerate(links):
                if link.projection is None:
                    continue
                handle = link.projection.register_forward_hook(
                    self.save(f"{phase}_{i:02}", link.scale)
                )
                handles.append(handle)
        try:
            self.codes = model.encode(source)
            self.original = model.decode(self.codes)[:, 3:].contiguous()
        finally:
            for handle in handles:
                handle.remove()
        assert self.entries and len(self.entries) == len(handles)
        actual = self.replay(set())
        torch.testing.assert_close(actual, self.original, atol=0, rtol=0)

    def save(
        self, key: str, scale: float
    ) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
        """Store the pointwise contribution on the same device as the alpha stream."""

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], value: torch.Tensor) -> None:
            """Scale projected [B,A,H,W] features exactly as in the original one-way read."""
            assert key not in self.entries
            self.entries[key] = value * scale

        return hook

    def groups(self) -> dict[str, set[str]]:
        """Build single-layer and larger grouped interventions, excluding inactive links."""
        result = {"all": set(self.entries)}
        for phase, spans in SPANS.items():
            whole = {k for k in self.entries if k.startswith(phase)}
            if whole:
                result[phase] = whole
            for level, (lo, hi) in enumerate(zip(spans[:-1], spans[1:], strict=True)):
                selected = {key for key in whole if lo <= int(key.split("_")[1]) < hi}
                if selected:
                    factor = 2 ** (level if phase == "encoder" else 3 - level)
                    result[f"{phase}_{factor}x"] = selected
        result.update({k: {k} for k in self.entries})
        return result

    def replay(self, swap: set[str]) -> torch.Tensor:
        """Recompute [B,1,H,W] raw unit-scale opacity with selected RGB contributions exchanged."""

        def read(x: torch.Tensor, phase: str, level: int) -> torch.Tensor:
            """Add the matching sequence of saved [B,A,H,W] tensors to the side state."""
            bounds = SPANS[phase]
            for i in range(bounds[level], bounds[level + 1]):
                key = f"{phase}_{i:02}"
                if key not in self.entries:
                    continue
                signal = self.entries[key]
                if key in swap:
                    signal = signal.roll(len(signal) // 2, 0)
                x = x + signal
            return x

        side = read(self.module.stem(self.signed), "encoder", 0)
        for level, layer in enumerate(self.module.down, 1):
            side = read(layer(side), "encoder", level)
        extra = self.module.to_code(side).chunk(2, dim=1)[0].float()
        if not swap:
            assert torch.equal(extra, self.codes[:, 32:, 0])
        extra = extra.to(next(self.model.parameters()).dtype)
        side = read(self.module.from_code(extra), "decoder", 0)
        for level, layer in enumerate(self.module.up, 1):
            side = read(layer(side), "decoder", level)
        raw = 1.0 + self.module.output(side).float()
        return (raw + 1) * 0.5


def scores(
    target: torch.Tensor, reference: torch.Tensor, output: torch.Tensor, edge: torch.Tensor
) -> torch.Tensor:
    """Continuous unit-range alpha [B,1,H,W] to drift, paired MAE change and edge change [B,3]."""
    score = output.clamp(0, 1)
    original = reference.clamp(0, 1)
    difference = (score - target).abs() - (original - target).abs()
    reduce = (1, 2, 3)
    return torch.stack(
        (
            (score - original).abs().mean(reduce),
            difference.mean(reduce),
            (difference * edge).sum(reduce) / edge.sum(reduce).clamp(min=1),
        ),
        dim=-1,
    )


@torch.inference_mode()
def measure(name: str, step: str, device: str, smoke: bool) -> None:
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    checkpoint = experiment.directory() / "checkpoints" / (step + ".pt")
    model = experiment.build().eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True))
    config = sys.modules[type(model).__module__]
    assert config.FROZEN and config.PREVIOUS == "0133" and model.separate
    with checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model.to(device=device, dtype=dtype, memory_format=torch.channels_last)
    _, held, labels = corpus(False)
    size = 8
    if smoke:
        held = held[:size, 64:192, 64:192]
        labels = labels[:size]
    rgba = pixels(held, device)
    final: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(rgba), size):
        batch = rgba[start : start + size]
        assert len(batch) == size and len(set(labels[start : start + size])) == 1
        target = batch[:, 3:]
        edge = zones(target)["edge"]
        tracer = Contributions(model, batch)
        for key, links in tracer.groups().items():
            y = tracer.replay(links)
            final.setdefault(key, []).append(scores(target, tracer.original, y, edge))
        del tracer
    result = dict(
        weights=digest, step=step, device=device, precision=str(dtype), measurements={}, batch=size
    )
    groups = {
        "native": np.isin(labels, ("text", "art", "cutout", "soft")),
        "photo": labels == "photo",
        "external": np.isin(labels, ("fur", "aim_transparent")),
    }
    for key, values in final.items():
        stats = torch.cat(values).cpu().numpy()
        assert np.isfinite(stats).all()
        entry = {}
        for label, idx in groups.items():
            if not idx.any():
                continue
            differences = stats[idx].reshape(-1, 2, size // 2, 3).mean(axis=1).reshape(-1, 3)
            mu = differences.mean(axis=0).tolist()
            se = (differences.std(axis=0, ddof=1) / np.sqrt(len(differences))).tolist()
            entry[label] = dict(
                drift=mu[0],
                change=mu[1],
                edge=mu[2],
                drift_se=se[0],
                change_se=se[1],
                edge_se=se[2],
                pairs=len(differences),
            )
        result["measurements"][key] = entry
        if key in ("all", "encoder", "decoder") or key.endswith("x"):
            print(
                name,
                step,
                key,
                *(round(entry["native"][k], 6) for k in ("drift", "change", "change_se", "edge")),
                flush=True,
            )
    for phase in ("encoder", "decoder"):
        layers = {
            k: v["native"]
            for k, v in result["measurements"].items()
            if k.startswith(phase + "_") and k[-1].isdigit()
        }
        if not layers:
            continue
        top = sorted(layers, key=lambda k: layers[k]["change"], reverse=True)
        print(
            name,
            phase,
            "largest MAE increases",
            [(k, round(layers[k]["change"], 6)) for k in top[:5]],
            flush=True,
        )
    suffix = "_smoke" if smoke else ""
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{name}_{step}_{device}{suffix}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--step", choices=("matched", "model"), default="model")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for name in args.models:
        measure(name, args.step, args.device, args.smoke)


if __name__ == "__main__":
    main()
