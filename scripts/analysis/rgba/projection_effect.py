"""Evaluate the learned maps and the nonlinear residual with the adapted KVAE weights held fixed."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from grayscale import describe
from robustness import CATEGORIES, corpus, pixels

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "projection_effect"


def rms_change(values: torch.Tensor, baseline: torch.Tensor) -> dict:
    """Relative RMS difference in [N,C,h,w], overall and after centering each channel."""
    a, b = values.float(), baseline.float()
    dims = (0, 2, 3)
    d = a - b
    return dict(
        relative=float(d.norm() / b.norm()),
        centered=float(
            (d - d.mean(dims, keepdim=True)).norm() / (b - b.mean(dims, keepdim=True)).norm()
        ),
    )


@torch.inference_mode()
def measure(name: str, device: str, checkpoint: str, smoke: bool) -> None:
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(experiment).__module__]
    assert config.FROZEN and config.PROJECTION
    torch.manual_seed(config.SEED)
    reference = config.TransparentKVAE(pretrained=True).eval()
    baseline_compress = reference.alpha.encoder[1].mean
    baseline_expand = reference.alpha.decoder[0]
    del reference
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    for module in (baseline_compress, baseline_expand):
        module.to(device=device, dtype=dtype, memory_format=torch.channels_last)
    with (experiment.directory(False) / "checkpoints" / (checkpoint + ".pt")).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    model = experiment.load(checkpoint=checkpoint + ".pt", device=device, dtype=dtype)
    module = model.alpha
    reduce = module.encoder[1].mean
    expand = module.decoder[0]
    nonlinear = reduce.residual is not None
    assert (expand.residual is not None) == nonlinear
    _, examples, labels = corpus(smoke)
    target = pixels(examples, device)[:, 3:]
    source = (target * 2 - 1).to(dtype)
    native = np.isin(labels, CATEGORIES[:4])
    batch = 3 if device == "cpu" else 16
    cached = []

    def save_input(layer: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        """Capture a [B,32,h,w] input to the mean projection."""
        cached.append(args[0].contiguous(memory_format=torch.channels_last))

    handle = reduce.register_forward_pre_hook(save_input)
    means = torch.cat([module.encode(x)[0].to(dtype) for x in source.split(batch)])
    handle.remove()
    hidden = torch.cat(cached)
    assert hidden.shape[1] == 32

    def compute(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Apply one layer to [N,C,h,w] with the same batching as reference inference."""
        return torch.cat([layer(chunk) for chunk in x.split(batch)])

    def render(y: torch.Tensor) -> torch.Tensor:
        """[N,32,h,w] internal features to clipped unit opacity [N,1,8h,8w]."""
        raw = compute(module.decoder[1], y)
        gray = raw.float().mean(1, keepdim=True)
        if hasattr(config, "CURVE"):
            gray = config.to_alpha(gray)
        return (gray * 0.5 + 0.5).clamp(0, 1)

    restored = compute(expand, means)
    original = render(restored)
    expected = torch.cat([module.decode(z) for z in means.split(batch)])
    torch.testing.assert_close(original, (expected * 0.5 + 0.5).clamp(0, 1), rtol=0, atol=0)
    torch.testing.assert_close(means, compute(reduce, hidden), rtol=0, atol=0)
    cases = [
        ("trained", reduce, expand),
        ("both_reset", baseline_compress, baseline_expand),
        ("compress_reset", baseline_compress, expand),
        ("expand_reset", reduce, baseline_expand),
    ]
    if nonlinear:
        cases.extend(
            [
                ("linear", reduce.linear, expand.linear),
                ("compress_linear", reduce.linear, expand),
                ("expand_linear", reduce, expand.linear),
            ]
        )
    records = {}
    for key, encoder, decoder in cases:
        narrow = compute(encoder, hidden)
        lifted = compute(decoder, narrow)
        decoded = render(lifted)
        effect = (decoded - original).abs()
        stats = describe(target, decoded, labels)
        stats["narrow"] = rms_change(narrow, means)
        stats["expanded"] = rms_change(lifted, restored)
        stats["change"] = float(effect[native].mean())
        stats["zero_leak"] = float(decoded[native][target[native] == 0].mean() * 255)
        records[key] = stats
        print(
            name,
            key,
            *(
                round(value, 6)
                for value in (
                    stats["native"]["mae"],
                    stats["native"]["edge"],
                    stats["strokes"]["thin_dice"],
                    stats["zero_leak"],
                    stats["change"],
                    stats["narrow"]["centered"],
                    stats["expanded"]["centered"],
                )
            ),
            flush=True,
        )
    if not smoke:
        OUT.mkdir(exist_ok=True, parents=True)
        output = dict(
            name=name, weights=digest, checkpoint=checkpoint, dtype=str(dtype), cases=records
        )
        (OUT / f"{name}-{checkpoint}-{device}.json").write_text(
            json.dumps(output, indent=2, allow_nan=False)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--checkpoint", choices=("matched", "model"), default="model")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8 if args.device == "cpu" else 4)
    for name in args.names:
        measure(name, args.device, args.checkpoint, args.smoke)


if __name__ == "__main__":
    main()
