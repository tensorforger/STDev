"""Measure the effect of origin, crop size and halo on independent opacity decoding."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT

sys.path.insert(0, str(Path(__file__).parent))
from codec import AlphaVAE, load_alpha

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "rgba"))
from robustness import CATEGORIES, corpus, pixels

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "opaque_zero" / "crop"


def changes(values: torch.Tensor, target: torch.Tensor, original: torch.Tensor) -> dict:
    """Compare [N,1,128,128] unit opacity with target and full-image reconstruction."""
    assert values.shape == target.shape == original.shape
    errors = (values - target).abs()
    drift = (values - original).abs()
    mask = torch.zeros_like(errors, dtype=torch.bool)
    mask[:, :, 8:-8, 8:-8] = True
    return dict(
        mae=float(errors.mean()),
        border=float(errors[~mask].mean()),
        interior=float(errors[mask].mean()),
        drift=float(drift.mean()),
        peak=float(drift.amax()),
        p99=float(drift.flatten().quantile(0.99)),
        p95_asset=float(drift.amax((1, 2, 3)).quantile(0.95)),
    )


def analyze(model: AlphaVAE, source: torch.Tensor, batch: int) -> dict:
    """Compare origin-aware and naively cropped codes using [N,1,256,256] held-out alpha."""
    cases = {}

    def append(label: str, x: torch.Tensor) -> None:
        """Cache predictions for a central [B,1,128,128] patch."""
        assert x.shape[-2:] == (128, 128)
        cases.setdefault(label, []).append(x)

    for x in source.split(batch):
        full = model.encode(x)
        base = model.decode(full)
        central = x[:, :, 64:192, 64:192]
        append("whole", base[:, :, 64:192, 64:192])
        append("fresh", model.decode(model.encode(central)))
        for halo in (0, 4, 8):
            low = 8 - halo
            high = 24 + halo
            region = (slice(None), slice(None), slice(None), slice(low, high), slice(low, high))
            cropped = full[region]
            inside = slice(8 * halo, 8 * halo + 128)
            direct = model.decode(cropped)
            append(f"delta_{halo}", direct[:, :, inside, inside])
            guarded = model.decode_region(full, 8, 8, 16, 16, halo)
            append(f"aligned_{halo}", guarded)
            if len(cases["whole"]) == 1:
                assert bool(
                    (model.decode_region(torch.zeros_like(full), 8, 8, 16, 16, halo) == 1).all()
                )
            source_mean = model.recover(full)[:, :, low:high, low:high]
            actual = model.legacy_decode(source_mean)
            corrected = model.correct(actual)
            append(f"raw_{halo}", corrected[:, :, inside, inside])
            anchor = model.prepare(len(x), 256, 256)
            white = anchor.white[:, :, low * 8 : high * 8, low * 8 : high * 8]
            centered = (1 - (white - actual) / white).clamp(0, 1)
            append(f"origin_{halo}", centered[:, :, inside, inside])
    truth = source[:, :, 64:192, 64:192]
    results = {key: torch.cat(rows) for key, rows in cases.items()}
    for key in ("delta_8", "raw_8", "origin_8"):
        torch.testing.assert_close(results["whole"], results[key], rtol=0, atol=0)
    return {key: changes(value, truth, results["whole"]) for key, value in results.items()}


@torch.inference_mode()
def measure(name: str, device: str, replicate: bool, smoke: bool) -> None:
    model = load_alpha(name, device, torch.bfloat16 if device == "cuda" else torch.float32)
    if replicate:
        model.replicate_edges()
    _, held, groups = corpus(False)
    ids = np.concatenate(
        [np.flatnonzero(groups == key)[: (2 if smoke else 32)] for key in CATEGORIES[:4]]
    )
    source = pixels(held[ids], device)[:, 3:]
    result = analyze(model, source, 4 if device == "cpu" else 16)
    for key, case in result.items():
        print(name, replicate, key, *(round(v, 6) for v in case.values()), flush=True)
    tag = f"{name}-{device}" + ("-replicate" if replicate else "") + ("-smoke" if smoke else "")
    OUT.mkdir(exist_ok=True, parents=True)
    record = dict(
        name=name,
        weights=model.weights,
        device=device,
        replicate=replicate,
        ids=ids.tolist(),
        values=result,
    )
    (OUT / f"{tag}.json").write_text(json.dumps(record, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--replicate", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(9 if args.device == "cpu" else 4)
    for name in args.names:
        measure(name, args.device, args.replicate, args.smoke)


if __name__ == "__main__":
    main()
