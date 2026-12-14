"""Keep lettering fixed and remove RGB clues to its location, one clue at a time."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
from compare import folder
from probe import vae_for
from strokes import counts, ratios
from transparent import AXIS, BATCH, background, data, to_device, zones

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "cues"


def extend(image: np.ndarray) -> np.ndarray:
    """[H,W,4] RGBA bytes with the closest visible RGB propagated through empty areas."""
    hidden = (image[..., 3] == 0).astype(np.uint8)
    if hidden.all() or not hidden.any():
        return image.copy()
    _, locations = cv2.distanceTransformWithLabels(
        hidden, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    table = np.zeros((locations.max() + 1, 3), dtype=np.uint8)
    table[locations[hidden == 0]] = image[hidden == 0, :3]
    result = image.copy()
    result[..., :3] = table[locations]
    assert np.array_equal(result[hidden == 0], image[hidden == 0])
    assert np.array_equal(result[..., 3], image[..., 3])
    return result


@torch.inference_mode()
def measure(name: str) -> dict:
    model, digest = vae_for(name)
    path = folder(name)
    settings = json.loads((path / "metrics.json").read_text())["settings"]
    if name != "ming":
        assert digest == settings["weights"]
    report = OUT / (name + ".json")
    if report.is_file():
        prior = json.loads(report.read_text())
        if prior["settings"] == settings and prior["weights"] == digest:
            return prior
    output = evaluate(model, path, settings, digest)
    report.write_text(json.dumps(output, indent=2, allow_nan=False))
    return output


@torch.inference_mode()
def evaluate(model: torch.nn.Module, path: Path, settings: dict, digest: str) -> dict:
    """Test a loaded RGBA model against its recorded roundtrip on the 384 fitted text views."""
    pixels, rows = data()
    axis = np.load(AXIS, mmap_mode="r")
    ids = 2 * np.flatnonzero([row["kind"] == "text" for row in rows])
    assert len(ids) == 384 and len(ids) % BATCH == 0
    original = pixels[ids]
    extended = np.stack([extend(r) for r in original])
    recorded = np.load(path / "roundtrips.npy", mmap_mode="r")[ids, ..., 3]
    source = to_device(original)
    render = torch.cat([background(keys, axis)[:, 3] for keys in np.split(ids, len(ids) // BATCH)])
    alpha = source[:, 3:]
    target = original[..., 3]
    edge = zones(alpha)["edge"]
    planes = dict(
        original=source,
        extend=to_device(extended),
        constant=torch.cat((torch.full_like(source[:, :3], 128 / 255), alpha), dim=1),
        photo=torch.cat((render, alpha), dim=1),
        opaque=torch.cat((source[:, :3], torch.ones_like(alpha)), dim=1),
    )
    output = dict(settings=settings, weights=digest, results={})
    baseline = None
    for case, rgba in planes.items():
        prediction = torch.cat(
            [model.decode(model.encode(x))[:, 3:].float() for x in rgba.split(BATCH)]
        )
        assert torch.isfinite(prediction).all()
        predicted = prediction.clamp(0, 1).mul(255).round()
        bytes_alpha = predicted[:, 0].byte().cpu().numpy()
        a = predicted / 255.0
        if case == "original":
            baseline = a
            output["mean_replay_delta"] = float(
                np.abs(bytes_alpha.astype(np.float32) - recorded).mean() / 255
            )
            assert output["mean_replay_delta"] < 0.0005
        if case == "opaque":
            error = 1 - a
            output["results"][case] = dict(
                leakage=error.mean().item(),
                worst=error.max().item(),
                under_letters=error[alpha >= 0.5].mean().item(),
                away=error[alpha == 0].mean().item(),
            )
            continue
        assert torch.equal(rgba[:, 3:], alpha)
        summary = ratios(
            np.sum([counts(x, y, 128) for x, y in zip(target, bytes_alpha, strict=True)], axis=0)
        )
        error = (a - alpha).abs()
        paired = (error - (baseline - alpha).abs()).mean((1, 2, 3))
        output["results"][case] = dict(
            mae=error.mean().item(),
            edge=error[edge].mean().item(),
            change=(a - baseline).abs().mean().item(),
            increase=paired.mean().item(),
            increase_se=(paired.std() / len(ids) ** 0.5).item(),
            **summary,
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    for name in args.names:
        report = measure(name)
        print(name, "replay delta", report["mean_replay_delta"], flush=True)
        for condition, summary in report["results"].items():
            print(
                name,
                condition,
                {k: round(v, 5) for k, v in summary.items() if isinstance(v, float)},
                flush=True,
            )


if __name__ == "__main__":
    main()
