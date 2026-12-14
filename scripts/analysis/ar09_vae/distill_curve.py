"""Compare decoder snapshots at fixed updates or time on paired image centers and new DiT outputs."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, DIT, EXPERIMENT, ROOT
from distill_summary import generation, steppe
from protocol import SUITE
from response_controls import digest, directory, signature, write_json
from response_swap import lowpass
from steppe_codes import codes

N = 32
DEST = ROOT / "curves"


def examples() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Get FP32 raw codes [32,32,48,48] or [256,32,16,16] and corresponding RGB bytes."""
    high, _ = EXPERIMENT.maps(True)
    outputs = codes(EXPERIMENT)
    dit = torch.load(DIT, map_location="cpu", weights_only=True, mmap=True)
    records = {"photo": torch.from_numpy(high[:N]), "steppe": outputs[:N]}
    latents = {k: v[:, :, 40:88, 40:88].contiguous() for k, v in records.items()}
    latents["dit"] = dit["codes"][:256].clone()
    truth = np.load(SUITE.statistics_directory / "rgb.npy", mmap_mode="c")
    targets = {"truth": torch.from_numpy(truth[:N, 384:640, 384:640])}
    for key, source in (("photo", directory(BASE) / "benchmark"), ("steppe", steppe(BASE))):
        selection = []
        for i in range(N):
            with Image.open(source / "images" / f"{i:04d}.png") as image:
                assert image.size == (1024, 1024)
                selection.append(np.array(image.convert("RGB").crop((384, 384, 640, 640))))
        targets[key] = torch.from_numpy(np.stack(selection))
    targets["dit"] = torch.from_numpy(
        np.load(generation(BASE) / "samples.npy", mmap_mode="c")[:256]
    )
    return latents, {k: v.permute(0, 3, 1, 2).float() for k, v in targets.items()}


def load(name: str, stage: str) -> torch.nn.Module:
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
    model = run.build()
    folder = directory(name) / "checkpoints"
    state = torch.load(folder / (stage + ".pt"), weights_only=True, map_location="cpu", mmap=True)
    if stage.startswith("update_"):
        encoder = torch.load(
            directory(BASE) / "checkpoints" / "model.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        state.update({key: v for key, v in encoder.items() if key.startswith("encoder.")})
    assert (
        signature(state, "encoder.")
        == "d21c4d789680c88065d54e020806bd723a89a584efb65184ac4129cd0f47407b"
    )
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(memory_format=torch.channels_last)


def rms(delta: torch.Tensor) -> float:
    """Return one RMS across an FP32 [N,3,H,W] signal in byte units."""
    return float(delta.square().mean().sqrt())


@torch.inference_mode()
def measure(
    name: str, stage: str, inputs: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]
) -> None:
    """Compare RGB on first 32 Axis cores and first 256 fixed 128² DiT generations in CPU FP32."""
    start = time.monotonic()
    model = load(name, stage)
    outputs = {}
    per_image = {}
    for mode, codes_in in inputs.items():
        parts = []
        for batch in codes_in.split(2 if mode != "dit" else 16):
            raw = batch.contiguous(memory_format=torch.channels_last)
            image = model.decode(raw.unsqueeze(2)).float().clamp(0, 1).mul(255)
            parts.append(image if mode == "dit" else image[:, :, 64:-64, 64:-64])
        outputs[mode] = torch.cat(parts)
        assert outputs[mode].shape == targets[mode].shape
        per_image[mode] = dict(rmse=rms(outputs[mode] - targets[mode]))
    mse = (outputs["photo"] - targets["truth"]).square().mean((1, 2, 3))
    psnr = 10 * torch.log10(255**2 / mse)
    delta = outputs["steppe"] - outputs["photo"] - (targets["steppe"] - targets["photo"])
    filtered = delta - lowpass(delta)
    gen = outputs["dit"] - targets["dit"]
    metrics = dict(
        photo_db=float(psnr.mean()),
        clean_rmse=per_image["photo"]["rmse"],
        steppe_rmse=per_image["steppe"]["rmse"],
        response=rms(delta),
        fine_response=rms(filtered),
        dit_rmse=rms(gen),
        dit_fine=rms(gen - lowpass(gen)),
    )
    assert all(np.isfinite(list(metrics.values())))
    path = directory(name) / "checkpoints" / (stage + ".pt")
    write_json(
        DEST / f"{name}_{stage}.json",
        dict(
            name=name,
            stage=stage,
            count=N,
            hash=digest(path),
            sample_psnr=psnr.tolist(),
            response_mse=delta.square().mean((1, 2, 3)).tolist(),
            detail_mse=filtered.square().mean((1, 2, 3)).tolist(),
            **metrics,
        ),
    )
    print(
        name,
        stage,
        {k: round(v, 4) for k, v in metrics.items()},
        round(time.monotonic() - start, 1),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--stage", default="model")
    args = parser.parse_args()
    inputs, targets = examples()
    for name in args.names:
        measure(name, args.stage, inputs, targets)


if __name__ == "__main__":
    main()
