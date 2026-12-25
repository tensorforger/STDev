"""Cross released and recursive weights between steps of a fixed public translation path."""

import argparse
import gc
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from torch import Tensor

from stdev.paths import MODELS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deployment import (
    AXIS,
    CODEC,
    COMMIT,
    HOLDOUT,
    OUTPUT,
    REFERENCE,
    RELEASE,
    PublicPipe,
    TranslateSettings,
    UpscaleSettings,
    data_for,
    filename,
    load_upscaler_file,
    locate,
    public,
    replay,
    sha256,
    write,
)


class Handoff:
    """S always uses the release. R always uses the candidate at the same parameter count."""

    def __init__(self, source: str, size: int, steps: str, release: Path) -> None:
        if set(steps) != {"S", "R"} or len(steps) not in (2, 3, 4):
            raise ValueError("Use a mixed sequence of two to four steps")
        self.factor = 2 ** len(steps)
        self.pipe = PublicPipe(source, size, 1, self.factor, "control", release)
        path = locate(release, f"ay_{size}")
        replacement = load_upscaler_file(str(path), resolve_vae=lambda: str(CODEC))
        replacement.model.cuda().eval().requires_grad_(False)
        self.models = {"S": self.pipe.upscaler, "R": replacement}
        self.files = {**self.pipe.files, "replacement": sha256(path)}
        self.steps = steps

    def latents(self, codes: Tensor, index: int, steps: str) -> Tensor:
        """One public CPU BCHW input to the enlarged CPU BCHW Ay code, with position-specific noise."""
        if self.pipe.translator is not None:
            codes = self.pipe.translator.translate(codes, TranslateSettings(seed=917))
        for i, component in enumerate(steps):
            settings = UpscaleSettings(seed=index + 100000 * i, hff=-1.0, guidance=1.0)
            codes = self.models[component].upscale(codes, settings)
        return codes

    def check(self, codes: Tensor) -> None:
        """Check exact public sampler equivalence for one CPU BCHW input and both endpoints."""
        original = self.pipe.upscaler
        try:
            for label, model in self.models.items():
                self.pipe.upscaler = model
                expected = self.pipe.latents(codes, 777)
                actual = self.latents(codes, 777, label * len(self.steps))
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        finally:
            self.pipe.upscaler = original


@torch.inference_mode()
def run(args: argparse.Namespace, spec: str, reference: tuple | None) -> None:
    source, size, steps = spec.split(":")
    mix = Handoff(source, int(size), steps, args.release)
    dataset = HOLDOUT if args.holdout else AXIS
    array = np.load(filename(dataset, source, 1024 // mix.factor), mmap_mode="c")
    if len(array) != 1000:
        raise ValueError(array.shape)
    meta = dict(
        schedule=spec, runtime=COMMIT, files=mix.files, dataset=dataset.name, count=len(array)
    )
    folder = OUTPUT / "handoff" / args.label / dataset.name
    dest = folder / (spec.replace(":", "_") + ".json")
    if not args.smoke and dest.is_file():
        data = json.loads(dest.read_text())
        if (
            any(data[k] != v for k, v in meta.items())
            or not dest.with_suffix(".safetensors").is_file()
        ):
            raise FileExistsError(dest)
        return
    inputs = torch.from_numpy(array[:2] if args.smoke else array)
    codes = torch.cat([public(source, group) for group in inputs.split(32)])

    def render(indices: Tensor) -> Tensor:
        """CPU index vector to CUDA [B,3,1024,1024] unit RGB, decoded only after the last step."""
        trials = (mix.latents(codes[i : i + 1], i, steps) for i in indices.tolist())
        return torch.cat([mix.pipe.decode(code) for code in trials])

    mix.check(codes[:1])
    if args.smoke:
        sample = render(torch.arange(2))
        if sample.shape != (2, 3, 1024, 1024) or not torch.isfinite(sample).all():
            raise ValueError(spec)
        print("Both pure schedules match exactly", spec, float(sample.mean()), flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    truth, metric = reference
    scores, values = replay(render, truth, torch.arange(1000), metric, 917, fidelity=True)
    save_file({k: v.contiguous() for k, v in values.items()}, dest.with_suffix(".safetensors"))
    write(dest, dict(**meta, **scores))
    print(spec, scores["patch_fid"], scores["psnr"], scores["alex_lpips"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases", nargs="+", required=True, help="source:size:steps, for example h3image:100:SR"
    )
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--label", default="final")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch/hub"))
    reference = None if args.smoke else data_for(HOLDOUT if args.holdout else REFERENCE)
    for spec in args.cases:
        run(args, spec, reference)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
