"""Measure public loader behavior from native codes, including CPU seeds and opacity conventions."""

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
from torch.nn import functional

from stdev.paths import MODELS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.ayvae.rgb_source import load_rgb
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.weights import weight_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY_ROOT / "research/ar13_recursive"))
from inputs import AXIS, HOLDOUT, filename
from package import CODEC, COMMIT, CONTROL, OUTPUT, RELEASE, SOURCES, sha256
from steppe import (
    LATENT_SPACES,
    TranslateSettings,
    UpscaleSettings,
    ayvae,
    load_ayvae,
    load_translator_file,
    load_upscaler_file,
)

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/release"))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/analysis/ar12_taiga"))
from benchmark_ayvae_2d import time_predictions
from confirm import AXIS as REFERENCE
from confirm import data_for, replay, write

SPACES = {v[0]: k for k, v in SOURCES.items()}


def public(source: str, codes: Tensor) -> Tensor:
    """Native codes [B,C,h,w] to ComfyUI BCHW layout on CPU. Ay codes represent opaque RGB."""
    if source == "ay":
        info = ayvae.read_metadata(str(CODEC))
        center, scale = (
            torch.tensor(info[key]).view(1, 32, 1, 1) for key in ("rgb_center", "rgb_scale")
        )
        return torch.cat(
            [(codes[:, :32].float() - center) / scale, torch.zeros_like(codes[:, 32:]).float()], 1
        )
    space = LATENT_SPACES[SPACES[source]]
    raw = codes.float()
    if space.spatial_compression == 8 and source != "flux2":
        raw = functional.pixel_shuffle(raw, 2)
    return space.denormalize(raw[:, :, None])[:, :, 0].contiguous()


def locate(directory: Path, key: str) -> Path:
    table = json.loads((directory / "manifest.json").read_text())
    info = table["models"][key]
    path = directory / info["name"]
    if sha256(path) != info["sha256"]:
        raise ValueError(path)
    return path


class PublicPipe:
    """One CPU latent through the actual node library, with no replacement sampler."""

    def __init__(
        self,
        source: str,
        size: int,
        calls: int,
        factor: int,
        kind: str,
        release: Path,
        effort: str = "high",
    ) -> None:
        self.translator = self.upscaler = None
        self.source = source
        self.size = size
        self.factor = factor
        self.effort = effort
        self.native = kind == "native"
        self.files = {}
        if self.native:
            if source not in ("flux2", "wan21", "h3image") or size not in (20, 200):
                raise ValueError((source, size))
            self.space = "wan_2_1" if source == "wan21" else "flux_2"
            if source == "h3image":
                path = weight_path("steppe_h3_to_flux_1step")
                self.translator = load_translator_file(str(path))
                self.files["translator"] = sha256(path)
            path = weight_path(f"steppe_{self.space}_{size}m_1step")
            self.upscaler = load_upscaler_file(str(path))
            self.files["upscaler"] = sha256(path)
            self.decoder = (
                load_rgb(source)
                if source == "wan21"
                else Flux2VAE(str(weight_path("flux2_small_decoder")), dtype=torch.bfloat16)
            )
        else:
            if source != "ay":
                path = locate(
                    release if kind in ("candidate", "translator") else CONTROL, f"{source}_{calls}"
                )
                self.files["translator"] = sha256(path)
                self.translator = load_translator_file(str(path), resolve_vae=lambda: str(CODEC))
            if factor > 1:
                path = locate(
                    release if kind in ("candidate", "upscaler") else CONTROL, f"ay_{size}"
                )
                self.files["upscaler"] = sha256(path)
                self.upscaler = load_upscaler_file(str(path), resolve_vae=lambda: str(CODEC))
            self.decoder = load_ayvae(str(CODEC), device="cuda")
        for part in (self.translator, self.upscaler):
            if part is not None:
                part.model.cuda().eval().requires_grad_(False)

    @torch.inference_mode()
    def latents(
        self, image: Tensor, index: int, hff: float = -1.0, guidance: float = 1.0, seed: int = 917
    ) -> Tensor:
        """One public BCHW source to a final CPU BCHW latent at the requested magnification."""
        code = image
        if self.translator is not None:
            code = self.translator.translate(code, TranslateSettings(seed=seed))
        for level in range(self.factor.bit_length() - 1):
            config = UpscaleSettings(seed=index + 100000 * level, hff=hff, guidance=guidance)
            code = self.upscaler.upscale(code, config)
        return code

    @torch.inference_mode()
    def decode(self, large: Tensor) -> Tensor:
        """Public BCHW latents to CUDA unit RGB [B,3,H,W] at final scale."""
        if self.native:
            normalized = LATENT_SPACES[self.space].normalize(large[:, :, None].cuda())
            return self.decoder.decode(normalized)
        return self.decoder.decode(large, effort=self.effort, output_device="cuda")[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        nargs="+",
        required=True,
        help="source:size:factor:kind[:calls[:variant[:effort]]]",
    )
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--folder", default="deployment")
    parser.add_argument("--features", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch/hub"))
    dataset = HOLDOUT if args.holdout else AXIS
    output = OUTPUT / args.folder / dataset.name
    if args.smoke:
        output = output / "smoke"
    output.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        truth, evaluator = data_for(HOLDOUT if args.holdout else REFERENCE)
    for spec in args.cases:
        source, side, scale, kind, *extra = spec.split(":")
        calls, variant, effort = extra + ["1", "", "high"][len(extra) :]
        if kind not in ("native", "control", "candidate", "translator", "upscaler"):
            raise ValueError(kind)
        size, factor = int(side), int(scale)
        if factor not in (1, 2, 4, 8, 16):
            raise ValueError(spec)
        key = spec.replace(":", "_")
        dest = output / f"{key}.json"
        if dest.exists() and not args.smoke:
            continue
        pipe = PublicPipe(source, size, int(calls), factor, kind, args.release, effort)
        array = np.load(filename(dataset, source, 1024 // factor, variant), mmap_mode="c")
        codes = torch.cat(
            [
                public(source, group)
                for group in torch.from_numpy(array[:2] if args.smoke else array).split(32)
            ]
        )

        def call(index: int) -> Tensor:
            """Render one native row to CUDA [1,3,1024,1024]."""
            inputs = codes[index : index + 1]
            return pipe.decode(pipe.latents(inputs, index))

        def render(indices: Tensor) -> Tensor:
            """Native index vector [B] to final unit RGB [B,3,1024,1024]."""
            return torch.cat([call(index) for index in indices.tolist()])

        timer = output / f"{key}_timing.json"
        with torch.inference_mode():
            time_predictions(call, timer, args.smoke)
            if args.smoke:
                rows = render(torch.arange(2))
                if rows.shape != (2, 3, 1024, 1024) or not rows.isfinite().all():
                    raise ValueError(spec)
                print("verified", spec, float(rows.mean()), flush=True)
            else:
                scores, values = replay(
                    render,
                    truth,
                    torch.arange(1000),
                    evaluator,
                    917,
                    examples=output / key,
                    fidelity=True,
                )
                if not args.features:
                    values.pop("features")
                save_file(
                    {k: v.contiguous() for k, v in values.items()}, dest.with_suffix(".safetensors")
                )
                meta = json.loads(timer.read_text())
                record = dict(
                    spec=spec,
                    runtime=COMMIT,
                    dataset=dataset.name,
                    count=1000,
                    files=pipe.files,
                    latency_ms=meta["median"],
                    **scores,
                )
                write(dest, record)
                print(key, record["patch_fid"], record["psnr"], record["alex_lpips"], flush=True)
        pipe = None
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
