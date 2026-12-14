"""Create paired 0133 decoder targets on clean, white-noise and short Steppe trajectories."""

import argparse
import json
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file

from stdev.paths import RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
from protocol import (
    ARCHITECTURE,
    Experiment,
    architecture,
    file_digest,
    get_vae,
    scales,
    set_residual_scale,
    write_json,
)

SOURCE = Experiment("0133", False)
ROOT = TRAINING_DATA_DIRECTORY / "ar09_responses_0133"
MODES = ("clean", "white", "steppe")
SIGMAS = (0.15, 0.35, 0.60, 0.90)
STEPS = 4
SHARD = 32
BATCH = 4
COUNT = 4096
SEED = 144037
EXCLUDE = np.linspace(8192, 49690, 24).round().astype(int).tolist()


def rows() -> np.ndarray:
    selection = np.setdiff1d(np.arange(SOURCE.samples), EXCLUDE)
    return np.random.default_rng(SEED).permutation(selection)[:COUNT]


def identity() -> dict:
    stats = SOURCE.statistics()
    trained = json.loads((SOURCE.output / "train.json").read_text())
    weights = file_digest(SOURCE.output / "model.safetensors")
    assert weights == "cd9a51ee94697b0501925517c83ffeea23be3c0826df2902dcf696dbefe2ab05"
    assert (
        trained["statistics"] == stats
        and file_digest(ARCHITECTURE) == trained["controls"]["architecture"]
    )
    assert COUNT % SHARD == 0 and SHARD % BATCH == 0 and BATCH == len(SIGMAS)
    indices = rows()
    assert (
        len(set(indices.tolist())) == COUNT
        and indices.max() < 20000
        and not set(indices) & set(EXCLUDE)
    )
    return dict(
        vae=stats["identity"]["weights"],
        steppe=weights,
        architecture=trained["controls"]["architecture"],
        training_pixels=stats["training_pixels"],
        seed=SEED,
        indices=indices.tolist(),
        sigmas=list(SIGMAS),
        modes=list(MODES),
        steps=STEPS,
        shard=SHARD,
        rows=COUNT,
    )


class Generator:
    def __init__(self) -> None:
        stats = SOURCE.statistics()
        module, _ = architecture()
        set_residual_scale(module, stats)
        self.module = module
        self.center, self.spread, _ = scales(stats, "cuda")
        self.network = module.build_model()
        self.network.load_state_dict(load_file(SOURCE.output / "model.safetensors"))
        self.network.to("cuda", module.INFERENCE_DTYPE).eval().requires_grad_(False)
        self.teacher = get_vae("0133").eval().requires_grad_(False)
        self.hr, self.lr = SOURCE.maps(evaluation=False)
        self.sigmas = torch.tensor(SIGMAS, device="cuda")
        self.indices = rows()

    def changed(
        self, high: torch.Tensor, low: torch.Tensor, start: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw 0133 means [4,32,128,128] and [4,32,64,64] to matched white and denoised HR codes."""
        source = (low - self.center) / self.spread
        clean = self.module.to_flow_space((high - self.center) / self.spread, source)
        if start == 0:
            check = self.module.from_flow_space(clean, source) * self.spread + self.center
            torch.testing.assert_close(check, high, atol=2e-6, rtol=1e-6)
        stream = torch.Generator(device="cuda").manual_seed(SEED + start)
        noise = torch.randn(clean.shape, generator=stream, device="cuda")
        step = self.sigmas[:, None, None, None] / STEPS
        samples = clean.lerp(noise, self.sigmas[:, None, None, None])
        condition = source.to(self.module.INFERENCE_DTYPE)
        for k in range(STEPS, 0, -1):
            t = self.sigmas * (k / STEPS)
            velocity = self.network(samples.to(self.module.INFERENCE_DTYPE), t, condition).float()
            samples = samples - step * velocity
        denoised = (
            (self.module.from_flow_space(samples, source) * self.spread + self.center)
            .half()
            .float()
        )
        rms = (denoised - high).square().mean((2, 3), keepdim=True).sqrt()
        white = torch.randn(clean.shape, generator=stream, device="cuda")
        white = white * (rms / white.square().mean((2, 3), keepdim=True).sqrt())
        matched = (high + white).half().float()
        torch.testing.assert_close(
            (matched - high).square().mean((2, 3), keepdim=True).sqrt(), rms, atol=2e-5, rtol=3e-4
        )
        return matched, denoised

    def batch(self, start: int) -> tuple[dict[str, np.ndarray], list]:
        """Generate full-image aligned codes, RGB targets and independent measurements per sigma."""
        idx = self.indices[start : start + BATCH]
        high = torch.from_numpy(self.hr[idx]).cuda().float()
        low = torch.from_numpy(self.lr[idx]).cuda().float()
        white, denoised = self.changed(high, low, start)
        records = {}
        diagnostics = []
        for mode, code in zip(MODES, (high, white, denoised), strict=True):
            rgb = self.teacher.decode(code.unsqueeze(2)).float().clamp(0, 1)
            assert (
                rgb.shape == (BATCH, 3, 1024, 1024)
                and rgb.isfinite().all()
                and code.isfinite().all()
            )
            rounded = rgb.mul(255).round()
            if mode == "clean":
                reference = rounded
            else:
                rms = ((code - high) / self.spread).square().mean((1, 2, 3)).sqrt()
                response = (rounded - reference).square().mean((1, 2, 3)).sqrt()
                diagnostics.append(torch.stack([rms, response], dim=1).cpu().numpy())
                records[mode + "_z"] = code.permute(0, 2, 3, 1).half().contiguous().cpu().numpy()
            records[mode + "_rgb"] = rounded.permute(0, 2, 3, 1).byte().contiguous().cpu().numpy()
        return records, np.stack(diagnostics).transpose(1, 0, 2).tolist()

    def shard(self, k: int, settings: dict) -> None:
        folder = ROOT / f"{k:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        record = folder / "done.json"
        if record.exists():
            previous = json.loads(record.read_text())
            assert previous["index"] == k and previous["source"] == settings
            assert all(
                file_digest(folder / file) == target for file, target in previous["files"].items()
            )
            return
        started = time.monotonic()
        checks = []
        files = {}
        for offset in range(0, SHARD, BATCH):
            images, diag = self.batch(k * SHARD + offset)
            checks.extend(diag)
            if not offset:
                files = {
                    key: np.lib.format.open_memmap(
                        folder / (key + ".npy"),
                        mode="w+",
                        shape=(SHARD, *image.shape[1:]),
                        dtype=image.dtype,
                    )
                    for key, image in images.items()
                }
            for key, output in files.items():
                output[offset : offset + BATCH] = images[key]
        for output in files.values():
            output.flush()
        digests = {key + ".npy": file_digest(folder / (key + ".npy")) for key in files}
        write_json(record, dict(index=k, source=settings, files=digests, statistics=checks))
        print("shard", k, round(time.monotonic() - started, 2), flush=True)


def finish(settings: dict) -> None:
    shards = []
    for i in range(COUNT // SHARD):
        folder = ROOT / f"{i:03d}"
        item = json.loads((folder / "done.json").read_text())
        assert item["source"] == settings and item["index"] == i
        assert len(item["files"]) == 5 and all((folder / file).exists() for file in item["files"])
        shards.append(dict(index=i, files=item["files"], statistics=item["statistics"]))
    matrix = np.asarray([s["statistics"] for s in shards]).reshape(-1, BATCH, 2, 2)
    assert np.isfinite(matrix).all() and matrix.shape == (COUNT // BATCH, BATCH, 2, 2)
    np.testing.assert_allclose(matrix[:, :, 0, 0], matrix[:, :, 1, 0], atol=1e-4, rtol=1e-4)
    average = matrix.mean(0).tolist()
    write_json(ROOT / "manifest.json", dict(source=settings, shards=shards, comparison=average))
    print("Paired RMS and RGB change", average, flush=True)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--finish", action="store_true")
    args = parser.parse_args()
    settings = identity()
    if args.finish:
        finish(settings)
        return
    assert 0 <= args.rank < args.world
    generator = Generator()
    if args.check:
        first, diag = generator.batch(0)
        second, other = generator.batch(0)
        assert diag == other
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        print("Replay passed", diag, "VRAM", torch.cuda.max_memory_allocated() / 1e9, flush=True)
        return
    for i in range(args.rank, COUNT // SHARD, args.world):
        generator.shard(i, settings)


if __name__ == "__main__":
    main()
