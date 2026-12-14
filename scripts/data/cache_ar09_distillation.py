"""Cache full-frame local KVAE renderings and spatial principal components on 4KLSDB codes."""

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
    EXCLUDED,
    Experiment,
    architecture,
    file_digest,
    get_vae,
    scales,
    set_residual_scale,
    write_json,
)

TEACHER = Experiment("0133", False)
CACHE = TRAINING_DATA_DIRECTORY / "ar09_distill_0133"
PCA = CACHE / "projection.pt"
SEED = 148038
COUNT = 2048
SHARD = 32
BATCH = 4
CALIBRATE = 32
WIDTHS = (96, 48, 24)
TAPS = (3, 2, 1)
MODES = ("real", "generated")


def selection() -> np.ndarray:
    monitoring = np.linspace(8192, 49690, 24).round().astype(int)
    eligible = np.setdiff1d(np.arange(TEACHER.samples), [*EXCLUDED, *monitoring])
    return np.random.default_rng(SEED).permutation(eligible)[:COUNT]


def settings() -> dict:
    stats = TEACHER.statistics()
    trained = json.loads((TEACHER.output / "train.json").read_text())
    weights = file_digest(TEACHER.output / "model.safetensors")
    assert weights == "cd9a51ee94697b0501925517c83ffeea23be3c0826df2902dcf696dbefe2ab05"
    assert (
        trained["statistics"] == stats
        and file_digest(ARCHITECTURE) == trained["controls"]["architecture"]
    )
    assert COUNT % SHARD == SHARD % BATCH == CALIBRATE % BATCH == 0
    return dict(
        vae=stats["identity"]["weights"],
        steppe=weights,
        architecture=trained["controls"]["architecture"],
        pixels=stats["training_pixels"],
        seed=SEED,
        indices=selection().tolist(),
        steps=30,
        shift=2,
        temperature=1,
        rows=COUNT,
        shard=SHARD,
        batch=BATCH,
        taps=list(TAPS),
        channels=list(WIDTHS),
        calibration=CALIBRATE,
        modes=list(MODES),
    )


class Teacher:
    """Capture each stage of the frozen decoder immediately before its next upsampling."""

    def __init__(self) -> None:
        self.vae = get_vae("0133").eval().requires_grad_(False)
        self.activations = []
        for level in TAPS:
            self.vae.decoder.up[level].block[-1].register_forward_hook(self.collect)

    def collect(self, layer: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        """Store raw [B,C,H,W] outputs in increasing spatial order for one forward."""
        self.activations.append(output)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Raw [B,32,h,w] codes to quantized RGB [B,8h,8w,3], with three saved internal maps."""
        self.activations.clear()
        pixels = self.vae.decode(codes.unsqueeze(2)).float().clamp(0, 1)
        assert len(self.activations) == 3
        return pixels.mul(255).round().permute(0, 2, 3, 1).byte().contiguous()

    def targets(self, codes: torch.Tensor, projection: list[dict]) -> dict[str, np.ndarray]:
        """Compress raw [B,32,h,w] codes, decoded RGB and standardized PCA scores in NHWC order."""
        image = self.decode(codes)
        arrays = {
            "rgb": image.cpu().numpy(),
            "codes": codes.permute(0, 2, 3, 1).half().contiguous().cpu().numpy(),
        }
        for i, (features, params) in enumerate(zip(self.activations, projection, strict=True)):
            scores = features.permute(0, 2, 3, 1).float() @ params["weight"] + params["bias"]
            assert scores.isfinite().all()
            arrays[f"features{i}"] = (
                (scores * 24).round().clamp(-127, 127).to(torch.int8).cpu().numpy()
            )
        self.activations.clear()
        return arrays


def calibrate(source: dict) -> None:
    """Learn a pointwise basis on 32 training photos and store its sign convention for reuse."""
    CACHE.mkdir(exist_ok=True, parents=True)
    assert not PCA.exists()
    teacher = Teacher()
    high, _ = TEACHER.maps(False)
    indices = selection()
    sums = [0.0] * 3
    moments = [0.0] * 3
    counts = [0] * 3
    for start in range(0, CALIBRATE, BATCH):
        codes = torch.from_numpy(high[indices[start : start + BATCH]]).cuda().float()
        teacher.decode(codes)
        for i, raw in enumerate(teacher.activations):
            values = raw.permute(0, 2, 3, 1).reshape(-1, raw.shape[1])[::7].float().contiguous()
            sums[i] = sums[i] + values.sum(0, dtype=torch.float64)
            moments[i] = moments[i] + (values.T @ values).double()
            counts[i] += len(values)
    result = []
    for i, channels in enumerate(WIDTHS):
        mean = sums[i] / counts[i]
        covariance = moments[i] / counts[i] - torch.outer(mean, mean)
        deviation = covariance.diag().clamp_min(1e-10).sqrt()
        correlation = covariance / torch.outer(deviation, deviation)
        eigenvalues, eigenvectors = torch.linalg.eigh(correlation.cpu())
        order = torch.argsort(eigenvalues, descending=True)[:channels]
        vectors = eigenvectors[:, order].cuda()
        signs = vectors.gather(0, vectors.abs().argmax(0, keepdim=True)).sign()
        assert eigenvalues[order].min() > 0
        weight = vectors * signs / deviation[:, None] / eigenvalues[order].cuda().sqrt()
        explained = (eigenvalues[order].sum() / eigenvalues.sum()).item()
        result.append(
            dict(
                weight=weight.float().cpu(),
                bias=(-mean @ weight).float().cpu(),
                explained=explained,
            )
        )
        print("tap", TAPS[i], counts[i], channels, "standardized variance", explained, flush=True)
    torch.save(dict(source=source, projection=result), PCA)


class Pairs:
    def __init__(self, source: dict) -> None:
        stored = torch.load(PCA, weights_only=True, map_location="cuda")
        assert stored["source"] == source
        self.projection = stored["projection"]
        self.teacher = Teacher()
        stats = TEACHER.statistics()
        self.module, self.run = architecture()
        set_residual_scale(self.module, stats)
        self.center, self.spread, _ = scales(stats, "cuda")
        model = self.module.build_model()
        model.load_state_dict(load_file(TEACHER.output / "model.safetensors"))
        self.run.model = model.to("cuda", self.module.INFERENCE_DTYPE).eval().requires_grad_(False)
        self.high, self.low = TEACHER.maps(False)
        self.indices = selection()

    def pair(self, start: int) -> tuple[dict[str, np.ndarray], list]:
        """Use a fresh trajectory for each training batch, with no benchmark codes or noise."""
        indices = self.indices[start : start + BATCH]
        high = torch.from_numpy(self.high[indices]).cuda().float()
        condition = (torch.from_numpy(self.low[indices]).cuda().float() - self.center) / self.spread
        self.module.INFERENCE_SEED = SEED + start
        changed = (self.run.upscale(condition) * self.spread + self.center).half().float()
        assert torch.isfinite(changed).all() and torch.isfinite(high).all()
        error = ((changed - high) / self.spread).square().mean((1, 2, 3)).sqrt()
        records = {}
        for prefix, codes in zip(MODES, (high, changed), strict=True):
            for name, array in self.teacher.targets(codes, self.projection).items():
                records[prefix + "_" + name] = array
        return records, error.tolist()

    def write(self, index: int, source: dict) -> None:
        folder = CACHE / f"{index:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        record = folder / "done.json"
        if record.exists():
            old = json.loads(record.read_text())
            assert old["source"] == source and all(
                file_digest(folder / key) == value for key, value in old["files"].items()
            )
            return
        started = time.monotonic()
        errors = []
        files = {}
        for offset in range(0, SHARD, BATCH):
            images, delta = self.pair(index * SHARD + offset)
            errors.extend(delta)
            if offset == 0:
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
        write_json(record, dict(index=index, source=source, files=digests, error=errors))
        print(
            "stored",
            index,
            round(float(np.mean(errors)), 5),
            round(time.monotonic() - started, 2),
            flush=True,
        )


def seal(source: dict) -> None:
    shards = []
    for index in range(COUNT // SHARD):
        folder = CACHE / f"{index:03d}"
        item = json.loads((folder / "done.json").read_text())
        assert item.pop("source") == source and item["index"] == index and len(item["files"]) == 10
        assert all((folder / file).is_file() for file in item["files"])
        shards.append(item)
    error = np.array([item["error"] for item in shards])
    assert np.isfinite(error).all() and error.size == COUNT
    write_json(
        CACHE / "manifest.json", dict(source=source, shards=shards, projection=file_digest(PCA))
    )
    print("sealed", COUNT, "paired change in channel SD", error.mean(), error.std(), flush=True)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "check", "build", "seal"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    args = parser.parse_args()
    source = settings()
    if args.action == "calibrate":
        calibrate(source)
    elif args.action == "seal":
        seal(source)
    elif args.action == "check":
        pairs = Pairs(source)
        first, err = pairs.pair(0)
        second, replay = pairs.pair(0)
        assert replay == err and all(np.array_equal(first[k], second[k]) for k in first)
        assert 0.1 < np.mean(err) < 2
        for key, x in first.items():
            print(key, x.dtype, x.shape, round(float(x.std(dtype=np.float64)), 4), flush=True)
        print("exact replay", err, "VRAM", torch.cuda.max_memory_allocated() / 1e9, flush=True)
    else:
        assert 0 <= args.rank < args.world
        pairs = Pairs(source)
        for i in range(args.rank, COUNT // SHARD, args.world):
            pairs.write(i, source)


if __name__ == "__main__":
    main()
