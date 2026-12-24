"""Measure transfer of a frame correction from square photographs to other training sources."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from preview_start import scores

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
SIZES = ((512, 512), (512, 768), (768, 512), (768, 768))
DOMAINS = ("4klsdb", "relaion", "danbooru", "prism")
SEED = 11573


def records(source: str, count: int) -> list[tuple[str, int, int, list]]:
    """Sample the same balanced groups from the common, screened auxiliary training rows."""
    manifest = json.loads((OUTPUT / "adaptation" / f"{source}.json").read_bytes())
    rng = np.random.default_rng(SEED)
    buckets = defaultdict(list)
    for shard in manifest["shards"]:
        domain = shard["source"]
        if domain not in DOMAINS:
            continue
        relative = Path(shard["rgb"])
        if relative.parts[:2] != ("taiga_mix", domain) or ".." in relative.parts:
            raise ValueError(relative)
        array = np.load(TRAINING_DATA_DIRECTORY / relative, mmap_mode="r", allow_pickle=False)
        height, width = array.shape[1:3]
        if (height, width) in SIZES:
            for row in shard["rows"]:
                buckets[domain, height, width].append((shard["rgb"], shard["native"], row))
    groups = []
    for domain in DOMAINS:
        for height, width in SIZES:
            group = buckets[domain, height, width]
            subset = rng.choice(len(group), count, replace=False)
            groups.append((domain, height, width, [group[i] for i in subset]))
    return groups


def read(rows: list, height: int, width: int, stride: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return normalized full and center NCHW means, [B,2] RGB origins, and unit RGB [B,3,384,384]."""
    y, x = (height - 512) // 2, (width - 512) // 2
    pixels, native = [], []
    for rgb, codes, index in rows:
        frames = np.load(TRAINING_DATA_DIRECTORY / rgb, mmap_mode="r", allow_pickle=False)
        latents = np.load(TRAINING_DATA_DIRECTORY / codes, mmap_mode="r", allow_pickle=False)
        if latents.shape[-2:] != (height // stride, width // stride):
            raise ValueError(codes)
        pixels.append(frames[index, y + 64 : y + 448, x + 64 : x + 448])
        native.append(latents[index])
    full = torch.from_numpy(np.stack(native)).float().contiguous(memory_format=torch.channels_last)
    local = full[
        :, :, y // stride : (y + 512) // stride, x // stride : (x + 512) // stride
    ].contiguous(memory_format=torch.channels_last)
    target = torch.from_numpy(np.stack(pixels)).movedim(-1, 1).float() / 255
    origins = torch.tensor([[y, x]], dtype=torch.long).expand(len(rows), 2)
    return full, local, origins, target


def group_score(rows: np.ndarray) -> dict:
    """Summarize paired uncorrected and corrected PSNR and color errors, shape [N,2,2]."""
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite score")
    delta = rows[:, 1, 0] - rows[:, 0, 0]
    return dict(
        count=len(rows),
        local=rows[:, 0].mean(0).tolist(),
        corrected=rows[:, 1].mean(0).tolist(),
        delta=float(delta.mean()),
        se=float(delta.std(ddof=1) / len(delta) ** 0.5),
        wins=int((delta > 0).sum()),
    )


@torch.inference_mode()
def compare(source: str, count: int) -> dict:
    """Check the fixed initializations before either receives an RGB update."""
    plans = [
        load_run(
            RESEARCH_DIRECTORY
            / "ar12_taiga"
            / "runs"
            / f"run_{number + int(source == 'flux'):04d}.py"
        ).plan
        for number in (200, 202)
    ]
    if plans[0].options != plans[1].options or plans[0].options["fit_count"] != 512:
        raise ValueError("Inconsistent donor initialization")
    models = [
        plan.build().eval().requires_grad_(False).to(memory_format=torch.channels_last)
        for plan in plans
    ]
    original, adjusted = [m.state_dict() for m in models]
    if adjusted.keys() - original.keys() != {"frame_affine.weight", "frame_affine.bias"}:
        raise ValueError("Expect a single additional linear map")
    for name, value in original.items():
        torch.testing.assert_close(value, adjusted[name], rtol=0, atol=0)
    results = []
    digest = hashlib.sha256()
    for domain, h, w, group in records(source, count):
        for offset in range(0, len(group), 2):
            rows = group[offset : offset + 2]
            full, local, origins, target = read(rows, h, w, models[0].stride)
            digest.update(target.numpy().tobytes())
            seed = SEED + len(results)
            values = []
            for model in models:
                torch.manual_seed(seed)
                rgb = model.decode_crop(local, full, origins)
                values.append(scores(rgb[:, :, 64:-64, 64:-64] * 0.5 + 0.5, target))
            for row, pair in zip(rows, torch.stack(values, 1).tolist(), strict=True):
                results.append(
                    dict(domain=domain, height=h, width=w, file=row[0], index=row[2], scores=pair)
                )
    summary = {}
    for key in ("domain", "shape"):
        groups = defaultdict(list)
        for row in results:
            bucket = row["domain"] if key == "domain" else f"{row['height']}x{row['width']}"
            groups[bucket].append(row["scores"])
        summary.update({name: group_score(np.asarray(values)) for name, values in groups.items()})
    summary["all"] = group_score(np.asarray([row["scores"] for row in results]))
    return dict(
        source=source,
        seed=SEED,
        fit=plans[0].options["fit_sha256"],
        donor=plans[0].options["donor_run"],
        target_sha256=digest.hexdigest(),
        summary=summary,
        rows=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("h3", "flux"))
    parser.add_argument("--count", type=int, default=16, help="Images per domain and shape")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.count < 2:
        parser.error("Choose at least two rows per combination")
    result = compare(args.source, args.count)
    if args.write:
        path = OUTPUT / "transfer" / f"{args.source}_mixed_frames_{args.count}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(json.dumps(result["summary"], allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
