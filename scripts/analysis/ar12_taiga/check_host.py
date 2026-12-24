"""Compare host memory transfers and the number of blocks per tile on a real 4K frame."""

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.streamed import decode_streamed, row_bytes, transfer
from stdev.vaes.taiga import TaigaDecoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_uhd import DIRECTORY, accuracy, difference, execute

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"


def check_copy(gpu: bool) -> None:
    """Check non-contiguous rows, untouched exterior regions and CUDA stream ordering."""
    base = torch.zeros(2, 18, 24, 64)
    view = base[:, 3:16, 2:19]
    assert row_bytes(view) == 24 * 64 * 4
    for invalid in [
        view.transpose(1, 2),
        view[:, :, :, ::2],
        view[0],
        view[:, 0:0],
        base[:1].expand(2, -1, -1, -1),
    ]:
        try:
            row_bytes(invalid)
        except ValueError:
            continue
        raise AssertionError(invalid.shape)
    if not gpu:
        return
    stream = torch.cuda.Stream()
    saved = []
    with torch.cuda.stream(stream):
        for dtype in (torch.bfloat16, torch.float32):
            host = torch.zeros(2, 23, 32, 64, dtype=dtype, pin_memory=True)
            initial = torch.randn(2, 18, 24, 64, dtype=dtype, device="cuda")
            result = torch.zeros_like(initial)
            stripe = host[:, 5:18, 9:26]
            transfer(stripe, initial[:, 3:16, 2:19])
            transfer(result[:, 4:17, 3:20], stripe)
            saved.append((initial, result, host))
        stream.synchronize()
    for initial, result, host in saved:
        expected = torch.zeros_like(host)
        expected[:, 5:18, 9:26] = initial[:, 3:16, 2:19].cpu()
        torch.testing.assert_close(host, expected, atol=0, rtol=0)
        pixels = torch.zeros_like(initial)
        pixels[:, 4:17, 3:20] = initial[:, 3:16, 2:19]
        torch.testing.assert_close(pixels, result, atol=0, rtol=0)


@torch.inference_mode()
def check(number: int, portrait: bool, groups: list[int], repeats: int, tag: str) -> None:
    """Measure time and the difference from full-frame prediction with the same noise field."""
    name = f"run_{number:04d}"
    target = ROOT / "fusion" / f"moving_{name}_{'tall' if portrait else 'wide'}_{tag}.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        raise FileExistsError(target)
    (package,) = (ROOT / "packages" / name).glob("*.safetensors")
    model = TaigaDecoder(package).accelerated()
    rows = json.loads((DIRECTORY / "manifest.json").read_text())
    item = next(r for r in rows if (r["height"] > r["width"]) == portrait)
    raw = torch.from_numpy(np.load(DIRECTORY / item["path"])).float()
    truth = raw.permute(0, 3, 1, 2) / 255
    means = np.load(DIRECTORY / item["path"].replace("rgb_", model.source + "_"))
    codes = model.inputs(torch.from_numpy(means).float())
    seed = 917
    core = 512
    full = model.decode(codes, destination="cpu", seed=seed)
    scores = accuracy(full, truth)
    methods = [(4, False), *((group, True) for group in groups)]
    measurements = {f"{count}_{int(pinned)}": [] for count, pinned in methods}
    reference = None
    generator = random.Random(23489)
    for index in range(repeats + 1):
        if index:
            generator.shuffle(methods)
        for count, pinned in methods:

            def render(features: Tensor, core: int) -> Tensor:
                """One complete CUDA [1,C,H/s,W/s] frame to unit RGB on CPU."""
                factor = model.stride // 8
                noise = (
                    torch.randn(
                        len(features),
                        32,
                        features.shape[2] * factor,
                        features.shape[3] * factor,
                        generator=torch.Generator(device=features.device).manual_seed(seed),
                        dtype=torch.float32,
                        device=features.device,
                    )
                    * model.model.noise
                )
                return decode_streamed(
                    model.model, features, core, "cpu", noise, pinned=pinned, group=count
                )

            output, record = execute(render, codes, core)
            assert torch.isfinite(output).all()
            if count == 4:
                if reference is None:
                    reference = output
                torch.testing.assert_close(output, reference, atol=0, rtol=0)
            if index:
                metrics = dict(
                    **record, **accuracy(output, truth), **difference(output, full, core)
                )
                measurements[f"{count}_{int(pinned)}"].append(metrics)
                print(
                    number,
                    portrait,
                    count,
                    pinned,
                    round(metrics["latency_ms"]),
                    round(metrics["workspace_mib"]),
                    round(metrics["mae"], 4),
                    flush=True,
                )
    summary = {}
    for label, results in measurements.items():
        summary[label] = {
            key: (
                max if key in {"allocated_mib", "workspace_mib", "maximum"} else statistics.median
            )(r[key] for r in results)
            for key in results[0]
        }
    target.write_text(
        json.dumps(
            dict(
                run=number,
                core=core,
                seed=seed,
                frame=item["path"],
                full=scores,
                summary=summary,
                measurements=measurements,
            ),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, nargs="?")
    parser.add_argument("--portrait", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--tag", default="initial")
    parser.add_argument("--groups", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if (
        args.repeats < 1
        or not args.tag.isalnum()
        or min(args.groups) < 1
        or (args.cpu and args.number is not None)
    ):
        parser.error("Choose positive repeat and group counts and run model tests on CUDA")
    torch.manual_seed(427)
    check_copy(not args.cpu)
    if args.number is not None:
        check(args.number, args.portrait, args.groups, args.repeats, args.tag)
