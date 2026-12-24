"""Exercise a portable two-source training plan on nonstandard native layout fixtures."""

import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.paths import DEV_DIRECTORY, REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY
from stdev.pipelines.taiga.direct import LatentSpace

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"))
from adapt import (
    MEASUREMENTS,
    NativeMixture,
    NativeRankingUpdate,
    NativeTokenUpdate,
    NativeUpdate,
    buckets,
    local_batch,
    make_plan,
    parse_args,
    restore,
    rgb_update,
    train,
    training_file,
)
from initialize import calibrate, configuration, initialize, write
from multiscale_v1 import FrameBatch
from pack import describe
from reconstruction_v1 import save


def fixture(space: LatentSpace, root: Path) -> tuple[dict, dict, dict]:
    """Make two known linear latent layouts, matching RGB arrays and disjoint fit and check rows."""
    shards = []
    factor = space.stride // 8
    kernel = torch.randn(32 * factor**2, space.channels, 3, 3) * 0.04
    for index, (height, width) in enumerate(((512, 512), (352, 544))):
        native = torch.randn(16, space.channels, height // space.stride, width // space.stride)
        if index == 0:
            ay = functional.pixel_shuffle(functional.conv2d(native, kernel, padding=1), factor)
            values, fit = calibrate(native.numpy(), ay.numpy(), 12, 4, torch.device("cpu"))
        low = native[:, :3].sigmoid()
        rgb = functional.interpolate(
            low, size=(height, width), mode="bilinear", align_corners=False
        )
        rgb = (rgb.permute(0, 2, 3, 1) * 255).round().byte()
        pixels, latents = (root / f"{prefix}_{index}.npy" for prefix in ("rgb", "means"))
        np.save(pixels, rgb.numpy())
        np.save(latents, native[: 12 if index else 16].half().numpy())
        shards.append(
            dict(source=f"set{index}", rgb=str(pixels), native=str(latents), rows=list(range(12)))
        )
    return values, fit, dict(shards=shards, mix=dict(set0=0.4, set1=0.6))


def check(channels: int, stride: int, effort: str, gpu: bool) -> None:
    """Verify arbitrary geometry, mixed sampling, reloading and optional graph-captured training."""
    space = LatentSpace(f"test{channels}_{stride}", channels, stride)
    inputs = TRAINING_DATA_DIRECTORY
    work = DEV_DIRECTORY / "ar12_taiga" / "adapt"
    work.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=inputs) as data,
        tempfile.TemporaryDirectory(dir=work) as scratch,
    ):
        stats, fit, manifest = fixture(space, Path(data))
        source = Path(scratch) / "data.json"
        source.write_text(json.dumps(manifest))
        spec = dict(space=asdict(space), effort=effort, fit=fit, network=configuration(effort))
        model = initialize(space, effort, stats)
        path = Path(scratch) / "initial.safetensors"
        write(model, path, spec)
        args = argparse.Namespace(
            initial=path,
            manifest=source,
            name=f"fixture_{space.name}_{effort}",
            maximum_pixels=512**2,
            seconds=300,
            warmup=16,
            phase=1.0,
            distribution=0.2,
            rate=1e-4,
            seed=2315,
        )
        plan = make_plan(args)
        copied = [
            "--initial",
            str(path),
            "--manifest",
            str(source),
            "--name",
            args.name,
            "--recipe-run",
            "0116",
        ]
        example = make_plan(parse_args(copied))
        assert example.space == space and example.effort == effort
        assert (example.seconds, example.seed, example.rate) == (2400, 78751, 1.6e-4)
        assert example.options["pixel"] == 1.0 and example.options["crop_alignment"] == 256
        assert example.options["recipe_run"] == 116
        torch.testing.assert_close(
            next(model.parameters()),
            next(example.build().parameters()),
            rtol=0,
            atol=0,
        )
        try:
            make_plan(parse_args(copied[:-1] + ["0106"]))
        except ValueError as error:
            if "expects a transport" not in str(error):
                raise
        else:
            raise AssertionError("Imported a flow schedule into a direct decoder")
        assert [plan.options[key] for key in ("hold", "critic_start", "ramp")] == [0.5, 0.05, 0.1]
        timing = dict(hold=0.75, critic_start=0.01, critic_ramp=0.02, save_minutes=2)
        long_plan = make_plan(argparse.Namespace(**vars(args), **timing))
        assert long_plan.options["save_interval"] == 120
        assert [long_plan.options[key] for key in ("hold", "critic_start", "ramp")] == [
            0.75,
            0.01,
            0.02,
        ]
        assert rgb_update(plan) is NativeUpdate
        for weight, fraction, expected in (
            (0.2, 0.0, NativeTokenUpdate),
            (0.0, 0.0, NativeRankingUpdate),
            (0.0, 0.5, NativeRankingUpdate),
            (0.2, 0.5, NativeRankingUpdate),
        ):
            options = dict(distribution=weight, ranking=fraction, token_ratio=0.35)
            candidate = make_plan(argparse.Namespace(**(vars(args) | options)))
            assert candidate.options["representation"] == "dino"
            assert rgb_update(candidate) is expected
        for invalid in (
            dict(pixel=-0.1),
            dict(pixel=float("nan")),
            dict(ranking=0.5),
            dict(ranking=1.1, token_ratio=0.35),
            dict(ranking=-0.1, token_ratio=0.35),
            dict(token_ratio=2.1),
            dict(hold=1),
            dict(critic_start=0.91),
            dict(critic_ramp=0),
            dict(save_minutes=0),
        ):
            try:
                make_plan(argparse.Namespace(**vars(args), **invalid))
            except ValueError:
                continue
            raise AssertionError(invalid)
        sizes, probabilities = buckets(plan)
        assert len(sizes) == 2
        np.testing.assert_allclose(sorted(sum(p) for p in probabilities.values()), [0.4, 0.6])
        for size in sizes:
            assert size.batch * size.crop_height * size.crop_width <= 512**2
        origins = torch.tensor([[64, 0], [0, 192]])
        batch = FrameBatch(
            torch.zeros(2, 256, 256, 3, dtype=torch.uint8),
            torch.randn(2, channels, 512 // stride, 512 // stride),
            origins,
        )
        _, code, frame = local_batch(batch, stride)
        for i, (r, c) in enumerate((origins // stride).tolist()):
            extent = 256 // stride
            torch.testing.assert_close(
                code[i], frame[i, :, r : r + extent, c : c + extent], atol=0, rtol=0
            )
        if gpu:
            folder = plan.output(True)
        else:
            folder = Path(scratch)
        (folder / "checkpoints").mkdir(exist_ok=True, parents=True)
        if gpu:
            with torch.cuda.stream(torch.cuda.Stream()):
                if channels == 24 or channels == 4:
                    options = dict(
                        distribution=0.0 if channels == 24 else 0.2,
                        ranking=0.0 if channels == 24 else 0.5,
                        token_ratio=0.35,
                    )
                    plan = make_plan(argparse.Namespace(**(vars(args) | options)))
                train(
                    plan, True, operation=rgb_update(plan), dataset=NativeMixture, tags=MEASUREMENTS
                )
        else:
            save(model, plan, folder, "model", 0)
            save(model, long_plan, folder, "minute_0002_ema", 8)
            sample = describe(folder / "checkpoints" / "minute_0002_ema.safetensors")
            assert sample["steps"] == 8 and sample["checkpoint"] == "minute_0002_ema"
        trained = restore(folder / "checkpoints" / "model.safetensors")
        with torch.no_grad():
            before = model(code, frame)
            after = trained(code, frame)
            if not after.isfinite().all():
                raise AssertionError("Invalid result")
            if gpu:
                assert not torch.equal(before, after)
                summary = json.loads((folder / "training.json").read_text())
                assert all(n > 0 for n in summary["updates_per_geometry"].values())
                assert len(summary["samples_per_source"]) == 2
            else:
                torch.testing.assert_close(before, after, rtol=0, atol=0)
        try:
            training_file(str(path))
        except ValueError:
            pass
        else:
            raise AssertionError("External path accepted")
        source.write_text("{}")
        try:
            buckets(plan)
        except ValueError:
            pass
        else:
            raise AssertionError("Modified manifest accepted")
        manifest["shards"][1]["rows"].append(12)
        source.write_text(json.dumps(manifest))
        try:
            buckets(make_plan(args))
        except ValueError as exc:
            if "valid training rows" not in str(exc):
                raise
        else:
            raise AssertionError("A row missing from the means was accepted")
        print("Passed", space.name, effort, "GPU" if gpu else "CPU", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--index", type=int, choices=range(4))
    args = parser.parse_args()
    torch.set_num_threads(6)
    for i, (channels, stride, effort) in enumerate(
        ((24, 8, "low"), (32, 16, "medium"), (4, 8, "medium"), (16, 16, "low"))
    ):
        if args.index is None or i == args.index:
            torch.manual_seed(1335 + i)
            check(channels, stride, effort, args.gpu)


if __name__ == "__main__":
    main()
