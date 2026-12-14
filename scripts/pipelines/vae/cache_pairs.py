"""Cache full-frame teacher roundtrips for independent, resumable joint distillation."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as distributed

from stdev.paths import PAIR_CACHE_DIRECTORY
from stdev.pipelines.vae.alpha import TeacherPair, load_pair
from stdev.pipelines.vae.batches import read_array
from stdev.pipelines.vae.engine import initialize, rank, world
from stdev.pipelines.vae.layers import TRAIN, TRAIN_PIXELS
from stdev.pipelines.vae.model import digest, verify_file
from stdev.pipelines.vae.pairs import (
    PHOTOS,
    ROWS,
    SIZES,
    create_plan,
    record_path,
    validate,
    work,
)
from stdev.pipelines.vae.selection import selection, write_json
from stdev.training.run_paths import data_run_paths


def read_photo(name: str) -> np.ndarray:
    """One screened 1024² RGB byte image, in the AR9 cache order."""
    image = cv2.imread(str(PHOTOS / name), cv2.IMREAD_COLOR)
    if image is None or image.shape != (1024, 1024, 3):
        raise ValueError(f"Bad AR9 frame {name}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_pixels(plan: dict, key: tuple[str, int, int], readers: ThreadPoolExecutor) -> np.ndarray:
    name, index, count = key
    start = index * ROWS[name]
    if name == "4klsdb":
        names = plan["files"][name][start : start + count]
        result = np.stack(list(readers.map(read_photo, names)))
        checksums = [hashlib.sha256(image).hexdigest() for image in result]
        if checksums != plan["photo_sha256"][start : start + count]:
            raise ValueError(f"Different RGB source at {key}")
    elif name == "layers":
        subjects = plan["subjects"][start // 4 : (start + count) // 4]
        result = read_array(TRAIN / "rgba.npy")[subjects].reshape(-1, 256, 256, 4)
    else:
        folder = data_run_paths(plan["data_run"]).cache / name
        result = np.load(folder / plan["files"][name][index], allow_pickle=False)
        if hashlib.sha256(result).hexdigest() != plan["online_sha256"][name][index]:
            raise ValueError(f"Different online source at {key}")
    expected = (count, SIZES[name], SIZES[name], 4 if name == "layers" else 3)
    if result.dtype != np.uint8 or result.shape != expected:
        raise ValueError((name, result.dtype, result.shape, expected))
    return result


@torch.inference_mode()
def encode(pair: TeacherPair, pixels: np.ndarray) -> dict[str, np.ndarray]:
    """[B,H,W,C] byte RGB, opacity or RGBA to raw FP16 means and whole-frame teacher targets."""
    side = pixels.shape[1]
    batch = {1024: 4, 640: 8, 256: 16}[side]
    arrays: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(pixels), batch):
        images = (
            torch.from_numpy(pixels[start : start + batch])
            .cuda()
            .permute(0, 3, 1, 2)
            .float()
            .div(255)
        )
        values = []
        if images.shape[1] >= 3:
            color = images[:, :3].contiguous(memory_format=torch.channels_last)
            rgb_codes = pair.rgb.encode(color)
            rgb = pair.rgb.decode(rgb_codes).clamp(0, 1).mul(255).round().byte()
            arrays.setdefault("rgb", []).append(rgb)
            values.append(rgb_codes.squeeze(2))
        if images.shape[1] in (1, 4):
            alpha = images[:, -1:].contiguous(memory_format=torch.channels_last)
            alpha_codes = pair.alpha.encode(alpha).squeeze(2)
            gray = pair.alpha.gray(alpha_codes.bfloat16()).clamp(-1, 1)
            arrays.setdefault("gray", []).append(gray.half())
            values.append(alpha_codes)
        codes = torch.cat(values, dim=1)
        arrays.setdefault("codes", []).append(codes.half())
    result = {
        name: torch.cat(parts).permute(0, 2, 3, 1).contiguous().cpu().numpy()
        for name, parts in arrays.items()
    }
    if not all(np.isfinite(array).all() for array in result.values()):
        raise FloatingPointError("Nonfinite teacher target")
    return result


def commit(
    folder: Path,
    key: tuple[str, int, int],
    arrays: dict[str, np.ndarray],
    pixels: np.ndarray,
    identity: str,
) -> None:
    name, index, count = key
    folder.mkdir(exist_ok=True, parents=True)
    sizes, hashes = {}, {}
    for field, array in arrays.items():
        path = folder / f"{field}.npy"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
        temporary.replace(path)
        sizes[field] = path.stat().st_size
        hashes[field] = digest(path)
    write_json(
        folder / "record.json",
        dict(
            source=name,
            index=index,
            count=count,
            sizes=sizes,
            hashes=hashes,
            plan_sha256=identity,
            input_sha256=hashlib.sha256(pixels).hexdigest(),
        ),
    )


def generate(root: Path, plan: dict) -> None:
    identity = digest(root / "plan.json")
    pair = load_pair(plan["rgb_run"], plan["alpha_run"]).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    if any(parameter.requires_grad for parameter in pair.parameters()):
        raise ValueError("Both teachers must be frozen")
    if rank() == 0:
        for side in (640, 1024):
            pixels = np.full((1, side, side, 1), 255, dtype=np.uint8)
            name = f"opaque_{side}"
            commit(record_path(root, name, 0), (name, 0, 1), encode(pair, pixels), pixels, identity)
    pieces = []
    for key in work(plan)[rank() :: world()]:
        name, index, _ = key
        path = record_path(root, name, index) / "record.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["plan_sha256"] != identity:
                raise ValueError(f"Stale targets for {key}")
            if all(
                (path.parent / f"{field}.npy").is_file()
                and digest(path.parent / f"{field}.npy") == checksum
                for field, checksum in record["hashes"].items()
            ):
                continue
        pieces.append(key)
    if not pieces:
        return
    with (
        ThreadPoolExecutor(5) as readers,
        ThreadPoolExecutor(1) as prefetch,
        ThreadPoolExecutor(1) as writer,
    ):
        started = time.monotonic()
        future = prefetch.submit(load_pixels, plan, pieces[0], readers)
        previous = None
        for position, key in enumerate(pieces):
            pixels = future.result()
            if position + 1 < len(pieces):
                future = prefetch.submit(load_pixels, plan, pieces[position + 1], readers)
            arrays = encode(pair, pixels)
            if previous is not None:
                previous.result()
            name, index, _ = key
            previous = writer.submit(
                commit, record_path(root, name, index), key, arrays, pixels, identity
            )
            if position % 8 == 0 or position + 1 == len(pieces):
                print(
                    "Encoded",
                    rank(),
                    position + 1,
                    len(pieces),
                    key,
                    round(time.monotonic() - started, 2),
                    flush=True,
                )
        previous.result()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-run", required=True)
    parser.add_argument("--rgb-run", default="vae_rgb_v1")
    parser.add_argument("--alpha-run", default="vae_alpha_v1")
    parser.add_argument("--data-run", default="vae_data_v1")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    root = PAIR_CACHE_DIRECTORY / args.pair_run
    if args.audit_only:
        print(
            "Verified",
            validate(root, json.loads((root / "manifest.json").read_text()), True),
            flush=True,
        )
        return
    initialize()
    cv2.setNumThreads(1)
    rgb, alpha = selection(args.rgb_run), selection(args.alpha_run)
    if rank() == 0:
        verify_file(TRAIN / "rgba.npy", TRAIN_PIXELS)
        root.mkdir(exist_ok=True, parents=True)
        if not (root / "plan.json").exists():
            write_json(root / "plan.json", create_plan(args.data_run, rgb, alpha, args.smoke))
    if world() > 1:
        distributed.barrier()
    plan = json.loads((root / "plan.json").read_text())
    if (plan["rgb_sha256"], plan["alpha_sha256"], plan["smoke"], plan["data_run"]) != (
        rgb["sha256"],
        alpha["sha256"],
        args.smoke,
        args.data_run,
    ):
        raise ValueError("Pair cache belongs to another configuration")
    generate(root, plan)
    if world() > 1:
        distributed.barrier()
    if rank() == 0:
        counts = validate(root, plan, False)
        write_json(root / "manifest.json", plan)
        print("Committed", args.pair_run, counts, flush=True)
    if world() > 1:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
