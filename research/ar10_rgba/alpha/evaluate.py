"""Evaluate the independent zero-centered opacity codec on the frozen AR10 reconstruction set."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, research_run_directory

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
import transparent as suite
from codec import AlphaVAE, load_alpha

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "opaque_zero"
MODES = ("raw", "white", "taper", "both")


def score(truth: torch.Tensor, predicted: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] pairs in [0,1] to [8] totals for weak opacity and the endpoints."""
    local = torch.nn.functional.max_pool2d
    faint = (-local(-truth, 9, 1, 4) > 0) & (local(truth, 9, 1, 4) < 4.5 / 255)
    empty = truth == 0
    solid = truth == 1
    error = (truth - predicted).abs() * 255
    return torch.stack(
        [
            x.double().sum()
            for x in (
                faint,
                faint & (predicted == 0),
                faint * error,
                empty,
                empty * error,
                solid,
                solid * error,
                solid & (predicted < 1),
            )
        ]
    )


def summarize(counts: torch.Tensor) -> dict:
    """Eight aggregated counts to endpoint MAEs in bytes and fractions of missing opacity."""
    a, b, c, d, e, f, g, h = counts.tolist()
    assert a == 21348
    return dict(erased=b / a, faint=c / a, empty=e / d, solid=g / f, solid_changed=h / f)


@torch.inference_mode()
def measure(name: str, replicate: bool, smoke: bool, storage: bool) -> None:
    root = research_run_directory("ar10_rgba", "run_" + name)
    base = root / "benchmark"
    with (root / "checkpoints" / "model.pt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    existing = json.loads((base / "metrics.json").read_text())
    assert existing["settings"]["weights"] == digest
    path = OUT / (
        name
        + "-evaluation"
        + ("-replicate" if replicate else "")
        + ("-storage" if storage else "")
        + ".json"
    )
    modes = ("raw", "white", "fp16", "bf16") if storage else MODES
    if path.exists() and not smoke:
        assert json.loads(path.read_text())["weights"] == digest
        return
    original = load_alpha(name, device="cuda", dtype=torch.bfloat16)
    if replicate:
        original.replicate_edges()
    codecs = {
        choice: AlphaVAE(
            original.model,
            original.latent_channels,
            digest,
            choice if choice not in ("fp16", "bf16") else "white",
        )
        for choice in modes[1:]
    }
    source, rows = suite.data()
    labels = np.array([row["kind"] for row in rows])
    reference = torch.load(suite.FEATURES, weights_only=True, map_location="cpu")
    assert existing["settings"]["transparent"] == reference["sha256"] == suite.DIGEST
    recorded = np.load(base / "roundtrips.npy", mmap_mode="r")
    axis = np.load(suite.AXIS, mmap_mode="r")
    network = suite.network("cuda")
    features = {choice: [] for choice in modes}
    metrics = {choice: [] for choice in modes}
    totals = {choice: torch.zeros(8, device="cuda", dtype=torch.float64) for choice in modes}
    errors = torch.zeros(5, device="cuda", dtype=torch.float64)
    length = suite.BATCH if smoke else len(source)
    for start in range(0, length, suite.BATCH):
        indices = np.arange(start, min(start + suite.BATCH, length))
        truth = suite.to_device(source[indices])
        outputs = suite.to_device(recorded[indices])
        alpha = truth[:, 3:]
        raw = original.legacy_encode(alpha)[0]
        anchor = original.prepare(len(alpha), *alpha.shape[-2:])
        delta = (raw - anchor.offset).unsqueeze(2)
        recovered = original.recover(delta).bfloat16()
        errors += torch.stack(
            [
                raw.numel() * torch.ones((), device="cuda", dtype=torch.float64),
                (raw != recovered).sum(),
                (raw != original.recover(delta.half()).bfloat16()).sum(),
                (raw != original.recover(delta.bfloat16()).bfloat16()).sum(),
                (delta == 0).sum(),
            ]
        )
        if start == 0:
            torch.testing.assert_close(original.encode(alpha), delta, rtol=0, atol=0)
        baseline = original.legacy_decode(raw)
        same = original.legacy_decode(recovered)
        byte = (baseline * 255).round() / 255
        if not replicate:
            torch.testing.assert_close(byte, outputs[:, 3:], atol=0, rtol=0)
        native = start < suite.COUNT * 2
        if native:
            background = suite.background(indices, axis)
        for choice in modes:
            if choice == "raw":
                result = baseline
            else:
                branch = codecs[choice]
                stored = (
                    delta.half()
                    if choice == "fp16"
                    else delta.bfloat16()
                    if choice == "bf16"
                    else delta
                )
                result = branch.correct(same) if stored is delta else branch.decode(stored)
                if start == 0:
                    torch.testing.assert_close(result, branch.decode(stored), rtol=0, atol=0)
                    assert torch.equal(
                        branch.encode(torch.ones_like(alpha)), torch.zeros_like(delta)
                    )
                    assert torch.equal(
                        branch.decode(torch.zeros_like(stored)), torch.ones_like(alpha)
                    )
            guess = (result * 255).round() / 255
            outputs[:, 3:] = guess
            metrics[choice].append(suite.alpha_metrics(truth, outputs))
            if native:
                features[choice].append(
                    suite.inception(network, suite.blend(outputs, background)).cpu()
                )
                totals[choice] += score(alpha, guess)
    counts = errors.tolist()
    record = dict(
        name=name,
        weights=digest,
        replicate=replicate,
        storage=storage,
        source=suite.DIGEST,
        mean=True,
        hff=None,
        codes=dict(
            total=int(counts[0]),
            storage_changed={
                key: int(value)
                for key, value in zip(("fp32", "fp16", "bf16"), counts[1:4], strict=True)
            },
            zero_fraction=counts[4] / counts[0],
        ),
        modes={},
    )
    for choice in modes:
        matrix = torch.cat(features[choice])
        if not replicate and choice == "raw":
            np.testing.assert_array_equal(
                matrix.numpy(), np.load(base / "render_features.npy", mmap_mode="r")[: len(matrix)]
            )
        if smoke:
            continue
        scalars = {
            k: torch.cat([row[k] for row in metrics[choice]]).cpu() for k in metrics[choice][0]
        }
        native_metrics = suite.reduce_metrics(scalars, np.arange(suite.COUNT))
        aim = suite.reduce_metrics(scalars, np.flatnonzero(labels == "aim_transparent"))
        fid = suite.fid(reference["features"], matrix)
        if not replicate and choice == "raw":
            assert abs(fid - existing["rgba"]["metrics"]["native"]["composite_patch_fid"]) < 1e-5
        endpoints = summarize(totals[choice])
        record["modes"][choice] = dict(fid=fid, native=native_metrics, aim=aim, endpoints=endpoints)
        print(
            name,
            replicate,
            choice,
            *(
                round(v, 6)
                for v in (
                    fid,
                    native_metrics["alpha_mae"],
                    native_metrics["edge_mae"],
                    aim["alpha_mae"],
                    endpoints["solid"],
                    endpoints["empty"],
                    endpoints["erased"],
                )
            ),
            flush=True,
        )
    print(name, replicate, "code roundtrip", record["codes"], flush=True)
    if not smoke:
        OUT.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(record, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--replicate", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--storage", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(5)
    for name in args.names:
        measure(name, args.replicate, args.smoke, args.storage)


if __name__ == "__main__":
    main()
