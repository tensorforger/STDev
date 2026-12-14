"""Compare DiT samples to the actual held-out photographs and their own VAE roundtrips."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import MINUTES, RESULTS, SAMPLES, SEED, VAE_NAMES, VALIDATION, labels, write_json
from late_evaluation import estimates
from metrics import FEATURES
from patch_effect import distance, moments


def similarity(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """[N,D] Inception features of matched samples to [N,N] cubic kernel."""
    return (x @ y.T / x.shape[1] + 1).pow(3)


def paired_estimates(a: torch.Tensor, b: torch.Tensor, cross: torch.Tensor) -> torch.Tensor:
    """Symmetric [N,N] Gram matrices and [N,N] cross-products to full and N omitted KIDs."""
    return estimates(a + b - cross - cross.T)


def independent(a: torch.Tensor, b: torch.Tensor, cross: torch.Tensor) -> float:
    """Match the benchmark on square [N,N] kernels, retaining every cross pair."""
    return float((estimates(a) + estimates(b))[0] - 2 * cross.mean())


def check() -> None:
    generator = torch.Generator().manual_seed(751)
    r, v, g = [torch.randn((9, 17), generator=generator, dtype=torch.double) for _ in range(3)]
    rr, vv, gg = [similarity(z, z) for z in (r, v, g)]
    gr, gv, vr = similarity(g, r), similarity(g, v), similarity(v, r)
    rg = paired_estimates(rr, gg, gr)
    vg = paired_estimates(vv, gg, gv)
    rv = paired_estimates(rr, vv, vr)
    interaction = gv - gr - vv + vr
    torch.testing.assert_close(rg, rv + vg + estimates(interaction + interaction.T))
    torch.testing.assert_close(paired_estimates(rr, rr, rr), torch.zeros_like(rg))
    for k in range(len(r)):
        kept = torch.arange(len(r)) != k
        sub = similarity(r[kept], r[kept]) + similarity(g[kept], g[kept])
        cross = similarity(r[kept], g[kept])
        full = sub - cross - cross.T
        torch.testing.assert_close(full[~torch.eye(len(full), dtype=torch.bool)].mean(), rg[k + 1])


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def batch(path: Path, target: torch.Tensor) -> torch.Tensor:
    """Get [3925,2048] Inception embeddings in the original shuffled evaluation order."""
    record = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert torch.equal(record["labels"], target)
    x = record["features"]
    assert x.shape == (len(target), 2048) and x.isfinite().all()
    return x.double()


def verify(value: float, mean: float, row: dict) -> None:
    assert abs(value - row["fid"]) < 0.00015, (value, row["fid"])
    assert abs(mean - row["kid"]) < 2e-6, (mean, row["kid"])


@torch.inference_mode()
def measure(name: str, minutes: list[int]) -> None:
    start = time.monotonic()
    assert not torch.cuda.is_available()
    check()
    folder = RESULTS / name
    source = read(folder / "metrics.json")
    assert source["seed"] == SEED and source["ema"] == 0.999 and source["euler_steps"] == 24
    assert source["vae"] == name and source["sampling_seed"] == 810
    order = torch.randperm(SAMPLES, generator=torch.Generator().manual_seed(710))
    target = labels(VALIDATION)[order]
    real = torch.load(FEATURES, map_location="cpu", mmap=True, weights_only=True)["real"][
        order
    ].double()
    encoded = batch(folder / "roundtrip_features.pt", target)
    assert real.shape == encoded.shape
    real_stats, encoded_stats = [moments(z[:, None]) for z in (real, encoded)]
    rr, vv, vr = similarity(real, real), similarity(encoded, encoded), similarity(encoded, real)
    vf = distance(real_stats, encoded_stats)
    verify(vf, independent(vv, rr, vr), source["roundtrip"])
    vr_kid = paired_estimates(vv, rr, vr)
    data = dict(
        name=name,
        seed=SEED,
        weights=source["initial_sha256"],
        roundtrip=vf,
        roundtrip_kid=vr_kid.tolist(),
        points=[],
    )
    for minute in minutes:
        row = next(p for p in source["points"] if p["minute"] == minute)
        assert row["samples"] == SAMPLES and row["sampling_seed"] == 810 and row["shift"] == 1
        g = batch(folder / f"{minute:02d}min_features.pt", target)
        generated = moments(g[:, None])
        gf = distance(real_stats, generated)
        gvf = distance(encoded_stats, generated)
        gg, gr, gv = similarity(g, g), similarity(g, real), similarity(g, encoded)
        verify(gf, independent(gg, rr, gr), row)
        actual = paired_estimates(gg, rr, gr)
        own = paired_estimates(gg, vv, gv)
        interaction = gv - gr - vv + vr
        mixed = estimates(interaction + interaction.T)
        torch.testing.assert_close(actual, own + vr_kid + mixed, rtol=1e-8, atol=1e-10)
        values = dict(
            minute=minute,
            steps=row["steps"],
            draws=row["draw"],
            fid=gf,
            own=gvf,
            kid=actual.tolist(),
            own_kid=own.tolist(),
            mixed=mixed.tolist(),
        )
        data["points"].append(values)
        print(
            name,
            minute,
            *[
                round(x, 4)
                for x in (
                    vf,
                    gf,
                    gvf,
                    1000 * float(vr_kid[0]),
                    1000 * float(actual[0]),
                    1000 * float(own[0]),
                    1000 * float(mixed[0]),
                )
            ],
            round(time.monotonic() - start, 1),
            flush=True,
        )
    write_json(folder / "generation_reference.json", data)


def comparison(names: list[str]) -> None:
    records = {name: read(RESULTS / name / "generation_reference.json") for name in names}
    base = records[names[0]]
    assert len({r["weights"] for r in records.values()}) == 1
    for name, row in records.items():
        assert row["name"] == name and row["seed"] == base["seed"]
        for ref, actual in zip(base["points"], row["points"], strict=True):
            for key in ("minute", "steps", "draws"):
                assert ref[key] == actual[key]
            if actual["minute"] not in (5, 30):
                continue
            values = [
                row["roundtrip"],
                actual["fid"],
                actual["own"],
                actual["own"] - ref["own"],
                row["roundtrip_kid"][0] * 1000,
            ]
            for key in ("kid", "own_kid", "mixed"):
                change = 1000 * np.subtract(actual[key], ref[key])
                values.extend(
                    (1000 * actual[key][0], change[0], change[1:].std() * np.sqrt(len(change) - 2))
                )
            print(name, actual["minute"], *np.round(values, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--minutes", nargs="+", type=int, choices=MINUTES, default=MINUTES)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    choices = args.names or list(VAE_NAMES)
    assert all(name in VAE_NAMES for name in choices)
    if args.report:
        comparison(choices)
    else:
        for name in choices:
            measure(name, args.minutes)
