"""Fit local expansions from projected alpha latents to the intact 32-channel decoder input."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional

from stdev.paths import TRAINING_DATA_DIRECTORY, research_run_directory

sys.path.insert(0, str(Path(__file__).parent))
from calibrate_ar10_gray import DESTINATION as ORDINARY
from calibrate_ar10_gray import LocalKVAE, signature, sources
from calibrate_ar10_sensitivity import DESTINATION as WEIGHTED

DESTINATION = TRAINING_DATA_DIRECTORY / "ar10_gray_spatial_0133"
RIDGE = 0.001
RANKS = (2, 4, 6, 8, 12, 16, 24)
CENTER = slice(4 * 32, 5 * 32)


def patch_rows(z: torch.Tensor) -> torch.Tensor:
    """[B,32,H,W] features to [BHW,9×32] replicate-padded neighborhoods with channels innermost."""
    patches = functional.pad(z, (1, 1, 1, 1), mode="replicate").unfold(2, 3, 1).unfold(3, 3, 1)
    return patches.permute(0, 2, 3, 4, 5, 1).reshape(-1, 9 * 32)


def fit(moment: torch.Tensor, basis: torch.Tensor, lift: torch.Tensor, test: torch.Tensor) -> dict:
    """[288,288] second moment, [K,32] map, [32,K] initial lift and [B,32,h,w] check views."""
    rotation = basis.double()
    width = rotation.shape[0]
    reduce = torch.kron(torch.eye(9, dtype=torch.float64), rotation.contiguous())
    inner = reduce @ moment @ reduce.T
    target = moment[CENTER] @ reduce.T
    initial = torch.zeros(32, 9 * width, dtype=torch.float64)
    initial[:, 4 * width : 5 * width] = lift.double()
    identity = torch.eye(32, dtype=torch.float64)
    complement = identity - rotation.T @ rotation
    regularized = inner.clone()
    regularized.diagonal().add_(RIDGE * inner.diag().mean())
    residual = torch.linalg.solve(regularized, (target - initial @ inner).T).T
    fitted = initial + complement @ residual
    exact = torch.eye(9 * width, dtype=torch.float64)[4 * width : 5 * width]
    torch.testing.assert_close(rotation @ fitted, exact, rtol=0, atol=5e-6)

    def rate(matrix: torch.Tensor) -> float:
        """Fraction of expected squared error for [32,9K] local expansion."""
        error = torch.eye(288, dtype=torch.float64)[CENTER] - matrix @ reduce
        return float((error @ moment @ error.T).trace() / moment[CENTER, CENTER].trace())

    point = rate(initial)
    local = rate(fitted)
    assert local <= point + 1e-8
    filter_weight = fitted.view(32, 3, 3, width).permute(0, 3, 1, 2).contiguous()
    observed = functional.conv2d(test.double(), rotation[:, :, None, None])
    predicted = functional.conv2d(
        functional.pad(observed, (1, 1, 1, 1), mode="replicate"), filter_weight
    )
    expected = patch_rows(test.double()) @ reduce.T @ fitted.T
    torch.testing.assert_close(predicted.permute(0, 2, 3, 1).reshape(-1, 32), expected)
    original = functional.conv2d(predicted, rotation[:, :, None, None])
    torch.testing.assert_close(original, observed, atol=3e-5, rtol=1e-5)
    energy = filter_weight.square().sum((0, 1))
    return dict(
        kernel=filter_weight.float(),
        mse_point=point,
        mse_local=local,
        neighbor_fraction=float(1 - energy[1, 1] / energy.sum()),
    )


@torch.inference_mode()
def measure(smoke: bool) -> None:
    torch.set_num_threads(12)
    alpha, manifest = sources()
    checkpoint = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
    archive = DESTINATION / "basis.pt"
    if smoke:
        alpha = alpha[:8]
    else:
        assert not archive.exists()
    prior = json.loads((ORDINARY / "manifest.json").read_text())
    assert prior["weights"] == signature(checkpoint)
    assert all(prior[k] == value for k, value in manifest.items())
    maps = {}
    hashes = {}
    for folder in (ORDINARY, WEIGHTED):
        source = folder / "basis.pt"
        digest = signature(source)
        assert digest == json.loads((folder / "manifest.json").read_text())["sha256"]
        hashes[folder.name] = digest
        catalog = torch.load(source, map_location="cpu", weights_only=True)
        assert catalog["weights"] == prior["weights"]
        if folder == ORDINARY:
            maps["raw"] = catalog["raw"]
        else:
            maps.update(catalog["metric"])
    model = LocalKVAE().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
    moment = torch.zeros(288, 288, dtype=torch.float64)
    for index, planes in enumerate(alpha.split(4)):
        opacity = planes.float() / 127.5 - 1
        pixels = opacity.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        means = model.posterior(pixels)[0]
        if index == 0:
            test = means[:2, :, :11, :17].clone()
        rows = patch_rows(means).double()
        moment.addmm_(rows.T, rows)
    moment /= len(alpha) * 32 * 32
    if not smoke:
        basis = maps["raw"]["basis"].double()
        raw = basis.T @ maps["raw"]["values"].diag() @ basis
        torch.testing.assert_close(raw, moment[CENTER, CENTER], atol=1e-6, rtol=1e-5)
    report = dict(weights=prior["weights"], calibration=hashes, ridge=RIDGE, ranks={})
    for key, values in maps.items():
        report["ranks"][key] = {}
        for rank in RANKS:
            basis = values["basis"][:rank]
            point = basis.T if key == "raw" else values["ranks"][str(rank)]["lift"]
            result = fit(moment, basis, point, test)
            report["ranks"][key][str(rank)] = result
            print(
                key,
                rank,
                *(round(result[k], 6) for k in ("mse_point", "mse_local", "neighbor_fraction")),
                flush=True,
            )
    if not smoke:
        DESTINATION.mkdir(exist_ok=True, parents=True)
        torch.save(report, archive.with_suffix(".tmp"))
        archive.with_suffix(".tmp").replace(archive)
        info = dict(
            weights=prior["weights"],
            source=prior["alpha"],
            sha256=signature(archive),
            calibration=hashes,
            ridge=RIDGE,
            count=len(alpha),
        )
        (DESTINATION / "manifest.json").write_text(json.dumps(info, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    measure(parser.parse_args().smoke)


if __name__ == "__main__":
    main()
