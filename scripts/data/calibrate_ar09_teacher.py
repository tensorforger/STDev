"""Express KVAE teacher means in FLUX.2 coordinates using only paired training crops."""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from noise import load_images, model_for

DESTINATION = TRAINING_DATA_DIRECTORY / "ar09_flux2_calibration" / "kvae_to_flux2.pt"
MEASUREMENTS = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "kvae_to_flux2.json"


def patches(images: torch.Tensor, size: int) -> torch.Tensor:
    """CPU fp32 [N,32,32,32] raw means to fp64 rows [N*1024,32*size*size], replicated edges."""
    if size == 1:
        return images.movedim(1, -1).reshape(-1, 32).double()
    assert size == 3
    view = functional.pad(images, (1, 1, 1, 1), mode="replicate").unfold(2, 3, 1).unfold(3, 3, 1)
    return view.permute(0, 2, 3, 1, 4, 5).reshape(-1, 288).double()


def root(covariance: torch.Tensor, inverse: bool) -> torch.Tensor:
    """Return the symmetric root or inverse root of a full-rank [32,32] fp64 covariance."""
    values, basis = torch.linalg.eigh(covariance)
    assert values.min() > 1e-8
    return (basis * values.pow(-0.5 if inverse else 0.5)) @ basis.T


def rotation(cross: torch.Tensor) -> torch.Tensor:
    """Orthogonal Procrustes factor of a real fp64 [32,32] cross moment, including reflections."""
    u, _, vh = torch.linalg.svd(cross)
    return u @ vh


def fit(
    source: torch.Tensor, target: torch.Tensor, size: int
) -> dict[str, dict[str, torch.Tensor]]:
    """Paired raw training means [N,32,32,32] to frozen fp32 convolutions with kernel size 1 or 3."""
    x, y = patches(source, size), patches(target, 1)
    xm, ym = x.mean(0), y.mean(0)
    x -= xm
    y -= ym
    xx, xy, yy = [a.T @ b / len(x) for a, b in [(x, x), (x, y), (y, y)]]
    operators = {"linear" if size == 1 else "local": torch.linalg.solve(xx, xy)}
    if size == 1:
        operators["rotation"] = rotation(xy) * (yy.trace() / xx.trace()).sqrt()
        white = root(xx, True)
        operators["covariance"] = white @ rotation(white @ xy @ root(yy, True)) @ root(yy, False)
        test = operators["covariance"]
        torch.testing.assert_close(test.T @ xx @ test, yy, rtol=1e-9, atol=1e-9)
        scaled = operators["rotation"]
        torch.testing.assert_close(
            scaled.T @ scaled,
            torch.eye(32, dtype=xx.dtype) * (yy.trace() / xx.trace()),
            rtol=1e-9,
            atol=1e-9,
        )
    coefficients = {}
    for name, matrix in operators.items():
        bias = ym - xm @ matrix
        kernel = matrix.T.reshape(32, 32, size, size).float().contiguous()
        params = dict(weight=kernel, bias=bias.float().contiguous())
        expected = (x[:1024] + xm) @ matrix + bias
        actual = restore(source[:1], params)
        torch.testing.assert_close(patches(actual, 1), expected, rtol=2e-5, atol=2e-5)
        coefficients[name] = params
    return coefficients


def restore(latents: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
    """CPU raw fp32 KVAE codes [B,32,H,W] and fitted kernels to predicted FLUX.2 means of identical shape."""
    if params["weight"].size(-1) == 3:
        latents = functional.pad(latents, (1, 1, 1, 1), mode="replicate")
    return functional.conv2d(latents, **params)


def score(prediction: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """Summarize paired predicted and true fp32 means [N,32,32,32] at the level of held-out images."""
    x, y = patches(prediction, 1), patches(reference, 1)
    yc = y - y.mean(0)
    xc = x - x.mean(0)
    result = dict(
        mse=float((x - y).square().mean()),
        r2=float(1 - (x - y).square().sum() / yc.square().sum()),
        strength=float(xc.square().sum() / yc.square().sum()),
        covariance_error=float(
            torch.linalg.norm(xc.T @ xc - yc.T @ yc) / torch.linalg.norm(yc.T @ yc)
        ),
    )
    a, b = prediction.double(), reference.double()
    for stride in (1, 2, 4, 8, 16):
        lo_a, lo_b = functional.avg_pool2d(a, 2), functional.avg_pool2d(b, 2)
        ha = a - lo_a.repeat_interleave(2, -2).repeat_interleave(2, -1)
        hb = b - lo_b.repeat_interleave(2, -2).repeat_interleave(2, -1)
        result[f"detail_r2_{stride}"] = float(1 - (ha - hb).square().sum() / hb.square().sum())
        a, b = lo_a, lo_b
    result["mean_r2"] = float(1 - (a - b).square().sum() / (b - b.mean(0)).square().sum())
    return result


@torch.inference_mode()
def encode(name: str, pixels: torch.Tensor) -> torch.Tensor:
    """RGB crops [N,3,256,256] on [-1,1] to fp32 raw teacher means [N,32,32,32]."""
    model = model_for(name, "cpu").model.eval().to(memory_format=torch.channels_last)
    del model.decoder
    parts = []
    for batch in pixels.split(4):
        features = model.encoder(batch)
        if name == "flux2":
            features = model.quant_conv(features)
        parts.append(features.chunk(2, 1)[0].contiguous())
    output = torch.cat(parts, dim=0)
    assert output.shape == (len(pixels), 32, 32, 32) and output.isfinite().all()
    return output


@torch.inference_mode()
def main() -> None:
    indices = np.linspace(0, 49690, 162).round().astype(int)[1:-1]
    forbidden = (24680, 26573, 28922, 33187, 34421, 42983, 49510)
    assert np.intersect1d(indices, forbidden).size == 0
    holdout = torch.arange(len(indices)) % 5 == 2
    fit_indices = indices[~holdout.numpy()].tolist()
    validation_indices = indices[holdout.numpy()].tolist()
    pixels = (2 * load_images("4klsdb", 162, 256)[1:-1] - 1).contiguous(
        memory_format=torch.channels_last
    )
    flux = encode("flux2", pixels)
    kvae = encode("kvae", pixels)
    parameters = {}
    for size in (1, 3):
        parameters.update(fit(kvae[~holdout], flux[~holdout], size))
    report = dict(fit=fit_indices, validation=validation_indices, scores={})
    for name, params in parameters.items():
        stats = {}
        prediction = restore(kvae, params)
        for group, mask in [("train", ~holdout), ("validation", holdout)]:
            stats[group] = score(prediction[mask], flux[mask])
        report["scores"][name] = stats
        print(name, {k: round(v, 5) for k, v in stats["validation"].items()}, flush=True)
    MEASUREMENTS.parent.mkdir(exist_ok=True, parents=True)
    MEASUREMENTS.write_text(json.dumps(report, indent=2, allow_nan=False))
    DESTINATION.parent.mkdir(exist_ok=True, parents=True)
    temporary = DESTINATION.with_suffix(".tmp")
    torch.save(parameters, temporary)
    temporary.replace(DESTINATION)
    print(DESTINATION)


if __name__ == "__main__":
    main()
