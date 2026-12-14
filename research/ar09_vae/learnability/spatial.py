"""Run a controlled short DiT comparison with fixed, invertible channel transforms."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import BATCH, DISPLAY, SCRATCH, SEED, STEPS, cache_file, get_vae, write_json
from metrics import Evaluator
from quick import EMA, QUICK, SHEETS, evaluate, train
from spatial_basis import BASIS, MODES, apply_tokens, mix, validate


class Inverse(torch.nn.Module):
    """Undo the training-only transform and channel normalization before the frozen decoder."""

    def __init__(self, model: torch.nn.Module, data: dict, matrix: torch.Tensor) -> None:
        """Use [32,32] inverse matrix in float32 on the same device as the frozen VAE."""
        super().__init__()
        self.model = model
        self.register_buffer("matrix", matrix)
        self.register_buffer("center", data["center"])
        self.register_buffer("scale", data["deviation"])

    def restore(self, codes: torch.Tensor) -> torch.Tensor:
        """Changed standardized [B,32,16,16] codes to raw wrapper codes of the same shape."""
        return mix(codes, self.matrix) * self.scale + self.center

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Changed [B,32,1,16,16] codes to the underlying model's [B,3,1,128,128] output."""
        assert codes.shape[1:] == (32, 1, 16, 16)
        return self.model.decode(self.restore(codes[:, :, 0]).unsqueeze(2))


def check_moments(tokens: torch.Tensor) -> dict:
    """Compare the realized [N,64,128] DiT training tokens against the fixed paired covariance."""
    count = len(tokens) * 256
    mean = torch.zeros(32, dtype=torch.float64, device=tokens.device)
    cov = torch.zeros((32, 32), dtype=mean.dtype, device=mean.device)
    for batch in tokens.split(512):
        rows = batch.reshape(-1, 32, 4).transpose(1, 2).reshape(-1, 32).double()
        mean += rows.sum(0) / count
        cov += (rows.T @ rows) / count
    cov -= torch.outer(mean, mean)
    identity = torch.eye(32, device=cov.device, dtype=cov.dtype)
    expected = identity + 0.8 * identity.roll(16, dims=1)
    maximum = float((cov - expected).abs().max())
    assert maximum < 0.001 and mean.abs().max() < 0.001
    return dict(
        covariance_error=maximum,
        maximum_mean=float(mean.abs().max()),
        rounded_rank=float(cov.trace().square() / cov.square().sum()),
    )


@torch.no_grad()
def convert(name: str, mode: str, model: torch.nn.Module, data: dict) -> tuple[dict, Inverse, dict]:
    validate(name, data)
    path = BASIS / f"{name}.json"
    raw = path.read_bytes()
    record = json.loads(raw)
    assert record["vae"] == name and record["weights"] == data["weights_sha256"]
    assert record["dataset"] == data["dataset_sha256"]
    projection = record[mode]
    device = data["train"].device
    transform = torch.tensor(projection["transform"], device=device, dtype=torch.float32)
    inverse = torch.tensor(projection["inverse"], device=device, dtype=torch.float32)
    torch.testing.assert_close(inverse @ transform, torch.eye(32, device=device), atol=2e-6, rtol=0)
    decoder = Inverse(model, data, inverse)
    validation = mix((data["validation"] - data["center"]) / data["deviation"], transform)
    errors = decoder.restore(validation) - data["validation"]
    rms = float(errors.square().mean().sqrt() / data["deviation"].square().mean().sqrt())
    assert rms < 2e-6
    converted = dict(data)
    converted.update(
        vae=name + mode,
        center=torch.zeros_like(data["center"]),
        deviation=torch.ones_like(data["deviation"]),
        validation=validation,
        train=torch.cat([apply_tokens(batch, transform) for batch in data["train"].split(512)]),
    )
    assert converted["train"].isfinite().all() and converted["train"].dtype == torch.bfloat16
    metadata = dict(
        **check_moments(converted["train"]),
        basis=hashlib.sha256(raw).hexdigest(),
        native_vae=name,
        emphasis=mode,
        validation_inverse_rms=rms,
        spatial_energy=projection["difference"],
        effective_rank=projection["rank"],
    )
    return converted, decoder, metadata


def run(name: str, mode: str, smoke: bool) -> None:
    assert name in ("flux2", "kvae") or (len(name) == 4 and name.isdigit())
    tag = name + mode
    root = SCRATCH / "quick_smoke" if smoke else QUICK
    images = root / "images" if smoke else SHEETS
    output = root / tag
    output.mkdir(exist_ok=True, parents=True)
    path = output / "metrics.json"
    if not smoke and path.exists():
        raise FileExistsError(path)
    model = get_vae(name).eval().requires_grad_(False)
    data, decoder, metadata = convert(
        name, mode, model, torch.load(cache_file(name), weights_only=True, map_location="cuda")
    )
    print(tag, metadata, flush=True)
    DISPLAY[tag] = f"{name} · {mode.capitalize()} channels"
    evaluator = Evaluator()
    trainer, initial = train(data, smoke)
    if not smoke:
        torch.save(trainer.ema.state_dict(), output / "05min.pt")
    result = evaluate(
        data, decoder, evaluator, output, images, 5, smoke, trainer.ema.ema_model, check_edges=True
    )
    result.update(
        **metadata,
        vae=tag,
        smoke=smoke,
        steps=trainer.steps,
        samples_seen=trainer.steps * BATCH,
        training_seconds=trainer.seconds,
        draw=trainer.fingerprint(),
        initial_sha256=initial,
        dataset_sha256=data["dataset_sha256"],
        weights_sha256=data["weights_sha256"],
        batch=BATCH,
        seed=SEED,
        ema=EMA,
        euler_steps=STEPS,
        hff=None,
        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
    )
    write_json(path, result)
    print(
        tag,
        *(round(result[k], 5) for k in ("fid", "kid", "class_accuracy", "training_seconds")),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if args.cpu_check:
        assert not torch.cuda.is_available()
        original = torch.load(
            cache_file(args.name), weights_only=True, map_location="cpu", mmap=True
        )
        changed, decoder, metadata = convert(args.name, args.mode, torch.nn.Identity(), original)
        print(metadata, flush=True)
        assert torch.equal(
            changed["train"][:8],
            apply_tokens(
                original["train"][:8],
                torch.tensor(
                    json.loads((BASIS / f"{args.name}.json").read_text())[args.mode]["transform"]
                ),
            ),
        )
        torch.testing.assert_close(
            decoder.restore(changed["validation"][:32]),
            original["validation"][:32],
            atol=4e-6,
            rtol=1e-5,
        )
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args.name, args.mode, args.smoke)


if __name__ == "__main__":
    main()
