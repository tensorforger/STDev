"""Run one full-channel matched Steppe probe on the AR10 layer split."""

import argparse
import json
import sys
from pathlib import Path

import torch

from stdev.paths import (
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
from fit import fit
from layers import prepare
from protocol import file_digest, write_json
from upscale import Replay, Resize, Upscale, evaluate

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
from probe import vae_for

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "decoders"))
from pair import encoder_state, verify_inputs

ROOT = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba" / "steppe" / "layers"
SMOKE = DEV_DIRECTORY / "ar10_rgba" / "smoke_steppe"


def run(name: str, smoke: bool, seed: int, matched: bool, decoder: str | None) -> None:
    output = (SMOKE if smoke else ROOT) / str(seed) / name
    output.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        name=name,
        seed=seed,
        smoke=smoke,
        hff=None,
        source="associated 2x2 box",
        input=128,
        target=256,
    )
    if name == "bicubic":
        assert decoder is None
        evaluate(
            Resize(), output / "benchmark", dict(**metadata, sampler="associated bicubic"), smoke
        )
        return
    vae, digest = vae_for(name)
    vae.eval().requires_grad_(False)
    metadata.update(
        weights=digest,
        sampler="Euler",
        steps=30,
        shift=2.0,
        noise_seed=0,
        temperature=1.0,
        normalization="training HR per channel",
        posterior="mean",
        dtype="bf16",
    )
    key = "matched" if matched else "timed"
    target = output / ("benchmark_matched" if matched else "benchmark")
    if decoder is not None:
        assert name.isdigit() and decoder.isdigit()
        student, weights = vae_for(decoder)
        student.requires_grad_(False).eval()
        assert student.latent_channels == vae.latent_channels
        encoder_state(vae, student)
        verify_inputs(vae, student, smoke)
        baseline = json.loads((target / "metrics.json").read_text())
        assert baseline["settings"]["weights"] == digest
        cached = torch.load(target / "predictions.pt", map_location="cpu", weights_only=True)
        record = dict(
            **baseline["settings"],
            decoder=decoder,
            decoder_weights=weights,
            code_digest=file_digest(target / "predictions.pt"),
        )
        evaluate(Replay(student, cached), target / ("decoder_" + decoder), record, smoke)
        return
    if not smoke and (target / "metrics.json").exists():
        assert json.loads((target / "metrics.json").read_text())["settings"]["weights"] == digest
        print("reusing completed", target, flush=True)
        return
    if not smoke and (output / "completed.json").exists():
        previous = json.loads((output / "completed.json").read_text())
        assert previous["metadata"] == metadata
        statistics = previous["statistics"]
        training = previous["training"]
    else:
        high, low, statistics = prepare(vae, smoke)
        write_json(output / "statistics.json", statistics)
        torch.cuda.empty_cache()
        training = fit(high, low, statistics, output, seed, smoke)
        del high, low
        torch.cuda.empty_cache()
        write_json(
            output / "completed.json",
            dict(metadata=metadata, statistics=statistics, training=training),
        )
    point = training["points"][key]
    checkpoint = output / point["file"]
    model = Upscale(vae, statistics, training, checkpoint)
    evaluate(
        model,
        target,
        dict(
            **metadata,
            checkpoint=key,
            steppe=file_digest(checkpoint),
            training_steps=point["steps"],
            training_seconds=point["seconds"],
        ),
        smoke,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--decoder")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.name, args.smoke, args.seed, args.matched, args.decoder)


if __name__ == "__main__":
    main()
