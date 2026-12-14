"""Test the interaction of weaker teacher supervision and a decoder-only noise penalty."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from decoder_inputs import weights_digest
from decoder_pilot import (
    DESTINATION,
    SIGMA,
    boundary,
    gradient_profile,
    measure,
    penalty,
    phase_profile,
    relative_penalty,
    summarize,
)
from decoder_pilot import OUTPUT as CALIBRATION
from late_alignment import BASE, N_TEST, OUTPUT, STEPS, pilot, write_json
from noise import decode, encode
from pitch import OFFSETS, PHASES, analyze, patterns

FOLDER = OUTPUT.parent / "late_phase"


def verify_parent(record: dict) -> str:
    """Bind the raw checkpoint hash to the name-prefixed cache identifier used by prepare.py."""
    assert record["name"] == BASE
    signature = hashlib.sha256(BASE.encode() + bytes.fromhex(record["weights"])).hexdigest()
    assert signature == weights_digest(BASE)
    return signature


def check_relative() -> None:
    generator = torch.Generator().manual_seed(8504)
    signal = torch.randn((4, 3, 128, 128), dtype=torch.float64, generator=generator)
    offsets = torch.randn((4, 3, 16, 16), dtype=torch.float64, generator=generator)
    for value in (
        signal,
        signal + offsets.repeat_interleave(8, 2).repeat_interleave(8, 3),
        torch.zeros_like(signal),
    ):
        x = value.requires_grad_()
        original = penalty(x, "excess")
        revised = relative_penalty(x)
        torch.testing.assert_close(original, revised, rtol=1e-10, atol=1e-12)
        a = torch.autograd.grad(original, x)[0]
        b = torch.autograd.grad(revised, x)[0]
        assert torch.isfinite(b).all()
        if original.detach().item() > 0:
            with torch.no_grad():
                assert (a * x).sum() > 1e-7
                assert (b * x).sum().abs() < 1e-8 * (a * x).sum()
                assert b.norm() > 0
        else:
            assert b.count_nonzero() == 0


class PhaseTrial:
    """Add the phase objective only to decoder gradients, keeping latent training draws fixed."""

    def __init__(
        self, strength: int, seed: int, strong_texture: bool = False, relative: bool = False
    ) -> None:
        assert strength in (0, 2, 5, 10, 20)
        self.relative = relative
        self.strength = strength
        self.strong_texture = strong_texture
        base = CALIBRATION / BASE / "calibration.json"
        reference = json.loads(base.read_text())
        self.scale = reference["calibration"]["weights"]["excess"] * strength / 20
        self.data = torch.load(
            DESTINATION / f"{BASE}.pt", weights_only=True, map_location="cpu", mmap=True
        )
        assert (
            reference["weights"] == self.data["weights"]
            and reference["denoiser"] == self.data["denoiser"]
        )
        self.generator = torch.Generator().manual_seed(seed + 67121)
        self.digest = hashlib.sha256()
        self.steps = 0

    def update(self, model: torch.nn.Module, z: torch.Tensor, clean: torch.Tensor) -> None:
        """Accumulate the decoder gradient from raw [4,32,16,16] samples and their [4,3,128,128] decodes."""
        noise = torch.randn(z.shape, generator=self.generator)
        self.digest.update(noise.numpy())
        if self.strength:
            perturbed = model.reconstruct(z + SIGMA * self.data["scale"] * noise)
            delta = perturbed - clean
            auxiliary = self.scale * (
                relative_penalty(delta) if self.relative else penalty(delta, "excess")
            )
            auxiliary.backward(inputs=tuple(model.decoder.parameters()), retain_graph=True)
            if self.steps == 0:
                assert all(p.grad is None for p in model.encoder.parameters())
                assert all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.decoder.parameters()
                )
        self.steps += 1

    @torch.inference_mode()
    def evaluate(self, model: torch.nn.Module, cache: dict) -> dict:
        """Test the 192 held-out crops, the frozen original DiT's 640 codes, and exact 8 px gratings."""
        images = cache["images"][-N_TEST:]
        means = torch.cat([model.posterior(x)[0] for x in images.split(8)])
        reference = self.data["means"][-N_TEST:]
        deviation = self.data["scale"]
        drift = ((means - reference) / deviation).square().mean().sqrt()
        generator = torch.Generator().manual_seed(920)
        white = torch.randn(means.shape, generator=generator)
        clean = torch.cat([decode(model, x) for x in means.split(8)])
        psnr = -10 * (clean - (images * 0.5 + 0.5)).square().mean((1, 2, 3)).log10()
        noisy = torch.cat([decode(model, x) for x in (means + white * deviation * 0.10).split(8)])
        change = noisy - clean
        noise_psnr = -10 * change.square().mean((1, 2, 3)).log10()
        profile = summarize(gradient_profile(change, 8), phase_profile(change, 8))
        generated = torch.cat([decode(model, x) for x in self.data["generated"].split(8)])
        rgb = generated.permute(0, 2, 3, 1).mul(255).round().byte()
        images, basis = patterns()
        curves = {}
        for offset in (-3, 0, 3):
            start = OFFSETS.index(offset) * PHASES
            outputs = []
            for batch in images[start : start + PHASES].split(2):
                outputs.append(
                    decode(
                        model, encode(model, batch.contiguous(memory_format=torch.channels_last))
                    )
                )
            curves[str(offset)] = analyze(
                torch.cat(outputs), basis[start : start + PHASES]
            ).tolist()
        return dict(
            check_psnr=float(psnr.mean()),
            response_psnr=float(noise_psnr.mean()),
            profile=profile,
            frozen_jumps=measure(rgb.numpy()),
            frozen_gradient=boundary(rgb),
            code_drift=float(drift),
            gratings=curves,
        )

    def record(self, record: dict, model: torch.nn.Module) -> None:
        """Keep temporary pilot weights locally for a separate native-resolution evaluation."""
        mode, seed = record["mode"], record["seed"]
        suffix = "_texture" if self.strong_texture else ""
        tag = f"{mode}_{self.strength}_{seed}{suffix}" + ("_relative" if self.relative else "")
        temporary = DESTINATION / f"joint_{tag}.json"
        path = temporary.with_suffix(".pt")
        checkpoint = path.with_suffix(".tmp")
        torch.save(model.state_dict(), checkpoint)
        with checkpoint.open("rb") as stream:
            record["checkpoint"] = hashlib.file_digest(stream, "sha256").hexdigest()
        checkpoint.replace(path)
        record["texture"] = 2.4 if self.strong_texture else 0.6
        record["relative"] = self.relative
        write_json(temporary, record)
        self.finish(record, tag)
        temporary.unlink()

    def finish(self, record: dict, tag: str) -> None:
        """Check the parent, checkpoint and original training draw identities before exporting the metrics."""
        mode, seed = record["mode"], record["seed"]
        suffix = "_texture" if self.strong_texture else ""
        assert record.get("relative", False) == self.relative
        expected = f"{mode}_{self.strength}_{seed}{suffix}" + ("_relative" if self.relative else "")
        assert tag == expected and record["texture"] == (2.4 if self.strong_texture else 0.6)
        with (DESTINATION / f"joint_{tag}.pt").open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == record["checkpoint"]
        reference = json.loads((OUTPUT / f"{mode}_{seed}.json").read_text())
        assert all(
            record[k] == reference[k] for k in ("name", "draws", "samples", "order", "weights")
        )
        assert verify_parent(record) == self.data["weights"]
        assert self.steps == STEPS == record["points"][-1]["step"]
        after = record["points"][-1]
        assert abs(after["psnr"] - after["check_psnr"]) < 1e-4
        if not self.strength and not self.strong_texture:
            paired = np.subtract(after["per_image"], reference["points"][-1]["per_image"])
            assert abs(float(paired.mean())) < 0.005
        record.update(
            strength=self.strength,
            coefficient=self.scale,
            noise=self.digest.hexdigest(),
            denoiser=self.data["denoiser"],
        )
        write_json(FOLDER / f"{tag}.json", record)


def report(
    seed: int, strengths: list[int], strong_texture: bool = False, relative: bool = False
) -> None:
    print(
        "teacher strength PSNR VGG Gram target lastR2 class response G10 spread frozen_jumps grid drift gain8"
    )
    keys = set()
    for mode in ("weak",) if strong_texture or relative else ("raw", "weak"):
        for strength in strengths:
            suffix = ("_texture" if strong_texture else "") + ("_relative" if relative else "")
            record = json.loads((FOLDER / f"{mode}_{strength}_{seed}{suffix}.json").read_text())
            assert record["texture"] == (2.4 if strong_texture else 0.6)
            keys.add(
                tuple(
                    record[k] for k in ("draws", "samples", "order", "noise", "weights", "denoiser")
                )
            )
            end = record["points"][-1]
            print(
                mode,
                strength,
                *[
                    round(x, 5)
                    for x in [
                        *(
                            end[key]
                            for key in (
                                "psnr",
                                "lpips",
                                "gram",
                                "teacher",
                                "last",
                                "accuracy",
                                "response_psnr",
                            )
                        ),
                        end["profile"]["ratio"],
                        end["profile"]["max_min"],
                        100 * end["frozen_jumps"]["excess"],
                        end["frozen_gradient"]["boundary_vs_midpoint"],
                        end["code_drift"],
                        np.array(end["gratings"]["0"])[:, 1].mean(),
                    ]
                ],
            )
    assert len(keys) == 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("raw", "weak", "decoder"))
    parser.add_argument("--strength", nargs="+", type=int, choices=(0, 2, 5, 10, 20), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strong-texture", action="store_true")
    parser.add_argument("--relative", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    if args.relative:
        check_relative()
    if args.mode:
        for strength in args.strength:
            pilot(
                args.mode,
                args.seed,
                args.smoke,
                PhaseTrial(strength, args.seed, args.strong_texture, args.relative),
            )
    else:
        report(args.seed, args.strength, args.strong_texture, args.relative)


if __name__ == "__main__":
    main()
