"""Decode the official FLUX.2 DiT draws through different decoder weights."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from stdev.paths import MODELS_DIRECTORY
from stdev.vaes.flux_2_vae import Flux2VAE

sys.path.insert(0, str(Path(__file__).parent))
from common import IMAGES, RESULTS, cache_file, get_vae, write_json
from dit import DiT
from metrics import Evaluator
from train import evaluate


class RawDecoder(torch.nn.Module):
    """Map original FLUX.2 wrapper coordinates to the corresponding raw latent values."""

    def __init__(self, source: Flux2VAE, target: torch.nn.Module) -> None:
        super().__init__()
        self.register_buffer("center", source.mean)
        self.register_buffer("scale", source.std)
        self.target = target

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """[B,32,1,16,16] wrapped FLUX.2 means to [B,3,128,128] decoded RGB on the [0,1] scale."""
        inputs = Flux2VAE.patchify_latents(codes[:, :, 0])
        raw = Flux2VAE.unpatchify_latents(inputs * self.scale + self.center).bfloat16()
        if isinstance(self.target, Flux2VAE):
            output = self.target.model.decode(raw, return_dict=False)[0]
            return (output.float() + 1) / 2
        return self.target.decode(raw.unsqueeze(2))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("decoder", help="flux2, flux2_small, initial8, or a local FLUX.2 fine-tune")
    parser.add_argument("--minute", type=int, choices=(5, 10, 15, 20, 25, 30), default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    name = args.decoder
    assert name.isalnum() or name == "flux2_small"
    source = get_vae("flux2")
    if name == "flux2":
        target = source
    elif name == "flux2_small":
        target = Flux2VAE(
            str(MODELS_DIRECTORY / "FLUX.2-small-decoder"), device="cuda", dtype=torch.bfloat16
        )
        for group in ("encoder", "quant_conv"):
            original = getattr(source.model, group).state_dict()
            replacement = getattr(target.model, group).state_dict()
            assert original.keys() == replacement.keys()
            assert all(torch.equal(value, replacement[key]) for key, value in original.items())
    else:
        target = get_vae(name)
        assert type(target).__name__ == "LocalFlux"
    data = torch.load(cache_file("flux2"), weights_only=True, map_location="cuda")
    data["vae"] = f"flux2_into_{name}"
    decoder = RawDecoder(source, target).eval()
    model = DiT().cuda().eval()
    path = RESULTS / "flux2" / f"{args.minute:02d}min.pt"
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cuda"))
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    directory = "decoder_smoke" if args.smoke else "decoder"
    output = RESULTS / directory / name
    output.mkdir(exist_ok=True, parents=True)
    reference = json.loads((RESULTS / "flux2" / "metrics.json").read_text())["points"][
        args.minute // 5 - 1
    ]
    result = evaluate(
        data,
        decoder,
        Evaluator(),
        output,
        IMAGES / directory,
        args.minute,
        args.smoke,
        model,
        check_edges=True,
    )
    if not args.smoke:
        assert (
            result["samples"] == reference["samples"]
            and reference["sampling_seed"] == result["sampling_seed"]
        )
        assert result["shift"] == reference["shift"]
    result.update(source="flux2", target=name, minute=args.minute, sha256=digest, smoke=args.smoke)
    write_json(output / f"{args.minute:02d}min.json", result)
    print(
        name,
        args.minute,
        "FID",
        result["fid"],
        "KID",
        result["kid"],
        "acc",
        result["class_accuracy"],
        "excess",
        result["coherent_jumps"]["excess"],
    )


if __name__ == "__main__":
    main()
