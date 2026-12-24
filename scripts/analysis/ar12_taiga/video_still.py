"""Compare temporal extensions of one training code using fixed H3 video reference weights."""

import hashlib
import json
import sys

import numpy as np
import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLMiniMaxH3
from torch import Tensor

from stdev.paths import RESEARCH_DIRECTORY
from stdev.vaes.minimax_h3_image_vae import IMAGENET_MEAN, IMAGENET_STD
from stdev.weights import weight_path

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from photos import RGB, TAIGA
from references import video_weights


@torch.inference_mode()
def probe(name: str) -> None:
    torch.set_num_threads(22)
    torch.set_num_interop_threads(1)
    samples = [r for i, r in json.loads((TAIGA / "index.json").read_text())[:4]]
    x = torch.tensor(
        np.load(TAIGA / "h3_000.npy", mmap_mode="r")[samples, :, 24:40, 24:40], dtype=torch.float32
    )
    y = (
        torch.tensor(
            np.load(RGB / "000.npy", mmap_mode="r")[samples, 384:640, 384:640], dtype=torch.float32
        ).permute(0, 3, 1, 2)
        / 255
    )
    code = weight_path("h3_video_config")
    sol = name == "h3_sol"
    if sol:
        path = weight_path(name)
        files = sorted((path.parent / "code" / "sol_h3_vae").glob("*.py"))
        digest = hashlib.sha256(
            b"".join(f.name.encode() + f.read_bytes() for f in files)
        ).hexdigest()
        if digest != "aabcbb5e78b560ac1db62d95cfd98d6d27086e8ca5346652a78d70ccb0ee6621":
            raise ValueError(digest)
        sys.path.append(str(path.parent / "code"))
        from sol_h3_vae import SolH3VAEDecoder

        model = SolH3VAEDecoder(code, path, engine="ref", device="cpu")
    else:
        with init_empty_weights():
            model = AutoencoderKLMiniMaxH3.from_config(json.loads(code.read_text()))
        del model.encoder, model.quant_conv
        model.load_state_dict(video_weights(name), assign=True, strict=True)
        model.requires_grad_(False).eval()
        for key, p in model.named_parameters():
            keep = bool(set(key.split(".")).intersection(model._keep_in_fp32_modules))
            p.data = p.data.to(dtype=torch.float32 if keep else torch.bfloat16)
        mean = torch.tensor(model.config.latents_mean).view(1, -1, 1, 1, 1)
        std = torch.tensor(model.config.latents_std).view(1, -1, 1, 1, 1)
        center = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        scale = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    def render(block: Tensor) -> Tensor:
        """[B,24,T,16,16] means to first valid [B,3,256,256] unit RGB."""
        if sol:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                rgb = model.model(block.transpose(1, 2)).float()
                return model.processor.revert_tensor(rgb)[:, :, 0].float()
        z = (block * std + mean).bfloat16()
        pixels = model.decoder(model.post_quant_conv(z))
        return pixels[:, :, 3].float() * scale + center

    for length in (1, 2, 3, 5):
        for padding in ("repeat", "zero") if length > 1 else ("repeat",):
            z = x.unsqueeze(2).repeat(1, 1, length, 1, 1)
            if padding == "zero":
                z[:, :, 1:] = 0
            batch = 1 if sol else len(z)
            pred = torch.cat([render(chunk) for chunk in z.split(batch)])
            psnr = -10 * (pred.clamp(0, 1) - y).square().mean((1, 2, 3)).log10()
            print(name, length, padding, float(psnr.mean()), psnr.tolist(), flush=True)


if __name__ == "__main__":
    probe(sys.argv[1])
