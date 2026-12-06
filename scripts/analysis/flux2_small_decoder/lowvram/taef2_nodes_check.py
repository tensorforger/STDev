"""Do the third-party tiled decode nodes accept TAEF2 (ComfyUI VAE object)? 2048² latent."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib.util

from locations import ANALYSIS_DIRECTORY, COMFY, THIRD_PARTY_DIRECTORY  # noqa: E402

sys.path.insert(0, COMFY)
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import torch  # noqa: E402

THIRD = str(THIRD_PARTY_DIRECTORY)
state = comfy.utils.load_torch_file(f"{COMFY}/models/vae_approx/taef2.safetensors")
renamed = {}
for key, value in state.items():
    part, _, index, rest = key.split(".", 3)
    renamed[f"taesd_decoder.{int(index) + 1}.{rest}" if part == "decoder" else f"taesd_encoder.{index}.{rest}"] = value
vae = comfy.sd.VAE(sd=renamed, metadata={"tae_latent_channels": 128})
latent = torch.load(ANALYSIS_DIRECTORY / "latent_4096.pt")[:, :, :128, :128].float()


def load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


with torch.inference_mode():
    print("native VAEDecode:", tuple(vae.decode(latent).shape))
    print("native VAEDecodeTiled 512/64:", tuple(vae.decode_tiled(latent, tile_x=32, tile_y=32, overlap=4).shape))
    try:
        tiled_vae = load("dazzle_tiled_vae", f"{THIRD}/Dazzle-ComfyUI-TiledDiffusion/tiled_vae.py")
        out = tiled_vae.VAEDecodeTiled_TiledDiffusion().process(samples={"samples": latent}, vae=vae, tile_size=512, fast=True)[0]
        print("Dazzle Tiled VAE:", tuple(out.shape))
    except Exception as error:
        print("Dazzle Tiled VAE: FAILED", repr(error)[:200])
    try:
        tbg = load("tbg_nodes", f"{THIRD}/ComfyUI-TBG-Takeaways/tbg_nodes.py")
        out = tbg.VAEDecodeColorFix().decode(vae, {"samples": latent})[0]
        print("TBG ColorFix:", tuple(out.shape))
    except Exception as error:
        print("TBG ColorFix: FAILED", repr(error)[:200])
