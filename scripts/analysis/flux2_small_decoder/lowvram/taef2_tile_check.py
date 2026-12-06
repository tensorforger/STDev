"""TAEF2 in ComfyUI: spatial alignment of a decoded latent crop vs the full decode, and the effect of its mid-block GroupNorm."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from locations import ANALYSIS_DIRECTORY, COMFY  # noqa: E402

sys.path.insert(0, COMFY)
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import torch  # noqa: E402

state = comfy.utils.load_torch_file(f"{COMFY}/models/vae_approx/taef2.safetensors")
renamed = {}
for key, value in state.items():
    part, _, index, rest = key.split(".", 3)
    renamed[f"taesd_decoder.{int(index) + 1}.{rest}" if part == "decoder" else f"taesd_encoder.{index}.{rest}"] = value
vae = comfy.sd.VAE(sd=renamed, metadata={"tae_latent_channels": 128}, dtype=torch.float32)
model = vae.first_stage_model.cuda()
latent = torch.load(ANALYSIS_DIRECTORY / "latent_4096.pt")[:, :, :128, :128].float().cuda()
print("group norms in decoder:", sum(isinstance(m, torch.nn.GroupNorm) for m in model.taesd_decoder.modules()))
with torch.no_grad():
    full = model.decode(latent)
    crop = model.decode(latent[:, :, 32:64, 32:64])
    print("full", tuple(full.shape), "crop", tuple(crop.shape))
    region = full[..., 512:1024, 512:1024]
    for dy in (-8, -4, 0, 4, 8):
        a = crop[..., 64:-64, 64:-64]
        b = full[..., 512 + 64 + dy:1024 - 64 + dy, 512 + 64:1024 - 64]
        print(f"offset {dy:3d}: mean abs {(a - b).abs().mean():.4f}")
    print("crop vs region mean color diff", (crop - region).mean((0, 2, 3)).tolist())
