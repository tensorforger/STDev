"""Training-free init of the local decoder, export to a ComfyUI file, and check that the export reproduces it."""
import glob
import sys

import torch
from activations import psnr  # noqa: E402
from attribution import load_image  # noqa: E402
from decoder import load_full_decoder  # noqa: E402
from local_decoder import build_local_decoder, calibrate_anchors, export_comfy, init_from_original  # noqa: E402
from locations import ANALYSIS_DIRECTORY, COMFY, SOURCES_DIRECTORY  # noqa: E402
from safetensors.torch import load_file, save_file


def main() -> None:
    import comfy.sd
    import comfy.utils
    path = f"{COMFY}/models/vae/flux2-vae_small.safetensors"
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(path), dtype=torch.float32)
    original = load_full_decoder(path).cuda().eval()
    files = sorted(glob.glob(f"{SOURCES_DIRECTORY}/4klsdb_subset/hr/*.png"))
    latents = []
    for file in files[20:24]:
        with torch.inference_mode():
            latents.append(vae.encode(load_image(file, 1024).permute(0, 2, 3, 1)).cuda().float().clone())
    local = build_local_decoder().cuda().eval()
    with torch.no_grad():
        init_from_original(local, original, torch.load(str(ANALYSIS_DIRECTORY / "average_stats.pt")), latents)
        import os
        scales, energy = calibrate_anchors(local, latents, float(os.environ.get("ANCHOR_RATIO", "128")))
    print("anchor scales", scales)
    torch.save(local.state_dict(), str(ANALYSIS_DIRECTORY / "local_init_state.pt"))
    state = export_comfy(local.cpu(), load_file(path), scales, energy)
    save_file({k: v.contiguous() for k, v in state.items()}, sys.argv[1])
    local.cuda()
    exported = load_full_decoder(sys.argv[1]).cuda().eval()
    pixels = load_image(files[7], 2048)
    with torch.inference_mode():
        latent = vae.encode(pixels.permute(0, 2, 3, 1)).cuda().float().clone()
    with torch.no_grad():
        a = local(latent)
        b = exported(latent)
        b_tile = exported(latent[:, :, :64, :64])
    gt = pixels.cuda() * 2 - 1
    print("PSNR effective vs GT", psnr(a, gt), "exported(fp32 GroupNorm) vs effective", psnr(b, a))
    print("tile vs full max abs (interior)", (b_tile[..., 128:-128, 128:-128] - b[..., 128:896, 128:896]).abs().max().item())


if __name__ == "__main__":
    main()
