"""Export a trained effective local decoder state to a ComfyUI VAE file (anchored GroupNorms) and check it."""
import glob
import sys

import torch
from activations import psnr  # noqa: E402
from attribution import load_image  # noqa: E402
from decoder import load_full_decoder  # noqa: E402
from local_decoder import build_local_decoder, calibrate_anchors, export_comfy  # noqa: E402
from locations import COMFY, SOURCES_DIRECTORY  # noqa: E402
from safetensors.torch import load_file, save_file


def main() -> None:
    import comfy.sd
    import comfy.utils
    state_path, output, ratio = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 32.0
    path = f"{COMFY}/models/vae/flux2-vae_small.safetensors"
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(path), dtype=torch.float32)
    files = sorted(glob.glob(f"{SOURCES_DIRECTORY}/4klsdb_subset/hr/*.png"))
    latents = []
    for file in files[20:24]:
        with torch.inference_mode():
            latents.append(vae.encode(load_image(file, 1024).permute(0, 2, 3, 1)).cuda().float().clone())
    local = build_local_decoder().cuda().eval()
    local.load_state_dict(torch.load(state_path))
    with torch.no_grad():
        scales, energy = calibrate_anchors(local, latents, ratio)
    state = export_comfy(local.cpu(), load_file(path), scales, energy)
    save_file({k: v.contiguous() for k, v in state.items()}, output)
    local.cuda()
    exported = load_full_decoder(output).cuda().eval()
    original = load_full_decoder(path).cuda().eval()
    for file in files[6:9]:
        pixels = load_image(file, 2048)
        with torch.inference_mode():
            latent = vae.encode(pixels.permute(0, 2, 3, 1)).cuda().float().clone()
        with torch.no_grad():
            a, b, o = local(latent), exported(latent), original(latent)
        gt = pixels.cuda() * 2 - 1
        print(f"{file.split('/')[-1]}: effective vs GT {psnr(a, gt):.2f}, original vs GT {psnr(o, gt):.2f}, exported vs effective {psnr(b, a):.2f}")


if __name__ == "__main__":
    main()
