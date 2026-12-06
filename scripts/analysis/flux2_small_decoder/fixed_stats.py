"""Training-free test: replace per-image GroupNorm statistics with dataset-average statistics (fixed affine norms)."""
import glob

import torch
from activations import psnr  # noqa: E402
from attribution import load_image  # noqa: E402
from decoder import load_full_decoder  # noqa: E402
from locations import ANALYSIS_DIRECTORY, COMFY, SOURCES_DIRECTORY  # noqa: E402


def main() -> None:
    import comfy.sd
    import comfy.utils
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(f"{COMFY}/models/vae/flux2-vae_small.safetensors"), dtype=torch.float32)
    model = load_full_decoder(f"{COMFY}/models/vae/flux2-vae_small.safetensors").cuda().eval()
    norms = model.decoder.norms()
    files = sorted(glob.glob(f"{SOURCES_DIRECTORY}/4klsdb_subset/hr/*.png"))
    calibration, test = files[20:36], files[6:12]
    sums = {n.name: [0.0, 0.0] for n in norms}
    for index, file in enumerate(calibration):
        size = 1024 if index % 2 else 2048
        with torch.inference_mode():
            latent = vae.encode(load_image(file, size).permute(0, 2, 3, 1)).cuda().float().clone()
        for n in norms:
            n.mode = "record"
        with torch.no_grad():
            model(latent)
        for n in norms:
            sums[n.name][0] += n.recorded[0] / len(calibration)
            sums[n.name][1] += n.recorded[1] / len(calibration)
    torch.save(sums, str(ANALYSIS_DIRECTORY / "average_stats.pt"))
    results = {}
    for file in test:
        pixels = load_image(file, 2048)
        with torch.inference_mode():
            latent = vae.encode(pixels.permute(0, 2, 3, 1)).cuda().float().clone()
        gt = pixels.cuda() * 2 - 1
        for setting in ["original", "fixed_stats", "fixed_stats_attn_off", "fixed_except_out", "fixed_except_level3_out"]:
            for n in norms:
                n.mode = "fixed"
                n.recorded = tuple(sums[n.name])
                if setting == "original" or (setting == "fixed_except_out" and n.name == "norm_out") or (setting == "fixed_except_level3_out" and (n.name == "norm_out" or n.name.startswith("up3"))):
                    n.mode = "normal"
            model.decoder.mid_block.attentions[0].enabled = setting != "fixed_stats_attn_off"
            with torch.no_grad():
                results.setdefault(setting, []).append(psnr(model(latent), gt))
    for k, v in results.items():
        print(f"{k:28s} PSNR {sum(v) / len(v):.2f}  per image {[round(x, 2) for x in v]}")


if __name__ == "__main__":
    main()
