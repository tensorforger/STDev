"""Which GroupNorm / attention causes tiled-decode color shift: tile decodes with selected layers local, others global."""
import glob
import sys

import numpy as np
import torch
from decoder import Attention, load_full_decoder  # noqa: E402
from locations import COMFY, SOURCES_DIRECTORY  # noqa: E402
from PIL import Image

sys.path.insert(0, COMFY)


def load_image(path: str, size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    w, h = image.size
    side = min(w, h)
    image = image.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side)).resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.array(image)).float().div(255).permute(2, 0, 1)[None]


def main() -> None:
    size, tile, margin = 2048, 512, 64
    import comfy.sd
    import comfy.utils
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(f"{COMFY}/models/vae/flux2-vae_small.safetensors"), dtype=torch.float32)
    model = load_full_decoder(f"{COMFY}/models/vae/flux2-vae_small.safetensors").cuda().eval()
    norms = model.decoder.norms()
    attention: Attention = model.decoder.mid_block.attentions[0]
    files = sorted(glob.glob(f"{SOURCES_DIRECTORY}/4klsdb_subset/hr/*.png"))[:6]
    configs = {"all_global": [], "all_local": [n.name for n in norms] + ["attn"], "attn_only": ["attn"],
               "attn_off_global_norms": ["attn_off"], "attn_off_all_local": [n.name for n in norms] + ["attn_off"]}
    for n in norms:
        configs[n.name] = [n.name]
    groups = {"mid": [n.name for n in norms if n.name.startswith("mid")], "up0": [n.name for n in norms if n.name.startswith("up0")],
              "up1": [n.name for n in norms if n.name.startswith("up1")], "up2": [n.name for n in norms if n.name.startswith("up2")],
              "up3": [n.name for n in norms if n.name.startswith("up3")]}
    for k, v in groups.items():
        configs["group_" + k] = v
    sums: dict[str, list[float]] = {k: [0.0, 0.0] for k in configs}
    count = 0
    gt_errors = [0.0, 0.0]
    for file in files:
        pixels = load_image(file, size)
        with torch.inference_mode():
            latent = vae.encode(pixels.permute(0, 2, 3, 1)).cuda().float()
        latent = latent.clone()
        with torch.no_grad():
            z = model.post_quant_conv(model.unnormalize(latent))
            for n in norms:
                n.mode = "record"
            delta = {}

            def attn_record(module, inp, out):
                delta["full"] = (out - inp[0]).detach()
            handle = attention.register_forward_hook(attn_record)
            full = model.decoder(z)
            handle.remove()
            stats = {n.name: n.recorded for n in norms}
            gt = pixels.cuda() * 2 - 1
            gt_errors[0] += (full - gt).abs().mean().item()
            for name, local_set in configs.items():
                tiled = torch.zeros_like(full)
                for ty in range(0, size, tile):
                    for tx in range(0, size, tile):
                        lz = z[:, :, ty // 8:(ty + tile) // 8, tx // 8:(tx + tile) // 8]
                        for n in norms:
                            if n.name in local_set:
                                n.mode = "normal"
                            else:
                                n.mode = "fixed"
                                n.recorded = stats[n.name]
                        attention.enabled = "attn_off" not in local_set
                        handle = None
                        if "attn" not in local_set and attention.enabled:
                            crop = delta["full"][:, :, ty // 8:(ty + tile) // 8, tx // 8:(tx + tile) // 8]
                            handle = attention.register_forward_hook(lambda m, i, o, crop=crop: i[0] + crop)
                        tiled[:, :, ty:ty + tile, tx:tx + tile] = model.decoder(lz)
                        if handle is not None:
                            handle.remove()
                        attention.enabled = True
                diff = (tiled - full).view(1, 3, size // tile, tile, size // tile, tile)[:, :, :, margin:-margin, :, margin:-margin]
                sums[name][0] += diff.abs().mean().item()
                sums[name][1] += diff.mean(dim=(3, 5)).abs().mean().item()
                if name == "all_local":
                    gt_errors[1] += (tiled - gt).abs().mean().item()
        count += 1
        print("done", file, flush=True)
    print(f"vs ground truth (mean abs, [-1,1] scale): full {gt_errors[0] / count:.4f}, all-local tiles {gt_errors[1] / count:.4f}")
    print(f"{'config':28s} interior_mean_abs  tile_mean_color_shift   ([-1,1] scale, vs full decode)")
    for name, (a, b) in sums.items():
        print(f"{name:28s} {a / count:.5f}   {b / count:.5f}")


if __name__ == "__main__":
    main()
