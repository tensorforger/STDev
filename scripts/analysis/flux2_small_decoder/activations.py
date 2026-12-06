"""Activation analysis: GroupNorm input statistics (magnitudes, tile variation), residual stream / branch ratios, attention ablation quality."""
import glob

import torch
from attribution import load_image  # noqa: E402
from decoder import ResnetBlock, load_full_decoder  # noqa: E402
from locations import COMFY, SOURCES_DIRECTORY  # noqa: E402


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    return (-10 * torch.log10(((a.clamp(-1, 1) - b) / 2).pow(2).mean())).item()


def main() -> None:
    import comfy.sd
    import comfy.utils
    size, tile = 2048, 512
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(f"{COMFY}/models/vae/flux2-vae_small.safetensors"), dtype=torch.float32)
    model = load_full_decoder(f"{COMFY}/models/vae/flux2-vae_small.safetensors").cuda().eval()
    files = sorted(glob.glob(f"{SOURCES_DIRECTORY}/4klsdb_subset/hr/*.png"))[6:12]
    norm_stats: dict[str, list] = {}
    block_stats: dict[str, list] = {}
    psnrs = {"full": 0.0, "attn_off": 0.0}
    for file in files:
        pixels = load_image(file, size)
        with torch.inference_mode():
            latent = vae.encode(pixels.permute(0, 2, 3, 1)).cuda().float().clone()
        gt = pixels.cuda() * 2 - 1
        handles = []
        for norm in model.decoder.norms():
            def hook(module, inputs, output, name=norm.name):
                x = inputs[0].float()
                b, c, h, w = x.shape
                g = x.view(32, c // 32, h, w)
                full_mean = g.mean(dim=(1, 2, 3))
                full_std = g.std(dim=(1, 2, 3))
                t = h * tile // size
                tiles = g.view(32, c // 32, h // t, t, w // t, t)
                tile_mean = tiles.mean(dim=(1, 3, 5))
                tile_std = tiles.std(dim=(1, 3, 5))
                norm_stats.setdefault(name, []).append([
                    x.abs().max().item(), x.pow(2).mean().sqrt().item(),
                    ((tile_mean - full_mean[:, None, None]).abs() / full_std[:, None, None]).mean().item(),
                    (tile_std / full_std[:, None, None]).log().abs().mean().exp().item() - 1])
            handles.append(norm.register_forward_hook(hook))
        for name, module in model.decoder.named_modules():
            if isinstance(module, ResnetBlock):
                def block_hook(module, inputs, output, name=name):
                    x = inputs[0].float()
                    skip = module.conv_shortcut(x) if module.conv_shortcut is not None else x
                    block_stats.setdefault(name, []).append([(output.float() - skip).pow(2).mean().sqrt().item() / skip.pow(2).mean().sqrt().item(), output.float().pow(2).mean().sqrt().item()])
                handles.append(module.register_forward_hook(block_hook))
        with torch.no_grad():
            full = model(latent)
            for h in handles:
                h.remove()
            model.decoder.mid_block.attentions[0].enabled = False
            off = model(latent)
            model.decoder.mid_block.attentions[0].enabled = True
        psnrs["full"] += psnr(full, gt) / len(files)
        psnrs["attn_off"] += psnr(off, gt) / len(files)
    print("PSNR vs GT:", psnrs)
    print(f"{'norm input':22s} absmax  rms   tile_mean_dev/std  tile_std_ratio_dev")
    for name, v in norm_stats.items():
        t = torch.tensor(v).mean(0)
        print(f"{name:22s} {t[0]:7.1f} {t[1]:6.2f} {t[2]:8.3f} {t[3]:8.3f}")
    print(f"{'block':28s} branch/skip rms   output rms")
    for name, v in block_stats.items():
        t = torch.tensor(v).mean(0)
        print(f"{name:28s} {t[0]:6.3f} {t[1]:8.2f}")


if __name__ == "__main__":
    main()
