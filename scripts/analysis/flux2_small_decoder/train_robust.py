"""Option B probe: fine-tune the unchanged small decoder so tiles decoded with their own GroupNorm statistics match the
teacher's whole-image decode (no structure change, attention kept)."""
import argparse
import glob
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from decoder import load_full_decoder  # noqa: E402
from locations import ROOT  # noqa: E402
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from train_local import SMALL, Crops, build_encoder  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--full-weight", type=float, default=1.0)
    parser.add_argument("--output", default="robust20")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    files = sorted(glob.glob(f"{ROOT}/data/sources/relaion_high_resolution_subset/*"))[:9000]
    files += sorted(glob.glob(f"{ROOT}/data/sources/4klsdb_subset/hr/*.png"))[40:] * 20
    loader = DataLoader(Crops(files, args.size), batch_size=args.batch, num_workers=14, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    encoder = build_encoder().to(device, torch.bfloat16).eval().requires_grad_(False)
    teacher = load_full_decoder(SMALL).to(device).eval().requires_grad_(False)
    student = load_full_decoder(SMALL).to(device).train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    eval_files = sorted(glob.glob(f"{ROOT}/data/sources/4klsdb_subset/hr/*.png"))[6:12]
    rng = random.Random(0)

    @torch.no_grad()
    def encode(pixels: torch.Tensor) -> torch.Tensor:
        return encoder.encode((pixels * 2 - 1).to(torch.bfloat16)).latent_dist.mean.float()

    @torch.no_grad()
    def evaluate(model: torch.nn.Module) -> dict[str, float]:
        """Full-decode PSNR vs GT; 512 px non-overlapping tiles vs the model's own full decode (64 px margin)."""
        model.eval()
        size, tile, margin = 1536, 512, 64
        result = {"full_psnr_gt": 0.0, "tile_vs_full_mean_abs": 0.0, "tile_color_shift": 0.0, "tiled_psnr_gt": 0.0}
        for file in eval_files:
            image = Image.open(file).convert("RGB")
            w, h = image.size
            side = min(w, h)
            image = image.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side)).resize((size, size), Image.LANCZOS)
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float().div(255).to(device)
            latent = encode(pixels)
            gt = pixels * 2 - 1
            with torch.autocast("cuda", torch.bfloat16):
                full = model.forward_raw(latent).float().clamp(-1, 1)
                tiled = torch.zeros_like(full)
                for y in range(0, size, tile):
                    for x in range(0, size, tile):
                        tiled[..., y:y + tile, x:x + tile] = model.forward_raw(latent[..., y // 8:(y + tile) // 8, x // 8:(x + tile) // 8]).float().clamp(-1, 1)
            n = len(eval_files)
            result["full_psnr_gt"] += (-10 * torch.log10(((full - gt) / 2).pow(2).mean())).item() / n
            result["tiled_psnr_gt"] += (-10 * torch.log10(((tiled - gt) / 2).pow(2).mean())).item() / n
            d = (tiled - full).view(1, 3, size // tile, tile, size // tile, tile)[:, :, :, margin:-margin, :, margin:-margin]
            result["tile_vs_full_mean_abs"] += d.abs().mean().item() / n
            result["tile_color_shift"] += d.mean(dim=(3, 5)).abs().mean().item() / n
        model.train()
        return {k: round(v, 5) for k, v in result.items()}

    print("teacher", evaluate(teacher), flush=True)
    start = time.time()
    total = args.minutes * 60
    step = 0
    for pixels in loader:
        elapsed = time.time() - start
        if elapsed > total:
            break
        progress = elapsed / total
        lr = args.lr * min(1.0, step / 100) * (1.0 if progress < 0.6 else max(0.0, (1 - progress) / 0.4))
        for group in optimizer.param_groups:
            group["lr"] = lr
        pixels = pixels.to(device, non_blocking=True)
        latent = encode(pixels)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            target = teacher.forward_raw(latent).float()
        latent_size = latent.shape[-1]
        tile = rng.choice([32, 40, 48, 56, 64])
        loss_tile = 0.0
        optimizer.zero_grad(set_to_none=True)
        for b in range(latent.shape[0]):
            y, x = rng.randrange(latent_size - tile + 1), rng.randrange(latent_size - tile + 1)
            with torch.autocast("cuda", torch.bfloat16):
                output = student.forward_raw(latent[b:b + 1, :, y:y + tile, x:x + tile]).float()
            crop = target[b:b + 1, :, y * 8:(y + tile) * 8, x * 8:(x + tile) * 8]
            loss = (F.l1_loss(output, crop) + F.mse_loss(output, crop)) / latent.shape[0]
            loss.backward()
            loss_tile += loss.item()
        with torch.autocast("cuda", torch.bfloat16):
            output_full = student.forward_raw(latent).float()
        loss_full = F.l1_loss(output_full, target) + F.mse_loss(output_full, target)
        (args.full_weight * loss_full).backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % 200 == 0:
            print(f"step {step} t {elapsed / 60:.1f}m tile {float(loss_tile):.4f} full {loss_full.item():.4f} lr {lr:.2e}", flush=True)
        if step % 1500 == 0:
            print("eval", step, evaluate(student), flush=True)
    print("final", step, evaluate(student), flush=True)
    state = load_file(SMALL)
    own = student.state_dict()
    for key, value in own.items():
        if key.startswith("decoder.") or key.startswith("post_quant_conv."):
            state[key] = value.detach().float().cpu().contiguous()
    save_file(state, f"{args.output}.safetensors")


if __name__ == "__main__":
    main()
