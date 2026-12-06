"""Feasibility probe: distill the original small decoder into the exactly-local effective decoder (fixed affine norms, no attention)."""
import argparse
import glob
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from decoder import load_full_decoder  # noqa: E402
from local_decoder import build_local_decoder  # noqa: E402
from locations import ANALYSIS_DIRECTORY, COMFY, ROOT  # noqa: E402
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

SMALL = f"{COMFY}/models/vae/flux2-vae_small.safetensors"


class Crops(Dataset):
    """Random crops (after a random downscale) of high resolution photos, pixels [3, S, S] in [0...1]."""

    def __init__(self, files: list[str], size: int) -> None:
        self.files = files
        self.size = size

    def __len__(self) -> int:
        return 10**7

    def __getitem__(self, index: int) -> torch.Tensor:
        rng = random.Random(index * 7919 + int(time.time() * 1000) % 100000)
        image = Image.open(self.files[rng.randrange(len(self.files))]).convert("RGB")
        w, h = image.size
        low = max(self.size / min(w, h), 0.35)
        scale = rng.uniform(low, max(low, 1.0))
        if scale != 1.0:
            image = image.resize((max(self.size, round(w * scale)), max(self.size, round(h * scale))), Image.BICUBIC)
        w, h = image.size
        x, y = rng.randrange(w - self.size + 1), rng.randrange(h - self.size + 1)
        crop = np.asarray(image.crop((x, y, x + self.size, y + self.size)))
        return torch.from_numpy(crop.copy()).permute(2, 0, 1).float() / 255


def build_encoder() -> torch.nn.Module:
    from diffusers.models import AutoencoderKLFlux2
    model = AutoencoderKLFlux2.from_pretrained(f"{ROOT}/models/FLUX.2-klein-4B/vae")
    state = load_file(SMALL)
    model.load_state_dict({k: v for k, v in state.items() if k.startswith("encoder") or k.startswith("quant_conv")}, strict=False)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--init", default="pruned", choices=["pruned", "local_ckpt"])
    parser.add_argument("--output", default="probe")
    parser.add_argument("--full-width", action="store_true")
    parser.add_argument("--init-state", default=str(ANALYSIS_DIRECTORY / "local_init_state.pt"))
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
    student = build_local_decoder(args.full_width).to(device)
    student.load_state_dict(torch.load(args.init_state))
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    eval_files = sorted(glob.glob(f"{ROOT}/data/sources/4klsdb_subset/hr/*.png"))[6:12]

    @torch.no_grad()
    def encode(pixels: torch.Tensor) -> torch.Tensor:
        return encoder.encode((pixels * 2 - 1).to(torch.bfloat16)).latent_dist.mean.float()

    @torch.no_grad()
    def evaluate() -> dict[str, float]:
        student.eval()
        result = {"student_gt": 0.0, "teacher_gt": 0.0, "student_teacher": 0.0}
        for file in eval_files:
            image = Image.open(file).convert("RGB")
            w, h = image.size
            side = min(w, h)
            image = image.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side)).resize((1024, 1024), Image.LANCZOS)
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float().div(255).to(device)
            latent = encode(pixels)
            with torch.autocast("cuda", torch.bfloat16):
                s = student.forward_raw(latent).float().clamp(-1, 1)
                t = teacher.forward_raw(latent).float().clamp(-1, 1)
            gt = pixels * 2 - 1

            def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
                return (-10 * torch.log10(((a - b) / 2).pow(2).mean())).item() / len(eval_files)
            result["student_gt"] += psnr(s, gt)
            result["teacher_gt"] += psnr(t, gt)
            result["student_teacher"] += psnr(s, t)
        student.train()
        return result

    print("init", evaluate(), flush=True)
    start = time.time()
    total = args.minutes * 60
    step = 0
    for pixels in loader:
        elapsed = time.time() - start
        if elapsed > total:
            break
        progress = elapsed / total
        lr = args.lr * min(1.0, step / 200) * (1.0 if progress < 0.6 else max(0.0, (1 - progress) / 0.4))
        for group in optimizer.param_groups:
            group["lr"] = lr
        pixels = pixels.to(device, non_blocking=True)
        latent = encode(pixels)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            target = teacher.forward_raw(latent).float()
        with torch.autocast("cuda", torch.bfloat16):
            output = student.forward_raw(latent).float()
        gt = pixels * 2 - 1
        loss = F.l1_loss(output, target) + 0.25 * F.l1_loss(output, gt) + F.mse_loss(output, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % 200 == 0:
            print(f"step {step} t {elapsed / 60:.1f}m loss {loss.item():.4f} lr {lr:.2e}", flush=True)
        if step % 2000 == 0:
            print("eval", step, evaluate(), flush=True)
    print("final", step, evaluate(), flush=True)
    torch.save(student.state_dict(), f"{args.output}_state.pt")


if __name__ == "__main__":
    main()
