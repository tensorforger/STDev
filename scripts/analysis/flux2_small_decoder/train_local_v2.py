"""
Option A v2: distill the original FLUX.2 small decoder into the exactly-local (anchored) effective decoder.

v2 changes: whole images (0.5-2 MP, any aspect ratio) are encoded whole and decoded whole by the teacher (whole-image
statistics, consistent tone targets); the student decodes random crops of their latents; low-pass L1 to the ground
truth for tone; low-pass drift metric in the evaluation.

Losses (all teacher <-> student, no GAN): pixel L1 + MSE, Laplacian pyramid L1, representation alignment of the two
full-resolution normalized features (teacher's whole-image GroupNorm outputs feeding conv_out and the first full-res
block, through learned 1x1 projectors), LPIPS-VGG at low weight after 25% of the run. Context crops: the student decodes
a latent sub-crop, the target is the teacher decode of the whole context, cropped (tile borders trained as interior).
"""
import argparse
import glob
import json
import random
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from decoder import load_full_decoder  # noqa: E402
from local_decoder import build_local_decoder  # noqa: E402
from locations import ROOT  # noqa: E402
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from train_local import SMALL, build_encoder  # noqa: E402

ALIGN_LAYERS = {"decoder.conv_norm_out": (32, 96), "decoder.up_blocks.3.resnets.0.norm1": (128, 192)}


class WholeImages(torch.utils.data.Dataset):
    """Whole images resized to a random area of 0.5-2 MP (aspect ratio kept, sides multiples of 16): [3, H, W] in [0...1]."""

    def __init__(self, files: list[str]) -> None:
        self.files = files

    def __len__(self) -> int:
        return 10**7

    def __getitem__(self, index: int) -> torch.Tensor:
        rng = random.Random(index * 7919 + int(time.time() * 1000) % 100000)
        image = Image.open(self.files[rng.randrange(len(self.files))]).convert("RGB")
        w, h = image.size
        area = rng.choice([0.5, 1.0, 1.5, 2.0]) * 2**20
        scale = min(1.0, (area / (w * h)) ** 0.5)
        width, height = max(768, round(w * scale) // 16 * 16), max(768, round(h * scale) // 16 * 16)
        if (width, height) != (w, h):
            image = image.resize((width, height), Image.BICUBIC if scale >= 1.0 else Image.LANCZOS)
        return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255


def laplacian_pyramid(image: torch.Tensor, levels: int = 5) -> list[torch.Tensor]:
    """
    args:
        image: [B, 3, H, W]
    returns:
        bands: list of [B, 3, H / 2^i, W / 2^i] band-pass images, last one the low-pass residual
    """
    bands = []
    current = image
    for _ in range(levels - 1):
        down = F.avg_pool2d(current, 2)
        bands.append(current - F.interpolate(down, scale_factor=2.0, mode="bilinear", align_corners=False))
        current = down
    bands.append(current)
    return bands


def grid_energy(image: torch.Tensor) -> torch.Tensor:
    """
    Spectral power at the 8 px lattice frequencies (multiples of 1/8 cycles per pixel, DC excluded).
    args:
        image: [B, 3, N, N]
    returns:
        energy: [B]
    """
    gray = image.mean(1)
    power = torch.fft.rfft2(gray).abs().pow(2)
    n = gray.shape[-1]
    step = n // 8
    rows = torch.arange(0, n, step, device=image.device)
    cols = torch.arange(0, n // 2 + 1, step, device=image.device)
    peaks = power[:, rows][:, :, cols]
    return peaks.flatten(1).sum(1) - peaks[:, 0, 0]


class FeatureCapture:
    def __init__(self, model: nn.Module, names: list[str]) -> None:
        self.features: dict[str, torch.Tensor] = {}
        self.handles = [model.get_submodule(name).register_forward_hook(self._hook(name)) for name in names]

    def _hook(self, name: str):
        def hook(module, inputs, output):
            self.features[name] = output
        return hook


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="flux2_small_decoder_local_v2")
    parser.add_argument("--minutes", type=float, default=240)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--context", type=int, default=768)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--init-state", default=f"{ROOT}/outputs/training/flux2_small_decoder_local_v1/snapshots/final.pt")
    parser.add_argument("--tone-weight", type=float, default=1.0)
    parser.add_argument("--align-weight", type=float, default=0.05)
    parser.add_argument("--laplacian-weight", type=float, default=1.0)
    parser.add_argument("--lpips-weight", type=float, default=0.1)
    parser.add_argument("--lpips-start", type=float, default=0.0)
    parser.add_argument("--eval-minutes", type=float, default=30)
    args = parser.parse_args()
    run = Path(ROOT) / "outputs" / "training" / args.run
    for sub in ("snapshots", "logs", "control", "evaluations"):
        (run / sub).mkdir(parents=True, exist_ok=True)
    (run / "logs" / "config.json").write_text(json.dumps(vars(args), indent=2))
    log_file = open(run / "logs" / "train.log", "a")

    def log(message: str) -> None:
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    files = sorted(glob.glob(f"{ROOT}/data/sources/relaion_high_resolution_subset/*"))[:9000]
    files += sorted(glob.glob(f"{ROOT}/data/sources/4klsdb_subset/hr/*.png"))[40:] * 20
    loader = DataLoader(WholeImages(files), batch_size=None, num_workers=16, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    encoder = build_encoder().to(device, torch.bfloat16).eval().requires_grad_(False)
    teacher = load_full_decoder(SMALL).to(device).eval().requires_grad_(False)
    student = build_local_decoder().to(device)
    student.load_state_dict(torch.load(args.init_state))
    projectors = nn.ModuleDict({name.replace(".", "_"): nn.Conv2d(s, t, 1) for name, (s, t) in ALIGN_LAYERS.items()}).to(device)
    teacher_capture = FeatureCapture(teacher, list(ALIGN_LAYERS))
    student_capture = FeatureCapture(student, list(ALIGN_LAYERS))
    perceptual = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(list(student.parameters()) + list(projectors.parameters()), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    eval_files = sorted(glob.glob(f"{ROOT}/data/sources/4klsdb_subset/hr/*.png"))[6:12]
    rng = random.Random(1)

    @torch.no_grad()
    def encode(pixels: torch.Tensor) -> torch.Tensor:
        return encoder.encode((pixels * 2 - 1).to(torch.bfloat16)).latent_dist.mean.float()

    @torch.no_grad()
    def evaluate(step: int) -> dict[str, float]:
        student.eval()
        n = len(eval_files)
        result = {"student_gt": 0.0, "teacher_gt": 0.0, "student_teacher": 0.0, "lpips_teacher": 0.0, "grid_ratio": 0.0, "lowpass_drift": 0.0,
                  "border_0px": 0.0, "border_32px": 0.0, "border_64px": 0.0}
        for index, file in enumerate(eval_files):
            image = Image.open(file).convert("RGB")
            w, h = image.size
            side = min(w, h)
            image = image.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side)).resize((1024, 1024), Image.LANCZOS)
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float().div(255).to(device)
            latent = encode(pixels)
            with torch.autocast("cuda", torch.bfloat16):
                s = student.forward_raw(latent).float().clamp(-1, 1)
                t = teacher.forward_raw(latent).float().clamp(-1, 1)
                tile = student.forward_raw(latent[..., 32:96, 32:96]).float().clamp(-1, 1)
            gt = pixels * 2 - 1

            def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
                return (-10 * torch.log10(((a - b) / 2).pow(2).mean())).item() / n
            result["student_gt"] += psnr(s, gt)
            result["teacher_gt"] += psnr(t, gt)
            result["student_teacher"] += psnr(s, t)
            result["lpips_teacher"] += perceptual(s, t).mean().item() / n
            result["grid_ratio"] += (grid_energy(s) / grid_energy(t)).item() / n
            result["lowpass_drift"] += (F.avg_pool2d(s, 32) - F.avg_pool2d(t, 32)).abs().mean().item() / 2 / n
            difference = (tile - s[..., 256:768, 256:768]).abs()
            for margin in (0, 32, 64):
                inner = difference[..., margin:512 - margin, margin:512 - margin] if margin else difference
                result[f"border_{margin}px"] += inner.mean().item() / n
            if index < 2:
                crop = torch.cat([t[0, :, 256:768, 256:768], s[0, :, 256:768, 256:768]], dim=2)
                Image.fromarray(((crop.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().astype(np.uint8)).save(run / "evaluations" / f"step{step:06d}_{index}_teacher_student.png")
        student.train()
        return {k: round(v, 5) for k, v in result.items()}

    log(f"init {json.dumps(evaluate(0))}")
    start = time.time()
    total = args.minutes * 60
    next_eval = args.eval_minutes * 60
    step = 0
    sizes = [48, 56, 64, 72, 80]
    for pixels in loader:
        elapsed = time.time() - start
        if elapsed > total or (run / "control" / "stop").exists():
            break
        progress = elapsed / total
        lr = args.lr * min(1.0, step / 200) * (1.0 if progress < 0.6 else max(0.0, (1 - progress) / 0.4))
        for group in optimizer.param_groups:
            group["lr"] = lr
        lpips_weight = args.lpips_weight if progress >= args.lpips_start else 0.0
        pixels = pixels.to(device, non_blocking=True)[None]
        latent = encode(pixels)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            target_full = teacher.forward_raw(latent)
        teacher_features = teacher_capture.features
        latent_height, latent_width = latent.shape[-2:]
        size = min(rng.choice(sizes), latent_height, latent_width)
        crops, targets, features, ground_truth = [], [], {name: [] for name in ALIGN_LAYERS}, []
        for _ in range(args.batch):
            y, x = rng.randrange(latent_height - size + 1), rng.randrange(latent_width - size + 1)
            region = (slice(None), slice(None), slice(y * 8, (y + size) * 8), slice(x * 8, (x + size) * 8))
            crops.append(latent[:, :, y:y + size, x:x + size])
            targets.append(target_full[region].float())
            ground_truth.append(pixels[region] * 2 - 1)
            for name in ALIGN_LAYERS:
                features[name].append(teacher_features[name][region])
        del target_full, teacher_features
        teacher_capture.features = {}
        target = torch.cat(targets)
        gt = torch.cat(ground_truth)
        with torch.autocast("cuda", torch.bfloat16):
            output = student.forward_raw(torch.cat(crops)).float()
            align = 0.0
            window = 256
            wy, wx = rng.randrange(size * 8 - window + 1), rng.randrange(size * 8 - window + 1)
            for name in ALIGN_LAYERS:
                student_window = student_capture.features[name][..., wy:wy + window, wx:wx + window]
                projected = projectors[name.replace(".", "_")](student_window).float()
                target_window = torch.cat(features[name])[..., wy:wy + window, wx:wx + window]
                align = align + F.mse_loss(projected, target_window)
        loss_pixel = F.l1_loss(output, target) + F.mse_loss(output, target)
        loss_laplacian = sum(F.l1_loss(a, b) for a, b in zip(laplacian_pyramid(output), laplacian_pyramid(target)))
        loss_tone = F.l1_loss(F.avg_pool2d(output, 16), F.avg_pool2d(gt, 16))
        loss = loss_pixel + args.laplacian_weight * loss_laplacian + args.align_weight * align + args.tone_weight * loss_tone
        loss_lpips = torch.zeros((), device=device)
        if lpips_weight > 0:
            with torch.autocast("cuda", torch.bfloat16):
                lw = min(384, size * 8)
                ly, lx = rng.randrange(size * 8 - lw + 1), rng.randrange(size * 8 - lw + 1)
                window_out = output[..., ly:ly + lw, lx:lx + lw].clamp(-1, 1)
                window_target = target[..., ly:ly + lw, lx:lx + lw].clamp(-1, 1)
                loss_lpips = perceptual(window_out, window_target).mean().float()
            loss = loss + lpips_weight * loss_lpips
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % 200 == 0:
            log(f"step {step} t {elapsed / 60:.1f}m pixel {loss_pixel.item():.4f} lap {loss_laplacian.item():.4f} tone {loss_tone.item():.4f} align {float(align):.4f} lpips {loss_lpips.item():.4f} (w {lpips_weight:.3f}) lr {lr:.2e}")
        if elapsed > next_eval:
            next_eval += args.eval_minutes * 60
            torch.save(student.state_dict(), run / "snapshots" / f"step_{step:06d}.pt")
            log(f"eval {step} {json.dumps(evaluate(step))}")
    torch.save(student.state_dict(), run / "snapshots" / f"step_{step:06d}.pt")
    torch.save(student.state_dict(), run / "snapshots" / "final.pt")
    log(f"final {step} {json.dumps(evaluate(step))}")
    (run / "training_done").write_text(str(step))


if __name__ == "__main__":
    main()
