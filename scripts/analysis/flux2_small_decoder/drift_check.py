"""Brightness drift: is tone information local in FLUX.2 latents (encoder locality), and how inconsistent were v1 targets?"""
import glob

import numpy as np
import torch
import torch.nn.functional as F
from decoder import load_full_decoder  # noqa: E402
from local_decoder import build_local_decoder  # noqa: E402
from locations import ROOT  # noqa: E402
from PIL import Image
from train_local import SMALL, build_encoder  # noqa: E402

device = torch.device("cuda")
encoder = build_encoder().to(device, torch.float32).eval()
teacher = load_full_decoder(SMALL).to(device).eval()
student = build_local_decoder().to(device).eval()
student.load_state_dict(torch.load(f"{ROOT}/outputs/training/flux2_small_decoder_local_v1/snapshots/final.pt"))


def lowpass(x: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(x, 32)


def encode(pixels: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", torch.bfloat16):
        return encoder.encode(pixels * 2 - 1).latent_dist.mean.float()


def decode(model: torch.nn.Module, latent: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", torch.bfloat16):
        return model.forward_raw(latent).float().clamp(-1, 1)


rows = {k: [] for k in ("latent_crop_vs_full_rel", "latent_lowfreq_rel", "decode_of_crop_encoding_lp",
                        "gt_vs_teacher_full_lp", "teacher_768crop_vs_full_lp", "student_vs_teacher_full_lp", "student_vs_gt_lp")}
size = 2048
with torch.no_grad():
    for file in sorted(glob.glob(f"{ROOT}/data/sources/4klsdb_subset/hr/*.png"))[6:12]:
        image = Image.open(file).convert("RGB")
        w, h = image.size
        side = min(w, h)
        image = image.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side)).resize((size, size), Image.LANCZOS)
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float().div(255).to(device)
        gt = pixels * 2 - 1
        latent = encode(pixels)
        teacher_full = decode(teacher, latent)
        student_full = decode(student, latent)
        y0 = x0 = 768
        crop_latent = encode(pixels[..., y0:y0 + 512, x0:x0 + 512])
        reference = latent[..., y0 // 8:(y0 + 512) // 8, x0 // 8:(x0 + 512) // 8]
        inner = (slice(None), slice(None), slice(8, -8), slice(8, -8))
        diff = crop_latent[inner] - reference[inner]
        rows["latent_crop_vs_full_rel"].append((diff.norm() / reference[inner].norm()).item())
        rows["latent_lowfreq_rel"].append((F.avg_pool2d(diff, 8).pow(2).mean().sqrt() / reference[inner].std()).item())
        decoded_crop = decode(teacher, crop_latent)
        region = teacher_full[..., y0:y0 + 512, x0:x0 + 512]
        rows["decode_of_crop_encoding_lp"].append((lowpass(decoded_crop) - lowpass(region)).abs().mean().item() / 2)
        y1 = x1 = 640
        teacher_crop = decode(teacher, latent[..., y1 // 8:(y1 + 768) // 8, x1 // 8:(x1 + 768) // 8])
        rows["teacher_768crop_vs_full_lp"].append((lowpass(teacher_crop) - lowpass(teacher_full[..., y1:y1 + 768, x1:x1 + 768])).abs().mean().item() / 2)
        rows["gt_vs_teacher_full_lp"].append((lowpass(teacher_full) - lowpass(gt)).abs().mean().item() / 2)
        rows["student_vs_teacher_full_lp"].append((lowpass(student_full) - lowpass(teacher_full)).abs().mean().item() / 2)
        rows["student_vs_gt_lp"].append((lowpass(student_full) - lowpass(gt)).abs().mean().item() / 2)
for k, v in rows.items():
    print(f"{k:32s} mean {np.mean(v):.4f}  per image {[round(x, 4) for x in v]}")
