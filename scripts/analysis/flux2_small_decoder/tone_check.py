"""Is the local decoder's tone error a fixed per-channel affine offset? Fit on 4KLSDB (train images), test on Axis outputs."""
import glob
import os

import numpy as np
import torch
from decoder import load_full_decoder  # noqa: E402
from local_decoder import build_local_decoder  # noqa: E402
from locations import ROOT  # noqa: E402
from PIL import Image
from train_local import SMALL, build_encoder  # noqa: E402

device = torch.device("cuda")
encoder = build_encoder().to(device, torch.bfloat16).eval()
teacher = load_full_decoder(SMALL).to(device).eval()
student = build_local_decoder().to(device).eval()
student.load_state_dict(torch.load(f"{ROOT}/outputs/training/flux2_small_decoder_local_v1/snapshots/final.pt"))
xs, ys = [], []
with torch.no_grad():
    for file in sorted(glob.glob(f"{ROOT}/data/sources/4klsdb_subset/hr/*.png"))[40:70]:
        image = Image.open(file).convert("RGB")
        image = image.resize((1024, round(1024 * image.size[1] / image.size[0]) // 16 * 16), Image.LANCZOS)
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float().div(255).to(device)
        latent = encoder.encode((pixels * 2 - 1).to(torch.bfloat16)).latent_dist.mean.float()
        with torch.autocast("cuda", torch.bfloat16):
            s = student.forward_raw(latent).float()
            t = teacher.forward_raw(latent).float()
        xs.append(s.flatten(2)[0, :, ::7].cpu())
        ys.append(t.flatten(2)[0, :, ::7].cpu())
x, y = torch.cat(xs, 1), torch.cat(ys, 1)
print("student range", x.min().item(), x.max().item(), "nan", x.isnan().sum().item(), "teacher range", y.min().item(), y.max().item(), "corr", [torch.corrcoef(torch.stack([x[c], y[c]]))[0, 1].item() for c in range(3)])
fit = []
for c in range(3):
    xc, yc = x[c].double(), y[c].double()
    scale = ((xc - xc.mean()) * (yc - yc.mean())).mean() / xc.var(unbiased=False)
    fit.append(torch.stack([scale, yc.mean() - scale * xc.mean()]))
print("per-channel fit (scale, shift) student -> teacher, [-1,1] space:", [[round(v, 4) for v in f.tolist()] for f in fit])
B = f"{ROOT}/outputs/benchmarks/vae_roundtrip_axis_v1_1k"
G = f"{ROOT}/data/benchmarks/axis_v1_1k_flux2_2x/ground_truth"
before, after = [], []
for name in sorted(os.listdir(f"{B}/flux2_small_local_v1/images")):
    s = np.asarray(Image.open(f"{B}/flux2_small_local_v1/images/{name}")).astype(float) / 255 * 2 - 1
    g = np.asarray(Image.open(f"{G}/{name}")).astype(float) / 255 * 2 - 1
    corrected = np.clip(np.stack([s[..., c] * fit[c][0].item() + fit[c][1].item() for c in range(3)], -1), -1, 1)
    before.append([((s - g) ** 2).mean(), np.abs((s - g).mean((0, 1))).mean() / 2])
    after.append([((corrected - g) ** 2).mean(), np.abs((corrected - g).mean((0, 1))).mean() / 2])
for label, v in (("before", before), ("after", after)):
    v = np.array(v)
    print(f"{label}: PSNR {np.mean(10 * np.log10(4 / v[:, 0])):.2f}, mean abs color bias [0,1] {v[:, 1].mean():.4f}")
