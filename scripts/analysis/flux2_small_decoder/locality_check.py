"""Tile vs full in fp32: effective network (exactly local, receptive field only) vs exported anchored network."""
import sys

import torch
from decoder import load_full_decoder  # noqa: E402
from local_decoder import build_local_decoder  # noqa: E402
from locations import ANALYSIS_DIRECTORY  # noqa: E402

latent = torch.load(str(ANALYSIS_DIRECTORY / "latent_4096.pt"))[:, :, :128, :128].float().cuda()
local = build_local_decoder().cuda().eval()
local.load_state_dict(torch.load(sys.argv[1]))
exported = load_full_decoder(sys.argv[2]).cuda().eval()
with torch.no_grad():
    for name, model in (("effective", local), ("exported", exported)):
        full = model(latent)
        tile = model(latent[:, :, 32:96, 32:96])  # 1024 px tile at pixel offset 512
        for margin in (0, 32, 64, 128, 256):
            a = full[..., 512 + margin:1536 - margin, 512 + margin:1536 - margin]
            b = tile[..., margin:1024 - margin, margin:1024 - margin]
            d = b - a
            print(f"{name:10s} margin {margin:3d}px  max {d.abs().max():.4f} mean abs {d.abs().mean():.5f} mean {d.mean():.5f}")
        small = model(latent[:, :, 48:80, 48:80])  # 512 px tile
        d = small[..., 64:-64, 64:-64] - full[..., 768 + 64:1280 - 64, 768 + 64:1280 - 64]
        print(f"{name:10s} 512px tile margin 64: mean abs {d.abs().mean():.5f} mean {d.mean():.5f}")
