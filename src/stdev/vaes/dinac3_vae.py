"""Image-only adapter for the dinac3_96 v2.0 release."""

import hashlib
import importlib.util
import sys
from pathlib import Path

import torch

from stdev.vaes.vae import VAE

PACKAGE_DIGEST = "4fa455405e4ee1d1aa26432edd34dd2b2492e4681862d4dbe9fef598058fe3e2"


class Dinac3VAE(VAE):
    NAME = "dinac3_96"

    def __init__(
        self, path_to_model: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__(3, 96, 16, 1, False)
        root = Path(path_to_model)
        package = root / "dinac3"
        manifest = "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  dinac3/{path.name}\n"
            for path in sorted(package.glob("*.py"))
        )
        if hashlib.sha256(manifest.encode()).hexdigest() != PACKAGE_DIGEST:
            raise ValueError("Unexpected dinac3 Python source. Check the v2.0 revision.")
        spec = importlib.util.spec_from_file_location("_stdev_dinac3", package / "__init__.py")
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        self.model = module.Dinac3.from_pretrained(
            root, device=device, dtype=dtype, compile_encoder=False, compile_decoder=False
        )

    def _encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Unit RGB [B,3,1,H,W] to whitened [B,96,1,H/16,W/16]."""
        return self.model.encode(pixels[:, :, 0] * 2 - 1).unsqueeze(2)

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Whitened [B,96,1,h,w] to unclipped unit RGB [B,3,1,16h,16w]."""
        return (
            (
                self.model.decode(latents[:, :, 0], latents.shape[-2] * 16, latents.shape[-1] * 16)
                + 1
            )
            / 2
        ).unsqueeze(2)
