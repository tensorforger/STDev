"""
H3-Image encoder posterior through ComfyUI's own VAE: posterior mean (the "mode" latents the translator was trained on,
STDev h3_encoder) and posterior std in normalized latent units, plus the exact sample ComfyUI's VAEEncode returns
(mean + std * fixed seed noise).
"""

import comfy.model_management
import torch
from common import load_vae

IMAGE_ENCODE_SEED = 42


class H3Posterior:
    def __init__(self) -> None:
        self.vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
        comfy.model_management.load_models_gpu([self.vae.patcher])
        self.model = self.vae.first_stage_model

    @torch.no_grad()
    def encode(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        args:
            image: [H, W, 3], RGB, values: [0...1], H and W multiples of 16
        returns:
            mean: [1, 24, 1, H / 16, W / 16], normalized latents (posterior mean)
            std: [1, 24, 1, H / 16, W / 16], posterior standard deviation in normalized units
        """
        comfy.model_management.load_models_gpu([self.vae.patcher])
        device = comfy.model_management.get_torch_device()
        pixels = (image * 2 - 1).permute(2, 0, 1)[None, :, None].to(device=device, dtype=self.vae.vae_dtype)
        moments = self.model._adaptive_encode(self.model._normalize_pixels(pixels))
        mean, logvar = moments.float().chunk(2, dim=1)
        latents_mean = self.model.latents_mean.view(1, -1, 1, 1, 1).to(mean)
        latents_std = self.model.latents_std.view(1, -1, 1, 1, 1).to(mean)
        std = torch.exp(0.5 * logvar.clamp(-30.0, 20.0))
        return ((mean - latents_mean) / latents_std).cpu(), (std / latents_std).cpu()

    @staticmethod
    def comfy_sample(mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """
        returns:
            latents: [1, 24, 1, h, w], what ComfyUI's VAEEncode hands over (fixed seed posterior sample)
        """
        noise = torch.randn(mean.shape, generator=torch.Generator().manual_seed(IMAGE_ENCODE_SEED))
        return mean + std * noise


if __name__ == "__main__":
    from common import encode

    with torch.inference_mode():
        posterior = H3Posterior()
        image = torch.rand(512, 768, 3)
        mean, std = posterior.encode(image)
        reference = encode(posterior.vae, image)
        print(
            "parity with VAEEncode (max abs diff):", float((posterior.comfy_sample(mean, std) - reference).abs().max())
        )
        print(
            "posterior std (normalized units): mean",
            float(std.mean()),
            "min",
            float(std.min()),
            "max",
            float(std.max()),
        )
