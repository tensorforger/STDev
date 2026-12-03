import torch

from stdev.vaes.kvae_image_model import KVAEImage
from stdev.vaes.vae import VAE

LATENTS_MEAN = (
    0.0701,
    0.2181,
    -0.215,
    -0.1483,
    -0.262,
    -0.0249,
    -0.101,
    -0.0892,
    -0.0864,
    -0.1157,
    -0.5594,
    0.0976,
    -0.019,
    -0.1269,
    0.3131,
    0.1196,
    0.297,
    0.3681,
    -0.007,
    -0.1479,
    0.2229,
    0.3058,
    0.1596,
    -0.0709,
    0.0925,
    0.2874,
    0.18,
    0.1544,
    -0.4082,
    0.7076,
    0.0099,
    -0.4004,
)
LATENTS_STD = (
    0.7557,
    0.8321,
    0.8659,
    0.8238,
    0.8173,
    0.8416,
    0.8027,
    0.9145,
    0.9441,
    0.9568,
    0.9708,
    0.9662,
    0.888,
    0.9661,
    0.8984,
    0.8751,
    0.9853,
    0.8992,
    0.9992,
    0.9313,
    0.9727,
    0.942,
    0.8825,
    0.9456,
    0.9265,
    0.8796,
    0.878,
    0.8101,
    0.8616,
    0.9596,
    1.027,
    0.8046,
)


class KVAEImage30VAE(VAE):
    """
    KVAE-2D-3.0 (kandinskylab), 85.6M parameters, 32 latent channels, 8x spatial compression, DINOv2 aligned latents.

    Usage rules:
    - Type: image, non-causal. Pixels [B, 3, H, W] RGB in [0...1].
    - H and W must be divisible by 8. Latents [B, 32, 1, H/8, W/8].
    - Normalization: the model has none; per channel mean / std of the posterior mode measured on 100 center 1024 px
      crops of 4klsdb_subset (raw global std 0.90).
    - The bottleneck attention is global (single head over all latent positions): memory grows quadratically
      with the image area.
    """

    NAME = "kvae_image_3_0"

    def __init__(
        self,
        path_to_model: str,
        device: torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(
            pixel_channels=3,
            latent_channels=len(LATENTS_MEAN),
            spatial_compression=8,
            temporal_compression=1,
            is_video=False,
        )
        self.model = KVAEImage.from_directory(path_to_model).to(device, dtype).eval()
        shape = (1, self.latent_channels, 1, 1, 1)
        self.register_buffer(
            "mean", torch.tensor(LATENTS_MEAN, device=device).view(shape), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(LATENTS_STD, device=device).view(shape), persistent=False
        )

    def _encode(self, pixels: torch.Tensor) -> torch.Tensor:
        latents = (
            self.model.encode((pixels[:, :, 0] * 2.0 - 1.0).to(self.dtype)).float().unsqueeze(2)
        )
        return (latents - self.mean) / self.std

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        latents = (latents * self.std + self.mean)[:, :, 0].to(self.dtype)
        return ((self.model.decode(latents).float() + 1.0) / 2.0).unsqueeze(2)
