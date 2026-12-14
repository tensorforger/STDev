"""An independent 16-channel opacity VAE initialized from a local RGB parent."""

import torch
from torch import nn

from stdev.pipelines.vae.model import LocalKVAE
from stdev.pipelines.vae.selection import load_state, rgb_model, selection

JOIN = 1 / 32
CHANNELS = 16


def to_gray(alpha: torch.Tensor) -> torch.Tensor:
    """Signed opacity [B,1,H,W] in [-1,1] to signed gray in the same dtype and range."""
    x = alpha.float().clamp(-1, 1)
    edge = x.sign() * (1 - 2 * (JOIN * (1 - JOIN) * (1 - x.abs())).sqrt())
    value = torch.where(x.abs() <= (1 - 2 * JOIN) / (1 - JOIN), x * (1 - JOIN), edge)
    return value.to(alpha.dtype)


def to_alpha(gray: torch.Tensor) -> torch.Tensor:
    """Unclipped signed gray [B,1,H,W] to FP32 signed opacity in [-1,1]."""
    y = gray.float().clamp(-1, 1)
    edge = y.sign() * (1 - (1 - y.abs()).square() / (4 * JOIN * (1 - JOIN)))
    return torch.where(y.abs() <= 1 - 2 * JOIN, y / (1 - JOIN), edge)


class Projection(nn.Module):
    """Pointwise affine map plus a zero-initialized nonlinear residual."""

    def __init__(self, source: int, target: int, hidden: int) -> None:
        super().__init__()
        self.linear = nn.Conv2d(source, target, 1)
        self.residual = nn.Sequential(
            nn.Conv2d(source, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, target, 1)
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @torch.no_grad()
    def initialize(self, matrix: torch.Tensor) -> None:
        """FP32 [target,source] matrix for the initial linear map."""
        self.linear.weight[:, :, 0, 0].copy_(matrix)
        self.linear.bias.zero_()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,source,h,w] features to [B,target,h,w] with no spatial mixing."""
        return self.linear(features) + self.residual(features)


class GaussianProjection(nn.Module):
    """Learn a reduced diagonal Gaussian posterior after the grayscale encoder."""

    def __init__(self, source: int, target: int, hidden: int) -> None:
        super().__init__()
        self.mean = Projection(source, target, hidden)
        self.log_variance = nn.Conv2d(source, target, 1)

    @torch.no_grad()
    def initialize(self, matrix: torch.Tensor, correction: torch.Tensor) -> None:
        """[16,32] orthonormal rows and [16] FP32 marginal log variance offsets."""
        self.mean.initialize(matrix)
        self.log_variance.weight[:, :, 0, 0].copy_(matrix.square())
        self.log_variance.bias.copy_(correction)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,64,h,w] raw parameters to [B,32,h,w] means followed by log variances."""
        mean, log_variance = features.chunk(2, dim=1)
        return torch.cat((self.mean(mean), self.log_variance(log_variance)), dim=1)


class AlphaCodec(LocalKVAE):
    """Project the 32-channel grayscale posterior down to 16 transmitted channels."""

    def __init__(
        self, parent: dict | None = None, basis: dict | None = None, *, tiny: bool = False
    ) -> None:
        super().__init__(tiny=tiny)
        if parent is not None:
            if basis is None or tiny:
                raise ValueError("Initialization needs the parent-specific projection")
            self.load_state_dict(load_state(parent), strict=True)
        source, target, hidden = (4, 2, 8) if tiny else (32, CHANNELS, 64)
        reduce = GaussianProjection(source, target, hidden)
        expand = Projection(target, source, hidden)
        if basis is not None:
            matrix = basis["basis"][:target]
            reduce.initialize(matrix, basis["bias_correction"][:target])
            expand.initialize(matrix.T.contiguous())
        self.encoder = nn.Sequential(self.encoder, reduce)
        self.decoder = nn.Sequential(expand, self.decoder)

    def opacity_posterior(self, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed [B,1,H,W] opacity to two FP32 [B,16,H/8,W/8] parameters."""
        gray = to_gray(alpha).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        return self.posterior(gray)

    def gray(self, codes: torch.Tensor) -> torch.Tensor:
        """[B,16,h,w] raw codes to unclamped FP32 signed gray [B,1,8h,8w]."""
        values = self.decoder(codes.contiguous(memory_format=torch.channels_last))
        return values.float().mean(1, keepdim=True)

    def reconstruct(self, codes: torch.Tensor) -> torch.Tensor:
        """[B,16,h,w] raw codes to signed FP32 [B,1,8h,8w] opacity in [-1,1]."""
        return to_alpha(self.gray(codes))

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Signed opacity [B,1,H,W] to sampled gray and [B,16,H/8,W/8] posterior parameters."""
        mean, log_variance = self.opacity_posterior(image)
        codes = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
        return self.gray(codes), mean, log_variance

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Opacity [B,1,H,W] in [0,1] to raw FP32 means [B,16,1,H/8,W/8]."""
        signed = pixels.mul(2).sub(1).to(self.encoder[0].conv_in.weight.dtype)
        return self.opacity_posterior(signed)[0].unsqueeze(2)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,16,1,h,w] to continuous [B,1,8h,8w] FP32 opacity in [0,1]."""
        codes = latents.squeeze(2).to(self.decoder[0].linear.weight.dtype)
        return self.reconstruct(codes).add(1).mul(0.5)


class TeacherPair(nn.Module):
    """Independent RGB and opacity VAEs in the AR10 straight RGBA interface."""

    latent_channels = 48
    separate = True

    def __init__(self, rgb: LocalKVAE, alpha: AlphaCodec) -> None:
        super().__init__()
        self.rgb = rgb
        self.alpha = alpha

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Straight signed [B,4,H,W] RGBA to two raw FP32 [B,48,H/8,W/8] parameters."""
        mean, log_variance = self.rgb.posterior(
            image[:, :3].contiguous(memory_format=torch.channels_last)
        )
        extra, extra_variance = self.alpha.opacity_posterior(image[:, 3:])
        return torch.cat((mean, extra), 1), torch.cat((log_variance, extra_variance), 1)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,48,h,w] to FP32 [B,4,8h,8w] straight RGBA on the signed scale."""
        rgb = self.rgb.reconstruct(latents[:, :32].contiguous(memory_format=torch.channels_last))
        alpha = self.alpha.reconstruct(latents[:, 32:])
        return torch.cat((rgb.float(), alpha), 1)

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Straight RGBA [B,4,H,W] in [0,1] to FP32 means [B,48,1,H/8,W/8], RGB first."""
        image = pixels.mul(2).sub(1).to(self.rgb.encoder.conv_in.weight.dtype)
        return self.posterior(image)[0].unsqueeze(2)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,48,1,h,w] to [B,4,8h,8w] straight RGBA in [0,1] units, RGB unclipped."""
        codes = latents.squeeze(2).to(self.rgb.decoder.conv_in.weight.dtype)
        return self.reconstruct(codes).add(1).mul(0.5)


def load_pair(rgb_run: str, alpha_run: str) -> TeacherPair:
    rgb = selection(rgb_run)
    alpha = selection(alpha_run)
    config = alpha["model_config"]
    if config["stage"] != "alpha" or config["rgb_sha256"] != rgb["sha256"]:
        raise ValueError("The chosen alpha model has a different RGB parent")
    decoder = AlphaCodec()
    decoder.load_state_dict(load_state(alpha), strict=True)
    return TeacherPair(rgb_model(rgb), decoder).eval().requires_grad_(False)
