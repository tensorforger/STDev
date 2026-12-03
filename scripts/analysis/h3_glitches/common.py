"""
Shared helpers for the H3 -> FLUX.2 translator resolution glitch investigation (run with the ComfyUI venv):
ComfyUI VAEs, the released Steppe translator (production `steppe` package), sRGB -> Lab, token level colour error maps.
"""

import sys
from pathlib import Path

COMFY_ROOT = Path("/home/user/comfyui")
STEPPE_ROOT = Path("/home/user/ML/ComfyUI-Steppe")
TRANSLATOR_DIRECTORY = Path("/home/user/ML/Steppe-H3-to-Flux.2")
sys.path[:0] = [str(COMFY_ROOT), str(STEPPE_ROOT)]

import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import safetensors.torch  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as functional  # noqa: E402
from steppe.translation import TranslateSettings, load_translator_file  # noqa: E402

H3_TOKEN_PIXELS = 16


def load_vae(file_name: str) -> comfy.sd.VAE:
    return comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(COMFY_ROOT / "models" / "vae" / file_name)))


def load_translator(kind: str = "1step"):
    translator = load_translator_file(str(TRANSLATOR_DIRECTORY / f"steppe_h3_to_flux_2_200M_{kind}.safetensors"))
    translator.model.to("cuda")
    return translator


def load_latent(path: Path) -> torch.Tensor:
    """
    returns:
        latents: [1, 24, 1, h, w], ComfyUI H3-Image latents
    """
    latents = safetensors.torch.load_file(str(path))["latent_tensor"].float()
    return latents if latents.ndim == 5 else latents[:, :, None]


def decode(vae: comfy.sd.VAE, latents: torch.Tensor) -> torch.Tensor:
    """
    returns:
        image: [H, W, 3], RGB, values: [0...1], dtype: torch.float32, on the CPU
    """
    image = vae.decode(latents)
    while image.ndim > 4:
        image = image[0]
    return image[0].float().cpu() if image.ndim == 4 else image.float().cpu()


def srgb_to_lab(image: torch.Tensor) -> torch.Tensor:
    """
    args:
        image: [..., 3], RGB, values: [0...1]
    returns:
        lab: [..., 3], CIE Lab (D65)
    """
    linear = torch.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** 2.4)
    matrix = torch.tensor(
        [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], dtype=image.dtype
    )
    xyz = linear @ matrix.T / torch.tensor([0.95047, 1.0, 1.08883], dtype=image.dtype)
    epsilon = 216 / 24389
    kappa = 24389 / 27
    f = torch.where(xyz > epsilon, xyz.clamp_min(1e-12) ** (1 / 3), (kappa * xyz + 16) / 116)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], dim=-1)


def token_color_error(image_a: torch.Tensor, image_b: torch.Tensor) -> torch.Tensor:
    """
    Colour distance of the 16x16 px mean colours (one value per H3 token).

    args:
        image_a, image_b: [H, W, 3], RGB, values: [0...1]
    returns:
        delta_e: [H / 16, W / 16], Euclidean Lab distance of the token mean colours
    """
    height = min(image_a.shape[0], image_b.shape[0])
    width = min(image_a.shape[1], image_b.shape[1])
    pooled = [
        functional.avg_pool2d(srgb_to_lab(image[:height, :width].clamp(0, 1)).permute(2, 0, 1)[None], H3_TOKEN_PIXELS)[
            0
        ]
        for image in (image_a, image_b)
    ]
    return (pooled[0] - pooled[1]).norm(dim=0)


def translate(translator, latents: torch.Tensor, seed: int = 0, **settings) -> torch.Tensor:
    """
    returns:
        latents: [1, 128, h, w], ComfyUI FLUX.2 latents
    """
    return translator.translate(latents, TranslateSettings(seed=seed, **settings), "cuda")


def chroma_glitch_map(
    reference: torch.Tensor, candidate: torch.Tensor, scale: int = 4, background: int = 64
) -> torch.Tensor:
    """
    Local chroma error: Lab a/b difference of scale x scale px means minus its background x background px mean
    (ignores luminance texture and broad tints, keeps small wrong colour spots).

    args:
        reference, candidate: [H, W, 3], RGB, values: [0...1]
    returns:
        error: [H / scale, W / scale], a/b distance
    """
    height = min(reference.shape[0], candidate.shape[0]) // background * background
    width = min(reference.shape[1], candidate.shape[1]) // background * background
    difference = srgb_to_lab(candidate[:height, :width].clamp(0, 1)) - srgb_to_lab(
        reference[:height, :width].clamp(0, 1)
    )
    chroma = difference[..., 1:].permute(2, 0, 1)[None]
    local = functional.avg_pool2d(chroma, scale)
    broad = functional.interpolate(
        functional.avg_pool2d(chroma, background), scale_factor=background // scale, mode="nearest"
    )
    return (local - broad)[0].norm(dim=0)


def encode(vae: comfy.sd.VAE, image: torch.Tensor) -> torch.Tensor:
    """
    args:
        image: [H, W, 3], RGB, values: [0...1]
    returns:
        latents: [1, 24, 1, H / 16, W / 16], ComfyUI H3-Image latents
    """
    latents = vae.encode(image[None]).float().cpu()
    return latents if latents.ndim == 5 else latents[:, :, None]


def flat_area_glitch_map(
    reference: torch.Tensor, candidate: torch.Tensor, scale: int = 4, context: int = 32
) -> torch.Tensor:
    """
    Chroma error relative to the local chroma variation of the reference: wrong colour spots in flat areas (skin, sky,
    bokeh backgrounds) score high, colour shifts on busy detail score low.

    args:
        reference, candidate: [H, W, 3], RGB, values: [0...1]
    returns:
        score: [H / scale, W / scale]
    """
    height = min(reference.shape[0], candidate.shape[0]) // context * context
    width = min(reference.shape[1], candidate.shape[1]) // context * context
    lab_reference = srgb_to_lab(reference[:height, :width].clamp(0, 1)).permute(2, 0, 1)[None]
    lab_candidate = srgb_to_lab(candidate[:height, :width].clamp(0, 1)).permute(2, 0, 1)[None]
    chroma_error = functional.avg_pool2d((lab_candidate - lab_reference)[:, 1:], scale)[0].norm(dim=0)
    reference_chroma = functional.avg_pool2d(lab_reference[:, 1:], scale)
    kernel = context // scale + 1
    local_mean = functional.avg_pool2d(reference_chroma, kernel, stride=1, padding=kernel // 2, count_include_pad=False)
    local_square = functional.avg_pool2d(
        reference_chroma.pow(2), kernel, stride=1, padding=kernel // 2, count_include_pad=False
    )
    local_std = (local_square - local_mean.pow(2)).clamp_min(0).sum(dim=1).sqrt()[0]
    darkness_weight = (functional.avg_pool2d(lab_reference[:, :1], scale)[0, 0] / 25.0).clamp(0, 1)
    return darkness_weight * chroma_error / (local_std + 2.0)
