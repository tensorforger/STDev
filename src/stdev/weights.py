"""
Registry of third-party weights used by the project: where each comes from (Hugging Face repo and file filter) and
where it lives locally (`models/<local_name>`, read only). Download with `scripts/setup/download_models.py`; code
refers to weights through `weight_path(name)` or the `MODELS_DIRECTORY / <local_name>` paths listed here.

Groups bundle what a task needs on a fresh machine, e.g. `flux2` = everything for FLUX.2 research, pretrain and
benchmarks.
"""

from dataclasses import dataclass, field
from pathlib import Path

from stdev.paths import MODELS_DIRECTORY


@dataclass(frozen=True)
class WeightSource:
    """
    include: Hugging Face file patterns (empty = whole repo); check_path: file under the local directory that exists once
    the download is complete (empty: the directory itself).
    """

    name: str
    repo_id: str
    local_name: str
    include: tuple[str, ...]
    check_path: str
    groups: tuple[str, ...]
    gated: bool = False
    notes: str = ""
    url: str = field(default="")

    @property
    def local_directory(self) -> Path:
        return MODELS_DIRECTORY / self.local_name

    @property
    def is_present(self) -> bool:
        return (self.local_directory / self.check_path).exists()


WEIGHTS: tuple[WeightSource, ...] = (
    WeightSource(
        "clip_large_14",
        "openai/clip-vit-large-patch14",
        "clip-vit-large-patch14",
        (
            "config.json",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
        ),
        "model.safetensors",
        ("ar09_clip",),
        notes="optional independent image and class metrics for AR09 generation",
    ),
    WeightSource(
        "dinov2_base",
        "facebook/dinov2-base",
        "dinov2-base",
        ("config.json", "model.safetensors", "preprocessor_config.json"),
        "model.safetensors",
        ("ar09",),
    ),
    WeightSource(
        "dinov2_small",
        "facebook/dinov2-small",
        "dinov2-small",
        ("config.json", "model.safetensors", "preprocessor_config.json"),
        "model.safetensors",
        ("ar09",),
    ),
    WeightSource(
        "alexnet",
        "",
        "torch/hub/checkpoints",
        (),
        "alexnet-owt-7be5be79.pth",
        ("ar09",),
        url="https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
    ),
    WeightSource(
        "vgg16",
        "",
        "torch/hub/checkpoints",
        (),
        "vgg16-397923af.pth",
        ("ar09",),
        url="https://download.pytorch.org/models/vgg16-397923af.pth",
    ),
    WeightSource(
        "fid_inception",
        "",
        "torch/hub/checkpoints",
        (),
        "weights-inception-2015-12-05-6726825d.pth",
        ("ar09",),
        url="https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth",
    ),
    WeightSource(
        "flux2_vae",
        "black-forest-labs/FLUX.2-klein-4B",
        "FLUX.2-klein-4B",
        ("vae/*",),
        "vae/diffusion_pytorch_model.safetensors",
        ("flux2", "h3", "vae_benchmark"),
        gated=True,
    ),
    WeightSource(
        "flux2_small_decoder",
        "black-forest-labs/FLUX.2-small-decoder",
        "FLUX.2-small-decoder",
        (),
        "",
        ("flux2", "h3"),
        gated=True,
    ),
    WeightSource(
        "taef2", "madebyollin/taef2", "taef2", ("taef2.safetensors",), "taef2.safetensors", ("flux2", "h3")
    ),
    WeightSource(
        "steppe_flux2",
        "TensorForger/Steppe-Flux.2",
        "Steppe-Flux.2",
        ("steppe_flux_2_200M_base.safetensors",),
        "steppe_flux_2_200M_base.safetensors",
        ("h3",),
        notes="own release, initialization of the H3 translator pretrain",
    ),
    WeightSource(
        "wan2_1_vae",
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "Wan2.1-T2V-1.3B-Diffusers",
        ("vae/*",),
        "vae/diffusion_pytorch_model.safetensors",
        ("wan2_1", "vae_benchmark"),
    ),
    WeightSource(
        "taew2_1",
        "",
        "",
        (),
        "taew2_1.safetensors",
        ("wan2_1",),
        notes="tiny Wan 2.1 VAE, single file in models/",
        url="https://github.com/madebyollin/taehv/raw/main/taew2_1.safetensors",
    ),
    WeightSource(
        "h3_vae",
        "MiniMaxAI/MiniMax-H3-Image",
        "MiniMax-H3-Image",
        ("vae_diffusers/*",),
        "vae_diffusers/config.json",
        ("h3", "vae_benchmark"),
    ),
    WeightSource(
        "ostris_h3_vae",
        "ostris/ostris_h3_image_vae",
        "ostris_h3_image_vae",
        (),
        "",
        ("h3",),
        notes="decoder fine-tune of the H3 VAE, reference only",
    ),
    WeightSource(
        "h3_video_vae",
        "MiniMaxAI/MiniMax-H3",
        "MiniMax-H3",
        ("vae/*",),
        "vae/config.json",
        ("h3_video",),
        notes="MiniMax-H3 video VAE (AutoencoderKLMiniMaxH3), 16x spatial, T = 5 + 17n",
    ),
    WeightSource(
        "taeh3",
        "",
        "",
        (),
        "taeh3.safetensors",
        ("h3_video",),
        notes="tiny MiniMax-H3 video VAE (TAEHV), single file in models/",
        url="https://github.com/madebyollin/taehv/raw/main/safetensors/taeh3.safetensors",
    ),
    WeightSource(
        "lbh_h3_latent_upscaler",
        "LBH-123-AI/Minimax_h3_latent_Upscaler",
        "Minimax_h3_latent_Upscaler",
        ("config.json", "minimax_h3_latent_upscaler_2d_conv_v1/*.json", "minimax_h3_latent_upscaler_2d_conv_v1/*fp16.safetensors"),
        "minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors",
        ("h3_video",),
        notes="third-party H3 latent spatial upscaler (2D conv v1), reference in AR8",
    ),
    WeightSource(
        "i3d_fvd",
        "",
        "",
        (),
        "i3d_torchscript.pt",
        ("h3_video",),
        notes="StyleGAN-V I3D TorchScript (Kinetics-400) for FVD, single file in models/",
        url="https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1",
    ),
    WeightSource(
        "qwen_image_2_1_vae",
        "Qwen/Qwen-Image-2.1",
        "Qwen-Image-2.1",
        ("vae/*",),
        "vae/config.json",
        ("qwen_image_2_1",),
    ),
    WeightSource(
        "qwen_texture_fix_vae",
        "madebyollin/texture-fix-vae-for-qwen-image-2.1",
        "texture-fix-vae-for-qwen-image-2.1",
        ("config.json", "diffusion_pytorch_model.safetensors"),
        "diffusion_pytorch_model.safetensors",
        ("qwen_image_2_1",),
    ),
    WeightSource(
        "ming_image_vae",
        "inclusionAI/Ming-Image-0.2-Design",
        "Ming-Image-0.2-Design",
        ("vae/*",),
        "vae/config.json",
        ("ming_image",),
    ),
    WeightSource(
        "kvae_2d_3_0",
        "kandinskylab/KVAE-2D-3.0",
        "KVAE-2D-3.0",
        ("config.json", "model.safetensors"),
        "model.safetensors",
        ("vae_benchmark", "ar09"),
    ),
    WeightSource(
        "sd15_vae", "stable-diffusion-v1-5/stable-diffusion-v1-5", "stable-diffusion-v1-5",
        ("vae/config.json", "vae/diffusion_pytorch_model.safetensors"), "vae/diffusion_pytorch_model.safetensors", ("sd15",),
    ),
    WeightSource(
        "dinac3_96", "data-archetype/dinac3_96", "dinac3_96",
        ("config.json", "model.safetensors", "dinac3/*.py", "LICENSE*"), "model.safetensors", ("dinac3",),
    ),
    WeightSource(
        "sdxl_vae",
        "stabilityai/sdxl-vae",
        "sdxl-vae",
        ("config.json", "diffusion_pytorch_model.safetensors"),
        "diffusion_pytorch_model.safetensors",
        ("vae_benchmark",),
    ),
    WeightSource(
        "flux1_vae",
        "black-forest-labs/FLUX.1-schnell",
        "FLUX.1-schnell",
        ("vae/*",),
        "vae/config.json",
        ("vae_benchmark",),
    ),
    WeightSource(
        "sd3_5_vae",
        "stabilityai/stable-diffusion-3.5-large",
        "stable-diffusion-3.5-large",
        ("vae/*",),
        "vae/config.json",
        ("vae_benchmark",),
        gated=True,
    ),
    WeightSource(
        "ltx2_5_vae",
        "Lightricks/LTX-2.5-Diffusers",
        "LTX-2.5-Diffusers",
        ("vae/*",),
        "vae/config.json",
        ("vae_benchmark",),
    ),
)

WEIGHTS_BY_NAME = {weight.name: weight for weight in WEIGHTS}
GROUPS = sorted({group for weight in WEIGHTS for group in weight.groups})


def weights_of_group(group: str) -> list[WeightSource]:
    return [weight for weight in WEIGHTS if group in weight.groups]


def weight_path(name: str) -> Path:
    """
    returns:
        local path of the weight's check file, e.g. models/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors
    """
    weight = WEIGHTS_BY_NAME[name]
    return weight.local_directory / weight.check_path
