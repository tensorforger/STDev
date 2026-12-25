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
    revision: str | None = None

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
        "flux2_klein_4b",
        "black-forest-labs/FLUX.2-klein-4B",
        "FLUX.2-klein-4B",
        ("model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*", "transformer/*", "vae/*"),
        "transformer/diffusion_pytorch_model.safetensors",
        ("taiga_sampling",),
        notes="Distilled generator for testing direct use of sampled FLUX.2 codes.",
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
        "taef2",
        "madebyollin/taef2",
        "taef2",
        ("taef2.safetensors",),
        "taef2.safetensors",
        ("flux2", "h3"),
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
    *(
        WeightSource(
            f"steppe_{name}_{size}m_1step",
            f"TensorForger/{repo}",
            repo,
            (f"steppe_{name}_{size}M_1step.safetensors",),
            f"steppe_{name}_{size}M_1step.safetensors",
            ("ar13",),
            notes="Steppe 1.x reference upscaler",
        )
        for name, repo in (("flux_2", "Steppe-Flux.2"), ("wan_2_1", "Steppe-Wan2.1"))
        for size in (20, 200)
    ),
    WeightSource(
        "ayvae_2d",
        "TensorForger/AyVAE-2D",
        "AyVAE-2D",
        ("ayvae_2d.safetensors",),
        "ayvae_2d.safetensors",
        ("ar13",),
        notes="Frozen public AyVAE for release-route checks",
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
        "h3_image_generator",
        "MiniMaxAI/MiniMax-H3-Image",
        "MiniMax-H3-Image",
        (
            "model_index.json",
            "modular_model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "processor/*",
            "text_encoder/*",
            "transformer_diffusers/*",
            "vae_diffusers/*",
        ),
        "transformer_diffusers/diffusion_pytorch_model-00012-of-00012.safetensors",
        ("taiga_sampling",),
        notes="Six-step image generator for direct latent tests, Diffusers weights only.",
    ),
    WeightSource(
        "ostris_h3_vae",
        "ostris/ostris_h3_image_vae",
        "ostris_h3_image_vae",
        ("config.json", "diffusion_pytorch_model.safetensors"),
        "diffusion_pytorch_model.safetensors",
        ("h3",),
        notes="decoder fine-tune of the H3 VAE, reference only",
    ),
    WeightSource(
        "pruna_h3_image",
        "PrunaAI/P-H3-Image",
        "P-H3-Image",
        ("vae/*",),
        "vae/diffusion_pytorch_model.safetensors",
        ("ar12",),
    ),
    WeightSource(
        "kijai_h3_image",
        "Kijai/MiniMax-H3-TAE",
        "MiniMax-H3-TAE",
        ("vae_approx/taeh3_image.safetensors",),
        "vae_approx/taeh3_image.safetensors",
        ("ar12",),
    ),
    WeightSource(
        "dully_h3_image",
        "dully3865/Minimax_H3_seamless_anime_VAE",
        "Minimax_H3_seamless_anime_VAE",
        ("minimax_h3_video_vae_dully_seamless_v1_fp16.safetensors",),
        "minimax_h3_video_vae_dully_seamless_v1_fp16.safetensors",
        ("ar12",),
    ),
    WeightSource(
        "mamad_h3_image",
        "Mamad8/MiniMax-H3-Image-VAE",
        "MiniMax-H3-Image-VAE",
        ("minimax_h3_t1_image_vae_step1597.safetensors",),
        "minimax_h3_t1_image_vae_step1597.safetensors",
        ("ar12",),
    ),
    WeightSource(
        "single_frame_h3",
        "iamkaikai/MiniMax-H3-Single-Frame-VAE-500K",
        "MiniMax-H3-Single-Frame-VAE-500K",
        ("minimax_h3_single_frame_decoder_500k.safetensors",),
        "minimax_h3_single_frame_decoder_500k.safetensors",
        ("ar12",),
    ),
    WeightSource(
        "h3_video_config",
        "MiniMaxAI/MiniMax-H3",
        "MiniMax-H3",
        ("vae/config.json",),
        "vae/config.json",
        ("ar12",),
        notes="architecture only for single-frame forks of the video decoder",
    ),
    WeightSource(
        "h3_crisp",
        "indhic-ai/MiniMax-H3-CrispVAE",
        "MiniMax-H3-CrispVAE",
        ("minimax_h3_crispvae_bf16.safetensors", "ComfyUI-H3-CrispVAE/crispvae.py"),
        "minimax_h3_crispvae_bf16.safetensors",
        ("ar12",),
        notes="BF16 version with its explicit T=1 still-image convention",
    ),
    WeightSource(
        "h3_sol",
        "Efficient-Large-Model/Sol-H3-VAE",
        "Sol-H3-VAE",
        ("sol_h3_vae.safetensors", "code/sol_h3_vae/*.py"),
        "sol_h3_vae.safetensors",
        ("ar12",),
        notes="Noncausal decoder, check the one-code case with the reference implementation",
    ),
    WeightSource(
        "h3_multiturn",
        "lovartai/H3-VAE-MT",
        "H3-VAE-MT",
        ("vae/*",),
        "vae/diffusion_pytorch_model-00003-of-00003.safetensors",
        ("ar12",),
        notes="Video-layout decoder, single temporal slice control",
    ),
    WeightSource(
        "flux2_fal",
        "fal/FLUX.2-Tiny-AutoEncoder",
        "FLUX.2-Tiny-AutoEncoder",
        ("config.json", "diffusion_pytorch_model.safetensors"),
        "diffusion_pytorch_model.safetensors",
        ("ar12",),
    ),
    WeightSource(
        "flux2_academia",
        "AcademiaSD/TAE_Flux2_AcademiaSD",
        "TAE_Flux2_AcademiaSD",
        ("*.safetensors",),
        "TAE_Flux2_AcademiaSD.safetensors",
        ("ar12",),
    ),
    WeightSource(
        "flux2_anime",
        "CabalResearch/Flux2VAE-Anime-Decoder-Tune",
        "Flux2VAE-Anime-Decoder-Tune",
        ("*.safetensors",),
        "Flux2Anime VAE DecB1.safetensors",
        ("ar12",),
    ),
    WeightSource(
        "flux2_colorfix",
        "yeyize/flux2-vae-colorfix",
        "flux2-vae-colorfix",
        ("*.safetensors",),
        "flux2-vae-colorfix-step025800.safetensors",
        ("ar12",),
    ),
    WeightSource(
        "flux2_hdr",
        "Felldude/FLUX.2-HDR-VAE",
        "FLUX.2-HDR-VAE",
        ("config.json", "diffusion_pytorch_model.safetensors"),
        "diffusion_pytorch_model.safetensors",
        ("ar12",),
    ),
    WeightSource(
        "moss_image_vae",
        "OpenMOSS-Team/MOSS-Image-SFT",
        "MOSS-Image-SFT",
        ("vae/*",),
        "vae/diffusion_pytorch_model.safetensors",
        ("ar12",),
        notes="FLUX.2-compatible VAE bundled by OpenMOSS, compare tensor identity with BFL Small",
    ),
    WeightSource(
        "flux2_capacitor",
        "data-archetype/capacitor_decoder",
        "capacitor_decoder",
        ("config.json", "model.safetensors", "capacitor_decoder/*.py"),
        "model.safetensors",
        ("ar12",),
    ),
    *(
        WeightSource(
            name,
            "wertz6969/MOSSFET",
            "MOSSFET",
            ("config.json", f"{name}.safetensors"),
            f"{name}.safetensors",
            ("ar12",),
        )
        for name in ("mossfet", "mossfet_v2", "mossfet_v2_pruned")
    ),
    *(
        WeightSource(
            f"steppe_{source}_to_{target}_{suffix}",
            f"TensorForger/{repo}",
            repo,
            ("config.json", f"{prefix}_{suffix}.safetensors"),
            f"{prefix}_{suffix}.safetensors",
            ("ar12",),
            notes="Steppe translator release",
        )
        for source, target, repo, prefix in (
            ("h3", "flux", "Steppe-H3-to-Flux.2", "steppe_h3_to_flux_2_200M"),
            ("h3", "ay", "Steppe-H3-to-AyVAE-2D", "steppe_h3_to_ayvae_2d_100M"),
            ("flux", "ay", "Steppe-Flux.2-to-AyVAE-2D", "steppe_flux_2_to_ayvae_2d_100M"),
        )
        for suffix in ("base", "1step")
    ),
    WeightSource(
        "h3_video_vae",
        "MiniMaxAI/MiniMax-H3",
        "MiniMax-H3",
        ("vae/*",),
        "vae/diffusion_pytorch_model-00003-of-00003.safetensors",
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
        (
            "config.json",
            "minimax_h3_latent_upscaler_2d_conv_v1/*.json",
            "minimax_h3_latent_upscaler_2d_conv_v1/*fp16.safetensors",
        ),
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
        "sd15_vae",
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "stable-diffusion-v1-5",
        ("vae/config.json", "vae/diffusion_pytorch_model.safetensors"),
        "vae/diffusion_pytorch_model.safetensors",
        ("sd15",),
    ),
    WeightSource(
        "dinac3_96",
        "data-archetype/dinac3_96",
        "dinac3_96",
        ("config.json", "model.safetensors", "dinac3/*.py", "LICENSE*"),
        "model.safetensors",
        ("dinac3",),
        revision="ff24b300475030e703c82aca054b4e78184281e8",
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
