"""Existing matched-size decoders for normalized native posterior means."""

import copy
import hashlib
import json
import sys
from collections.abc import Callable

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn

from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.tiny_flux_2_vae import TinyFlux2VAE
from stdev.weights import WEIGHTS_BY_NAME, weight_path

Decoder = Callable[[Tensor], Tensor]
BF16 = torch.bfloat16


def split(decode: Decoder, size: int) -> Decoder:
    """Bound the memory of a quality batch while keeping the batch-one path direct."""

    def bounded(codes: Tensor) -> Tensor:
        """[B,C,h,w] normalized CUDA codes to [B,3,H,W] RGB in unit range."""
        if len(codes) <= size:
            return decode(codes)
        return torch.cat([decode(part) for part in codes.split(size)])

    return bounded


def flux_decoder(name: str) -> Decoder:
    """Stock and same-layout alternatives. Always undo the native latent transform."""
    if name == "taef2":
        vae = TinyFlux2VAE(str(weight_path(name)), dtype=BF16)
    else:
        path = (
            WEIGHTS_BY_NAME["flux2_small_decoder"].local_directory
            if name == "flux2_small_decoder"
            else weight_path(name if name == "moss_image_vae" else "flux2_vae").parent
        )
        vae = Flux2VAE(str(path), dtype=BF16)
        if name not in ("flux2_vae", "flux2_small_decoder", "moss_image_vae"):
            state = load_file(weight_path(name))
            if "decoder.mid.attn_1.norm.weight" in state:
                from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint

                normalization = {k: v for k, v in state.items() if k.startswith("bn.")}
                state = convert_ldm_vae_checkpoint(state, dict(vae.model.config)) | normalization
            if name in ("mossfet", "mossfet_v2"):
                config = json.loads((weight_path(name).parent / "config.json").read_text())
                for stage, added in zip(
                    vae.model.decoder.up_blocks, config["mossfet_extra_resnets"], strict=True
                ):
                    for _ in range(added):
                        stage.resnets.append(copy.deepcopy(stage.resnets[-1]))
            vae.model.load_state_dict(state, strict=True)
        del vae.model.quant_conv
    del vae.model.encoder
    vae.eval().requires_grad_(False)
    nn.utils.convert_conv2d_weight_memory_format(vae.model, torch.channels_last)

    def decode(codes: Tensor) -> Tensor:
        """[B,32,h,w] normalized mean to [B,3,8h,8w] RGB in unit range."""
        return vae.decode(codes[:, :, None])

    return split(decode, 2)


FLUX = {
    "flux_stock": "flux2_vae",
    "flux_small": "flux2_small_decoder",
    "flux_moss_sft": "moss_image_vae",
    "flux_taef2": "taef2",
    "flux_anime": "flux2_anime",
    "flux_hdr": "flux2_hdr",
    "flux_colorfix": "flux2_colorfix",
    "flux_mossfet": "mossfet",
    "flux_mossfet_v2": "mossfet_v2",
    "flux_mossfet_pruned": "mossfet_v2_pruned",
}


def h3_decoder(name: str) -> Decoder:
    """Batch the released tiles and preserve the native diffusers blend at intersections."""
    from diffusers import AutoencoderKLPH3Image

    from stdev.vaes.minimax_h3_image_vae import IMAGENET_MEAN, IMAGENET_STD, MiniMaxH3ImageVAE

    pruna = name == "pruna_h3_image"
    if pruna:
        model = (
            AutoencoderKLPH3Image.from_pretrained(str(weight_path(name).parent), torch_dtype=BF16)
            .eval()
            .cuda()
        )
        model.enable_tiling()
    else:
        model = MiniMaxH3ImageVAE(str(weight_path(name).parent), dtype=BF16).model
    del model.encoder, model.quant_conv
    model.requires_grad_(False)
    mean = torch.tensor(model.config.latents_mean, device="cuda").view(1, -1, 1, 1)
    deviation = torch.tensor(model.config.latents_std, device="cuda").view(1, -1, 1, 1)
    center = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    scale = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
    positions, lengths, overlaps = model._split_tiles(
        1024, model.tile_sample_min_height, model.tile_sample_min_overlap_height
    )
    assert set(lengths) == {256} and model.spatial_compression_ratio == 16
    starts = [offset // 16 for offset in positions]
    count = len(starts)

    def decode(codes: Tensor) -> Tensor:
        """[B,24,64,64] means to [B,3,1024,1024] RGB, nominal [0,1]."""
        raw = (codes * deviation + mean).to(BF16).to(model.post_quant_conv.weight.dtype)
        tiles = torch.cat([raw[..., y : y + 16, x : x + 16] for y in starts for x in starts])
        outputs = model.decoder(model.post_quant_conv(tiles[:, :, None] if pruna else tiles))
        if pruna:
            outputs = outputs[:, :, 0]
        parts = outputs.split(len(codes))
        grid = [list(parts[i : i + count]) for i in range(0, len(parts), count)]
        return model._stitch_tiles(grid, overlaps, overlaps).float() * scale + center

    return split(decode, 2)


def tiny_h3() -> Decoder:
    """One normalized H3 latent supplies the leading causal frame of madebyollin's TAEHV."""
    from stdev.vaes.taehv import TAEHV, apply_model_with_memblocks

    model = TAEHV(checkpoint_path=weight_path("taeh3")).eval().requires_grad_(False)
    del model.encoder
    model.to(device="cuda", dtype=BF16, memory_format=torch.channels_last)

    def decode(codes: Tensor) -> Tensor:
        """[B,24,h,w] normalized to [B,3,16h,16w] RGB in unit range."""
        out = apply_model_with_memblocks(model.decoder, codes[:, None].to(BF16), True, False)
        return model.postprocess_output_frames(out[:, model.frames_to_trim :])[:, 0].float()

    return split(decode, 2)


H3 = {"h3_stock": "h3_vae", "h3_ostris": "ostris_h3_vae", "h3_pruna": "pruna_h3_image"}


def convert_mamad(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Unpack per-head QKV [32×3×64,D] and exchange the two halves of each gated projection."""
    converted = {}
    for name, tensor in state.items():
        if not name.startswith(("decoder.", "post_quant_conv.")) or name == "decoder.mask_token":
            continue
        if ".attn.to_qkv." in name:
            projections = tensor.unflatten(0, (32, 3, 64)).unbind(1)
            for letter, part in zip("qkv", projections, strict=True):
                key = name.replace(".attn.to_qkv.", f".attn.to_{letter}.")
                converted[key] = part.flatten(0, 1).contiguous()
            continue
        if ".ff.w1." in name:
            tensor = torch.cat(tensor.chunk(2)[::-1])
        key = name.replace("decoder.x_embedder.", "decoder.proj_in.")
        key = key.replace(".attn.to_out.", ".attn.to_out.0.")
        key = key.replace(".ff.w1.", ".ff.net.0.proj.").replace(".ff.w2.", ".ff.net.2.")
        converted[key] = tensor
    return converted


def video_weights(name: str) -> dict[str, Tensor]:
    """Read only the decoder and its post-quantization projection from the three original shards."""
    root = weight_path(name).parent
    state = {}
    for i in range(1, 4):
        with safe_open(
            root / f"diffusion_pytorch_model-{i:05d}-of-00003.safetensors", framework="pt"
        ) as file:
            for key in file.keys():
                if key.startswith(("decoder.", "post_quant_conv.")):
                    state[key] = file.get_tensor(key)
    return state


def crisp() -> Decoder:
    """Use the released single-image convention and keep the first output frame on the GPU."""
    path = weight_path("h3_crisp")
    code = path.parent / "ComfyUI-H3-CrispVAE" / "crispvae.py"
    if (
        hashlib.sha256(code.read_bytes()).hexdigest()
        != "ee1424268a508825d038f9038372722a859f18a86f5b19108610f25de6d93e6e"
    ):
        raise ValueError("Check the CrispVAE implementation before importing")
    sys.path.append(str(code.parent))
    try:
        from crispvae import load_crispvae
    finally:
        sys.path.remove(str(code.parent))
    model = load_crispvae(str(path), device="cuda", dtype=BF16)

    def decode(codes: Tensor) -> Tensor:
        """[1,24,64,64] normalized H3 means to [1,3,1024,1024] unit RGB."""
        inputs = codes[:, :, None].repeat(1, 1, model.block, 1, 1)
        first, rgb = next(model.iter_decode(inputs))
        if first != 0:
            raise ValueError(first)
        return rgb[:1].float().contiguous()

    return split(decode, 1)


def sol(length: int = 5) -> Decoder:
    """Form one temporal block from copies of a single image mean."""
    path = weight_path("h3_sol")
    code = path.parent / "code"
    files = sorted((code / "sol_h3_vae").glob("*.py"))
    digest = hashlib.sha256(b"".join(f.name.encode() + f.read_bytes() for f in files)).hexdigest()
    if digest != "aabcbb5e78b560ac1db62d95cfd98d6d27086e8ca5346652a78d70ccb0ee6621":
        raise ValueError("Check the Sol-H3 implementation before importing")
    sys.path.append(str(code))
    try:
        from sol_h3_vae import SolH3VAEDecoder
    finally:
        sys.path.remove(str(code))
    decoder = SolH3VAEDecoder(weight_path("h3_video_config"), path, engine="ref")

    def decode(codes: Tensor) -> Tensor:
        """[1,24,64,64] normalized H3 means to [1,3,1024,1024] unit RGB."""
        result = decoder.decode(codes[:, None].expand(-1, length, -1, -1, -1).contiguous())
        if result.shape[2] != 1 + 4 * (length - 1):
            raise ValueError(result.shape)
        return decoder.processor.revert_tensor(result[:, :, :1])[:, :, 0].float()

    return split(decode, 1)


def single_frame(name: str, length: int = 1) -> Decoder:
    """Use the first valid frame, with a full temporal block for video-trained weights."""
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLMiniMaxH3

    from stdev.vaes.minimax_h3_image_vae import IMAGENET_MEAN, IMAGENET_STD

    with init_empty_weights():
        model = AutoencoderKLMiniMaxH3.from_config(
            json.loads(weight_path("h3_video_config").read_text())
        )
    del model.encoder, model.quant_conv
    state = (
        video_weights(name)
        if name in ("h3_video_vae", "h3_multiturn")
        else load_file(weight_path(name))
    )
    if name in ("mamad_h3_image", "dully_h3_image"):
        state = convert_mamad(state)
    model.load_state_dict(state, assign=True, strict=True)
    model.requires_grad_(False).eval()
    for key, parameter in model.named_parameters():
        dtype = (
            torch.float32 if set(key.split(".")).intersection(model._keep_in_fp32_modules) else BF16
        )
        parameter.data = parameter.data.to(device="cuda", dtype=dtype)
    model.cuda()
    mean = torch.tensor(model.config.latents_mean, device="cuda").view(1, -1, 1, 1)
    deviation = torch.tensor(model.config.latents_std, device="cuda").view(1, -1, 1, 1)
    center = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    scale = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
    positions, lengths, overlaps = model._split_tiles(1024, 256, 64)
    assert set(lengths) == {256}
    starts = [offset // 16 for offset in positions]
    count = len(starts)

    def decode(codes: Tensor) -> Tensor:
        """[B,24,64,64] normalized to [B,3,1024,1024] RGB in nominal unit range."""
        raw = (codes * deviation + mean)[:, :, None].to(BF16)
        tiles = torch.cat([raw[..., y : y + 16, x : x + 16] for y in starts for x in starts])
        if length > 1:
            tiles = tiles.repeat(1, 1, length, 1, 1)
        index = model.frame_pre_padding if length > 1 else -1
        pixels = model.decoder(model.post_quant_conv(tiles))[:, :, index]
        parts = pixels.split(len(codes))
        grid = [list(parts[i : i + count]) for i in range(0, len(parts), count)]
        return model._stitch_tiles(grid, overlaps, overlaps).float() * scale + center

    return split(decode, 1)


def preview(name: str) -> Decoder:
    """Largest 2D preview head from each TAESD-style release."""
    from stdev.vaes.tiny_flux_2_vae import SoftClamp, TinyBlock, make_convolution

    flux = name == "flux2_academia"
    layers = [SoftClamp(), make_convolution(128 if flux else 24, 64), nn.ReLU()]
    for _ in range(4 if flux else 3):
        layers.extend([TinyBlock(64, 64) for _ in range(3)])
        layers.extend([nn.Upsample(scale_factor=2), make_convolution(64, 64, bias=False)])
    model = nn.Sequential(*layers, TinyBlock(64, 64), make_convolution(64, 3))
    state = load_file(weight_path(name))
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("exit.")})
    model.eval().requires_grad_(False).to(
        device="cuda", dtype=BF16, memory_format=torch.channels_last
    )

    def decode(codes: Tensor) -> Tensor:
        """[B,32,128,128] or [B,24,64,64] normalized means to unit [B,3,1024,1024] RGB."""
        values = Flux2VAE.patchify_latents(codes) if flux else codes
        image = model(values.to(BF16)).float()
        if not flux:
            image = nn.functional.interpolate(
                image, scale_factor=2, mode="bilinear", align_corners=False
            )
        return image

    return split(decode, 2)


def fal_decoder() -> Decoder:
    """The fal model adds a transposed convolution and a residual adapter before AutoencoderTiny."""
    from diffusers import AutoencoderTiny

    tiny = AutoencoderTiny(latent_channels=32, act_fn="silu", scaling_factor=0.13025)
    model = nn.ModuleDict(
        {
            "extra_decoder": nn.ConvTranspose2d(128, 32, 4, stride=2, padding=1),
            "residual_decoder": nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1),
                nn.GroupNorm(8, 32),
                nn.SiLU(),
                nn.Conv2d(32, 32, 3, padding=1),
            ),
            "tiny_vae": tiny,
        }
    )
    del tiny.encoder
    state = load_file(weight_path("flux2_fal"))
    model.load_state_dict({k: v for k, v in state.items() if "encoder" not in k})
    model.eval().requires_grad_(False).to(
        device="cuda", dtype=BF16, memory_format=torch.channels_last
    )

    def decode(codes: Tensor) -> Tensor:
        """[B,32,h,w] normalized means to unit [B,3,8h,8w] RGB."""
        hidden = model["extra_decoder"](Flux2VAE.patchify_latents(codes).to(BF16))
        hidden = hidden + model["residual_decoder"](hidden)
        return tiny.decode(hidden, return_dict=False)[0].float() * 0.5 + 0.5

    return split(decode, 2)


def capacitor(steps: int) -> Decoder:
    """Load the reviewed source tree by digest and use its sampler with on-device noise."""
    import hashlib
    import sys

    path = weight_path("flux2_capacitor").parent
    files = sorted((path / "capacitor_decoder").glob("*.py"))
    digest = hashlib.sha256(b"".join(f.name.encode() + f.read_bytes() for f in files)).hexdigest()
    if digest != "95fa8a1ee9c6e819c270c1454c0fb97f4416583e0fe2b8748441dc1f64ec92b0":
        raise ValueError("Check the Capacitor source revision before importing")
    sys.path.append(str(path))
    try:
        from capacitor_decoder import CapacitorDecoder
        from capacitor_decoder.samplers import run_ddim
        from capacitor_decoder.vp_diffusion import get_schedule, make_initial_state
    finally:
        sys.path.remove(str(path))

    model = CapacitorDecoder.from_pretrained(path, dtype=BF16, device="cuda")
    model.requires_grad_(False)
    nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
    schedule = get_schedule("linear", steps).cuda()
    config = model.config
    settings = dict(logsnr_min=config.logsnr_min, logsnr_max=config.logsnr_max)

    def predict(
        state: Tensor, time: Tensor, latents: Tensor, drop_middle_blocks: bool = False
    ) -> Tensor:
        """[B,3,H,W] signed noisy pixels, [B] times and [B,128,H/16,W/16] codes to signed RGB."""
        return model.decoder(state.to(BF16), time, latents, drop_middle_blocks=drop_middle_blocks)

    def decode(codes: Tensor) -> Tensor:
        """[B,32,128,128] normalized means to unit [B,3,1024,1024] RGB."""
        packed = Flux2VAE.patchify_latents(codes).to(BF16)
        raw = model.unwhiten_flux2_latents(packed).to(BF16)
        noise = torch.randn((len(raw), 3, 1024, 1024), device="cuda") * config.pixel_noise_std
        initial = make_initial_state(noise=noise, t_start=schedule[:1], **settings)
        pixels = run_ddim(
            forward_fn=predict,
            initial_state=initial,
            schedule=schedule,
            latents=raw,
            pdg_mode="disabled",
            device=raw.device,
            **settings,
        )
        return pixels.float() * 0.5 + 0.5

    return split(decode, 4)


def ay_decode(effort: str) -> Decoder:
    """Use the raw RGB branch or the joint decoder with its actual opaque alpha code."""
    from stdev.paths import EXPORTS_DIRECTORY
    from stdev.pipelines.ayvae.pretrain.config import TEACHER
    from stdev.vaes.steppe_rgba_vae import SteppeRGBADecoder, SteppeRGBAVAE

    if effort == "high":
        rgb = SteppeRGBAVAE(TEACHER).model.rgb
        return split(lambda raw: rgb.decode(raw[:, :, None]), 2)
    if effort not in ("low", "medium"):
        raise ValueError(effort)
    joint = SteppeRGBAVAE(EXPORTS_DIRECTORY / "steppe_rgba_vae_wit_v1_bf16.safetensors")
    alpha = joint.model.encode_alpha(torch.ones(1, 1, 1024, 1024, device="cuda"))[:, :, 0]
    codec = (
        joint
        if effort == "medium"
        else SteppeRGBADecoder(
            EXPORTS_DIRECTORY / "steppe_rgba_decoder_vae_preview_v1_bf16.safetensors"
        )
    )

    def decode(raw: Tensor) -> Tensor:
        """[B,32,128,128] raw Ay means to [B,3,1024,1024] RGB in unit range."""
        latent = torch.cat((raw, alpha.expand(len(raw), -1, -1, -1)), 1)
        return codec.decode_raw(latent[:, :, None])[:, :3]

    return split(decode, 2)


def ay_translator(source: str, kind: str, effort: str) -> tuple[str, Decoder, dict]:
    """Replay the two released translators and the earlier FLUX.2 quality and speed studies."""
    from safetensors import safe_open

    from stdev.paths import TRAINING_RUNS_DIRECTORY
    from stdev.pipelines.ayvae.translator import Translator, align, restore, sample
    from stdev.pipelines.flux2.model import ModelConfig

    if kind in ("base", "1step", "two", "zero"):
        key = f"steppe_{source}_to_ay_{'base' if kind in ('two', 'zero') else kind}"
        path = weight_path(key)
        with safe_open(path, framework="pt") as file:
            config = ModelConfig(**json.loads(file.metadata()["steppe.model_config"]))
        state = load_file(path)
        stats = {k[6:]: state.pop(k).cuda() for k in list(state) if k.startswith("stats.")}
        width = stats["kernel"].shape[1] if source == "h3" else None
        model = Translator(config, "conditioning.guidance_projection.0.weight" in state, width)
        model.load_state_dict(state, assign=True)
        model.cuda()
    else:
        key = f"ayvae_flux_v1_{'quality' if kind == 'quality1' else kind}"
        model, stats = restore(TRAINING_RUNS_DIRECTORY / key / "final.safetensors")
    model.eval().requires_grad_(False).to(dtype=BF16, memory_format=torch.channels_last)
    renderer = ay_decode(effort)
    calls = 1 if model.guided or kind == "1step" else 2 if kind == "two" else 4
    zero = kind in ("quality", "two", "zero")

    def decode(codes: Tensor) -> Tensor:
        """[B,C,h,w] normalized source to [B,3,1024,1024] RGB in unit range."""
        base = align(codes, stats)
        zeros = torch.zeros(len(codes), device="cuda")
        initial = torch.zeros_like(base) if zero else torch.randn_like(base)
        residual = sample(model, codes, base, initial, zeros, zeros.bool(), zeros + 1, calls=calls)
        raw = (base + stats["std"] * residual) * stats["scale"] + stats["center"]
        return renderer(raw)

    sampler = f"{calls} calls, shift 1.25, correction 0.55" if calls > 1 else "RF 1"
    return (
        source,
        split(decode, 4),
        dict(weights=f"{key} + Ay {effort}", sampler=sampler, noise=0 if zero else 1),
    )


def flux_translator(calls: int, renderer: str) -> tuple[str, Decoder, dict]:
    """The original Steppe H3 release, including its post-translation FLUX.2 decoder."""
    from safetensors import safe_open

    from stdev.pipelines.flux2.model import ModelConfig, SamplerConfig
    from stdev.pipelines.h3_translator.distill.student import (
        H3StudentTransformer,
        translate_single_step,
    )
    from stdev.pipelines.h3_translator.model import H3TranslatorTransformer, translate

    key = "steppe_h3_to_flux_" + ("1step" if calls == 1 else "base")
    path = weight_path(key)
    with safe_open(path, framework="pt") as file:
        config = ModelConfig(**json.loads(file.metadata()["steppe.model_config"]))
    state = load_file(path)
    cls = H3StudentTransformer if calls == 1 else H3TranslatorTransformer
    model = cls(config, tuple(state["residual_mean"].flatten().tolist()))
    model.load_state_dict(state, assign=True)
    model.eval().requires_grad_(False).cuda()
    nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
    render = flux_decoder(FLUX[f"flux_{renderer}"])

    def decode(codes: Tensor) -> Tensor:
        """[B,24,64,64] normalized H3 to [B,3,1024,1024] RGB in unit range."""
        hff = torch.full((len(codes),), torch.nan, device="cuda")
        if calls == 1:
            noise = torch.randn((len(codes), 32, 128, 128), device="cuda")
            output = translate_single_step(model, codes, hff, torch.ones_like(hff), noise)
        else:
            seed = int(torch.randint(2**31 - 1, (1,)))
            output = translate(model, codes, hff, SamplerConfig(steps=calls, shift=2.0, seed=seed))
        return render(output)

    return (
        "h3",
        split(decode, 4),
        dict(
            weights=f"{key} + {renderer}",
            sampler=f"Euler {calls}, shift 2" if calls > 1 else "RF 1",
            noise=1,
        ),
    )


def reference(name: str) -> tuple[str, Decoder, dict]:
    """Construct one complete latent-to-RGB route and identify all weights used."""
    if name in FLUX:
        return "flux", flux_decoder(FLUX[name]), dict(weights=FLUX[name], sampler="direct")
    if name in H3:
        return "h3", h3_decoder(H3[name]), dict(weights=H3[name], sampler="256px tiled")
    if name == "h3_taeh3":
        return "h3", tiny_h3(), dict(weights="taeh3", sampler="first causal frame")
    if name == "h3_crisp":
        return "h3", crisp(), dict(weights="h3_crisp", sampler="repeat 5, frame 0")
    if name in ("h3_sol", "h3_sol_single"):
        length = 5 if name == "h3_sol" else 1
        return (
            "h3",
            sol(length),
            dict(weights="h3_sol", sampler=f"repeat {length}, frame 0, reference engine"),
        )
    if name in ("h3_video", "h3_mt"):
        key = "h3_video_vae" if name == "h3_video" else "h3_multiturn"
        return (
            "h3",
            single_frame(key, 5),
            dict(weights=key, sampler="256px tiled, repeat 5, frame 0 after trim"),
        )
    single = {
        "h3_mamad": "mamad_h3_image",
        "h3_500k": "single_frame_h3",
        "h3_dully": "dully_h3_image",
    }
    if name in single:
        key = single[name]
        return "h3", single_frame(key), dict(weights=key, sampler="256px tiled last frame")
    if name == "h3_kijai":
        return (
            "h3",
            preview("kijai_h3_image"),
            dict(weights="kijai_h3_image", sampler="512 + linear"),
        )
    if name == "flux_academia":
        return "flux", preview("flux2_academia"), dict(weights="flux2_academia", sampler="direct")
    if name == "flux_fal":
        return "flux", fal_decoder(), dict(weights="flux2_fal", sampler="direct")
    if name.startswith("flux_capacitor"):
        steps = 1 if name == "flux_capacitor" else int(name.split("_")[-1])
        return (
            "flux",
            capacitor(steps),
            dict(weights="flux2_capacitor", sampler=f"DDIM {steps}", noise=1),
        )
    if "_ay_" in name:
        source, _, kind, effort = name.split("_")
        return ay_translator(source, kind, effort)
    if name.startswith("h3_flux_"):
        _, _, calls, renderer = name.split("_")
        return flux_translator(int(calls), renderer)
    raise KeyError(name)
