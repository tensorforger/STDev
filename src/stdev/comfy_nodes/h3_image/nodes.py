"""
ComfyUI nodes of the MiniMax-H3-Image -> FLUX.2 latent translator: H3-Image latents in, FLUX.2 latents out (decode
them with a FLUX.2 VAE, best with the FLUX.2 small decoder). Multi-step translator and single step distilled student.
"""

import torch

from stdev.comfy_nodes import common
from stdev.comfy_nodes.h3_image.sampling import (
    DistilledTranslateSettings,
    TranslateSettings,
    to_image_latents,
    translate_latents,
    translate_latents_single_step,
)
from stdev.pipelines.flux2.model import LATENT_CHANNELS, ModelConfig
from stdev.pipelines.h3_translator.distill.student import H3StudentTransformer
from stdev.pipelines.h3_translator.model import H3TranslatorTransformer

VAE_NAME = "h3_image"
ARCHITECTURE = "H3TranslatorTransformer"
DISTILLED_ARCHITECTURE = "H3StudentTransformer"
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
CATEGORY = "STDev/H3-Image"
HFF_TOOLTIP = "High frequency feature (Immerkaer, [0...1]) of the target image. -1 = no hff conditioning (null embedding, as benchmarked)."


class H3TranslatorHandle:
    def __init__(self, model: H3TranslatorTransformer) -> None:
        self.model = model


def build_translator(
    model_class: type[H3TranslatorTransformer], model_name: str, dtype: str
) -> H3TranslatorTransformer:
    """
    Model in the requested dtype; the linear base and residual statistics buffers stay float32.
    """
    weights, config = common.load_checkpoint(model_name)
    config["residual_std"] = tuple(config["residual_std"])
    model = model_class(ModelConfig(**config), (0.0,) * LATENT_CHANNELS)
    model.load_state_dict(weights)
    model = model.to(DTYPES[dtype]).eval().requires_grad_(False)
    for name, _ in list(model.named_buffers()):
        if name not in weights:
            continue
        owner_name, _, buffer_name = name.rpartition(".")
        owner = model.get_submodule(owner_name) if owner_name else model
        setattr(owner, buffer_name, weights[name].float())
    return model


class LoadH3Translator:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("H3_TRANSLATOR",)
    RETURN_NAMES = ("translator",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model_name": (common.list_checkpoints(VAE_NAME, ARCHITECTURE),),
                "dtype": (list(DTYPES), {"default": "bfloat16"}),
            }
        }

    def load(self, model_name: str, dtype: str) -> tuple[H3TranslatorHandle]:
        return (H3TranslatorHandle(build_translator(H3TranslatorTransformer, model_name, dtype)),)


class LoadH3DistilledTranslator:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("H3_DISTILLED_TRANSLATOR",)
    RETURN_NAMES = ("translator",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model_name": (common.list_checkpoints(VAE_NAME, DISTILLED_ARCHITECTURE),),
                "dtype": (list(DTYPES), {"default": "bfloat16"}),
            }
        }

    def load(self, model_name: str, dtype: str) -> tuple[H3TranslatorHandle]:
        return (H3TranslatorHandle(build_translator(H3StudentTransformer, model_name, dtype)),)


def optional_hff(value: float) -> float | None:
    return None if value < 0 else value


class TranslateH3ToFlux2:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("flux2_latent",)
    FUNCTION = "translate"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "translator": ("H3_TRANSLATOR",),
                "h3_latent": ("LATENT",),
                "steps": ("INT", {"default": 30, "min": 1, "max": 200}),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": 30.0,
                        "step": 0.1,
                        "tooltip": "1 = no guidance (single pass). Guidance contrasts hff against negative_hff.",
                    },
                ),
                "hff": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": HFF_TOOLTIP}),
                "negative_hff": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "High frequency feature of the negative branch. -1 = null embedding.",
                    },
                ),
                "shift": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "noise_scale": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Initial noise temperature."},
                ),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**63 - 1}),
            }
        }

    def translate(
        self,
        translator: H3TranslatorHandle,
        h3_latent: dict,
        steps: int,
        cfg: float,
        hff: float,
        negative_hff: float,
        shift: float,
        noise_scale: float,
        seed: int,
    ) -> tuple[dict]:
        samples = to_image_latents(h3_latent["samples"])
        settings = TranslateSettings(
            steps=steps,
            cfg=cfg,
            hff=optional_hff(hff),
            negative_hff=optional_hff(negative_hff),
            shift=shift,
            noise_scale=noise_scale,
            seed=seed,
        )
        progress_bar = common.make_progress_bar(samples.shape[0] * steps)

        def on_step() -> None:
            common.check_interrupted()
            progress_bar.update(1)

        with common.on_device(translator.model) as device:
            translated = translate_latents(translator.model, samples, settings, device, on_step)
        return ({"samples": translated},)


class TranslateH3ToFlux2Distilled:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("flux2_latent",)
    FUNCTION = "translate"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "translator": ("H3_DISTILLED_TRANSLATOR",),
                "h3_latent": ("LATENT",),
                "guidance": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": 5.0,
                        "step": 0.1,
                        "tooltip": "Distilled classifier free guidance (hff vs null), trained on 1-2. 1 = no guidance; has no effect with hff = -1.",
                    },
                ),
                "hff": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": HFF_TOOLTIP}),
                "noise_scale": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Noise temperature."},
                ),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**63 - 1}),
            }
        }

    def translate(
        self,
        translator: H3TranslatorHandle,
        h3_latent: dict,
        guidance: float,
        hff: float,
        noise_scale: float,
        seed: int,
    ) -> tuple[dict]:
        samples = to_image_latents(h3_latent["samples"])
        settings = DistilledTranslateSettings(
            guidance=guidance, hff=optional_hff(hff), noise_scale=noise_scale, seed=seed
        )
        progress_bar = common.make_progress_bar(samples.shape[0])

        def on_sample() -> None:
            common.check_interrupted()
            progress_bar.update(1)

        with common.on_device(translator.model) as device:
            translated = translate_latents_single_step(translator.model, samples, settings, device, on_sample)
        return ({"samples": translated},)


NODE_CLASS_MAPPINGS = {
    "STDevLoadH3Translator": LoadH3Translator,
    "STDevLoadH3DistilledTranslator": LoadH3DistilledTranslator,
    "STDevTranslateH3ToFlux2": TranslateH3ToFlux2,
    "STDevTranslateH3ToFlux2Distilled": TranslateH3ToFlux2Distilled,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "STDevLoadH3Translator": "Load H3 -> FLUX.2 Translator",
    "STDevLoadH3DistilledTranslator": "Load H3 -> FLUX.2 Distilled Translator",
    "STDevTranslateH3ToFlux2": "Translate H3 Latent to FLUX.2",
    "STDevTranslateH3ToFlux2Distilled": "Translate H3 Latent to FLUX.2 (1 step)",
}
