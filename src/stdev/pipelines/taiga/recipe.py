"""Check whether a training configuration is portable to a new encoder."""


def incompatibility(trainer: str, perceptual: float, gram: float, settings: dict) -> str | None:
    """Describe the first unsupported loss or crop setting, if present."""
    velocity = trainer == "latent_v1"
    if velocity and settings.get("pure") != 0.15:
        return "Only the 15% pure-noise velocity stage is supported"
    if not velocity and not (
        trainer
        in {
            "distribution_v1",
            "token_v1",
            "long_v1",
            "long_v2",
            "cropmix_v1",
            "ranking_v1",
            "image_phase_v1",
        }
        and (perceptual, gram) == (0.25, 0.6)
        and settings.get("critic") == "features"
        and settings.get("critic_rate") == 2.5e-5
        and settings.get("adversarial") == 0.01
        and settings.get("representation")
        == ("dino" if settings.get("distribution") or settings.get("token_ratio") else "vgg")
    ):
        return "Different training objective"
    if settings.get("alignment") != 64 or settings.get("maximum_pixels", 0) < 256**2:
        return "Unsupported crop settings"
    return None
