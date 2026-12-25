from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=138,
        label="Split third pass across 8× and 16×",
        source="ay",
        task="upscaler",
        size=100,
        calls=1,
        steps=7200,
        warmup=360,
        rate=0.00005,
        batch=1,
        crop=512,
        trainer="deep_v21",
        seed=27891,
        tests=(
            "h3image:2",
            "h3image:4",
            "flux2:2",
            "flux2:4",
            "wan21:2",
            "wan21:4",
            "ay:2",
            "ay:4",
        ),
        options={
            "pretranslated": True,
            "sources": {
                "base_h3image": 0.18,
                "base_flux2": 0.14,
                "base_wan21": 0.1,
                "base_dinac3": 0.05,
                "base_flux1": 0.05,
                "base_kvae30": 0.05,
                "base_sd35": 0.05,
                "base_sd15": 0.05,
                "base_sdxl": 0.05,
                "base_ming": 0.05,
                "base_qwen": 0.05,
                "ay": 0.18,
            },
            "photo_ratio": 0.66,
            "photo_sources": {
                "base_h3image": 0.32,
                "base_flux2": 0.28,
                "base_wan21": 0.2,
                "ay": 0.2,
            },
            "alpha_sources": {"base_ming": 0.3, "base_qwen": 0.3, "ay": 0.4},
            "modes": {
                "single": 0.68,
                "recursive": 0.14,
                "replay": 0.12,
                "third": 0.04,
                "fourth": 0.02,
            },
            "scales": {"512": 0.12, "768": 0.18, "1024": 0.7},
            "single_options": {
                "scales": {"512": 0.105882, "768": 0.158824, "1024": 0.617647, "rgba": 0.117647}
            },
            "save_raw": False,
            "phase": 1,
            "stress": {"probability": 0.21, "sigma": 0.12, "gain": 0.15},
            "replay_hff": True,
            "recursive_options": {
                "scales": {"512": 0.09, "768": 0.135, "1024": 0.525, "rgba": 0.25},
                "alpha_sources": {"basealpha_ming": 0.3, "basealpha_qwen": 0.3, "ay": 0.4},
            },
        },
        parent=137,
    )
