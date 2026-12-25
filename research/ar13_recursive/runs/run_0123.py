from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=123,
        label="500M separate DINO moments for 4×",
        source="ay",
        task="upscaler",
        size=500,
        calls=1,
        steps=7200,
        warmup=360,
        rate=0.00005,
        batch=1,
        crop=512,
        trainer="scale_v19",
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
                "wide_h3image": 0.18,
                "wide_flux2": 0.14,
                "wide_wan21": 0.1,
                "wide_dinac3": 0.05,
                "wide_flux1": 0.05,
                "wide_kvae30": 0.05,
                "wide_sd35": 0.05,
                "wide_sd15": 0.05,
                "wide_sdxl": 0.05,
                "wide_ming": 0.05,
                "wide_qwen": 0.05,
                "ay": 0.18,
            },
            "photo_ratio": 0.66,
            "photo_sources": {
                "wide_h3image": 0.32,
                "wide_flux2": 0.28,
                "wide_wan21": 0.2,
                "ay": 0.2,
            },
            "alpha_sources": {"wide_ming": 0.3, "wide_qwen": 0.3, "ay": 0.4},
            "modes": {"single": 0.68, "recursive": 0.2, "replay": 0.12},
            "scales": {"512": 0.12, "768": 0.18, "1024": 0.7},
            "single_options": {
                "scales": {"512": 0.105882, "768": 0.158824, "1024": 0.617647, "rgba": 0.117647}
            },
            "save_raw": False,
            "phase": 1,
            "stress": {"probability": 0.21, "sigma": 0.12, "gain": 0.15},
            "replay_hff": True,
            "recursive_options": {
                "scales": {"512": 0.099, "768": 0.1485, "1024": 0.5775, "rgba": 0.175},
                "alpha_sources": {"quarter_ming": 0.3, "quarter_qwen": 0.3, "ay": 0.4},
            },
            "recompute_decode": True,
        },
        parent=121,
    )
