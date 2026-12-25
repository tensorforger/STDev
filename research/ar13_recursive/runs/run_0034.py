from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=34,
        label="100M single pass",
        source="ay",
        task="upscaler",
        size=100,
        calls=1,
        steps=7200,
        warmup=360,
        rate=0.00002,
        batch=1,
        crop=512,
        trainer="photos_v5",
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
            "sources": {"pilot_h3image": 0.32, "pilot_flux2": 0.28, "pilot_wan21": 0.2, "ay": 0.2},
            "photo_ratio": 0.66,
            "alpha_sources": {"stock_ming": 0.3, "stock_qwen": 0.3, "ay": 0.4},
            "modes": {"single": 1, "recursive": 0},
            "scales": {"512": 0.12, "768": 0.18, "1024": 0.7},
            "single_options": {
                "scales": {"512": 0.1104, "768": 0.1656, "1024": 0.644, "rgba": 0.08}
            },
        },
    )
