from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=49,
        label="FLUX.1 4-call alternating",
        source="flux1",
        task="through",
        calls=4,
        trainer="photos_v5",
        batch=2,
        steps=6400,
        crop=512,
        rate=0.00002,
        warmup=320,
        seed=18671,
        tests=(
            "flux1:2",
            "flux1:4",
            "flux1:1",
        ),
        options={
            "modes": {"translate": 0.5, "single": 0.5},
            "scales": {"512": 0.12, "768": 0.2, "1024": 0.68},
            "translation_scales": {"512": 0.38, "768": 0.18, "1024": 0.44},
            "photo_ratio": 0.66,
            "translation_photos_512": 0.72,
            "token_ratio": 0.35,
        },
    )
