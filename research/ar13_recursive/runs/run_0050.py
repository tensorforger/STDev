from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=50,
        label="KVAE 3.0 4-call alternating",
        source="kvae30",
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
            "kvae30:2",
            "kvae30:4",
            "kvae30:1",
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
