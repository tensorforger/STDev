from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=95,
        label="FLUX.2 paired clean consistency",
        source="flux2",
        size=100,
        task="through",
        calls=1,
        parent=94,
        trainer="consistency_v12",
        batch=2,
        steps=5600,
        crop=512,
        rate=0.00002,
        warmup=280,
        seed=19051,
        tests=(
            "flux2:2",
            "flux2:4",
            "flux2:1",
            "flux2:2:mild",
            "flux2:2:noisy",
            "flux2:2:jpeg",
            "flux2:2:relay",
        ),
        options={
            "modes": {"translate": 0.5, "single": 0.5},
            "scales": {"512": 0.12, "768": 0.14, "1024": 0.74},
            "photo_ratio": 0.75,
            "translation_photos_1024": 0.75,
            "translation_photos_512": 0.4,
            "token_ratio": 0.35,
            "single_options": {
                "sources": {
                    "flux2": 0.64,
                    "cycled_flux2": 0.12,
                    "relay_flux2": 0.12,
                    "drift_flux2": 0.12,
                },
                "photo_sources": {"flux2": 1},
            },
            "recompute_decode": True,
            "save_raw": False,
            "consistency": 0.08,
        },
    )
