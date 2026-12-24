from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=97,
        source="flux",
        label="8× · one trunk conv",
        initial=67,
        checkpoint="model",
        architecture="compact_v1",
        network={"depth": 0, "packed": True, "skip_trunk": False},
        gram=0.6,
        effort="low",
        perceptual=0.25,
        parent=95,
        options={
            "smoke_steps": 24,
            "alignment": 64,
            "crop_alignment": 256,
            "maximum_pixels": 1048576,
            "prewarm_all": True,
            "critic": "features",
            "critic_rate": 2.5e-05,
            "adversarial": 0.01,
            "jitter": 16,
            "phase": 1.0,
            "representation": "dino",
            "distribution": 0.2,
            "refit": 512,
        },
        trainer="distribution_v1",
        seconds=3600,
        crop=512,
        batch=4,
        warmup=384,
        seed=82241,
        rate=0.00016,
    )
