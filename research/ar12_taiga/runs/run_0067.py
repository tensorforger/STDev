from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=67,
        source="flux",
        label="Direct 8× RGB",
        initial=47,
        checkpoint="model",
        architecture="packed_v1",
        network={"depth": 2, "packed": True},
        gram=0.6,
        effort="low",
        perceptual=0.25,
        trainer="distribution_v1",
        seconds=2400,
        batch=16,
        rate=0.0002,
        warmup=256,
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
            "phase": 0.0,
            "representation": "dino",
            "distribution": 0.2,
            "collapse": 512,
        },
        seed=28543,
        parent=65,
    )
