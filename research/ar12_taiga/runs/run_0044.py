from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=44,
        source="h3",
        label="DINO moments",
        initial=28,
        checkpoint="model",
        architecture="conditioned_v1",
        network={"condition": True},
        gram=0.6,
        effort="medium",
        perceptual=0.25,
        parent=38,
        batch=16,
        seconds=1500,
        rate=6e-05,
        warmup=192,
        seed=6471,
        trainer="distribution_v1",
        options={
            "critic": "features",
            "critic_rate": 2.5e-05,
            "adversarial": 0.01,
            "alignment": 64,
            "mix": {"photos": 1.0},
            "maximum_pixels": 1048576,
            "jitter": 16,
            "smoke_steps": 32,
            "distribution": 0.2,
            "representation": "dino",
        },
    )
