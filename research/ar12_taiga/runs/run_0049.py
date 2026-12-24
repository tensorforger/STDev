from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=49,
        source="flux",
        label="Coarse + middle",
        initial=19,
        checkpoint="model",
        architecture="swift_v1",
        network={"native_depth": 2, "depth": 3, "mid_depth": 1, "kernel": 5},
        gram=0.6,
        effort="low",
        perceptual=0.25,
        parent=47,
        trainer="distribution_v1",
        options={
            "mix": {"photos": 1.0},
            "maximum_pixels": 1048576,
            "jitter": 16,
            "critic": "features",
            "critic_rate": 2.5e-05,
            "adversarial": 0.01,
            "alignment": 64,
            "smoke_steps": 32,
            "representation": "dino",
            "distribution": 0.2,
        },
        batch=16,
        seconds=1800,
        rate=0.0002,
        warmup=256,
        seed=5785,
    )
