from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=215,
        source="flux",
        label="30 min velocity · RGB 2e-05",
        effort="high",
        parent=211,
        initial=99,
        checkpoint="minute_0030",
        architecture="transport_v2",
        network={"calls": 4, "correction": 0.55, "noise": 1.0, "readout": "high", "shift": 1.25},
        trainer="distribution_v1",
        options={
            "smoke_steps": 24,
            "alignment": 64,
            "maximum_pixels": 524288,
            "gradient_calls": 1,
            "prewarm_all": True,
            "crop_alignment": 256,
            "representation": "dino",
            "distribution": 0.2,
            "critic": "features",
            "critic_rate": 2.5e-05,
            "adversarial": 0.01,
            "jitter": 16,
            "pixel": 0.65,
        },
        seconds=1800,
        rate=2e-05,
        warmup=256,
        batch=8,
        crop=256,
        perceptual=0.25,
        gram=0.6,
        seed=18617,
    )
