from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=57,
        source="flux",
        label="Final call + RGB",
        architecture="transport_v2",
        trainer="distribution_v1",
        network={"readout": "high", "calls": 4, "noise": 1.0, "shift": 1.25, "correction": 0.55},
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
        effort="high",
        rate=6e-06,
        batch=8,
        warmup=256,
        seed=18617,
        seconds=3600,
        parent=53,
    )
