from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=101,
        source="flux",
        label="Transfer + RGB",
        trainer="distribution_v1",
        architecture="transport_v2",
        seed=18617,
        rate=6e-06,
        seconds=3600,
        batch=8,
        parent=57,
        network={"calls": 4, "correction": 0.55, "noise": 1.0, "readout": "high", "shift": 1.25},
        effort="high",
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
        initial=99,
        checkpoint="model",
        warmup=256,
        crop=256,
    )
