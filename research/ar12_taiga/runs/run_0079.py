from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=79,
        source="flux",
        label="DINO token critic",
        initial=57,
        checkpoint="model",
        architecture="transport_v2",
        network={"readout": "high", "calls": 4, "noise": 1.0, "shift": 1.25, "correction": 0.55},
        gram=0.6,
        effort="high",
        perceptual=0.25,
        trainer="token_v1",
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
            "token_ratio": 0.35,
        },
        seconds=3600,
        batch=8,
        rate=4e-06,
        warmup=256,
        seed=36919,
        parent=77,
    )
