from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=87,
        source="flux",
        label="Extended one-pass",
        initial=33,
        checkpoint="model",
        architecture="bridge_v2",
        network={"readout": "medium", "noise": 1.0, "extra_channels": 64, "native_skip": True},
        gram=0.6,
        effort="medium",
        perceptual=0.25,
        trainer="distribution_v1",
        options={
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
            "smoke_steps": 24,
        },
        seed=44243,
        crop=512,
        batch=4,
        seconds=3600,
        rate=1.2e-05,
        warmup=256,
        parent=85,
    )
