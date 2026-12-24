from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=75,
        source="flux",
        label="Medium from 512 pairs",
        trainer="distribution_v1",
        seconds=3000,
        crop=512,
        batch=4,
        rate=0.00016,
        warmup=512,
        options={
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
            "smoke_steps": 24,
            "calibration": 512,
        },
        seed=78751,
        effort="medium",
        architecture="field_v1",
        network={},
        parent=69,
    )
