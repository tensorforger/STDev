from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=123,
        source="flux",
        label="Mixed at 512",
        effort="medium",
        parent=119,
        initial=None,
        checkpoint="model",
        architecture="field_v1",
        network={},
        trainer="cropmix_v1",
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
        seconds=2400,
        rate=0.00016,
        warmup=512,
        batch=4,
        crop=512,
        perceptual=0.25,
        gram=0.6,
        seed=78751,
    )
