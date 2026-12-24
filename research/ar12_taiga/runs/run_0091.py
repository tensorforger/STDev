from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=91,
        source="flux",
        label="Wide spatial WiT",
        initial=71,
        checkpoint="model",
        architecture="field_v2",
        network={"field_width": 320, "width": 768, "depth": 8},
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
            "field_init": "1step",
        },
        seed=44243,
        crop=512,
        batch=4,
        seconds=3600,
        rate=4e-05,
        warmup=256,
        parent=89,
    )
