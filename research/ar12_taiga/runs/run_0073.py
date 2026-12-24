from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=73,
        source="flux",
        label="Stronger DINO + phase",
        initial=45,
        checkpoint="model",
        architecture="conditioned_v1",
        network={"condition": True},
        gram=0.6,
        effort="medium",
        perceptual=0.25,
        trainer="distribution_v1",
        seconds=3000,
        crop=512,
        batch=4,
        rate=4e-05,
        warmup=256,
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
            "distribution": 0.4,
            "smoke_steps": 24,
        },
        seed=78751,
        parent=71,
    )
