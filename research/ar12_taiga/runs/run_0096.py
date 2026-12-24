from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=96,
        source="h3",
        label="4× wider middle",
        initial=60,
        checkpoint="model",
        architecture="swift_v2",
        network={"depth": 2, "kernel": 5, "direct": True, "middle": 96},
        gram=0.6,
        effort="low",
        perceptual=0.25,
        parent=94,
        options={
            "smoke_steps": 24,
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
            "collapse": 512,
        },
        trainer="distribution_v1",
        seconds=3600,
        crop=512,
        batch=4,
        warmup=384,
        seed=82241,
        rate=0.00016,
    )
