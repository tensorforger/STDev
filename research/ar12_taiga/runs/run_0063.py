from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=63,
        source="flux",
        label="Compact + teacher",
        trainer="guided_v1",
        architecture="swift_v1",
        seconds=2400,
        batch=16,
        rate=0.0002,
        warmup=256,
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
            "phase": 0.0,
            "representation": "dino",
            "distribution": 0.2,
            "transfer": True,
            "calibration": 512,
            "teacher": 45,
            "teacher_fraction": 0.65,
            "teacher_edges": 0.25,
        },
        network={"depth": 2, "kernel": 5},
        effort="low",
        seed=28543,
        parent=61,
    )
