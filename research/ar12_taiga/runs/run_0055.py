from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=55,
        source="flux",
        label="Velocity + RGB",
        architecture="transport_v2",
        trainer="joint_v1",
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
            "pure": 0.15,
            "velocity": 0.2,
            "image_gradient": 0.1,
        },
        effort="high",
        rate=1.5e-05,
        batch=8,
        warmup=256,
        seed=18617,
        seconds=3600,
        parent=53,
    )
