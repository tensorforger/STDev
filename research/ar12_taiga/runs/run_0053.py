from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=53,
        source="flux",
        label="Velocity · base",
        architecture="transport_v2",
        trainer="latent_v1",
        network={"readout": "high", "calls": 4, "noise": 1.0, "shift": 1.25, "correction": 0.55},
        options={
            "smoke_steps": 24,
            "alignment": 64,
            "prewarm_all": True,
            "maximum_pixels": 1048576,
            "pure": 0.15,
        },
        effort="high",
        rate=5e-05,
        batch=8,
        warmup=256,
        seed=18617,
        seconds=3600,
    )
