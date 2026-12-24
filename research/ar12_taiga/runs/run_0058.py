from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=58,
        source="h3",
        label="Velocity · large",
        architecture="transport_v2",
        trainer="latent_v1",
        network={
            "readout": "high",
            "calls": 4,
            "noise": 1.0,
            "shift": 1.25,
            "correction": 0.55,
            "width": 1152,
            "hidden": 4608,
            "depth": 24,
            "context": 640,
        },
        options={
            "smoke_steps": 24,
            "alignment": 64,
            "prewarm_all": True,
            "maximum_pixels": 524288,
            "pure": 0.15,
            "pretrained": "flux_transfer",
            "calibration": 512,
        },
        effort="high",
        rate=8e-05,
        batch=8,
        warmup=256,
        seed=18617,
        seconds=3600,
        parent=52,
    )
