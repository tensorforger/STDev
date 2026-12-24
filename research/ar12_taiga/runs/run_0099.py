from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=99,
        source="flux",
        label="Transfer from H3",
        architecture="transport_v4",
        network={"calls": 4, "correction": 0.55, "noise": 1.0, "readout": "high", "shift": 1.25},
        trainer="latent_v1",
        options={
            "donor": "h3",
            "fit_sha256": "7ab150cda965d0e4b5eacab278c773428209dc6eb7b76b6fd2aca4c85ef5d3f0",
            "context_sha256": "aecfe7784231d69a66b825c1cdd39e670eed08041ae985b0d6f564e2a5b75355",
            "translator_sha256": "08f26d387df1a57cd386c5372a2e356aa345a89164934986ad771f61e3243337",
            "alignment": 64,
            "prewarm_all": True,
            "pure": 0.15,
            "maximum_pixels": 1048576,
            "smoke_steps": 24,
        },
        effort="high",
        seed=18617,
        parent=53,
        seconds=3600,
        crop=256,
        batch=8,
        warmup=256,
        rate=8e-05,
    )
