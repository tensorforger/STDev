from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=98,
        source="h3",
        label="Transfer from FLUX.2",
        architecture="transport_v4",
        network={"calls": 4, "correction": 0.55, "noise": 1.0, "readout": "high", "shift": 1.25},
        trainer="latent_v1",
        options={
            "donor": "flux",
            "fit_sha256": "52a9de1b528ab0e9049a948396ed40264ac72ae86f64fcb7f42fd4d9fbc1b1ea",
            "context_sha256": "f05e67a85f985d92de7676c5ffbf93f840ff81c4a9a46dfaf164769ffd45be03",
            "translator_sha256": "03e01ff00586ad127ad7807dd7bc14ce0225a19c8fe7cadd5ca13a340e1dbfed",
            "alignment": 64,
            "prewarm_all": True,
            "pure": 0.15,
            "maximum_pixels": 1048576,
            "smoke_steps": 24,
        },
        effort="high",
        seed=18617,
        parent=52,
        seconds=3600,
        crop=256,
        batch=8,
        warmup=256,
        rate=8e-05,
    )
