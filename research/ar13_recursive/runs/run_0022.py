from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=22,
        label="Perturb the translated Ay input",
        source="ay",
        task="upscaler",
        size=100,
        calls=1,
        steps=4800,
        warmup=240,
        rate=0.00002,
        batch=1,
        crop=512,
        trainer="recursion_v2",
        seed=23819,
        tests=(
            "h3image:2",
            "h3image:4",
            "flux2:2",
            "flux2:4",
            "wan21:2",
            "wan21:4",
            "ay:2",
            "ay:4",
            "h3image:2:noisy",
            "flux2:2:noisy",
            "h3image:2:cycle",
            "flux2:2:double",
        ),
        parent=17,
        options={
            "pretranslated": True,
            "sources": {"stock_h3image": 0.35, "stock_flux2": 0.3, "stock_wan21": 0.2, "ay": 0.15},
            "modes": {"single": 0.36, "recursive": 0.4, "replay": 0.24},
            "corruption": 0.2,
        },
    )
