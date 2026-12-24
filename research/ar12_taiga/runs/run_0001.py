from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(number=1, source="flux", label="Conv 192", parent=None, network={"kind": "conv"})
