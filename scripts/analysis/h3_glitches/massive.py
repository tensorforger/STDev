"""Units behind the extreme (massive) post GELU activations: max |z| per case and the raw activation values."""

from harness import load_cases
from outliers import TEMPORARY, collect, load_student

if __name__ == "__main__":
    model = load_student()
    cases = load_cases(f"{TEMPORARY}/cases_dev.pt") + load_cases(f"{TEMPORARY}/cases_heldout.pt")
    controls = load_cases(f"{TEMPORARY}/cases_control.pt")
    glitch = collect(model, cases)
    control = collect(model, controls)
    for block in range(18):
        name = f"neuron {block}"
        values, units = glitch[name].max(dim=1)
        hits = [
            (case.name, int(unit), round(float(value))) for case, unit, value in zip(cases, units, values) if value > 40
        ]
        control_values, control_units = control[name].max(dim=1)
        control_hits = [
            (case.name, int(unit), round(float(value)))
            for case, unit, value in zip(controls, control_units, control_values)
            if value > 40
        ]
        if hits or control_hits:
            print(f"block {block:2d} glitch {hits}  control {control_hits}")
