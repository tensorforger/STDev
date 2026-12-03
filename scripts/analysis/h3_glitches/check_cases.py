"""Baseline check of the spot cases: crop outputs show the glitches, latent spot scores of glitch vs control cases."""

import torch
from evaluation import SpotDecoder, contact_sheet, run_cases, spot_scores
from harness import load_cases, load_student

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")

if __name__ == "__main__":
    with torch.inference_mode():
        model = load_student()
        decoder = SpotDecoder()
        for split in ("dev", "heldout", "control"):
            cases = load_cases(f"{TEMPORARY}/cases_{split}.pt")
            outputs = run_cases(model, cases)
            torch.save(outputs, f"{TEMPORARY}/baseline_{split}.pt")
            scores = spot_scores(outputs, cases)
            print(split, {case.name: round(float(score), 2) for case, score in zip(cases, scores)})
            rows = [
                [reference, view]
                for reference, view in zip(decoder.reference_views(cases), decoder.views(outputs, cases))
            ]
            contact_sheet(rows, f"{TEMPORARY}/check_{split}.png")
