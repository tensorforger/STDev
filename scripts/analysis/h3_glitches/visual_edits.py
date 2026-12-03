"""
Contact sheet of spot cases for weight edits saved by fit_rank1.py: H3 decode | original student | edited students.

usage: python visual_edits.py SPLIT OUTPUT_PNG EDIT_FILE [EDIT_FILE ...]
"""

import sys

import torch
from evaluation import SpotDecoder, contact_sheet, run_cases
from harness import load_cases, load_student
from saved_edits import apply_saved_edit

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")


if __name__ == "__main__":
    split, output_path, edit_paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    with torch.inference_mode():
        model = load_student()
        cases = load_cases(f"{TEMPORARY}/cases_{split}.pt")
        decoder = SpotDecoder()
        columns = [decoder.reference_views(cases), decoder.views(run_cases(model, cases), cases)]
        for specification in edit_paths:
            path, _, scale_text = specification.partition(":")
            restore = apply_saved_edit(model, torch.load(path), float(scale_text or 1.0))
            columns.append(decoder.views(run_cases(model, cases), cases))
            restore()
        contact_sheet([list(row) for row in zip(*columns)], output_path)
