"""Separate decoder texture from a literal request for grain in the portrait caption."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generated_cross import CROSS, EXTRA, PROMPTS, SEEDS, SIZES
from generated_inputs import SUITE, Scene, completed, klein, minimax, prompt_state, prompts


def without_grain() -> tuple[tuple[Scene, Scene], ...]:
    """Remove only the final clause, leaving the seed, canvas and remaining caption identical."""
    portrait = PROMPTS[0].prompt
    clause = ", soft film grain."
    if not portrait.endswith(clause):
        raise ValueError("Review the portrait caption")
    revised = portrait.removesuffix(clause) + "."
    pairs = tuple(
        (scene, replace(scene, name=f"clean_{scene.height}_{scene.seed}", prompt=revised))
        for scene in CROSS
        if scene.prompt == portrait
    )
    if {(s.height, s.seed) for s, _ in pairs} != {(h, seed) for h in SIZES for seed in SEEDS}:
        raise ValueError("Expected a complete size by seed design")
    return pairs


PAIRS = without_grain()


def sample(source: str) -> None:
    """Reuse all six original portraits from the crossed input experiment."""
    if not all(completed(source, scene) for scene, _ in PAIRS):
        raise ValueError("Run the original matched-seed design first")
    todo = [scene for _, scene in PAIRS if not completed(source, scene)]
    if todo:
        if source == "flux":
            klein(todo, "cpu")
        else:
            if any(not prompt_state(scene).exists() for scene in todo):
                prompts(todo, "cpu")
            minimax(todo, "cpu")
    if not all(completed(source, scene) for _, scene in PAIRS):
        raise ValueError("Missing revised prompts")


def decode(source: str) -> None:
    """Use exactly the same two Taiga seeds as the corresponding original, on the selected models."""
    from generated_check import check, models

    decoders, weights = models(source, "cuda", None)
    for original, revised in PAIRS:
        index = (SUITE + EXTRA).index(original)
        check(revised, source, index, decoders, weights, "selected", repeat=True, tiles=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sample", "decode", "list"))
    parser.add_argument("source", choices=("flux", "h3"))
    args = parser.parse_args()
    if args.stage == "list":
        for before, after in PAIRS:
            print(before.name, after.name, after.prompt)
    elif args.stage == "sample":
        sample(args.source)
    else:
        decode(args.source)


if __name__ == "__main__":
    main()
