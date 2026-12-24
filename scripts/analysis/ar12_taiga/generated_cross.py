"""Cross three prompts and three generator seeds at 1024² and 2048² for a spatial artifact check."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generated_inputs import SUITE, Scene, completed, klein, minimax, prompt_state, prompts

PROMPTS = (SUITE[0], SUITE[1], SUITE[3])
SEEDS = tuple(scene.seed for scene in PROMPTS)
SIZES = (1024, 2048)


def design() -> tuple[Scene, ...]:
    """Reuse the matching four existing draws and give every additional cell its own name."""
    cells = []
    original = {(s.prompt, s.seed, s.height, s.width): s for s in SUITE}
    for size in SIZES:
        for seed in SEEDS:
            for caption in PROMPTS:
                fresh = Scene(
                    f"cross_{size}_{caption.name}_{seed}", size, size, seed, caption.prompt
                )
                cells.append(original.get((caption.prompt, seed, size, size), fresh))
    if len({s.name for s in cells}) != 18 or len(set(cells).intersection(SUITE)) != 4:
        raise ValueError("Expected 18 independent calls per generator, with four reused scenes")
    return tuple(cells)


CROSS = design()
EXTRA = tuple(s for s in CROSS if s not in SUITE)


def sample(source: str) -> None:
    """Add only the missing draws, without changing any main-suite prompt, layout or seed."""
    todo = [s for s in EXTRA if not completed(source, s)]
    if todo:
        if source == "flux":
            klein(todo, "cpu")
        else:
            if any(not prompt_state(s).exists() for s in todo):
                prompts(todo, "cpu")
            minimax(todo, "cpu")
    if not all(completed(source, s) for s in EXTRA):
        raise ValueError("Incomplete crossed sample set")


def decode(source: str) -> None:
    """Reuse the main check's seed convention and continue with disjoint decoder draws."""
    from generated_check import check, models

    decoders, weights = models(source, "cuda", None)
    for i, scene in enumerate(EXTRA, len(SUITE)):
        check(scene, source, i, decoders, weights, "selected", repeat=True, tiles=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sample", "decode", "list"))
    parser.add_argument("source", choices=("flux", "h3"))
    args = parser.parse_args()
    if args.stage == "list":
        for scene in CROSS:
            print(scene.name, scene.height, scene.seed, "main" if scene in SUITE else "extra")
    elif args.stage == "sample":
        sample(args.source)
    else:
        decode(args.source)


if __name__ == "__main__":
    main()
