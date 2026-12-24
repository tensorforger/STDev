"""Reuse four captions and generator seeds at a canvas with two partial 64-pixel windows."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generated_inputs import SUITE, Scene, completed, klein, minimax, prompt_state, prompts

ORIGINAL = tuple(SUITE[i] for i in (0, 1, 3, 6))
PARTIAL = tuple(Scene(f"border_{s.name}", 1056, 1056, s.seed, s.prompt) for s in ORIGINAL)


def sample(source: str) -> None:
    """Generate the additional draws in isolation from the main study."""
    if any((s.width, s.height) != (1024, 1024) for s in ORIGINAL):
        raise ValueError("Expected square controls")
    todo = [scene for scene in PARTIAL if not completed(source, scene)]
    if todo:
        if source == "flux":
            klein(todo, "cpu")
        else:
            if any(not prompt_state(scene).is_file() for scene in todo):
                prompts(todo, "cpu")
            minimax(todo, "cpu")
    if not all(completed(source, scene) for scene in ORIGINAL + PARTIAL):
        raise ValueError("Missing border input")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("h3", "flux"))
    sample(parser.parse_args().source)
