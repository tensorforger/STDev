"""Check the Steppe 2.0 gallery against the local model, node and image repositories.

The comparison PNGs, example JSONs and illustrated index must refer to the same graphs.
Use --refresh-copies after changing a featured comparison or the route benchmark.
It only copies those images from the local model repositories into the asset directory.
"""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from make_ayvae_comparisons import DEFAULT_MANIFEST, CardSpec, read_specs
from PIL import Image

ASSET_URL = "https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/"


def check_card(spec: CardSpec, repository: Path) -> bytes | None:
    """Verify the master, preview, embedded graph and any required file input."""
    readme = (repository / "README.md").read_text()
    embedded = None
    for extension in ("jpg", "png"):
        relative = f"assets/{spec.name}.{extension}"
        path = repository / relative
        if relative not in readme:
            raise ValueError(f"{path} is missing from its model card")
        with Image.open(path) as image:
            if image.size != (2400, 1350) or image.mode != "RGB":
                raise ValueError(f"Unexpected comparison dimensions or color mode in {path}")
            if extension == "png":
                embedded = image.info.get("workflow")
            image.verify()
    if not spec.workflow:
        if embedded is not None:
            raise ValueError(f"Unexpected workflow in {spec.name}")
        return None
    workflow = repository / spec.workflow
    content = workflow.read_bytes()
    graph = json.loads(content)
    if spec.workflow not in readme or not embedded or json.loads(embedded) != graph:
        raise ValueError(f"Check the model card and embedded workflow for {workflow}")
    for node in graph["nodes"]:
        if node["type"] == "LoadImage":
            source = workflow.parent / node["widgets_values"][0]
            if f"examples/{source.name}" not in readme:
                raise ValueError(f"Missing sample link for {source}")
            with Image.open(source) as image:
                if spec.alpha and "A" not in image.getbands():
                    raise ValueError(f"Expected transparency in {source}")
                image.verify()
    return content


def check_comfy(repository: Path, workflows: dict[bytes, CardSpec]) -> str:
    """Check the illustrated index, bundled graphs and Git-visible files."""
    examples = repository / "example_workflows"
    index = (examples / "README.md").read_text()
    bundled = {path.read_bytes(): path.name for path in examples.glob("*.json")}
    for content, card in workflows.items():
        thumbnail = f"{ASSET_URL}workflows/{card.name}.jpg"
        rows = [line for line in index.splitlines() if thumbnail in line]
        source = f"https://huggingface.co/TensorForger/{card.repository}/resolve/main"
        link = bundled.get(content, f"{source}/{card.workflow}")
        master = f"{source}/assets/{card.name}.png"
        if len(rows) != 1 or f"]({link})" not in rows[0] or f"]({master})" not in rows[0]:
            raise ValueError(f"Incorrect or missing workflow entry for {card.name}")
    files = subprocess.check_output(
        [
            "git",
            "-C",
            str(repository),
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ]
    )
    for filename in files.decode().split("\0"):
        if Path(filename).suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".webp",
            ".svg",
            ".avif",
        }:
            raise ValueError(f"Image visible to Git in {repository.name}: {filename}")
    return index + "\n" + (repository / "README.md").read_text()


def check_assets(text: str, models: Path, assets: Path, refresh: bool) -> int:
    """Keep local asset copies byte-identical to their source, including PNG metadata."""
    links = set(re.findall(re.escape(ASSET_URL) + r"((?:workflows/)?[\w.-]+\.(?:png|jpg))", text))
    if not links:
        raise ValueError("No image links to the assets repository")
    for relative in sorted(links):
        destination = assets / relative
        if relative.startswith("workflows/"):
            with Image.open(destination) as image:
                if image.size != (200, 200):
                    raise ValueError(f"Unexpected thumbnail size in {destination}")
                image.verify()
            continue
        if relative in {"latent_routes.png", "ming_workflow.jpg"}:
            with Image.open(destination) as image:
                image.verify()
            continue
        matches = list(models.glob(f"*/assets/{relative}"))
        if len(matches) != 1:
            raise ValueError(f"Expected one source for {relative}, found {matches}")
        source = matches[0]
        if destination.is_file() and destination.read_bytes() == source.read_bytes():
            continue
        if not refresh:
            raise ValueError(
                f"Missing or outdated {destination}. Use --refresh-copies to update it."
            )
        shutil.copyfile(source, destination)
        print(f"Copied {relative}")
    return len(links)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--models-directory", type=Path, required=True)
    parser.add_argument("--comfy-directory", type=Path, required=True)
    parser.add_argument("--assets-directory", type=Path, required=True)
    parser.add_argument("--refresh-copies", action="store_true")
    args = parser.parse_args()
    cards = read_specs(args.manifest)
    if len({card.name for card in cards}) != len(cards):
        raise ValueError("Comparison names must be unique across all model repositories")
    workflows = {}
    for card in cards:
        content = check_card(card, args.models_directory / card.repository)
        if content is not None:
            if content in workflows:
                raise ValueError(
                    f"Duplicate workflow for {workflows[content].name} and {card.name}"
                )
            workflows[content] = card
    text = check_comfy(args.comfy_directory, workflows)
    count = check_assets(text, args.models_directory, args.assets_directory, args.refresh_copies)
    print(f"Verified {len(cards)} comparisons, {len(workflows)} workflows and {count} image links.")


if __name__ == "__main__":
    main()
