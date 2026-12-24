"""Assemble a private, portable decoder kit for one native latent space."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.vaes.taiga import EFFORTS, SOURCES, decoder_name

GENERATED = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "generated"
NAMES = {"flux": "FLUX.2 Klein 4B", "h3": "MiniMax-H3-Image"}


def quickstart(source: str, examples: dict) -> bytes:
    """Give runnable commands for the included sampler outputs."""
    instructions = [
        f"# Taiga · {NAMES[source]}",
        "",
        "This private kit contains all three BF16 decoders for the same latent",
        "space. Each model can be used independently. See [README.md](README.md)",
        "for dependencies, versions, input normalization and tiled decoding.",
        "The native generator and encoder are separate.",
        "",
        "**24 December revision.** Partial predictor windows use only valid",
        "positions. Use this runtime for sides divisible by 16 but not 64.",
        "",
        "Run these commands from the extracted folder with a CUDA build of",
        "PyTorch, NumPy, Pillow, safetensors and Triton. Each command writes",
        "one image in a new directory under outputs/analysis. The output name",
        "must change when repeating a test in the same folder.",
        "",
        "```bash",
        "sha256sum --check SHA256SUMS",
    ]
    for name, item in examples.items():
        for level in reversed(EFFORTS):
            instructions.append(
                f"python -I decode.py {decoder_name(source, level)} examples/{name}.safetensors "
                f"--key codes --layout normalized --graph --seed {item['seed']} --name {name}_{level}"
            )
    instructions.extend(
        [
            "```",
            "",
            "Compare outputs/analysis/portrait_high/0000.png with examples/portrait_high.png",
            "and examples/portrait_stock.png. The first is the reference from the same",
            "graph on an RTX 5090. Different machines and kernels can change pixels.",
            "The second is the original native decoder output from the same sample.",
            "Stock is a comparison image. There is no ground-truth image for a text prompt.",
            "",
            "The portrait and lettering examples are direct sampler outputs.",
            "They were kept separate from training and benchmark selection. Use the",
            "normalized codes tensor once. The examples/index.json file records prompts,",
            "model revisions, generator seeds and decoder seeds. Low is deterministic.",
            "The generator and decoder seeds serve different purposes.",
            "",
            "The source code license is included in LICENSE. This is an internal",
            "research package. No grant of redistribution rights for weights is implied.",
            "",
        ]
    )
    return "\n".join(instructions).encode()


def collect(source: str, weights: dict) -> dict[str, bytes]:
    """Verify generator provenance and package only rendered examples and their original inputs."""
    files = {}
    examples = {}
    for index, name in enumerate(("portrait", "type")):
        scene = GENERATED / "selected" / source / name
        review = json.loads((scene / "review.json").read_bytes())
        settings = review["settings"]
        trial = settings["trial"]
        latent = (GENERATED / source / "latents" / f"{name}.safetensors").read_bytes()
        if (
            (trial["name"], trial["source"], settings["seed"]) != (name, source, 917 + index)
            or hashlib.sha256(latent).hexdigest() != trial["sha256"]
            or any(
                settings["weights"][level]["sha256"]
                != weights[decoder_name(source, level)]["sha256"]
                for level in EFFORTS
            )
        ):
            raise ValueError(f"Mismatched sample {name}")
        examples[name] = {"trial": trial, "seed": settings["seed"]}
        files[f"examples/{name}.safetensors"] = latent
        for level in ("stock", *EFFORTS):
            contents = (scene / f"{level}.png").read_bytes()
            if hashlib.sha256(contents).hexdigest() != review["files"][level]:
                raise ValueError(f"Mismatched {level} PNG for {name}")
            files[f"examples/{name}_{level}.png"] = contents
    files["examples/index.json"] = (
        json.dumps(examples, indent=2, ensure_ascii=False) + "\n"
    ).encode()
    files["START.md"] = quickstart(source, examples)
    return files


def build(source: str) -> Path:
    """Keep the tested runtime unchanged and check every archive member after writing."""
    artifacts = json.loads((RESEARCH_DIRECTORY / "ar12_taiga/artifacts.json").read_bytes())
    weights = {
        row["filename"]: row
        for row in artifacts
        if row["kind"] == "decoder" and row["source"] == source
    }
    if set(weights) != {decoder_name(source, level) for level in EFFORTS}:
        raise ValueError("Expected all three decoders for this family")
    directory = f"taiga_{source}_v1/"
    destination = EXPORTS_DIRECTORY / f"taiga_{source}_v1.zip"
    temporary = destination.with_suffix(".part")
    with ZipFile(EXPORTS_DIRECTORY / "taiga_runtime.zip") as runtime:
        files = {p.removeprefix("taiga/"): runtime.read(p) for p in runtime.namelist()}
    known = json.loads(files["decoders.json"])
    for name, row in weights.items():
        if any(row[field] != value for field, value in known[name].items()):
            raise ValueError(f"Stale runtime manifest for {name}")
    files.update(collect(source, weights))
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    hashes.update({name: row["sha256"] for name, row in weights.items()})
    files["SHA256SUMS"] = "".join(f"{hashes[n]}  {n}\n" for n in sorted(hashes)).encode()
    with ZipFile(temporary, "w", compression=ZIP_STORED) as kit:
        for name, content in files.items():
            kit.writestr(directory + name, content)
        for name in weights:
            kit.write(EXPORTS_DIRECTORY / name, directory + name)
    with ZipFile(temporary) as kit:
        if (
            kit.read(directory + "SHA256SUMS") != files["SHA256SUMS"]
            or len(kit.infolist()) != len(hashes) + 1
        ):
            raise ValueError("Mismatched inventory")
        for name, checksum in hashes.items():
            with kit.open(directory + name) as member:
                if hashlib.file_digest(member, "sha256").hexdigest() != checksum:
                    raise ValueError(name)
    temporary.replace(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    print(build(parser.parse_args().source))
