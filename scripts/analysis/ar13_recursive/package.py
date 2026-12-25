"""Export reloadable Steppe 2.0 candidates with original calibration, attribution and source hashes."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.weights import weight_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manual import PROJECTION, default_digest
from runtime import COMMIT, FOLDER

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
sys.path.insert(0, str(FOLDER))
sys.path.insert(0, str(FOLDER / "scripts"))
from export_ayvae_models import SOURCES
from routes import checkpoint, initial_translator, initial_upscaler
from steppe import ayvae, catalog, load_translator_file, load_upscaler_file
from steppe.model import ModelInfo, make_release_metadata

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"
CODEC = weight_path("ayvae_2d")
RELEASE = EXPORTS_DIRECTORY / "Steppe-AyVAE-Recursive"
CONTROL = OUTPUT / "release_control"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(entry: catalog.CatalogEntry) -> tuple[str, Path, str]:
    if entry.source_latent_space:
        source, license_name = SOURCES[entry.source_latent_space]
        calls = 1 if entry.kind == "single_step" else 4
        return f"{source}_{calls}", initial_translator(source, calls), license_name
    size = int(re.search(r"_(\d+)M_", entry.file_name)[1])
    return f"ay_{size}", initial_upscaler(size), "MIT"


def convert(
    entry: catalog.CatalogEntry, destination: Path, spec: dict, control: bool, codec: dict
) -> dict:
    """Use the public file schema and verify strict reloading with the matching reference loader."""
    key, original, license_name = identity(entry)
    is_translator = bool(entry.source_latent_space)
    part = "translator" if is_translator else "upscaler"
    label = "translator" if is_translator else "steppe"
    parent = original if control else checkpoint(spec["run"], part, spec.get("weights", "ema"))
    digest = sha256(parent)
    if is_translator:
        stem = Path(entry.file_name).stem + ("" if control else "_ar13")
    else:
        stem = Path(entry.file_name).stem.replace(
            "ayvae_2d", "ayvae_2d" if control else "ayvae_recursive"
        )
    destination.mkdir(exist_ok=True, parents=True)
    path = destination / f"{stem}.safetensors"
    state = {}
    response = {}
    with safe_open(parent, framework="pt") as handle, safe_open(original, framework="pt") as base:
        info = json.loads(handle.metadata()[label])
        config = info["config" if is_translator else "model_config"].copy()
        if config.pop("base_mlp_hidden", 0):
            raise ValueError(parent)
        for name in handle.keys():
            if name.startswith("stats."):
                value = handle.get_tensor(name)
                if not torch.equal(value, base.get_tensor(name)):
                    raise ValueError((key, name, "changed calibration"))
                if name != "stats.offset":
                    state[name] = value.float()
            elif is_translator or name.startswith("ema."):
                state[name.removeprefix("ema.")] = handle.get_tensor(name).bfloat16()
        if not control:
            lineage = json.loads(handle.metadata()["ar13"])
            if lineage["part"] != part or lineage["plan"]["number"] != spec["run"]:
                raise ValueError((lineage, spec))
            if is_translator:
                expected = (lineage["plan"]["source"], lineage["plan"]["calls"])
                if key != f"{expected[0]}_{expected[1]}":
                    raise ValueError((key, expected))
            elif key != f"ay_{lineage['plan']['size']}":
                raise ValueError(key)
            elif lineage["plan"]["trainer"] == "calibration_v22":
                plan = lineage["plan"]
                ancestor = checkpoint(
                    plan["upscaler"], "upscaler", plan["options"].get("upscaler_weights", "ema")
                )
                with safe_open(ancestor, framework="pt") as starting:
                    if set(starting.keys()) != set(handle.keys()):
                        raise ValueError(ancestor)
                    changes = [
                        name
                        for name in handle.keys()
                        if not torch.equal(starting.get_tensor(name), handle.get_tensor(name))
                    ]
                    if not changes or not all(
                        name.startswith("ema." + PROJECTION) for name in changes
                    ):
                        raise ValueError((ancestor, changes))
                    digest_before = default_digest(starting.keys(), starting.get_tensor)
                if default_digest(state, state.__getitem__) != digest_before:
                    raise ValueError("Default upscaler parameters changed in manual calibration")
                response = dict(
                    manual_detail=dict(
                        parent=plan["upscaler"],
                        weights=plan["options"].get("upscaler_weights", "ema"),
                        parent_sha256=sha256(ancestor),
                        default_sha256=digest_before,
                        changes=sorted(name.removeprefix("ema.") for name in changes),
                    )
                )
    for name in ("rgb_center", "rgb_scale"):
        state["stats." + name] = torch.tensor(codec[name]).float().view(1, 32, 1, 1)
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError(f"Nonfinite tensor in {parent}")
    card = ModelInfo(
        stem, entry.latent_space, entry.kind, entry.version, config, entry.source_latent_space
    )
    description = entry.description + (
        " AR13 stock control." if control else " AR13 fine-tuned research candidate."
    )
    header = make_release_metadata(card, stem, description)
    header["modelspec.license"] = license_name
    header["steppe.source"] = (
        original.parent.name if control else f"ar13_recursive/run_{spec['run']:04d}/{parent.name}"
    )
    header["steppe.source_sha256"] = digest
    header["steppe.original_sha256"] = sha256(original) if original != parent else digest
    temporary = path.with_suffix(".tmp")
    save_file(state, temporary, metadata=header)
    loader = load_translator_file if is_translator else load_upscaler_file
    loaded = loader(str(temporary), resolve_vae=lambda: str(CODEC))
    if loaded.info.kind != entry.kind or loaded.info.latent_space != entry.latent_space:
        raise ValueError(key)
    for name, tensor in state.items():
        if not torch.equal(loaded.model.state_dict()[name], tensor):
            raise ValueError((key, name, "loader changed weights"))
    if path.exists() and sha256(path) != sha256(temporary):
        with safe_open(path, framework="pt") as existing:
            if existing.metadata() != header or set(existing.keys()) != set(state):
                raise FileExistsError(path)
            if not all(
                torch.equal(existing.get_tensor(name), tensor) for name, tensor in state.items()
            ):
                raise FileExistsError(path)
        temporary.unlink()
    else:
        temporary.replace(path)
    summary = dict(
        name=path.name,
        sha256=sha256(path),
        source_sha256=digest,
        bytes=path.stat().st_size,
        license=license_name,
        original=original.parent.name,
        kind=entry.kind,
        **spec,
        **response,
    )
    print(key, path.name, summary["sha256"][:12], flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--stock", action="store_true")
    selector.add_argument("--selection", type=Path)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    codec = ayvae.read_metadata(str(CODEC))
    entries = [
        e
        for e in catalog.CATALOG
        if e.latent_space == "ayvae_v1" and (e.source_latent_space or e.kind == "single_step")
    ]
    if len(entries) != 25:
        raise ValueError(len(entries))
    configs = {identity(e)[0]: e for e in entries}
    chosen = {key: {} for key in configs} if args.stock else json.loads(args.selection.read_text())
    root = args.directory or (CONTROL if args.stock else RELEASE)
    records = {}
    for key in args.only or chosen:
        records[key] = convert(configs[key], root, chosen[key], args.stock, codec)
    report = dict(runtime=COMMIT, ayvae_sha256=sha256(CODEC), models=records)
    name = "manifest.json" if not args.only else "partial.json"
    (root / name).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
