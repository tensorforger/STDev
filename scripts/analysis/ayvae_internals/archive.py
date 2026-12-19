"""Check the completed study, then bundle results without model weights or training images."""

import hashlib
import io
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas import read
from summarize import PRIMARY, ROOT, batches, combined_trials, load

TABLES = ROOT / "tables"
SOURCES = Path(__file__).resolve().parent
REPORT = REPOSITORY_ROOT / "reports" / "ayvae" / "internals.md"
NOTES = """Steppe–AyVAE · Hour 20
Start with reports/ayvae/internals.md and reports/ayvae/internals/summary.json.
The report's links to other STDev code and the reproduction commands are relative to the full checkout.

All numerical archives can be read with numpy.load(..., allow_pickle=False).
Use one-based block, head and neuron numbers and zero-based Axis image IDs.
The mixed sets have one noise draw per whole image. Inside each archive all interventions share the same draw.

measurements/ema_full.npz contains 128 whole images. Rows are image digests.
The references array contains intact then linear-reference MSE in the 48 latent channels.
For the removal, routing, phase and late experiments, the last dimension of results gives
RGB and alpha MSE changes, RGB and alpha mean squared prediction changes,
interior MSE change and the largest absolute prediction change.
The 48-channel delta is (2 × RGB delta + alpha delta) / 3. All deltas are intervention minus intact.
Ratios are RMS update divided by input RMS. The 26 columns follow S1, S2, B01 through B24.
The raw test uses 128 images disjoint from the first 128 EMA images.

In opacity.npz condition 0 is native and 1 is opaque. The regions are boundary and other tokens.
The alpha_decode and alpha_blocks archives contain errors on teacher-decoded masks.
Axis scores include their own column labels. Detail scores are AlexNet LPIPS in the same order.
For the attention files, maps are averages over complete windows, in block, head, query and key order.
Pairs are per-draw similarity scores. Use pair_names and scalar_names to identify columns.
The search file contains descriptor statistics over all neurons. The individual feature files identify the same
neurons across validation examples, transformations, sampling calls and different model checkpoints.
The grid file contains signed RGB prediction errors averaged by position modulo 16, plus per-crop MSE.
The scripts folder contains analysis entry points. Datasets, network weights and the STDev package are separate.
"""


def check_files() -> dict:
    """Cross-check the image partitions and recompute all 506 aggregate effects from the completed batches."""
    first = batches(PRIMARY / "full")
    extended = (PRIMARY / "confirm" / "batch_0735.npz").exists()
    second = batches(PRIMARY / "confirm") if extended else batches(ROOT / "h20_raw" / "confirm")
    full = combined_trials(first, second) if extended else first
    assert len(first["rows"]) == len(second["rows"]) == 128
    assert not set(first["rows"]) & set(second["rows"])
    assert full["results"].shape == (len(full["rows"]), 506, 6)
    assert np.all(np.unique(full["sources"], return_counts=True)[1] == len(full["rows"]) // 4)
    groups = [set(first["rows"]), set(second["rows"])]
    for name in ("main", "routing", "phase", "late", "opacity"):
        data = batches(PRIMARY / name, ("opacity", "changes"))
        groups.append(set(data["rows"]))
    with np.load(PRIMARY / "attention_main.npz") as original:
        groups.append(set(original["identities"]))
        for file in ROOT.glob("h??_*/attention_main.npz"):
            with np.load(file) as alternate:
                for label in ("identities", "sigma", "mask", "sources", "sizes"):
                    np.testing.assert_array_equal(original[label], alternate[label])
                np.testing.assert_allclose(alternate["maps"].sum(-1), 1.0, atol=1e-5)
    assert len(set.union(*groups)) == sum(map(len, groups)) == 736
    for path in (PRIMARY / "mean", ROOT / "h20_raw" / "confirm"):
        if not (path / "batch_0735.npz").exists():
            continue
        trial = batches(path)
        for key in ("rows", "sizes", "sigma", "mask", "hff", "variants"):
            np.testing.assert_array_equal(second[key], trial[key])
    heads = read(TABLES / "heads.csv")
    blocks = read(TABLES / "blocks.csv")
    assert len(heads) == 432 and len(blocks) == 26 and len(read(TABLES / "pairs.csv")) == 3672
    computed = {r["name"]: r["delta"] for r in heads + blocks}
    for row in blocks[2:]:
        computed[row["name"] + ".A"] = row["attention_delta"]
        computed[row["name"] + ".F"] = row["mlp_delta"]
    expected = [computed[name] for name in full["names"]]
    rgb, alpha = full["results"][..., :2].astype(float).mean(0).T
    np.testing.assert_allclose((2 * rgb + alpha) / 3, expected, rtol=1e-7, atol=1e-10)
    assert np.all(np.isfinite(full["results"]))
    assert all(
        row["low"] <= row["high"] and row["sim_low"] <= row["sim_high"] for row in heads + blocks
    )
    other = set(batches(PRIMARY / "offsets")["rows"])
    masks = set(batches(PRIMARY / "alpha_verify")["rows"])
    assert len(other | masks) == 128 and not (other | masks) & set.union(*groups)
    discovery = set(np.load(PRIMARY / "features" / "search.npz")["indices"])
    validation = set(np.load(PRIMARY / "features" / "validation.npz")["indices"])
    controls = set(np.load(PRIMARY / "features" / "transform.npz")["indices"])
    panel = set(np.load(PRIMARY / "features" / "panel.npz")["indices"])
    assert len(discovery | validation | controls | panel) == 350
    samples = load(TABLES / "summary.json")
    assert samples["rollout"]["samples"] == 30 and samples["alpha_decode"]["samples"] == 96
    np.testing.assert_allclose(
        samples["full"]["baseline"]["mean"], full["references"][:, 0].mean(dtype=float), rtol=1e-7
    )
    return full


def publish(measurements: Path) -> None:
    """Copy all user-facing files to a self-contained folder with stable local names."""
    folder = ROOT / "hour_20"
    pages = ROOT / "figures"
    destinations = {
        "index.html": ROOT / "Steppe-AyVAE-internals.html",
        "overview.pdf": pages / "Steppe-AyVAE-internals.pdf",
        measurements.name: measurements,
    }
    for relative, source in (("pages", pages), ("tables", TABLES)):
        for path in source.iterdir():
            if path.suffix in (".csv", ".json") or path.name.endswith("_page.png"):
                destinations[relative + "/" + path.name] = path
    for alias, stem in {
        "response_patches": "patch",
        "feature_maps": "feature",
        "decoded_skips": "decoded",
        "attention_2x2": "phase",
        "almost_uniform": "mixing",
        "opacity_maps": "opacity",
        "routing_benefit": "offset",
    }.items():
        src = ROOT / (alias + ".png")
        destinations[src.name] = src if src.is_file() else pages / (stem + "_page.png")
    for name, path in destinations.items():
        target = folder / name
        target.parent.mkdir(exist_ok=True, parents=True)
        temporary = target.with_suffix(".partial" + target.suffix)
        shutil.copy(path, temporary)
        with path.open("rb") as original, temporary.open("rb") as copied:
            assert (
                hashlib.file_digest(original, "sha256").digest()
                == hashlib.file_digest(copied, "sha256").digest()
            )
        temporary.replace(target)
    print("Verified", len(destinations), "local copies in", folder)


def main() -> None:
    full = check_files()
    output = ROOT / "Steppe-AyVAE-measurements.zip"
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        archive.writestr(
            "README.txt", NOTES.replace("128 whole images", f"{len(full['rows'])} whole images")
        )
        archive.write(REPORT, REPORT.relative_to(REPOSITORY_ROOT))
        question = REPOSITORY_ROOT / "research" / "questions" / "q004_ayvae_offsets.md"
        archive.write(question, question.relative_to(REPOSITORY_ROOT))
        for path in sorted(TABLES.glob("*")):
            if path.suffix in (".csv", ".json"):
                archive.write(path, "reports/ayvae/internals/" + path.name)
        for path in sorted(SOURCES.glob("*")):
            if path.suffix in (".py", ".html"):
                archive.write(path, path.relative_to(REPOSITORY_ROOT))
        for path in sorted(ROOT.glob("h*/snapshot.json")) + [
            PRIMARY / "selection.json",
            PRIMARY / "features" / "chosen.json",
        ]:
            archive.write(path, "measurements/" + str(path.relative_to(ROOT)))

        def store(filename: str, values: dict) -> None:
            buffer = io.BytesIO()
            assert not any(np.asarray(v).dtype.hasobject for v in values.values())
            np.savez(buffer, **values)
            archive.writestr("measurements/" + filename + ".npz", buffer.getvalue())

        store("ema_full", full)
        archive.write(ROOT / "grid.npz", "measurements/grid.npz")
        for key in (
            "main",
            "mean",
            "routing",
            "phase",
            "offsets",
            "relative",
            "late",
            "opacity",
            "rollout",
            "details",
            "alpha_decode",
            "alpha_blocks",
            "alpha_verify",
            "groups",
            "rollout_groups",
            "details_groups",
            "rollout_branches",
            "details_branches",
            "alpha_groups",
        ):
            if (
                key in ("groups", "rollout_groups", "details_groups", "alpha_groups")
                and not (TABLES / "joint.csv").is_file()
            ):
                continue
            if key == "mean" and not (TABLES / "mean_heads.csv").is_file():
                continue
            store(key, batches(PRIMARY / key, ("crops", "masks", "opacity", "changes")))
        store("raw", batches(ROOT / "h20_raw" / "confirm"))
        store("raw_alpha_verify", batches(ROOT / "h20_raw" / "alpha_verify"))
        store("raw_axis", batches(ROOT / "h20_raw" / "rollout_intact", ("crops",)))
        for relative in (
            "phase_sources",
            "offsets/calibration",
            "relative/templates",
            "attention_main",
            "attention_axis",
            "features/search",
            "features/transform",
            "features/effects",
            "features/panel",
            "features/tuning",
            "features/validation",
            "head_features/validation",
            "head_features/discovery",
        ):
            with np.load(PRIMARY / (relative + ".npz")) as raw:
                keys = {
                    "mean",
                    "spread",
                    "labels",
                    "conditions",
                    "bias",
                    "templates",
                    "heads",
                    "rows",
                    "offsets",
                    "power",
                    "correlations",
                    "indices",
                    "columns",
                    "activity",
                    "names",
                    "scores",
                    "periods",
                    "angles",
                    "modes",
                    "scalar_names",
                    "metrics",
                    "identities",
                    "mask",
                    "sigma",
                    "sources",
                    "sizes",
                    "shifted",
                    "truth",
                    "stability",
                }
                if relative.startswith("attention_"):
                    keys.update(["pairs", "pair_names", "maps"])
                if relative.startswith("features/"):
                    keys.add("fields")
                store(relative, {k: raw[k] for k in raw.files if k in keys})
        for path in sorted(ROOT.glob("h??_*/transfer.npz")):
            archive.write(path, "measurements/" + str(path.relative_to(ROOT)))
        for path in sorted(ROOT.glob("h??_*/attention_main.npz")):
            if path.parent == PRIMARY:
                continue
            with np.load(path) as other:
                keep = (
                    "metrics",
                    "scalar_names",
                    "identities",
                    "sigma",
                    "mask",
                    "sources",
                    "sizes",
                    "maps",
                )
                store(path.parent.name + "/attention_main", {k: other[k] for k in keep})
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        for item in archive.namelist():
            if item.endswith(".npz"):
                with np.load(io.BytesIO(archive.read(item)), allow_pickle=False) as saved:
                    assert all(not saved[key].dtype.hasobject for key in saved)
        print("Verified", len(archive.namelist()), "files", output.stat().st_size, "bytes")
    with output.open("rb") as stream:
        print("SHA-256", hashlib.file_digest(stream, "sha256").hexdigest())
    publish(output)


if __name__ == "__main__":
    main()
