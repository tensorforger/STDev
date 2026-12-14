"""Bundle the two trained encoders and a selected decoder with train-only channel statistics."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from stdev.paths import EXPORTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY
from stdev.pipelines.vae.alpha import load_pair
from stdev.pipelines.vae.decoder import JointCodec, decoder_for
from stdev.pipelines.vae.model import digest
from stdev.pipelines.vae.pins import check_bundle, restore_bundle, upload_bundle
from stdev.pipelines.vae.selection import load_state, selection, write_json
from stdev.training.run_paths import training_run_paths
from stdev.vaes.steppe_rgba_vae import DECODER_FORMAT, FORMAT, SteppeRGBADecoder, SteppeRGBAVAE


def statistics(probe_run: str | None, rgb: dict, alpha: dict) -> dict:
    """Use the original layer probe or a restored teacher with the same two encoders."""
    if probe_run is None:
        path = EXPORTS_DIRECTORY / bundle_name(rgb["run"], alpha["run"], None, torch.bfloat16)
        record = json.loads(path.with_suffix(".json").read_text())
        check_bundle(alpha["run"], path, record)
        if record["preset"] != "teacher" or record["weights"] != {
            "rgb": identity(rgb),
            "alpha": identity(alpha),
        }:
            raise ValueError("Teacher statistics require the same selected RGB and opacity weights")
        return {key: record[key] for key in ("center", "scale", "training", "training_views")}
    if probe_run == "0042":
        if (rgb["run"], alpha["run"]) != ("0133", "0042"):
            raise ValueError("Archived scales require the historical pair")
        path = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba" / "learnability" / "layers" / "910" / "0042"
        result = json.loads((path / "metrics.json").read_text())
    else:
        folder = training_run_paths(probe_run).benchmarks / "production_910"
        result = json.loads((folder / "metrics.json").read_text())
        if result["weights"] != [rgb["sha256"], alpha["sha256"]] or result["smoke"]:
            raise ValueError("Different parents or smoke statistics")
    data = result["data"]
    if data["channels"] != 48 or data["train"] != 37888 or data["constant"]:
        raise ValueError("Invalid RGBA generation statistics")
    return dict(
        center=data["center"],
        scale=data["scale"],
        training=data["train_sha256"],
        training_views=data["train"],
    )


def identity(record: dict) -> dict:
    return {key: record[key] for key in ("run", "weights", "step", "sha256")}


def bundle_name(rgb_run: str, alpha_run: str, joint_run: str | None, dtype: torch.dtype) -> str:
    for run in (rgb_run, alpha_run, joint_run):
        if run is not None and (not run or Path(run).name != run or run in (".", "..")):
            raise ValueError(f"Invalid training run name {run!r}")
    name = joint_run or f"teacher_{rgb_run}_{alpha_run}"
    precision = "bf16" if dtype == torch.bfloat16 else "fp32"
    return f"steppe_rgba_{name}_{precision}.safetensors"


def standalone_path(path: Path) -> Path:
    return path.with_name("steppe_rgba_decoder_" + path.name.removeprefix("steppe_rgba_"))


@torch.no_grad()
def export_decoder(
    codec: SteppeRGBAVAE, path: Path, dtype: torch.dtype, pixels: torch.Tensor
) -> None:
    """Verify a standalone decoder against the full VAE on [B,4,H,W] straight FP32 pixels in [0,1]."""
    target = standalone_path(path)
    temporary = target.with_suffix(".tmp")
    metadata = dict(codec.metadata, format=DECODER_FORMAT, bundle_sha256=digest(path))
    state = {
        key: tensor.to(dtype).contiguous()
        for key, tensor in codec.model.decoder.state_dict().items()
    }
    save_file(state, temporary, metadata={"stdev_steppe": json.dumps(metadata, sort_keys=True)})
    decoder = SteppeRGBADecoder(temporary, device="cpu", dtype=dtype)
    for key, tensor in decoder.decoder.state_dict().items():
        if not torch.equal(tensor, state[key]):
            raise ValueError(f"{key} changed during decoder export")
    decoder.float()
    raw = codec.encode_raw(pixels)
    standardized = codec.encode(pixels)
    torch.testing.assert_close(decoder.decode_raw(raw), codec.decode_raw(raw), atol=0, rtol=0)
    torch.testing.assert_close(decoder(standardized), codec.decode(standardized), atol=0, rtol=0)
    temporary.replace(target)
    result = dict(
        file=target.name,
        bytes=target.stat().st_size,
        sha256=digest(target),
        parameters=sum(parameter.numel() for parameter in decoder.parameters()),
        **metadata,
    )
    write_json(target.with_suffix(".json"), result)
    print("Verified standalone", target.name, result["bytes"], result["sha256"], flush=True)


@torch.no_grad()
def export(
    rgb_run: str,
    alpha_run: str,
    probe_run: str | None,
    joint_run: str | None,
    dtype: torch.dtype,
    root: Path,
    test: str | None = None,
) -> dict:
    rgb, alpha = selection(rgb_run), selection(alpha_run)
    normalization = statistics(probe_run, rgb, alpha)
    pair = load_pair(rgb_run, alpha_run)
    model = pair
    preset = "teacher"
    references = dict(rgb=identity(rgb), alpha=identity(alpha))
    if joint_run is not None or test is not None:
        if test is None:
            student = selection(joint_run)
            config = student["model_config"]
            if config["stage"] != "joint" or (config["rgb_sha256"], config["alpha_sha256"]) != (
                rgb["sha256"],
                alpha["sha256"],
            ):
                raise ValueError("Incompatible joint decoder")
            references["decoder"] = identity(student)
            preset = config["preset"]
            decoder = decoder_for(preset)
            decoder.load_state_dict(load_state(student), strict=True)
        else:
            preset = test
            decoder = decoder_for(test)
        model = JointCodec.from_pair(pair, decoder)
    model.to(dtype=dtype, memory_format=torch.channels_last).eval().requires_grad_(False)
    metadata = dict(format=FORMAT, preset=preset, weights=references, **normalization)
    path = root / bundle_name(rgb_run, alpha_run, joint_run, dtype)
    temporary = path.with_suffix(".tmp")
    save_file(
        {key: tensor.contiguous() for key, tensor in model.state_dict().items()},
        temporary,
        metadata={"stdev_steppe": json.dumps(metadata, sort_keys=True)},
    )
    restored = SteppeRGBAVAE(temporary, device="cpu", dtype=dtype)
    state = restored.model.state_dict()
    for key, tensor in model.state_dict().items():
        if not torch.equal(tensor, state[key]):
            raise ValueError(f"{key} changed during export")
    model.float()
    restored.float()
    pixels = torch.rand(1, 4, 104, 176, generator=torch.Generator().manual_seed(310))
    raw = model.encode(pixels)
    torch.testing.assert_close(restored.encode_raw(pixels), raw, rtol=0, atol=0)
    expected = model.decode(raw)
    torch.testing.assert_close(restored.decode_raw(raw), expected, rtol=0, atol=0)
    standardized = restored.encode(pixels)
    recovered = restored.decode(standardized)
    normalized_error = float((recovered - expected).abs().max())
    if not torch.isfinite(recovered).all() or normalized_error > 0.0001:
        raise ValueError(f"Bad standardized decode, maximum error {normalized_error}")
    torch.testing.assert_close(
        restored.encode_tiled(pixels, 128), standardized, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        restored.decode_tiled(standardized, 128), recovered, atol=1e-4, rtol=1e-4
    )
    solid = pixels.clone()
    solid[:, 3:].fill_(1)
    opaque = restored.encode_raw(solid)
    torch.testing.assert_close(restored.with_opaque_alpha(opaque[:, :32]), opaque, atol=0, rtol=0)
    temporary.replace(path)
    result = dict(
        file=path.name,
        bytes=path.stat().st_size,
        sha256=digest(path),
        normalized_error=normalized_error,
        parameters=sum(p.numel() for p in model.parameters()),
        **metadata,
    )
    write_json(path.with_suffix(".json"), result)
    print(
        "Verified",
        preset,
        path.name,
        result["bytes"],
        result["sha256"],
        "normalized error",
        normalized_error,
        flush=True,
    )
    if preset != "teacher":
        export_decoder(restored, path, dtype, pixels)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-run", default="vae_rgb_v1")
    parser.add_argument("--alpha-run", default="vae_alpha_v1")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--probe-run", default="vae_alpha_dit_v1")
    source.add_argument(
        "--statistics-from-teacher",
        action="store_true",
        help="Reuse a restored bf16 teacher's channel statistics when the layer probe is unavailable",
    )
    parser.add_argument("--joint-run")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument(
        "--decoder-only", action="store_true", help="Restore only the joint decoder"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-archive", action="store_true")
    action.add_argument("--upload", action="store_true", help="Back up the complete VAE to R2")
    action.add_argument("--restore", action="store_true", help="Load the complete VAE from R2")
    args = parser.parse_args()
    if args.decoder_only and not (args.restore and args.joint_run):
        parser.error("--decoder-only needs --restore and --joint-run")
    if args.statistics_from_teacher and (args.restore or args.check_archive or not args.joint_run):
        parser.error("--statistics-from-teacher requires a joint decoder export")
    EXPORTS_DIRECTORY.mkdir(exist_ok=True, parents=True)
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    run = args.joint_run or args.alpha_run
    path = EXPORTS_DIRECTORY / bundle_name(args.rgb_run, args.alpha_run, args.joint_run, dtype)
    if args.check_archive:
        with TemporaryDirectory(prefix="vae_export_check_", dir=EXPORTS_DIRECTORY) as root:
            for preset in (None, "wit", "preview"):
                export("0133", "0042", "0042", None, dtype, Path(root), test=preset)
    elif args.restore:
        restore_bundle(run, standalone_path(path) if args.decoder_only else path)
    else:
        export(
            args.rgb_run,
            args.alpha_run,
            None if args.statistics_from_teacher else args.probe_run,
            args.joint_run,
            dtype,
            EXPORTS_DIRECTORY,
        )
        if args.upload:
            upload_bundle(run, path)
            if args.joint_run is not None:
                upload_bundle(run, standalone_path(path))


if __name__ == "__main__":
    main()
