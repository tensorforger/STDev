"""Manage an AyVAE pretrain while it is running or paused."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from safetensors import safe_open

from stdev.pipelines.ayvae.pretrain.config import ENCODER, RUN, read_json, write_json
from stdev.pipelines.ayvae.pretrain.state import Clock, submit
from stdev.storage.checkpoints import latest_checkpoint
from stdev.training.run_paths import RunPaths, training_run_paths


def summary(paths: RunPaths) -> dict:
    status = read_json(paths.root / "status.json")
    plan = read_json(paths.root / "schedule.json")
    hours = status.get("hours", 0)
    upcoming = {}
    for event in ("visual_raw_hours", "axis_raw_hours", "axis_ema_hours", "upload_hours"):
        upcoming[event.removesuffix("_hours")] = next(
            (hour for hour in plan.get(event, []) if hour > hours), None
        )
    latest = latest_checkpoint(paths.checkpoints)
    uploaded = sorted((paths.root / "uploads").glob("checkpoint_*.json"))
    checks = sorted(paths.benchmarks.glob("*/done.json"), key=lambda path: path.stat().st_mtime_ns)
    return {
        **status,
        "updated_seconds_ago": round(time.time() - status.get("updated", time.time()), 1),
        "next_active_hour": upcoming,
        "local": latest.name if latest else None,
        "pending_r2": sorted(p.name for p in (paths.checkpoints / "upload").glob("*.pt")),
        "verified_r2": len(uploaded),
        "latest_r2": read_json(uploaded[-1])["key"] if uploaded else None,
        "pending_checks": sorted(path.stem for path in (paths.root / "jobs").glob("*.json")),
        "last_check": str(checks[-1].parent) if checks else None,
        "last_scores": {
            str(file.parent.relative_to(checks[-1].parent)): {
                key: value
                for key, value in read_json(file).items()
                if key in ("fid", "patch_fid", "psnr", "low_res_mse", "chroma_ciede2000")
            }
            for file in checks[-1].parent.glob("*/*/metrics.json")
        }
        if checks
        else None,
        "requests": sorted(path.name for path in paths.control.iterdir() if path.is_file()),
        "restarts": read_json(paths.root / "services.json").get("restarts"),
        "exit": read_json(paths.root / "exit.json") or None,
    }


def running(paths: RunPaths) -> bool:
    with (paths.root / "launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def from_snapshot(paths: RunPaths, action: str, weights: str, name: str) -> Path:
    """Queue saved weights, also usable after a stop or the end of the run."""
    if Path(name).name != name:
        raise ValueError("Specify a filename from the run's snapshots directory")
    snapshot = (paths.snapshots / name).with_suffix(".safetensors")
    with safe_open(snapshot, framework="pt", device="cpu") as file:
        info = json.loads(file.metadata()["steppe"])
    clock = Clock(**{key: info[key] for key in ("step", "tokens", "images", "seconds")})
    label = datetime.now(timezone.utc).strftime(f"manual_{action}_%Y%m%d_%H%M%S_%f")
    choices = ["raw", "ema"] if weights == "both" else [weights]
    submit(paths, clock, snapshot, label, [action], choices)
    if not running(paths):
        environment = os.environ.copy()
        environment.setdefault("CUDA_VISIBLE_DEVICES", str(ENCODER))
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-u",
                "-m",
                "stdev.pipelines.ayvae.pretrain.benchmark",
                "--run-name",
                paths.root.name,
                "--once",
            ],
            env=environment,
            check=True,
        )
    return paths.benchmarks / label / "done.json"


def request(paths: RunPaths, action: str, weights: str) -> Path:
    if action in {"axis", "visual"}:
        label = datetime.now(timezone.utc).strftime(f"manual_{action}_%Y%m%d_%H%M%S_%f")
        target = paths.control / "requests" / f"{label}.json"
        choices = ["raw", "ema"] if weights == "both" else [weights]
        write_json(target, dict(checks=[action], weights=choices))
        print("Requested", label, "in", paths.benchmarks / label, flush=True)
        return paths.benchmarks / label / "done.json"
    if action == "resume":
        target = paths.control / "pause"
        target.unlink(missing_ok=True)
    else:
        target = paths.control / action
        target.touch()
    print("Requested", action, target, flush=True)
    return target


def wait_for(paths: RunPaths, action: str, target: Path, timeout: int) -> None:
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        state = read_json(paths.root / "status.json")
        phase = state.get("phase")
        if action == "pause" and phase == "paused":
            return
        if action == "resume" and phase == "training" and not target.exists():
            return
        if action == "checkpoint" and not target.exists():
            stem = read_json(paths.root / "manual_checkpoint.json").get("stem")
            if stem and (paths.root / "uploads" / f"{stem}.json").exists():
                return
        if action in {"axis", "visual"} and target.is_file():
            return
        exit_state = read_json(paths.root / "exit.json")
        if exit_state:
            if action == "stop" and exit_state.get("success"):
                return
            raise RuntimeError(f"Launcher exited before completion {exit_state}")
        time.sleep(1)
    raise TimeoutError(f"{action} is still pending. Check {paths.logs}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["status", "pause", "resume", "stop", "checkpoint", "axis", "visual"]
    )
    parser.add_argument("--run-name", default=RUN)
    parser.add_argument("--snapshot", help="Saved step or hour snapshot, for example hour_12")
    parser.add_argument("--weights", choices=["raw", "ema", "both"], default="raw")
    parser.add_argument(
        "--wait", action="store_true", help="Wait until the requested action completes"
    )
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()
    paths = training_run_paths(args.run_name)
    if not paths.control.is_dir():
        parser.error(f"Run does not exist at {paths.root}")
    if args.snapshot and args.action not in {"axis", "visual"}:
        parser.error("--snapshot requires axis or visual")
    if args.action != "status":
        if args.snapshot:
            target = from_snapshot(paths, args.action, args.weights, args.snapshot)
        else:
            if (
                not running(paths)
                or paths.training_done.exists()
                or (paths.control / "drain").exists()
            ):
                parser.error("Launcher is offline or draining. Use --snapshot for saved weights.")
            target = request(paths, args.action, args.weights)
        if args.wait:
            wait_for(paths, args.action, target, args.timeout)
        if args.action in {"axis", "visual"}:
            print("Results directory", target.parent)
    print(json.dumps(summary(paths), indent=2))


if __name__ == "__main__":
    main()
