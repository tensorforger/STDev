"""Configuration shared by the trainer and its DDP profiler."""

import argparse

from stdev.pipelines.vae.engine import Stage, rgb_stage


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--stage", choices=("rgb", "alpha", "joint"), default="rgb")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--data-run", default="vae_data_v1")
    parser.add_argument("--rgb-run", default="vae_rgb_v1")
    parser.add_argument("--pair-run", default="vae_pairs_v1")
    parser.add_argument("--preset", default="wit", choices=("wit", "small", "large", "preview"))
    parser.add_argument("--batch", type=int, default=4, help="Joint decoder batch per GPU")
    parser.add_argument(
        "--training-minutes", type=float, help="Active training time for joint decoders"
    )


def build(args: argparse.Namespace, step: int) -> Stage:
    if args.stage == "rgb":
        return rgb_stage(args.data_run, step, args.tiny)
    if args.stage == "alpha":
        from stdev.pipelines.vae.alpha_training import alpha_stage

        return alpha_stage(args.rgb_run, step, args.tiny)
    if args.stage == "joint":
        from stdev.pipelines.vae.distillation import joint_stage

        return joint_stage(
            args.pair_run, args.preset, step, args.batch, args.training_minutes, args.tiny
        )
    raise ValueError(f"Unknown training stage {args.stage}")
