"""Command-line interface for GLB preparation, training and generation."""

import argparse
import json
from pathlib import Path

from .model import ModelConfig


def prepare(args):
    from .data import prepare_dataset

    prepared, rejected = prepare_dataset(
        args.source,
        args.output,
        args.image_size,
        args.views,
        args.points,
        args.validation_fraction,
        args.seed,
        args.workers,
        args.skip_invalid,
        render_min_size=args.render_min_size,
        vary_camera=args.vary_camera,
        vary_aspect=args.vary_aspect,
    )
    print(
        json.dumps(
            {"prepared": prepared, "rejected": rejected, "dataset": str(args.output)}
        )
    )


def generate(args):
    from .inference import generate_asset

    generate_asset(
        args.checkpoint,
        args.image,
        args.text,
        args.output,
        device_name=args.device,
        resolution=args.resolution,
        texture_size=args.texture_size,
        chunk_size=args.chunk_size,
    )
    print(args.output)


def demo(args):
    from .data import make_demo

    print(make_demo(args.output))


def train(args):
    from .train import train_model

    train_model(args)


def main():
    parser = argparse.ArgumentParser(prog="shiyan-3d")
    commands = parser.add_subparsers(required=True, dest="command")

    command = commands.add_parser(
        "demo", help="create tiny synthetic GLBs, captions and a smoke-test config"
    )
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=demo)

    command = commands.add_parser(
        "prepare", help="render GLBs and sample shape and material targets"
    )
    command.add_argument("--source", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--image-size", type=int, default=ModelConfig.image_size)
    command.add_argument(
        "--render-min-size",
        type=int,
        help="minimum source render size before resizing to image-size",
    )
    command.add_argument(
        "--vary-camera",
        action="store_true",
        help="vary camera distance, azimuth and framing",
    )
    command.add_argument(
        "--vary-aspect",
        action="store_true",
        help="render portrait, landscape and square inputs",
    )
    command.add_argument("--views", type=int, default=16)
    command.add_argument("--points", type=int, default=8192)
    command.add_argument("--validation-fraction", type=float, default=0.1)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--workers", type=int, default=0)
    command.add_argument("--skip-invalid", action="store_true")
    command.set_defaults(run=prepare)

    command = commands.add_parser(
        "train", help="train from random initialization or resume a checkpoint"
    )
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--config", type=Path)
    command.add_argument(
        "--best-output",
        type=Path,
        help="save the epoch with the lowest mean validation loss to a separate path",
    )
    command.add_argument("--resume", type=Path)
    command.add_argument("--epochs", type=int, default=20)
    command.add_argument("--batch-size", type=int, default=2)
    command.add_argument("--max-views", type=int, default=4)
    command.add_argument("--single-view-probability", type=float)
    command.add_argument(
        "--regularize-geometry",
        action="store_true",
        help="add SDF sign and local gradient supervision",
    )
    command.add_argument(
        "--surface-supervision",
        action="store_true",
        help="balance inside/outside supervision and anchor the SDF to the source surface",
    )
    command.add_argument("--geometry-anchors", type=Path)
    command.add_argument("--depth-targets", type=Path)
    command.add_argument("--anchor-weight", type=float, default=0.0)
    command.add_argument("--shape-contrast-weight", type=float, default=0.0)
    command.add_argument("--silhouette-weight", type=float, default=0.0)
    command.add_argument("--view-shape-weight", type=float, default=0.0)
    command.add_argument(
        "--full-sdf-weight",
        type=float,
        default=0.0,
        help="weight of signed distance regression throughout the volume",
    )
    command.add_argument(
        "--samples-per-asset",
        type=int,
        default=1,
        help="resample each training asset per epoch",
    )
    command.add_argument("--points", type=int, default=2048)
    command.add_argument("--workers", type=int, default=0)
    command.add_argument("--learning-rate", type=float, default=3e-4)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--device", default="auto")
    command.add_argument(
        "--mode", choices=("all", "image", "text", "both"), default="all"
    )
    command.set_defaults(run=train)

    command = commands.add_parser(
        "generate", help="generate a textured GLB or vertex-colored OBJ"
    )
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--image", type=Path, action="append", default=[])
    command.add_argument("--text", default="")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--device", default="auto")
    command.add_argument("--resolution", type=int, default=128)
    command.add_argument("--texture-size", type=int, default=512)
    command.add_argument("--chunk-size", type=int, default=32768)
    command.set_defaults(run=generate)

    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError, RuntimeError, TypeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
