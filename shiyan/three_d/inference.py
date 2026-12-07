"""Load a checkpoint and generate a single 3D asset."""

from collections.abc import Sequence
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .data import read_image
from .export import export_asset
from .model import ModelConfig, Shiyan3D, device_for, text_tokens


@torch.inference_mode()
def generate_asset(
    checkpoint_path: Path,
    image_paths: Sequence[Path],
    prompt: str,
    output: Path,
    *,
    device_name: str,
    resolution: int,
    texture_size: int,
    chunk_size: int,
) -> None:
    prompt = prompt.strip()
    if not image_paths and not prompt:
        raise ValueError("provide at least one --image or a nonempty --text prompt")

    checkpoint = load_checkpoint(checkpoint_path)
    if image_paths:
        mode = "both" if prompt else "image"
    else:
        mode = "text"
    if mode not in checkpoint["trained_modes"]:
        raise ValueError(f"checkpoint was not trained for {mode!r} conditioning")
    max_views = checkpoint["training_settings"]["max_views"]
    if len(image_paths) > max_views:
        raise ValueError(
            f"checkpoint was trained with at most {max_views} input images"
        )

    config = ModelConfig(**checkpoint["config"])
    device = device_for(device_name)
    model = Shiyan3D(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    images = (
        torch.stack([read_image(path, config.image_size) for path in image_paths])
        if image_paths
        else torch.zeros(1, 3, config.image_size, config.image_size)
    )
    planes = model.encode(
        images[None].to(device),
        torch.full(
            (1, len(images)), bool(image_paths), dtype=torch.bool, device=device
        ),
        text_tokens(prompt, config.text_bytes)[None].to(device),
        torch.tensor([bool(prompt)], device=device),
    )
    export_asset(model, planes, output, resolution, texture_size, chunk_size)
