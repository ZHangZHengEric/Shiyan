"""Versioned training checkpoints shared by training and generation."""

import os
from pathlib import Path

import torch


CHECKPOINT_VERSION = 2


def load_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("version") not in (
        1,
        CHECKPOINT_VERSION,
    ):
        raise ValueError("unsupported Shiyan 3D checkpoint version")
    if checkpoint["version"] == 1:
        checkpoint["config"] = {**checkpoint["config"], "plane_upsampling": "bilinear"}
    return checkpoint


def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        torch.save({**state, "version": CHECKPOINT_VERSION}, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
