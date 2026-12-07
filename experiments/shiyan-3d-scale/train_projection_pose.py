"""Train a small RGB camera-direction predictor for photograph projection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import pi
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from shape_codec import image_layers
from shiyan.three_d.assets import Asset
from shiyan.three_d.camera import camera_origins, camera_targets
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import TrainingDataset, image_tensor, render_views, write_json
from shiyan.three_d.model import ModelConfig


class ProjectionPose(nn.Module):
    def __init__(self):
        super().__init__()
        yaw = torch.arange(24) * (2 * pi / 24)
        elevation = torch.linspace(-1.05, 1.05, 7)
        angles = torch.cartesian_prod(yaw, elevation)
        cameras = torch.zeros(len(angles), 8)
        cameras[:, 0] = angles[:, 0].cos()
        cameras[:, 1] = angles[:, 0].sin()
        cameras[:, 2] = angles[:, 1]
        self.register_buffer("cameras", cameras)
        self.register_buffer("directions", F.normalize(camera_origins(cameras), dim=-1))
        self.encoder = nn.Sequential(
            *image_layers(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(96 * 16, 256),
            nn.GELU(),
            nn.Linear(256, len(cameras)),
        )

    def forward(self, images):
        if images.shape[-2:] != (128, 128):
            images = F.interpolate(
                images,
                size=(128, 128),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return self.encoder(images)

    def loss(self, logits, cameras):
        directions = F.normalize(camera_origins(cameras), dim=-1)
        target = (32 * (directions @ self.directions.T)).softmax(dim=-1)
        return -(target * logits.log_softmax(dim=-1)).sum(dim=-1).mean()


def render_reference(job):
    source, digest, settings = job
    images, _, sizes, cameras = render_views(
        Asset(source), np.random.default_rng([38624, int(digest[:8], 16)]), *settings
    )
    images = torch.stack([image_tensor(image) for image in images])
    frames = F.interpolate(
        images, size=(128, 128), mode="bilinear", align_corners=False, antialias=True
    )
    return frames.numpy(), camera_targets(
        torch.from_numpy(cameras), torch.from_numpy(sizes)
    ).numpy()


@torch.inference_mode()
def assess(model, images, cameras, device):
    model.eval()
    errors = []
    for photos, poses in zip(images.split(64), cameras.split(64), strict=True):
        labels = model(photos.to(device)).topk(5).indices
        expected = F.normalize(camera_origins(poses.to(device)), dim=-1)
        dots = (model.directions[labels] * expected[:, None]).sum(dim=-1).clamp(-1, 1)
        errors.append(dots.acos().rad2deg().cpu())
    distances = torch.cat(errors)
    return {
        "views": len(distances),
        "top1_mean_degrees": float(distances[:, 0].mean()),
        "top1_within_30_degrees": float((distances[:, 0] <= 30).float().mean()),
        "top5_mean_best_degrees": float(distances.amin(dim=1).mean()),
        "top5_within_30_degrees": float((distances.amin(dim=1) <= 30).float().mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if (args.output / "model.pt").exists() or min(
        args.epochs, args.batch_size, args.workers
    ) < 1:
        parser.error("use a new output and positive training settings")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    validation = [row for row in manifest["assets"] if row["split"] == "val"]
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    jobs = [(sources[row["digest"]], row["digest"], settings) for row in validation]
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        photos, poses = zip(*pool.map(render_reference, jobs), strict=True)
    val_images, val_poses = map(
        lambda values: torch.from_numpy(np.concatenate(values)), (photos, poses)
    )
    dataset = TrainingDataset(
        args.dataset,
        "train",
        ModelConfig(image_size=manifest["image_size"]),
        8,
        1,
        ("image",),
        4217,
        view_count_cycle=(8,),
        include_view_cameras=True,
    )
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.14)
    model = ProjectionPose().to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006)
    print(
        json.dumps(
            {
                "train_assets": len(dataset),
                "dev_assets": len(validation),
                "parameters": parameter_count,
            }
        ),
        flush=True,
    )
    for epoch in range(args.epochs):
        dataset.epoch = epoch
        model.train()
        total = 0.0
        for batch in DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers
        ):
            images = batch["images"].flatten(0, 1).to(device)
            cameras = batch["view_cameras"].flatten(0, 1).to(device)
            loss = model.loss(model(images), cameras)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch["images"])
        metrics = {
            "epoch": epoch + 1,
            "train_loss": total / len(dataset),
            **assess(model, val_images, val_poses, device),
        }
        print(json.dumps(metrics), flush=True)
    save_checkpoint(
        args.output / "model.pt",
        {
            "model": model.state_dict(),
            "parameters": parameter_count,
            "epoch": args.epochs,
        },
    )
    write_json(
        args.output / "metrics.json",
        {
            **metrics,
            "train_assets": len(dataset),
            "dev_assets": len(validation),
            "parameters": parameter_count,
        },
    )


if __name__ == "__main__":
    main()
