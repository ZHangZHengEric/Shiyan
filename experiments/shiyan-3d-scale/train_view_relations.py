"""Train relative camera-angle evidence for registering a set of RGB photos."""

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

from shiyan.three_d.camera import camera_origins
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import TrainingDataset, file_digest, write_json
from shiyan.three_d.model import ModelConfig
from train_projection_pose import ProjectionPose, render_reference


class PhotoViewRelations(nn.Module):
    def __init__(self):
        super().__init__()
        self.pose = ProjectionPose()
        self.relation = nn.Sequential(
            nn.Linear(256 * 3, 256), nn.GELU(), nn.Linear(256, 13)
        )
        self.register_buffer("angles", torch.linspace(0, pi, 13))

    def forward(self, images):
        batch, views = images.shape[:2]
        photos = F.interpolate(
            images.flatten(0, 1),
            size=(128, 128),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        with torch.no_grad():
            encoded = self.pose.encoder[:-1](photos).reshape(batch, views, -1)
            absolute = self.pose.encoder[-1](encoded)
        left, right = torch.triu_indices(views, views, offset=1, device=images.device)
        a, b = encoded[:, left], encoded[:, right]
        combined = torch.cat((a + b, (a - b).abs(), a * b), dim=-1)
        return self.relation(combined), absolute, left, right

    def loss(self, logits, angles):
        std = 12 * pi / 180
        softened = (-0.5 * ((angles[..., None] - self.angles) / std).square()).softmax(
            dim=-1
        )
        return -(softened * logits.log_softmax(dim=-1)).sum(dim=-1).mean()


def pair_angles(directions, left, right):
    return (directions[:, left] * directions[:, right]).sum(dim=-1).clamp(-1, 1).acos()


@torch.inference_mode()
def score(model, images, cameras, device):
    model.eval()
    absolute_errors, relation_errors, prior_errors = [], [], []
    for photos, poses in zip(images.split(6), cameras.split(6), strict=True):
        logits, absolute, left, right = model(photos.to(device))
        angles = pair_angles(
            F.normalize(camera_origins(poses.to(device)), dim=-1), left, right
        )
        baseline = pair_angles(
            model.pose.directions[absolute.argmax(dim=-1)], left, right
        )
        estimate = logits.softmax(dim=-1) @ model.angles
        absolute_errors.append((baseline - angles).abs().flatten().rad2deg().cpu())
        relation_errors.append((estimate - angles).abs().flatten().rad2deg().cpu())
        prior_errors.append((pi / 2 - angles).abs().flatten().rad2deg().cpu())
    baseline, predicted, prior = map(
        torch.cat, (absolute_errors, relation_errors, prior_errors)
    )
    return {
        "photo_pairs": len(predicted),
        "prior_90_degrees_mae": float(prior.mean()),
        "independent_camera_mae_degrees": float(baseline.mean()),
        "learned_relative_mae_degrees": float(predicted.mean()),
        "independent_within_15_degrees": float((baseline <= 15).float().mean()),
        "relative_within_15_degrees": float((predicted <= 15).float().mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "pose-checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if min(args.epochs, args.workers) < 1 or (args.output / "model.pt").exists():
        parser.error("use a fresh output directory and a positive training budget")
    manifest_file = args.dataset / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    dev = [row for row in manifest["assets"] if row["split"] == "val"]
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    jobs = [(sources[row["digest"]], row["digest"], settings) for row in dev]
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        photos, poses = zip(*pool.map(render_reference, jobs), strict=True)
    val_images, val_cameras = map(
        lambda values: torch.from_numpy(np.stack(values)), (photos, poses)
    )
    train = TrainingDataset(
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
    torch.manual_seed(2727)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.15)
    model = PhotoViewRelations().to(device)
    state = torch.load(args.pose_checkpoint, map_location="cpu", weights_only=True)
    model.pose.load_state_dict(state["model"])
    model.pose.requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.relation.parameters(), lr=0.0004)
    loader = DataLoader(train, batch_size=7, shuffle=True, num_workers=args.workers)
    metrics = []
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.relation.train()
        train.epoch = epoch
        costs = []
        for batch in loader:
            images = batch["images"].to(device)
            cameras = batch["view_cameras"].to(device)
            logits, _, left, right = model(images)
            truth = pair_angles(
                F.normalize(camera_origins(cameras), dim=-1), left, right
            )
            loss = model.loss(logits, truth)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            costs.append(loss.detach())
        result = {
            "epoch": epoch + 1,
            "train_loss": float(torch.stack(costs).mean()),
            **score(model, val_images, val_cameras, device),
        }
        metrics.append(result)
        print(json.dumps(result), flush=True)
    save_checkpoint(
        args.output / "model.pt",
        {
            "model": model.state_dict(),
            "pose_sha256": file_digest(args.pose_checkpoint),
            "manifest_sha256": file_digest(manifest_file),
            "epochs": args.epochs,
        },
    )
    write_json(
        args.output / "metrics.json",
        {
            "train_assets": len(train),
            "dev_assets": len(dev),
            "trainable": sum(p.numel() for p in model.relation.parameters()),
            "epochs": metrics,
        },
    )


if __name__ == "__main__":
    main()
