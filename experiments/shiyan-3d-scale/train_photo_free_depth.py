"""Fit a conservative visible-depth bound from the existing RGB ray features."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from object_frame import frame_objects
from probe_photo_ray_features import TrainingRays
from shape_codec import image_encoder_from_checkpoint
from shiyan.three_d.data import file_digest, write_json


class PhotoFreeDepth(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Sequential(
            nn.Conv2d(100, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.constant_(self.readout[-1].bias, -0.15)

    def forward(self, features, intervals):
        features = F.interpolate(
            features, size=intervals.shape[-2:], mode="bilinear", align_corners=False
        )
        update = self.readout(torch.cat((features, intervals), dim=1)).squeeze(1)
        return intervals[:, 0] + update


@torch.no_grad()
def framed_features(encoder, images, labels):
    present = torch.ones(images.shape[:2], dtype=torch.bool, device=images.device)
    images, labels = frame_objects(images, present, labels)
    features, _, intervals = encoder.encode_views(
        images, present, return_ray_intervals=True
    )
    labels = labels.flatten(0, 1)
    if intervals.shape != labels.shape:
        raise ValueError("ray label and encoder resolutions differ")
    return features, intervals, labels[:, 0], labels[:, 3] > 0.5


def quantile_loss(prediction, target, valid, quantile):
    error = target - prediction
    penalty = torch.maximum(quantile * error, (quantile - 1) * error)
    return (penalty * valid).sum() / valid.sum().clamp_min(1)


@torch.inference_mode()
def calibrate(encoder, head, loader, device, quantile):
    residuals, offsets = [], []
    for images, labels in loader:
        features, intervals, target, valid = framed_features(
            encoder, images.to(device), labels.to(device)
        )
        residuals.append((head(features, intervals) - target)[valid].cpu())
        offsets.append((intervals[:, 0] - target)[valid].cpu())
    raw = torch.cat(offsets)
    learned = torch.cat(residuals)
    if not len(raw) or not torch.isfinite(learned).all():
        raise ValueError("the depth calibration requires finite visible pixels")
    return {
        "pixels": len(raw),
        "baseline_margin": float(torch.quantile(raw, 1 - quantile)),
        "learned_margin": max(0.0, float(torch.quantile(learned, 1 - quantile))),
        "learned_unshifted_violation_rate": float((learned > 0).float().mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for dest in ("dataset", "targets", "geometry", "output"):
        p.add_argument("--" + dest, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--quantile", type=float, default=0.05)
    args = p.parse_args()
    if (
        args.epochs < 1
        or not 0 < args.quantile < 0.5
        or (args.limit and args.limit < 8)
    ):
        p.error("use positive epochs, at least eight assets, and a lower quantile")
    torch.manual_seed(12049)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.24)
    archive = TrainingRays(args.dataset, args.targets)
    indexes = np.random.default_rng(88813).permutation(len(archive))[: args.limit]
    calibration_count = max(2, len(indexes) // 10)
    calibration_indices, fit_indices = (
        indexes[:calibration_count],
        indexes[calibration_count:],
    )
    training = Subset(archive, fit_indices.tolist())
    calibration = Subset(archive, calibration_indices.tolist())
    state = torch.load(args.geometry, map_location="cpu", weights_only=True)
    if not (state.get("object_frame") and state.get("photo_ray_context_high_res")):
        p.error("use a framed high-resolution ray geometry checkpoint")
    encoder = (
        image_encoder_from_checkpoint(state).to(device).eval().requires_grad_(False)
    )
    encoder.load_state_dict(state["encoder"])
    head = PhotoFreeDepth().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0005)
    for epoch in range(args.epochs):
        archive.epoch = epoch
        batch_losses = []
        loader = DataLoader(training, batch_size=5, shuffle=True, num_workers=3)
        for images, labels in loader:
            features, intervals, target, valid = framed_features(
                encoder, images.to(device), labels.to(device)
            )
            prediction = head(features, intervals)
            loss = quantile_loss(prediction, target, valid, args.quantile)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.detach())
        print(
            json.dumps(
                {"epoch": epoch + 1, "loss": float(torch.stack(batch_losses).mean())}
            ),
            flush=True,
        )
    archive.epoch = 817
    report = calibrate(
        encoder,
        head.eval(),
        DataLoader(calibration, batch_size=5, num_workers=3),
        device,
        args.quantile,
    )
    report.update(
        fit_assets=len(training),
        calibration_assets=len(calibration),
        quantile=args.quantile,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "geometry_sha256": file_digest(args.geometry),
        "model": head.cpu().state_dict(),
        "calibration": report,
    }
    torch.save(checkpoint, args.output / "lower-depth.pt")
    write_json(args.output / "verified-calibration.json", report)


if __name__ == "__main__":
    main()
