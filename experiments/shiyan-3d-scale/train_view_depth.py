"""Learn camera-space foreground depth directly from RGB renders."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, image_tensor


def convolution(incoming, outgoing, stride=1):
    return nn.Sequential(
        nn.Conv2d(incoming, outgoing, 3, stride=stride, padding=1),
        nn.GroupNorm(8, outgoing),
        nn.GELU(),
    )


class ViewDepth(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = convolution(3, 24, 2)
        self.quarter = convolution(24, 32, 2)
        self.eighth = convolution(32, 48, 2)
        self.sixteenth = nn.Sequential(convolution(48, 64, 2), convolution(64, 64))
        self.decode_eighth = convolution(64 + 48, 48)
        self.decode_quarter = convolution(48 + 32, 32)
        self.pixels = nn.Conv2d(32, 2, 1)
        self.depth_offset = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1)
        )
        nn.init.zeros_(self.depth_offset[-1].weight)
        nn.init.zeros_(self.depth_offset[-1].bias)

    def forward(self, image):
        quarter = self.quarter(self.stem(image))
        eighth = self.eighth(quarter)
        deepest = self.sixteenth(eighth)
        decoded = self.decode_eighth(
            torch.cat((resize(deepest, eighth), eighth), dim=1)
        )
        pixels = self.pixels(
            self.decode_quarter(torch.cat((resize(decoded, quarter), quarter), dim=1))
        )
        depth = pixels[:, 1] + 2.7 + self.depth_offset(deepest)[:, :, None]
        return pixels[:, 0], depth


def resize(features, reference):
    return F.interpolate(
        features, size=reference.shape[-2:], mode="bilinear", align_corners=False
    )


class RenderedDepth(Dataset):
    def __init__(self, dataset, rows, depth_by_digest, views, seed):
        self.dataset = dataset
        self.rows = rows
        self.depth_by_digest = depth_by_digest
        self.views = views
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        depth = self.depth_by_digest[row["digest"]]
        rng = np.random.default_rng([self.seed, self.epoch, index])
        selected = rng.choice(len(depth), size=self.views, replace=False)
        with np.load(self.dataset / row["file"], allow_pickle=False) as cache:
            images = torch.stack(
                [image_tensor(image) for image in cache["images"][selected]]
            )
        return images, torch.from_numpy(depth[selected].astype(np.float32))


def depth_loss(logits, depth, target):
    valid = target > 0
    background = ~valid
    mask_error = F.binary_cross_entropy_with_logits(
        logits, valid.float(), reduction="none"
    )
    mask = 0.5 * (
        (mask_error * valid).sum() / valid.sum().clamp_min(1)
        + (mask_error * background).sum() / background.sum().clamp_min(1)
    )
    delta = depth - target
    offset = (delta * valid).sum((1, 2), keepdim=True) / valid.sum(
        (1, 2), keepdim=True
    ).clamp_min(1)
    absolute = F.smooth_l1_loss(depth, target, beta=0.05, reduction="none")
    relative = F.smooth_l1_loss(
        delta, offset.expand_as(delta), beta=0.05, reduction="none"
    )
    error = ((absolute + 0.5 * relative) * valid).sum() / valid.sum().clamp_min(1)
    return mask + 2 * error


def depth_statistics(logits, depth, target):
    truth = target > 0
    mask = logits > 0
    delta = depth - target
    count = truth.sum((1, 2), keepdim=True).clamp_min(1)
    offset = (delta * truth).sum((1, 2), keepdim=True) / count
    center = (target * truth).sum((1, 2), keepdim=True) / count
    return torch.stack(
        (
            (delta.abs() * truth).sum(),
            ((delta - offset).abs() * truth).sum(),
            ((target - 2.7).abs() * truth).sum(),
            ((target - center).abs() * truth).sum(),
            truth.sum(),
            (mask & truth).sum(),
            (mask | truth).sum(),
        )
    )


def summarize_depth_statistics(totals):
    absolute, relative, baseline, relative_baseline, foreground, overlap, union = (
        totals.tolist()
    )
    if not foreground or not union:
        raise ValueError("validation has no foreground pixels")
    return {
        "depth_mae": absolute / foreground,
        "relative_depth_mae": relative / foreground,
        "constant_depth_mae": baseline / foreground,
        "constant_relative_depth_mae": relative_baseline / foreground,
        "foreground_iou": overlap / union,
    }


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    totals = torch.zeros(7, device=device)
    for images, target in loader:
        target = target.flatten(0, 1).to(device)
        logits, depth = model(images.flatten(0, 1).to(device))
        totals += depth_statistics(logits, depth, target)
    return summarize_depth_statistics(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--depth-targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--views-per-asset", type=int, default=8)
    args = parser.parse_args()
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        min(args.epochs, args.batch_size, args.views_per_asset) < 1
        or args.workers < 0
        or args.views_per_asset > manifest["views"]
        or manifest["image_size"] % 4
        or args.output.exists()
    ):
        parser.error("use valid sampling settings and a new output checkpoint")
    with np.load(args.depth_targets, allow_pickle=False) as archive:
        manifest_digest = file_digest(manifest_path)
        depth = archive["depths"]
        digests = archive["digests"].tolist()
        side = manifest["image_size"] // 4
        if (
            archive["manifest_sha256"].item() != manifest_digest
            or set(digests) != {row["digest"] for row in manifest["assets"]}
            or len(set(digests)) != len(digests)
            or depth.shape != (len(digests), manifest["views"], side, side)
            or not np.isfinite(depth).all()
            or depth.min() < 0
        ):
            raise ValueError(
                "depth targets must match the dataset and image resolution"
            )
        labels = dict(zip(digests, depth, strict=True))
    training, dev = [
        RenderedDepth(
            args.dataset,
            [row for row in manifest["assets"] if row["split"] == split],
            labels,
            args.views_per_asset,
            seed,
        )
        for split, seed in (("train", 42), ("val", 43))
    ]
    if not training or not dev:
        parser.error("train and dev must both contain assets")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViewDepth().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004)
    validation_loader = DataLoader(
        dev, batch_size=args.batch_size, num_workers=args.workers
    )
    best = float("inf")
    for epoch in range(args.epochs):
        training.epoch = epoch
        train_loader = DataLoader(
            training, batch_size=args.batch_size, num_workers=args.workers, shuffle=True
        )
        model.train()
        total = 0.0
        for images, target in train_loader:
            logits, depth = model(images.flatten(0, 1).to(device))
            loss = depth_loss(logits, depth, target.flatten(0, 1).to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(images)
        metrics = {"epoch": epoch + 1, "train_loss": total / len(training)}
        metrics.update(validate(model, validation_loader, device))
        print(json.dumps(metrics), flush=True)
        selection = metrics["depth_mae"] + 0.5 * metrics["relative_depth_mae"]
        if selection < best:
            best = selection
            save_checkpoint(
                args.output,
                {
                    "model": model.state_dict(),
                    "manifest_sha256": manifest_digest,
                    **metrics,
                },
            )


if __name__ == "__main__":
    main()
