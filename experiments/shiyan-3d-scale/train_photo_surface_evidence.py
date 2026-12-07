"""Train per-photo visible surface coordinates and unlit base color."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from shiyan.three_d.camera import camera_frame, camera_targets
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, image_tensor, write_json


class PhotoSurfaceEvidence(nn.Module):
    def __init__(self, patch_grid=32, *, color_context=False):
        super().__init__()
        self.patch_grid = patch_grid
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
        )
        self.context = nn.Sequential(
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(64 * 16, 96),
            nn.GELU(),
            nn.Linear(96, 64),
        )
        self.location = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 5, 1)
        )
        self.color = nn.Sequential(
            nn.Conv2d(67, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 3, 1)
        )
        nn.init.zeros_(self.color[-1].weight)
        nn.init.zeros_(self.color[-1].bias)
        self.color_context = nn.Linear(64, 64, bias=False) if color_context else None
        if self.color_context is not None:
            nn.init.zeros_(self.color_context.weight)

    def raw_color(self, images):
        return F.interpolate(
            (images + 1) * 0.5,
            size=(self.patch_grid, self.patch_grid),
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, images):
        features = F.adaptive_avg_pool2d(self.features(images), self.patch_grid)
        context = self.context(features)[..., None, None]
        geometry = self.location(features + context)
        rgb = self.raw_color(images)
        color_features = features
        if self.color_context is not None:
            color_features = (
                features + self.color_context(context.flatten(1))[..., None, None]
            )
        color = (
            rgb + self.color(torch.cat((color_features, rgb), dim=1)).tanh()
        ).clamp(0, 1)
        return geometry[:, :3].tanh(), geometry[:, 3:4], geometry[:, 4:5], color


class VisiblePhotoDataset(Dataset):
    def __init__(self, dataset, targets, split, location_frame="world"):
        manifest = dataset / "manifest.json"
        spec = json.loads(manifest.read_text())
        self.files = [row for row in spec["assets"] if row["split"] == split]
        self.dataset = dataset
        self.training = split == "train"
        self.location_frame = location_frame
        self.epoch = 0
        with np.load(targets, allow_pickle=False) as archive:
            self.patch_grid = int(archive["patch_grid"].item())
            self.indices = archive["view_indices"]
            self.maps = archive["maps"]
            self.albedo = archive["albedo"]
            count, views = self.indices.shape
            side = self.patch_grid
            if (
                archive["manifest_sha256"].item() != file_digest(manifest)
                or not bool(archive["paired_visible_rays"].item())
                or archive["digests"].tolist() != [row["digest"] for row in self.files]
                or not count
                or not views
                or self.maps.shape != (count, views, 4, side, side)
                or self.albedo.shape != (count, views, side * side, 4)
                or self.indices.min() < 0
                or self.indices.max() >= spec["views"]
                or np.any(np.diff(self.indices, axis=1) <= 0)
            ):
                raise ValueError(f"unaligned {split} visible material targets")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        if self.training:
            # Use every stored photo once per cycle without reordering its labels.
            views = self.indices.shape[1]
            cycle, step = divmod(self.epoch, (views + 3) // 4)
            order = np.random.default_rng([59124, index, cycle]).permutation(views)
            slots = order[step * 4 : (step + 1) * 4]
        else:
            slots = np.arange(self.indices.shape[1])
        selected = self.indices[index, slots]
        with np.load(
            self.dataset / self.files[index]["file"], allow_pickle=False
        ) as cache:
            images = torch.stack(
                [image_tensor(image) for image in cache["images"][selected]]
            )
            if self.location_frame == "camera":
                poses = torch.from_numpy(
                    cache["view_cameras"][selected].astype(np.float32)
                )
                sizes = torch.from_numpy(
                    cache["view_dimensions"][selected].astype(np.float32)
                )
        maps = torch.from_numpy(self.maps[index, slots].astype(np.float32))
        if self.location_frame == "camera":
            _, forward, right, up = camera_frame(camera_targets(poses, sizes))
            basis = torch.stack((right, up, forward), dim=-1)
            centered = maps[:, :3] - poses[:, 3:6, None, None]
            maps[:, :3] = torch.einsum("vdhw,vdc->vchw", centered, basis)
        albedo = torch.from_numpy(
            self.albedo[index, slots].astype(np.float32)
        ).transpose(1, 2)
        return (
            images,
            maps,
            albedo.reshape(len(slots), 4, self.patch_grid, self.patch_grid),
        )


def binary_loss(logits, mask):
    error = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    empty = 1 - mask
    return (
        (error * mask).sum() / mask.sum().clamp_min(1)
        + (error * empty).sum() / empty.sum().clamp_min(1)
    ) * 0.5


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def centered_depth_error(xyz, surface, mask):
    error = xyz[:, 2:3] - surface[:, 2:3]
    offset = (error * mask).sum(dim=(2, 3), keepdim=True)
    offset = offset / mask.sum(dim=(2, 3), keepdim=True).clamp_min(1)
    return error - offset


def losses(prediction, surface, albedo, relative_depth_weight=0.0):
    xyz, visible, opaque, rgb = prediction
    geometry_mask = surface[:, 3:]
    color_mask = albedo[:, 3:]
    position_error = F.smooth_l1_loss(
        xyz, surface[:, :3], beta=0.04, reduction="none"
    ).mean(dim=1, keepdim=True)
    color_error = (rgb - albedo[:, :3]).abs().mean(dim=1, keepdim=True)
    total = (
        2 * masked_mean(position_error, geometry_mask)
        + masked_mean(color_error, color_mask)
        + 0.2 * (binary_loss(visible, geometry_mask) + binary_loss(opaque, color_mask))
    )
    if relative_depth_weight:
        relative_depth = centered_depth_error(xyz, surface, geometry_mask)
        local_error = F.smooth_l1_loss(
            relative_depth,
            torch.zeros_like(relative_depth),
            beta=0.04,
            reduction="none",
        )
        total = total + relative_depth_weight * masked_mean(local_error, geometry_mask)
    return total


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    totals = torch.zeros(10, device=device, dtype=torch.float64)
    for values in loader:
        images, surface, albedo = [x.flatten(0, 1).to(device) for x in values]
        xyz, visible, opaque, rgb = model(images)
        geometry_mask = surface[:, 3:] > 0.5
        albedo_mask = albedo[:, 3:] > 0.5
        error = (xyz - surface[:, :3]).norm(dim=1, keepdim=True)
        color_error = (rgb - albedo[:, :3]).abs().mean(dim=1, keepdim=True)
        raw_error = (
            (model.raw_color(images) - albedo[:, :3]).abs().mean(dim=1, keepdim=True)
        )
        confident = (opaque > 0) & (visible > 0)
        positioned = confident & (error <= 0.025) & albedo_mask
        depth_error = centered_depth_error(xyz, surface, geometry_mask).abs()
        totals += torch.stack(
            (
                geometry_mask.sum(),
                albedo_mask.sum(),
                (error * geometry_mask).sum(),
                (color_error * albedo_mask).sum(),
                (raw_error * albedo_mask).sum(),
                positioned.sum(),
                confident.sum(),
                error.numel() * error.new_ones(()),
                (depth_error * geometry_mask).sum(),
                (confident & (depth_error <= 0.025) & albedo_mask).sum(),
            )
        )
    geo, count, xyz, rgb, raw, positioned, confidence, pixels, depth, depth_hits = (
        totals.tolist()
    )
    return {
        "position_mean_error": xyz / geo,
        "opaque_delit_srgb_mae_255": 255 * rgb / count,
        "opaque_raw_srgb_mae_255": 255 * raw / count,
        "opaque_pixels_with_confident_xyz_within_025": positioned / count,
        "confident_pixel_fraction": confidence / pixels,
        "aligned_depth_mae": depth / geo,
        "opaque_pixels_with_confident_aligned_depth_within_025": depth_hits / count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "train-targets", "dev-targets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--from-evidence", type=Path)
    parser.add_argument("--relative-depth-weight", type=float, default=0.0)
    parser.add_argument("--color-only", action="store_true")
    parser.add_argument("--color-context", action="store_true")
    parser.add_argument(
        "--location-frame", choices=("world", "camera"), default="world"
    )
    args = parser.parse_args()
    if args.epochs < 1 or (args.output / "model.pt").exists():
        parser.error("use a positive training budget and a fresh output")
    if not np.isfinite(args.relative_depth_weight) or args.relative_depth_weight < 0:
        parser.error("relative depth weight must be finite and nonnegative")
    if args.relative_depth_weight and args.location_frame != "camera":
        parser.error("relative depth supervision requires camera-frame coordinates")
    if args.color_only and (not args.from_evidence or args.relative_depth_weight):
        parser.error("color-only tuning needs an evidence checkpoint and no depth loss")
    torch.manual_seed(6126)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.18)
    training = VisiblePhotoDataset(
        args.dataset, args.train_targets, "train", args.location_frame
    )
    validation = VisiblePhotoDataset(
        args.dataset, args.dev_targets, "val", args.location_frame
    )
    if training.patch_grid != validation.patch_grid:
        raise ValueError("training and dev patch grids differ")
    model = PhotoSurfaceEvidence(
        training.patch_grid, color_context=args.color_context
    ).to(device)
    digest = file_digest(args.dataset / "manifest.json")
    if args.from_evidence:
        initial = torch.load(args.from_evidence, map_location="cpu", weights_only=True)
        if (
            initial["patch_grid"] != training.patch_grid
            or initial["location_frame"] != args.location_frame
            or initial["manifest_sha256"] != digest
        ):
            parser.error(
                "starting evidence checkpoint must match the dataset and frame"
            )
        if args.color_context and not initial.get("color_context", False):
            state = {
                **initial["model"],
                "color_context.weight": model.color_context.weight.detach(),
            }
        else:
            state = initial["model"]
        model.load_state_dict(state, strict=True)
    if args.color_only:
        model.requires_grad_(False)
        model.color.requires_grad_(True)
        if model.color_context is not None:
            model.color_context.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.0006
    )
    training_loader = DataLoader(
        training,
        batch_size=4,
        shuffle=True,
        num_workers=args.workers,
        generator=torch.Generator().manual_seed(6126) if args.color_only else None,
    )
    dev_loader = DataLoader(validation, batch_size=2, num_workers=args.workers)
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = evaluate(model, dev_loader, device)
    print(json.dumps({"epoch": 0, **baseline}), flush=True)
    last = []
    for repetition in range(args.epochs):
        training.epoch = repetition
        model.train()
        train_losses = []
        for data in training_loader:
            images, surface, albedo = [x.flatten(0, 1).to(device) for x in data]
            prediction = model(images)
            if args.color_only:
                error = (prediction[3] - albedo[:, :3]).abs().mean(dim=1, keepdim=True)
                loss = masked_mean(error, albedo[:, 3:])
            else:
                loss = losses(prediction, surface, albedo, args.relative_depth_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.detach())
        row = {
            "epoch": repetition + 1,
            "train_loss": float(torch.stack(train_losses).mean()),
            **evaluate(model, dev_loader, device),
        }
        last.append(row)
        print(json.dumps(row), flush=True)
    save_checkpoint(
        args.output / "model.pt",
        {
            "model": model.state_dict(),
            "patch_grid": training.patch_grid,
            "location_frame": args.location_frame,
            "manifest_sha256": digest,
            "epoch": args.epochs,
            "color_context": args.color_context,
        },
    )
    write_json(
        args.output / "metrics.json",
        {
            "train_assets": len(training),
            "dev_assets": len(validation),
            "location_frame": args.location_frame,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "initial_checkpoint": str(args.from_evidence)
            if args.from_evidence
            else None,
            "relative_depth_weight": args.relative_depth_weight,
            "color_only": args.color_only,
            "color_context": args.color_context,
            "baseline": baseline,
            "epochs": last,
        },
    )


if __name__ == "__main__":
    main()
